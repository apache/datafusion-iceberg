// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

use std::sync::Arc;
use std::time::Duration;

use datafusion::datasource::physical_plan::ParquetFileMetrics;
use datafusion::error::Result;
use datafusion::physical_plan::collect;
use datafusion::physical_plan::metrics::ExecutionPlanMetricsSet;
use futures::StreamExt;
use iceberg_datafusion::IcebergTableProviderFactory;
use iceberg_datafusion_test_tools::{
    IcebergTestHarness, ReadCountingStorageFactory, create_taxi_table,
};

#[tokio::test]
async fn lazy_scan_reports_bytes_even_when_no_rows_match() -> Result<()> {
    let (_, explain) = IcebergTestHarness::builder()
        .with_iceberg_table_factory(IcebergTableProviderFactory::new())
        .with_table(create_taxi_table().await?)
        .with_config_option("datafusion.execution.target_partitions", 1)
        .with_config_option("datafusion.explain.analyze_categories", "rows,bytes")
        .query(
            "EXPLAIN ANALYZE SELECT fare_amount FROM taxi \
             WHERE pickup_date <= DATE '2024-01-10' AND fare_amount = 12.345",
        )
        .await?;

    insta::assert_snapshot!(explain, @"
    +-------------------+-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+
    | plan_type         | plan                                                                                                                                                                                                                                                                                            |
    +-------------------+-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+
    | Plan with Metrics | FilterExec: pickup_date@1 <= 2024-01-10 AND fare_amount@0 = 12.345, projection=[fare_amount@0], metrics=[output_rows=0, output_bytes=0.0 B, output_batches=0, selectivity=N/A (0/0)]                                                                                                            |
    |                   |   CooperativeExec, metrics=[]                                                                                                                                                                                                                                                                   |
    |                   |     DataSourceExec: format=iceberg, projection=[fare_amount, pickup_date], provider=lazy, predicate=(pickup_date <= 2024-01-10) AND ((fare_amount = 12.345) AND (fare_amount IS NOT NAN)), metrics=[output_rows=0, output_bytes=0.0 B, output_batches=0, batches_split=0, bytes_scanned=2.1 MB] |
    |                   |                                                                                                                                                                                                                                                                                                 |
    +-------------------+-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+
    ");
    Ok(())
}

#[tokio::test]
async fn reader_bytes_aggregate_with_parquet_counters() -> Result<()> {
    let harness = IcebergTestHarness::builder()
        .with_iceberg_table_factory(IcebergTableProviderFactory::new())
        .with_table(create_taxi_table().await?)
        .build()
        .await?;
    let plan = harness.scan().await?;
    collect(plan.clone(), harness.state().task_ctx()).await?;
    let iceberg_metrics = plan.metrics().unwrap();
    let iceberg_bytes = iceberg_metrics
        .sum_by_name("bytes_scanned")
        .unwrap()
        .as_usize();
    assert!(iceberg_bytes > 0);

    // Use DataFusion's actual Parquet metric type, not a same-named test counter.
    let parquet_metrics = ExecutionPlanMetricsSet::new();
    ParquetFileMetrics::new(0, "data.parquet", &parquet_metrics)
        .bytes_scanned
        .add(17);
    let mut combined = parquet_metrics.clone_inner();
    combined.extend(iceberg_metrics);
    assert_eq!(
        combined
            .aggregate_by_name()
            .sum_by_name("bytes_scanned")
            .unwrap()
            .as_usize(),
        iceberg_bytes + 17
    );
    Ok(())
}

#[tokio::test]
async fn dropping_a_pending_scan_records_reader_bytes() -> Result<()> {
    let storage = ReadCountingStorageFactory::default();
    let harness = IcebergTestHarness::builder()
        .with_iceberg_table_factory(
            IcebergTableProviderFactory::new_with_storage_factory(Arc::new(
                storage.clone(),
            )),
        )
        .with_table(create_taxi_table().await?)
        .build()
        .await?;
    let plan = harness.scan().await?;
    let started = storage.pause_reads();
    let mut stream = plan.execute(0, harness.state().task_ctx())?;
    // Cancel deterministically during storage I/O, before any batch is ready.
    let bytes = tokio::time::timeout(Duration::from_secs(5), async {
        tokio::select! {
            bytes = started => bytes.unwrap(),
            batch = stream.next() => panic!("expected a pending read, got {batch:?}"),
        }
    })
    .await
    .expect("reader should start a storage request");
    assert!(bytes > 0);
    drop(stream);
    assert_eq!(
        plan.metrics()
            .unwrap()
            .sum_by_name("bytes_scanned")
            .unwrap()
            .as_usize(),
        bytes
    );
    Ok(())
}
