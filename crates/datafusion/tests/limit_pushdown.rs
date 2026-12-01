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

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use datafusion::error::Result;
    use iceberg_datafusion::IcebergTableProviderFactory;
    use iceberg_datafusion_test_tools::{
        IcebergTestHarness, ReadCountingStorageFactory, create_taxi_table,
    };

    #[tokio::test]
    async fn applies_sql_limit_to_the_iceberg_scan_output() -> Result<()> {
        let (plan, batches) = IcebergTestHarness::builder()
            .with_iceberg_table_factory(IcebergTableProviderFactory::new())
            .with_table(create_taxi_table().await?)
            .query(
                r"SELECT vendor_id, pickup_at, passenger_count, trip_distance, pickup_date
               FROM taxi
               WHERE pickup_date = DATE '2024-01-10'
               ORDER BY pickup_at
               LIMIT 3",
            )
            .await?;

        insta::assert_snapshot!(plan, @r"
        SortPreservingMergeExec: [pickup_at@1 ASC NULLS LAST], fetch=3
          SortExec: TopK(fetch=3), expr=[pickup_at@1 ASC NULLS LAST], preserve_partitioning=[true]
            FilterExec: pickup_date@4 = 2024-01-10
              RepartitionExec: partitioning=RoundRobinBatch(16), input_partitions=1
                DataSourceExec: format=iceberg, projection=[vendor_id, pickup_at, passenger_count, trip_distance, pickup_date], provider=lazy, predicate=pickup_date = 2024-01-10
        ");
        insta::assert_snapshot!(batches, @r"
        +-----------+---------------------+-----------------+---------------+-------------+
        | vendor_id | pickup_at           | passenger_count | trip_distance | pickup_date |
        +-----------+---------------------+-----------------+---------------+-------------+
        | 1         | 2024-01-10T00:00:04 | 1               | 0.68          | 2024-01-10  |
        | 2         | 2024-01-10T00:00:08 | 1               | 6.18          | 2024-01-10  |
        | 2         | 2024-01-10T00:00:11 |                 | 3.61          | 2024-01-10  |
        +-----------+---------------------+-----------------+---------------+-------------+
        ");

        Ok(())
    }

    #[tokio::test]
    async fn keeps_unordered_limits_above_the_iceberg_source() -> Result<()> {
        let (plan, batches) = IcebergTestHarness::builder()
            .with_iceberg_table_factory(IcebergTableProviderFactory::new())
            .with_table(create_taxi_table().await?)
            .query("SELECT pickup_date FROM taxi WHERE pickup_date = DATE '2024-01-10' LIMIT 3")
            .await?;

        insta::assert_snapshot!(plan, @r"
        CoalescePartitionsExec: fetch=3
          FilterExec: pickup_date@0 = 2024-01-10, fetch=3
            RepartitionExec: partitioning=RoundRobinBatch(16), input_partitions=1
              DataSourceExec: format=iceberg, projection=[pickup_date], provider=lazy, predicate=pickup_date = 2024-01-10
        ");
        insta::assert_snapshot!(batches, @r"
    +-------------+
    | pickup_date |
    +-------------+
    | 2024-01-10  |
    | 2024-01-10  |
    | 2024-01-10  |
    +-------------+
    ");

        Ok(())
    }

    #[tokio::test]
    async fn passes_the_scan_limit_to_the_iceberg_source() -> Result<()> {
        let (plan, batches) = IcebergTestHarness::builder()
            .with_iceberg_table_factory(IcebergTableProviderFactory::new())
            .with_table(create_taxi_table().await?)
            .query("SELECT pickup_date FROM taxi LIMIT 3")
            .await?;

        insta::assert_snapshot!(plan, @r"
        CooperativeExec
          DataSourceExec: format=iceberg, projection=[pickup_date], provider=lazy, fetch=3
        ");
        insta::assert_snapshot!(batches, @r"
    +-------------+
    | pickup_date |
    +-------------+
    | 2024-01-08  |
    | 2024-01-08  |
    | 2024-01-08  |
    +-------------+
    ");

        Ok(())
    }

    #[tokio::test]
    async fn reports_metrics_for_a_limited_iceberg_scan() -> Result<()> {
        let (_, explain) = IcebergTestHarness::builder()
            .with_iceberg_table_factory(IcebergTableProviderFactory::new())
            .with_table(create_taxi_table().await?)
            // Exclude timing metrics, which vary between runs.
            .with_config_option("datafusion.explain.analyze_categories", "rows,bytes")
            .query("EXPLAIN ANALYZE SELECT pickup_date FROM taxi LIMIT 3")
            .await?;

        insta::assert_snapshot!(explain, @r"
    +-------------------+-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+
    | plan_type         | plan                                                                                                                                                                                                            |
    +-------------------+-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+
    | Plan with Metrics | CooperativeExec, metrics=[]                                                                                                                                                                                     |
    |                   |   DataSourceExec: format=iceberg, projection=[pickup_date], provider=lazy, fetch=3, metrics=[output_rows=3, output_bytes=32.0 KB, output_batches=1, batches_split=0, bytes_scanned=512.1 KB, file_scan_tasks=1] |
    |                   |                                                                                                                                                                                                                 |
    +-------------------+-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+
    ");

        Ok(())
    }

    #[tokio::test]
    async fn stops_reading_the_iceberg_scan_once_the_limit_is_reached() -> Result<()> {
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
        harness.query_batches("SELECT * FROM taxi").await?;
        let full_scan_reads = storage.take_reads();
        harness.query_batches("SELECT * FROM taxi LIMIT 3").await?;
        let limited_scan_reads = storage.take_reads();

        // The exact counts depend on how many data files iceberg opens at
        // once, which follows the runner's CPU count, so compare the two scans.
        assert!(
            limited_scan_reads < full_scan_reads,
            "a scan with LIMIT 3 read {limited_scan_reads} Parquet ranges, \
             a full scan {full_scan_reads}"
        );

        Ok(())
    }

    #[tokio::test]
    async fn avoids_scanning_for_limit_zero() -> Result<()> {
        let (plan, batches) = IcebergTestHarness::builder()
            .with_iceberg_table_factory(IcebergTableProviderFactory::new())
            .with_table(create_taxi_table().await?)
            .query("SELECT vendor_id FROM taxi WHERE pickup_date = DATE '2024-01-10' LIMIT 0")
            .await?;

        insta::assert_snapshot!(plan, @r"
    EmptyExec
    ");
        insta::assert_snapshot!(batches, @r"
    ++
    ++
    ");

        Ok(())
    }

    #[tokio::test]
    async fn applies_offset_before_limit() -> Result<()> {
        let (plan, batches) = IcebergTestHarness::builder()
            .with_iceberg_table_factory(IcebergTableProviderFactory::new())
            .with_table(create_taxi_table().await?)
            .query(
                r"SELECT vendor_id, pickup_at
                   FROM taxi
                   WHERE pickup_date = DATE '2024-01-10'
                   ORDER BY pickup_at, vendor_id, pickup_location_id
                   LIMIT 2 OFFSET 3",
            )
            .await?;

        insta::assert_snapshot!(plan, @r"
        ProjectionExec: expr=[vendor_id@0 as vendor_id, pickup_at@1 as pickup_at]
          GlobalLimitExec: skip=3, fetch=2
            SortPreservingMergeExec: [pickup_at@1 ASC NULLS LAST, vendor_id@0 ASC NULLS LAST, pickup_location_id@2 ASC NULLS LAST], fetch=5
              SortExec: TopK(fetch=5), expr=[pickup_at@1 ASC NULLS LAST, vendor_id@0 ASC NULLS LAST, pickup_location_id@2 ASC NULLS LAST], preserve_partitioning=[true]
                FilterExec: pickup_date@3 = 2024-01-10, projection=[vendor_id@0, pickup_at@1, pickup_location_id@2]
                  RepartitionExec: partitioning=RoundRobinBatch(16), input_partitions=1
                    DataSourceExec: format=iceberg, projection=[vendor_id, pickup_at, pickup_location_id, pickup_date], provider=lazy, predicate=pickup_date = 2024-01-10
        ");
        insta::assert_snapshot!(batches, @r"
        +-----------+---------------------+
        | vendor_id | pickup_at           |
        +-----------+---------------------+
        | 1         | 2024-01-10T00:00:15 |
        | 2         | 2024-01-10T00:00:18 |
        +-----------+---------------------+
        ");

        Ok(())
    }
}
