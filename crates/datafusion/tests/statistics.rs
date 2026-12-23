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
    use std::any::Any;
    use std::collections::HashMap;
    use std::error::Error;
    use std::fmt::Write;
    use std::sync::Arc;

    use datafusion::arrow::array::record_batch;
    use datafusion::common::stats::Precision;
    use datafusion::datasource::source::{DataSource, DataSourceExec};
    use datafusion::error::Result;
    use datafusion::physical_plan::ExecutionPlan;
    use datafusion::prelude::SessionConfig;
    use futures::TryStreamExt;
    use iceberg::TableIdent;
    use iceberg::arrow::arrow_schema_to_schema_auto_assign_ids;
    use iceberg::puffin::APACHE_DATASKETCHES_THETA_V1;
    use iceberg::spec::{
        BlobMetadata, DataFile, NestedField, PrimitiveType, Schema, StatisticsFile,
        TableMetadata,
    };
    use iceberg::table::Table;
    use iceberg::transaction::{ApplyTransactionAction, Transaction};
    use iceberg_datafusion::read::{
        EagerFileScanTaskProvider, FileScanTaskProvider, FileScanTaskProviderContext,
        IcebergDataSource, LazyFileScanTaskProvider,
    };
    use iceberg_datafusion::{
        IcebergCatalogProvider, IcebergDataFusionConfig, IcebergTableProviderFactory,
    };
    use iceberg_datafusion_test_tools::{
        FixtureCatalog, IcebergTestHarness, ReadCountingStorageFactory, create_taxi_table,
    };
    use parquet::file::properties::{EnabledStatistics, WriterProperties};

    #[tokio::test]
    async fn lazy_snapshot_count_belongs_to_the_scan_not_either_reader() -> Result<()> {
        let harness = IcebergTestHarness::builder()
            .with_iceberg_table_factory(IcebergTableProviderFactory::new())
            .with_table(create_taxi_table().await?)
            .with_config_option("datafusion.execution.target_partitions", 2)
            .build()
            .await?;
        let plan = harness.physical_plan("SELECT vendor_id FROM taxi").await?;
        insta::assert_snapshot!(harness.source_statistics(&plan)?, @"
        all partitions (2): Rows=Inexact(175000), Bytes=Inexact(700000), [(Col[0]:)]
        partition 0: Rows=Absent, Bytes=Absent, [(Col[0]:)]
        partition 1: Rows=Absent, Bytes=Absent, [(Col[0]:)]
        ");
        Ok(())
    }

    #[tokio::test]
    async fn reports_the_snapshot_row_count_to_datafusion() -> Result<()> {
        let (_, explain) = IcebergTestHarness::builder()
            .with_iceberg_table_factory(IcebergTableProviderFactory::new())
            .with_table(create_taxi_table().await?)
            .with_config_option("datafusion.explain.show_statistics", true)
            .query("EXPLAIN SELECT vendor_id FROM taxi")
            .await?;

        insta::assert_snapshot!(explain, @r"
        +---------------+------------------------------------------------------------------------------------------------------------------------------------------------+
        | plan_type     | plan                                                                                                                                           |
        +---------------+------------------------------------------------------------------------------------------------------------------------------------------------+
        | logical_plan  | TableScan: taxi projection=[vendor_id]                                                                                                         |
        | physical_plan | CooperativeExec, statistics=[Rows=Inexact(175000), Bytes=Inexact(700000), [(Col[0]:)]]                                                         |
        |               |   DataSourceExec: format=iceberg, projection=[vendor_id], provider=lazy, statistics=[Rows=Inexact(175000), Bytes=Inexact(700000), [(Col[0]:)]] |
        |               |                                                                                                                                                |
        +---------------+------------------------------------------------------------------------------------------------------------------------------------------------+
        ");

        Ok(())
    }

    #[tokio::test]
    async fn eager_statistics_count_only_the_selected_files() -> Result<()> {
        // Taxi has seven daily files of 25,000 rows; the predicate selects two.
        let harness = IcebergTestHarness::builder()
            .with_iceberg_table_factory(IcebergTableProviderFactory::new())
            .with_table(create_taxi_table().await?)
            .with_session_extension(|mut state| {
                state
                    .config()
                    .get_or_insert_default()
                    .options_mut()
                    .extensions
                    .insert(IcebergDataFusionConfig::default());
                state
            })
            .with_config_option("iceberg.execution.eager_file_planning", true)
            .with_config_option("datafusion.execution.target_partitions", 2)
            .build()
            .await?;

        let plan = harness
            .physical_plan(
                "SELECT vendor_id FROM taxi \
                 WHERE pickup_date IN (DATE '2024-01-10', DATE '2024-01-11')",
            )
            .await?;

        insta::assert_snapshot!(harness.source_statistics(&plan)?, @"
        all partitions (2): Rows=Inexact(50000), Bytes=Inexact(400000), [(Col[0]:),(Col[1]:)]
        partition 0: Rows=Inexact(25000), Bytes=Inexact(200000), [(Col[0]:),(Col[1]:)]
        partition 1: Rows=Inexact(25000), Bytes=Inexact(200000), [(Col[0]:),(Col[1]:)]
        ");
        Ok(())
    }

    #[tokio::test]
    async fn eager_column_statistics_follow_the_selected_files()
    -> Result<(), Box<dyn Error>> {
        let fixtures = FixtureCatalog::try_new().await?;
        let (table, files) = items_history(&fixtures).await?;
        let mut builder = IcebergTestHarness::builder().configure_session(|state| {
            Ok(state.with_config(eager_column_stats_config()))
        })?;
        for (name, snapshot) in [("original", 1), ("deleted", 2), ("incomplete", 3)] {
            let catalog = IcebergCatalogProvider::static_builder()
                .add_snapshot(table.clone(), snapshot)
                .build()?;
            builder = builder.with_catalog(name, Arc::new(catalog));
        }
        let current = IcebergCatalogProvider::static_builder()
            .add_static_table(table)
            .build()?;
        let harness = builder
            .with_catalog("latest", Arc::new(current))
            .build()
            .await?;
        let sql = "SELECT value FROM original.default.items";
        let plan = harness.physical_plan(sql).await?;
        let original = iceberg_source(&plan).unwrap();
        let full = original.partition_statistics(None)?;
        assert_eq!(original.partition_statistics(Some(0))?, full);
        #[cfg(feature = "proto")]
        {
            let codec = iceberg_datafusion::codec::IcebergPhysicalCodec::new(
                iceberg::Runtime::current(),
            );
            let decoded = crate::physical_codec::round_trip(
                &plan,
                &codec,
                &harness.state().task_ctx(),
            )?;
            assert_eq!(
                iceberg_source(&decoded)
                    .unwrap()
                    .partition_statistics(None)?,
                full
            );
        }

        let mut transcript = format!("{sql}\n{full}\n");
        for sql in [
            "SELECT value FROM original.default.items LIMIT 2",
            "SELECT value FROM original.default.items WHERE value < 30",
            "SELECT value FROM original.default.items WHERE value >= 50",
            "SELECT id, value FROM deleted.default.items",
            "SELECT value FROM incomplete.default.items",
            "SELECT value, renamed_value FROM latest.default.items",
        ] {
            let plan = harness.physical_plan(sql).await?;
            let source = iceberg_source(&plan).unwrap();
            writeln!(transcript, "{sql}\n{}", source.partition_statistics(None)?)?;
        }
        insta::assert_snapshot!(transcript, @"
        SELECT value FROM original.default.items
        Rows=Exact(8), Bytes=Exact(64), [(Col[0]: Min=Inexact(Int64(10)) Max=Inexact(Int64(60)) Null=Exact(4) Distinct=Inexact(4) ScanBytes=Exact(64))]
        SELECT value FROM original.default.items LIMIT 2
        Rows=Exact(2), Bytes=Inexact(16), [(Col[0]: Min=Inexact(Int64(10)) Max=Inexact(Int64(60)) Null=Inexact(4) Distinct=Inexact(2) ScanBytes=Inexact(16))]
        SELECT value FROM original.default.items WHERE value < 30
        Rows=Inexact(3), Bytes=Inexact(24), [(Col[0]: Min=Inexact(Int64(10)) Max=Inexact(Int64(30)) Null=Inexact(1) Distinct=Inexact(3) ScanBytes=Inexact(24))]
        SELECT value FROM original.default.items WHERE value >= 50
        Rows=Inexact(3), Bytes=Inexact(24), [(Col[0]: Min=Inexact(Int64(59)) Max=Inexact(Int64(60)) Null=Inexact(1) Distinct=Inexact(2) ScanBytes=Inexact(24))]
        SELECT id, value FROM deleted.default.items
        Rows=Inexact(8), Bytes=Inexact(128), [(Col[0]: Min=Inexact(Int64(1)) Max=Inexact(Int64(10)) Null=Exact(0) ScanBytes=Inexact(64)),(Col[1]: Min=Inexact(Int64(10)) Max=Inexact(Int64(60)) Null=Inexact(4) ScanBytes=Inexact(64))]
        SELECT value FROM incomplete.default.items
        Rows=Inexact(10), Bytes=Inexact(80), [(Col[0]: Distinct=Inexact(6) ScanBytes=Inexact(80))]
        SELECT value, renamed_value FROM latest.default.items
        Rows=Inexact(10), Bytes=Inexact(160), [(Col[0]: ScanBytes=Inexact(80)),(Col[1]: Distinct=Inexact(6) ScanBytes=Inexact(80))]
        ");

        // Put the all-null file first and retain an empty partition.
        let provider = (original.file_scan_task_provider() as &dyn Any)
            .downcast_ref::<EagerFileScanTaskProvider>()
            .unwrap();
        let task_for = |path: &str| {
            provider
                .tasks()
                .find(|task| task.data_file_path() == path)
                .unwrap()
                .clone()
        };
        let groups = vec![
            vec![task_for(files[2].file_path())],
            vec![task_for(files[1].file_path())],
            vec![task_for(files[0].file_path())],
            vec![],
        ];
        let assigned = original.with_file_scan_task_provider(Arc::new(
            EagerFileScanTaskProvider::try_new(groups)?,
        ))?;
        let assigned: Arc<dyn ExecutionPlan> = DataSourceExec::from_data_source(assigned);
        insta::assert_snapshot!(harness.source_statistics(&assigned)?, @"
        all partitions (4): Rows=Exact(8), Bytes=Exact(64), [(Col[0]: Min=Inexact(Int64(10)) Max=Inexact(Int64(60)) Null=Exact(4) ScanBytes=Exact(64))]
        partition 0: Rows=Exact(2), Bytes=Exact(16), [(Col[0]: Null=Exact(2) ScanBytes=Exact(16))]
        partition 1: Rows=Exact(3), Bytes=Exact(24), [(Col[0]: Min=Inexact(Int64(59)) Max=Inexact(Int64(60)) Null=Exact(1) ScanBytes=Exact(24))]
        partition 2: Rows=Exact(3), Bytes=Exact(24), [(Col[0]: Min=Inexact(Int64(10)) Max=Inexact(Int64(30)) Null=Exact(1) ScanBytes=Exact(24))]
        partition 3: Rows=Exact(0), Bytes=Exact(0), [(Col[0]:)]
        ");
        Ok(())
    }

    #[tokio::test]
    async fn sparse_identity_partitions_cap_snapshot_ndv() -> Result<()> {
        let harness = IcebergTestHarness::builder()
            .with_iceberg_table_factory(IcebergTableProviderFactory::new())
            .with_table(create_taxi_table().await?)
            .with_metadata(taxi_date_ndv)
            .configure_session(
                |state| Ok(state.with_config(eager_column_stats_config())),
            )?
            .build()
            .await?;
        // The two selected dates span seven days and contain 50,000 rows.
        let sql = "SELECT pickup_date FROM taxi
                   WHERE pickup_date IN (DATE '2024-01-08', DATE '2024-01-14')";
        let plan = harness.physical_plan(sql).await?;
        let stats = iceberg_source(&plan).unwrap().partition_statistics(None)?;
        assert_eq!(
            stats.column_statistics[0].distinct_count,
            Precision::Inexact(2)
        );
        Ok(())
    }

    #[tokio::test]
    async fn lazy_scan_reports_snapshot_ndv_without_collecting_file_metrics() -> Result<()>
    {
        let config = SessionConfig::new()
            .with_option_extension(IcebergDataFusionConfig::default())
            .set_bool("iceberg.execution.column_stats_enabled", true)
            .with_target_partitions(2);
        let harness = IcebergTestHarness::builder()
            .with_iceberg_table_factory(IcebergTableProviderFactory::new())
            .with_table(create_taxi_table().await?)
            .with_metadata(taxi_date_ndv)
            .configure_session(|state| Ok(state.with_config(config)))?
            .build()
            .await?;
        let plan = harness
            .physical_plan("SELECT pickup_date FROM taxi")
            .await?;
        let source = iceberg_source(&plan).unwrap();
        assert_eq!(
            source.partition_statistics(None)?.column_statistics[0].distinct_count,
            Precision::Inexact(7)
        );
        assert_eq!(
            source.partition_statistics(Some(0))?.column_statistics[0].distinct_count,
            Precision::Absent
        );
        let lazy = (source.file_scan_task_provider() as &dyn Any)
            .downcast_ref::<LazyFileScanTaskProvider>()
            .unwrap();
        let ctx = harness.state().task_ctx();
        let mut tasks = Arc::new(lazy.clone()).open(
            0,
            FileScanTaskProviderContext {
                task_context: &ctx,
                sibling_state: lazy.create_sibling_state(),
            },
        )?;
        assert!(tasks.try_next().await?.unwrap().column_stats().is_none());
        Ok(())
    }

    fn taxi_date_ndv(metadata: &TableMetadata) -> TableMetadata {
        let snapshot = metadata.current_snapshot().unwrap().snapshot_id();
        let date = metadata
            .current_schema()
            .field_id_by_name("pickup_date")
            .unwrap();
        metadata
            .clone()
            .into_builder(None)
            .set_statistics(theta_statistics(snapshot, date, 7))
            .build()
            .unwrap()
            .metadata
    }

    fn eager_column_stats_config() -> SessionConfig {
        SessionConfig::new()
            .with_option_extension(IcebergDataFusionConfig::default())
            .set_bool("iceberg.execution.eager_file_planning", true)
            .set_bool("iceberg.execution.column_stats_enabled", true)
            .with_target_partitions(1)
    }

    async fn eager_taxi_harness(
        storage: &ReadCountingStorageFactory,
    ) -> Result<IcebergTestHarness> {
        IcebergTestHarness::builder()
            .with_iceberg_table_factory(
                IcebergTableProviderFactory::new_with_storage_factory(Arc::new(
                    storage.clone(),
                )),
            )
            .with_table(create_taxi_table().await?)
            .with_session_extension(|mut state| {
                state
                    .config()
                    .get_or_insert_default()
                    .options_mut()
                    .extensions
                    .insert(IcebergDataFusionConfig::default());
                state
            })
            .with_config_option("iceberg.execution.eager_file_planning", true)
            .with_config_option("datafusion.execution.target_partitions", 2)
            .build()
            .await
    }

    #[tokio::test]
    async fn eager_count_star_is_answered_without_reading_data_files() -> Result<()> {
        let storage = ReadCountingStorageFactory::default();
        let harness = eager_taxi_harness(&storage).await?;

        // Taxi has seven daily files of 25,000 rows and no deletes.
        let (plan, _) = harness.query("SELECT count(*) FROM taxi").await?;
        insta::assert_snapshot!(plan, @"
        ProjectionExec: expr=[175000 as count(*)]
          PlaceholderRowExec
        ");
        assert_eq!(storage.take_reads(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn eager_count_star_with_a_predicate_still_reads_data_files() -> Result<()> {
        let storage = ReadCountingStorageFactory::default();
        let harness = eager_taxi_harness(&storage).await?;

        // A pushed-down predicate may drop rows, so the row count stays inexact and
        // DataFusion still aggregates what the scan returns.
        let sql = "SELECT count(*) FROM taxi WHERE pickup_date = DATE '2024-01-10'";
        let physical_plan = harness.physical_plan(sql).await?;
        insta::assert_snapshot!(harness.source_statistics(&physical_plan)?, @"
        all partitions (1): Rows=Inexact(25000), Bytes=Inexact(100000), [(Col[0]:)]
        partition 0: Rows=Inexact(25000), Bytes=Inexact(100000), [(Col[0]:)]
        ");

        let (plan, rows) = harness.query(sql).await?;
        insta::assert_snapshot!(plan, @"
        ProjectionExec: expr=[count(Int64(1))@0 as count(*)]
          AggregateExec: mode=Final, gby=[], aggr=[count(Int64(1))]
            CoalescePartitionsExec
              AggregateExec: mode=Partial, gby=[], aggr=[count(Int64(1))]
                FilterExec: pickup_date@0 = 2024-01-10, projection=[]
                  RepartitionExec: partitioning=RoundRobinBatch(2), input_partitions=1
                    DataSourceExec: format=iceberg, projection=[pickup_date], provider=eager, planned_files=1, predicates=[pickup_date = 2024-01-10]
        ");
        insta::assert_snapshot!(rows, @"
        +----------+
        | count(*) |
        +----------+
        | 25000    |
        +----------+
        ");
        assert_ne!(storage.take_reads(), 0);
        Ok(())
    }

    fn iceberg_source(plan: &Arc<dyn ExecutionPlan>) -> Option<&IcebergDataSource> {
        plan.downcast_ref::<DataSourceExec>()
            .and_then(|exec| exec.data_source().downcast_ref::<IcebergDataSource>())
            .or_else(|| plan.children().into_iter().find_map(iceberg_source))
    }

    async fn items_history(
        fixtures: &FixtureCatalog,
    ) -> Result<(Table, Vec<DataFile>), Box<dyn Error>> {
        let items = |ids: Vec<i64>, values: Vec<Option<i64>>| {
            record_batch!(("id", Int64, ids), ("value", Int64, values))
        };
        let first = items(vec![1, 2, 3], vec![Some(10), None, Some(30)])?;
        let mut fixture = fixtures
            .table(
                TableIdent::from_strs(["default", "items"])?,
                arrow_schema_to_schema_auto_assign_ids(first.schema().as_ref())?,
            )
            .create()
            .await?;
        // The third file has no non-null values in the projected column.
        let files = fixture
            .append()
            .file(first)
            .file(items(vec![4, 5, 6], vec![Some(59), None, Some(60)])?)
            .file(items(vec![9, 10], vec![None, None])?)
            .commit()
            .await?;
        // Snapshot 2 deletes a null row. Snapshot 3 adds a file without column metrics.
        fixture.delete_positions(&[(&files[0], 1)]).await?;
        fixture
            .append()
            .writer_properties(
                WriterProperties::builder()
                    .set_statistics_enabled(EnabledStatistics::None)
                    .build(),
            )
            .file(items(vec![7, 8], vec![Some(70), Some(80)])?)
            .commit()
            .await?;
        let tx = Transaction::new(fixture.table());
        let table = tx
            .update_statistics()
            .set_statistics(theta_statistics(1, 2, 4))
            .set_statistics(theta_statistics(3, 2, 6))
            .apply(tx)?
            .commit(fixture.catalog().as_ref())
            .await?;
        // After snapshot 3, rename value to renamed_value and reuse its name for id.
        let renamed = Schema::builder()
            .with_fields([
                NestedField::optional(1, "value", PrimitiveType::Long).into(),
                NestedField::optional(2, "renamed_value", PrimitiveType::Long).into(),
            ])
            .build()?;
        let metadata = table
            .metadata()
            .clone()
            .into_builder(None)
            .add_current_schema(renamed)?
            .build()?
            .metadata;
        Ok((table.into_builder().metadata(metadata).build()?, files))
    }

    fn theta_statistics(snapshot_id: i64, field_id: i32, ndv: usize) -> StatisticsFile {
        StatisticsFile {
            snapshot_id,
            statistics_path: format!("not-opened-{snapshot_id}.puffin"),
            file_size_in_bytes: 0,
            file_footer_size_in_bytes: 0,
            key_metadata: None,
            blob_metadata: vec![BlobMetadata {
                r#type: APACHE_DATASKETCHES_THETA_V1.to_owned(),
                snapshot_id,
                sequence_number: snapshot_id,
                fields: vec![field_id],
                properties: HashMap::from([("ndv".to_owned(), ndv.to_string())]),
            }],
        }
    }
}
