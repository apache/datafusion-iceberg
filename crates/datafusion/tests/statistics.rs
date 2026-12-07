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
    use std::sync::Arc;

    use datafusion::arrow::array::{ArrayRef, Int64Array, RecordBatch};
    use datafusion::datasource::source::DataSourceExec;
    use iceberg::puffin::APACHE_DATASKETCHES_THETA_V1;
    use iceberg::spec::{
        BlobMetadata, NestedField, PrimitiveType, Schema, StatisticsFile, Type,
    };
    use iceberg::table::Table;
    use iceberg::{Runtime, TableIdent};
    use iceberg_datafusion::read::{EagerFileScanTaskProvider, IcebergDataSource};
    use iceberg_datafusion::{IcebergCatalogProvider, to_datafusion_error};
    use iceberg_datafusion_test_tools::{FixtureCatalog, FixtureTable};
    use parquet::file::properties::{EnabledStatistics, WriterProperties};

    use datafusion::error::Result;
    use datafusion::physical_plan::ExecutionPlan;
    use iceberg_datafusion::{IcebergDataFusionConfig, IcebergTableProviderFactory};
    use iceberg_datafusion_test_tools::{
        IcebergTestHarness, ReadCountingStorageFactory, create_taxi_table,
    };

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
    async fn eager_column_statistics_follow_projection_and_fetch() -> Result<()> {
        let mut table = empty_items().await?;
        table
            .append()
            .file(items(vec![1, 2, 3], vec![Some(10), None, Some(30)])?)
            .file(items(vec![4, 5, 6], vec![Some(40), None, Some(60)])?)
            .commit()
            .await?;
        let harness = IcebergTestHarness::builder()
            .with_iceberg_table_factory(IcebergTableProviderFactory::new())
            .with_table(table)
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
            .with_config_option("iceberg.execution.column_stats_enabled", true)
            .with_config_option("datafusion.execution.target_partitions", 1)
            .build()
            .await?;
        // Only value (field id 2) is projected, not the id column's bounds.
        let plan = harness.physical_plan("SELECT value FROM items").await?;
        insta::assert_snapshot!(harness.source_statistics(&plan)?, @"
        all partitions (1): Rows=Exact(6), Bytes=Exact(48), [(Col[0]: Min=Inexact(Int64(10)) Max=Inexact(Int64(60)) Null=Exact(2) ScanBytes=Exact(48))]
        partition 0: Rows=Exact(6), Bytes=Exact(48), [(Col[0]: Min=Inexact(Int64(10)) Max=Inexact(Int64(60)) Null=Exact(2) ScanBytes=Exact(48))]
        ");

        let limited = harness
            .physical_plan("SELECT value FROM items LIMIT 2")
            .await?;
        insta::assert_snapshot!(harness.source_statistics(&limited)?, @"
        all partitions (1): Rows=Exact(2), Bytes=Inexact(16), [(Col[0]: Min=Inexact(Int64(10)) Max=Inexact(Int64(60)) Null=Inexact(2) ScanBytes=Inexact(16))]
        partition 0: Rows=Exact(2), Bytes=Inexact(16), [(Col[0]: Min=Inexact(Int64(10)) Max=Inexact(Int64(60)) Null=Inexact(2) ScanBytes=Inexact(16))]
        ");
        Ok(())
    }

    #[tokio::test]
    async fn eager_column_statistics_follow_assignments_but_snapshot_ndvs_do_not()
    -> Result<()> {
        let mut fixture = empty_items().await?;
        let files = fixture
            .append()
            .file(items(vec![1, 2, 3], vec![Some(10), None, Some(30)])?)
            .file(items(vec![4, 5, 6], vec![Some(40), None, Some(60)])?)
            .commit()
            .await?;
        fixture
            .append()
            .file(items(vec![7, 8], vec![Some(70), Some(80)])?)
            .commit()
            .await?;
        // Snapshot 1 has four distinct non-null values; snapshot 2 has six.
        // These metadata-only NDVs need no Puffin file to be opened.
        let metadata = fixture
            .table()
            .metadata()
            .clone()
            .into_builder(None)
            .set_statistics(theta_statistics(1, 2, 4))
            .set_statistics(theta_statistics(2, 2, 6))
            .build()
            .map_err(to_datafusion_error)?
            .metadata;
        let table = Table::builder()
            .runtime(Runtime::current())
            .identifier(fixture.ident().clone())
            .file_io(fixture.table().file_io().clone())
            .metadata(metadata)
            .build()
            .map_err(to_datafusion_error)?;
        let catalog = IcebergCatalogProvider::static_builder()
            .add_snapshot(table, 1)
            .build()?;
        let harness = IcebergTestHarness::builder()
            .with_catalog("history", Arc::new(catalog))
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
            .with_config_option("iceberg.execution.column_stats_enabled", true)
            .with_config_option("datafusion.execution.target_partitions", 1)
            .build()
            .await?;
        let plan = harness
            .physical_plan("SELECT * FROM history.default.items")
            .await?;
        insta::assert_snapshot!(harness.source_statistics(&plan)?, @"
        all partitions (1): Rows=Exact(6), Bytes=Exact(96), [(Col[0]: Min=Inexact(Int64(1)) Max=Inexact(Int64(6)) Null=Exact(0) ScanBytes=Exact(48)),(Col[1]: Min=Inexact(Int64(10)) Max=Inexact(Int64(60)) Null=Exact(2) Distinct=Inexact(4) ScanBytes=Exact(48))]
        partition 0: Rows=Exact(6), Bytes=Exact(96), [(Col[0]: Min=Inexact(Int64(1)) Max=Inexact(Int64(6)) Null=Exact(0) ScanBytes=Exact(48)),(Col[1]: Min=Inexact(Int64(10)) Max=Inexact(Int64(60)) Null=Exact(2) Distinct=Inexact(4) ScanBytes=Exact(48))]
        ");

        // The selected file has three rows, capping snapshot 1's NDV of four.
        let filtered = harness
            .physical_plan("SELECT value FROM history.default.items WHERE value >= 50")
            .await?;
        insta::assert_snapshot!(harness.source_statistics(&filtered)?, @"
        all partitions (1): Rows=Inexact(3), Bytes=Inexact(24), [(Col[0]: Min=Inexact(Int64(40)) Max=Inexact(Int64(60)) Null=Inexact(1) Distinct=Inexact(3) ScanBytes=Inexact(24))]
        partition 0: Rows=Inexact(3), Bytes=Inexact(24), [(Col[0]: Min=Inexact(Int64(40)) Max=Inexact(Int64(60)) Null=Inexact(1) Distinct=Inexact(3) ScanBytes=Inexact(24))]
        ");

        let source = iceberg_source(&plan).unwrap();
        let provider = (source.file_scan_task_provider() as &dyn Any)
            .downcast_ref::<EagerFileScanTaskProvider>()
            .unwrap();
        let first = provider
            .tasks()
            .find(|task| task.data_file_path() == files[0].file_path())
            .unwrap()
            .clone();
        let second = provider
            .tasks()
            .find(|task| task.data_file_path() == files[1].file_path())
            .unwrap()
            .clone();
        // Assign the second file first and retain an empty output partition.
        // File metrics follow these groups; the whole-snapshot NDV must not.
        let assigned = source.with_file_scan_task_provider(Arc::new(
            EagerFileScanTaskProvider::try_new(vec![vec![second], vec![first], vec![]])?,
        ))?;
        let assigned: Arc<dyn ExecutionPlan> = DataSourceExec::from_data_source(assigned);
        insta::assert_snapshot!(harness.source_statistics(&assigned)?, @"
        all partitions (3): Rows=Exact(6), Bytes=Exact(96), [(Col[0]: Min=Inexact(Int64(1)) Max=Inexact(Int64(6)) Null=Exact(0) ScanBytes=Exact(48)),(Col[1]: Min=Inexact(Int64(10)) Max=Inexact(Int64(60)) Null=Exact(2) ScanBytes=Exact(48))]
        partition 0: Rows=Exact(3), Bytes=Exact(48), [(Col[0]: Min=Inexact(Int64(4)) Max=Inexact(Int64(6)) Null=Exact(0) ScanBytes=Exact(24)),(Col[1]: Min=Inexact(Int64(40)) Max=Inexact(Int64(60)) Null=Exact(1) ScanBytes=Exact(24))]
        partition 1: Rows=Exact(3), Bytes=Exact(48), [(Col[0]: Min=Inexact(Int64(1)) Max=Inexact(Int64(3)) Null=Exact(0) ScanBytes=Exact(24)),(Col[1]: Min=Inexact(Int64(10)) Max=Inexact(Int64(30)) Null=Exact(1) ScanBytes=Exact(24))]
        partition 2: Rows=Exact(0), Bytes=Exact(0), [(Col[0]:),(Col[1]:)]
        ");
        Ok(())
    }

    #[tokio::test]
    async fn eager_predicates_retain_selected_file_estimates() -> Result<()> {
        let mut table = empty_items().await?;
        table
            .append()
            .file(items(vec![1, 2, 3], vec![Some(10), None, Some(30)])?)
            .file(items(vec![4, 5, 6], vec![Some(40), None, Some(60)])?)
            .commit()
            .await?;
        let harness = IcebergTestHarness::builder()
            .with_iceberg_table_factory(IcebergTableProviderFactory::new())
            .with_table(table)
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
            .with_config_option("iceberg.execution.column_stats_enabled", true)
            .with_config_option("datafusion.execution.target_partitions", 1)
            .build()
            .await?;
        let plan = harness
            .physical_plan("SELECT value FROM items WHERE value >= 50")
            .await?;
        insta::assert_snapshot!(harness.source_statistics(&plan)?, @"
        all partitions (1): Rows=Inexact(3), Bytes=Inexact(24), [(Col[0]: Min=Inexact(Int64(40)) Max=Inexact(Int64(60)) Null=Inexact(1) ScanBytes=Inexact(24))]
        partition 0: Rows=Inexact(3), Bytes=Inexact(24), [(Col[0]: Min=Inexact(Int64(40)) Max=Inexact(Int64(60)) Null=Inexact(1) ScanBytes=Inexact(24))]
        ");
        Ok(())
    }

    #[tokio::test]
    async fn eager_deletes_retain_selected_file_estimates() -> Result<()> {
        let mut table = empty_items().await?;
        let files = table
            .append()
            .file(items(vec![1, 2, 3], vec![Some(10), None, Some(30)])?)
            .file(items(vec![4, 5, 6], vec![Some(40), None, Some(60)])?)
            .commit()
            .await?;
        // Removing a null row makes the manifest's null count stale.
        table.delete_positions(&[(&files[0], 1)]).await?;
        let harness = IcebergTestHarness::builder()
            .with_iceberg_table_factory(IcebergTableProviderFactory::new())
            .with_table(table)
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
            .with_config_option("iceberg.execution.column_stats_enabled", true)
            .with_config_option("datafusion.execution.target_partitions", 1)
            .build()
            .await?;
        let plan = harness.scan().await?;
        insta::assert_snapshot!(harness.source_statistics(&plan)?, @"
        all partitions (1): Rows=Inexact(6), Bytes=Inexact(96), [(Col[0]: Min=Inexact(Int64(1)) Max=Inexact(Int64(6)) Null=Exact(0) ScanBytes=Inexact(48)),(Col[1]: Min=Inexact(Int64(10)) Max=Inexact(Int64(60)) Null=Inexact(2) ScanBytes=Inexact(48))]
        partition 0: Rows=Inexact(6), Bytes=Inexact(96), [(Col[0]: Min=Inexact(Int64(1)) Max=Inexact(Int64(6)) Null=Exact(0) ScanBytes=Inexact(48)),(Col[1]: Min=Inexact(Int64(10)) Max=Inexact(Int64(60)) Null=Inexact(2) ScanBytes=Inexact(48))]
        ");
        Ok(())
    }

    #[tokio::test]
    async fn eager_column_statistics_do_not_ignore_files_with_missing_metrics()
    -> Result<()> {
        let mut table = empty_items().await?;
        table
            .append()
            .file(items(vec![1, 2, 3], vec![Some(10), None, Some(30)])?)
            .commit()
            .await?;
        table
            .append()
            .writer_properties(
                WriterProperties::builder()
                    .set_statistics_enabled(EnabledStatistics::None)
                    .build(),
            )
            .file(items(vec![4, 5, 6], vec![Some(40), None, Some(60)])?)
            .commit()
            .await?;
        let harness = IcebergTestHarness::builder()
            .with_iceberg_table_factory(IcebergTableProviderFactory::new())
            .with_table(table)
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
            .with_config_option("iceberg.execution.column_stats_enabled", true)
            .with_config_option("datafusion.execution.target_partitions", 1)
            .build()
            .await?;
        let plan = harness.scan().await?;
        insta::assert_snapshot!(harness.source_statistics(&plan)?, @"
        all partitions (1): Rows=Exact(6), Bytes=Exact(96), [(Col[0]: ScanBytes=Exact(48)),(Col[1]: ScanBytes=Exact(48))]
        partition 0: Rows=Exact(6), Bytes=Exact(96), [(Col[0]: ScanBytes=Exact(48)),(Col[1]: ScanBytes=Exact(48))]
        ");
        Ok(())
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

    async fn empty_items() -> Result<FixtureTable> {
        let schema = Schema::builder()
            .with_fields(vec![
                NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long))
                    .into(),
                NestedField::optional(2, "value", Type::Primitive(PrimitiveType::Long))
                    .into(),
            ])
            .build()
            .map_err(to_datafusion_error)?;
        FixtureCatalog::try_new()
            .await?
            .table(
                TableIdent::from_strs(["default", "items"])
                    .map_err(to_datafusion_error)?,
                schema,
            )
            .create()
            .await
    }

    fn items(ids: Vec<i64>, values: Vec<Option<i64>>) -> Result<RecordBatch> {
        Ok(RecordBatch::try_from_iter([
            ("id", Arc::new(Int64Array::from(ids)) as ArrayRef),
            ("value", Arc::new(Int64Array::from(values)) as ArrayRef),
        ])?)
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
