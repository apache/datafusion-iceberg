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

use std::any::Any;
use std::collections::{BTreeMap, HashMap};
use std::error::Error;
use std::sync::Arc;

use datafusion::arrow::array::{ArrayRef, Int64Array, RecordBatch};
use datafusion::arrow::util::display::array_value_to_string;
use datafusion::arrow::util::pretty::pretty_format_batches;
use datafusion::common::{Result, exec_datafusion_err, exec_err, not_impl_err};
use datafusion::datasource::source::DataSourceExec;
use datafusion::execution::TaskContext;
use datafusion::physical_plan::empty::EmptyExec;
use datafusion::physical_plan::{
    ExecutionPlan, ExecutionPlanProperties, Partitioning, collect, displayable,
};
use datafusion::prelude::{SessionConfig, SessionContext};
use datafusion_proto::bytes::{
    physical_plan_from_bytes_with_extension_codec,
    physical_plan_to_bytes_with_extension_codec,
};
use datafusion_proto::physical_plan::{
    ComposedPhysicalExtensionCodec, DefaultPhysicalProtoConverter,
    PhysicalExtensionCodec, PhysicalProtoConverterExtension,
};
use futures::stream::{self, BoxStream};
use futures::{StreamExt, TryStreamExt};
use iceberg::encryption::kms::MemoryKmsClientFactory;
use iceberg::expr::{Bind, Reference};
use iceberg::io::{FileIO, LocalFsStorageFactory};
use iceberg::memory::{MEMORY_CATALOG_WAREHOUSE, MemoryCatalogBuilder};
use iceberg::scan::{FileScanTask, FileScanTaskColumnStats, FileScanTaskDeleteFile};
use iceberg::spec::{
    DataContentType, DataFileFormat, Datum, FormatVersion, Literal, MappedField,
    NameMapping, NestedField, NullOrder, PartitionSpec, PrimitiveType, Schema,
    SortDirection, SortField, SortOrder, Struct, TableProperties, Transform, Type,
};
use iceberg::{
    Catalog, CatalogBuilder, NamespaceIdent, Runtime, TableCreation, TableIdent,
};
use iceberg_datafusion::codec::{
    FileIOCodec, FileScanTaskProviderCodec, IcebergPhysicalCodec,
};
use iceberg_datafusion::functions::functions;
use iceberg_datafusion::read::{
    EagerFileScanTaskProvider, FileScanTaskProvider, FileScanTaskProviderContext,
    IcebergDataSource,
};
use iceberg_datafusion::{
    IcebergCatalogProvider, IcebergDataFusionConfig, IcebergTableProviderFactory,
};
use iceberg_datafusion_test_tools::{
    FixtureCatalog, FixtureTable, IcebergTestHarness, create_taxi_table,
};

#[tokio::test]
async fn a_decoded_plan_matches_the_original() -> Result<()> {
    let harness = eager_harness(create_taxi_table().await?, 3).await?;
    let plan = harness
        .physical_plan(
            "SELECT pickup_date, COUNT(*) AS trips FROM taxi \
             WHERE pickup_date >= DATE '2024-01-10' GROUP BY pickup_date",
        )
        .await?;
    let codec = IcebergPhysicalCodec::new(Runtime::current());

    // The decoding session knows nothing of the table.
    let worker = SessionContext::new().task_ctx();
    let decoded = round_trip(&plan, &codec, &worker)?;

    let display = displayable(decoded.as_ref()).indent(true).to_string();
    assert_eq!(display, displayable(plan.as_ref()).indent(true).to_string());
    insta::assert_snapshot!(display, @"
    ProjectionExec: expr=[pickup_date@0 as pickup_date, count(Int64(1))@1 as trips]
      AggregateExec: mode=FinalPartitioned, gby=[pickup_date@0 as pickup_date], aggr=[count(Int64(1))]
        RepartitionExec: partitioning=Hash([pickup_date@0], 3), input_partitions=3
          AggregateExec: mode=Partial, gby=[pickup_date@0 as pickup_date], aggr=[count(Int64(1))]
            FilterExec: pickup_date@0 >= 2024-01-10
              DataSourceExec: format=iceberg, projection=[pickup_date], provider=eager, planned_files=5, predicates=[pickup_date >= 2024-01-10]
    ");
    // The display shows neither the schema's field ids nor the tasks in each group.
    let (source, decoded_source) = (scan(&plan), scan(&decoded));
    assert_eq!(decoded_source.schema(), source.schema());
    assert_eq!(file_groups(decoded_source), file_groups(source));
    Ok(())
}

#[tokio::test]
async fn each_partition_runs_alone_in_its_own_session() -> Result<()> {
    let harness = eager_harness(create_taxi_table().await?, 3).await?;
    let plan = harness
        .physical_plan("SELECT pickup_date FROM taxi")
        .await?;
    let codec = IcebergPhysicalCodec::new(Runtime::current());

    // As on a distributed engine's workers, each partition reads only its own files.
    insta::assert_snapshot!(run_each_partition_alone(&plan, &codec).await?, @"
    0: 2024-01-08 (25000), 2024-01-11 (25000), 2024-01-14 (25000)
    1: 2024-01-09 (25000), 2024-01-12 (25000)
    2: 2024-01-10 (25000), 2024-01-13 (25000)
    ");
    Ok(())
}

/// A partitioned write can hash and sort its input by `iceberg_*` functions. They
/// are encoded by name, so a worker must have them registered.
#[tokio::test]
async fn a_partitioned_writes_input_needs_the_transform_functions() -> Result<()> {
    let fixtures = FixtureCatalog::try_new().await?;
    let int = Type::Primitive(PrimitiveType::Int);
    fixtures
        .table(
            TableIdent::from_strs(["default", "t"]).unwrap(),
            Schema::builder()
                .with_fields(vec![NestedField::required(1, "id", int).into()])
                .build()
                .unwrap(),
        )
        .partition_by("id", Transform::Bucket(4))
        .property("write.distribution-mode", "hash")
        .property("write.datafusion.fanout.enabled", "false")
        .create()
        .await?;
    let catalog = IcebergCatalogProvider::catalog_builder(fixtures.catalog())
        .build()
        .await
        .unwrap();
    let harness = IcebergTestHarness::builder()
        .with_catalog("iceberg", Arc::new(catalog))
        .build()
        .await?;
    let plan = harness
        .physical_plan("INSERT INTO iceberg.default.t VALUES (1) UNION ALL VALUES (2)")
        .await?;
    let input = Arc::clone(node(&plan, "IcebergWriteExec").children()[0]);
    let codec = IcebergPhysicalCodec::new(Runtime::current());
    let worker = SessionContext::new();

    let error = round_trip(&input, &codec, &worker.task_ctx()).unwrap_err();
    insta::assert_snapshot!(error.strip_backtrace(), @"This feature is not implemented: PhysicalExtensionCodec is not provided for scalar function iceberg_bucket");

    for function in functions() {
        worker.register_udf(function.as_ref().clone());
    }
    let decoded = round_trip(&input, &codec, &worker.task_ctx())?;
    insta::assert_snapshot!(displayable(decoded.as_ref()).indent(false), @"
    SortExec: expr=[iceberg_bucket(4, id@0) ASC NULLS LAST], preserve_partitioning=[true]
      RepartitionExec: partitioning=Hash([iceberg_bucket(4, id@0)], 16), input_partitions=2
        ProjectionExec: expr=[column1@0 as id]
          UnionExec
            DataSourceExec: partitions=1, partition_sizes=[1]
            DataSourceExec: partitions=1, partition_sizes=[1]
    ");
    Ok(())
}

#[tokio::test]
async fn a_scan_with_no_files_survives_a_round_trip() -> Result<()> {
    let harness = eager_harness(create_taxi_table().await?, 3).await?;
    let plan = harness
        .physical_plan(
            "SELECT pickup_date FROM taxi WHERE pickup_date > DATE '2030-01-01'",
        )
        .await?;
    let codec = IcebergPhysicalCodec::new(Runtime::current());

    let worker = SessionContext::new().task_ctx();
    let decoded = round_trip(&plan, &codec, &worker)?;

    insta::assert_snapshot!(displayable(decoded.as_ref()).indent(true), @"
    FilterExec: pickup_date@0 > 2030-01-01
      CooperativeExec
        DataSourceExec: format=iceberg, projection=[pickup_date], provider=eager, planned_files=0
    ");
    // Engines run every partition of the stage, so empty groups must survive too.
    assert_eq!(file_groups(scan(&decoded)), file_groups(scan(&plan)));
    assert_eq!(collect(decoded, worker).await?, []);
    Ok(())
}

#[tokio::test]
async fn a_scan_keeps_its_fetch_after_a_round_trip() -> Result<()> {
    // One partition, so that the limit is pushed into the scan.
    let harness = eager_harness(create_taxi_table().await?, 1).await?;
    let plan = harness
        .physical_plan("SELECT pickup_date FROM taxi LIMIT 2")
        .await?;
    let codec = IcebergPhysicalCodec::new(Runtime::current());

    let worker = SessionContext::new().task_ctx();
    let decoded = round_trip(&plan, &codec, &worker)?;

    insta::assert_snapshot!(displayable(decoded.as_ref()).indent(true), @"
    CooperativeExec
      DataSourceExec: format=iceberg, projection=[pickup_date], provider=eager, planned_files=7, fetch=2
    ");
    Ok(())
}

#[tokio::test]
async fn a_scan_keeps_its_deletes_after_a_round_trip() -> Result<()> {
    let mut table = empty_items().await?;
    let files = table
        .append()
        .file(id_batch(vec![1, 2])?)
        .file(id_batch(vec![3, 4])?)
        .commit()
        .await?;
    table
        .delete_positions(&[(&files[0], 0), (&files[1], 0)])
        .await?;
    let harness = eager_harness(table, 1).await?;
    let plan = harness
        .physical_plan("SELECT id FROM items ORDER BY id")
        .await?;
    let codec = IcebergPhysicalCodec::new(Runtime::current());

    let worker = SessionContext::new().task_ctx();
    let decoded = round_trip(&plan, &codec, &worker)?;

    // The first row of each file is deleted.
    insta::assert_snapshot!(pretty_format_batches(&collect(decoded, worker).await?)?, @"
    +----+
    | id |
    +----+
    | 2  |
    | 4  |
    +----+
    ");
    Ok(())
}

#[tokio::test]
async fn a_decoded_scan_reads_with_the_decoding_sessions_settings() -> Result<()> {
    let mut table = empty_items().await?;
    table
        .append()
        .file(id_batch(vec![1, 2, 3, 4])?)
        .commit()
        .await?;
    let harness = eager_harness(table, 1).await?;
    let plan = harness.physical_plan("SELECT id FROM items").await?;
    let codec = IcebergPhysicalCodec::new(Runtime::current());

    // Reader settings aren't encoded: the worker's batch size applies, not the planner's.
    let worker = SessionContext::new_with_config(SessionConfig::new().with_batch_size(3))
        .task_ctx();
    let decoded = round_trip(&plan, &codec, &worker)?;

    let batches = collect(decoded, worker).await?;
    let rows: Vec<_> = batches.iter().map(RecordBatch::num_rows).collect();
    assert_eq!(rows, [3, 1]);
    Ok(())
}

/// The taxi table's tasks leave many fields empty, and iceberg-rust's serde
/// skips empty fields and converts partition values through the partition type.
/// The floats include NaN and infinity, which JSON wouldn't round-trip, and
/// -0.0 and a subnormal. The predicate uses -0.0, `IS NAN` and `IS NOT NAN`, as
/// pushed-down float filters do.
#[tokio::test]
async fn every_field_of_a_file_scan_task_survives_a_round_trip()
-> Result<(), Box<dyn Error>> {
    let schema = Arc::new(
        Schema::builder()
            .with_fields(vec![
                NestedField::optional(1, "x", Type::Primitive(PrimitiveType::Double))
                    .into(),
                NestedField::optional(2, "id", Type::Primitive(PrimitiveType::Long))
                    .into(),
            ])
            .build()?,
    );
    let partition_spec = Arc::new(
        PartitionSpec::builder(schema.clone())
            .add_partition_field("x", "x", Transform::Identity)?
            .build()?,
    );
    let x = || Reference::new("x");
    let predicate = x()
        .greater_than(Datum::double(0.1))
        .or(x().equal_to(Datum::double(-0.0)))
        .or(x().less_than(Datum::double(5e-324)))
        .or(x().is_nan())
        .and(x().is_not_nan())
        .bind(schema.clone(), true)?;
    let deletes = vec![
        FileScanTaskDeleteFile::builder()
            .with_file_path("file:///t/data/x=NaN/deletes.parquet".to_string())
            .with_file_size_in_bytes(10)
            .with_file_type(DataContentType::PositionDeletes)
            .with_file_format(DataFileFormat::Parquet)
            .with_partition_spec_id(0)
            .with_referenced_data_file(Some(
                "file:///t/data/x=NaN/data.parquet".to_string(),
            ))
            .with_content_offset(Some(4))
            .with_content_size_in_bytes(Some(6))
            .with_record_count(Some(1))
            .with_key_metadata(Some(Box::from(*b"dkey")))
            .build()?,
        FileScanTaskDeleteFile::builder()
            .with_file_path("file:///t/data/x=NaN/equality-deletes.parquet".to_string())
            .with_file_size_in_bytes(20)
            .with_file_type(DataContentType::EqualityDeletes)
            .with_file_format(DataFileFormat::Parquet)
            .with_partition_spec_id(0)
            .with_equality_ids(Some(vec![2]))
            .build()?,
    ];
    let sort_order = SortOrder::builder()
        .with_order_id(1)
        .with_sort_field(
            SortField::builder()
                .source_id(2)
                .transform(Transform::Identity)
                .direction(SortDirection::Descending)
                .null_order(NullOrder::Last)
                .build(),
        )
        .build(&schema)?;
    let column_stats = FileScanTaskColumnStats::builder()
        .with_column_sizes(HashMap::from([(1, 64)]))
        .with_value_counts(HashMap::from([(1, 10)]))
        .with_null_value_counts(HashMap::from([(1, 1)]))
        .with_nan_value_counts(HashMap::from([(1, 2)]))
        .with_lower_bounds(HashMap::from([(1, Datum::double(-0.0))]))
        .with_upper_bounds(HashMap::from([(1, Datum::double(f64::INFINITY))]))
        .build();
    let task = FileScanTask::builder()
        .with_file_size_in_bytes(100)
        .with_start(4)
        .with_length(90)
        .with_record_count(Some(10))
        .with_first_row_id(Some(1000))
        .with_data_sequence_number(Some(3))
        .with_data_file_path("file:///t/data/x=NaN/data.parquet".to_string())
        .with_data_file_format(DataFileFormat::Parquet)
        .with_schema(schema.clone())
        .with_project_field_ids(vec![1, 2])
        .with_predicate(Some(predicate))
        .with_deletes(deletes)
        .with_partition(Some(Struct::from_iter([Some(Literal::double(f64::NAN))])))
        .with_partition_spec(Some(partition_spec.clone()))
        .with_name_mapping(Some(Arc::new(NameMapping::new(vec![MappedField::new(
            Some(1),
            vec!["x".to_string(), "old_x".to_string()],
            vec![],
        )]))))
        .with_unified_partition_type(Some(Arc::new(
            partition_spec.partition_type(&schema)?,
        )))
        .with_sort_order_id(Some(1))
        .with_split_offsets(Some(vec![4, 50]))
        .with_sort_order(Some(Arc::new(sort_order)))
        .with_column_stats(Some(column_stats))
        .with_case_sensitive(false)
        .with_key_metadata(Some(Box::from(*b"key")))
        .build()?;
    let harness = eager_harness(create_taxi_table().await?, 1).await?;
    let taxi = harness
        .physical_plan("SELECT pickup_date FROM taxi")
        .await?;
    let plan =
        with_provider(&taxi, EagerFileScanTaskProvider::try_new(vec![vec![task]])?)?;
    let codec = IcebergPhysicalCodec::new(Runtime::current());

    let decoded = round_trip(&plan, &codec, &SessionContext::new().task_ctx())?;

    let (decoded, original) = (file_groups(scan(&decoded)), file_groups(scan(&plan)));
    assert_eq!(decoded, original);
    // Equality takes -0.0 for 0.0, but their debug output differs.
    let floats = |groups: &[Vec<FileScanTask>]| {
        let task = &groups[0][0];
        format!(
            "{:?} {:?} {:?}",
            task.predicate(),
            task.partition(),
            task.column_stats()
        )
    };
    assert_eq!(floats(decoded), floats(original));
    Ok(())
}

#[tokio::test]
async fn a_decoded_scan_reads_an_encrypted_table() -> Result<(), Box<dyn Error>> {
    let directory = tempfile::TempDir::new()?;
    let kms = MemoryKmsClientFactory::new();
    kms.add_master_key("master-key")?;
    let catalog = MemoryCatalogBuilder::default()
        .with_storage_factory(Arc::new(LocalFsStorageFactory))
        .with_kms_client_factory(Arc::new(kms))
        .load(
            "encrypted",
            HashMap::from([(
                MEMORY_CATALOG_WAREHOUSE.to_string(),
                format!("file://{}", directory.path().display()),
            )]),
        )
        .await?;
    let namespace = NamespaceIdent::new("default".to_string());
    catalog.create_namespace(&namespace, HashMap::new()).await?;
    let schema = Schema::builder()
        .with_fields(vec![
            NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
        ])
        .build()?;
    catalog
        .create_table(
            &namespace,
            TableCreation::builder()
                .name("items".to_string())
                .schema(schema)
                .format_version(FormatVersion::V3)
                .properties([(
                    TableProperties::PROPERTY_ENCRYPTION_KEY_ID.to_string(),
                    "master-key".to_string(),
                )])
                .build(),
        )
        .await?;
    let ctx = SessionContext::new_with_config(
        SessionConfig::new()
            .with_option_extension(IcebergDataFusionConfig::default())
            .set_bool("iceberg.execution.eager_file_planning", true)
            .with_target_partitions(1),
    );
    let provider = IcebergCatalogProvider::catalog_builder(Arc::new(catalog))
        .build()
        .await?;
    ctx.register_catalog("iceberg", Arc::new(provider));
    ctx.sql("INSERT INTO iceberg.default.items VALUES (1), (2)")
        .await?
        .collect()
        .await?;
    let plan = ctx
        .sql("SELECT id FROM iceberg.default.items ORDER BY id")
        .await?
        .create_physical_plan()
        .await?;
    // Each task carries its file's key, which is all a worker has to decrypt it.
    let encrypted: Vec<_> = file_groups(scan(&plan))
        .iter()
        .flatten()
        .map(|task| task.key_metadata().is_some())
        .collect();
    assert_eq!(encrypted, [true]);
    let codec = IcebergPhysicalCodec::new(Runtime::current());

    let worker = SessionContext::new().task_ctx();
    let decoded = round_trip(&plan, &codec, &worker)?;

    insta::assert_snapshot!(pretty_format_batches(&collect(decoded, worker).await?)?, @"
    +----+
    | id |
    +----+
    | 1  |
    | 2  |
    +----+
    ");
    Ok(())
}

#[tokio::test]
async fn a_lazy_scan_is_encoded_only_by_a_provider_codec() -> Result<()> {
    let harness = IcebergTestHarness::builder()
        .with_iceberg_table_factory(IcebergTableProviderFactory::new())
        .with_table(create_taxi_table().await?)
        .with_config_option("datafusion.execution.target_partitions", 3)
        .build()
        .await?;
    let codec = IcebergPhysicalCodec::new(Runtime::current());
    let lazy = harness.scan().await?;

    let error = codec
        .try_encode(
            Arc::clone(&lazy),
            &mut Vec::new(),
            &DefaultPhysicalProtoConverter {},
        )
        .unwrap_err();

    insta::assert_snapshot!(error, @"This feature is not implemented: A lazy Iceberg scan can't be encoded, because it lists its files when it runs. Set iceberg.execution.eager_file_planning to true to list them when the scan is planned");

    // A provider codec gets lazy scans too.
    let error = IcebergPhysicalCodec::new(Runtime::current())
        .with_file_scan_task_provider_codec(Arc::new(OneFilePerPartitionCodec))
        .try_encode(lazy, &mut Vec::new(), &DefaultPhysicalProtoConverter {})
        .unwrap_err();
    insta::assert_snapshot!(error, @"Execution error: OneFilePerPartitionCodec encodes only OneFilePerPartition");
    Ok(())
}

#[tokio::test]
async fn nodes_the_codec_does_not_encode_say_why() -> Result<()> {
    let table = create_taxi_table().await?;
    let catalog = IcebergCatalogProvider::catalog_builder(table.catalog())
        .build()
        .await?;
    let harness = IcebergTestHarness::builder()
        .with_catalog("iceberg", Arc::new(catalog))
        .build()
        .await?;
    let insert = harness
        .physical_plan(
            "INSERT INTO iceberg.default.taxi SELECT * FROM iceberg.default.taxi",
        )
        .await?;
    let snapshots = harness
        .physical_plan("SELECT * FROM iceberg.default.taxi$snapshots")
        .await?;
    let codec = IcebergPhysicalCodec::new(Runtime::current());

    let other: Arc<dyn ExecutionPlan> = Arc::new(EmptyExec::new(snapshots.schema()));
    let errors = [
        node(&insert, "DataSinkExec"),
        node(&insert, "IcebergWriteExec"),
        node(&snapshots, "DataSourceExec"),
        &other,
    ]
    .into_iter()
    .map(|node| {
        let error = codec
            .try_encode(
                Arc::clone(node),
                &mut Vec::new(),
                &DefaultPhysicalProtoConverter {},
            )
            .unwrap_err();
        format!("{}: {error}", node.name())
    })
    .collect::<Vec<_>>();

    insta::assert_snapshot!(errors.join("\n"), @"
    DataSinkExec: This feature is not implemented: An Iceberg commit can't be encoded yet
    IcebergWriteExec: This feature is not implemented: An Iceberg write can't be encoded yet
    DataSourceExec: This feature is not implemented: An Iceberg metadata table scan can't be encoded yet
    EmptyExec: This feature is not implemented: EmptyExec isn't an Iceberg plan node
    ");
    Ok(())
}

#[tokio::test]
async fn composes_with_an_engines_codec_when_placed_last() -> Result<()> {
    let harness = eager_harness(create_taxi_table().await?, 1).await?;
    let plan = harness
        .physical_plan("SELECT COUNT(pickup_date) AS trips FROM taxi")
        .await?;
    let iceberg: Arc<dyn PhysicalExtensionCodec> =
        Arc::new(IcebergPhysicalCodec::new(Runtime::current()));
    let engine: Arc<dyn PhysicalExtensionCodec> = Arc::new(EngineCodec);
    let last = ComposedPhysicalExtensionCodec::new(vec![
        Arc::clone(&engine),
        Arc::clone(&iceberg),
    ]);

    let worker = SessionContext::new().task_ctx();
    let bytes = physical_plan_to_bytes_with_extension_codec(Arc::clone(&plan), &last)?;
    let decoded = physical_plan_from_bytes_with_extension_codec(&bytes, &worker, &last)?;
    insta::assert_snapshot!(pretty_format_batches(&collect(decoded, worker).await?)?, @"
    +--------+
    | trips  |
    +--------+
    | 175000 |
    +--------+
    ");

    // A node no codec encodes fails with the last codec's error only, so the
    // Iceberg codec's reason is lost unless it is last.
    let lazy = IcebergTestHarness::builder()
        .with_iceberg_table_factory(IcebergTableProviderFactory::new())
        .with_table(create_taxi_table().await?)
        .build()
        .await?
        .scan()
        .await?;
    let first = ComposedPhysicalExtensionCodec::new(vec![iceberg, engine]);
    let errors = [&last, &first].map(|codec| {
        codec
            .try_encode(
                Arc::clone(&lazy),
                &mut Vec::new(),
                &DefaultPhysicalProtoConverter {},
            )
            .unwrap_err()
            .to_string()
    });
    insta::assert_snapshot!(errors.join("\n"), @"
    This feature is not implemented: A lazy Iceberg scan can't be encoded, because it lists its files when it runs. Set iceberg.execution.eager_file_planning to true to list them when the scan is planned
    This feature is not implemented: EngineCodec doesn't encode DataSourceExec
    ");
    Ok(())
}

#[tokio::test]
async fn a_file_io_codec_supplies_storage_access_when_decoding() -> Result<()> {
    let harness = eager_harness(create_taxi_table().await?, 1).await?;
    let plan = harness
        .physical_plan("SELECT COUNT(pickup_date) AS trips FROM taxi")
        .await?;
    let codec = IcebergPhysicalCodec::new(Runtime::current())
        .with_file_io_codec(Arc::new(LocalFileIOCodec));
    let worker = SessionContext::new().task_ctx();

    let without_file_io_codec = IcebergPhysicalCodec::new(Runtime::current());
    let error = physical_plan_from_bytes_with_extension_codec(
        &physical_plan_to_bytes_with_extension_codec(Arc::clone(&plan), &codec)?,
        &worker,
        &without_file_io_codec,
    )
    .unwrap_err();
    insta::assert_snapshot!(error, @"Execution error: The encoded Iceberg scan needs a FileIOCodec to decode its storage access");

    let decoded = round_trip(&plan, &codec, &worker)?;
    insta::assert_snapshot!(pretty_format_batches(&collect(decoded, worker).await?)?, @"
    +--------+
    | trips  |
    +--------+
    | 175000 |
    +--------+
    ");
    Ok(())
}

#[tokio::test]
async fn a_provider_codec_encodes_other_providers() -> Result<()> {
    let harness = eager_harness(create_taxi_table().await?, 1).await?;
    let eager = harness
        .physical_plan("SELECT pickup_date FROM taxi")
        .await?;
    let plan = one_file_per_partition(&eager)?;
    let codec = IcebergPhysicalCodec::new(Runtime::current())
        .with_file_scan_task_provider_codec(Arc::new(OneFilePerPartitionCodec));

    // The codec still encodes eager scans itself.
    let decoded = round_trip(&eager, &codec, &SessionContext::new().task_ctx())?;
    assert_eq!(file_groups(scan(&decoded)), file_groups(scan(&eager)));

    let without_provider_codec = IcebergPhysicalCodec::new(Runtime::current());
    let errors = [
        without_provider_codec
            .try_encode(
                Arc::clone(&plan),
                &mut Vec::new(),
                &DefaultPhysicalProtoConverter {},
            )
            .unwrap_err(),
        physical_plan_from_bytes_with_extension_codec(
            &physical_plan_to_bytes_with_extension_codec(Arc::clone(&plan), &codec)?,
            &SessionContext::new().task_ctx(),
            &without_provider_codec,
        )
        .unwrap_err(),
    ];
    insta::assert_snapshot!(errors.map(|error| error.to_string()).join("\n"), @"
    This feature is not implemented: This Iceberg scan's file scan task provider can't be encoded without a FileScanTaskProviderCodec
    Execution error: The encoded Iceberg scan needs a FileScanTaskProviderCodec to decode its files
    ");

    insta::assert_snapshot!(run_each_partition_alone(&plan, &codec).await?, @"
    0: 2024-01-08 (25000)
    1: 2024-01-09 (25000)
    2: 2024-01-10 (25000)
    3: 2024-01-11 (25000)
    4: 2024-01-12 (25000)
    5: 2024-01-13 (25000)
    6: 2024-01-14 (25000)
    ");
    Ok(())
}

#[tokio::test]
async fn a_decoded_provider_keeps_the_partition_count() -> Result<()> {
    let harness = eager_harness(create_taxi_table().await?, 1).await?;
    let plan = one_file_per_partition(
        &harness
            .physical_plan("SELECT pickup_date FROM taxi")
            .await?,
    )?;
    let codec = IcebergPhysicalCodec::new(Runtime::current())
        .with_file_scan_task_provider_codec(Arc::new(OnePartitionCodec));

    let error = round_trip(&plan, &codec, &SessionContext::new().task_ctx()).unwrap_err();

    insta::assert_snapshot!(error, @"Execution error: The Iceberg scan was planned with 7 partitions, but its provider decoded with 1");
    Ok(())
}

/// A harness over `table` whose sessions list its files while planning, into
/// `target_partitions` groups.
async fn eager_harness(
    table: FixtureTable,
    target_partitions: usize,
) -> Result<IcebergTestHarness> {
    IcebergTestHarness::builder()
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
        .with_config_option("datafusion.execution.target_partitions", target_partitions)
        .build()
        .await
}

/// Encodes `plan` with `codec`, and decodes it in `worker`'s session.
pub(super) fn round_trip(
    plan: &Arc<dyn ExecutionPlan>,
    codec: &IcebergPhysicalCodec,
    worker: &TaskContext,
) -> Result<Arc<dyn ExecutionPlan>> {
    let bytes = physical_plan_to_bytes_with_extension_codec(Arc::clone(plan), codec)?;
    physical_plan_from_bytes_with_extension_codec(&bytes, worker, codec)
}

/// Decodes `plan` and runs each of its partitions in a session of its own, as a
/// distributed engine's workers do, and returns each partition's trips per day.
async fn run_each_partition_alone(
    plan: &Arc<dyn ExecutionPlan>,
    codec: &IcebergPhysicalCodec,
) -> Result<String> {
    let mut partitions = Vec::new();
    for partition in 0..plan.output_partitioning().partition_count() {
        let worker = SessionContext::new().task_ctx();
        let decoded = round_trip(plan, codec, &worker)?;
        let batches: Vec<_> = decoded.execute(partition, worker)?.try_collect().await?;
        partitions.push(format!("{partition}: {}", trips_per_day(&batches)?));
    }
    Ok(partitions.join("\n"))
}

/// The first node in `plan` named `name`.
fn node<'a>(plan: &'a Arc<dyn ExecutionPlan>, name: &str) -> &'a Arc<dyn ExecutionPlan> {
    fn find<'a>(
        plan: &'a Arc<dyn ExecutionPlan>,
        name: &str,
    ) -> Option<&'a Arc<dyn ExecutionPlan>> {
        if plan.name() == name {
            return Some(plan);
        }
        plan.children()
            .into_iter()
            .find_map(|child| find(child, name))
    }
    find(plan, name).unwrap()
}

/// `plan`'s Iceberg scan.
fn scan(plan: &Arc<dyn ExecutionPlan>) -> &IcebergDataSource {
    node(plan, "DataSourceExec")
        .downcast_ref::<DataSourceExec>()
        .and_then(|exec| exec.data_source().downcast_ref::<IcebergDataSource>())
        .unwrap()
}

/// `plan`'s Iceberg scan, reading its files from `provider` instead.
fn with_provider(
    plan: &Arc<dyn ExecutionPlan>,
    provider: impl FileScanTaskProvider + 'static,
) -> Result<Arc<dyn ExecutionPlan>> {
    Ok(DataSourceExec::from_data_source(
        scan(plan).with_file_scan_task_provider(Arc::new(provider))?,
    ))
}

/// `plan`'s eager scan, reading one file in each partition from a
/// [`OneFilePerPartition`] instead.
fn one_file_per_partition(
    plan: &Arc<dyn ExecutionPlan>,
) -> Result<Arc<dyn ExecutionPlan>> {
    let files = file_groups(scan(plan)).concat();
    with_provider(plan, OneFilePerPartition(files))
}

/// The file scan tasks each partition of an eager scan reads.
fn file_groups(source: &IcebergDataSource) -> &[Vec<FileScanTask>] {
    (source.file_scan_task_provider() as &dyn Any)
        .downcast_ref::<EagerFileScanTaskProvider>()
        .unwrap()
        .groups()
}

/// Each `pickup_date` in `batches`, with its number of rows.
fn trips_per_day(batches: &[RecordBatch]) -> Result<String> {
    let mut trips = BTreeMap::<String, usize>::new();
    for batch in batches {
        let dates = batch.column_by_name("pickup_date").unwrap();
        for row in 0..batch.num_rows() {
            *trips.entry(array_value_to_string(dates, row)?).or_default() += 1;
        }
    }
    Ok(trips
        .iter()
        .map(|(date, trips)| format!("{date} ({trips})"))
        .collect::<Vec<_>>()
        .join(", "))
}

async fn empty_items() -> Result<FixtureTable> {
    let schema = Schema::builder()
        .with_fields(vec![
            NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
        ])
        .build()
        .unwrap();
    FixtureCatalog::try_new()
        .await?
        .table(TableIdent::from_strs(["default", "items"]).unwrap(), schema)
        .create()
        .await
}

fn id_batch(values: Vec<i64>) -> Result<RecordBatch> {
    Ok(RecordBatch::try_from_iter([(
        "id",
        Arc::new(Int64Array::from(values)) as ArrayRef,
    )])?)
}

/// Writes a marker in place of storage access, and reads local files when
/// decoding it.
#[derive(Debug)]
struct LocalFileIOCodec;

impl LocalFileIOCodec {
    const MARKER: &[u8] = b"local";
}

impl FileIOCodec for LocalFileIOCodec {
    fn try_encode(&self, _file_io: &FileIO, buf: &mut Vec<u8>) -> Result<()> {
        buf.extend_from_slice(Self::MARKER);
        Ok(())
    }

    fn try_decode(&self, buf: &[u8], _ctx: &TaskContext) -> Result<FileIO> {
        if buf != Self::MARKER {
            return exec_err!("Unexpected storage access: {buf:?}");
        }
        Ok(FileIO::new_with_fs())
    }
}

/// An engine's codec, which encodes none of the nodes here.
#[derive(Debug)]
struct EngineCodec;

impl PhysicalExtensionCodec for EngineCodec {
    fn try_decode(
        &self,
        _buf: &[u8],
        _inputs: &[Arc<dyn ExecutionPlan>],
        _ctx: &TaskContext,
        _proto_converter: &dyn PhysicalProtoConverterExtension,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        exec_err!("EngineCodec decodes nothing")
    }

    fn try_encode(
        &self,
        node: Arc<dyn ExecutionPlan>,
        _buf: &mut Vec<u8>,
        _proto_converter: &dyn PhysicalProtoConverterExtension,
    ) -> Result<()> {
        not_impl_err!("EngineCodec doesn't encode {}", node.name())
    }
}

/// Reads one file in each partition: a provider an engine supplies, which
/// [`IcebergPhysicalCodec`] can't encode itself.
#[derive(Debug)]
struct OneFilePerPartition(Vec<FileScanTask>);

impl FileScanTaskProvider for OneFilePerPartition {
    fn partitioning(&self) -> Partitioning {
        Partitioning::UnknownPartitioning(self.0.len())
    }

    fn open(
        self: Arc<Self>,
        partition: usize,
        _context: FileScanTaskProviderContext,
    ) -> Result<BoxStream<'static, Result<FileScanTask>>> {
        Ok(stream::iter([Ok(self.0[partition].clone())]).boxed())
    }
}

/// Encodes a [`OneFilePerPartition`] as its files.
#[derive(Debug)]
struct OneFilePerPartitionCodec;

impl FileScanTaskProviderCodec for OneFilePerPartitionCodec {
    fn try_encode(
        &self,
        provider: &dyn FileScanTaskProvider,
        buf: &mut Vec<u8>,
    ) -> Result<()> {
        let Some(provider) = (provider as &dyn Any).downcast_ref::<OneFilePerPartition>()
        else {
            return exec_err!(
                "OneFilePerPartitionCodec encodes only OneFilePerPartition"
            );
        };
        rmp_serde::encode::write_named(buf, &provider.0)
            .map_err(|error| exec_datafusion_err!("{error}"))
    }

    fn try_decode(
        &self,
        buf: &[u8],
        _ctx: &TaskContext,
    ) -> Result<Arc<dyn FileScanTaskProvider>> {
        let files = rmp_serde::from_slice(buf)
            .map_err(|error| exec_datafusion_err!("{error}"))?;
        Ok(Arc::new(OneFilePerPartition(files)))
    }
}

/// Decodes every provider as one empty partition, whatever was encoded.
#[derive(Debug)]
struct OnePartitionCodec;

impl FileScanTaskProviderCodec for OnePartitionCodec {
    fn try_encode(
        &self,
        provider: &dyn FileScanTaskProvider,
        buf: &mut Vec<u8>,
    ) -> Result<()> {
        OneFilePerPartitionCodec.try_encode(provider, buf)
    }

    fn try_decode(
        &self,
        _buf: &[u8],
        _ctx: &TaskContext,
    ) -> Result<Arc<dyn FileScanTaskProvider>> {
        Ok(Arc::new(EagerFileScanTaskProvider::try_new(vec![vec![]])?))
    }
}
