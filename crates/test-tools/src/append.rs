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

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use datafusion::arrow::array::{Int64Array, RecordBatch, StringArray, new_null_array};
use datafusion::arrow::compute::{
    SortColumn, SortOptions, cast, lexsort_to_indices, take_record_batch,
};
use datafusion::arrow::datatypes::SchemaRef as ArrowSchemaRef;
use datafusion::common::{exec_datafusion_err, exec_err, not_impl_err};
use datafusion::error::Result;
use datafusion::parquet::file::properties::WriterProperties;
use iceberg::arrow::{RecordBatchPartitionSplitter, schema_to_arrow_schema};
use iceberg::spec::{
    DataContentType, DataFile, DataFileFormat, FormatVersion, MAIN_BRANCH,
    ManifestListWriter, ManifestWriterBuilder, NullOrder, Operation, Schema, Snapshot,
    SnapshotSummaryCollector, SortDirection, SortOrder, Summary, TableMetadata,
    Transform, UNASSIGNED_SEQUENCE_NUMBER,
};
use iceberg::writer::base_writer::position_delete_writer::{
    PositionDeleteFileWriterBuilder, position_delete_schema,
};
use iceberg::writer::file_writer::ParquetWriterBuilder;
use iceberg::writer::file_writer::location_generator::{
    DefaultFileNameGenerator, DefaultLocationGenerator,
};
use iceberg::writer::file_writer::rolling_writer::RollingFileWriterBuilder;
use iceberg::writer::{IcebergWriter, IcebergWriterBuilder};

use crate::FixtureTable;
use crate::error::df_err;

/// One commit that adds data files, started by [`FixtureTable::append`].
///
/// Each [`Append::file`] becomes exactly one Parquet data file, so tests
/// control how rows are laid out across files. [`Append::commit`] adds them
/// all in one snapshot on top of the current one. Snapshots are numbered 1,
/// 2, 3, ..., unlike iceberg-rust's `fast_append`, which picks random ids, so
/// that tests can show snapshot ids. Only adds data files: no deletes, and
/// format version 2 only.
pub struct Append<'a> {
    table: &'a mut FixtureTable,
    writer_properties: WriterProperties,
    files: Vec<RecordBatch>,
}

impl<'a> Append<'a> {
    pub(crate) fn new(table: &'a mut FixtureTable) -> Self {
        Self {
            table,
            writer_properties: WriterProperties::default(),
            files: Vec::new(),
        }
    }

    /// Sets the properties every data file of this commit is written with.
    pub fn writer_properties(mut self, writer_properties: WriterProperties) -> Self {
        self.writer_properties = writer_properties;
        self
    }

    /// Adds one data file containing `batch`.
    ///
    /// Columns are matched to the table's by name and cast to its types.
    /// Columns of the table that `batch` lacks are null. If the table has a
    /// sort order, the rows are written in that order and the file records
    /// it, so a row's position in the file can differ from its position in
    /// `batch`. `batch` must have at least one row, and on a partitioned table
    /// every row must belong to the same partition.
    pub fn file(mut self, batch: RecordBatch) -> Self {
        self.files.push(batch);
        self
    }

    /// Writes the data files and commits them as a new snapshot of the main
    /// branch. Returns the data files in the order they were added.
    pub async fn commit(self) -> Result<Vec<DataFile>> {
        let table = self.table.table();
        let metadata = table.metadata();
        if metadata.format_version() != FormatVersion::V2 {
            return not_impl_err!("fixtures only append to format version 2 tables");
        }
        let file_io = table.file_io();
        let schema = metadata.current_schema().clone();
        let partition_spec = metadata.default_partition_spec().clone();
        let arrow_schema = Arc::new(schema_to_arrow_schema(&schema).map_err(df_err)?);
        let snapshot_id = next_snapshot_id(metadata);

        let splitter = if partition_spec.is_unpartitioned() {
            None
        } else {
            Some(
                RecordBatchPartitionSplitter::try_new_with_computed_values(
                    schema.clone(),
                    partition_spec.clone(),
                )
                .map_err(df_err)?,
            )
        };
        let writer_builder = RollingFileWriterBuilder::new(
            ParquetWriterBuilder::new(self.writer_properties, schema.clone()),
            // Never roll over, so that each batch is written to one file.
            usize::MAX,
            file_io.clone(),
            DefaultLocationGenerator::new(metadata).map_err(df_err)?,
            DefaultFileNameGenerator::new(
                format!("{snapshot_id}"),
                None,
                DataFileFormat::Parquet,
            ),
        );
        let sort_order = metadata.default_sort_order();
        let mut data_files = Vec::with_capacity(self.files.len());
        for batch in self.files {
            if batch.num_rows() == 0 {
                return exec_err!("a data file needs at least one row");
            }
            let batch = sort(conform(&batch, &arrow_schema)?, &schema, sort_order)?;
            let partition_key = match &splitter {
                None => None,
                Some(splitter) => {
                    let mut partitions = splitter.split(&batch).map_err(df_err)?;
                    if partitions.len() != 1 {
                        return exec_err!(
                            "the rows of a data file must belong to one partition, \
                             but they belong to {}",
                            partitions.len()
                        );
                    }
                    Some(partitions.remove(0).0)
                }
            };
            // Built here rather than by iceberg-rust's `DataFileWriter`, which
            // can't record a sort order:
            // https://github.com/apache/iceberg-rust/issues/3884
            let mut writer = writer_builder.build();
            writer.write(&partition_key, &batch).await.map_err(df_err)?;
            for mut data_file in writer.close().await.map_err(df_err)? {
                data_file.content(DataContentType::Data);
                if let Some(key) = &partition_key {
                    data_file
                        .partition(key.data().clone())
                        .partition_spec_id(key.spec().spec_id());
                }
                if !sort_order.is_unsorted() {
                    let order_id = i32::try_from(sort_order.order_id).map_err(|_| {
                        exec_datafusion_err!(
                            "sort order id {} doesn't fit in an int",
                            sort_order.order_id
                        )
                    })?;
                    data_file.sort_order_id(order_id);
                }
                data_files.push(data_file.build().map_err(|e| {
                    exec_datafusion_err!("failed to build a data file: {e}")
                })?);
            }
        }

        self.table
            .commit_files(&data_files, Operation::Append)
            .await?;
        Ok(data_files)
    }
}

impl FixtureTable {
    /// Commits one shared position-delete file for an unpartitioned V2 table.
    /// Each pair identifies a zero-based row in a previously appended file.
    pub async fn delete_positions(
        &mut self,
        rows: &[(&DataFile, i64)],
    ) -> Result<DataFile> {
        let table = self.table();
        let metadata = table.metadata();
        if metadata.format_version() != FormatVersion::V2
            || !metadata.default_partition_spec().is_unpartitioned()
        {
            return not_impl_err!(
                "fixture position deletes require an unpartitioned V2 table"
            );
        }
        if rows.is_empty()
            || rows
                .iter()
                .any(|(file, pos)| *pos < 0 || *pos as u64 >= file.record_count())
        {
            return exec_err!("expected at least one valid position to delete");
        }
        let mut rows: Vec<_> = rows
            .iter()
            .map(|(file, pos)| (file.file_path(), *pos))
            .collect();
        rows.sort_unstable();
        let (paths, positions): (Vec<_>, Vec<_>) = rows.into_iter().unzip();
        let schema = position_delete_schema();
        let batch = RecordBatch::try_new(
            Arc::new(schema_to_arrow_schema(&schema).map_err(df_err)?),
            vec![
                Arc::new(StringArray::from(paths)),
                Arc::new(Int64Array::from(positions)),
            ],
        )?;
        let mut writer =
            PositionDeleteFileWriterBuilder::new(RollingFileWriterBuilder::new(
                ParquetWriterBuilder::new(WriterProperties::default(), schema),
                usize::MAX,
                table.file_io().clone(),
                DefaultLocationGenerator::new(metadata).map_err(df_err)?,
                DefaultFileNameGenerator::new(
                    format!("deletes-{}", next_snapshot_id(metadata)),
                    None,
                    DataFileFormat::Parquet,
                ),
            ))
            .build(None)
            .await
            .map_err(df_err)?;
        writer.write(batch).await.map_err(df_err)?;
        let files = writer.close().await.map_err(df_err)?;
        let Ok([delete]) = <[DataFile; 1]>::try_from(files) else {
            return exec_err!("expected one position-delete file");
        };
        self.commit_files(std::slice::from_ref(&delete), Operation::Delete)
            .await?;
        Ok(delete)
    }

    async fn commit_files(
        &mut self,
        files: &[DataFile],
        operation: Operation,
    ) -> Result<()> {
        let table = self.table();
        let metadata = table.metadata();
        let file_io = table.file_io();
        let schema = metadata.current_schema().clone();
        let partition_spec = metadata.default_partition_spec().clone();
        let snapshot_id = next_snapshot_id(metadata);
        let parent_snapshot_id = metadata.current_snapshot_id();
        let sequence_number = metadata.next_sequence_number();
        let builder = ManifestWriterBuilder::new(
            file_io
                .new_output(format!(
                    "{}/metadata/snap-{snapshot_id}-m0.avro",
                    metadata.location()
                ))
                .map_err(df_err)?,
            Some(snapshot_id),
            schema.clone(),
            partition_spec.as_ref().clone(),
        );
        let mut manifest_writer = if operation == Operation::Delete {
            builder.build_v2_deletes()
        } else {
            builder.build_v2_data()
        };
        let mut summary = SnapshotSummaryCollector::default();
        for data_file in files {
            manifest_writer
                .add_file(data_file.clone(), UNASSIGNED_SEQUENCE_NUMBER)
                .map_err(df_err)?;
            summary.add_file(data_file, schema.clone(), partition_spec.clone());
        }
        let mut manifests = vec![
            manifest_writer
                .write_manifest_file()
                .await
                .map_err(df_err)?,
        ];
        if let Some(parent) = metadata.current_snapshot() {
            let parent_manifests = table
                .manifest_list_reader(parent)
                .load()
                .await
                .map_err(df_err)?;
            manifests.extend(parent_manifests.entries().iter().cloned());
        }

        let manifest_list =
            format!("{}/metadata/snap-{snapshot_id}.avro", metadata.location());
        let mut manifest_list_writer = ManifestListWriter::v2(
            file_io
                .new_output(&manifest_list)
                .map_err(df_err)?
                .writer()
                .await
                .map_err(df_err)?,
            snapshot_id,
            parent_snapshot_id,
            sequence_number,
        );
        manifest_list_writer
            .add_manifests(manifests.into_iter())
            .map_err(df_err)?;
        manifest_list_writer.close().await.map_err(df_err)?;

        let snapshot = Snapshot::builder()
            .with_snapshot_id(snapshot_id)
            .with_parent_snapshot_id(parent_snapshot_id)
            .with_sequence_number(sequence_number)
            .with_timestamp_ms(now_ms())
            .with_manifest_list(manifest_list)
            .with_summary(Summary {
                operation,
                additional_properties: with_totals(
                    summary.build(),
                    metadata.current_snapshot().map(|parent| parent.summary()),
                ),
            })
            .with_schema_id(schema.schema_id())
            .build();
        let metadata = metadata
            .clone()
            .into_builder(Some(self.metadata_location()?.to_string()))
            .set_branch_snapshot(snapshot, MAIN_BRANCH)
            .map_err(df_err)?
            .build()
            .map_err(df_err)?
            .metadata;
        self.commit(metadata).await
    }
}

fn next_snapshot_id(metadata: &TableMetadata) -> i64 {
    metadata
        .snapshots()
        .map(|s| s.snapshot_id())
        .max()
        .unwrap_or(0)
        + 1
}

/// Returns `batch` laid out as `schema`: its columns matched by name, put in
/// schema order, cast to the schema's types and tagged with its field ids.
/// Missing columns are null.
///
/// The partition splitter and the Parquet encoder read columns by position,
/// and the writer matches them to the table's by field id, so batches must
/// have exactly this layout. This lets tests pass any batch instead.
fn conform(batch: &RecordBatch, schema: &ArrowSchemaRef) -> Result<RecordBatch> {
    if let Some(extra) = batch
        .schema()
        .fields()
        .iter()
        .find(|field| schema.field_with_name(field.name()).is_err())
    {
        return exec_err!("the table has no column {}", extra.name());
    }
    let columns = schema
        .fields()
        .iter()
        .map(|field| match batch.column_by_name(field.name()) {
            Some(column) => cast(column, field.data_type()),
            None => Ok(new_null_array(field.data_type(), batch.num_rows())),
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(RecordBatch::try_new(schema.clone(), columns)?)
}

/// Returns `batch` with its rows in `sort_order`.
fn sort(
    batch: RecordBatch,
    schema: &Schema,
    sort_order: &SortOrder,
) -> Result<RecordBatch> {
    if sort_order.is_unsorted() {
        return Ok(batch);
    }
    let columns = sort_order
        .fields
        .iter()
        .map(|field| {
            if field.transform != Transform::Identity {
                return not_impl_err!("fixtures only sort by identity transforms");
            }
            let values = schema
                .as_struct()
                .field_by_id(field.source_id)
                .and_then(|source| batch.column_by_name(&source.name))
                .ok_or_else(|| {
                    exec_datafusion_err!(
                        "cannot sort by field {}: not a top-level column",
                        field.source_id
                    )
                })?;
            Ok(SortColumn {
                values: values.clone(),
                options: Some(SortOptions {
                    descending: field.direction == SortDirection::Descending,
                    nulls_first: field.null_order == NullOrder::First,
                }),
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let indices = lexsort_to_indices(&columns, None)?;
    Ok(take_record_batch(&batch, &indices)?)
}

/// The `total-*` summary properties paired with the `added-*` ones they accumulate.
const TOTALS: [(&str, &str); 6] = [
    ("total-data-files", "added-data-files"),
    ("total-delete-files", "added-delete-files"),
    ("total-records", "added-records"),
    ("total-files-size", "added-files-size"),
    ("total-position-deletes", "added-position-deletes"),
    ("total-equality-deletes", "added-equality-deletes"),
];

/// Adds the table totals to a commit's summary `properties`: the `parent` snapshot's
/// totals plus what the commit adds.
///
/// iceberg-rust's transactions add these, but `SnapshotSummaryCollector` doesn't and the
/// function that does isn't public. Readers use them as table statistics, e.g. for the
/// row count and size of a scan.
fn with_totals(
    mut properties: HashMap<String, String>,
    parent: Option<&Summary>,
) -> HashMap<String, String> {
    fn value(properties: &HashMap<String, String>, key: &str) -> u64 {
        properties
            .get(key)
            .and_then(|value| value.parse().ok())
            .unwrap_or(0)
    }
    for (total, added) in TOTALS {
        let previous =
            parent.map_or(0, |parent| value(&parent.additional_properties, total));
        let total_value = previous + value(&properties, added);
        properties.insert(total.to_string(), total_value.to_string());
    }
    properties
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_millis() as i64)
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use datafusion::arrow::array::{AsArray, Int32Array, RecordBatch, StringArray};
    use datafusion::arrow::datatypes::{
        DataType, Field, Int32Type, Schema as ArrowSchema,
    };
    use datafusion::error::{DataFusionError, Result};
    use futures::TryStreamExt;
    use iceberg::TableIdent;
    use iceberg::spec::{
        Manifest, NestedField, NullOrder, PrimitiveType, Schema, SortDirection,
        SortField, SortOrder, StructType, Transform, Type,
    };
    use iceberg::transaction::{ApplyTransactionAction, Transaction};

    use super::sort;
    use crate::error::df_err;
    use crate::{FixtureCatalog, FixtureTable};

    async fn create_table(fixtures: &FixtureCatalog) -> Result<FixtureTable> {
        let schema = Schema::builder()
            .with_fields(vec![
                NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int))
                    .into(),
                NestedField::optional(
                    2,
                    "category",
                    Type::Primitive(PrimitiveType::String),
                )
                .into(),
            ])
            .build()
            .map_err(df_err)?;
        fixtures
            .table(TableIdent::from_strs(["ns", "t"]).map_err(df_err)?, schema)
            .partition_by("category", Transform::Identity)
            .create()
            .await
    }

    fn batch(ids: Vec<i32>, categories: Vec<&str>) -> RecordBatch {
        let schema = ArrowSchema::new(vec![
            Field::new("category", DataType::Utf8, false),
            Field::new("id", DataType::Int32, false),
        ]);
        RecordBatch::try_new(
            Arc::new(schema),
            vec![
                Arc::new(StringArray::from(categories)),
                Arc::new(Int32Array::from(ids)),
            ],
        )
        .unwrap()
    }

    async fn scanned_ids(table: &FixtureTable) -> Result<Vec<i32>> {
        let batches: Vec<_> = table
            .table()
            .scan()
            .select(["id"])
            .build()
            .map_err(df_err)?
            .to_arrow(Default::default())
            .await
            .map_err(df_err)?
            .try_collect()
            .await
            .map_err(df_err)?;
        let mut ids: Vec<_> = batches
            .iter()
            .flat_map(|batch| {
                batch
                    .column(0)
                    .as_primitive::<Int32Type>()
                    .values()
                    .to_vec()
            })
            .collect();
        ids.sort_unstable();
        Ok(ids)
    }

    #[tokio::test]
    async fn numbers_snapshots_and_keeps_earlier_files() -> Result<()> {
        let fixtures = FixtureCatalog::try_new().await?;
        let mut table = create_table(&fixtures).await?;
        let files = table
            .append()
            .file(batch(vec![1, 2], vec!["a", "a"]))
            .file(batch(vec![3], vec!["b"]))
            .commit()
            .await?;
        assert_eq!(files.len(), 2);
        assert!(files[0].file_path().contains("/data/category=a/1-"));
        assert_eq!(files[0].sort_order_id(), None);
        table
            .append()
            .file(batch(vec![4], vec!["a"]))
            .commit()
            .await?;

        let metadata = table.table().metadata();
        assert_eq!(metadata.current_snapshot_id(), Some(2));
        assert_eq!(
            metadata.snapshot_by_id(2).unwrap().parent_snapshot_id(),
            Some(1)
        );
        assert_eq!(scanned_ids(&table).await?, vec![1, 2, 3, 4]);
        let summary = &metadata
            .current_snapshot()
            .unwrap()
            .summary()
            .additional_properties;
        assert_eq!(summary["total-records"], "4");
        assert_eq!(summary["total-data-files"], "3");

        // The catalog serves the committed table.
        let loaded = fixtures
            .catalog()
            .load_table(table.ident())
            .await
            .map_err(df_err)?;
        assert_eq!(loaded.metadata_location(), Some(table.metadata_location()?));
        Ok(())
    }

    #[tokio::test]
    async fn rejects_a_file_spanning_partitions() -> Result<()> {
        let fixtures = FixtureCatalog::try_new().await?;
        let mut table = create_table(&fixtures).await?;
        let error = table
            .append()
            .file(batch(vec![1, 2], vec!["a", "b"]))
            .commit()
            .await
            .unwrap_err();
        assert!(matches!(error, DataFusionError::Execution(_)), "{error}");
        assert!(table.table().metadata().current_snapshot().is_none());
        Ok(())
    }

    #[tokio::test]
    async fn matches_columns_by_name() -> Result<()> {
        let fixtures = FixtureCatalog::try_new().await?;
        let mut table = create_table(&fixtures).await?;
        let unknown = RecordBatch::try_from_iter([(
            "nope",
            Arc::new(Int32Array::from(vec![1])) as _,
        )])?;
        let error = table.append().file(unknown).commit().await.unwrap_err();
        assert!(
            error.to_string().contains("the table has no column nope"),
            "{error}"
        );

        // A missing optional column is null, so the file is in the null partition.
        let ids_only = RecordBatch::try_from_iter([(
            "id",
            Arc::new(Int32Array::from(vec![7])) as _,
        )])?;
        let files = table.append().file(ids_only).commit().await?;
        assert!(
            files[0].file_path().contains("/category=null/"),
            "{}",
            files[0].file_path()
        );
        assert_eq!(scanned_ids(&table).await?, vec![7]);
        Ok(())
    }

    #[tokio::test]
    async fn rejects_an_empty_file() -> Result<()> {
        let fixtures = FixtureCatalog::try_new().await?;
        let mut table = create_table(&fixtures).await?;
        let error = table
            .append()
            .file(batch(vec![], vec![]))
            .file(batch(vec![1], vec!["a"]))
            .commit()
            .await
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("a data file needs at least one row"),
            "{error}"
        );
        assert!(table.table().metadata().current_snapshot().is_none());
        Ok(())
    }

    #[tokio::test]
    async fn leaves_sequence_numbers_to_be_inherited() -> Result<()> {
        let fixtures = FixtureCatalog::try_new().await?;
        let mut table = create_table(&fixtures).await?;
        table
            .append()
            .file(batch(vec![1], vec!["a"]))
            .commit()
            .await?;

        // Read the manifest's raw bytes, since loading it through the
        // manifest list fills in the inherited sequence numbers.
        let iceberg_table = table.table();
        let snapshot = iceberg_table.metadata().current_snapshot().unwrap();
        let manifests = iceberg_table
            .manifest_list_reader(snapshot)
            .load()
            .await
            .map_err(df_err)?;
        let manifest_file = &manifests.entries()[0];
        assert_eq!(manifest_file.sequence_number, 1);
        let bytes = iceberg_table
            .file_io()
            .new_input(&manifest_file.manifest_path)
            .map_err(df_err)?
            .read()
            .await
            .map_err(df_err)?;
        let manifest = Manifest::parse_avro(&bytes).map_err(df_err)?;
        for entry in manifest.entries() {
            assert_eq!(entry.sequence_number(), None);
            assert_eq!(entry.file_sequence_number, None);
        }
        Ok(())
    }

    #[tokio::test]
    async fn sorts_and_records_the_table_sort_order() -> Result<()> {
        let fixtures = FixtureCatalog::try_new().await?;
        let schema = Schema::builder()
            .with_fields(vec![
                NestedField::optional(1, "id", Type::Primitive(PrimitiveType::Int))
                    .into(),
                NestedField::optional(
                    2,
                    "category",
                    Type::Primitive(PrimitiveType::String),
                )
                .into(),
            ])
            .build()
            .map_err(df_err)?;
        let mut table = fixtures
            .table(TableIdent::from_strs(["ns", "t"]).map_err(df_err)?, schema)
            .sort_by("category", SortDirection::Ascending, NullOrder::First)
            .sort_by("id", SortDirection::Descending, NullOrder::Last)
            .create()
            .await?;
        let ids =
            Int32Array::from(vec![Some(1), Some(2), None, Some(5), Some(3), Some(4)]);
        let categories = StringArray::from(vec![
            Some("b"),
            Some("a"),
            Some("b"),
            Some("a"),
            Some("b"),
            None,
        ]);
        let files = table
            .append()
            .file(RecordBatch::try_from_iter([
                ("id", Arc::new(ids) as _),
                ("category", Arc::new(categories) as _),
            ])?)
            .commit()
            .await?;
        assert_eq!(files[0].sort_order_id(), Some(1));

        // One file, so the scan returns its rows in the order they were written.
        let batches: Vec<_> = table
            .table()
            .scan()
            .build()
            .map_err(df_err)?
            .to_arrow(Default::default())
            .await
            .map_err(df_err)?
            .try_collect()
            .await
            .map_err(df_err)?;
        let ids = batches[0].column(0).as_primitive::<Int32Type>();
        let categories = batches[0].column(1).as_string::<i32>();
        assert_eq!(
            categories.iter().zip(ids.iter()).collect::<Vec<_>>(),
            vec![
                (None, Some(4)),
                (Some("a"), Some(5)),
                (Some("a"), Some(2)),
                (Some("b"), Some(3)),
                (Some("b"), Some(1)),
                (Some("b"), None),
            ]
        );
        Ok(())
    }

    #[test]
    fn rejects_a_sort_order_with_a_transform() -> Result<()> {
        let schema = Schema::builder()
            .with_fields(vec![
                NestedField::optional(1, "id", Type::Primitive(PrimitiveType::Int))
                    .into(),
            ])
            .build()
            .map_err(df_err)?;
        let sort_order = SortOrder::builder()
            .with_order_id(1)
            .with_sort_field(
                SortField::builder()
                    .source_id(1)
                    .transform(Transform::Bucket(4))
                    .direction(SortDirection::Ascending)
                    .null_order(NullOrder::First)
                    .build(),
            )
            .build(&schema)
            .map_err(df_err)?;
        let batch = RecordBatch::try_from_iter([(
            "id",
            Arc::new(Int32Array::from(vec![2, 1])) as _,
        )])?;
        let error = sort(batch, &schema, &sort_order).unwrap_err();
        assert!(error.to_string().contains("identity transforms"), "{error}");
        Ok(())
    }

    #[tokio::test]
    async fn rejects_a_sort_order_on_a_missing_column() -> Result<()> {
        let fixtures = FixtureCatalog::try_new().await?;
        let schema = Schema::builder()
            .with_fields(vec![
                NestedField::optional(1, "id", Type::Primitive(PrimitiveType::Int))
                    .into(),
            ])
            .build()
            .map_err(df_err)?;
        let Err(error) = fixtures
            .table(TableIdent::from_strs(["ns", "t"]).map_err(df_err)?, schema)
            .sort_by("missing", SortDirection::Ascending, NullOrder::First)
            .create()
            .await
        else {
            panic!("created a table sorted by a missing column");
        };
        assert!(error.to_string().contains("no such column"), "{error}");
        Ok(())
    }

    #[tokio::test]
    async fn rejects_a_sort_order_on_a_nested_field() -> Result<()> {
        let fixtures = FixtureCatalog::try_new().await?;
        let point = StructType::new(vec![
            NestedField::optional(3, "x", Type::Primitive(PrimitiveType::Int)).into(),
        ]);
        let schema = Schema::builder()
            .with_fields(vec![
                NestedField::optional(1, "x", Type::Primitive(PrimitiveType::Int)).into(),
                NestedField::optional(2, "point", Type::Struct(point)).into(),
            ])
            .build()
            .map_err(df_err)?;
        let mut table = fixtures
            .table(TableIdent::from_strs(["ns", "t"]).map_err(df_err)?, schema)
            .sort_by("point.x", SortDirection::Ascending, NullOrder::First)
            .create()
            .await?;
        let error = table
            .append()
            .file(RecordBatch::try_from_iter([(
                "x",
                Arc::new(Int32Array::from(vec![2, 1])) as _,
            )])?)
            .commit()
            .await
            .unwrap_err();
        assert!(
            error.to_string().contains("not a top-level column"),
            "{error}"
        );
        Ok(())
    }

    #[tokio::test]
    async fn refuses_to_overwrite_a_change_made_through_the_catalog() -> Result<()> {
        let fixtures = FixtureCatalog::try_new().await?;
        let mut table = create_table(&fixtures).await?;
        table
            .append()
            .file(batch(vec![1], vec!["a"]))
            .commit()
            .await?;

        let catalog = fixtures.catalog();
        let tx = Transaction::new(table.table());
        let tx = tx
            .update_table_properties()
            .set("changed".to_string(), "elsewhere".to_string())
            .apply(tx)
            .map_err(df_err)?;
        let changed = tx.commit(catalog.as_ref()).await.map_err(df_err)?;

        let error = table
            .append()
            .file(batch(vec![2], vec!["a"]))
            .commit()
            .await
            .unwrap_err();
        assert!(
            error.to_string().contains("changed in the catalog"),
            "{error}"
        );
        let loaded = catalog.load_table(table.ident()).await.map_err(df_err)?;
        assert_eq!(loaded.metadata_location(), changed.metadata_location());
        Ok(())
    }
}
