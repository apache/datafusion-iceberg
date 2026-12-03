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

use std::fmt::{Debug, Formatter};
use std::sync::Arc;

use async_trait::async_trait;
use datafusion::arrow::array::AsArray;
use datafusion::arrow::datatypes::SchemaRef as ArrowSchemaRef;
use datafusion::common::{exec_datafusion_err, exec_err};
use datafusion::datasource::sink::DataSink;
use datafusion::error::Result;
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::physical_plan::{DisplayAs, DisplayFormatType};
use futures::StreamExt;
use iceberg::Catalog;
use iceberg::spec::{DataFile, read_data_files_from_avro};
use iceberg::table::Table;
use iceberg::transaction::{ApplyTransactionAction, Transaction};

use super::IcebergWriteExec;
use super::exec::DATA_FILES_COL_NAME;
use crate::to_datafusion_error;

/// Commits the data files an [`IcebergWriteExec`] wrote, in one
/// [`Transaction::fast_append`].
///
/// Run it in a [`DataSinkExec`] over the write. The `DataSinkExec` outputs one
/// row holding the number of rows committed. It reads only partition 0 of its
/// input, so the write must be coalesced to one partition with a
/// [`CoalescePartitionsExec`]; the physical optimizer adds one when it is
/// missing.
///
/// [`DataSinkExec`]: datafusion::datasource::sink::DataSinkExec
/// [`CoalescePartitionsExec`]: datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec
#[derive(Debug)]
pub struct IcebergCommitSink {
    table: Table,
    catalog: Arc<dyn Catalog>,
    schema: ArrowSchemaRef,
}

impl IcebergCommitSink {
    /// Commits to `table` through `catalog`.
    pub fn new(table: Table, catalog: Arc<dyn Catalog>) -> Self {
        Self {
            table,
            catalog,
            schema: IcebergWriteExec::make_result_schema(),
        }
    }

    /// The catalog this sink commits through.
    pub fn catalog(&self) -> &Arc<dyn Catalog> {
        &self.catalog
    }

    /// The table this sink commits to, as loaded when the plan was built.
    pub fn table(&self) -> &Table {
        &self.table
    }
}

impl DisplayAs for IcebergCommitSink {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut Formatter) -> std::fmt::Result {
        let table = self.table.identifier();
        match t {
            DisplayFormatType::Default | DisplayFormatType::TreeRender => {
                write!(f, "IcebergCommitSink(table={table})")
            }
            DisplayFormatType::Verbose => {
                // The fields on one line, as `Schema`'s own display spans
                // several.
                let fields = self
                    .table
                    .metadata()
                    .current_schema()
                    .as_struct()
                    .fields()
                    .iter()
                    .map(|field| field.to_string().trim_end().to_string())
                    .collect::<Vec<_>>()
                    .join(", ");
                write!(f, "IcebergCommitSink(table={table}, schema=[{fields}])")
            }
        }
    }
}

#[async_trait]
impl DataSink for IcebergCommitSink {
    fn schema(&self) -> &ArrowSchemaRef {
        &self.schema
    }

    async fn write_all(
        &self,
        mut data: SendableRecordBatchStream,
        _context: &Arc<TaskContext>,
    ) -> Result<u64> {
        let metadata = self.table.metadata();
        let spec_id = metadata.default_partition_spec_id();
        let partition_type = metadata.default_partition_type();
        let current_schema = metadata.current_schema();
        let format_version = metadata.format_version();

        let mut data_files: Vec<DataFile> = Vec::new();
        let mut total_record_count: u64 = 0;
        while let Some(batch) = data.next().await {
            let batch = batch?;
            // Only reached in release builds, or when the input has exactly one
            // column: in debug builds, `DataSinkExec` asserts that the input's
            // column count matches the sink's before `write_all` runs.
            let payloads = batch
                .column_by_name(DATA_FILES_COL_NAME)
                .and_then(|column| column.as_binary_opt::<i64>())
                .ok_or_else(|| {
                    exec_datafusion_err!(
                        "IcebergCommitSink expects a LargeBinary '{DATA_FILES_COL_NAME}' \
                         column, as IcebergWriteExec outputs, but its input has {}",
                        batch.schema()
                    )
                })?;
            // Each value is a separate Avro container with one or more data files.
            for payload in payloads {
                let mut payload = payload.ok_or_else(|| {
                    exec_datafusion_err!(
                        "IcebergCommitSink received a null data file payload"
                    )
                })?;
                if payload.is_empty() {
                    return exec_err!(
                        "IcebergCommitSink received an empty data file payload"
                    );
                }
                let files = read_data_files_from_avro(
                    &mut payload,
                    current_schema,
                    spec_id,
                    partition_type,
                    format_version,
                )
                .map_err(to_datafusion_error)?;
                total_record_count += files.iter().map(|f| f.record_count()).sum::<u64>();
                data_files.extend(files);
            }
        }

        // An insert that wrote no files commits nothing.
        if data_files.is_empty() {
            return Ok(0);
        }

        let tx = Transaction::new(&self.table);
        tx.fast_append()
            .add_data_files(data_files)
            .apply(tx)
            .map_err(to_datafusion_error)?
            .commit(self.catalog.as_ref())
            .await
            .map_err(to_datafusion_error)?;

        Ok(total_record_count)
    }
}

#[cfg(test)]
mod tests {
    use std::error::Error;
    use std::sync::Arc;

    use datafusion::arrow::array::{ArrayRef, Int32Array, LargeBinaryArray, RecordBatch};
    use datafusion::arrow::util::pretty::pretty_format_batches;
    use datafusion::datasource::memory::MemorySourceConfig;
    use datafusion::datasource::sink::DataSinkExec;
    use datafusion::physical_plan::common::collect;
    use datafusion::physical_plan::{ExecutionPlan, displayable};
    use iceberg::TableIdent;
    use iceberg::spec::{
        DataContentType, DataFileBuilder, DataFileFormat, NestedField, PrimitiveType,
        Schema, Struct, Type, write_data_files_to_avro,
    };
    use iceberg_datafusion_test_tools::{FixtureCatalog, FixtureTable};

    use super::*;

    /// Creates the table `ns.t`, with columns `id` and `name`.
    async fn create_table() -> Result<FixtureTable, Box<dyn Error>> {
        let schema = Schema::builder()
            .with_fields(vec![
                NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int))
                    .into(),
                NestedField::required(2, "name", Type::Primitive(PrimitiveType::String))
                    .into(),
            ])
            .build()?;
        let fixtures = FixtureCatalog::try_new().await?;
        Ok(fixtures
            .table(TableIdent::from_strs(["ns", "t"])?, schema)
            .create()
            .await?)
    }

    /// One Avro container, as one write task outputs it, holding a data file
    /// of `table` for each `(path, record_count)`.
    fn payload(table: &Table, files: &[(&str, u64)]) -> Result<Vec<u8>, Box<dyn Error>> {
        let metadata = table.metadata();
        let files = files
            .iter()
            .map(|&(path, record_count)| {
                DataFileBuilder::default()
                    .content(DataContentType::Data)
                    .file_path(path.to_string())
                    .file_format(DataFileFormat::Parquet)
                    .file_size_in_bytes(1024)
                    .record_count(record_count)
                    .partition_spec_id(metadata.default_partition_spec_id())
                    .partition(Struct::empty())
                    .build()
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut payload = Vec::new();
        write_data_files_to_avro(
            &mut payload,
            files,
            metadata.default_partition_type(),
            metadata.format_version(),
        )?;
        Ok(payload)
    }

    /// A commit to `table` over a write that outputs `payloads`, one per row.
    fn commit_plan(table: &FixtureTable, payloads: &[Vec<u8>]) -> Result<DataSinkExec> {
        let schema = IcebergWriteExec::make_result_schema();
        let files = LargeBinaryArray::from_iter_values(payloads);
        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(files)])?;
        let write = MemorySourceConfig::try_new_exec(&[vec![batch]], schema, None)?;
        let sink = IcebergCommitSink::new(table.table().clone(), table.catalog());
        Ok(DataSinkExec::new(write, Arc::new(sink), None))
    }

    /// Runs `plan` and renders its output.
    async fn run(plan: &DataSinkExec) -> Result<String> {
        let batches = collect(plan.execute(0, Arc::new(TaskContext::default()))?).await?;
        Ok(pretty_format_batches(&batches)?.to_string())
    }

    /// The files of every payload, however many each holds, are committed in
    /// one snapshot, and the output counts their records.
    #[tokio::test]
    async fn test_iceberg_commit_sink() -> Result<(), Box<dyn Error>> {
        let table = create_table().await?;
        let plan = commit_plan(
            &table,
            &[
                payload(table.table(), &[("a.parquet", 100), ("b.parquet", 200)])?,
                payload(table.table(), &[("c.parquet", 300)])?,
            ],
        )?;

        insta::assert_snapshot!(run(&plan).await?, @r"
        +-------+
        | count |
        +-------+
        | 600   |
        +-------+
        ");

        let committed = table.catalog().load_table(table.ident()).await?;
        assert_eq!(committed.metadata().snapshots().count(), 1);
        let snapshot = committed.metadata().current_snapshot().unwrap();
        let manifest_list = committed.manifest_list_reader(snapshot).load().await?;
        let mut files = vec![];
        for manifest in manifest_list.entries() {
            let manifest = committed.manifest_reader().read(manifest).await?;
            for entry in manifest.entries() {
                files.push(entry.data_file().file_path().to_string());
            }
        }
        files.sort();
        assert_eq!(files, ["a.parquet", "b.parquet", "c.parquet"]);

        Ok(())
    }

    /// An insert that wrote no files outputs a count of 0 and commits nothing.
    #[tokio::test]
    async fn test_iceberg_commit_sink_empty_insert() -> Result<(), Box<dyn Error>> {
        let table = create_table().await?;
        let plan = commit_plan(&table, &[])?;

        insta::assert_snapshot!(run(&plan).await?, @r"
        +-------+
        | count |
        +-------+
        | 0     |
        +-------+
        ");

        let committed = table.catalog().load_table(table.ident()).await?;
        assert_eq!(committed.metadata().snapshots().count(), 0);

        Ok(())
    }

    /// An empty payload, which no write task outputs, fails the commit.
    #[tokio::test]
    async fn test_iceberg_commit_sink_rejects_empty_payload() -> Result<(), Box<dyn Error>>
    {
        let table = create_table().await?;
        let plan = commit_plan(&table, &[vec![]])?;

        let err = run(&plan).await.unwrap_err();
        assert_eq!(
            err.strip_backtrace(),
            "Execution error: IcebergCommitSink received an empty data file payload"
        );
        let committed = table.catalog().load_table(table.ident()).await?;
        assert_eq!(committed.metadata().snapshots().count(), 0);

        Ok(())
    }

    /// An input other than a write's output fails the commit. The input has one
    /// column, as the sink's schema does: with any other count, `DataSinkExec`'s
    /// debug assertion panics before the sink runs.
    #[tokio::test]
    async fn test_iceberg_commit_sink_rejects_wrong_input() -> Result<(), Box<dyn Error>>
    {
        let table = create_table().await?;
        let ids = Arc::new(Int32Array::from(vec![1])) as ArrayRef;
        let batch = RecordBatch::try_from_iter([("id", ids)])?;
        let input = MemorySourceConfig::try_new_exec(
            &[vec![batch.clone()]],
            batch.schema(),
            None,
        )?;
        let sink = IcebergCommitSink::new(table.table().clone(), table.catalog());
        let plan = DataSinkExec::new(input, Arc::new(sink), None);

        let err = run(&plan).await.unwrap_err();
        assert_eq!(
            err.strip_backtrace(),
            "Execution error: IcebergCommitSink expects a LargeBinary 'data_files' \
             column, as IcebergWriteExec outputs, but its input has Field { \"id\": Int32 }"
        );
        let committed = table.catalog().load_table(table.ident()).await?;
        assert_eq!(committed.metadata().snapshots().count(), 0);

        Ok(())
    }

    /// The sink shows its table, and in verbose mode the table's schema on one
    /// line.
    #[tokio::test]
    async fn test_iceberg_commit_sink_display() -> Result<(), Box<dyn Error>> {
        let table = create_table().await?;
        let plan = commit_plan(&table, &[])?;

        insta::assert_snapshot!(displayable(&plan).indent(false), @r"
        DataSinkExec: sink=IcebergCommitSink(table=ns.t)
          DataSourceExec: partitions=1, partition_sizes=[1]
        ");
        insta::assert_snapshot!(displayable(&plan).indent(true), @r"
        DataSinkExec: sink=IcebergCommitSink(table=ns.t, schema=[1: id: required int, 2: name: required string])
          DataSourceExec: partitions=1, partition_sizes=[1]
        ");

        Ok(())
    }
}
