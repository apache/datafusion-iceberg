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
use std::str::FromStr;
use std::sync::Arc;

use datafusion::arrow::array::{ArrayRef, LargeBinaryArray, RecordBatch};
use datafusion::arrow::buffer::{Buffer, OffsetBuffer};
use datafusion::arrow::datatypes::{
    DataType, Field, Schema as ArrowSchema, SchemaRef as ArrowSchemaRef,
};
use datafusion::common::{
    internal_err, not_impl_err, plan_datafusion_err, plan_err,
    tree_node::TreeNodeRecursion,
};
use datafusion::error::DataFusionError;
use datafusion::error::Result;
use datafusion::execution::memory_pool::MemoryConsumer;
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::physical_expr::expressions::col;
use datafusion::physical_expr::{
    Distribution, EquivalenceProperties, LexRequirement, OrderingRequirements,
    Partitioning, PhysicalExpr, PhysicalSortRequirement,
};
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties,
    InputDistributionRequirements, PlanProperties, execute_input_stream,
};
use futures::StreamExt;
use iceberg::arrow::{FieldMatchMode, PROJECTED_PARTITION_VALUE_COLUMN};
use iceberg::spec::{
    DataFile, DataFileFormat, FormatVersion, StructType, Transform,
    write_data_files_to_avro,
};
use iceberg::table::Table;
use iceberg::writer::base_writer::data_file_writer::DataFileWriterBuilder;
use iceberg::writer::file_writer::ParquetWriterBuilder;
use iceberg::writer::file_writer::location_generator::{
    DefaultFileNameGenerator, DefaultLocationGenerator,
};
use iceberg::writer::file_writer::rolling_writer::RollingFileWriterBuilder;
use uuid::Uuid;

use super::memory::{TrackedParquetWriterBuilder, WriterMemory};
use super::task_writer::TaskWriter;
use crate::to_datafusion_error;

pub(crate) const DATA_FILES_COL_NAME: &str = "data_files";

enum WriteDistributionMode {
    None,
    Hash,
}

impl FromStr for WriteDistributionMode {
    type Err = DataFusionError;

    fn from_str(value: &str) -> Result<Self> {
        match value.to_ascii_lowercase().as_str() {
            "none" => Ok(Self::None),
            // Range uses partition grouping until the writer supports the table's sort order.
            "hash" | "range" => Ok(Self::Hash),
            _ => plan_err!(
                "Invalid Iceberg write.distribution-mode '{value}', expected 'none', 'hash', or 'range'"
            ),
        }
    }
}

/// Writes Iceberg data files in parallel, one task per input partition.
/// Each task emits Avro-encoded file descriptors for
/// [`IcebergCommitSink`](super::IcebergCommitSink) in the `data_files` column.
#[derive(Debug)]
pub struct IcebergWriteExec {
    table: Table,
    input: Arc<dyn ExecutionPlan>,
    result_schema: ArrowSchemaRef,
    plan_properties: Arc<PlanProperties>,
    required_distribution: Distribution,
    required_ordering: Option<OrderingRequirements>,
}

impl IcebergWriteExec {
    /// Builds a writer for the rows of `input` using the partition spec and
    /// write properties of `table`.
    ///
    /// Input columns are matched by name. Partitioned tables also need the
    /// `_partition` column added by [`project_with_partition`](super::project_with_partition).
    /// On these tables, `hash` and `range` distribution require all rows for
    /// each Iceberg partition to reach one write task. Disabling fanout requires
    /// each task's input to be sorted by partition key.
    ///
    /// DataFusion's physical optimizer enforces these requirements. For direct
    /// execution, the caller must supply an input that already satisfies them.
    /// A plan codec can rebuild the writer from the planned table and optimized child.
    ///
    /// # Errors
    ///
    /// Planning fails if a partitioned input lacks `_partition` or a write
    /// property has an invalid value. `write.datafusion.fanout.enabled` accepts
    /// `true` and `false`. `write.distribution-mode` accepts `none`, `hash`,
    /// and `range` (case-insensitive).
    pub fn try_new(table: Table, input: Arc<dyn ExecutionPlan>) -> Result<Self> {
        let (required_distribution, required_ordering) =
            Self::partition_requirements(&table, &input)?;
        let plan_properties =
            Self::compute_properties(&input, Self::make_result_schema());

        Ok(Self {
            table,
            input,
            result_schema: Self::make_result_schema(),
            plan_properties,
            required_distribution,
            required_ordering,
        })
    }

    /// The table this node writes to, as loaded when the node was planned.
    pub fn table(&self) -> &Table {
        &self.table
    }

    fn partition_requirements(
        table: &Table,
        input: &Arc<dyn ExecutionPlan>,
    ) -> Result<(Distribution, Option<OrderingRequirements>)> {
        let metadata = table.metadata();
        // `execute` reads the property again to pick the writer; reading it
        // here reports an invalid value at planning.
        let fanout = metadata
            .table_properties()
            .write_datafusion_fanout_enabled()
            .map_err(to_datafusion_error)?;
        let mode = metadata
            .properties()
            .get("write.distribution-mode")
            .map_or(Ok(WriteDistributionMode::None), |mode| mode.parse())?;
        let spec = metadata.default_partition_spec();
        if spec.is_unpartitioned() {
            return Ok((Distribution::UnspecifiedDistribution, None));
        }
        let input_schema = input.schema();
        let partition = col(PROJECTED_PARTITION_VALUE_COLUMN, &input_schema).map_err(|_| {
            plan_datafusion_err!(
                "Writing partitioned table {} requires a '{PROJECTED_PARTITION_VALUE_COLUMN}' column; add it with project_with_partition",
                table.identifier()
            )
        })?;
        // An identity field is its source column, so DataFusion can reuse an
        // existing hash exchange or local ordering on that column. Non-void transforms
        // and nested sources are represented by the projected Iceberg tuple.
        let sources = metadata.current_schema().as_struct();
        let mut keys: Vec<_> = spec
            .fields()
            .iter()
            .filter(|field| field.transform == Transform::Identity)
            .filter_map(|field| sources.field_by_id(field.source_id))
            .filter_map(|source| col(&source.name, &input_schema).ok())
            .collect();
        // A void field is always null and needs no distribution or ordering key.
        let non_void_fields = spec
            .fields()
            .iter()
            .filter(|field| field.transform != Transform::Void)
            .count();
        if keys.len() < non_void_fields {
            keys.push(partition);
        }
        let ordering = if fanout {
            None
        } else {
            // The clustered writer needs equal keys together in either direction.
            LexRequirement::new(
                keys.iter()
                    .cloned()
                    .map(|key| PhysicalSortRequirement::new(key, None)),
            )
            .map(Into::into)
        };
        let distribution = match mode {
            WriteDistributionMode::None => Distribution::UnspecifiedDistribution,
            WriteDistributionMode::Hash => Distribution::KeyPartitioned(keys),
        };
        Ok((distribution, ordering))
    }

    fn compute_properties(
        input: &Arc<dyn ExecutionPlan>,
        schema: ArrowSchemaRef,
    ) -> Arc<PlanProperties> {
        Arc::new(PlanProperties::new(
            EquivalenceProperties::new(schema),
            Partitioning::UnknownPartitioning(
                input.output_partitioning().partition_count(),
            ),
            EmissionType::Final,
            Boundedness::Bounded,
        ))
    }

    // Each row holds one Avro container, amortizing its schema over all files from a task.
    fn make_result_batch(
        data_files: Vec<DataFile>,
        partition_type: &StructType,
        format_version: FormatVersion,
    ) -> Result<RecordBatch> {
        if data_files.is_empty() {
            return Ok(RecordBatch::new_empty(Self::make_result_schema()));
        }

        let mut buffer = Vec::new();
        write_data_files_to_avro(&mut buffer, data_files, partition_type, format_version)
            .map_err(to_datafusion_error)?;
        let files_array = Arc::new(LargeBinaryArray::new(
            OffsetBuffer::from_lengths([buffer.len()]),
            Buffer::from_vec(buffer),
            None,
        )) as ArrayRef;

        RecordBatch::try_new(Self::make_result_schema(), vec![files_array]).map_err(|e| {
            DataFusionError::ArrowError(
                Box::new(e),
                Some("Failed to make result batch".to_string()),
            )
        })
    }

    /// The schema of this node's output, which
    /// [`IcebergCommitSink`](super::IcebergCommitSink) reads.
    pub(crate) fn make_result_schema() -> ArrowSchemaRef {
        Arc::new(ArrowSchema::new(vec![Field::new(
            DATA_FILES_COL_NAME,
            DataType::LargeBinary,
            false,
        )]))
    }
}

impl DisplayAs for IcebergWriteExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut Formatter) -> std::fmt::Result {
        match t {
            DisplayFormatType::Default => {
                write!(f, "IcebergWriteExec: table={}", self.table.identifier())
            }
            DisplayFormatType::Verbose => {
                write!(
                    f,
                    "IcebergWriteExec: table={}, result_schema={:?}",
                    self.table.identifier(),
                    self.result_schema
                )
            }
            DisplayFormatType::TreeRender => {
                write!(f, "IcebergWriteExec: table={}", self.table.identifier())
            }
        }
    }
}

impl ExecutionPlan for IcebergWriteExec {
    fn name(&self) -> &str {
        "IcebergWriteExec"
    }

    fn input_distribution_requirements(&self) -> InputDistributionRequirements {
        InputDistributionRequirements::new(vec![self.required_distribution.clone()])
    }

    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        vec![matches!(
            self.required_distribution,
            Distribution::KeyPartitioned(_)
        )]
    }

    fn required_input_ordering(&self) -> Vec<Option<OrderingRequirements>> {
        vec![self.required_ordering.clone()]
    }

    fn maintains_input_order(&self) -> Vec<bool> {
        // Maintains ordering in the sense that the written file will reflect the ordering of the input.
        vec![true; self.children().len()]
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.plan_properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if children.len() != 1 {
            return internal_err!(
                "IcebergWriteExec expects exactly one child, but provided {}",
                children.len()
            );
        }

        Ok(Arc::new(Self::try_new(
            self.table.clone(),
            Arc::clone(&children[0]),
        )?))
    }

    /// Executes the write operation for the given partition.
    ///
    /// This function:
    /// 1. Sets up a data file writer based on the table's configuration
    /// 2. Processes input data from the child execution plan
    /// 3. Writes the data to files using the configured writer
    /// 4. Returns a stream containing information about the written data files
    ///
    /// The output of this function is a stream of record batches with the following structure:
    ///
    /// ```text
    /// +------------------+
    /// | data_files       |
    /// +------------------+
    /// | Avro bytes       |  <- Avro container holding the task's data files
    /// +------------------+
    /// ```
    ///
    /// Each row contains an Avro container with the data files written by this task.
    /// Tasks that write no files return an empty batch.
    ///
    /// This output can be used by a subsequent operation to commit the added files to the table.
    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let partition_type = self.table.metadata().default_partition_type().clone();
        let format_version = self.table.metadata().format_version();

        // Get typed table properties
        let table_props = self.table.metadata().table_properties();

        // Check data file format
        let write_format_default = table_props
            .write_format_default()
            .map_err(to_datafusion_error)?;
        let file_format = DataFileFormat::from_str(&write_format_default)
            .map_err(to_datafusion_error)?;
        if file_format != DataFileFormat::Parquet {
            return not_impl_err!(
                "File format {file_format} is not supported for insert_into yet!"
            );
        }

        // Build the writer from the already-parsed table properties so it honors
        // `write.parquet.*` settings (e.g. CDC). Arrow batches flowing through
        // DataFusion carry no field-id metadata, so match fields by name.
        let mut parquet_file_writer_builder =
            ParquetWriterBuilder::from_table_properties(
                &table_props,
                self.table.metadata().current_schema().clone(),
            )
            .map_err(to_datafusion_error)?
            .with_match_mode(FieldMatchMode::Name);
        if let Some(encryption_manager) = self.table.encryption_manager() {
            parquet_file_writer_builder = parquet_file_writer_builder
                .with_encryption_manager(encryption_manager.clone());
        }
        let target_file_size = table_props
            .write_target_file_size_bytes()
            .map_err(to_datafusion_error)?;

        let file_io = self.table.file_io().clone();
        // todo location_gen and file_name_gen should be configurable
        let location_generator = DefaultLocationGenerator::new(self.table.metadata())
            .map_err(to_datafusion_error)?;
        // todo filename prefix/suffix should be configurable
        let file_name_generator =
            DefaultFileNameGenerator::new(Uuid::now_v7().to_string(), None, file_format);
        let memory = WriterMemory::default();
        let rolling_writer_builder = RollingFileWriterBuilder::new(
            TrackedParquetWriterBuilder::new(parquet_file_writer_builder, memory.clone()),
            target_file_size,
            file_io,
            location_generator,
            file_name_generator,
        );
        let data_file_writer_builder = DataFileWriterBuilder::new(rolling_writer_builder);

        // Create TaskWriter
        let fanout_enabled = table_props
            .write_datafusion_fanout_enabled()
            .map_err(to_datafusion_error)?;
        let schema = self.table.metadata().current_schema().clone();
        let partition_spec = self.table.metadata().default_partition_spec().clone();
        let task_writer = TaskWriter::try_new(
            data_file_writer_builder,
            fanout_enabled,
            schema.clone(),
            partition_spec,
        )?;

        // Get input data
        let data = execute_input_stream(
            Arc::clone(&self.input),
            self.input.schema(), // input schema may have projected column `_partition`
            partition,
            Arc::clone(&context),
        )?;
        let reservation = MemoryConsumer::new(format!("IcebergWriteExec[{partition}]"))
            .register(context.memory_pool());

        // Create write stream
        let stream = futures::stream::once(async move {
            let mut task_writer = task_writer;
            let mut input_stream = data;

            while let Some(batch) = input_stream.next().await {
                let batch = batch?;
                task_writer.write(batch).await?;
                reservation.try_resize(memory.bytes())?;
            }

            let data_files = task_writer.close().await?;

            Self::make_result_batch(data_files, &partition_type, format_version)
        })
        .boxed();

        Ok(Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&self.result_schema),
            stream,
        )))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::fmt::{Debug, Formatter};
    use std::sync::Arc;

    use datafusion::arrow::array::{ArrayRef, Int32Array, RecordBatch, StringArray};
    use datafusion::arrow::datatypes::{
        DataType, Field, Schema as ArrowSchema, SchemaRef as ArrowSchemaRef,
    };
    use datafusion::error::Result;
    use datafusion::execution::{SendableRecordBatchStream, TaskContext};
    use datafusion::physical_expr::{EquivalenceProperties, Partitioning};
    use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
    use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
    use datafusion::physical_plan::{
        DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties,
    };
    use futures::{StreamExt, stream};
    use iceberg::memory::{MEMORY_CATALOG_WAREHOUSE, MemoryCatalogBuilder};
    use iceberg::spec::{
        DataContentType, DataFileBuilder, DataFileFormat, Literal, NestedField,
        PrimitiveType, Schema, Struct, Type, read_data_files_from_avro,
    };
    use iceberg::{
        Catalog, CatalogBuilder, Error, ErrorKind, MemoryCatalog, NamespaceIdent,
        Result as IcebergResult, TableCreation,
    };
    use parquet::arrow::PARQUET_FIELD_ID_META_KEY;
    use tempfile::TempDir;

    use super::*;

    /// A simple execution plan that returns a predefined set of record batches
    struct MockExecutionPlan {
        schema: ArrowSchemaRef,
        batches: Vec<RecordBatch>,
        properties: Arc<PlanProperties>,
    }

    impl MockExecutionPlan {
        fn new(schema: ArrowSchemaRef, batches: Vec<RecordBatch>) -> Self {
            let properties = Arc::new(PlanProperties::new(
                EquivalenceProperties::new(schema.clone()),
                Partitioning::UnknownPartitioning(1),
                EmissionType::Final,
                Boundedness::Bounded,
            ));

            Self {
                schema,
                batches,
                properties,
            }
        }
    }

    impl Debug for MockExecutionPlan {
        fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
            write!(f, "MockExecutionPlan")
        }
    }

    impl DisplayAs for MockExecutionPlan {
        fn fmt_as(&self, t: DisplayFormatType, f: &mut Formatter) -> std::fmt::Result {
            match t {
                DisplayFormatType::Default
                | DisplayFormatType::Verbose
                | DisplayFormatType::TreeRender => {
                    write!(f, "MockExecutionPlan")
                }
            }
        }
    }

    impl ExecutionPlan for MockExecutionPlan {
        fn name(&self) -> &str {
            "MockExecutionPlan"
        }

        fn properties(&self) -> &Arc<PlanProperties> {
            &self.properties
        }

        fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
            vec![]
        }

        fn apply_expressions(
            &self,
            _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
        ) -> Result<TreeNodeRecursion> {
            Ok(TreeNodeRecursion::Continue)
        }

        fn with_new_children(
            self: Arc<Self>,
            _children: Vec<Arc<dyn ExecutionPlan>>,
        ) -> Result<Arc<dyn ExecutionPlan>> {
            Ok(self)
        }

        fn execute(
            &self,
            _partition: usize,
            _context: Arc<TaskContext>,
        ) -> Result<SendableRecordBatchStream> {
            let batches = self.batches.clone();
            let stream = stream::iter(batches.into_iter().map(Ok));
            Ok(Box::pin(RecordBatchStreamAdapter::new(
                self.schema.clone(),
                stream.boxed(),
            )))
        }
    }

    /// Helper function to create a temporary directory and return its path
    fn temp_path() -> String {
        let temp_dir = TempDir::new().unwrap();
        temp_dir.path().to_str().unwrap().to_string()
    }

    /// Helper function to create a memory catalog
    async fn get_iceberg_catalog() -> MemoryCatalog {
        MemoryCatalogBuilder::default()
            .load(
                "memory",
                HashMap::from([(MEMORY_CATALOG_WAREHOUSE.to_string(), temp_path())]),
            )
            .await
            .unwrap()
    }

    /// Helper function to create a test table schema
    fn get_test_schema() -> IcebergResult<Schema> {
        Schema::builder()
            .with_schema_id(0)
            .with_fields(vec![
                NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int))
                    .into(),
                NestedField::required(2, "name", Type::Primitive(PrimitiveType::String))
                    .into(),
            ])
            .build()
    }

    /// Helper function to create a table creation
    fn get_table_creation(
        location: impl ToString,
        name: impl ToString,
        schema: Schema,
    ) -> TableCreation {
        TableCreation::builder()
            .location(location.to_string())
            .name(name.to_string())
            .properties(HashMap::new())
            .schema(schema)
            .build()
    }

    #[test]
    fn test_float_partition_metadata_roundtrip() {
        let schema = Schema::builder()
            .with_fields(vec![
                NestedField::optional(1, "f", Type::Primitive(PrimitiveType::Float))
                    .into(),
            ])
            .build()
            .unwrap();
        let files: Vec<_> = [
            Some(123.456_f32),
            Some(f32::NAN),
            Some(f32::INFINITY),
            Some(f32::NEG_INFINITY),
            None,
        ]
        .into_iter()
        .enumerate()
        .map(|(i, value)| {
            DataFileBuilder::default()
                .content(DataContentType::Data)
                .file_path(format!("memory://data/{i}.parquet"))
                .file_format(DataFileFormat::Parquet)
                .file_size_in_bytes(1024)
                .record_count(1)
                .partition(Struct::from_iter([value.map(Literal::float)]))
                .build()
                .unwrap()
        })
        .collect();
        let batch = IcebergWriteExec::make_result_batch(
            files.clone(),
            schema.as_struct(),
            FormatVersion::V2,
        )
        .unwrap();
        assert_eq!(batch.num_rows(), 1);
        let mut payload = batch
            .column(0)
            .as_any()
            .downcast_ref::<LargeBinaryArray>()
            .unwrap()
            .value(0);
        let decoded = read_data_files_from_avro(
            &mut payload,
            &schema,
            0,
            schema.as_struct(),
            FormatVersion::V2,
        )
        .unwrap();
        assert_eq!(decoded, files);
    }

    #[tokio::test]
    async fn test_iceberg_write_exec() -> Result<(), Box<dyn std::error::Error>> {
        // 1. Set up test environment
        let iceberg_catalog = get_iceberg_catalog().await;
        let namespace = NamespaceIdent::new("test_namespace".to_string());

        // Create namespace
        iceberg_catalog
            .create_namespace(&namespace, HashMap::new())
            .await?;

        // Create schema
        let schema = get_test_schema()?;

        // Create table
        let table_name = "test_table";
        let table_location = temp_path();
        let creation = get_table_creation(table_location, table_name, schema);
        let table = iceberg_catalog.create_table(&namespace, creation).await?;

        // 2. Create test data
        let arrow_schema =
            Arc::new(ArrowSchema::new(vec![
                Field::new("id", DataType::Int32, false).with_metadata(HashMap::from([
                    (PARQUET_FIELD_ID_META_KEY.to_string(), "1".to_string()),
                ])),
                Field::new("name", DataType::Utf8, false).with_metadata(HashMap::from([
                    (PARQUET_FIELD_ID_META_KEY.to_string(), "2".to_string()),
                ])),
            ]));

        let id_array = Arc::new(Int32Array::from(vec![1, 2, 3])) as ArrayRef;
        let name_array =
            Arc::new(StringArray::from(vec!["Alice", "Bob", "Charlie"])) as ArrayRef;

        let batch =
            RecordBatch::try_new(arrow_schema.clone(), vec![id_array, name_array])
                .map_err(|e| {
                    Error::new(
                        ErrorKind::Unexpected,
                        format!("Failed to create record batch: {e}"),
                    )
                })?;

        // 3. Create mock input execution plan
        let input_plan = Arc::new(MockExecutionPlan::new(
            arrow_schema.clone(),
            vec![batch.clone()],
        ));

        // 4. Create IcebergWriteExec
        let write_exec = IcebergWriteExec::try_new(table.clone(), input_plan)?;

        // 5. Execute the plan
        let task_ctx = Arc::new(TaskContext::default());
        let stream = write_exec.execute(0, task_ctx).map_err(|e| {
            Error::new(
                ErrorKind::Unexpected,
                format!("Failed to execute plan: {e}"),
            )
        })?;

        // Collect the results
        let mut results = vec![];
        let mut stream = stream;
        while let Some(batch) = stream.next().await {
            results.push(batch.map_err(|e| {
                Error::new(ErrorKind::Unexpected, format!("Failed to get batch: {e}"))
            })?);
        }

        // 6. Verify the results
        assert_eq!(results.len(), 1, "Expected one result batch");
        let result_batch = &results[0];

        // Check schema
        assert_eq!(
            result_batch.schema().as_ref(),
            &ArrowSchema::new(vec![Field::new(
                DATA_FILES_COL_NAME,
                DataType::LargeBinary,
                false
            )])
        );

        // Check data
        assert_eq!(result_batch.num_rows(), 1, "Expected one data file");

        // Get the Avro container
        let mut data_files_avro = result_batch
            .column(0)
            .as_any()
            .downcast_ref::<LargeBinaryArray>()
            .expect("Expected LargeBinaryArray")
            .value(0);

        // Deserialize the Avro container
        let partition_type = table.metadata().default_partition_type();
        let spec_id = table.metadata().default_partition_spec_id();
        let schema = table.metadata().current_schema();

        let data_files = read_data_files_from_avro(
            &mut data_files_avro,
            schema,
            spec_id,
            partition_type,
            table.metadata().format_version(),
        )
        .expect("Failed to deserialize Avro data files");
        assert_eq!(data_files.len(), 1);
        let data_file = &data_files[0];

        // Verify data file properties
        assert_eq!(
            data_file.record_count(),
            3,
            "Expected 3 records in the data file"
        );
        assert!(
            data_file.file_size_in_bytes() > 0,
            "File size should be greater than 0"
        );
        assert_eq!(
            data_file.file_format(),
            DataFileFormat::Parquet,
            "Expected Parquet file format"
        );

        // Verify column statistics
        assert!(
            data_file.column_sizes().get(&1).unwrap() > &0,
            "Column 1 size should be greater than 0"
        );
        assert!(
            data_file.column_sizes().get(&2).unwrap() > &0,
            "Column 2 size should be greater than 0"
        );

        assert_eq!(
            *data_file.value_counts().get(&1).unwrap(),
            3,
            "Expected 3 values for column 1"
        );
        assert_eq!(
            *data_file.value_counts().get(&2).unwrap(),
            3,
            "Expected 3 values for column 2"
        );

        // Verify lower and upper bounds
        assert!(
            data_file.lower_bounds().contains_key(&1)
                || data_file.lower_bounds().contains_key(&2),
            "Expected lower bounds to contain at least one column"
        );
        assert!(
            data_file.upper_bounds().contains_key(&1)
                || data_file.upper_bounds().contains_key(&2),
            "Expected upper bounds to contain at least one column"
        );

        // Check that the file path exists
        let file_path = data_file.file_path();
        assert!(!file_path.is_empty(), "File path should not be empty");

        // 7. Verify the file exists
        let file_io = table.file_io();
        assert!(file_io.exists(file_path).await?, "Data file should exist");

        Ok(())
    }

    #[tokio::test]
    async fn test_iceberg_write_exec_advertises_result_schema()
    -> Result<(), Box<dyn std::error::Error>> {
        let iceberg_catalog = get_iceberg_catalog().await;
        let namespace = NamespaceIdent::new("test_namespace".to_string());
        iceberg_catalog
            .create_namespace(&namespace, HashMap::new())
            .await?;
        let creation = get_table_creation(temp_path(), "test_table", get_test_schema()?);
        let table = iceberg_catalog.create_table(&namespace, creation).await?;

        let table_schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("name", DataType::Utf8, false),
        ]));
        let input = Arc::new(MockExecutionPlan::new(table_schema.clone(), vec![]));

        let write_exec = IcebergWriteExec::try_new(table, input)?;

        assert_eq!(
            write_exec.schema().as_ref(),
            &ArrowSchema::new(vec![Field::new(
                DATA_FILES_COL_NAME,
                DataType::LargeBinary,
                false
            )]),
            "IcebergWriteExec should advertise the data_files schema, not the table schema"
        );

        let mut stream = write_exec.execute(0, Arc::new(TaskContext::default()))?;
        let batch = stream.next().await.unwrap()?;
        assert_eq!(batch.num_rows(), 0);
        assert_eq!(batch.schema(), write_exec.schema());

        Ok(())
    }
}
