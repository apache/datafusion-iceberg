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
use std::path::{Path, PathBuf};
use std::sync::Arc;

use datafusion::arrow::array::{ArrayRef, Int32Array, RecordBatch, StringArray};
use datafusion::arrow::datatypes::{DataType, Field, Schema as ArrowSchema};
use datafusion::catalog::CatalogProvider;
use datafusion::prelude::{SessionConfig, SessionContext};
use datafusion_sqllogictest::DataFusion;
use iceberg::encryption::kms::MemoryKmsClientFactory;
use iceberg::memory::{MEMORY_CATALOG_WAREHOUSE, MemoryCatalogBuilder};
use iceberg::spec::{
    NestedField, PrimitiveType, Schema, TableProperties, Transform, Type,
    UnboundPartitionField, UnboundPartitionSpec,
};
use iceberg::transaction::AddColumn;
use iceberg::{Catalog, CatalogBuilder, NamespaceIdent, TableCreation, TableIdent};
use iceberg_datafusion::{
    IcebergCatalogProvider, IcebergDataFusionConfig, IcebergTableProvider,
};
use iceberg_datafusion_test_tools::{FixtureCatalog, FixtureTable, create_taxi_table};
use indicatif::ProgressBar;

use crate::engine::{DatafusionCatalogConfig, EngineRunner, run_slt_with_runner};
use crate::error::Result;

const TEST_MASTER_KEY_ID: &str = "test-master-key";

pub struct DataFusionEngine {
    test_data_path: PathBuf,
    session_context: SessionContext,
    /// Keeps the files of the `taxi` table, if the schedule asked for it.
    _taxi: Option<FixtureTable>,
    /// Keeps the files of the schema-evolution fixture tables, if the schedule asked for them.
    _schema_evolution: Option<FixtureCatalog>,
}

#[async_trait::async_trait]
impl EngineRunner for DataFusionEngine {
    async fn run_slt_file(&mut self, path: &Path) -> Result<()> {
        let ctx = self.session_context.clone();
        let testdata = self.test_data_path.clone();

        let runner = sqllogictest::Runner::new({
            move || {
                let ctx = ctx.clone();
                let testdata = testdata.clone();
                async move {
                    // Everything here is owned; no `self` capture.
                    Ok(DataFusion::new(ctx, testdata, ProgressBar::new(100)))
                }
            }
        });

        run_slt_with_runner(runner, path).await
    }
}

impl DataFusionEngine {
    pub async fn new(
        catalog_config: Option<DatafusionCatalogConfig>,
        taxi: bool,
        schema_evolution: bool,
    ) -> Result<Self> {
        let session_config = SessionConfig::new()
            .with_target_partitions(4)
            .with_information_schema(true)
            .with_option_extension(IcebergDataFusionConfig::default());
        let ctx = SessionContext::new_with_config(session_config);
        ctx.register_catalog(
            "default",
            Self::create_catalog(catalog_config.as_ref()).await?,
        );
        let taxi = if taxi {
            Some(Self::register_taxi_table(&ctx).await?)
        } else {
            None
        };
        let schema_evolution = if schema_evolution {
            Some(Self::register_schema_evolution_tables(&ctx).await?)
        } else {
            None
        };

        Ok(Self {
            test_data_path: PathBuf::from("testdata"),
            session_context: ctx,
            _taxi: taxi,
            _schema_evolution: schema_evolution,
        })
    }

    /// Registers the test tools' Taxi table as `taxi`, in DataFusion's default
    /// catalog, as a detached table.
    async fn register_taxi_table(ctx: &SessionContext) -> anyhow::Result<FixtureTable> {
        let taxi = create_taxi_table().await?;
        let provider = IcebergTableProvider::from_table(taxi.table().clone(), None)?;
        ctx.register_table("taxi", Arc::new(provider))?;
        Ok(taxi)
    }

    /// Registers four tables in DataFusion's default catalog whose schemas
    /// changed after their last write, with no write since:
    /// - `column_added`: optional column `c` added
    /// - `column_dropped`: column `dropped` deleted
    /// - `column_readded`: column `val` deleted and added back under the same name
    /// - `column_renamed`: column `old_name` renamed to `new_name`
    async fn register_schema_evolution_tables(
        ctx: &SessionContext,
    ) -> anyhow::Result<FixtureCatalog> {
        let fixtures = FixtureCatalog::try_new().await?;
        let ids: ArrayRef = Arc::new(Int32Array::from(vec![1, 2, 3]));
        let names: ArrayRef =
            Arc::new(StringArray::from(vec!["alice", "bob", "charlie"]));
        let old_values: ArrayRef =
            Arc::new(StringArray::from(vec!["old1", "old2", "old3"]));

        let mut added = create_populated_table(
            &fixtures,
            "column_added",
            &[("id", &ids), ("name", &names)],
        )
        .await?;
        added
            .update_schema(|u| {
                u.add_column(AddColumn::optional(
                    "c",
                    Type::Primitive(PrimitiveType::String),
                ))
            })
            .await?;

        let mut dropped = create_populated_table(
            &fixtures,
            "column_dropped",
            &[("id", &ids), ("name", &names), ("dropped", &old_values)],
        )
        .await?;
        dropped
            .update_schema(|u| u.delete_column("dropped"))
            .await?;

        let mut readded = create_populated_table(
            &fixtures,
            "column_readded",
            &[("id", &ids), ("name", &names), ("val", &old_values)],
        )
        .await?;
        readded.update_schema(|u| u.delete_column("val")).await?;
        readded
            .update_schema(|u| {
                u.add_column(AddColumn::optional(
                    "val",
                    Type::Primitive(PrimitiveType::String),
                ))
            })
            .await?;

        let mut renamed = create_populated_table(
            &fixtures,
            "column_renamed",
            &[("id", &ids), ("old_name", &names)],
        )
        .await?;
        renamed.rename_column("old_name", "new_name").await?;

        for table in [added, dropped, readded, renamed] {
            let provider = IcebergTableProvider::from_catalog(
                fixtures.catalog(),
                table.ident().clone(),
            )
            .await?;
            ctx.register_table(table.ident().name(), Arc::new(provider))?;
        }
        Ok(fixtures)
    }

    async fn create_catalog(
        _catalog_config: Option<&DatafusionCatalogConfig>,
    ) -> anyhow::Result<Arc<dyn CatalogProvider>> {
        // TODO: Use catalog_config to load different catalog types via iceberg-catalog-loader
        // See: https://github.com/apache/iceberg-rust/issues/1780
        let kms_factory = MemoryKmsClientFactory::new();
        kms_factory.add_master_key(TEST_MASTER_KEY_ID)?;

        let catalog = MemoryCatalogBuilder::default()
            .with_kms_client_factory(Arc::new(kms_factory))
            .load(
                "memory",
                HashMap::from([(
                    MEMORY_CATALOG_WAREHOUSE.to_string(),
                    "memory://".to_string(),
                )]),
            )
            .await?;

        // Create a test namespace for INSERT INTO tests
        let namespace = NamespaceIdent::new("default".to_string());
        catalog.create_namespace(&namespace, HashMap::new()).await?;

        // Create partitioned test table (unpartitioned tables are now created via SQL)
        Self::create_partitioned_table(&catalog, &namespace).await?;
        Self::create_binary_table(&catalog, &namespace).await?;
        Self::create_encrypted_table(&catalog, &namespace).await?;

        Ok(Arc::new(
            IcebergCatalogProvider::catalog_builder(Arc::new(catalog))
                .build()
                .await?,
        ))
    }

    /// Create a partitioned test table with id, category, and value columns
    /// Partitioned by category using identity transform
    /// TODO: this can be removed when we support CREATE EXTERNAL TABLE
    async fn create_partitioned_table(
        catalog: &impl Catalog,
        namespace: &NamespaceIdent,
    ) -> anyhow::Result<()> {
        let schema = Schema::builder()
            .with_fields(vec![
                NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int))
                    .into(),
                NestedField::required(
                    2,
                    "category",
                    Type::Primitive(PrimitiveType::String),
                )
                .into(),
                NestedField::optional(3, "value", Type::Primitive(PrimitiveType::String))
                    .into(),
            ])
            .build()?;

        let partition_spec = UnboundPartitionSpec::builder()
            .with_spec_id(0)
            .add_partition_field(
                UnboundPartitionField::builder()
                    .source_ids(vec![2])
                    .name("category")
                    .transform(Transform::Identity)
                    .build()?,
            )?
            .build();

        catalog
            .create_table(
                namespace,
                TableCreation::builder()
                    .name("test_partitioned_table".to_string())
                    .schema(schema)
                    .partition_spec(partition_spec)
                    .build(),
            )
            .await?;

        Ok(())
    }

    /// Create a test table with binary type column
    /// Used for testing binary predicate pushdown
    /// TODO: this can be removed when we support CREATE TABLE
    async fn create_binary_table(
        catalog: &impl Catalog,
        namespace: &NamespaceIdent,
    ) -> anyhow::Result<()> {
        let schema = Schema::builder()
            .with_fields(vec![
                NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int))
                    .into(),
                NestedField::optional(2, "data", Type::Primitive(PrimitiveType::Binary))
                    .into(),
            ])
            .build()?;

        catalog
            .create_table(
                namespace,
                TableCreation::builder()
                    .name("test_binary_table".to_string())
                    .schema(schema)
                    .build(),
            )
            .await?;

        Ok(())
    }

    async fn create_encrypted_table(
        catalog: &impl Catalog,
        namespace: &NamespaceIdent,
    ) -> anyhow::Result<()> {
        let schema = Schema::builder()
            .with_fields(vec![
                NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int))
                    .into(),
                NestedField::optional(2, "name", Type::Primitive(PrimitiveType::String))
                    .into(),
            ])
            .build()?;

        catalog
            .create_table(
                namespace,
                TableCreation::builder()
                    .name("test_encrypted_round_trip".to_string())
                    .schema(schema)
                    .format_version(iceberg::spec::FormatVersion::V3)
                    .properties([(
                        TableProperties::PROPERTY_ENCRYPTION_KEY_ID.to_string(),
                        TEST_MASTER_KEY_ID.to_string(),
                    )])
                    .build(),
            )
            .await?;

        Ok(())
    }
}

async fn create_populated_table(
    fixtures: &FixtureCatalog,
    name: &str,
    columns: &[(&str, &ArrayRef)],
) -> anyhow::Result<FixtureTable> {
    let mut iceberg_fields = Vec::with_capacity(columns.len());
    let mut arrow_fields = Vec::with_capacity(columns.len());
    let mut arrays = Vec::with_capacity(columns.len());
    for (idx, (col_name, array)) in columns.iter().enumerate() {
        let field_id = i32::try_from(idx + 1)?;
        let (iceberg_type, required) = match array.data_type() {
            DataType::Int32 => (Type::Primitive(PrimitiveType::Int), true),
            DataType::Utf8 => (Type::Primitive(PrimitiveType::String), false),
            other => anyhow::bail!("unsupported fixture column type: {other}"),
        };
        iceberg_fields
            .push(NestedField::new(field_id, *col_name, iceberg_type, required).into());
        arrow_fields.push(Field::new(*col_name, array.data_type().clone(), !required));
        arrays.push(Arc::clone(array));
    }
    let schema = Schema::builder().with_fields(iceberg_fields).build()?;
    let batch = RecordBatch::try_new(Arc::new(ArrowSchema::new(arrow_fields)), arrays)?;
    let mut table = fixtures
        .table(TableIdent::from_strs(["default", name])?, schema)
        .create()
        .await?;
    table.append().file(batch).commit().await?;
    Ok(table)
}
