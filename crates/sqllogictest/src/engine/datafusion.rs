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

use datafusion::catalog::CatalogProvider;
use datafusion::prelude::{SessionConfig, SessionContext};
use datafusion_sqllogictest::DataFusion;
use iceberg::encryption::kms::MemoryKmsClientFactory;
use iceberg::io::LocalFsStorageFactory;
use iceberg::memory::{MEMORY_CATALOG_WAREHOUSE, MemoryCatalogBuilder};
use iceberg::spec::{
    NestedField, PrimitiveType, Schema, TableProperties, Transform, Type,
    UnboundPartitionField, UnboundPartitionSpec,
};
use iceberg::{Catalog, CatalogBuilder, NamespaceIdent, TableCreation};
use iceberg_datafusion::{IcebergCatalogProvider, IcebergDataFusionConfig};
use indicatif::ProgressBar;
use tempfile::TempDir;

use crate::engine::codec_round_trip::CodecRoundTrip;
use crate::engine::{
    DatafusionCatalogConfig, EngineRunner, ExecutionMode, run_slt_with_runner,
};
use crate::error::Result;

const TEST_MASTER_KEY_ID: &str = "test-master-key";

pub struct DataFusionEngine {
    test_data_path: PathBuf,
    session_context: SessionContext,
    mode: ExecutionMode,
    /// Where the catalog writes, deleted with the engine. On disk rather than in
    /// memory, because in-memory files don't survive the codec: a scan decoded in
    /// [`ExecutionMode::CodecRoundTrip`] gets an empty in-memory store. Both modes
    /// use it, so that their runs differ only in how plans run.
    _warehouse: TempDir,
}

#[async_trait::async_trait]
impl EngineRunner for DataFusionEngine {
    async fn run_slt_file(&mut self, path: &Path) -> Result<()> {
        let ctx = self.session_context.clone();
        let testdata = self.test_data_path.clone();

        match self.mode {
            ExecutionMode::Local => {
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
            ExecutionMode::CodecRoundTrip => {
                let runner = sqllogictest::Runner::new(move || {
                    let ctx = ctx.clone();
                    async move { Ok(CodecRoundTrip::new(ctx)) }
                });
                run_slt_with_runner(runner, path).await
            }
        }
    }
}

impl DataFusionEngine {
    pub async fn new(
        catalog_config: Option<DatafusionCatalogConfig>,
        mode: ExecutionMode,
    ) -> Result<Self> {
        let mut session_config = SessionConfig::new()
            .with_target_partitions(4)
            .with_information_schema(true);
        if mode == ExecutionMode::CodecRoundTrip {
            // The codec only encodes scans that list their files while planning.
            let mut iceberg = IcebergDataFusionConfig::default();
            iceberg.execution.eager_file_planning = true;
            session_config = session_config.with_option_extension(iceberg);
        }
        let ctx = SessionContext::new_with_config(session_config);
        let warehouse = TempDir::new()?;
        ctx.register_catalog(
            "default",
            Self::create_catalog(catalog_config.as_ref(), warehouse.path()).await?,
        );

        Ok(Self {
            test_data_path: PathBuf::from("testdata"),
            session_context: ctx,
            mode,
            _warehouse: warehouse,
        })
    }

    async fn create_catalog(
        _catalog_config: Option<&DatafusionCatalogConfig>,
        warehouse: &Path,
    ) -> anyhow::Result<Arc<dyn CatalogProvider>> {
        // TODO: Use catalog_config to load different catalog types via iceberg-catalog-loader
        // See: https://github.com/apache/iceberg-rust/issues/1780
        let kms_factory = MemoryKmsClientFactory::new();
        kms_factory.add_master_key(TEST_MASTER_KEY_ID)?;

        let catalog = MemoryCatalogBuilder::default()
            .with_kms_client_factory(Arc::new(kms_factory))
            .with_storage_factory(Arc::new(LocalFsStorageFactory))
            .load(
                "memory",
                HashMap::from([(
                    MEMORY_CATALOG_WAREHOUSE.to_string(),
                    warehouse.to_string_lossy().into_owned(),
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
