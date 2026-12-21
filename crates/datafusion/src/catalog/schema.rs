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

use async_trait::async_trait;
use dashmap::DashMap;
use datafusion::catalog::SchemaProvider;
use datafusion::common::{
    config_err, exec_datafusion_err, exec_err, not_impl_datafusion_err,
    plan_datafusion_err, plan_err,
};
use datafusion::datasource::TableProvider;
use datafusion::error::Result;
use datafusion::execution::TaskContext;
use datafusion::physical_plan::ExecutionPlanProperties;
use datafusion::prelude::SessionContext;
use futures::TryStreamExt;
use iceberg::arrow::arrow_schema_to_schema_auto_assign_ids;
use iceberg::inspect::MetadataTableType;
use iceberg::spec::FormatVersion;
use iceberg::table::Table;
use iceberg::{Catalog, ErrorKind, NamespaceIdent, TableCreation, TableIdent};

use crate::metadata::IcebergMetadataTableProvider;
use crate::table_provider::IcebergTableProvider;
use crate::to_datafusion_error;

/// An Iceberg namespace. Each live lookup loads current metadata from its catalog.
#[derive(Debug)]
pub(crate) struct IcebergSchemaProvider {
    pub(super) namespace: NamespaceIdent,
    /// The catalog this namespace mirrors: lookups and DDL go to it. `None`
    /// for a fixed set of tables.
    catalog: Option<Arc<dyn Catalog>>,
    /// The tables when the namespace was built, updated by DDL through it but
    /// not by other clients. With `catalog` set, only `table_names` and
    /// `table_exist` rely on it.
    tables: Arc<DashMap<String, Registration>>,
}

#[derive(Clone, Debug)]
enum Registration {
    Live(Arc<dyn Catalog>),
    /// Built by `add_static` from detached table metadata.
    Static(Arc<IcebergTableProvider>),
}

impl IcebergSchemaProvider {
    pub(super) fn fixed(namespace: NamespaceIdent) -> Self {
        Self {
            namespace,
            catalog: None,
            tables: Arc::default(),
        }
    }

    pub(super) async fn try_new(
        catalog: Arc<dyn Catalog>,
        namespace: NamespaceIdent,
    ) -> Result<Self> {
        let tables = catalog
            .list_tables(&namespace)
            .await
            .map_err(to_datafusion_error)?;
        let schema = Self {
            catalog: Some(catalog.clone()),
            ..Self::fixed(namespace)
        };
        for id in tables {
            schema.add_live(id.name, catalog.clone());
        }
        Ok(schema)
    }

    pub(super) fn add_live(&self, name: String, catalog: Arc<dyn Catalog>) {
        self.tables.insert(name, Registration::Live(catalog));
    }

    pub(super) fn add_static(&self, table: Table, snapshot: Option<i64>) -> Result<()> {
        let name = table.identifier().name.clone();
        let provider = IcebergTableProvider::from_table(table, snapshot)?;
        if self
            .tables
            .insert(name.clone(), Registration::Static(Arc::new(provider)))
            .is_some()
        {
            return config_err!(
                "Duplicate table registration for {}.{name}",
                self.namespace
            );
        }
        Ok(())
    }

    fn catalog_for_ddl(&self) -> Result<Arc<dyn Catalog>> {
        self.catalog.clone().ok_or_else(|| {
            not_impl_datafusion_err!(
                "Cannot change membership of a fixed Iceberg table registration in {}",
                self.namespace
            )
        })
    }
}

#[async_trait]
impl SchemaProvider for IcebergSchemaProvider {
    /// Lists the tables but not their metadata tables, as Spark, Trino and Flink
    /// do: `t$snapshots` resolves by name. Listing them would make
    /// `information_schema` load each table again for every metadata table.
    fn table_names(&self) -> Vec<String> {
        self.tables
            .iter()
            .map(|entry| entry.key().clone())
            .collect()
    }

    fn table_exist(&self, name: &str) -> bool {
        if let Some((table_name, metadata_table_name)) = name.split_once('$') {
            self.tables.contains_key(table_name)
                && MetadataTableType::try_from(metadata_table_name).is_ok()
        } else {
            self.tables.contains_key(name)
        }
    }

    async fn table(&self, name: &str) -> Result<Option<Arc<dyn TableProvider>>> {
        // Iceberg's Flink SQL convention uses `table$history` and `table$snapshots`.
        // https://iceberg.apache.org/docs/latest/flink-queries/#inspecting-tables
        let (table_name, metadata_table_type) = match name.split_once('$') {
            Some((table_name, metadata_table_name)) => {
                let metadata_table_type =
                    MetadataTableType::try_from(metadata_table_name)
                        .map_err(|e| plan_datafusion_err!("{e}"))?;
                (table_name, Some(metadata_table_type))
            }
            None => (name, None),
        };
        // Other clients create and drop tables after the listing, so a live
        // namespace asks its catalog. Only a fixed set relies on `tables`.
        let entry = match &self.catalog {
            Some(catalog) => Registration::Live(catalog.clone()),
            None => match self.tables.get(table_name) {
                Some(entry) => entry.value().clone(),
                None => return Ok(None),
            },
        };
        let provider: Arc<dyn TableProvider> = match entry {
            Registration::Live(catalog) => {
                let id = TableIdent::new(self.namespace.clone(), table_name.into());
                let Some(table) = load_if_exists(catalog.as_ref(), &id).await? else {
                    return Ok(None);
                };
                match metadata_table_type {
                    Some(kind) => {
                        Arc::new(IcebergMetadataTableProvider::try_new(table, kind)?)
                    }
                    None => {
                        Arc::new(IcebergTableProvider::from_loaded(catalog, id, &table)?)
                    }
                }
            }
            Registration::Static(provider) => match metadata_table_type {
                Some(kind) => {
                    let (table, _) = provider.resolve().await?;
                    Arc::new(IcebergMetadataTableProvider::try_new(table, kind)?)
                }
                None => provider,
            },
        };
        Ok(Some(provider))
    }

    fn register_table(
        &self,
        name: String,
        table: Arc<dyn TableProvider>,
    ) -> Result<Option<Arc<dyn TableProvider>>> {
        let catalog = self.catalog_for_ddl()?;
        ensure_not_metadata_name(&name)?;

        // Convert DataFusion schema to Iceberg schema
        // DataFusion schemas don't have field IDs, so we use the function that assigns them automatically
        let df_schema = table.schema();
        let iceberg_schema = arrow_schema_to_schema_auto_assign_ids(df_schema.as_ref())
            .map_err(to_datafusion_error)?;

        // Use at least V2, and upgrade to V3 if the schema requires it (e.g. timestamp_ns / variant).
        let format_version = iceberg_schema
            .calc_min_compatible_format()
            .max(FormatVersion::V2);

        // Create the table in the Iceberg catalog
        let table_creation = TableCreation::builder()
            .name(name.clone())
            .schema(iceberg_schema)
            .format_version(format_version)
            .build();

        let namespace = self.namespace.clone();
        let tables = self.tables.clone();
        let name_clone = name.clone();

        // Use tokio's spawn_blocking to handle the async work on a blocking thread pool
        let result = tokio::task::spawn_blocking(move || {
            // Create a new runtime handle to execute the async work
            let rt = tokio::runtime::Handle::current();
            rt.block_on(async move {
                // Verify the input table is empty - CREATE TABLE only accepts schema definition
                ensure_table_is_empty(&table).await?;

                // The catalog rejects a name that's taken. `tables` can't:
                // other clients create and drop tables without updating it.
                catalog
                    .create_table(&namespace, table_creation)
                    .await
                    .map_err(to_datafusion_error)?;

                tables.insert(name_clone, Registration::Live(catalog));

                Ok(None)
            })
        });

        // Block on the spawned task to get the result
        // This is safe because spawn_blocking moves the blocking to a dedicated thread pool
        futures::executor::block_on(result)
            .map_err(|e| exec_datafusion_err!("Failed to create Iceberg table: {e}"))?
    }

    fn deregister_table(&self, name: &str) -> Result<Option<Arc<dyn TableProvider>>> {
        let catalog = self.catalog_for_ddl()?;
        ensure_not_metadata_name(name)?;

        let namespace = self.namespace.clone();
        let tables = self.tables.clone();
        let table_name = name.to_string();

        // Use tokio's spawn_blocking to handle the async work on a blocking thread pool
        let result = tokio::task::spawn_blocking(move || {
            let rt = tokio::runtime::Handle::current();
            rt.block_on(async move {
                // Ask the catalog, not `tables`: another client may have
                // created the table, or dropped it already.
                let ident = TableIdent::new(namespace, table_name.clone());
                let removed = match load_if_exists(catalog.as_ref(), &ident).await? {
                    Some(table) => {
                        let provider = IcebergTableProvider::from_loaded(
                            catalog.clone(),
                            ident.clone(),
                            &table,
                        )?;
                        catalog
                            .drop_table(&ident)
                            .await
                            .map_err(to_datafusion_error)?;
                        Some(Arc::new(provider) as Arc<dyn TableProvider>)
                    }
                    None => None,
                };
                tables.remove(&table_name);
                Ok(removed)
            })
        });

        futures::executor::block_on(result)
            .map_err(|e| exec_datafusion_err!("Failed to drop Iceberg table: {e}"))?
    }
}

/// Loads a table, or returns `None` if the catalog has no such table or
/// namespace, for example because another client dropped it after the listing.
async fn load_if_exists(
    catalog: &dyn Catalog,
    ident: &TableIdent,
) -> Result<Option<Table>> {
    match catalog.load_table(ident).await {
        Ok(table) => Ok(Some(table)),
        Err(e) => match e.kind() {
            ErrorKind::TableNotFound | ErrorKind::NamespaceNotFound => Ok(None),
            _ => Err(to_datafusion_error(e)),
        },
    }
}

/// Rejects a name that `table()` reads as a metadata table (`t$snapshots`): a
/// table created under it couldn't be read, and dropping it would drop nothing.
fn ensure_not_metadata_name(name: &str) -> Result<()> {
    if name.contains('$') {
        return plan_err!(
            "Iceberg table name {name} can't contain '$', which marks a metadata table"
        );
    }
    Ok(())
}

/// Verifies that a table provider contains no data across all partitions by
/// scanning with LIMIT 1. Returns an error if any partition yields rows.
async fn ensure_table_is_empty(table: &Arc<dyn TableProvider>) -> Result<()> {
    let session_ctx = SessionContext::new();
    let exec_plan = table.scan(&session_ctx.state(), None, &[], Some(1)).await?;

    let task_ctx = Arc::new(TaskContext::default());
    let partition_count = exec_plan.output_partitioning().partition_count();
    for partition in 0..partition_count {
        let mut stream = exec_plan.execute(partition, Arc::clone(&task_ctx))?;
        while let Some(batch) = stream.try_next().await? {
            if batch.num_rows() > 0 {
                return exec_err!("register_table does not support tables with data.");
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use datafusion::arrow::array::{Int32Array, StringArray};
    use datafusion::arrow::datatypes::{DataType, Field, Schema as ArrowSchema};
    use datafusion::arrow::record_batch::RecordBatch;
    use datafusion::datasource::MemTable;
    use iceberg::memory::{MEMORY_CATALOG_WAREHOUSE, MemoryCatalogBuilder};
    use iceberg::{Catalog, CatalogBuilder, NamespaceIdent};
    use tempfile::TempDir;

    use super::*;

    async fn create_test_schema_provider() -> (IcebergSchemaProvider, TempDir) {
        let temp_dir = TempDir::new().unwrap();
        let warehouse_path = temp_dir.path().to_str().unwrap().to_string();

        let catalog = MemoryCatalogBuilder::default()
            .load(
                "memory",
                HashMap::from([(
                    MEMORY_CATALOG_WAREHOUSE.to_string(),
                    warehouse_path.clone(),
                )]),
            )
            .await
            .unwrap();

        let namespace = NamespaceIdent::new("test_ns".to_string());
        catalog
            .create_namespace(&namespace, HashMap::new())
            .await
            .unwrap();

        let provider = IcebergSchemaProvider::try_new(Arc::new(catalog), namespace)
            .await
            .unwrap();

        (provider, temp_dir)
    }

    #[tokio::test]
    async fn test_register_table_with_data_fails() {
        let (schema_provider, _temp_dir) = create_test_schema_provider().await;

        // Create a MemTable with data
        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("name", DataType::Utf8, true),
        ]));

        let batch = RecordBatch::try_new(
            arrow_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3])),
                Arc::new(StringArray::from(vec!["Alice", "Bob", "Charlie"])),
            ],
        )
        .unwrap();

        let mem_table = MemTable::try_new(arrow_schema, vec![vec![batch]]).unwrap();

        // Attempt to register the table with data - should fail
        let result =
            schema_provider.register_table("test_table".to_string(), Arc::new(mem_table));

        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(
            err.to_string()
                .contains("register_table does not support tables with data."),
            "Expected error about tables with data, got: {err}",
        );
    }

    #[tokio::test]
    async fn test_register_table_with_data_in_later_partition_fails() {
        let (schema_provider, _temp_dir) = create_test_schema_provider().await;

        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("name", DataType::Utf8, true),
        ]));
        let empty_batch = RecordBatch::new_empty(arrow_schema.clone());
        let non_empty_batch = RecordBatch::try_new(
            arrow_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![2])),
                Arc::new(StringArray::from(vec!["Bob"])),
            ],
        )
        .unwrap();

        for (table_name, partitions) in [
            (
                "empty_batch_then_data",
                vec![vec![empty_batch.clone()], vec![non_empty_batch.clone()]],
            ),
            ("no_batches_then_data", vec![vec![], vec![non_empty_batch]]),
        ] {
            let mem_table = MemTable::try_new(arrow_schema.clone(), partitions).unwrap();
            let err = schema_provider
                .register_table(table_name.to_string(), Arc::new(mem_table))
                .unwrap_err();
            assert!(
                err.to_string()
                    .contains("register_table does not support tables with data."),
                "Expected error about tables with data for {table_name}, got: {err}",
            );
            assert!(!schema_provider.table_exist(table_name));
            assert!(schema_provider.table(table_name).await.unwrap().is_none());
        }
    }

    #[tokio::test]
    async fn test_register_empty_multi_partition_table_succeeds() {
        let (schema_provider, _temp_dir) = create_test_schema_provider().await;

        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("name", DataType::Utf8, true),
        ]));
        let empty_batch = RecordBatch::new_empty(arrow_schema.clone());
        let mem_table =
            MemTable::try_new(arrow_schema, vec![vec![empty_batch], vec![]]).unwrap();

        let result = schema_provider
            .register_table("empty_multi_partition".to_string(), Arc::new(mem_table));

        assert!(result.is_ok(), "Expected success, got: {result:?}");
        assert!(schema_provider.table_exist("empty_multi_partition"));
    }

    #[tokio::test]
    async fn test_register_empty_table_succeeds() {
        let (schema_provider, _temp_dir) = create_test_schema_provider().await;

        // Create an empty MemTable (schema only, no data rows)
        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("name", DataType::Utf8, true),
        ]));

        // Create an empty batch (0 rows) - MemTable requires at least one partition
        let empty_batch = RecordBatch::new_empty(arrow_schema.clone());
        let mem_table = MemTable::try_new(arrow_schema, vec![vec![empty_batch]]).unwrap();

        // Attempt to register the empty table - should succeed
        let result = schema_provider
            .register_table("empty_table".to_string(), Arc::new(mem_table));

        assert!(result.is_ok(), "Expected success, got: {result:?}");

        // Verify the table was registered
        assert!(schema_provider.table_exist("empty_table"));
    }

    #[tokio::test]
    async fn test_register_duplicate_table_fails() {
        let (schema_provider, _temp_dir) = create_test_schema_provider().await;

        // Create empty MemTables
        let arrow_schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "id",
            DataType::Int32,
            false,
        )]));

        let empty_batch1 = RecordBatch::new_empty(arrow_schema.clone());
        let empty_batch2 = RecordBatch::new_empty(arrow_schema.clone());
        let mem_table1 =
            MemTable::try_new(arrow_schema.clone(), vec![vec![empty_batch1]]).unwrap();
        let mem_table2 =
            MemTable::try_new(arrow_schema, vec![vec![empty_batch2]]).unwrap();

        // Register first table - should succeed
        schema_provider
            .register_table("dup_table".to_string(), Arc::new(mem_table1))
            .unwrap();

        // Register second table with same name - should fail. The catalog
        // rejects it, not the names listed when the namespace was built.
        let err = schema_provider
            .register_table("dup_table".to_string(), Arc::new(mem_table2))
            .unwrap_err();
        insta::assert_snapshot!(err.to_string(), @r#"
        IcebergError(TableAlreadyExists)
        caused by
        Execution error: TableAlreadyExists => Cannot create table TableIdent { namespace: NamespaceIdent(["test_ns"]), name: "dup_table" }. Table already exists.
        "#);
    }

    #[tokio::test]
    async fn test_deregister_table_succeeds() {
        let (schema_provider, _temp_dir) = create_test_schema_provider().await;

        // Create and register an empty table
        let arrow_schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "id",
            DataType::Int32,
            false,
        )]));

        let empty_batch = RecordBatch::new_empty(arrow_schema.clone());
        let mem_table = MemTable::try_new(arrow_schema, vec![vec![empty_batch]]).unwrap();

        // Register the table
        let result =
            schema_provider.register_table("drop_me".to_string(), Arc::new(mem_table));
        assert!(result.is_ok());
        assert!(schema_provider.table_exist("drop_me"));

        // Deregister the table
        let result = schema_provider.deregister_table("drop_me");
        assert!(result.is_ok());
        assert!(result.unwrap().is_some());

        // Verify the table no longer exists
        assert!(!schema_provider.table_exist("drop_me"));
    }

    #[tokio::test]
    async fn test_deregister_nonexistent_table_returns_none() {
        let (schema_provider, _temp_dir) = create_test_schema_provider().await;

        // Attempt to deregister a table that doesn't exist
        let result = schema_provider.deregister_table("nonexistent");
        assert!(result.is_ok());
        assert!(result.unwrap().is_none());
    }

    #[tokio::test]
    async fn test_deregister_table_another_client_dropped_forgets_it() {
        let (schema_provider, _temp_dir) = create_test_schema_provider().await;
        let arrow_schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "id",
            DataType::Int32,
            false,
        )]));
        let empty_batch = RecordBatch::new_empty(arrow_schema.clone());
        let mem_table = MemTable::try_new(arrow_schema, vec![vec![empty_batch]]).unwrap();
        schema_provider
            .register_table("t".to_string(), Arc::new(mem_table))
            .unwrap();

        // Another client drops the table.
        let catalog = schema_provider.catalog.clone().unwrap();
        let ident = TableIdent::new(schema_provider.namespace.clone(), "t".to_string());
        catalog.drop_table(&ident).await.unwrap();

        assert!(schema_provider.deregister_table("t").unwrap().is_none());
        assert!(!schema_provider.table_exist("t"));
    }
}
