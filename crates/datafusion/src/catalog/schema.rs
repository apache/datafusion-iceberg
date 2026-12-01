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

use async_trait::async_trait;
use dashmap::DashSet;
use datafusion::catalog::SchemaProvider;
use datafusion::common::{
    config_err, exec_datafusion_err, exec_err, not_impl_err, plan_datafusion_err,
};
use datafusion::datasource::TableProvider;
use datafusion::error::Result;
use datafusion::execution::TaskContext;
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

/// Represents a [`SchemaProvider`] for the Iceberg [`Catalog`], managing
/// access to table providers within a specific namespace.
///
/// Catalog-backed lookups resolve the current schema. Detached registrations
/// retain the metadata supplied by the builder.
#[derive(Debug)]
pub(crate) struct IcebergSchemaProvider {
    namespace: NamespaceIdent,
    catalog: Option<Arc<dyn Catalog>>,
    // Configured identifiers and, in discovery mode, names observed in the catalog.
    tables: Arc<DashSet<String>>,
    fixed: bool,
    static_tables: HashMap<String, Arc<IcebergTableProvider>>,
}

impl IcebergSchemaProvider {
    pub(super) fn detached(namespace: NamespaceIdent) -> Self {
        Self {
            namespace,
            catalog: None,
            tables: Arc::default(),
            fixed: true,
            static_tables: HashMap::new(),
        }
    }

    pub(super) fn live(
        namespace: NamespaceIdent,
        catalog: Arc<dyn Catalog>,
        fixed: bool,
    ) -> Self {
        Self {
            catalog: Some(catalog),
            fixed,
            ..Self::detached(namespace)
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
        let schema = Self::live(namespace, catalog, false);
        for id in tables {
            schema.tables.insert(id.name);
        }
        Ok(schema)
    }

    pub(super) fn namespace(&self) -> &NamespaceIdent {
        &self.namespace
    }

    pub(super) fn add_fixed_table(&mut self, name: String) {
        self.tables.insert(name);
    }

    pub(super) fn add_static_table(
        &mut self,
        table: Table,
        snapshot_id: Option<i64>,
    ) -> Result<()> {
        let ident = table.identifier();
        let name = ident.name().to_owned();
        if self.static_tables.contains_key(&name)
            || (self.fixed && self.tables.contains(&name))
        {
            return config_err!("Duplicate table registration for {ident}");
        }
        let provider = IcebergTableProvider::from_table(table, snapshot_id)?;
        self.tables.insert(name.clone());
        self.static_tables.insert(name, Arc::new(provider));
        Ok(())
    }

    fn catalog_for_ddl(&self, name: &str) -> Result<Arc<dyn Catalog>> {
        if let Some((_, suffix)) = name.split_once('$')
            && MetadataTableType::try_from(suffix).is_ok()
        {
            return not_impl_err!(
                "Cannot create or drop an Iceberg metadata table: {name}"
            );
        }
        match &self.catalog {
            Some(catalog) if !self.fixed && !self.static_tables.contains_key(name) => {
                Ok(catalog.clone())
            }
            _ => not_impl_err!(
                "Cannot change membership of a fixed Iceberg table registration: {}.{name}",
                self.namespace
            ),
        }
    }
}

#[async_trait]
impl SchemaProvider for IcebergSchemaProvider {
    fn table_names(&self) -> Vec<String> {
        self.tables
            .iter()
            .map(|entry| entry.key().clone())
            .flat_map(|name| {
                std::iter::once(name.clone()).chain(
                    MetadataTableType::all_types()
                        .map(move |kind| format!("{name}${}", kind.as_str())),
                )
            })
            .collect()
    }

    fn table_exist(&self, name: &str) -> bool {
        let base = match name.split_once('$') {
            Some((base, suffix)) if MetadataTableType::try_from(suffix).is_ok() => base,
            Some(_) => return false,
            None => name,
        };
        self.tables.contains(base)
    }

    async fn table(&self, name: &str) -> Result<Option<Arc<dyn TableProvider>>> {
        let (table_name, metadata_table_type) = match name.split_once('$') {
            Some((table_name, metadata_table_name)) => {
                let metadata_table_type =
                    MetadataTableType::try_from(metadata_table_name)
                        .map_err(|e| plan_datafusion_err!("{e}"))?;
                (table_name, Some(metadata_table_type))
            }
            None => (name, None),
        };
        if let Some(provider) = self.static_tables.get(table_name) {
            return Ok(Some(match metadata_table_type {
                Some(kind) => {
                    let (table, _) = provider.resolve().await?;
                    Arc::new(IcebergMetadataTableProvider::try_new(table, kind)?)
                }
                None => provider.clone(),
            }));
        }

        let Some(catalog) = &self.catalog else {
            return Ok(None);
        };
        if self.fixed && !self.tables.contains(table_name) {
            return Ok(None);
        }
        let ident = TableIdent::new(self.namespace.clone(), table_name.into());
        let Some(table) = lookup_table(catalog.as_ref(), &ident).await? else {
            if !self.fixed {
                self.tables.remove(table_name);
            }
            return Ok(None);
        };
        if !self.fixed {
            self.tables.insert(table_name.to_owned());
        }
        let provider: Arc<dyn TableProvider> = match metadata_table_type {
            None => Arc::new(IcebergTableProvider::from_loaded(
                catalog.clone(),
                ident,
                &table,
            )?),
            Some(kind) => Arc::new(IcebergMetadataTableProvider::try_new(table, kind)?),
        };
        Ok(Some(provider))
    }

    fn register_table(
        &self,
        name: String,
        table: Arc<dyn TableProvider>,
    ) -> Result<Option<Arc<dyn TableProvider>>> {
        let catalog = self.catalog_for_ddl(&name)?;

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

                catalog
                    .create_table(&namespace, table_creation)
                    .await
                    .map_err(to_datafusion_error)?;

                tables.insert(name_clone);

                Ok(None)
            })
        });

        // Block on the spawned task to get the result
        // This is safe because spawn_blocking moves the blocking to a dedicated thread pool
        futures::executor::block_on(result)
            .map_err(|e| exec_datafusion_err!("Failed to create Iceberg table: {e}"))?
    }

    fn deregister_table(&self, name: &str) -> Result<Option<Arc<dyn TableProvider>>> {
        let catalog = self.catalog_for_ddl(name)?;
        let namespace = self.namespace.clone();
        let tables = self.tables.clone();
        let table_name = name.to_string();

        // Use tokio's spawn_blocking to handle the async work on a blocking thread pool
        let result = tokio::task::spawn_blocking(move || {
            let rt = tokio::runtime::Handle::current();
            rt.block_on(async move {
                let ident = TableIdent::new(namespace, table_name.clone());
                let Some(table) = lookup_table(catalog.as_ref(), &ident).await? else {
                    tables.remove(&table_name);
                    return Ok(None);
                };
                let removed = IcebergTableProvider::from_loaded(
                    catalog.clone(),
                    ident.clone(),
                    &table,
                )?;
                catalog
                    .drop_table(&ident)
                    .await
                    .map_err(to_datafusion_error)?;
                tables.remove(&table_name);

                Ok(Some(Arc::new(removed) as Arc<dyn TableProvider>))
            })
        });

        futures::executor::block_on(result)
            .map_err(|e| exec_datafusion_err!("Failed to drop Iceberg table: {e}"))?
    }
}

/// Preserve catalog failures for callers; only a missing table or namespace
/// represents an absent DataFusion table.
async fn lookup_table(catalog: &dyn Catalog, id: &TableIdent) -> Result<Option<Table>> {
    match catalog.load_table(id).await {
        Ok(table) => Ok(Some(table)),
        Err(e)
            if matches!(
                e.kind(),
                ErrorKind::TableNotFound | ErrorKind::NamespaceNotFound
            ) =>
        {
            Ok(None)
        }
        Err(e) => Err(to_datafusion_error(e)),
    }
}

/// Verifies that a table provider contains no data by scanning with LIMIT 1.
/// Returns an error if the table has any rows.
async fn ensure_table_is_empty(table: &Arc<dyn TableProvider>) -> Result<()> {
    let session_ctx = SessionContext::new();
    let exec_plan = table.scan(&session_ctx.state(), None, &[], Some(1)).await?;

    let task_ctx = Arc::new(TaskContext::default());
    let stream = exec_plan.execute(0, task_ctx)?;

    let batches: Vec<_> = stream.try_collect().await?;
    let has_data = batches.iter().any(|batch| batch.num_rows() > 0);

    if has_data {
        return exec_err!("register_table does not support tables with data.");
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
        let result1 =
            schema_provider.register_table("dup_table".to_string(), Arc::new(mem_table1));
        assert!(result1.is_ok());

        // Register second table with same name - should fail
        let result2 =
            schema_provider.register_table("dup_table".to_string(), Arc::new(mem_table2));
        assert!(result2.is_err());
        let err = result2.unwrap_err();
        assert!(
            err.to_string().contains("already exists"),
            "Expected error about table already existing, got: {err}",
        );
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
}
