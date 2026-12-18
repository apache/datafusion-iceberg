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

use datafusion::catalog::{CatalogProvider, SchemaProvider};
use datafusion::common::config_err;
use datafusion::error::Result;
use futures::future::try_join_all;
use iceberg::table::Table;
use iceberg::{Catalog, SessionCatalog, SessionContext, TableIdent};

use super::schema::IcebergSchemaProvider;
use super::session::BoundCatalog;
use crate::to_datafusion_error;

/// Exposes Iceberg namespaces as DataFusion schemas.
#[derive(Debug)]
pub struct IcebergCatalogProvider {
    schemas: HashMap<String, Arc<IcebergSchemaProvider>>,
}

impl IcebergCatalogProvider {
    /// Starts a live catalog builder with a REST client, in-memory catalog, or caching wrapper.
    /// By default, building the provider discovers namespaces and table names;
    /// tables other clients create or drop later are found by name when queried.
    pub fn catalog_builder(catalog: Arc<dyn Catalog>) -> IcebergCatalogProviderBuilder {
        IcebergCatalogProviderBuilder {
            catalog,
            fixed_tables: None,
        }
    }

    /// Binds a shared Iceberg session catalog to one application-supplied context.
    /// Discovery, reads and commits use this context for the provider's lifetime.
    pub fn session_catalog_builder(
        catalog: Arc<dyn SessionCatalog>,
        context: SessionContext,
    ) -> IcebergCatalogProviderBuilder {
        Self::catalog_builder(Arc::new(BoundCatalog::new(catalog, context)))
    }

    /// Starts an empty catalog of detached tables and historical snapshots.
    pub fn static_builder() -> IcebergStaticCatalogBuilder {
        IcebergStaticCatalogBuilder::default()
    }

    fn from_schemas(
        schemas: impl IntoIterator<Item = IcebergSchemaProvider>,
    ) -> Result<Self> {
        let mut by_name = HashMap::new();
        for schema in schemas {
            let name = schema.namespace.to_string();
            if by_name.contains_key(&name) {
                return config_err!(
                    "Multiple Iceberg namespaces map to DataFusion schema {name}"
                );
            }
            by_name.insert(name, Arc::new(schema));
        }
        Ok(Self { schemas: by_name })
    }
}

impl CatalogProvider for IcebergCatalogProvider {
    fn schema_names(&self) -> Vec<String> {
        self.schemas.keys().cloned().collect()
    }

    fn schema(&self, name: &str) -> Option<Arc<dyn SchemaProvider>> {
        self.schemas
            .get(name)
            .map(|s| s.clone() as Arc<dyn SchemaProvider>)
    }
}

/// Builds a DataFusion catalog over a live Iceberg catalog.
#[derive(Debug)]
pub struct IcebergCatalogProviderBuilder {
    catalog: Arc<dyn Catalog>,
    fixed_tables: Option<Vec<TableIdent>>,
}

impl IcebergCatalogProviderBuilder {
    /// Exposes only these live tables, without listing the catalog. Tables can
    /// receive appends, but SQL cannot change the configured membership.
    pub fn with_fixed_tables(
        mut self,
        tables: impl IntoIterator<Item = TableIdent>,
    ) -> Self {
        self.fixed_tables = Some(tables.into_iter().collect());
        self
    }

    /// Discovers namespaces and tables unless a fixed set was supplied.
    pub async fn build(self) -> Result<IcebergCatalogProvider> {
        let catalog = self.catalog;
        if let Some(tables) = self.fixed_tables {
            let mut schemas = HashMap::new();
            for id in tables {
                schemas
                    .entry(id.namespace)
                    .or_insert_with_key(|ns| IcebergSchemaProvider::fixed(ns.clone()))
                    .add_live(id.name, catalog.clone());
            }
            return IcebergCatalogProvider::from_schemas(schemas.into_values());
        }
        let namespaces = catalog
            .list_namespaces(None)
            .await
            .map_err(to_datafusion_error)?;
        let schemas = try_join_all(
            namespaces
                .into_iter()
                .map(|ns| IcebergSchemaProvider::try_new(catalog.clone(), ns)),
        )
        .await?;
        IcebergCatalogProvider::from_schemas(schemas)
    }
}

/// Builds a read-only catalog of detached Iceberg tables.
#[derive(Debug, Default)]
pub struct IcebergStaticCatalogBuilder {
    tables: Vec<(Table, Option<i64>)>,
}

impl IcebergStaticCatalogBuilder {
    /// Adds a table under its Iceberg identifier using the supplied metadata.
    pub fn add_static_table(mut self, table: Table) -> Self {
        self.tables.push((table, None));
        self
    }

    /// Adds a table pinned to the schema and data of a historical snapshot.
    pub fn add_snapshot(mut self, table: Table, snapshot_id: i64) -> Self {
        self.tables.push((table, Some(snapshot_id)));
        self
    }

    /// Builds the catalog without performing I/O.
    pub fn build(self) -> Result<IcebergCatalogProvider> {
        let mut schemas = HashMap::new();
        for (table, snapshot) in self.tables {
            schemas
                .entry(table.identifier().namespace().clone())
                .or_insert_with_key(|ns| IcebergSchemaProvider::fixed(ns.clone()))
                .add_static(table, snapshot)?;
        }
        IcebergCatalogProvider::from_schemas(schemas.into_values())
    }
}
