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

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use datafusion::common::config_err;
use datafusion::error::Result;
use futures::future::try_join_all;
use iceberg::table::Table;
use iceberg::{Catalog, NamespaceIdent, TableIdent};

use super::provider::IcebergCatalogProvider;
use super::schema::IcebergSchemaProvider;
use crate::to_datafusion_error;

/// Builds a DataFusion catalog over a live Iceberg catalog and optional detached tables.
///
/// ```no_run
/// # use std::sync::Arc;
/// # use iceberg::{Catalog, TableIdent};
/// # use iceberg_datafusion::IcebergCatalogProvider;
/// # async fn example(client: Arc<dyn Catalog>) -> Result<(), Box<dyn std::error::Error>> {
/// let orders = TableIdent::from_strs(["sales", "orders"])?;
/// let catalog = IcebergCatalogProvider::from_catalog(client)
///     .with_fixed_tables([orders])
///     .build().await?;
/// # Ok(()) }
/// ```
#[derive(Debug)]
pub struct IcebergCatalogProviderBuilder {
    catalog: Arc<dyn Catalog>,
    namespaces: Option<HashSet<NamespaceIdent>>,
    fixed_tables: Option<Vec<TableIdent>>,
    static_tables: IcebergStaticCatalogBuilder,
}

impl IcebergCatalogProviderBuilder {
    pub(super) fn new(catalog: Arc<dyn Catalog>) -> Self {
        Self {
            catalog,
            namespaces: None,
            fixed_tables: None,
            static_tables: IcebergStaticCatalogBuilder::default(),
        }
    }

    /// Exposes these Iceberg namespaces without listing the backend. A table
    /// becomes visible to synchronous listings after a successful lookup.
    pub fn with_namespaces(
        mut self,
        namespaces: impl IntoIterator<Item = NamespaceIdent>,
    ) -> Self {
        self.namespaces = Some(namespaces.into_iter().collect());
        self
    }

    /// Restricts live lookup to these identifiers. Derives their namespaces
    /// without listing the backend. Appends are supported; CREATE and DROP are
    /// disabled. Repeated calls replace the set, including with an empty set.
    pub fn with_fixed_tables(
        mut self,
        tables: impl IntoIterator<Item = TableIdent>,
    ) -> Self {
        self.fixed_tables = Some(tables.into_iter().collect());
        self
    }

    /// Adds a detached, read-only table. It takes precedence over a discovered
    /// table with the same identifier.
    pub fn add_static_table(mut self, table: Table) -> Self {
        self.static_tables = self.static_tables.add_static_table(table);
        self
    }

    /// Adds a detached table pinned to the schema and data of this snapshot.
    pub fn add_snapshot(mut self, table: Table, snapshot_id: i64) -> Self {
        self.static_tables = self.static_tables.add_snapshot(table, snapshot_id);
        self
    }

    /// Constructs the provider. Each multi-part namespace is exposed as a
    /// single DataFusion schema (for example, `"sales.us"`).
    pub async fn build(self) -> Result<IcebergCatalogProvider> {
        let mut schemas = HashMap::new();
        let namespaces = self.namespaces.or_else(|| {
            self.fixed_tables
                .as_ref()
                .map(|tables| tables.iter().map(|id| id.namespace().clone()).collect())
        });
        let catalog = self.catalog;
        match namespaces {
            Some(namespaces) => {
                for ns in namespaces {
                    let schema = IcebergSchemaProvider::live(
                        ns.clone(),
                        catalog.clone(),
                        self.fixed_tables.is_some(),
                    );
                    schemas.insert(ns, schema);
                }
                for id in self.fixed_tables.into_iter().flatten() {
                    let Some(schema) = schemas.get_mut(id.namespace()) else {
                        return config_err!(
                            "Fixed table {id} is outside the configured namespaces"
                        );
                    };
                    schema.add_fixed_table(id.name);
                }
            }
            None => {
                let namespaces = catalog
                    .list_namespaces(None)
                    .await
                    .map_err(to_datafusion_error)?;
                let discovered = try_join_all(
                    namespaces
                        .into_iter()
                        .map(|ns| IcebergSchemaProvider::try_new(catalog.clone(), ns)),
                )
                .await?;
                for schema in discovered {
                    schemas.insert(schema.namespace().clone(), schema);
                }
            }
        }
        self.static_tables.build_with_schemas(schemas)
    }
}

/// Builds a DataFusion catalog from detached Iceberg tables. Start with
/// [`IcebergCatalogProvider::static_builder`] and add entries by their Iceberg identifiers.
///
/// ```no_run
/// # use iceberg::table::Table;
/// # use iceberg_datafusion::IcebergCatalogProvider;
/// # fn example(orders: Table, shipments: Table, snapshot_id: i64) -> datafusion::error::Result<()> {
/// let catalog = IcebergCatalogProvider::static_builder()
///     .add_static_table(orders)
///     .add_snapshot(shipments, snapshot_id)
///     .build()?;
/// # Ok(()) }
/// ```
#[derive(Debug, Default)]
pub struct IcebergStaticCatalogBuilder {
    tables: Vec<(Table, Option<i64>)>,
}

impl IcebergStaticCatalogBuilder {
    /// Adds a read-only table under its Iceberg identifier.
    pub fn add_static_table(mut self, table: Table) -> Self {
        self.tables.push((table, None));
        self
    }

    /// Adds a read-only table using the schema and data of this snapshot.
    /// Metadata tables describe the supplied table metadata.
    pub fn add_snapshot(mut self, table: Table, snapshot_id: i64) -> Self {
        self.tables.push((table, Some(snapshot_id)));
        self
    }

    /// Constructs the catalog from the supplied metadata without performing I/O.
    pub fn build(self) -> Result<IcebergCatalogProvider> {
        self.build_with_schemas(HashMap::new())
    }

    fn build_with_schemas(
        self,
        mut schemas: HashMap<NamespaceIdent, IcebergSchemaProvider>,
    ) -> Result<IcebergCatalogProvider> {
        for (table, snapshot) in self.tables {
            let ns = table.identifier().namespace().clone();
            let schema = schemas
                .entry(ns.clone())
                .or_insert_with(|| IcebergSchemaProvider::detached(ns));
            schema.add_static_table(table, snapshot)?;
        }

        let mut by_name = HashMap::with_capacity(schemas.len());
        for (ns, schema) in schemas {
            if by_name.insert(ns.to_string(), Arc::new(schema)).is_some() {
                return config_err!(
                    "Multiple Iceberg namespaces map to DataFusion schema {ns}"
                );
            }
        }
        Ok(IcebergCatalogProvider { schemas: by_name })
    }
}
