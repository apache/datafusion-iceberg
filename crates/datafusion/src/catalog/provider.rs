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
use iceberg::{Catalog, SessionCatalog, SessionContext};

use super::builder::{IcebergCatalogProviderBuilder, IcebergStaticCatalogBuilder};
use super::schema::IcebergSchemaProvider;
use super::session::BoundCatalog;

/// Exposes Iceberg namespaces as DataFusion schemas.
#[derive(Debug)]
pub struct IcebergCatalogProvider {
    pub(super) schemas: HashMap<String, Arc<IcebergSchemaProvider>>,
}

impl IcebergCatalogProvider {
    /// Starts a live catalog builder with a REST client, in-memory catalog, or caching wrapper.
    /// By default, building the provider discovers namespaces and table names.
    pub fn from_catalog(catalog: Arc<dyn Catalog>) -> IcebergCatalogProviderBuilder {
        IcebergCatalogProviderBuilder::new(catalog)
    }

    /// Binds a trusted context to a shared Iceberg session catalog before discovery.
    /// Reads, writes, and transaction retries use the same context.
    pub fn from_session_catalog(
        catalog: Arc<dyn SessionCatalog>,
        context: SessionContext,
    ) -> IcebergCatalogProviderBuilder {
        Self::from_catalog(Arc::new(BoundCatalog::new(catalog, context)))
    }

    /// Starts an empty catalog of detached tables and historical snapshots.
    pub fn static_builder() -> IcebergStaticCatalogBuilder {
        IcebergStaticCatalogBuilder::default()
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
