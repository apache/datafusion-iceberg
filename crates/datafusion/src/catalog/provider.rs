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
use datafusion::error::Result;
use iceberg::Catalog;

use super::builder::IcebergCatalogProviderBuilder;
use super::schema::IcebergSchemaProvider;

/// Exposes Iceberg namespaces as DataFusion schemas.
#[derive(Debug)]
pub struct IcebergCatalogProvider {
    pub(super) schemas: HashMap<String, Arc<IcebergSchemaProvider>>,
}

impl IcebergCatalogProvider {
    /// Configures catalog-backed tables, detached tables, or historical snapshots.
    pub fn builder() -> IcebergCatalogProviderBuilder {
        IcebergCatalogProviderBuilder::default()
    }

    /// Discovers namespaces and table names in the given Iceberg catalog.
    pub async fn try_new(client: Arc<dyn Catalog>) -> Result<Self> {
        Self::builder().with_iceberg_catalog(client).build().await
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
