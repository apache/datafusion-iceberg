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

//! Catalog calls made by a request-scoped DataFusion session.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use datafusion::arrow::util::pretty::pretty_format_batches;
use datafusion::prelude::SessionContext;
use iceberg::table::Table;
use iceberg::{
    Catalog, Namespace, NamespaceIdent, Result, SessionCatalog,
    SessionContext as IcebergSession, TableCommit, TableCreation, TableIdent,
};
use iceberg_datafusion::IcebergCatalogProvider;
use iceberg_datafusion_test_tools::FixtureCatalog;

#[tokio::test]
async fn scoped_catalog_uses_the_same_identity_for_lookup_and_commit()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let fixtures = FixtureCatalog::try_new().await?;
    let backend = Arc::new(RecordingCatalog {
        inner: fixtures.catalog(),
        calls: Mutex::default(),
    });
    let sales = NamespaceIdent::new("sales".into());
    backend
        .inner
        .create_namespace(&sales, HashMap::new())
        .await?;
    let alice = IcebergSession::builder()
        .session_id("alice-session".into())
        .build();
    let warehouse = IcebergCatalogProvider::builder()
        .with_session_catalog(backend.clone(), alice)
        .with_namespaces([sales.clone()])
        .build()
        .await?;
    let bob = IcebergSession::builder()
        .session_id("bob-session".into())
        .build();
    let reporting = IcebergCatalogProvider::builder()
        .with_session_catalog(backend.clone(), bob)
        .with_fixed_tables([TableIdent::new(sales, "orders".into())])
        .build()
        .await?;
    let writer = SessionContext::new();
    writer.register_catalog("warehouse", Arc::new(warehouse));
    let reader = SessionContext::new();
    reader.register_catalog("reporting", Arc::new(reporting));
    assert!(
        reader
            .table_provider("reporting.sales.hidden")
            .await
            .is_err()
    );
    assert!(backend.calls.lock().unwrap().is_empty());

    writer
        .sql("CREATE TABLE warehouse.sales.orders (id INT)")
        .await?
        .collect()
        .await?;
    writer
        .sql("INSERT INTO warehouse.sales.orders VALUES (7)")
        .await?
        .collect()
        .await?;
    let writes = std::mem::take(&mut *backend.calls.lock().unwrap());
    assert!(
        writes.iter().all(|(session, _)| session == "alice-session"),
        "{writes:?}"
    );
    assert!(writes.iter().any(|(_, op)| *op == "load_table"));
    assert!(writes.iter().any(|(_, op)| *op == "create_table"));
    assert!(writes.iter().any(|(_, op)| *op == "update_table"));

    let rows = reader
        .sql("SELECT id FROM reporting.sales.orders")
        .await?
        .collect()
        .await?;
    insta::assert_snapshot!(pretty_format_batches(&rows)?.to_string(), @r"
    +----+
    | id |
    +----+
    | 7  |
    +----+");
    let reads = backend.calls.lock().unwrap();
    assert_eq!(
        &*reads,
        &[
            ("bob-session".into(), "load_table"),
            ("bob-session".into(), "load_table")
        ]
    );
    Ok(())
}

/// Records the context at the Iceberg boundary and delegates storage and commits
/// to the fixture's real in-memory catalog.
#[derive(Debug)]
struct RecordingCatalog {
    inner: Arc<dyn Catalog>,
    calls: Mutex<Vec<(String, &'static str)>>,
}

impl RecordingCatalog {
    fn record(&self, context: &IcebergSession, operation: &'static str) -> &dyn Catalog {
        self.calls
            .lock()
            .unwrap()
            .push((context.session_id().into(), operation));
        self.inner.as_ref()
    }
}

#[async_trait]
impl SessionCatalog for RecordingCatalog {
    async fn list_namespaces(
        &self,
        context: &IcebergSession,
        parent: Option<&NamespaceIdent>,
    ) -> Result<Vec<NamespaceIdent>> {
        self.record(context, "list_namespaces")
            .list_namespaces(parent)
            .await
    }

    async fn create_namespace(
        &self,
        context: &IcebergSession,
        namespace: &NamespaceIdent,
        properties: HashMap<String, String>,
    ) -> Result<Namespace> {
        self.record(context, "create_namespace")
            .create_namespace(namespace, properties)
            .await
    }

    async fn get_namespace(
        &self,
        context: &IcebergSession,
        namespace: &NamespaceIdent,
    ) -> Result<Namespace> {
        self.record(context, "get_namespace")
            .get_namespace(namespace)
            .await
    }

    async fn namespace_exists(
        &self,
        context: &IcebergSession,
        namespace: &NamespaceIdent,
    ) -> Result<bool> {
        self.record(context, "namespace_exists")
            .namespace_exists(namespace)
            .await
    }

    async fn update_namespace(
        &self,
        context: &IcebergSession,
        namespace: &NamespaceIdent,
        properties: HashMap<String, String>,
    ) -> Result<()> {
        self.record(context, "update_namespace")
            .update_namespace(namespace, properties)
            .await
    }

    async fn drop_namespace(
        &self,
        context: &IcebergSession,
        namespace: &NamespaceIdent,
    ) -> Result<()> {
        self.record(context, "drop_namespace")
            .drop_namespace(namespace)
            .await
    }

    async fn list_tables(
        &self,
        context: &IcebergSession,
        namespace: &NamespaceIdent,
    ) -> Result<Vec<TableIdent>> {
        self.record(context, "list_tables")
            .list_tables(namespace)
            .await
    }

    async fn create_table(
        &self,
        context: &IcebergSession,
        namespace: &NamespaceIdent,
        creation: TableCreation,
    ) -> Result<Table> {
        self.record(context, "create_table")
            .create_table(namespace, creation)
            .await
    }

    async fn load_table(
        &self,
        context: &IcebergSession,
        table: &TableIdent,
    ) -> Result<Table> {
        self.record(context, "load_table").load_table(table).await
    }

    async fn drop_table(
        &self,
        context: &IcebergSession,
        table: &TableIdent,
    ) -> Result<()> {
        self.record(context, "drop_table").drop_table(table).await
    }

    async fn purge_table(
        &self,
        context: &IcebergSession,
        table: &TableIdent,
    ) -> Result<()> {
        self.record(context, "purge_table").purge_table(table).await
    }

    async fn table_exists(
        &self,
        context: &IcebergSession,
        table: &TableIdent,
    ) -> Result<bool> {
        self.record(context, "table_exists")
            .table_exists(table)
            .await
    }

    async fn rename_table(
        &self,
        context: &IcebergSession,
        src: &TableIdent,
        dest: &TableIdent,
    ) -> Result<()> {
        self.record(context, "rename_table")
            .rename_table(src, dest)
            .await
    }

    async fn register_table(
        &self,
        context: &IcebergSession,
        table: &TableIdent,
        metadata_location: String,
    ) -> Result<Table> {
        self.record(context, "register_table")
            .register_table(table, metadata_location)
            .await
    }

    async fn update_table(
        &self,
        context: &IcebergSession,
        commit: TableCommit,
    ) -> Result<Table> {
        self.record(context, "update_table")
            .update_table(commit)
            .await
    }
}
