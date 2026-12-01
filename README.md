<!--
  ~ Licensed to the Apache Software Foundation (ASF) under one
  ~ or more contributor license agreements.  See the NOTICE file
  ~ distributed with this work for additional information
  ~ regarding copyright ownership.  The ASF licenses this file
  ~ to you under the Apache License, Version 2.0 (the
  ~ "License"); you may not use this file except in compliance
  ~ with the License.  You may obtain a copy of the License at
  ~
  ~   http://www.apache.org/licenses/LICENSE-2.0
  ~
  ~ Unless required by applicable law or agreed to in writing,
  ~ software distributed under the License is distributed on an
  ~ "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
  ~ KIND, either express or implied.  See the License for the
  ~ specific language governing permissions and limitations
  ~ under the License.
-->

# Apache Iceberg Table Provider for Apache DataFusion

This repository connects [Apache Iceberg](https://iceberg.apache.org/) tables to
[Apache DataFusion](https://datafusion.apache.org/). The `iceberg-datafusion`
crate provides table providers for querying Iceberg data and for inserting rows
through an Iceberg catalog.

## Workspace

- [`crates/datafusion`](crates/datafusion): the DataFusion integration library.
- [`crates/sqllogictest`](crates/sqllogictest): SQL logic tests for the integration.
- [`crates/playground`](crates/playground): a command-line SQL playground backed
  by DataFusion and Iceberg catalogs.
- [`crates/test-tools`](crates/test-tools): builders for the Iceberg tables the
  tests read.

## Query an existing table

Register `IcebergTableProviderFactory` in a DataFusion session, then point an
external table at an existing Iceberg metadata file:

```rust
use std::sync::Arc;

use datafusion::execution::session_state::SessionStateBuilder;
use datafusion::prelude::SessionContext;
use iceberg_datafusion::IcebergTableProviderFactory;

async fn query_table() -> datafusion::error::Result<()> {
    let mut state = SessionStateBuilder::new().with_default_features().build();
    state.table_factories_mut().insert(
        "ICEBERG".to_string(),
        Arc::new(IcebergTableProviderFactory::new()),
    );
    let ctx = SessionContext::new_with_state(state);

    ctx.sql(
        "CREATE EXTERNAL TABLE trips STORED AS ICEBERG \
         LOCATION '/absolute/path/to/table/metadata/v1.metadata.json'",
    )
    .await?
    .collect()
    .await?;

    let batches = ctx
        .sql("SELECT * FROM trips LIMIT 10")
        .await?
        .collect()
        .await?;
    println!("{batches:?}");
    Ok(())
}
```

Replace the metadata path with one from an existing table whose data files are
accessible to the process. External-table registration reads an existing table;
it does not create one. For catalog-backed access and inserts, register an
`IcebergCatalogProvider` with a configured Iceberg `Catalog`. See the
[catalog provider](crates/datafusion/tests/catalog_provider.rs) and
[insert](crates/datafusion/tests/insert_into.rs) tests for examples.

## Register an Iceberg catalog

A REST client, an in-memory Iceberg catalog, or a caching catalog wrapper can all
be passed to the same builder. This example exposes two live tables. It derives
their namespaces locally and loads a table when a query references it.

```rust
let reporting = IcebergCatalogProvider::from_catalog(client)
    .with_fixed_tables([
        TableIdent::from_strs(["sales", "orders"])?,
        TableIdent::from_strs(["sales", "customers"])?,
    ])
    .build()
    .await?;

ctx.register_catalog("reporting", Arc::new(reporting));
ctx.sql("SELECT * FROM reporting.sales.orders").await?.show().await?;
```

For tables already loaded into memory, start with an empty static builder.
Each call adds one table under its Iceberg identifier. Building the provider
is synchronous.

```rust
let exported = IcebergCatalogProvider::static_builder()
    .add_static_table(orders)
    .add_snapshot(shipments, snapshot_id)
    .build()?;
ctx.register_catalog("exported", Arc::new(exported));
```

| Live catalog configuration | Behavior |
| --- | --- |
| `from_catalog(client)` | Discover namespaces and table names at registration. Queries load the current table through the supplied client. |
| `from_session_catalog(client, context)` | Bind one trusted Iceberg context to a shared session catalog for discovery, reads, and commits. Register the result in the corresponding request's DataFusion session. |
| `with_namespaces([ns])` | Resolve tables directly in the supplied namespaces without listing the backend. Synchronous listings show names observed so far. |
| `with_fixed_tables([ident])` | Restrict live lookups to the supplied identifiers. They support appends and have fixed membership. |

Live builders also accept detached tables via `add_static_table` and `add_snapshot`.
A static registration takes precedence over a discovered table with the same
identifier. Duplicate explicit live and static registrations produce a build
error. Metadata suffixes such as `orders$snapshots` resolve through the same
catalog. Cache configuration belongs to the supplied Iceberg client.

For direct table registration, use `IcebergTableProvider::from_catalog(client, ident)`
for a live table or `IcebergTableProvider::from_table(table, snapshot_id)` for a
detached table. Pass `None` for the current snapshot of the supplied metadata.
Plan codecs can downcast either registration to `IcebergTableProvider` and inspect
the catalog identifier or detached table and snapshot ID through `source()`.

The workspace uses a pinned `iceberg-rust` Git revision. Applications that
also depend on Iceberg crates should use the same revision shown in
[`Cargo.toml`](Cargo.toml) so Cargo uses one Iceberg crate source.

## Development

The repository's [`rust-toolchain.toml`](rust-toolchain.toml) selects the Rust
toolchain used by CI. From the repository root, run:

```sh
cargo fmt --all -- --check
cargo clippy --workspace --locked --all-targets -- -D warnings
cargo test --workspace --locked
```

This project is licensed under the Apache License, Version 2.0. See
[`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
