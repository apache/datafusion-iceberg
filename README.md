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

Pass a REST client, an in-memory catalog, or a caching wrapper to
`IcebergCatalogProvider::catalog_builder(client).build().await?`. To expose a fixed
set of writable tables, supply their identifiers before building.

```rust
let reporting = IcebergCatalogProvider::catalog_builder(client)
    .with_fixed_tables([TableIdent::from_strs(["sales", "orders"])?])
    .build().await?;
let archive = IcebergCatalogProvider::static_builder()
    .add_static_table(orders)
    .add_snapshot(shipments, snapshot_id)
    .build()?;
```

The workspace uses a pinned `iceberg-rust` Git revision. Applications that
also depend on Iceberg crates should use the same revision shown in
[`Cargo.toml`](Cargo.toml) so Cargo uses one Iceberg crate source.

## Scan runtime configuration

Use `IcebergTableProviderOptions { runtime: Some(runtime) }` to override the
Iceberg runtime used by scans. Install these options with:

- `IcebergTableProvider::with_options` for a directly registered table;
- `with_table_options` on the live or static catalog builder;
- `IcebergTableProviderFactory::with_table_options` for SQL external tables.

Eager discovery is polled on the configured I/O runtime, and readers receive its
I/O and CPU handles. Dropping scan planning cancels its spawned discovery future.
Catalog/metadata lookup and consumption of lazy discovery streams stay on the
caller. This setting does not move all query execution onto the Iceberg runtime,
and does not change write behavior. Keep the underlying Tokio runtimes alive
while using the provider. Without an override, existing runtime behavior is
unchanged.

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
