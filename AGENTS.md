<!---
  Licensed to the Apache Software Foundation (ASF) under one
  or more contributor license agreements.  See the NOTICE file
  distributed with this work for additional information
  regarding copyright ownership.  The ASF licenses this file
  to you under the Apache License, Version 2.0 (the
  "License"); you may not use this file except in compliance
  with the License.  You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

  Unless required by applicable law or agreed to in writing,
  software distributed under the License is distributed on an
  "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
  KIND, either express or implied.  See the License for the
  specific language governing permissions and limitations
  under the License.
-->

# Agent Guidelines for Apache DataFusion Iceberg

Apache DataFusion integration for Apache Iceberg: catalog/table providers and physical operators that let DataFusion read and append to Iceberg tables. The code and its git history were ported from `apache/iceberg-rust`, so older commits and issue links refer to that repo.

| Directory | Package | Purpose |
|---|---|---|
| `crates/datafusion` | `iceberg-datafusion` | The published library |
| `crates/sqllogictest` | `iceberg-sqllogictest` | SQL-level test harness (unpublished) |
| `crates/playground` | `iceberg-playground` | REPL CLI built on `datafusion-cli` (unpublished) |
| `crates/test-tools` | `iceberg-datafusion-test-tools` | Builders for the Iceberg tables tests read (unpublished) |

## Before Committing

CI runs these checks. Run them and fix any errors before committing; `cargo fmt --all` fixes formatting.

```sh
cargo fmt --all -- --check
cargo clippy --workspace --locked --all-targets -- -D warnings
cargo clippy --workspace --locked --all-targets --all-features -- -D warnings
cargo test --workspace --locked --all-features
```

- The Rust toolchain is pinned to 1.98.1 in `rust-toolchain.toml`. The same version is repeated in `.github/actions/setup-rust/action.yml`, so bump both together.
- `--locked`: any dependency change must include the updated `Cargo.lock`.
- The workspace lint `unused_qualifications = "deny"` fails compilation (not just clippy) when a path is spelled out but already imported, e.g. `std::sync::Arc::new` after `use std::sync::Arc`.
- rustfmt is configured with `max_width = 90`.

## Testing

```sh
cargo test -p iceberg-datafusion --lib <name_substring>                          # unit tests
cargo test -p iceberg-datafusion --test integration <module>::<name>            # integration tests, e.g. filter_pushdown::
cargo test -p iceberg-sqllogictest --test sqllogictests -- <schedule_substring> # e.g. basic_queries
cargo insta test -p iceberg-datafusion --review                                  # review inline snapshots
cargo run -p iceberg-playground -- --rc <catalogs.toml>                          # REPL; defaults to ~/.icebergrc
```

Tests are self-contained (in-memory catalogs, temp dirs, checked-in metadata JSON); no Docker or external services are needed.

Build test tables with `iceberg-datafusion-test-tools` rather than by hand or by committing data files. A `FixtureCatalog` is an in-memory catalog over a temp dir, not tied to any dataset. `fixtures.table(ident, schema).partition_by(..).sort_by(..).create()` creates a table, and each `table.append().file(batch)...commit()` adds one snapshot in which every batch becomes exactly one data file. On a table with a sort order, each file is written in that order and records it. Snapshot ids count up from 1, so snapshots can show them. Data files are written with iceberg-rust's writers, not this crate's insert path, so they carry real column statistics and a writer bug can't hide a reader bug. `create_taxi_table` generates a deterministic, synthetic stand-in for NYC taxi trips: 7 days × 25,000 rows, identity-partitioned on `pickup_date`, sorted by `pickup_at`, one file per day.

Write integration tests with `IcebergTestHarness` from the test tools, configured in one builder chain:

```rust
let (plan, batches) = IcebergTestHarness::builder()
    .with_iceberg_table_factory(IcebergTableProviderFactory::new())
    .with_table(create_taxi_table().await?)
    .query("SELECT COUNT(*) FROM taxi")
    .await?;
```

The harness doesn't depend on `iceberg-datafusion`, so each test hands it the `ICEBERG` table factory with `with_iceberg_table_factory(..)`. `with_table` registers a table under its name with `CREATE EXTERNAL TABLE`, so it uses a detached `IcebergTableProvider`. For metadata tables or the catalog-backed provider, also register a catalog built with `IcebergCatalogProvider::catalog_builder(table.catalog())` with `with_catalog(..)`. Other builder methods: `with_session_extension`, `with_config_option`, `with_table_option`, `with_metadata` and `configure_session`.

Integration tests live in `crates/datafusion/tests/`, one file per area (`filter_pushdown.rs`, `insert_into.rs`, `metadata_tables.rs`, `schema_evolution.rs`, ...); add a test to the file for what it tests rather than starting a catch-all. There's no shared test module: put setup in the harness or the test tools if many tests need it, and otherwise inline it. Tests of the catalog provider itself build their `SessionContext` directly and register a catalog built with `IcebergCatalogProvider::catalog_builder(fixtures.catalog())` in it.

The playground config holds `[[catalogs]]` entries with `name`, `type` (`rest` or `memory`), and a `[catalogs.config]` table of string properties.

## Architecture (`crates/datafusion`)

### Catalog → schema → table

`IcebergCatalogProvider::catalog_builder(client)` discovers namespaces and table names at construction. Namespaces stay fixed, but table lookups, `CREATE TABLE` and `DROP TABLE` ask the catalog, so they see tables other clients create or drop later. The listed names still back `table_names` and `table_exist`, so listings miss tables other clients create, and `CREATE EXTERNAL TABLE` checks existence against the list. `with_fixed_tables` supplies the names locally and allows appends with fixed membership. `static_builder()` accepts detached tables and historical snapshots and builds a read-only catalog synchronously.

- Names like `<table>$snapshots`, `$manifests`, and `$history` resolve to `IcebergMetadataTableProvider`.
- SQL `CREATE TABLE` and `DROP TABLE` reach the *synchronous* `SchemaProvider::register_table` and `deregister_table` methods, which call the async catalog through `spawn_blocking` + `block_on`. Both reject names containing `$`, which lookups read as metadata tables. `register_table` rejects input tables that contain rows, so CTAS isn't supported. It auto-assigns field IDs and uses format V2 unless the schema needs V3.

### Table providers (`table_provider/`)

- `IcebergTableProvider` has a single scan implementation. A live source holds a catalog and table identifier, refreshes metadata for each scan and append, and keeps the Arrow schema resolved during planning. A detached source holds a read-only table with an optional snapshot ID.
- **`IcebergTableProviderFactory`**: handles `CREATE EXTERNAL TABLE t STORED AS ICEBERG LOCATION '<metadata.json>'` and produces a static provider. Bare names get the `default` namespace. Schema, partition, and order clauses are rejected.

### Read path and filter pushdown

`FileScanTaskProviderBuilder` converts the projection to column names and the filters to a single Iceberg `Predicate` (`read/predicate.rs`). Lazy discovery advertises the session's target partition count and shares one discovery stream per execution. In a parallel lazy scan, a producer sends planned file tasks to one unbounded Flume queue. Each partition takes a receiver on first poll; a late reader can claim remaining tasks without restarting discovery. A single-partition scan reads directly without a queue. Use DataFusion's `reset_plan_states` to run the same parallel scan again; partition-open order is not an execution boundary. `IcebergDataSource` reads tasks with a shared `ArrowReader` and applies fetch per partition. Eager planning still collects tasks into round-robin groups.

The base table provider reports every filter as `Inexact`, so DataFusion re-applies the original filters after the scan. The pushed-down predicate therefore only has to be *implied by* the original filter. It may match extra rows but must never drop a row that matches. Unconvertible parts are dropped: an `AND` keeps whichever side converted, while an `OR` needs both sides. Preserve this soundness rule when extending `predicate.rs`; for example, it is why casts and some NaN arithmetic are deliberately not pushed down. Comparisons and `IN` lists with float literals go through `float_comparison` and `float_in_list`, because DataFusion and Iceberg compare NaN and -0.0 differently. When the filter can match a NaN row, as `<`, `>`, `!=` and `NOT IN` can, the translation adds `OR col IS NAN`. iceberg-rust evaluates `IS NAN` from the file's NaN count when deciding whether to skip a file, but Parquet statistics have no NaN counts, so such a filter skips no row groups or pages (`filter_pushdown::nan_tests_prevent_row_group_pruning`, apache/iceberg-rust#3885). Removing a cast is left to DataFusion's simplifier (`unwrap_cast_in_comparison`), which rewrites a comparison only when the result doesn't change.

When adding state to `IcebergDataSource`, encode it in `IcebergPhysicalCodec` (`codec/`, `proto` feature) and cover it in `tests/physical_codec.rs`; otherwise decoded plans silently drop it.

### Write path (`IcebergTableProvider::insert_into`)

```
input                      for a partitioned table, exactly the table's columns in table order, which `IcebergWriteExec::try_new` checks
 → (optimizer) hash exchange for `write.distribution-mode=hash` or `range` on partitioned tables, if the input needs repartitioning
 → (optimizer) local sort    for `write.datafusion.fanout.enabled=false` on partitioned tables, if the input needs sorting
 → IcebergWriteExec        per partition: `TaskWriter` computes the partition values, writes Parquet files and emits Avro-serialized DataFiles in a `data_files: LargeBinary` column
 → CoalescePartitionsExec
 → DataSinkExec            single partition, with an `IcebergCommitSink`: one `fast_append` transaction; outputs a `count` row
```

- **`TaskWriter`** uses `UnpartitionedWriter` for unpartitioned tables. Partitioned tables default to `FanoutWriter`, which accepts unsorted rows and keeps multiple files open. Disabling fanout selects `ClusteredWriter`, which writes one partition at a time.
- **Partition values** are computed in `TaskWriter` by iceberg-rust's `RecordBatchPartitionSplitter::try_new_with_computed_values`, which reads the source columns by position. That is safe there because `IcebergWriteExec::try_new` checks the input's columns, and runs again whenever an optimizer rule replaces the input. Don't read columns by position in a `PhysicalExpr`: rules such as `ProjectionPushdown` move it onto other inputs and only rewrite its `Column` children (#35).
- **Partition keys** (`write/partition.rs`) are the same transforms as DataFusion expressions, used for both `KeyPartitioned` and the clustered writer's local ordering: an identity field is its source column, a nested source is read with `get_field`, a void field has no key, and the other transforms call the functions in `functions.rs`, which wrap iceberg-rust's transforms.
- **Transform functions** (`functions.rs`) that keep their input's order declare it in `output_ordering`, so input already sorted by a source column needs no sort. DataFusion trusts the declared order and nullability, so a function that declares either must fail on a value it can't represent, not return a null or wrapped one. Distributed engines must register the functions on their workers, because plans encode them by name.
- **Input requirements** belong on `IcebergWriteExec` (e.g. `required_input_ordering`), not as nodes added in `insert_into`: the physical optimizer removes a `SortExec` or `RepartitionExec` that no parent requires.
- **Writer limits:** only Parquet is supported. The writer honors `write.parquet.*` table properties and table encryption. It matches columns by name, because DataFusion batches carry no field IDs.

### Errors

Library code returns `datafusion::error::Result`. Convert iceberg errors with `to_datafusion_error`, which encodes them as `DataFusionError::Context("IcebergError(<Kind>)", Execution(msg))`. `from_datafusion_error` reverses the encoding and keeps the `ErrorKind`. The kind list in `error.rs` is hand-maintained, so a new iceberg `ErrorKind` must be added there or it will round-trip as `Unexpected`.

## sqllogictest harness (`crates/sqllogictest`)

- It's a custom `harness = false` runner using libtest-mimic. Each TOML file in `testdata/schedules/` is one test: it declares engines and ordered `[[steps]]` that point at `.slt` files under `testdata/slts/`. An `.slt` file that no schedule references never runs.
- Each schedule gets a fresh `SessionContext` (`target_partitions = 4`, information_schema enabled, `iceberg.*` options registered) and a fresh in-memory Iceberg catalog. The catalog is registered as `default` with namespace `default`, so SQL addresses tables as `default.default.<table>`. `datafusion` is the only engine type. The `catalog` setting in a schedule is parsed but ignored.
- `engine/datafusion.rs` pre-creates the tables SQL can't express yet:
  - `test_partitioned_table`: identity-partitioned on `category`
  - `test_binary_table`
  - `test_encrypted_round_trip`: format V3, encrypted with in-memory KMS key `test-master-key`
  - `taxi`: the test tools' Taxi table, registered in DataFusion's default catalog as a detached `IcebergTableProvider`, so SQL addresses it as `taxi`. Only schedules whose engine sets `taxi = true` get it, e.g. `df = { type = "datafusion", taxi = true }`, because building it costs about a second per schedule

  All other tables are created by `CREATE TABLE` inside the `.slt` files.
- Several `.slt` files assert `EXPLAIN` output, such as `DataSourceExec: format=iceberg, projection=[...], predicate=..., fetch=...`. Changes to `IcebergDataSource::fmt_as`, to pushdown, or to the DataFusion version require updating those expectations by hand; the harness has no auto-complete mode.

## Dependencies

- **iceberg-rust:** `iceberg` and `iceberg-catalog-rest` are git dependencies on `apache/iceberg-rust`, pinned to the same `rev` in the root `Cargo.toml`. The writers, partition splitting, table properties, encryption, and metadata tables all come from there. A missing API usually has to land upstream first; then bump both `rev`s together.
- **Arrow/Parquet version:** DataFusion, iceberg-rust, and `crates/datafusion`'s direct `parquet` dependency must all resolve to one Arrow/Parquet version (currently 60.x). For that reason Dependabot skips semver-major `datafusion*`/`parquet` bumps. Do those upgrades manually, together with a compatible iceberg-rust `rev`. Float filter pushdown copies DataFusion's NaN rules, which apache/datafusion#26091 may change; `float_predicate_pushdown.slt` checks them, and the TODO on `float_comparison` says what to update.

## Conventions

- Reserve `mod.rs` and `lib.rs` for module declarations and public re-exports. Put implementations, constants, and unit tests in the corresponding named source files.
- New files need the ASF license header; copy it from a neighbouring file.
- Any GitHub Action added to a workflow must be on the ASF allowlist; the `asf-allowlist-check` workflow enforces this.
