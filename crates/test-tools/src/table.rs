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
use std::str::FromStr;
use std::sync::Arc;

use datafusion::arrow::datatypes::SchemaRef;
use datafusion::common::{exec_datafusion_err, exec_err};
use datafusion::error::Result;
use iceberg::arrow::schema_to_arrow_schema;
use iceberg::memory::MemoryCatalog;
use iceberg::spec::{
    NullOrder, Schema, SortDirection, SortField, SortOrder, TableMetadata, Transform,
    UnboundPartitionField, UnboundPartitionSpec,
};
use iceberg::table::Table;
use iceberg::{Catalog, MetadataLocation, TableCreation, TableIdent};
use tempfile::TempDir;

use crate::Append;
use crate::error::df_err;

/// Describes a new table, which [`TableBuilder::create`] then creates.
///
/// It covers what is fixed at creation: schema, partition spec, sort order
/// and properties. The table starts with no snapshot; add data with
/// [`FixtureTable::append`].
pub struct TableBuilder {
    catalog: Arc<MemoryCatalog>,
    directory: Arc<TempDir>,
    ident: TableIdent,
    schema: Schema,
    partition_fields: Vec<(String, Transform)>,
    sort_fields: Vec<(String, SortDirection, NullOrder)>,
    properties: HashMap<String, String>,
}

impl TableBuilder {
    pub(crate) fn new(
        catalog: Arc<MemoryCatalog>,
        directory: Arc<TempDir>,
        ident: TableIdent,
        schema: Schema,
    ) -> Self {
        Self {
            catalog,
            directory,
            ident,
            schema,
            partition_fields: Vec::new(),
            sort_fields: Vec::new(),
            properties: HashMap::new(),
        }
    }

    /// Partitions the table by `transform` of top-level `column`. The
    /// partition field is named after the column, suffixed with the transform
    /// unless it's the identity, as Iceberg Java names them.
    pub fn partition_by(
        mut self,
        column: impl Into<String>,
        transform: Transform,
    ) -> Self {
        self.partition_fields.push((column.into(), transform));
        self
    }

    /// Adds top-level `column` to the table's sort order, after the columns of
    /// earlier calls, so the first call's column is the primary sort key.
    /// [`Append`] writes each file's rows in this order and records it in the
    /// file metadata.
    pub fn sort_by(
        mut self,
        column: impl Into<String>,
        direction: SortDirection,
        null_order: NullOrder,
    ) -> Self {
        self.sort_fields
            .push((column.into(), direction, null_order));
        self
    }

    /// Sets table property `key`, e.g. a `write.parquet.*` setting.
    pub fn property(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.properties.insert(key.into(), value.into());
        self
    }

    /// Creates the table in the catalog, with format version 2, creating its
    /// namespace too if needed.
    pub async fn create(self) -> Result<FixtureTable> {
        let mut partition_spec = UnboundPartitionSpec::builder();
        for (column, transform) in self.partition_fields {
            let source = self.schema.field_by_name(&column).ok_or_else(|| {
                exec_datafusion_err!("cannot partition by {column}: no such column")
            })?;
            partition_spec = partition_spec
                .add_partition_field(
                    UnboundPartitionField::builder()
                        .source_ids(vec![source.id])
                        .name(partition_field_name(&column, transform))
                        .transform(transform)
                        .build()
                        .map_err(df_err)?,
                )
                .map_err(df_err)?;
        }
        let mut sort_order = SortOrder::builder();
        for (column, direction, null_order) in self.sort_fields {
            let source = self.schema.field_by_name(&column).ok_or_else(|| {
                exec_datafusion_err!("cannot sort by {column}: no such column")
            })?;
            sort_order.with_sort_field(
                SortField::builder()
                    .source_id(source.id)
                    .transform(Transform::Identity)
                    .direction(direction)
                    .null_order(null_order)
                    .build(),
            );
        }

        let namespace = self.ident.namespace();
        if !self
            .catalog
            .namespace_exists(namespace)
            .await
            .map_err(df_err)?
        {
            self.catalog
                .create_namespace(namespace, HashMap::new())
                .await
                .map_err(df_err)?;
        }
        let table = self
            .catalog
            .create_table(
                namespace,
                TableCreation::builder()
                    .name(self.ident.name().to_string())
                    .schema(self.schema)
                    .partition_spec(partition_spec.build())
                    .sort_order(sort_order.build_unbound().map_err(df_err)?)
                    .properties(self.properties)
                    .build(),
            )
            .await
            .map_err(df_err)?;
        Ok(FixtureTable {
            catalog: self.catalog,
            table,
            _directory: self.directory,
        })
    }
}

fn partition_field_name(column: &str, transform: Transform) -> String {
    let suffix = match transform {
        Transform::Identity => return column.to_string(),
        Transform::Bucket(_) => "bucket",
        Transform::Truncate(_) => "trunc",
        Transform::Year => "year",
        Transform::Month => "month",
        Transform::Day => "day",
        Transform::Hour => "hour",
        Transform::Void => "null",
        Transform::Unknown => "unknown",
    };
    format!("{column}_{suffix}")
}

/// A table created by a [`TableBuilder`], and the handle for changing it.
///
/// It tracks the table as of its latest commit, so [`FixtureTable::table`]
/// reflects every change made through it. Changes made in other ways, such as
/// SQL `INSERT`s, aren't seen until the table is loaded from the catalog again.
/// It keeps its files, which live in its catalog's directory, until dropped.
pub struct FixtureTable {
    catalog: Arc<MemoryCatalog>,
    table: Table,
    _directory: Arc<TempDir>,
}

impl FixtureTable {
    /// The table as of its latest commit through this handle.
    pub fn table(&self) -> &Table {
        &self.table
    }

    /// The table's name in the catalog.
    pub fn ident(&self) -> &TableIdent {
        self.table.identifier()
    }

    /// The catalog holding the table, e.g. to register it with an Iceberg catalog
    /// provider.
    pub fn catalog(&self) -> Arc<dyn Catalog> {
        self.catalog.clone()
    }

    /// The table's current schema, as a DataFusion schema.
    pub fn schema(&self) -> Result<SchemaRef> {
        let schema = schema_to_arrow_schema(self.table.metadata().current_schema())
            .map_err(df_err)?;
        Ok(Arc::new(schema))
    }

    /// The table's current metadata file.
    pub fn metadata_location(&self) -> Result<&str> {
        self.table.metadata_location_result().map_err(df_err)
    }

    /// Starts a commit that appends data files.
    pub fn append(&mut self) -> Append<'_> {
        Append::new(self)
    }

    /// Adds `schema` and sets it as the table's current schema.
    pub async fn set_current_schema(&mut self, schema: Schema) -> Result<()> {
        let metadata = self
            .table
            .metadata()
            .clone()
            .into_builder(Some(self.metadata_location()?.to_string()))
            .add_current_schema(schema)
            .map_err(df_err)?
            .build()
            .map_err(df_err)?
            .metadata;
        self.commit(metadata).await
    }

    /// Makes `metadata` the table's current metadata.
    ///
    /// iceberg-rust's catalogs only accept commits built from transaction
    /// actions, and there is none for some of the changes fixtures need, such
    /// as choosing snapshot ids. This writes the next metadata file and then
    /// re-registers the table under it, which the in-memory catalog does
    /// without touching the table's files. Fails if the catalog's table no
    /// longer points at this handle's metadata, e.g. after an `INSERT INTO`
    /// through the catalog, instead of silently discarding that change.
    pub(crate) async fn commit(&mut self, metadata: TableMetadata) -> Result<()> {
        let location = MetadataLocation::from_str(self.metadata_location()?)
            .map_err(df_err)?
            .with_next_version();
        metadata
            .write_to(self.table.file_io(), &location)
            .await
            .map_err(df_err)?;
        let ident = self.ident().clone();
        let current = self.catalog.load_table(&ident).await.map_err(df_err)?;
        if current.metadata_location() != self.table.metadata_location() {
            return exec_err!(
                "{ident} changed in the catalog after this handle last saw it"
            );
        }
        self.catalog.drop_table(&ident).await.map_err(df_err)?;
        self.table = self
            .catalog
            .register_table(&ident, location.to_string())
            .await
            .map_err(df_err)?;
        Ok(())
    }
}
