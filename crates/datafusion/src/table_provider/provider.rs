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

use std::num::NonZeroUsize;
use std::sync::Arc;

use async_trait::async_trait;
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::catalog::Session;
use datafusion::common::utils::project_schema;
use datafusion::common::{
    config_datafusion_err, exec_datafusion_err, exec_err, not_impl_err,
};
use datafusion::datasource::sink::DataSinkExec;
use datafusion::datasource::source::DataSourceExec;
use datafusion::datasource::{TableProvider, TableType};
use datafusion::error::Result;
use datafusion::logical_expr::dml::InsertOp;
use datafusion::logical_expr::{Expr, TableProviderFilterPushDown};
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
use iceberg::arrow::schema_to_arrow_schema;
use iceberg::table::Table;
use iceberg::{Catalog, TableIdent};
use tokio::sync::oneshot;

use super::IcebergTableProviderOptions;
use crate::read::{FileScanTaskProviderBuilder, IcebergDataSource};
use crate::to_datafusion_error;
use crate::write::commit::IcebergCommitSink;
use crate::write::exec::IcebergWriteExec;
use crate::write::project::project_with_partition;
use crate::write::repartition::repartition;

/// A DataFusion provider for an Iceberg base table. The source determines how
/// to resolve a scan and whether the table can accept an append.
#[derive(Debug, Clone)]
pub struct IcebergTableProvider {
    source: IcebergTableSource,
    schema: SchemaRef,
    options: IcebergTableProviderOptions,
}

/// The information needed to reopen a live table or reproduce a detached scan.
#[derive(Debug, Clone)]
pub enum IcebergTableSource {
    /// Each scan or append loads this identifier through the catalog.
    Catalog {
        catalog: Arc<dyn Catalog>,
        ident: TableIdent,
    },
    /// Reads the supplied metadata, optionally at a specific snapshot.
    Static {
        table: Table,
        snapshot_id: Option<i64>,
    },
}

impl IcebergTableProvider {
    /// Resolves a live table's schema. Subsequent scans and appends refresh
    /// through the same Iceberg catalog.
    pub async fn from_catalog(
        catalog: Arc<dyn Catalog>,
        ident: TableIdent,
    ) -> Result<Self> {
        let table = catalog
            .load_table(&ident)
            .await
            .map_err(to_datafusion_error)?;
        Self::from_loaded(catalog, ident, &table)
    }

    pub(crate) fn from_loaded(
        catalog: Arc<dyn Catalog>,
        ident: TableIdent,
        table: &Table,
    ) -> Result<Self> {
        let schema = schema_to_arrow_schema(table.metadata().current_schema())
            .map_err(to_datafusion_error)?;
        Ok(Self {
            source: IcebergTableSource::Catalog { catalog, ident },
            schema: Arc::new(schema),
            options: IcebergTableProviderOptions::default(),
        })
    }

    /// Opens a detached table. A snapshot ID selects both the historical
    /// schema and data. With `None` the supplied metadata determines both.
    pub fn from_table(table: Table, snapshot_id: Option<i64>) -> Result<Self> {
        let metadata = table.metadata();
        let iceberg_schema = match snapshot_id {
            Some(id) => metadata
                .snapshot_by_id(id)
                .ok_or_else(|| {
                    exec_datafusion_err!(
                        "snapshot id {id} not found in table {}",
                        table.identifier()
                    )
                })?
                .schema(metadata)
                .map_err(to_datafusion_error)?,
            None => metadata.current_schema().clone(),
        };
        let schema =
            schema_to_arrow_schema(&iceberg_schema).map_err(to_datafusion_error)?;
        Ok(Self {
            source: IcebergTableSource::Static { table, snapshot_id },
            schema: Arc::new(schema),
            options: IcebergTableProviderOptions::default(),
        })
    }

    /// Configures the scan runtime without changing the table source.
    pub fn with_options(mut self, options: IcebergTableProviderOptions) -> Self {
        self.options = options;
        self
    }

    /// Returns the source and snapshot selection for plan inspection and codecs.
    pub fn source(&self) -> &IcebergTableSource {
        &self.source
    }

    pub(crate) async fn resolve(&self) -> Result<(Table, Option<i64>)> {
        match &self.source {
            IcebergTableSource::Catalog { catalog, ident } => {
                let table = catalog
                    .load_table(ident)
                    .await
                    .map_err(to_datafusion_error)?;
                Ok((table, None))
            }
            IcebergTableSource::Static { table, snapshot_id } => {
                Ok((table.clone(), *snapshot_id))
            }
        }
    }
}

#[async_trait]
impl TableProvider for IcebergTableProvider {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }

    fn table_type(&self) -> TableType {
        TableType::Base
    }

    async fn scan(
        &self,
        state: &dyn Session,
        projection: Option<&[usize]>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let (mut table, snapshot_id) = self.resolve().await?;
        if let Some(runtime) = &self.options.runtime {
            table = table.with_runtime(runtime.clone());
        }
        let schema = project_schema(&self.schema, projection)?;
        let builder = FileScanTaskProviderBuilder::new(
            state.task_ctx(),
            table.clone(),
            Arc::clone(&schema),
        )
        .with_snapshot_id(snapshot_id)
        .with_filters(filters);
        let tasks = if let Some(runtime) = &self.options.runtime {
            // Iceberg's runtime handles do not abort tasks on drop. Dropping
            // this sender cancels discovery when the caller drops scan().
            let (_cancel_on_drop, canceled) = oneshot::channel::<()>();
            let task = runtime.io().spawn(async move {
                tokio::select! {
                    _ = canceled => exec_err!("Iceberg scan planning canceled"),
                    result = builder.build() => result,
                }
            });
            task.await.map_err(to_datafusion_error)??
        } else {
            builder.build().await?
        };
        let source = IcebergDataSource::builder(
            state.config(),
            schema,
            table.file_io().clone(),
            table.reader_builder(),
            tasks,
        )
        .with_fetch(limit)
        .build()?;
        Ok(DataSourceExec::from_data_source(source))
    }

    fn supports_filters_pushdown(
        &self,
        filters: &[&Expr],
    ) -> Result<Vec<TableProviderFilterPushDown>> {
        Ok(vec![TableProviderFilterPushDown::Inexact; filters.len()])
    }

    async fn insert_into(
        &self,
        state: &dyn Session,
        input: Arc<dyn ExecutionPlan>,
        insert_op: InsertOp,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let IcebergTableSource::Catalog { catalog, ident } = &self.source else {
            return not_impl_err!(
                "Write operations are not supported on a detached Iceberg table"
            );
        };
        if insert_op != InsertOp::Append {
            return not_impl_err!(
                "IcebergTableProvider supports only append inserts, \
                 got {insert_op}"
            );
        }

        // Load fresh table metadata from catalog
        let table = catalog
            .load_table(ident)
            .await
            .map_err(to_datafusion_error)?;

        let partition_spec = table.metadata().default_partition_spec();

        // Step 1: Project partition values for partitioned tables
        let plan_with_partition = if !partition_spec.is_unpartitioned() {
            project_with_partition(input, &table)?
        } else {
            input
        };

        // Step 2: Repartition for parallel processing
        let target_partitions = NonZeroUsize::new(state.config().target_partitions())
            .ok_or_else(|| {
                config_datafusion_err!("target_partitions must be greater than 0")
            })?;

        let repartitioned_plan =
            repartition(plan_with_partition, table.metadata_ref(), target_partitions)?;

        let write_plan = Arc::new(IcebergWriteExec::try_new(
            table.clone(),
            repartitioned_plan,
        )?);

        // Merge the outputs of write_plan into one so we can commit all files together
        let coalesce_partitions = Arc::new(CoalescePartitionsExec::new(write_plan));

        Ok(Arc::new(DataSinkExec::new(
            coalesce_partitions,
            Arc::new(IcebergCommitSink::new(table, catalog.clone())),
            None,
        )))
    }
}
