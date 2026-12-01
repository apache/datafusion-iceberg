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

use std::fmt::Debug;
use std::sync::Arc;

use async_trait::async_trait;
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::catalog::Session;
use datafusion::common::utils::project_schema;
use datafusion::datasource::source::DataSourceExec;
use datafusion::datasource::{TableProvider, TableType};
use datafusion::error::Result;
use datafusion::logical_expr::dml::InsertOp;
use datafusion::logical_expr::{Expr, TableProviderFilterPushDown};
use datafusion::physical_plan::ExecutionPlan;
use iceberg::table::Table;

use crate::read::{FileScanTaskProviderBuilder, IcebergDataSource};

/// A DataFusion provider for an Iceberg base table. The source determines how
/// to resolve a scan and whether the table can accept an append.
#[derive(Debug, Clone)]
pub struct IcebergTableProvider<S> {
    pub(super) source: S,
    pub(super) schema: SchemaRef,
}

#[async_trait]
pub(super) trait TableSource: Debug + Send + Sync + 'static {
    async fn load(&self) -> Result<Table>;

    fn snapshot_id(&self) -> Option<i64> {
        None
    }

    async fn insert_into(
        &self,
        state: &dyn Session,
        input: Arc<dyn ExecutionPlan>,
        insert_op: InsertOp,
    ) -> Result<Arc<dyn ExecutionPlan>>;
}

#[async_trait]
impl<S: TableSource> TableProvider for IcebergTableProvider<S> {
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
        let table = self.source.load().await?;
        let schema = project_schema(&self.schema, projection)?;
        let tasks = FileScanTaskProviderBuilder::new(
            state.task_ctx(),
            table.clone(),
            Arc::clone(&schema),
        )
        .with_snapshot_id(self.source.snapshot_id())
        .with_filters(filters)
        .build()
        .await?;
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
        self.source.insert_into(state, input, insert_op).await
    }
}
