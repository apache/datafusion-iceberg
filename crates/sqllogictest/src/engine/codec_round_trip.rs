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

use std::any::Any;
use std::sync::Arc;
use std::time::Duration;

use datafusion::arrow::array::RecordBatch;
use datafusion::common::exec_err;
use datafusion::common::tree_node::TreeNode;
use datafusion::datasource::sink::DataSinkExec;
use datafusion::datasource::source::DataSourceExec;
use datafusion::error::Result;
use datafusion::logical_expr::LogicalPlan;
use datafusion::physical_plan::common::collect;
use datafusion::physical_plan::{ExecutionPlan, displayable, execute_stream};
use datafusion::prelude::{DataFrame, SessionContext};
use datafusion_proto::bytes::{
    physical_plan_from_bytes_with_extension_codec,
    physical_plan_to_bytes_with_extension_codec,
};
use datafusion_sqllogictest::{
    DFColumnType, DFOutput, DFSqlLogicTestError, convert_batches, convert_schema_to_types,
};
use iceberg::Runtime;
use iceberg_datafusion::IcebergDataFusionConfig;
use iceberg_datafusion::codec::IcebergPhysicalCodec;
use iceberg_datafusion::metadata::IcebergMetadataDataSource;
use iceberg_datafusion::read::IcebergDataSource;
use iceberg_datafusion::write::{IcebergCommitSink, IcebergWriteExec};
use sqllogictest::DBOutput;

/// Runs queries the way a distributed engine would: it encodes the physical plan
/// with [`IcebergPhysicalCodec`], then decodes and runs it in a fresh session
/// that has none of this session's tables, so a query only returns the right rows
/// if the codec carried everything its scans need.
///
/// The session must plan Iceberg scans eagerly, since the codec refuses lazy
/// scans. Only plans that read an Iceberg table go through the codec. Plans with
/// nodes the codec doesn't encode yet (see `not_yet_encoded`) run in the session
/// unencoded, and so does `EXPLAIN`, which is planned lazily so that it prints
/// the plans the `.slt` files expect.
pub struct CodecRoundTrip {
    ctx: SessionContext,
    codec: IcebergPhysicalCodec,
}

impl CodecRoundTrip {
    pub fn new(ctx: SessionContext) -> Self {
        Self {
            ctx,
            codec: IcebergPhysicalCodec::new(Runtime::current()),
        }
    }

    async fn run_query(&self, sql: &str) -> Result<DFOutput, DFSqlLogicTestError> {
        let (mut state, logical_plan) = self.ctx.sql(sql).await?.into_parts();
        if matches!(logical_plan, LogicalPlan::Explain(_))
            && let Some(iceberg) = state
                .config_mut()
                .options_mut()
                .extensions
                .get_mut::<IcebergDataFusionConfig>()
        {
            iceberg.execution.eager_file_planning = false;
        }
        let df = DataFrame::new(state, logical_plan);
        let task_ctx = Arc::new(df.task_ctx());
        let plan = df.create_physical_plan().await?;

        let batches = if reads_iceberg(&plan)? && !not_yet_encoded(&plan)? {
            self.run_round_tripped(&plan).await?
        } else {
            collect(execute_stream(Arc::clone(&plan), task_ctx)?).await?
        };

        let schema = plan.schema();
        let types = convert_schema_to_types(schema.fields());
        let rows = convert_batches(&schema, batches, false)?;
        if rows.is_empty() && types.is_empty() {
            Ok(DBOutput::StatementComplete(0))
        } else {
            Ok(DBOutput::Rows { types, rows })
        }
    }

    /// Encodes `plan`, then decodes and runs it in a fresh session, like a
    /// worker's: it has this session's settings, but none of its tables and its
    /// own runtime environment. The decoded plan must display the same as `plan`.
    async fn run_round_tripped(
        &self,
        plan: &Arc<dyn ExecutionPlan>,
    ) -> Result<Vec<RecordBatch>> {
        let bytes =
            physical_plan_to_bytes_with_extension_codec(Arc::clone(plan), &self.codec)?;
        let worker = SessionContext::new_with_config(self.ctx.copied_config()).task_ctx();
        let decoded =
            physical_plan_from_bytes_with_extension_codec(&bytes, &worker, &self.codec)?;

        let expected = displayable(plan.as_ref()).indent(true).to_string();
        let actual = displayable(decoded.as_ref()).indent(true).to_string();
        if actual != expected {
            return exec_err!(
                "The decoded plan differs from the original.\n\
                 Original:\n{expected}\nDecoded:\n{actual}"
            );
        }
        collect(execute_stream(decoded, worker)?).await
    }
}

/// Whether `plan` scans an Iceberg table.
fn reads_iceberg(plan: &Arc<dyn ExecutionPlan>) -> Result<bool> {
    plan.exists(|node| {
        Ok(node
            .downcast_ref::<DataSourceExec>()
            .is_some_and(|exec| exec.data_source().is::<IcebergDataSource>()))
    })
}

/// Whether `plan` has an Iceberg node that [`IcebergPhysicalCodec`] doesn't
/// encode yet. Remove a node from here when the codec learns to encode it.
fn not_yet_encoded(plan: &Arc<dyn ExecutionPlan>) -> Result<bool> {
    plan.exists(|node| {
        Ok(node.is::<IcebergWriteExec>()
            || node
                .downcast_ref::<DataSinkExec>()
                .is_some_and(|exec| (exec.sink() as &dyn Any).is::<IcebergCommitSink>())
            || node
                .downcast_ref::<DataSourceExec>()
                .is_some_and(|exec| exec.data_source().is::<IcebergMetadataDataSource>()))
    })
}

#[async_trait::async_trait]
impl sqllogictest::AsyncDB for CodecRoundTrip {
    type Error = DFSqlLogicTestError;
    type ColumnType = DFColumnType;

    async fn run(&mut self, sql: &str) -> Result<DFOutput, Self::Error> {
        self.run_query(sql).await
    }

    fn engine_name(&self) -> &str {
        "DataFusionCodecRoundTrip"
    }

    async fn sleep(dur: Duration) {
        tokio::time::sleep(dur).await;
    }

    async fn shutdown(&mut self) {}
}
