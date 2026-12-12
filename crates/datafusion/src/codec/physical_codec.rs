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
use std::fmt::Debug;
use std::sync::Arc;

use datafusion::arrow::datatypes::{Schema, SchemaRef};
use datafusion::common::{exec_datafusion_err, exec_err, not_impl_err};
use datafusion::datasource::sink::DataSinkExec;
use datafusion::datasource::source::DataSourceExec;
use datafusion::error::Result;
use datafusion::execution::TaskContext;
use datafusion::physical_plan::ExecutionPlan;
use datafusion_proto::physical_plan::{
    PhysicalExtensionCodec, PhysicalProtoConverterExtension,
};
use iceberg::Runtime;
use iceberg::arrow::ArrowReaderBuilder;
use iceberg::io::FileIO;
use iceberg::scan::FileScanTask;
use prost::Message;

use super::proto::{FileIo, IcebergPlanNode, IcebergScan, PlanNode};
use crate::metadata::IcebergMetadataDataSource;
use crate::read::{
    EagerFileScanTaskProvider, FileScanTaskProvider, IcebergDataSource,
    LazyFileScanTaskProvider,
};
use crate::to_datafusion_error;
use crate::write::{IcebergCommitSink, IcebergWriteExec};

/// Written into every encoded node. Decoding refuses a node from another version,
/// whose file scan tasks may have fields this version would silently drop.
const VERSION: &str = env!("CARGO_PKG_VERSION");

/// A [`PhysicalExtensionCodec`] for Iceberg scans, for engines that send plans to
/// other processes, such as distributed engines, or across FFI.
///
/// It encodes a [`DataSourceExec`] over an [`IcebergDataSource`] whose files
/// come from an [`EagerFileScanTaskProvider`]. Such a scan lists its files once,
/// where it is planned, and each partition reads only its own group of files, so
/// any process can run any of its partitions. Set
/// `iceberg.execution.eager_file_planning` to plan scans this way. A lazy scan
/// fails to encode: it lists its files when it runs, and its partitions share
/// that listing, so they must all run in one process.
///
/// Encoding fails for any other node, so engines compose this codec with their
/// own in a [`ComposedPhysicalExtensionCodec`]. Put it last there: when no codec
/// encodes a node, the composed codec returns only the last codec's error, so
/// this codec's reasons for refusing a node are lost in any other position.
///
/// Reader settings aren't encoded: a decoded scan takes them from the decoding
/// session, as [`IcebergDataSource::builder`] does.
///
/// Encoding and decoding must run the same version of this crate, since file scan
/// tasks use iceberg-rust's serde format, which can change between revisions.
/// Decoding refuses a node encoded by another version of this crate, but can't
/// tell two iceberg-rust revisions apart under one version.
///
/// An encoded scan holds the table's storage credentials, unless a
/// [`FileIOCodec`] leaves them out. For an encrypted table, it also holds the
/// decryption keys of the files it reads. Send encoded plans only over trusted,
/// encrypted connections.
///
/// [`ComposedPhysicalExtensionCodec`]: datafusion_proto::physical_plan::ComposedPhysicalExtensionCodec
// TODO: encode writes, commits and metadata table scans.
#[derive(Debug, Clone)]
pub struct IcebergPhysicalCodec {
    runtime: Runtime,
    file_io_codec: Option<Arc<dyn FileIOCodec>>,
}

impl IcebergPhysicalCodec {
    /// Decoded scans read their files on `runtime`.
    pub fn new(runtime: Runtime) -> Self {
        Self {
            runtime,
            file_io_codec: None,
        }
    }

    /// Encodes storage access with `codec` instead of [`FileIO::serialize_all`].
    /// Set the same codec where plans are encoded and where they are decoded.
    pub fn with_file_io_codec(mut self, codec: Arc<dyn FileIOCodec>) -> Self {
        self.file_io_codec = Some(codec);
        self
    }

    fn encode_scan(&self, source: &IcebergDataSource) -> Result<IcebergScan> {
        Ok(IcebergScan {
            schema: Some(source.schema().as_ref().try_into()?),
            fetch: source.fetch().map(|fetch| fetch as u64),
            file_io: Some(self.encode_file_io(source.file_io())?),
            file_scan_tasks: encode_file_scan_tasks(source.file_scan_task_provider())?,
        })
    }

    fn decode_scan(
        &self,
        scan: IcebergScan,
        ctx: &TaskContext,
    ) -> Result<IcebergDataSource> {
        let Some(schema) = &scan.schema else {
            return exec_err!("The encoded Iceberg scan has no schema");
        };
        let schema = SchemaRef::new(Schema::try_from(schema)?);
        let file_io = self.decode_file_io(scan.file_io, ctx)?;
        let provider = decode_file_scan_tasks(&scan.file_scan_tasks)?;
        let fetch = scan
            .fetch
            .map(usize::try_from)
            .transpose()
            .map_err(|error| {
                exec_datafusion_err!("Invalid Iceberg scan fetch: {error}")
            })?;
        let reader = ArrowReaderBuilder::new(file_io.clone(), self.runtime.clone());
        IcebergDataSource::builder(
            ctx.session_config(),
            schema,
            file_io,
            reader,
            Arc::new(provider),
        )
        .with_fetch(fetch)
        .build()
    }

    /// Encodes storage access with the [`FileIOCodec`] if there is one, or else
    /// with [`FileIO::serialize_all`].
    fn encode_file_io(&self, file_io: &FileIO) -> Result<FileIo> {
        match &self.file_io_codec {
            Some(codec) => {
                let mut buf = Vec::new();
                codec.try_encode(file_io, &mut buf)?;
                Ok(FileIo::Custom(buf))
            }
            None => Ok(FileIo::Serialized(
                file_io.serialize_all().map_err(to_datafusion_error)?,
            )),
        }
    }

    /// Rebuilds the storage access [`Self::encode_file_io`] wrote.
    fn decode_file_io(
        &self,
        file_io: Option<FileIo>,
        ctx: &TaskContext,
    ) -> Result<FileIO> {
        match file_io {
            Some(FileIo::Serialized(buf)) => {
                FileIO::deserialize_all(&buf).map_err(to_datafusion_error)
            }
            Some(FileIo::Custom(buf)) => match &self.file_io_codec {
                Some(codec) => codec.try_decode(&buf, ctx),
                None => exec_err!(
                    "The encoded Iceberg scan needs a FileIOCodec to decode its storage \
                     access"
                ),
            },
            None => exec_err!("The encoded Iceberg scan has no storage access"),
        }
    }
}

/// Encodes the file groups of an eager scan; other providers can't be encoded.
fn encode_file_scan_tasks(provider: &dyn FileScanTaskProvider) -> Result<Vec<u8>> {
    let provider = provider as &dyn Any;
    if let Some(eager) = provider.downcast_ref::<EagerFileScanTaskProvider>() {
        // Named fields, because iceberg-rust leaves empty optional fields out,
        // which MessagePack's default positional encoding can't represent.
        return rmp_serde::to_vec_named(eager.groups()).map_err(|error| {
            exec_datafusion_err!("Failed to encode Iceberg file scan tasks: {error}")
        });
    }
    if provider.is::<LazyFileScanTaskProvider>() {
        return not_impl_err!(
            "A lazy Iceberg scan can't be encoded, because it lists its files when \
             it runs. Set iceberg.execution.eager_file_planning to true to list \
             them when the scan is planned"
        );
    }
    not_impl_err!("Only Iceberg scans with eagerly planned files can be encoded")
}

/// Rebuilds the file groups [`encode_file_scan_tasks`] wrote.
fn decode_file_scan_tasks(buf: &[u8]) -> Result<EagerFileScanTaskProvider> {
    let groups: Vec<Vec<FileScanTask>> = rmp_serde::from_slice(buf).map_err(|error| {
        exec_datafusion_err!("Failed to decode Iceberg file scan tasks: {error}")
    })?;
    EagerFileScanTaskProvider::try_new(groups)
}

impl PhysicalExtensionCodec for IcebergPhysicalCodec {
    fn try_decode(
        &self,
        buf: &[u8],
        inputs: &[Arc<dyn ExecutionPlan>],
        ctx: &TaskContext,
        _proto_converter: &dyn PhysicalProtoConverterExtension,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let node = IcebergPlanNode::decode(buf).map_err(|error| {
            exec_datafusion_err!("Failed to decode an Iceberg plan node: {error}")
        })?;
        if node.version != VERSION {
            return exec_err!(
                "This Iceberg plan node was encoded by iceberg-datafusion {}, but \
                 is being decoded by {VERSION}. Run the same version everywhere",
                node.version
            );
        }
        match node.node {
            Some(PlanNode::Scan(scan)) => {
                if !inputs.is_empty() {
                    return exec_err!(
                        "An Iceberg scan has no inputs, but {} were decoded",
                        inputs.len()
                    );
                }
                Ok(DataSourceExec::from_data_source(
                    self.decode_scan(scan, ctx)?,
                ))
            }
            None => exec_err!("The encoded Iceberg plan node is empty"),
        }
    }

    fn try_encode(
        &self,
        node: Arc<dyn ExecutionPlan>,
        buf: &mut Vec<u8>,
        _proto_converter: &dyn PhysicalProtoConverterExtension,
    ) -> Result<()> {
        let Some(source) = node
            .downcast_ref::<DataSourceExec>()
            .and_then(|exec| exec.data_source().downcast_ref::<IcebergDataSource>())
        else {
            return match not_yet_encoded(node.as_ref()) {
                Some(what) => not_impl_err!("{what} can't be encoded yet"),
                None => not_impl_err!("{} isn't an Iceberg plan node", node.name()),
            };
        };
        let node = IcebergPlanNode {
            node: Some(PlanNode::Scan(self.encode_scan(source)?)),
            version: VERSION.to_string(),
        };
        node.encode(buf).map_err(|error| {
            exec_datafusion_err!("Failed to encode an Iceberg plan node: {error}")
        })
    }
}

/// Names this crate's nodes that [`IcebergPhysicalCodec`] doesn't encode yet.
fn not_yet_encoded(node: &dyn ExecutionPlan) -> Option<&'static str> {
    if node.is::<IcebergWriteExec>() {
        return Some("An Iceberg write");
    }
    if let Some(exec) = node.downcast_ref::<DataSinkExec>()
        && (exec.sink() as &dyn Any).is::<IcebergCommitSink>()
    {
        return Some("An Iceberg commit");
    }
    if let Some(exec) = node.downcast_ref::<DataSourceExec>()
        && exec.data_source().is::<IcebergMetadataDataSource>()
    {
        return Some("An Iceberg metadata table scan");
    }
    None
}

/// Encodes a scan's storage access for [`IcebergPhysicalCodec`], in place of
/// [`FileIO::serialize_all`]. For example, a codec can leave credentials out of
/// plans and supply the decoding process's own.
pub trait FileIOCodec: Debug + Send + Sync {
    /// Writes into `buf` what [`Self::try_decode`] needs to rebuild `file_io`.
    /// Runs where the plan is encoded.
    fn try_encode(&self, file_io: &FileIO, buf: &mut Vec<u8>) -> Result<()>;

    /// Rebuilds storage access from what [`Self::try_encode`] wrote. Runs where
    /// the plan is decoded, with that session's `ctx`, so the codec can supply
    /// that process's credentials.
    fn try_decode(&self, buf: &[u8], ctx: &TaskContext) -> Result<FileIO>;
}

#[cfg(test)]
mod tests {
    use datafusion::physical_plan::empty::EmptyExec;
    use datafusion_proto::physical_plan::DefaultPhysicalProtoConverter;

    use super::*;

    #[tokio::test]
    async fn refuses_a_node_encoded_by_another_version() {
        let node = IcebergPlanNode {
            node: None,
            version: "0.1.0".to_string(),
        };
        let codec = IcebergPhysicalCodec::new(Runtime::current());

        let error = codec
            .try_decode(
                &node.encode_to_vec(),
                &[],
                &TaskContext::default(),
                &DefaultPhysicalProtoConverter {},
            )
            .unwrap_err();

        assert_eq!(
            error.to_string(),
            format!(
                "Execution error: This Iceberg plan node was encoded by \
                 iceberg-datafusion 0.1.0, but is being decoded by {VERSION}. Run \
                 the same version everywhere"
            )
        );
    }

    #[tokio::test]
    async fn refuses_malformed_nodes() {
        let codec = IcebergPhysicalCodec::new(Runtime::current());
        let decode = |node, inputs: &[Arc<dyn ExecutionPlan>]| {
            let node = IcebergPlanNode {
                node,
                version: VERSION.to_string(),
            };
            codec
                .try_decode(
                    &node.encode_to_vec(),
                    inputs,
                    &TaskContext::default(),
                    &DefaultPhysicalProtoConverter {},
                )
                .unwrap_err()
                .to_string()
        };
        let scan = |schema| {
            Some(PlanNode::Scan(IcebergScan {
                schema,
                ..Default::default()
            }))
        };
        let schema = Schema::empty();
        let input: Arc<dyn ExecutionPlan> =
            Arc::new(EmptyExec::new(Arc::new(schema.clone())));

        let errors = [
            decode(None, &[]),
            decode(scan(None), &[input]),
            decode(scan(None), &[]),
            decode(scan(Some((&schema).try_into().unwrap())), &[]),
        ];

        assert_eq!(
            errors,
            [
                "Execution error: The encoded Iceberg plan node is empty",
                "Execution error: An Iceberg scan has no inputs, but 1 were decoded",
                "Execution error: The encoded Iceberg scan has no schema",
                "Execution error: The encoded Iceberg scan has no storage access",
            ]
        );
    }
}
