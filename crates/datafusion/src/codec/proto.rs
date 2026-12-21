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

//! The protobuf messages [`IcebergPhysicalCodec`](super::IcebergPhysicalCodec)
//! writes. They may change between versions of this crate, since decoding
//! refuses a node encoded by another version.

use datafusion_proto::protobuf::Schema;
use prost::{Message, Oneof};

#[derive(Clone, PartialEq, Message)]
pub(super) struct IcebergPlanNode {
    #[prost(oneof = "PlanNode", tags = "1")]
    pub(super) node: Option<PlanNode>,
    /// The version of this crate that encoded the node. Only the same version
    /// decodes it.
    #[prost(string, tag = "2")]
    pub(super) version: String,
}

#[derive(Clone, PartialEq, Oneof)]
pub(super) enum PlanNode {
    /// A `DataSourceExec` over an `IcebergDataSource`.
    #[prost(message, tag = "1")]
    Scan(IcebergScan),
}

#[derive(Clone, PartialEq, Message)]
pub(super) struct IcebergScan {
    /// The scan's projected output schema.
    #[prost(message, optional, tag = "1")]
    pub(super) schema: Option<Schema>,
    /// The most rows each partition returns.
    #[prost(uint64, optional, tag = "2")]
    pub(super) fetch: Option<u64>,
    /// How to rebuild the scan's storage access.
    #[prost(oneof = "FileIo", tags = "3, 4")]
    pub(super) file_io: Option<FileIo>,
    /// How to rebuild the scan's file scan task provider.
    #[prost(oneof = "Provider", tags = "5, 6")]
    pub(super) provider: Option<Provider>,
    /// The provider's partition count, which the plan above the scan was built for.
    #[prost(uint64, tag = "7")]
    pub(super) partition_count: u64,
    /// Whole-scan estimates keyed by projected column name.
    #[prost(btree_map = "string, uint64", tag = "8")]
    pub(super) snapshot_ndvs: std::collections::BTreeMap<String, u64>,
}

#[derive(Clone, PartialEq, Oneof)]
pub(super) enum FileIo {
    /// From `FileIO::serialize_all`.
    #[prost(bytes, tag = "3")]
    Serialized(Vec<u8>),
    /// From a `FileIOCodec`.
    #[prost(bytes, tag = "4")]
    Custom(Vec<u8>),
}

#[derive(Clone, PartialEq, Oneof)]
pub(super) enum Provider {
    /// The file groups of an `EagerFileScanTaskProvider`, one per partition, as
    /// MessagePack through iceberg-rust's serde. Not JSON, in which iceberg-rust's
    /// values don't round-trip every float, nor a positional format such as
    /// bincode, which can't represent the empty fields iceberg-rust leaves out.
    #[prost(bytes, tag = "5")]
    Eager(Vec<u8>),
    /// From a `FileScanTaskProviderCodec`.
    #[prost(bytes, tag = "6")]
    Custom(Vec<u8>),
}
