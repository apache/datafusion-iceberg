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

/// Process-local settings shared by table providers created directly, through a
/// catalog, or by the SQL table factory. Query reader settings remain in the
/// session's Iceberg configuration and ArrowReaderOptions extension.
#[derive(Debug, Clone, Default)]
pub struct IcebergTableProviderOptions {
    /// Override the table's scan runtime. Eager discovery is polled on its I/O
    /// runtime and readers receive its I/O/CPU handles. Metadata lookup and
    /// consumption of lazy task streams remain on the caller. The application
    /// must keep the underlying runtimes alive.
    pub runtime: Option<iceberg::Runtime>,
}
