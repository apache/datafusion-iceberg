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

mod tests {
    use std::ops::Range;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};

    use async_trait::async_trait;
    use bytes::Bytes;
    use datafusion::common::{DataFusionError, Result};
    use futures::stream::BoxStream;
    use iceberg::io::{
        FileMetadata, FileRead, FileWrite, InputFile, LocalFsStorageFactory, OutputFile,
        Storage, StorageConfig, StorageFactory,
    };
    use iceberg_datafusion::{
        IcebergDataFusionConfig, IcebergTableProviderFactory, IcebergTableProviderOptions,
    };
    use iceberg_datafusion_test_tools::{IcebergTestHarness, create_taxi_table};
    use serde::{Deserialize, Serialize};
    use tokio::runtime::{Builder, Handle, Id};

    #[test]
    fn eager_discovery_and_parquet_opening_use_the_configured_io_runtime() -> Result<()> {
        let query = Builder::new_current_thread().enable_all().build()?;
        let io = Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()?;
        let cpu = Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()?;
        let reads = Arc::new(Mutex::new(Reads::default()));
        let observed = reads.clone();
        let runtime = iceberg::Runtime::new_with_split(&io, &cpu);

        query.block_on(async {
            let (_, rows) = IcebergTestHarness::builder()
                .with_iceberg_table_factory(
                    IcebergTableProviderFactory::new_with_storage_factory(Arc::new(
                        ObservedFactory { reads: observed },
                    ))
                    .with_table_options(
                        IcebergTableProviderOptions {
                            runtime: Some(runtime),
                        },
                    ),
                )
                .with_table(create_taxi_table().await?)
                .with_session_extension(|mut state| {
                    state
                        .config()
                        .get_or_insert_default()
                        .options_mut()
                        .extensions
                        .insert(IcebergDataFusionConfig::default());
                    state
                })
                .with_config_option("iceberg.execution.eager_file_planning", true)
                .with_config_option("datafusion.execution.target_partitions", 2)
                .query("SELECT MAX(vendor_id) AS vendor FROM taxi")
                .await?;
            insta::assert_snapshot!(rows, @r"
            +--------+
            | vendor |
            +--------+
            | 2      |
            +--------+
            ");
            Ok::<_, DataFusionError>(())
        })?;

        // Observe actual manifest reads and the first Parquet range requests.
        // Subsequent batch decoding need not run on the I/O runtime.
        let reads = reads.lock().unwrap();
        assert_ne!(io.handle().id(), query.handle().id());
        assert_ne!(io.handle().id(), cpu.handle().id());
        assert!(!reads.manifests.is_empty());
        assert!(!reads.parquet_footers.is_empty());
        assert!(
            reads.manifests.iter().all(|id| *id == io.handle().id()),
            "{reads:?}"
        );
        assert!(
            reads
                .parquet_footers
                .iter()
                .all(|id| *id == io.handle().id()),
            "{reads:?}"
        );
        Ok(())
    }

    #[derive(Debug, Default)]
    struct Reads {
        manifests: Vec<Id>,
        parquet_footers: Vec<Id>,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    struct ObservedFactory {
        #[serde(skip)]
        reads: Arc<Mutex<Reads>>,
    }

    #[typetag::serde]
    impl StorageFactory for ObservedFactory {
        fn build(&self, config: &StorageConfig) -> iceberg::Result<Arc<dyn Storage>> {
            Ok(Arc::new(ObservedStorage {
                inner: LocalFsStorageFactory.build(config)?,
                reads: self.reads.clone(),
            }))
        }
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    struct ObservedStorage {
        inner: Arc<dyn Storage>,
        #[serde(skip)]
        reads: Arc<Mutex<Reads>>,
    }

    #[async_trait]
    #[typetag::serde]
    impl Storage for ObservedStorage {
        async fn exists(&self, path: &str) -> iceberg::Result<bool> {
            self.inner.exists(path).await
        }
        async fn metadata(&self, path: &str) -> iceberg::Result<FileMetadata> {
            self.inner.metadata(path).await
        }
        async fn read(&self, path: &str) -> iceberg::Result<Bytes> {
            if path.ends_with(".avro") {
                self.reads
                    .lock()
                    .unwrap()
                    .manifests
                    .push(Handle::current().id());
            }
            self.inner.read(path).await
        }
        async fn reader(&self, path: &str) -> iceberg::Result<Box<dyn FileRead>> {
            let reader = self.inner.reader(path).await?;
            if path.ends_with(".parquet") {
                Ok(Box::new(ObservedRead {
                    inner: reader,
                    reads: self.reads.clone(),
                    first_read: AtomicBool::new(true),
                }))
            } else {
                Ok(reader)
            }
        }
        async fn write(&self, path: &str, bytes: Bytes) -> iceberg::Result<()> {
            self.inner.write(path, bytes).await
        }
        async fn writer(&self, path: &str) -> iceberg::Result<Box<dyn FileWrite>> {
            self.inner.writer(path).await
        }
        async fn delete(&self, path: &str) -> iceberg::Result<()> {
            self.inner.delete(path).await
        }
        async fn delete_prefix(&self, path: &str) -> iceberg::Result<()> {
            self.inner.delete_prefix(path).await
        }
        async fn delete_stream(
            &self,
            paths: BoxStream<'static, String>,
        ) -> iceberg::Result<()> {
            self.inner.delete_stream(paths).await
        }
        fn new_input(&self, path: &str) -> iceberg::Result<InputFile> {
            Ok(InputFile::new(Arc::new(self.clone()), path.to_owned()))
        }
        fn new_output(&self, path: &str) -> iceberg::Result<OutputFile> {
            self.inner.new_output(path)
        }
    }

    struct ObservedRead {
        inner: Box<dyn FileRead>,
        reads: Arc<Mutex<Reads>>,
        first_read: AtomicBool,
    }

    #[async_trait]
    impl FileRead for ObservedRead {
        async fn read(&self, range: Range<u64>) -> iceberg::Result<Bytes> {
            // The first range request loads the footer during Parquet opening.
            if self.first_read.swap(false, Ordering::Relaxed) {
                self.reads
                    .lock()
                    .unwrap()
                    .parquet_footers
                    .push(Handle::current().id());
            }
            self.inner.read(range).await
        }
    }
}
