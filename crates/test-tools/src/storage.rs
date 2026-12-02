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
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use bytes::Bytes;
use futures::channel::oneshot;
use futures::stream::BoxStream;
use iceberg::Result;
use iceberg::io::{
    FileMetadata, FileRead, FileWrite, InputFile, LocalFsStorage, OutputFile, Storage,
    StorageConfig, StorageFactory,
};
use serde::{Deserialize, Serialize};

/// Local file storage that counts the byte ranges read from files, e.g. to
/// pass to `IcebergTableProviderFactory::new_with_storage_factory` in a test
/// that checks how much of a table a scan reads.
///
/// Iceberg reads metadata and manifest files whole, so only data file reads
/// go through [`Storage::reader`] and are counted. Clones share the count.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ReadCountingStorageFactory {
    #[serde(skip)]
    reads: Arc<AtomicUsize>,
    #[serde(skip)]
    opens: Arc<Mutex<HashMap<String, usize>>>,
    #[serde(skip)]
    paused: Arc<AtomicBool>,
    #[serde(skip)]
    read_started: Arc<Mutex<Option<oneshot::Sender<usize>>>>,
}

impl ReadCountingStorageFactory {
    /// Number of readers opened for a particular Parquet file, independent of range reads.
    pub fn file_opens(&self, path: &str) -> usize {
        self.opens.lock().unwrap().get(path).copied().unwrap_or(0)
    }

    /// Returns how many byte ranges have been read from data files since the
    /// last call, and resets the count.
    pub fn take_reads(&self) -> usize {
        self.reads.swap(0, Ordering::Relaxed)
    }

    /// Pauses subsequent data reads until the scan is dropped. The receiver reports
    /// the first pending request's byte length, for testing cancellation during I/O.
    pub fn pause_reads(&self) -> oneshot::Receiver<usize> {
        let (sender, receiver) = oneshot::channel();
        *self.read_started.lock().unwrap() = Some(sender);
        self.paused.store(true, Ordering::Relaxed);
        receiver
    }
}

#[typetag::serde]
impl StorageFactory for ReadCountingStorageFactory {
    fn build(&self, _config: &StorageConfig) -> Result<Arc<dyn Storage>> {
        Ok(Arc::new(ReadCountingStorage {
            reads: self.reads.clone(),
            opens: self.opens.clone(),
            paused: self.paused.clone(),
            read_started: self.read_started.clone(),
        }))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ReadCountingStorage {
    #[serde(skip)]
    reads: Arc<AtomicUsize>,
    #[serde(skip)]
    opens: Arc<Mutex<HashMap<String, usize>>>,
    #[serde(skip)]
    paused: Arc<AtomicBool>,
    #[serde(skip)]
    read_started: Arc<Mutex<Option<oneshot::Sender<usize>>>>,
}

#[async_trait]
#[typetag::serde]
impl Storage for ReadCountingStorage {
    async fn exists(&self, path: &str) -> Result<bool> {
        LocalFsStorage::new().exists(path).await
    }

    async fn metadata(&self, path: &str) -> Result<FileMetadata> {
        LocalFsStorage::new().metadata(path).await
    }

    async fn read(&self, path: &str) -> Result<Bytes> {
        LocalFsStorage::new().read(path).await
    }

    async fn reader(&self, path: &str) -> Result<Box<dyn FileRead>> {
        *self
            .opens
            .lock()
            .unwrap()
            .entry(path.to_owned())
            .or_default() += 1;
        Ok(Box::new(CountingFileRead {
            inner: LocalFsStorage::new().reader(path).await?,
            reads: self.reads.clone(),
            paused: self.paused.clone(),
            read_started: self.read_started.clone(),
        }))
    }

    async fn write(&self, path: &str, bytes: Bytes) -> Result<()> {
        LocalFsStorage::new().write(path, bytes).await
    }

    async fn writer(&self, path: &str) -> Result<Box<dyn FileWrite>> {
        LocalFsStorage::new().writer(path).await
    }

    async fn delete(&self, path: &str) -> Result<()> {
        LocalFsStorage::new().delete(path).await
    }

    async fn delete_prefix(&self, path: &str) -> Result<()> {
        LocalFsStorage::new().delete_prefix(path).await
    }

    async fn delete_stream(&self, paths: BoxStream<'static, String>) -> Result<()> {
        LocalFsStorage::new().delete_stream(paths).await
    }

    fn new_input(&self, path: &str) -> Result<InputFile> {
        Ok(InputFile::new(Arc::new(self.clone()), path.to_string()))
    }

    fn new_output(&self, path: &str) -> Result<OutputFile> {
        Ok(OutputFile::new(Arc::new(self.clone()), path.to_string()))
    }
}

/// Counts the byte ranges read through `inner`.
struct CountingFileRead {
    inner: Box<dyn FileRead>,
    reads: Arc<AtomicUsize>,
    paused: Arc<AtomicBool>,
    read_started: Arc<Mutex<Option<oneshot::Sender<usize>>>>,
}

#[async_trait]
impl FileRead for CountingFileRead {
    async fn read(&self, range: Range<u64>) -> Result<Bytes> {
        self.reads.fetch_add(1, Ordering::Relaxed);
        if self.paused.load(Ordering::Relaxed) {
            if let Some(sender) = self.read_started.lock().unwrap().take() {
                let _ = sender.send((range.end - range.start) as usize);
            }
            futures::future::pending::<()>().await;
        }
        self.inner.read(range).await
    }
}
