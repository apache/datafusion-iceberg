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

//! Accounts the memory that open Parquet writers hold, so a write task can
//! reserve it from DataFusion's memory pool.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use datafusion::arrow::array::RecordBatch;
use iceberg::io::OutputFile;
use iceberg::spec::DataFileBuilder;
use iceberg::writer::CurrentFileStatus;
use iceberg::writer::file_writer::{
    FileWriter, FileWriterBuilder, ParquetWriter, ParquetWriterBuilder,
};

/// The bytes held by the open writers that share it.
#[derive(Clone, Debug, Default)]
pub(crate) struct WriterMemory(Arc<AtomicUsize>);

impl WriterMemory {
    pub(crate) fn bytes(&self) -> usize {
        self.0.load(Ordering::Relaxed)
    }
}

/// Builds [`ParquetWriter`]s that add the memory they hold to a [`WriterMemory`].
#[derive(Clone)]
pub(crate) struct TrackedParquetWriterBuilder {
    inner: ParquetWriterBuilder,
    memory: WriterMemory,
}

impl TrackedParquetWriterBuilder {
    pub(crate) fn new(inner: ParquetWriterBuilder, memory: WriterMemory) -> Self {
        Self { inner, memory }
    }
}

impl FileWriterBuilder for TrackedParquetWriterBuilder {
    type R = TrackedParquetWriter;

    async fn build(&self, output_file: OutputFile) -> iceberg::Result<Self::R> {
        Ok(TrackedParquetWriter {
            inner: self.inner.build(output_file).await?,
            charge: Charge {
                memory: self.memory.clone(),
                bytes: 0,
            },
        })
    }
}

/// A [`ParquetWriter`] whose row group in progress is counted in a [`WriterMemory`]
/// until it closes or drops.
pub(crate) struct TrackedParquetWriter {
    inner: ParquetWriter,
    charge: Charge,
}

impl FileWriter for TrackedParquetWriter {
    async fn write(&mut self, batch: &RecordBatch) -> iceberg::Result<()> {
        self.inner.write(batch).await?;
        self.charge.set(self.inner.memory_size());
        Ok(())
    }

    async fn close(self) -> iceberg::Result<Vec<DataFileBuilder>> {
        self.inner.close().await
    }
}

impl CurrentFileStatus for TrackedParquetWriter {
    fn current_file_path(&self) -> String {
        self.inner.current_file_path()
    }

    fn current_row_num(&self) -> usize {
        self.inner.current_row_num()
    }

    fn current_written_size(&self) -> usize {
        self.inner.current_written_size()
    }
}

struct Charge {
    memory: WriterMemory,
    bytes: usize,
}

impl Charge {
    fn set(&mut self, bytes: usize) {
        if bytes > self.bytes {
            self.memory
                .0
                .fetch_add(bytes - self.bytes, Ordering::Relaxed);
        } else {
            self.memory
                .0
                .fetch_sub(self.bytes - bytes, Ordering::Relaxed);
        }
        self.bytes = bytes;
    }
}

impl Drop for Charge {
    fn drop(&mut self) {
        self.set(0);
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use datafusion::arrow::array::{ArrayRef, Int32Array, RecordBatch};
    use datafusion::arrow::datatypes::{DataType, Field, Schema as ArrowSchema};
    use iceberg::io::FileIO;
    use iceberg::spec::{NestedField, PrimitiveType, Schema, Type};
    use iceberg::writer::file_writer::{
        FileWriter, FileWriterBuilder, ParquetWriterBuilder,
    };
    use parquet::arrow::PARQUET_FIELD_ID_META_KEY;
    use parquet::file::properties::WriterProperties;
    use tempfile::TempDir;

    use super::{TrackedParquetWriterBuilder, WriterMemory};

    #[tokio::test]
    async fn releases_memory_when_writers_close_or_drop() -> iceberg::Result<()> {
        let dir = TempDir::new().unwrap();
        let file_io = FileIO::new_with_fs();
        let schema = Schema::builder()
            .with_fields(vec![
                NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int))
                    .into(),
            ])
            .build()?;
        let memory = WriterMemory::default();
        let builder = TrackedParquetWriterBuilder::new(
            ParquetWriterBuilder::new(WriterProperties::default(), Arc::new(schema)),
            memory.clone(),
        );
        let batch = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![
                Field::new("id", DataType::Int32, false).with_metadata(HashMap::from([
                    (PARQUET_FIELD_ID_META_KEY.to_string(), "1".to_string()),
                ])),
            ])),
            vec![Arc::new(Int32Array::from_iter_values(0..100)) as ArrayRef],
        )
        .unwrap();
        let output =
            |name: &str| file_io.new_output(dir.path().join(name).to_str().unwrap());

        let mut closed = builder.build(output("closed.parquet")?).await?;
        let mut dropped = builder.build(output("dropped.parquet")?).await?;
        closed.write(&batch).await?;
        let one = memory.bytes();
        assert!(one > 0);
        dropped.write(&batch).await?;
        assert_eq!(memory.bytes(), 2 * one);

        closed.close().await?;
        assert_eq!(memory.bytes(), one);
        drop(dropped);
        assert_eq!(memory.bytes(), 0);

        Ok(())
    }
}
