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

use crate::read::EagerFileScanTaskProvider;
use crate::to_datafusion_error;
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::common::Result;
use datafusion::common::stats::Precision;
use datafusion::common::{
    ColumnStatistics, HashSet, ScalarValue, Statistics, exec_datafusion_err,
};
use iceberg::puffin::APACHE_DATASKETCHES_THETA_V1;
use iceberg::scan::{FileScanTask, FileScanTaskColumnStats};
use iceberg::spec::{Datum, PrimitiveLiteral, PrimitiveType, TableMetadata, Transform};
use std::collections::BTreeMap;

fn covers_whole_file(task: &FileScanTask) -> bool {
    task.start() == 0 && task.length() == task.file_size_in_bytes()
}

pub(super) fn returns_every_record(task: &FileScanTask) -> bool {
    covers_whole_file(task) && task.predicate().is_none() && task.deletes().is_empty()
}

/// Combines column metrics for the files in one scan or output partition.
pub(super) fn column_statistics<'a>(
    mut tasks: impl Iterator<Item = &'a FileScanTask>,
    schema: &Schema,
) -> Vec<ColumnStatistics> {
    let Some(first) = tasks.next() else {
        return Statistics::unknown_column(schema);
    };
    let Some(metrics) = whole_file_metrics(first) else {
        return Statistics::unknown_column(schema);
    };
    let mut columns: Vec<_> = schema
        .fields()
        .iter()
        .map(|field| FileColumnStatistics::from_task(first, metrics, field))
        .collect();
    for task in tasks {
        let Some(metrics) = whole_file_metrics(task) else {
            return Statistics::unknown_column(schema);
        };
        for (column, field) in columns.iter_mut().zip(schema.fields()) {
            column.merge(FileColumnStatistics::from_task(task, metrics, field));
        }
    }
    columns.into_iter().map(|column| column.stats).collect()
}

fn whole_file_metrics(task: &FileScanTask) -> Option<&FileScanTaskColumnStats> {
    task.column_stats().filter(|_| covers_whole_file(task))
}

struct FileColumnStatistics {
    stats: ColumnStatistics,
    all_null: bool,
}

impl FileColumnStatistics {
    fn from_task(
        task: &FileScanTask,
        metrics: &FileScanTaskColumnStats,
        field: &Field,
    ) -> Self {
        let mut stats = ColumnStatistics::new_unknown();
        let Some(id) = task.schema().field_id_by_name(field.name()) else {
            return Self {
                stats,
                all_null: false,
            };
        };
        // Filtering can reduce a positive file count, but zero stays exact.
        let count_precision = |value| {
            if value == 0 || returns_every_record(task) {
                Precision::Exact(value)
            } else {
                Precision::Inexact(value)
            }
        };
        let nulls = metrics.null_value_counts().get(&id).copied();
        let all_null = !field.data_type().is_nested()
            && nulls.is_some_and(|count| Some(count) == task.record_count());
        stats.null_count = nulls
            .and_then(|value| usize::try_from(value).ok())
            .map(count_precision)
            .unwrap_or(Precision::Absent);
        // Iceberg excludes NaNs from its bounds. Arrow includes them when ordering floats.
        if !all_null
            && (!field.data_type().is_floating()
                || metrics.nan_value_counts().get(&id) == Some(&0))
        {
            let bound = |datum: Option<&Datum>| {
                datum
                    .and_then(datum_to_scalar)
                    .and_then(|value| value.cast_to(field.data_type()).ok())
                    .map(Precision::Inexact)
                    .unwrap_or(Precision::Absent)
            };
            stats.min_value = bound(metrics.lower_bounds().get(&id));
            stats.max_value = bound(metrics.upper_bounds().get(&id));
        }
        // Use the Arrow row width when available. Compressed file bytes are an estimate.
        stats.byte_size = match field.data_type().primitive_width() {
            Some(width) => task
                .record_count()
                .and_then(|rows| usize::try_from(rows).ok())
                .and_then(|rows| rows.checked_mul(width))
                .map(count_precision),
            None => metrics
                .column_sizes()
                .get(&id)
                .and_then(|bytes| usize::try_from(*bytes).ok())
                .map(Precision::Inexact),
        }
        .unwrap_or(Precision::Absent);
        Self { stats, all_null }
    }

    fn merge(&mut self, next: Self) {
        self.stats.null_count = self.stats.null_count.add(&next.stats.null_count);
        self.stats.byte_size = self.stats.byte_size.add(&next.stats.byte_size);
        // An all-null file adds rows but contributes neither bound.
        if next.all_null {
            return;
        }
        if self.all_null {
            self.stats.min_value = next.stats.min_value;
            self.stats.max_value = next.stats.max_value;
            self.all_null = false;
        } else {
            self.stats.min_value = self.stats.min_value.min(&next.stats.min_value);
            self.stats.max_value = self.stats.max_value.max(&next.stats.max_value);
        }
    }
}

fn cap_ndv_by_identity_partitions<'a>(
    ndv: usize,
    field_id: i32,
    tasks: impl Iterator<Item = &'a FileScanTask>,
) -> usize {
    // Every selected file must use the identity transform for this field.
    let mut values = HashSet::new();
    for task in tasks {
        let Some(value) = task.partition_spec().and_then(|spec| {
            let index = spec.fields().iter().position(|field| {
                field.source_id == field_id && field.transform == Transform::Identity
            })?;
            task.partition()?.fields().get(index)
        }) else {
            return ndv;
        };
        if let Some(value) = value {
            values.insert(value);
            if values.len() >= ndv {
                return ndv;
            }
        }
    }
    values.len()
}

/// Reads whole-snapshot NDVs from Theta sketch metadata without opening Puffin files.
pub(super) fn snapshot_ndvs(
    metadata: &TableMetadata,
    snapshot_id: Option<i64>,
    projected: &Schema,
    eager: Option<&EagerFileScanTaskProvider>,
) -> Result<BTreeMap<String, u64>> {
    let mut ndvs = BTreeMap::new();
    let (snapshot_id, schema) = match snapshot_id {
        Some(id) => {
            let snapshot = metadata
                .snapshot_by_id(id)
                .ok_or_else(|| exec_datafusion_err!("snapshot id {id} not found"))?;
            (id, snapshot.schema(metadata).map_err(to_datafusion_error)?)
        }
        None => {
            let Some(id) = metadata.current_snapshot_id() else {
                return Ok(ndvs);
            };
            (id, metadata.current_schema().clone())
        }
    };
    let Some(statistics) = metadata.statistics_for_snapshot(snapshot_id) else {
        return Ok(ndvs);
    };
    for blob in &statistics.blob_metadata {
        if blob.r#type != APACHE_DATASKETCHES_THETA_V1 || blob.snapshot_id != snapshot_id
        {
            continue;
        }
        let [field_id] = blob.fields.as_slice() else {
            continue;
        };
        let Some(name) = schema.name_by_field_id(*field_id) else {
            continue;
        };
        if projected.column_with_name(name).is_none() {
            continue;
        }
        let Some(mut ndv) = blob
            .properties
            .get("ndv")
            .and_then(|value| value.parse().ok())
        else {
            continue;
        };
        if let Some(provider) = eager {
            ndv = cap_ndv_by_identity_partitions(ndv, *field_id, provider.tasks());
        }
        ndvs.insert(name.to_owned(), ndv as u64);
    }
    Ok(ndvs)
}

pub(super) fn apply_snapshot_ndvs(
    stats: &mut Statistics,
    schema: &Schema,
    ndvs: &BTreeMap<String, u64>,
) {
    for (name, estimate) in ndvs {
        let Some((index, _)) = schema.column_with_name(name) else {
            continue;
        };
        let column = &mut stats.column_statistics[index];
        if column.distinct_count != Precision::Absent {
            continue;
        }
        let mut ndv = usize::try_from(*estimate).unwrap_or(usize::MAX);
        if let Some(rows) = stats.num_rows.get_value() {
            ndv = ndv.min(*rows);
        }
        if let Some(values) = discrete_range_size(column) {
            ndv = ndv.min(values);
        }
        column.distinct_count = Precision::Inexact(ndv);
    }
}

/// Number of integers or dates in the inclusive column bounds.
fn discrete_range_size(column: &ColumnStatistics) -> Option<usize> {
    let min = column.min_value.get_value()?;
    let max = column.max_value.get_value()?;
    if min.data_type().is_integer() || min.data_type() == DataType::Date32 {
        min.distance(max)?.checked_add(1)
    } else {
        None
    }
}

fn datum_to_scalar(datum: &Datum) -> Option<ScalarValue> {
    match (datum.data_type(), datum.literal()) {
        (PrimitiveType::Boolean, PrimitiveLiteral::Boolean(value)) => {
            Some(ScalarValue::Boolean(Some(*value)))
        }
        (PrimitiveType::Int, PrimitiveLiteral::Int(value)) => {
            Some(ScalarValue::Int32(Some(*value)))
        }
        (PrimitiveType::Long, PrimitiveLiteral::Long(value)) => {
            Some(ScalarValue::Int64(Some(*value)))
        }
        (PrimitiveType::Float, PrimitiveLiteral::Float(value)) => {
            Some(ScalarValue::Float32(Some(value.into_inner())))
        }
        (PrimitiveType::Double, PrimitiveLiteral::Double(value)) => {
            Some(ScalarValue::Float64(Some(value.into_inner())))
        }
        (PrimitiveType::String, PrimitiveLiteral::String(value)) => {
            Some(ScalarValue::Utf8(Some(value.clone())))
        }
        (PrimitiveType::Date, PrimitiveLiteral::Int(value)) => {
            Some(ScalarValue::Date32(Some(*value)))
        }
        (PrimitiveType::Timestamp, PrimitiveLiteral::Long(value)) => {
            Some(ScalarValue::TimestampMicrosecond(Some(*value), None))
        }
        (PrimitiveType::Timestamptz, PrimitiveLiteral::Long(value)) => Some(
            ScalarValue::TimestampMicrosecond(Some(*value), Some("UTC".into())),
        ),
        (
            PrimitiveType::Decimal { precision, scale },
            PrimitiveLiteral::Int128(value),
        ) => Some(ScalarValue::Decimal128(
            Some(*value),
            *precision as u8,
            *scale as i8,
        )),
        _ => None,
    }
}
