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
use datafusion::common::{ColumnStatistics, HashSet, ScalarValue, Statistics};
use iceberg::puffin::APACHE_DATASKETCHES_THETA_V1;
use iceberg::scan::{FileScanTask, FileScanTaskColumnStats};
use iceberg::spec::{
    Datum, PrimitiveLiteral, PrimitiveType, SnapshotRef, TableMetadata, Transform,
};
use std::collections::BTreeMap;

fn covers_whole_file(task: &FileScanTask) -> bool {
    task.start() == 0 && task.length() == task.file_size_in_bytes()
}

pub(super) fn returns_every_record(task: &FileScanTask) -> bool {
    covers_whole_file(task) && task.predicate().is_none() && task.deletes().is_empty()
}

/// Merge only the supplied files. Missing metrics stay unknown rather than
/// silently treating a file without metrics as contributing zero.
pub(super) fn column_statistics<'a>(
    tasks: impl Iterator<Item = &'a FileScanTask>,
    schema: &Schema,
) -> Vec<ColumnStatistics> {
    // A byte range cannot be assigned the metrics for the entire file.
    let mut tasks = tasks.map(|task| {
        let metrics = task.column_stats().filter(|_| covers_whole_file(task));
        (task, metrics)
    });
    let Some((first, Some(metrics))) = tasks.next() else {
        return Statistics::unknown_column(schema);
    };
    let mut columns: Vec<_> = schema
        .fields()
        .iter()
        .map(|field| file_column_statistics(first, metrics, field))
        .collect();
    for (task, metrics) in tasks {
        let Some(metrics) = metrics else {
            return Statistics::unknown_column(schema);
        };
        for ((column, all_null_so_far), field) in columns.iter_mut().zip(schema.fields())
        {
            let (next, all_null) = file_column_statistics(task, metrics, field);
            column.null_count = column.null_count.add(&next.null_count);
            // Only files that can contain non-null values contribute bounds.
            if !all_null {
                if *all_null_so_far {
                    column.min_value = next.min_value;
                    column.max_value = next.max_value;
                    *all_null_so_far = false;
                } else {
                    column.min_value = column.min_value.min(&next.min_value);
                    column.max_value = column.max_value.max(&next.max_value);
                }
            }
            column.byte_size = column.byte_size.add(&next.byte_size);
        }
    }
    columns.into_iter().map(|(column, _)| column).collect()
}

fn file_column_statistics(
    task: &FileScanTask,
    metrics: &FileScanTaskColumnStats,
    field: &Field,
) -> (ColumnStatistics, bool) {
    let mut column = ColumnStatistics::new_unknown();
    let Some(id) = task.schema().field_id_by_name(field.name()) else {
        return (column, false);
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
    // Compare file-level counts before accounting for row predicates or deletes.
    let all_null = !field.data_type().is_nested()
        && nulls.is_some_and(|count| Some(count) == task.record_count());
    column.null_count = nulls
        .and_then(|value| usize::try_from(value).ok())
        .map(count_precision)
        .unwrap_or(Precision::Absent);
    // Iceberg bounds exclude NaNs. They are not bounds on the entire Arrow
    // column unless we know there are no NaNs.
    if !all_null
        && (!field.data_type().is_floating()
            || metrics.nan_value_counts().get(&id) == Some(&0))
    {
        let bound = |value: &Datum| {
            datum_to_scalar(value).and_then(|value| value.cast_to(field.data_type()).ok())
        };
        column.min_value = metrics
            .lower_bounds()
            .get(&id)
            .and_then(bound)
            .map(Precision::Inexact)
            .unwrap_or(Precision::Absent);
        column.max_value = metrics
            .upper_bounds()
            .get(&id)
            .and_then(bound)
            .map(Precision::Inexact)
            .unwrap_or(Precision::Absent);
    }
    // Fixed-width estimates follow DataFusion's Arrow-width convention. For
    // other columns, file sizes are only an inexact size estimate.
    column.byte_size = match field.data_type().primitive_width() {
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
    (column, all_null)
}

/// Tighten a snapshot estimate using the domain of the selected files.
fn partition_ndv<'a>(
    ndv: usize,
    field_id: i32,
    tasks: impl Iterator<Item = &'a FileScanTask>,
) -> usize {
    // Resolve the identity field in each file's own spec. An older spec may
    // omit it or use a different transform, invalidating the partition cap.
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
    ndv.min(values.len())
}

/// Read the estimate from metadata, without opening a Puffin file or merging
/// sketches. It is valid for the selected snapshot, not each output partition.
pub(super) fn snapshot_ndvs(
    metadata: &TableMetadata,
    snapshot: Option<&SnapshotRef>,
    projected: &Schema,
    eager: Option<&EagerFileScanTaskProvider>,
) -> Result<BTreeMap<String, u64>> {
    let mut ndvs = BTreeMap::new();
    let Some(snapshot) = snapshot else {
        return Ok(ndvs);
    };
    let Some(statistics) = metadata.statistics_for_snapshot(snapshot.snapshot_id())
    else {
        return Ok(ndvs);
    };
    let schema = snapshot.schema(metadata).map_err(to_datafusion_error)?;
    for blob in &statistics.blob_metadata {
        if blob.r#type != APACHE_DATASKETCHES_THETA_V1
            || blob.snapshot_id != snapshot.snapshot_id()
        {
            continue;
        }
        let [field] = blob.fields.as_slice() else {
            continue;
        };
        if let Some(ndv) = blob
            .properties
            .get("ndv")
            .and_then(|value| value.parse().ok())
        {
            let Some(name) = schema.name_by_field_id(*field) else {
                continue;
            };
            if projected.column_with_name(name).is_some() {
                let ndv = eager
                    .map_or(ndv, |provider| partition_ndv(ndv, *field, provider.tasks()));
                ndvs.insert(name.to_owned(), ndv as u64);
            }
        }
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
        if let (Some(min), Some(max)) =
            (column.min_value.get_value(), column.max_value.get_value())
            && (min.data_type().is_integer() || min.data_type() == DataType::Date32)
            && let Some(width) = min.distance(max).and_then(|n| n.checked_add(1))
        {
            ndv = ndv.min(width);
        }

        column.distinct_count = Precision::Inexact(ndv);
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
