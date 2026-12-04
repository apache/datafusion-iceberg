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

use datafusion::arrow::datatypes::{Field, Schema};
use datafusion::common::stats::Precision;
use datafusion::common::{ColumnStatistics, HashMap, ScalarValue, Statistics};
use iceberg::puffin::APACHE_DATASKETCHES_THETA_V1;
use iceberg::scan::FileScanTask;
use iceberg::spec::{Datum, PrimitiveLiteral, PrimitiveType, SnapshotRef, TableMetadata};

/// Merge only the supplied files. Missing metrics stay unknown rather than
/// silently treating a file without metrics as contributing zero.
pub(super) fn column_statistics<'a>(
    mut tasks: impl Iterator<Item = &'a FileScanTask>,
    schema: &Schema,
) -> Vec<ColumnStatistics> {
    let Some(first) = tasks.next() else {
        return Statistics::unknown_column(schema);
    };
    // Without metrics for one file, every aggregate column is unknown. This
    // also avoids walking every column of every file when metrics are disabled.
    if first.column_stats().is_none() {
        return Statistics::unknown_column(schema);
    }
    let mut columns: Vec<_> = schema
        .fields()
        .iter()
        .map(|field| file_column_statistics(first, field))
        .collect();
    for task in tasks {
        if task.column_stats().is_none() {
            return Statistics::unknown_column(schema);
        }
        for (column, field) in columns.iter_mut().zip(schema.fields()) {
            let next = file_column_statistics(task, field);
            column.null_count = column.null_count.add(&next.null_count);
            column.min_value = column.min_value.min(&next.min_value);
            column.max_value = column.max_value.max(&next.max_value);
            column.byte_size = column.byte_size.add(&next.byte_size);
        }
    }
    columns
}

fn file_column_statistics(task: &FileScanTask, field: &Field) -> ColumnStatistics {
    let mut column = ColumnStatistics::new_unknown();
    let Some(metrics) = task.column_stats() else {
        return column;
    };
    let Some(id) = task.schema().field_id_by_name(field.name()) else {
        return column;
    };
    column.null_count = metrics
        .null_value_counts()
        .get(&id)
        .and_then(|value| usize::try_from(*value).ok())
        .map(Precision::Exact)
        .unwrap_or(Precision::Absent);
    // Iceberg bounds exclude NaNs. They are not bounds on the entire Arrow
    // column unless we know there are no NaNs.
    if !field.data_type().is_floating() || metrics.nan_value_counts().get(&id) == Some(&0)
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
            .map(Precision::Exact),
        None => metrics
            .column_sizes()
            .get(&id)
            .and_then(|bytes| usize::try_from(*bytes).ok())
            .map(Precision::Inexact),
    }
    .unwrap_or(Precision::Absent);
    column
}

/// Read the estimate from metadata, without opening a Puffin file or merging
/// sketches. It is valid for the selected snapshot, not each output partition.
pub(super) fn snapshot_ndvs(
    metadata: &TableMetadata,
    snapshot: Option<&SnapshotRef>,
) -> HashMap<i32, usize> {
    let mut ndvs = HashMap::new();
    let Some(snapshot) = snapshot else {
        return ndvs;
    };
    let Some(statistics) = metadata.statistics_for_snapshot(snapshot.snapshot_id())
    else {
        return ndvs;
    };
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
            ndvs.insert(*field, ndv);
        }
    }
    ndvs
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
