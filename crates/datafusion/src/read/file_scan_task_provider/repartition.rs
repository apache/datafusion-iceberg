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

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::ops::Range;

use datafusion::common::{Result, exec_err};
use iceberg::scan::FileScanTask;
use iceberg::spec::DataFileFormat;

use super::EagerFileScanTaskProvider;
use crate::to_datafusion_error;

impl EagerFileScanTaskProvider {
    /// Splits whole Parquet files at recorded row-group boundaries and assigns the
    /// resulting tasks to at most `target_partitions` groups, largest first.
    /// `min_scan_bytes` applies to the entire scan, as in DataFusion's file sources.
    /// Returns `None` if the new groups would not improve parallelism or byte balance.
    ///
    /// # Errors
    ///
    /// Returns an error for a zero target or if a split task cannot be built.
    pub fn repartitioned(
        &self,
        target_partitions: usize,
        min_scan_bytes: usize,
    ) -> Result<Option<Self>> {
        if target_partitions == 0 {
            return exec_err!(
                "Iceberg repartitioning requires at least one target partition"
            );
        }
        if target_partitions == 1 || target_partitions < self.groups().len() {
            return Ok(None);
        }

        let loads = self.groups().iter().map(|group| {
            group
                .iter()
                .map(|task| u128::from(task_bytes(task)))
                .sum::<u128>()
        });
        let (total, old_peak) =
            loads.fold((0, 0), |(total, peak), n| (total + n, peak.max(n)));
        if total == 0 || total < min_scan_bytes as u128 {
            return Ok(None);
        }
        let target_bytes = total.div_ceil(target_partitions as u128);
        if target_partitions == self.groups().len() && old_peak <= target_bytes {
            return Ok(None);
        }
        let mut pieces = Vec::new();
        for task in self.tasks() {
            let ranges = split_ranges(task, target_bytes);
            if ranges.is_empty() {
                pieces.push((task, None, task_bytes(task)));
            } else {
                for range in ranges {
                    let bytes = range.end - range.start;
                    pieces.push((task, Some(range), bytes));
                }
            }
        }

        let count = target_partitions.min(pieces.len());
        if count < self.groups().len() {
            return Ok(None);
        }
        pieces.sort_by_key(|(_, _, bytes)| Reverse(*bytes));
        let mut groups = vec![Vec::new(); count];
        let mut lightest: BinaryHeap<_> =
            (0..count).map(|i| Reverse((0_u128, i))).collect();
        let mut peak = 0;
        for (task, range, bytes) in pieces {
            let mut slot = lightest.peek_mut().expect("nonempty scan has a partition");
            let Reverse((load, index)) = &mut *slot;
            groups[*index].push((task, range));
            *load += u128::from(bytes);
            peak = peak.max(*load);
        }
        if count == self.groups().len() && peak >= old_peak {
            return Ok(None);
        }
        let groups = groups
            .into_iter()
            .map(|group| {
                group
                    .into_iter()
                    .map(|(task, range)| match range {
                        Some(range) => ranged_task(task, range),
                        None => Ok(task.clone()),
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Some(Self::try_new(groups)?))
    }
}

fn task_bytes(task: &FileScanTask) -> u64 {
    if task.start() == 0 && task.length() == 0 {
        task.file_size_in_bytes()
    } else {
        task.length()
    }
}

fn split_ranges(task: &FileScanTask, target_bytes: u128) -> Vec<Range<u64>> {
    let offsets = task.split_offsets().unwrap_or_default();
    let bytes = task_bytes(task);
    let count = u128::from(bytes)
        .div_ceil(target_bytes)
        .min(offsets.len() as u128) as usize;
    if count < 2
        || task.start() != 0
        || bytes != task.file_size_in_bytes()
        || task.data_file_format() != DataFileFormat::Parquet
    {
        return Vec::new();
    }

    // The first offset starts row group zero. Keep the header with it and
    // reserve at least one row group for each remaining piece.
    let mut ranges = Vec::with_capacity(count);
    let mut start = 0;
    let mut cut = 1;
    for i in 1..count {
        let ideal = (u128::from(bytes) * i as u128 / count as u128) as u64;
        let last_cut = offsets.len() - (count - i);
        while cut < last_cut
            && offsets[cut + 1].abs_diff(ideal) < offsets[cut].abs_diff(ideal)
        {
            cut += 1;
        }
        let end = offsets[cut];
        ranges.push(start..end);
        start = end;
        cut += 1;
    }
    ranges.push(start..bytes);
    ranges
}

fn ranged_task(task: &FileScanTask, range: Range<u64>) -> Result<FileScanTask> {
    // Counts and column statistics describe the whole file, not this range.
    // The reader still needs file-relative lineage, delete and partition metadata.
    FileScanTask::builder()
        .with_start(range.start)
        .with_length(range.end - range.start)
        .with_file_size_in_bytes(task.file_size_in_bytes())
        .with_data_file_path(task.data_file_path().to_owned())
        .with_data_file_format(task.data_file_format())
        .with_schema(task.schema_ref())
        .with_project_field_ids(task.project_field_ids().to_vec())
        .with_predicate(task.predicate().cloned())
        .with_deletes(task.deletes().to_vec())
        .with_first_row_id(task.first_row_id())
        .with_data_sequence_number(task.data_sequence_number())
        .with_partition(task.partition().cloned())
        .with_partition_spec(task.partition_spec().cloned())
        .with_name_mapping(task.name_mapping().cloned())
        .with_unified_partition_type(task.unified_partition_type().cloned())
        .with_sort_order_id(task.sort_order_id())
        .with_sort_order(task.sort_order().cloned())
        .with_case_sensitive(task.case_sensitive())
        .with_key_metadata(task.key_metadata().map(Into::into))
        .build()
        .map_err(to_datafusion_error)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use iceberg::spec::Schema;

    use super::*;

    fn task(
        path: &str,
        size: u64,
        range: Range<u64>,
        offsets: Option<Vec<u64>>,
    ) -> FileScanTask {
        FileScanTask::builder()
            .with_file_size_in_bytes(size)
            .with_start(range.start)
            .with_length(range.end - range.start)
            .with_data_file_path(path.to_owned())
            .with_data_file_format(DataFileFormat::Parquet)
            .with_split_offsets(offsets)
            .with_schema(Arc::new(Schema::builder().build().unwrap()))
            .with_project_field_ids(vec![])
            .with_case_sensitive(true)
            .build()
            .unwrap()
    }

    #[test]
    fn balances_skew_at_the_existing_partition_count() -> Result<()> {
        let large = task("large", 180, 0..180, Some(vec![4, 50, 100, 150]));
        let small = task("small", 20, 0..20, Some(vec![4, 10]));
        let provider = EagerFileScanTaskProvider::try_new(vec![
            vec![large, small],
            vec![task("a", 20, 0..20, None), task("b", 20, 0..20, None)],
        ])?;
        assert!(provider.repartitioned(2, 241)?.is_none());
        let balanced = provider.repartitioned(2, 240)?.unwrap();
        let groups: Vec<Vec<_>> = balanced
            .groups()
            .iter()
            .map(|group| {
                group
                    .iter()
                    .map(|t| (t.data_file_path(), t.start(), t.length()))
                    .collect()
            })
            .collect();
        assert_eq!(
            groups,
            [
                vec![("large", 0, 100), ("a", 0, 20)],
                vec![("large", 100, 80), ("small", 0, 20), ("b", 0, 20)],
            ]
        );
        assert!(balanced.repartitioned(2, 0)?.is_none());
        Ok(())
    }

    #[test]
    fn repartitioning_a_supplied_range_never_widens_it() -> Result<()> {
        let range = task("data", 100, 25..75, Some(vec![4, 25, 50, 75]));
        let provider = EagerFileScanTaskProvider::try_new(vec![vec![range]])?;
        assert!(provider.repartitioned(4, 0)?.is_none());
        Ok(())
    }

    #[test]
    fn files_without_interior_offsets_stay_whole() -> Result<()> {
        let provider = EagerFileScanTaskProvider::try_new(vec![vec![
            task("missing", 100, 0..100, None),
            task("one row group", 100, 0..100, Some(vec![4])),
        ]])?;
        let assigned = provider.repartitioned(8, 0)?.unwrap();
        assert_eq!(assigned.groups().len(), 2);
        assert_eq!(
            assigned.tasks().collect::<Vec<_>>(),
            provider.tasks().collect::<Vec<_>>()
        );
        Ok(())
    }
}
