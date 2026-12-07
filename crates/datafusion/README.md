<!--
  ~ Licensed to the Apache Software Foundation (ASF) under one
  ~ or more contributor license agreements.  See the NOTICE file
  ~ distributed with this work for additional information
  ~ regarding copyright ownership.  The ASF licenses this file
  ~ to you under the Apache License, Version 2.0 (the
  ~ "License"); you may not use this file except in compliance
  ~ with the License.  You may obtain a copy of the License at
  ~
  ~   http://www.apache.org/licenses/LICENSE-2.0
  ~
  ~ Unless required by applicable law or agreed to in writing,
  ~ software distributed under the License is distributed on an
  ~ "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
  ~ KIND, either express or implied.  See the License for the
  ~ specific language governing permissions and limitations
  ~ under the License.
-->

# Apache Iceberg DataFusion Integration

This crate contains the integration of Apache DataFusion and Apache Iceberg.

## Eager column statistics

Column statistics are opt-in:

```rust
use datafusion::prelude::SessionConfig;
use iceberg_datafusion::IcebergDataFusionConfig;

let config = SessionConfig::new()
    .with_option_extension(IcebergDataFusionConfig::default())
    .set_bool("iceberg.execution.eager_file_planning", true)
    .set_bool("iceberg.execution.column_stats_enabled", true);
```

Discovery retains projected columns' file metrics in the native Iceberg tasks.
`EagerFileScanTaskProvider` aggregates bounds, null counts and byte estimates for
its complete assignment or for the requested partition. Reconstructing a provider
from assigned task groups preserves these file metrics without reopening manifests.
Missing metrics stay unknown. Bounds are inexact and floating-point bounds require
a known zero NaN count. Tasks with a predicate or deletes retain their file bounds.
Their positive null counts and fixed-width byte estimates become inexact because
fewer rows may be returned. A known zero stays exact. File column metrics are
unavailable for byte-range tasks.

Fixed-width byte estimates use Arrow widths and record counts, not compressed
Parquet sizes. For other columns, file column sizes provide inexact estimates.
The common data source applies its fetch limit to the provider's statistics.

When available, discovery also reads distinct-value estimates from the selected
snapshot's Theta blob metadata (`ndv`); it does not open Puffin files. These estimates
apply to the scan as a whole. When the selected files have a known record count,
it caps the snapshot NDV estimate. Individual partitions receive the estimate
only when there is a single partition. Reconstructing a provider from groups drops it.
Snapshot NDVs are neither summed across files nor treated as worker-local counts.

Lazy scans keep their existing snapshot row estimates; enabling this option does
not perform eager discovery or provide lazy column-statistics estimates.
