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

use std::fmt;
use std::sync::{Arc, LazyLock};

use datafusion::common::{config_field, config_namespace, extensions_options};
use datafusion::config::ConfigExtension;
use datafusion::prelude::SessionConfig;
use iceberg::arrow::{ArrowReaderOptions, ParquetReadOptions};

extensions_options! {
    /// Session options for Iceberg tables, under `iceberg.<group>.<option>`.
    ///
    /// Register this extension before setting Iceberg options:
    /// ```
    /// use datafusion::prelude::SessionConfig;
    /// use iceberg_datafusion::IcebergDataFusionConfig;
    ///
    /// let config = SessionConfig::new()
    ///     .with_option_extension(IcebergDataFusionConfig::default())
    ///     .set_bool("iceberg.execution.eager_file_planning", true)
    ///     .set_usize("iceberg.execution.data_file_concurrency_limit", 2);
    /// ```
    ///
    /// Scans honor DataFusion's execution batch size and its Parquet `pruning`,
    /// `enable_page_index`, `bloom_filter_on_read`, and `metadata_size_hint` options.
    /// Bloom-filter reads follow DataFusion's default of enabled.
    ///
    /// Rust callers can supply the complete reader options for scans planned with
    /// this config. These take precedence over individual SQL reader settings,
    /// including DataFusion's batch size and Parquet options. Omitted fields use
    /// Iceberg's defaults. The session's `iceberg.execution.eager_file_planning`
    /// setting still controls when the scan discovers files.
    /// ```
    /// use std::sync::Arc;
    /// use datafusion::prelude::SessionConfig;
    /// use iceberg::arrow::ArrowReaderOptions;
    ///
    /// let session = SessionConfig::new();
    /// let reader = ArrowReaderOptions::builder().with_batch_size(2048).build();
    /// let query_config = session.clone().with_extension(Arc::new(reader));
    /// ```
    pub struct IcebergDataFusionConfig {
        /// Options for executing table scans.
        pub execution: IcebergExecutionConfig, default = IcebergExecutionConfig::default()
    }
}

config_namespace! {
    /// Options for executing Iceberg scans, under `iceberg.execution`.
    pub struct IcebergExecutionConfig {
        /// Discover file tasks in TableProvider::scan instead of at execution, and
        /// split them across up to the session's target partitions.
        pub eager_file_planning: bool, default = false
        /// Retain projected file column metrics for eager statistics. Snapshot Theta
        /// NDVs apply only to the complete scan, not individual file assignments.
        /// Lazy scans still report snapshot row estimates without column statistics.
        pub column_stats_enabled: bool, default = false
        /// Maximum concurrent data files per output partition. Zero is treated as one.
        /// Set to `auto` to use Iceberg's execution-host parallelism.
        pub data_file_concurrency_limit: DataFileConcurrencyLimit, default = DataFileConcurrencyLimit::default()
        /// Iceberg-specific Parquet range-read and index settings.
        pub parquet: IcebergParquetConfig, default = IcebergParquetConfig::default()
    }
}

/// Maximum concurrent data files read by each scan partition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DataFileConcurrencyLimit {
    /// Let Iceberg choose the limit when it builds the reader.
    Auto,
    /// Read up to this many files concurrently. Zero is treated as one.
    Fixed(usize),
}

impl Default for DataFileConcurrencyLimit {
    fn default() -> Self {
        Self::Fixed(1)
    }
}

impl fmt::Display for DataFileConcurrencyLimit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Fixed(limit) => write!(f, "{limit}"),
        }
    }
}

config_field!(DataFileConcurrencyLimit, value => {
    if value.eq_ignore_ascii_case("auto") {
        DataFileConcurrencyLimit::Auto
    } else {
        DataFileConcurrencyLimit::Fixed(datafusion::config::default_config_transform(value)?)
    }
});

config_namespace! {
    /// Iceberg Parquet options under `iceberg.execution.parquet`.
    pub struct IcebergParquetConfig {
        /// Maximum gap in bytes between ranges to combine into one read.
        pub range_coalesce_bytes: u64, default = ParquetReadOptions::default().range_coalesce_bytes()
        /// Maximum concurrent range requests per file.
        pub range_fetch_concurrency: usize, default = ParquetReadOptions::default().range_fetch_concurrency()
        /// Preload the Parquet column index.
        pub preload_column_index: bool, default = ParquetReadOptions::default().preload_column_index()
        /// Preload the Parquet offset index.
        pub preload_offset_index: bool, default = ParquetReadOptions::default().preload_offset_index()
    }
}

impl ConfigExtension for IcebergDataFusionConfig {
    const PREFIX: &'static str = "iceberg";
}

static DEFAULT: LazyLock<IcebergDataFusionConfig> =
    LazyLock::new(IcebergDataFusionConfig::default);

impl IcebergDataFusionConfig {
    pub fn from_config_or_default(cfg: &SessionConfig) -> &Self {
        match cfg.options().extensions.get::<Self>() {
            Some(v) => v,
            None => &DEFAULT,
        }
    }
}

/// Resolves the reader options once, when planning the scan.
pub(crate) fn arrow_reader_options(config: &SessionConfig) -> ArrowReaderOptions {
    if let Some(options) = config.get_extension::<ArrowReaderOptions>() {
        return Arc::unwrap_or_clone(options);
    }

    let execution = &IcebergDataFusionConfig::from_config_or_default(config).execution;
    let parquet = &config.options().execution.parquet;
    let io = &execution.parquet;
    let parquet_options = ParquetReadOptions::builder()
        .with_metadata_size_hint(
            parquet
                .metadata_size_hint
                .unwrap_or_else(|| ParquetReadOptions::default().metadata_size_hint()),
        )
        .with_range_coalesce_bytes(io.range_coalesce_bytes)
        .with_range_fetch_concurrency(io.range_fetch_concurrency)
        .with_preload_column_index(io.preload_column_index)
        .with_preload_offset_index(io.preload_offset_index)
        .build();
    let options = ArrowReaderOptions::builder()
        .with_batch_size(config.batch_size())
        .with_row_group_filtering_enabled(parquet.pruning)
        .with_row_selection_enabled(parquet.enable_page_index)
        .with_bloom_filter_enabled(parquet.bloom_filter_on_read)
        .with_parquet_options(parquet_options);
    match execution.data_file_concurrency_limit {
        DataFileConcurrencyLimit::Auto => options.build(),
        DataFileConcurrencyLimit::Fixed(limit) => options
            .with_data_file_concurrency_limit(limit.max(1))
            .build(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::prelude::SessionContext;

    #[test]
    fn session_settings_reach_the_iceberg_reader() {
        let config = SessionConfig::new();
        let defaults = ArrowReaderOptions::builder()
            .with_batch_size(config.batch_size())
            .with_row_selection_enabled(true)
            .with_bloom_filter_enabled(true)
            .with_data_file_concurrency_limit(1)
            .build();
        assert_eq!(arrow_reader_options(&config), defaults);

        let config = config
            .with_option_extension(IcebergDataFusionConfig::default())
            .set_usize("datafusion.execution.batch_size", 512)
            .set_bool("datafusion.execution.parquet.pruning", false)
            .set_bool("datafusion.execution.parquet.enable_page_index", false)
            .set_bool("datafusion.execution.parquet.bloom_filter_on_read", false)
            .set_usize("datafusion.execution.parquet.metadata_size_hint", 8192)
            .set_usize("iceberg.execution.data_file_concurrency_limit", 3)
            .set_u64("iceberg.execution.parquet.range_coalesce_bytes", 2048)
            .set_usize("iceberg.execution.parquet.range_fetch_concurrency", 2)
            .set_bool("iceberg.execution.parquet.preload_column_index", false)
            .set_bool("iceberg.execution.parquet.preload_offset_index", false);
        let expected = ArrowReaderOptions::builder()
            .with_batch_size(512)
            .with_row_group_filtering_enabled(false)
            .with_row_selection_enabled(false)
            .with_bloom_filter_enabled(false)
            .with_data_file_concurrency_limit(3)
            .with_parquet_options(
                ParquetReadOptions::builder()
                    .with_metadata_size_hint(8192)
                    .with_range_coalesce_bytes(2048)
                    .with_range_fetch_concurrency(2)
                    .with_preload_column_index(false)
                    .with_preload_offset_index(false)
                    .build(),
            )
            .build();
        assert_eq!(arrow_reader_options(&config), expected);
    }

    #[tokio::test]
    async fn sql_can_delegate_file_concurrency_to_iceberg()
    -> datafusion::error::Result<()> {
        let ctx = SessionContext::new_with_config(
            SessionConfig::new()
                .with_option_extension(IcebergDataFusionConfig::default()),
        );
        let limit =
            || arrow_reader_options(ctx.state().config()).data_file_concurrency_limit();
        assert_eq!(limit(), Some(1));
        for (value, expected) in [("4", Some(4)), ("'auto'", None), ("0", Some(1))] {
            ctx.sql(&format!(
                "SET iceberg.execution.data_file_concurrency_limit = {value}"
            ))
            .await?
            .collect()
            .await?;
            assert_eq!(limit(), expected);
        }
        Ok(())
    }
}
