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

//! Differential tests comparing Iceberg filter pushdown against a `MemTable` copy.
//!
//! Each test builds an Iceberg table across multiple files and row groups, copies
//! its rows into a DataFusion `MemTable`, and verifies that generated `WHERE`
//! filters return the exact same row IDs from both tables.

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::sync::Arc;

use datafusion::arrow::array::{
    ArrayRef, AsArray, BooleanArray, Date32Array, Float32Array, Float64Array, Int32Array,
    Int64Array, RecordBatch, StringArray, TimestampMicrosecondArray,
};
use datafusion::arrow::datatypes::{
    DataType, Field, Int64Type, Schema as ArrowSchema, TimeUnit,
};
use datafusion::datasource::MemTable;
use datafusion::error::{DataFusionError, Result};
use datafusion::prelude::SessionContext;
use iceberg::TableIdent;
use iceberg::arrow::RecordBatchPartitionSplitter;
use iceberg::spec::{NestedField, PrimitiveType, Schema, Transform, Type};
use iceberg_datafusion::IcebergTableProvider;
use iceberg_datafusion_test_tools::{FixtureCatalog, FixtureTable};
use parquet::file::properties::{EnabledStatistics, WriterProperties};

const DEFAULT_SEED: u64 = 0x5EED_0149_2026_1216;
const FILTERS_PER_TABLE: usize = 250;

/// Deterministic SplitMix64 PRNG so test runs are reproducible across platforms.
struct Rng(u64);

impl Rng {
    fn from_env_or_default() -> (Self, u64) {
        let seed = std::env::var("FILTER_FUZZ_SEED")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(DEFAULT_SEED);
        (Self(seed), seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn gen_range(&mut self, upper: usize) -> usize {
        (self.next_u64() % (upper as u64)) as usize
    }

    fn choose<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.gen_range(items.len())]
    }
}

#[derive(Clone)]
struct Row {
    id: i64,
    b: Option<bool>,
    i: Option<i32>,
    l: Option<i64>,
    f: Option<f32>,
    d: Option<f64>,
    s: Option<&'static str>,
    dt: Option<i32>,
    ts: Option<i64>,
}

const LONG_STR_A: &str =
    "prefix_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa_tail_1";
const LONG_STR_B: &str =
    "prefix_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa_tail_2";

fn base_schema() -> Schema {
    Schema::builder()
        .with_fields(vec![
            NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
            NestedField::optional(2, "b", Type::Primitive(PrimitiveType::Boolean)).into(),
            NestedField::optional(3, "i", Type::Primitive(PrimitiveType::Int)).into(),
            NestedField::optional(4, "l", Type::Primitive(PrimitiveType::Long)).into(),
            NestedField::optional(5, "f", Type::Primitive(PrimitiveType::Float)).into(),
            NestedField::optional(6, "d", Type::Primitive(PrimitiveType::Double)).into(),
            NestedField::optional(7, "s", Type::Primitive(PrimitiveType::String)).into(),
            NestedField::optional(8, "dt", Type::Primitive(PrimitiveType::Date)).into(),
            NestedField::optional(9, "ts", Type::Primitive(PrimitiveType::Timestamp))
                .into(),
        ])
        .build()
        .expect("valid schema")
}

fn promoted_schema() -> Schema {
    Schema::builder()
        .with_fields(vec![
            NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
            NestedField::optional(2, "b", Type::Primitive(PrimitiveType::Boolean)).into(),
            NestedField::optional(3, "i", Type::Primitive(PrimitiveType::Long)).into(),
            NestedField::optional(4, "l", Type::Primitive(PrimitiveType::Long)).into(),
            NestedField::optional(5, "f", Type::Primitive(PrimitiveType::Float)).into(),
            NestedField::optional(6, "d", Type::Primitive(PrimitiveType::Double)).into(),
            NestedField::optional(7, "s", Type::Primitive(PrimitiveType::String)).into(),
            NestedField::optional(8, "dt", Type::Primitive(PrimitiveType::Date)).into(),
            NestedField::optional(9, "ts", Type::Primitive(PrimitiveType::Timestamp))
                .into(),
        ])
        .build()
        .expect("valid promoted schema")
}

fn rows_to_batch(rows: &[Row]) -> Result<RecordBatch> {
    let ids = Int64Array::from_iter_values(rows.iter().map(|r| r.id));
    let bs = BooleanArray::from_iter(rows.iter().map(|r| r.b));
    let is = Int32Array::from_iter(rows.iter().map(|r| r.i));
    let ls = Int64Array::from_iter(rows.iter().map(|r| r.l));
    let fs = Float32Array::from_iter(rows.iter().map(|r| r.f));
    let ds = Float64Array::from_iter(rows.iter().map(|r| r.d));
    let ss = StringArray::from_iter(rows.iter().map(|r| r.s));
    let dts = Date32Array::from_iter(rows.iter().map(|r| r.dt));
    let tss = TimestampMicrosecondArray::from_iter(rows.iter().map(|r| r.ts));

    Ok(RecordBatch::try_from_iter([
        ("id", Arc::new(ids) as ArrayRef),
        ("b", Arc::new(bs) as ArrayRef),
        ("i", Arc::new(is) as ArrayRef),
        ("l", Arc::new(ls) as ArrayRef),
        ("f", Arc::new(fs) as ArrayRef),
        ("d", Arc::new(ds) as ArrayRef),
        ("s", Arc::new(ss) as ArrayRef),
        ("dt", Arc::new(dts) as ArrayRef),
        ("ts", Arc::new(tss) as ArrayRef),
    ])?)
}

fn promoted_rows_to_batch(rows: &[(i64, Option<i64>)]) -> Result<RecordBatch> {
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("b", DataType::Boolean, true),
        Field::new("i", DataType::Int64, true),
        Field::new("l", DataType::Int64, true),
        Field::new("f", DataType::Float32, true),
        Field::new("d", DataType::Float64, true),
        Field::new("s", DataType::Utf8, true),
        Field::new("dt", DataType::Date32, true),
        Field::new("ts", DataType::Timestamp(TimeUnit::Microsecond, None), true),
    ]));
    let n = rows.len();
    let ids = Int64Array::from_iter_values(rows.iter().map(|(id, _)| *id));
    let bs = BooleanArray::from_iter((0..n).map(|k| Some(k % 2 == 0)));
    let is = Int64Array::from_iter(rows.iter().map(|(_, v)| *v));
    let ls = Int64Array::from_iter(rows.iter().map(|(_, v)| *v));
    let fs = Float32Array::from_iter((0..n).map(|k| Some((k as f32) - 2.0)));
    let ds = Float64Array::from_iter((0..n).map(|k| Some((k as f64) - 2.0)));
    let ss = StringArray::from_iter(
        (0..n).map(|k| Some(if k % 2 == 0 { "Évian" } else { "abc" })),
    );
    let dts = Date32Array::from_iter((0..n).map(|k| Some(19732 + (k as i32 % 3))));
    let tss = TimestampMicrosecondArray::from_iter(
        (0..n).map(|k| Some(1_704_844_800_000_000 + (k as i64) * 3_600_000_000)),
    );

    Ok(RecordBatch::try_new(
        schema,
        vec![
            Arc::new(ids),
            Arc::new(bs),
            Arc::new(is),
            Arc::new(ls),
            Arc::new(fs),
            Arc::new(ds),
            Arc::new(ss),
            Arc::new(dts),
            Arc::new(tss),
        ],
    )?)
}

fn row_group_writer_props() -> WriterProperties {
    // Force small row groups so every data file spans multiple row groups.
    WriterProperties::builder()
        .set_max_row_group_row_count(Some(4))
        .set_statistics_enabled(EnabledStatistics::Page)
        .build()
}

fn build_file_batches() -> Result<Vec<RecordBatch>> {
    // File 1: all-null data columns (except `id`), testing null-only pruning.
    let file1: Vec<Row> = (0..10)
        .map(|id| Row {
            id,
            b: None,
            i: None,
            l: None,
            f: None,
            d: None,
            s: None,
            dt: None,
            ts: None,
        })
        .collect();

    // File 2: float edge cases (NaN, -NaN, -0.0, 0.0, +-inf) and boundary ints.
    struct NumericSpec(Option<i32>, Option<i64>, Option<f32>, Option<f64>);
    let file2_specs = [
        NumericSpec(
            Some(i32::MIN),
            Some(i64::MIN),
            Some(f32::NAN),
            Some(f64::NAN),
        ),
        NumericSpec(
            Some(i32::MAX),
            Some(i64::MAX),
            Some(-f32::NAN),
            Some(-f64::NAN),
        ),
        NumericSpec(Some(-1), Some(-1), Some(-0.0), Some(-0.0)),
        NumericSpec(Some(0), Some(0), Some(0.0), Some(0.0)),
        NumericSpec(
            Some(1),
            Some(1),
            Some(f32::NEG_INFINITY),
            Some(f64::NEG_INFINITY),
        ),
        NumericSpec(
            Some(42),
            Some(100),
            Some(f32::INFINITY),
            Some(f64::INFINITY),
        ),
        NumericSpec(Some(-100), Some(-500), Some(-1.5), Some(-2.5)),
        NumericSpec(Some(100), Some(500), Some(1.5), Some(2.5)),
        NumericSpec(None, None, Some(f32::NAN), None),
        NumericSpec(Some(7), Some(7), None, Some(-0.0)),
    ];
    let file2: Vec<Row> = file2_specs
        .iter()
        .enumerate()
        .map(|(k, NumericSpec(i, l, f, d))| Row {
            id: 10 + k as i64,
            b: Some(k % 2 == 0),
            i: *i,
            l: *l,
            f: *f,
            d: *d,
            s: Some(if k % 2 == 0 { "Évian" } else { "Éclair" }),
            dt: Some(19732), // 2024-01-10
            ts: Some(1_704_844_800_000_000 + (k as i64) * 3_600_000_000),
        })
        .collect();

    // File 3: non-ASCII strings, LIKE metacharacters, empty string, and long truncated strings.
    let strings = [
        Some(""),
        Some("a"),
        Some("Évian"),
        Some("Éclair"),
        Some("éclair"),
        Some("東京"),
        Some("a%b"),
        Some("a_b"),
        Some("a\\b"),
        Some(LONG_STR_A),
        Some(LONG_STR_B),
        None,
    ];
    let file3: Vec<Row> = strings
        .iter()
        .enumerate()
        .map(|(k, s)| Row {
            id: 20 + k as i64,
            b: Some(k % 3 == 0),
            i: Some((k as i32) * 10 - 30),
            l: Some((k as i64) * 100 - 300),
            f: Some((k as f32) * 0.5 - 2.0),
            d: Some((k as f64) * 0.5 - 2.0),
            s: *s,
            dt: Some(19733 + (k as i32 % 2)), // 2024-01-11 / 2024-01-12
            ts: Some(1_704_931_200_000_000 + (k as i64) * 7_200_000_000),
        })
        .collect();

    // File 4: purely NaN floats/doubles (tests NaN-only file pruning) + pre-1970 dates.
    let file4: Vec<Row> = (0..10)
        .map(|k| Row {
            id: 40 + k,
            b: Some(false),
            i: Some(1000 + k as i32),
            l: Some(10_000 + k),
            f: Some(if k % 2 == 0 { f32::NAN } else { -f32::NAN }),
            d: Some(if k % 2 == 0 { f64::NAN } else { -f64::NAN }),
            s: Some(if k % 2 == 0 { "Évident" } else { "zebra" }),
            dt: Some(-1 - k as i32), // 1969-12-31 and earlier
            ts: Some(-86_400_000_000 * (k + 1)),
        })
        .collect();

    Ok(vec![
        rows_to_batch(&file1)?,
        rows_to_batch(&file2)?,
        rows_to_batch(&file3)?,
        rows_to_batch(&file4)?,
    ])
}

async fn append_all_files(
    table: &mut FixtureTable,
    batches: &[RecordBatch],
) -> Result<()> {
    let props = row_group_writer_props();
    let metadata = table.table().metadata();
    let spec = metadata.default_partition_spec().clone();
    let splitter = if spec.is_unpartitioned() {
        None
    } else {
        Some(
            RecordBatchPartitionSplitter::try_new_with_computed_values(
                metadata.current_schema().clone(),
                spec,
            )
            .map_err(|err| DataFusionError::External(Box::new(err)))?,
        )
    };

    let mut append = table.append().writer_properties(props);
    for batch in batches {
        match &splitter {
            None => append = append.file(batch.clone()),
            Some(splitter) => {
                let parts = splitter
                    .split(batch)
                    .map_err(|err| DataFusionError::External(Box::new(err)))?;
                for (_, part_batch) in parts {
                    append = append.file(part_batch);
                }
            }
        }
    }
    append.commit().await?;
    Ok(())
}

fn gen_leaf(rng: &mut Rng) -> String {
    let ops = ["=", "!=", "<", "<=", ">", ">="];
    let int_lits = [
        "-2147483648",
        "-100",
        "-1",
        "0",
        "1",
        "42",
        "1000",
        "2147483647",
    ];
    let long_lits = [
        "-9223372036854775808",
        "-2147483649",
        "-300",
        "-1",
        "0",
        "1",
        "100",
        "2147483648",
        "9223372036854775807",
    ];
    let float_lits = [
        "CAST('NaN' AS FLOAT)",
        "CAST('-NaN' AS FLOAT)",
        "CAST('-Infinity' AS FLOAT)",
        "CAST('Infinity' AS FLOAT)",
        "CAST('-0.0' AS FLOAT)",
        "CAST('0.0' AS FLOAT)",
        "CAST('-1.5' AS FLOAT)",
        "CAST('1.5' AS FLOAT)",
    ];
    let double_lits = [
        "CAST('NaN' AS DOUBLE)",
        "CAST('-NaN' AS DOUBLE)",
        "CAST('-Infinity' AS DOUBLE)",
        "CAST('Infinity' AS DOUBLE)",
        "-0.0",
        "0.0",
        "-2.5",
        "2.5",
    ];
    let str_lits = [
        "''",
        "'a'",
        "'Évian'",
        "'Éclair'",
        "'éclair'",
        "'東京'",
        "'a%b'",
        "'a_b'",
        &format!("'{LONG_STR_A}'"),
        &format!("'{LONG_STR_B}'"),
    ];
    let like_patterns = [
        "'Év%'",
        "'É%'",
        "'é%'",
        "'%tail_1'",
        "'prefix_%'",
        "'a\\%b'",
        "'a\\_b'",
        "'_v%'",
        "''",
        "'%'",
    ];
    let date_lits = [
        "DATE '1969-12-30'",
        "DATE '1969-12-31'",
        "DATE '1970-01-01'",
        "DATE '2024-01-10'",
        "DATE '2024-01-11'",
        "DATE '2024-01-12'",
    ];
    let ts_lits = [
        "TIMESTAMP '1969-12-31 00:00:00'",
        "TIMESTAMP '2024-01-10 00:00:00'",
        "TIMESTAMP '2024-01-10 05:00:00'",
        "TIMESTAMP '2024-01-11 00:00:00'",
    ];

    match rng.gen_range(11) {
        // 0: Boolean bare or negated or comparison
        0 => match rng.gen_range(4) {
            0 => "b".to_string(),
            1 => "NOT b".to_string(),
            2 => format!(
                "b {} {}",
                rng.choose(&["=", "!="]),
                rng.choose(&["true", "false"])
            ),
            _ => format!(
                "{} {} b",
                rng.choose(&["true", "false"]),
                rng.choose(&["=", "!="])
            ),
        },
        // 1: Int / Long comparisons in both operand orders
        1 => {
            let op = *rng.choose(&ops);
            if rng.gen_range(2) == 0 {
                let lit = *rng.choose(&int_lits);
                if rng.gen_range(2) == 0 {
                    format!("i {op} {lit}")
                } else {
                    format!("{lit} {op} i")
                }
            } else {
                let lit = *rng.choose(&long_lits);
                if rng.gen_range(2) == 0 {
                    format!("l {op} {lit}")
                } else {
                    format!("{lit} {op} l")
                }
            }
        }
        // 2: Float32 / Float64 comparisons in both operand orders
        2 => {
            let op = *rng.choose(&ops);
            if rng.gen_range(2) == 0 {
                let lit = *rng.choose(&float_lits);
                if rng.gen_range(2) == 0 {
                    format!("f {op} {lit}")
                } else {
                    format!("{lit} {op} f")
                }
            } else {
                let lit = *rng.choose(&double_lits);
                if rng.gen_range(2) == 0 {
                    format!("d {op} {lit}")
                } else {
                    format!("{lit} {op} d")
                }
            }
        }
        // 3: String comparisons in both operand orders
        3 => {
            let op = *rng.choose(&ops);
            let lit = *rng.choose(&str_lits);
            if rng.gen_range(2) == 0 {
                format!("s {op} {lit}")
            } else {
                format!("{lit} {op} s")
            }
        }
        // 4: Date & Timestamp comparisons in both operand orders
        4 => {
            let op = *rng.choose(&ops);
            if rng.gen_range(2) == 0 {
                let lit = *rng.choose(&date_lits);
                if rng.gen_range(2) == 0 {
                    format!("dt {op} {lit}")
                } else {
                    format!("{lit} {op} dt")
                }
            } else {
                let lit = *rng.choose(&ts_lits);
                if rng.gen_range(2) == 0 {
                    format!("ts {op} {lit}")
                } else {
                    format!("{lit} {op} ts")
                }
            }
        }
        // 5: IN / NOT IN
        5 => {
            let kw = if rng.gen_range(2) == 0 {
                "IN"
            } else {
                "NOT IN"
            };
            let count = 1 + rng.gen_range(4);
            match rng.gen_range(5) {
                0 => {
                    let vals: Vec<_> =
                        (0..count).map(|_| *rng.choose(&int_lits)).collect();
                    format!("i {kw} ({})", vals.join(", "))
                }
                1 => {
                    let vals: Vec<_> =
                        (0..count).map(|_| *rng.choose(&long_lits)).collect();
                    format!("l {kw} ({})", vals.join(", "))
                }
                2 => {
                    let vals: Vec<_> =
                        (0..count).map(|_| *rng.choose(&float_lits)).collect();
                    format!("f {kw} ({})", vals.join(", "))
                }
                3 => {
                    let vals: Vec<_> =
                        (0..count).map(|_| *rng.choose(&double_lits)).collect();
                    format!("d {kw} ({})", vals.join(", "))
                }
                _ => {
                    let vals: Vec<_> =
                        (0..count).map(|_| *rng.choose(&str_lits)).collect();
                    format!("s {kw} ({})", vals.join(", "))
                }
            }
        }
        // 6: IS NULL / IS NOT NULL
        6 => {
            let col = *rng.choose(&["b", "i", "l", "f", "d", "s", "dt", "ts"]);
            let kw = if rng.gen_range(2) == 0 {
                "IS NULL"
            } else {
                "IS NOT NULL"
            };
            format!("{col} {kw}")
        }
        // 7: LIKE / NOT LIKE
        7 => {
            let kw = if rng.gen_range(2) == 0 {
                "LIKE"
            } else {
                "NOT LIKE"
            };
            let pat = *rng.choose(&like_patterns);
            format!("s {kw} {pat}")
        }
        // 8: isnan(...)
        8 => {
            let arg = *rng.choose(&["f", "d", "-d", "abs(d)", "d + 1.0", "d * 2.0"]);
            if rng.gen_range(2) == 0 {
                format!("isnan({arg})")
            } else {
                format!("NOT isnan({arg})")
            }
        }
        // 9: Casts
        9 => {
            let op = *rng.choose(&ops);
            match rng.gen_range(3) {
                0 => format!("CAST(i AS BIGINT) {op} {}", rng.choose(&long_lits)),
                1 => format!("CAST(f AS DOUBLE) {op} {}", rng.choose(&double_lits)),
                _ => format!("CAST(i AS DOUBLE) {op} {}", rng.choose(&double_lits)),
            }
        }
        // 10: Date/Timestamp IN
        _ => {
            let kw = if rng.gen_range(2) == 0 {
                "IN"
            } else {
                "NOT IN"
            };
            if rng.gen_range(2) == 0 {
                format!(
                    "dt {kw} ({}, {})",
                    rng.choose(&date_lits),
                    rng.choose(&date_lits)
                )
            } else {
                format!(
                    "ts {kw} ({}, {})",
                    rng.choose(&ts_lits),
                    rng.choose(&ts_lits)
                )
            }
        }
    }
}

fn gen_expr(rng: &mut Rng, depth: usize) -> String {
    if depth == 0 || rng.gen_range(3) == 0 {
        return gen_leaf(rng);
    }
    match rng.gen_range(4) {
        0 => format!(
            "({}) AND ({})",
            gen_expr(rng, depth - 1),
            gen_expr(rng, depth - 1)
        ),
        1 => format!(
            "({}) OR ({})",
            gen_expr(rng, depth - 1),
            gen_expr(rng, depth - 1)
        ),
        2 => format!("NOT ({})", gen_expr(rng, depth - 1)),
        // Exercise bare boolean column mixed into AND / OR explicitly.
        _ => {
            let op = if rng.gen_range(2) == 0 { "AND" } else { "OR" };
            format!("b {op} ({})", gen_expr(rng, depth - 1))
        }
    }
}

/// Returns `Some(reason)` if this case hits a known open bug in the pinned
/// `iceberg-rust` revision or a separately tracked pushdown bug so CI stays green
/// while explicitly documenting it.
fn known_bug(layout_name: &str, filter: &str) -> Option<&'static str> {
    // apache/iceberg-rust#3626: Unicode prefix LIKE on a truncate[N] string partition
    // projects bytes vs code points and can drop matching files.
    if layout_name == "truncate_string" && filter.contains("LIKE 'É") {
        return Some("https://github.com/apache/iceberg-rust/issues/3626");
    }
    // `scalar_value_to_datum` converts `Float32` literals to `Datum::double`, which
    // `iceberg-rust`'s `Datum::f64_to_f32` turns into `AboveMax`/`BelowMin` for
    // `±Infinity`, dropping `f = ±Infinity` rows.
    if filter.contains("CAST('Infinity' AS FLOAT)")
        || filter.contains("CAST('-Infinity' AS FLOAT)")
    {
        return Some(
            "Float32 +/-Infinity widened to Double hits iceberg-rust f64_to_f32",
        );
    }
    None
}

async fn collect_ids(ctx: &SessionContext, sql: &str) -> Result<Vec<i64>> {
    let batches = ctx.sql(sql).await?.collect().await?;
    let mut ids = Vec::new();
    for batch in batches {
        let col = batch.column(0).as_primitive::<Int64Type>();
        ids.extend(col.values().iter().copied());
    }
    ids.sort_unstable();
    Ok(ids)
}

async fn assert_table_matches_memtable(
    layout_name: &str,
    layout_desc: &str,
    table: &FixtureTable,
    seed: u64,
    rng: &mut Rng,
) -> Result<()> {
    let ctx = SessionContext::new();
    let ice_provider = Arc::new(
        IcebergTableProvider::from_catalog(table.catalog(), table.ident().clone())
            .await?,
    );
    ctx.register_table("ice", ice_provider)?;

    // Copy the full table without a WHERE filter into a MemTable as ground truth.
    let full_df = ctx.sql("SELECT * FROM ice").await?;
    let arrow_schema = Arc::new(full_df.schema().as_arrow().clone());
    let all_batches = full_df.collect().await?;
    let mem_provider = Arc::new(MemTable::try_new(arrow_schema, vec![all_batches])?);
    ctx.register_table("mem", mem_provider)?;

    for idx in 0..FILTERS_PER_TABLE {
        let depth = rng.gen_range(3);
        let filter = gen_expr(rng, depth);

        if let Some(_reason) = known_bug(layout_name, &filter) {
            continue;
        }

        // Select only `id` (leaving filtered columns unselected) for most queries,
        // and select `id, s, d, i` occasionally to cover both projection shapes.
        let projection = if idx % 5 == 0 {
            "id, b, i, l, f, d, s, dt, ts"
        } else {
            "id"
        };
        let ice_sql = format!("SELECT {projection} FROM ice WHERE {filter}");
        let mem_sql = format!("SELECT {projection} FROM mem WHERE {filter}");

        let ice_ids = collect_ids(&ctx, &ice_sql).await.map_err(|err| {
            DataFusionError::Execution(format!(
                "Iceberg query failed (seed={seed}, layout={layout_name} [{layout_desc}], filter={filter}): {err}"
            ))
        })?;
        let mem_ids = collect_ids(&ctx, &mem_sql).await?;

        if ice_ids != mem_ids {
            let ice_set: BTreeSet<i64> = ice_ids.iter().copied().collect();
            let mem_set: BTreeSet<i64> = mem_ids.iter().copied().collect();
            let missing: Vec<i64> = mem_set.difference(&ice_set).copied().collect();
            let extra: Vec<i64> = ice_set.difference(&mem_set).copied().collect();
            let mut msg = String::new();
            let _ = writeln!(msg, "Filter pushdown mismatch vs MemTable!");
            let _ = writeln!(msg, "  seed:   {seed}");
            let _ = writeln!(msg, "  layout: {layout_name} ({layout_desc})");
            let _ = writeln!(msg, "  query:  {ice_sql}");
            let _ = writeln!(
                msg,
                "  missing rows (in MemTable, dropped by Iceberg): {missing:?}"
            );
            let _ = writeln!(
                msg,
                "  extra rows   (in Iceberg, not in MemTable):    {extra:?}"
            );
            panic!("{msg}");
        }
    }

    Ok(())
}

#[tokio::test]
async fn differential_filter_pushdown_matches_memtable() -> Result<()> {
    let (mut rng, seed) = Rng::from_env_or_default();
    let batches = build_file_batches()?;

    // 1. Unpartitioned
    {
        let fixtures = FixtureCatalog::try_new().await?;
        let mut table = fixtures
            .table(
                TableIdent::from_strs(["diff", "unpartitioned"]).unwrap(),
                base_schema(),
            )
            .create()
            .await?;
        append_all_files(&mut table, &batches).await?;
        assert_table_matches_memtable(
            "unpartitioned",
            "unpartitioned, 4 files, max_row_group_row_count=4",
            &table,
            seed,
            &mut rng,
        )
        .await?;
    }

    // 2. Identity-partitioned by Date (includes NULL partition)
    {
        let fixtures = FixtureCatalog::try_new().await?;
        let mut table = fixtures
            .table(
                TableIdent::from_strs(["diff", "id_date"]).unwrap(),
                base_schema(),
            )
            .partition_by("dt", Transform::Identity)
            .create()
            .await?;
        append_all_files(&mut table, &batches).await?;
        assert_table_matches_memtable(
            "identity_date",
            "partition_by(dt, Identity), 4 files, max_row_group_row_count=4",
            &table,
            seed,
            &mut rng,
        )
        .await?;
    }

    // 3. Bucket-partitioned by Int64
    {
        let fixtures = FixtureCatalog::try_new().await?;
        let mut table = fixtures
            .table(
                TableIdent::from_strs(["diff", "bucket_l"]).unwrap(),
                base_schema(),
            )
            .partition_by("l", Transform::Bucket(4))
            .create()
            .await?;
        append_all_files(&mut table, &batches).await?;
        assert_table_matches_memtable(
            "bucket_long",
            "partition_by(l, Bucket(4)), 4 files, max_row_group_row_count=4",
            &table,
            seed,
            &mut rng,
        )
        .await?;
    }

    // 4. Truncate-partitioned by String (includes non-ASCII prefixes)
    {
        let fixtures = FixtureCatalog::try_new().await?;
        let mut table = fixtures
            .table(
                TableIdent::from_strs(["diff", "trunc_s"]).unwrap(),
                base_schema(),
            )
            .partition_by("s", Transform::Truncate(3))
            .create()
            .await?;
        append_all_files(&mut table, &batches).await?;
        assert_table_matches_memtable(
            "truncate_string",
            "partition_by(s, Truncate(3)), 4 files, max_row_group_row_count=4",
            &table,
            seed,
            &mut rng,
        )
        .await?;
    }

    // 5. Time-transform partitioned by Day(ts)
    {
        let fixtures = FixtureCatalog::try_new().await?;
        let mut table = fixtures
            .table(
                TableIdent::from_strs(["diff", "day_ts"]).unwrap(),
                base_schema(),
            )
            .partition_by("ts", Transform::Day)
            .create()
            .await?;
        append_all_files(&mut table, &batches).await?;
        assert_table_matches_memtable(
            "day_timestamp",
            "partition_by(ts, Day), 4 files, max_row_group_row_count=4",
            &table,
            seed,
            &mut rng,
        )
        .await?;
    }

    // 6. Schema-evolved table: `i` promoted from Int -> Long after initial files.
    {
        let fixtures = FixtureCatalog::try_new().await?;
        let mut table = fixtures
            .table(
                TableIdent::from_strs(["diff", "promoted"]).unwrap(),
                base_schema(),
            )
            .create()
            .await?;
        append_all_files(&mut table, &batches).await?;
        table.set_current_schema(promoted_schema()).await?;

        let post_promotion = promoted_rows_to_batch(&[
            (100, Some(i64::MIN)),
            (101, Some(i64::from(i32::MIN) - 1)),
            (102, Some(0)),
            (103, Some(i64::from(i32::MAX) + 1)),
            (104, Some(i64::MAX)),
            (105, None),
        ])?;
        table
            .append()
            .writer_properties(row_group_writer_props())
            .file(post_promotion)
            .commit()
            .await?;

        assert_table_matches_memtable(
            "promoted_int_to_long",
            "unpartitioned, 4 Int32 files + schema evolution i:Int->Long + 1 Int64 file",
            &table,
            seed,
            &mut rng,
        )
        .await?;
    }

    Ok(())
}
