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

//! Iceberg's partition transforms as DataFusion scalar functions.
//!
//! [`IcebergWriteExec`](crate::write::IcebergWriteExec) requires its input
//! ordered by these when writing a partitioned table without fanout, for
//! example by `[id@0, iceberg_bucket(16, name@1)]`: an identity field is its
//! source column, and a void field has no key. Each function applies
//! iceberg-rust's transform, the one the writer computes partition values with.
//!
//! The functions that keep their input's order tell DataFusion so, which lets
//! an input already sorted by a timestamp satisfy an ordering by
//! `iceberg_day` of it without another sort.
//!
//! Register [`functions`] in a session to call them from SQL:
//!
//! ```
//! # use datafusion::prelude::SessionContext;
//! let ctx = SessionContext::new();
//! for function in iceberg_datafusion::functions::functions() {
//!     ctx.register_udf(function.as_ref().clone());
//! }
//! ```

use std::sync::{Arc, LazyLock};

use datafusion::arrow::array::{ArrayRef, new_empty_array};
use datafusion::arrow::compute::cast;
use datafusion::arrow::datatypes::{DataType, Field, FieldRef, Schema as ArrowSchema};
use datafusion::common::{Result, ScalarValue, internal_err, not_impl_err, plan_err};
use datafusion::config::ConfigOptions;
use datafusion::logical_expr::sort_properties::{ExprProperties, SortProperties};
use datafusion::logical_expr::{
    ColumnarValue, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl,
    Signature, Volatility,
};
use datafusion::physical_expr::expressions::Literal;
use datafusion::physical_expr::{PhysicalExpr, ScalarFunctionExpr};
use iceberg::spec::Transform;
use iceberg::transform::create_transform_function;

use crate::to_datafusion_error;

/// `iceberg_bucket(n, value)`: Iceberg's `bucket[n]` transform.
pub fn bucket() -> Arc<ScalarUDF> {
    Arc::clone(&BUCKET)
}

/// `iceberg_truncate(width, value)`: Iceberg's `truncate[width]` transform.
pub fn truncate() -> Arc<ScalarUDF> {
    Arc::clone(&TRUNCATE)
}

/// `iceberg_year(value)`: Iceberg's `year` transform, in years since 1970.
pub fn year() -> Arc<ScalarUDF> {
    Arc::clone(&YEAR)
}

/// `iceberg_month(value)`: Iceberg's `month` transform, in months since 1970-01.
pub fn month() -> Arc<ScalarUDF> {
    Arc::clone(&MONTH)
}

/// `iceberg_day(value)`: Iceberg's `day` transform, as a date.
pub fn day() -> Arc<ScalarUDF> {
    Arc::clone(&DAY)
}

/// `iceberg_hour(value)`: Iceberg's `hour` transform, in hours since 1970-01-01 00:00.
pub fn hour() -> Arc<ScalarUDF> {
    Arc::clone(&HOUR)
}

/// All of this module's functions.
pub fn functions() -> Vec<Arc<ScalarUDF>> {
    vec![bucket(), truncate(), year(), month(), day(), hour()]
}

static BUCKET: LazyLock<Arc<ScalarUDF>> = LazyLock::new(|| udf(Kind::Bucket));
static TRUNCATE: LazyLock<Arc<ScalarUDF>> = LazyLock::new(|| udf(Kind::Truncate));
static YEAR: LazyLock<Arc<ScalarUDF>> = LazyLock::new(|| udf(Kind::Year));
static MONTH: LazyLock<Arc<ScalarUDF>> = LazyLock::new(|| udf(Kind::Month));
static DAY: LazyLock<Arc<ScalarUDF>> = LazyLock::new(|| udf(Kind::Day));
static HOUR: LazyLock<Arc<ScalarUDF>> = LazyLock::new(|| udf(Kind::Hour));

fn udf(kind: Kind) -> Arc<ScalarUDF> {
    Arc::new(ScalarUDF::new_from_impl(TransformFunction {
        kind,
        // `coerce_types` checks the arguments.
        signature: Signature::user_defined(Volatility::Immutable),
    }))
}

/// `transform` applied to `source`, an expression over `schema`, or `None` for
/// `void`, whose value is null in every row.
pub(crate) fn transform_expr(
    transform: &Transform,
    source: Arc<dyn PhysicalExpr>,
    schema: &ArrowSchema,
) -> Result<Option<Arc<dyn PhysicalExpr>>> {
    let width = |n: u32| Arc::new(Literal::new(ScalarValue::Int64(Some(n.into()))));
    let (function, args): (_, Vec<Arc<dyn PhysicalExpr>>) = match *transform {
        Transform::Identity => return Ok(Some(source)),
        Transform::Void => return Ok(None),
        Transform::Bucket(n) => (bucket(), vec![width(n), source]),
        Transform::Truncate(w) => (truncate(), vec![width(w), source]),
        Transform::Year => (year(), vec![source]),
        Transform::Month => (month(), vec![source]),
        Transform::Day => (day(), vec![source]),
        Transform::Hour => (hour(), vec![source]),
        Transform::Unknown => {
            return not_impl_err!("Unknown Iceberg partition transform");
        }
    };
    call(function, args, schema).map(Some)
}

/// A call of `function` on `args`, expressions over `schema`.
pub(crate) fn call(
    function: Arc<ScalarUDF>,
    args: Vec<Arc<dyn PhysicalExpr>>,
    schema: &ArrowSchema,
) -> Result<Arc<dyn PhysicalExpr>> {
    // None of the functions built here reads the session's configuration.
    let config = Arc::new(ConfigOptions::default());
    Ok(Arc::new(ScalarFunctionExpr::try_new(
        function, args, schema, config,
    )?))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Kind {
    Bucket,
    Truncate,
    Year,
    Month,
    Day,
    Hour,
}

impl Kind {
    fn takes_width(self) -> bool {
        matches!(self, Self::Bucket | Self::Truncate)
    }
}

#[derive(Debug, PartialEq, Eq, Hash)]
struct TransformFunction {
    kind: Kind,
    signature: Signature,
}

impl TransformFunction {
    /// Splits `args` into the width, for `iceberg_bucket` and `iceberg_truncate`,
    /// and the value to transform.
    fn split<'a, T>(&self, args: &'a [T]) -> Result<(Option<&'a T>, &'a T)> {
        match (self.kind.takes_width(), args) {
            (true, [width, value]) => Ok((Some(width), value)),
            (false, [value]) => Ok((None, value)),
            (takes_width, _) => plan_err!(
                "{} takes {} argument(s), got {}",
                self.name(),
                if takes_width { 2 } else { 1 },
                args.len()
            ),
        }
    }

    /// The Iceberg transform applied with `width`, which must be a positive
    /// integer literal for `iceberg_bucket` and `iceberg_truncate`.
    fn transform(&self, width: Option<&ScalarValue>) -> Result<Transform> {
        let width = || {
            width
                .filter(|width| width.data_type().is_integer())
                .and_then(|width| match width.cast_to(&DataType::Int64) {
                    Ok(ScalarValue::Int64(Some(width))) => u32::try_from(width).ok(),
                    _ => None,
                })
                .filter(|width| *width > 0)
                .map_or_else(
                    || {
                        plan_err!(
                            "{} takes a positive integer literal as its first argument",
                            self.name()
                        )
                    },
                    Ok,
                )
        };
        Ok(match self.kind {
            Kind::Bucket => Transform::Bucket(width()?),
            Kind::Truncate => Transform::Truncate(width()?),
            Kind::Year => Transform::Year,
            Kind::Month => Transform::Month,
            Kind::Day => Transform::Day,
            Kind::Hour => Transform::Hour,
        })
    }
}

impl ScalarUDFImpl for TransformFunction {
    fn name(&self) -> &str {
        match self.kind {
            Kind::Bucket => "iceberg_bucket",
            Kind::Truncate => "iceberg_truncate",
            Kind::Year => "iceberg_year",
            Kind::Month => "iceberg_month",
            Kind::Day => "iceberg_day",
            Kind::Hour => "iceberg_hour",
        }
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    /// Casts view types to the types iceberg-rust's transforms read. DataFusion
    /// reads Parquet strings and binaries as views by default.
    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        let (width, value) = self.split(arg_types)?;
        let value = match value {
            DataType::Utf8View => DataType::Utf8,
            DataType::BinaryView => DataType::Binary,
            other => other.clone(),
        };
        Ok(width.cloned().into_iter().chain([value]).collect())
    }

    /// The order of the value for the transforms that never decrease as it
    /// grows. Bucket hashes it. Integer truncation wraps below the type's
    /// minimum, as Java's does, so it isn't order-preserving there. The time
    /// transforms read a timestamp in UTC whatever its time zone (see
    /// [`in_utc`]), so they keep the order of every date and timestamp.
    fn output_ordering(&self, inputs: &[ExprProperties]) -> Result<SortProperties> {
        let (_, value) = self.split(inputs)?;
        let keeps_order = match (self.kind, value.range.data_type()) {
            (Kind::Bucket, _) => false,
            (Kind::Truncate, data_type) => matches!(
                data_type,
                DataType::Utf8
                    | DataType::LargeUtf8
                    | DataType::Binary
                    | DataType::Decimal128(..)
            ),
            (_, DataType::Date32 | DataType::Timestamp(..)) => true,
            _ => false,
        };
        Ok(if keeps_order {
            value.sort_properties
        } else {
            SortProperties::Unordered
        })
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        internal_err!(
            "{}: return_field_from_args should be called instead",
            self.name()
        )
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        let (width, _) = self.split(args.scalar_arguments)?;
        let (_, value) = self.split(args.arg_fields)?;
        let transform = self.transform(width.copied().flatten())?;
        // The type the transform returns for no rows is the type it returns for
        // any, and an input type it doesn't support fails here, at planning.
        let output = create_transform_function(&transform)
            .and_then(|function| function.transform(new_empty_array(value.data_type())))
            .map_err(to_datafusion_error)?;
        Ok(Arc::new(Field::new(
            self.name(),
            output.data_type().clone(),
            value.is_nullable(),
        )))
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let (width, value) = self.split(&args.args)?;
        let width = match width {
            Some(ColumnarValue::Scalar(width)) => Some(width),
            _ => None,
        };
        let function = create_transform_function(&self.transform(width)?)
            .map_err(to_datafusion_error)?;
        let values = function
            .transform(in_utc(value.to_array(args.number_rows)?)?)
            .map_err(to_datafusion_error)?;
        Ok(ColumnarValue::Array(values))
    }
}

/// `array`, with a timestamp's time zone set to UTC, which keeps its values.
/// Iceberg computes a timestamp's year and month in UTC, but iceberg-rust reads
/// them in the array's time zone at the pinned revision.
// TODO: remove once the iceberg-rust pin includes apache/iceberg-rust#3237.
fn in_utc(array: ArrayRef) -> Result<ArrayRef> {
    match array.data_type() {
        DataType::Timestamp(unit, Some(_)) => Ok(cast(
            &array,
            &DataType::Timestamp(*unit, Some("+00:00".into())),
        )?),
        _ => Ok(array),
    }
}

#[cfg(test)]
mod tests {
    use datafusion::arrow::util::pretty::pretty_format_batches;
    use datafusion::prelude::SessionContext;

    use super::*;

    fn session() -> SessionContext {
        let ctx = SessionContext::new();
        for function in functions() {
            ctx.register_udf(function.as_ref().clone());
        }
        ctx
    }

    async fn query(sql: &str) -> Result<String> {
        let batches = session().sql(sql).await?.collect().await?;
        Ok(pretty_format_batches(&batches)?.to_string())
    }

    /// The examples in the Iceberg spec's appendix B: `34` and `'iceberg'` hash
    /// to 2017239379 and 1210000089, and 2017-11-16 22:31:08 is in year 47,
    /// month 574 and hour 419686 since 1970.
    #[tokio::test]
    async fn computes_the_iceberg_specs_examples() -> Result<()> {
        let table = query(
            "SELECT iceberg_bucket(16, 34) AS bucket_long,
                    iceberg_bucket(16, 'iceberg') AS bucket_string,
                    iceberg_truncate(10, -1) AS truncate_long,
                    iceberg_truncate(3, 'iceberg') AS truncate_string,
                    iceberg_year(DATE '2017-11-16') AS year,
                    iceberg_month(TIMESTAMP '2017-11-16 22:31:08') AS month,
                    iceberg_day(TIMESTAMP '2017-11-16 22:31:08') AS day,
                    iceberg_hour(TIMESTAMP '2017-11-16 22:31:08') AS hour",
        )
        .await?;
        insta::assert_snapshot!(table, @"
        +-------------+---------------+---------------+-----------------+------+-------+------------+--------+
        | bucket_long | bucket_string | truncate_long | truncate_string | year | month | day        | hour   |
        +-------------+---------------+---------------+-----------------+------+-------+------------+--------+
        | 3           | 9             | -10           | ice             | 47   | 574   | 2017-11-16 | 419686 |
        +-------------+---------------+---------------+-----------------+------+-------+------------+--------+
        ");
        Ok(())
    }

    /// 2017-12-31 23:30 UTC is 2018-01-01 00:30 in Oslo. Iceberg reads every
    /// timestamp in UTC, so the values are the same in every time zone.
    #[tokio::test]
    async fn reads_timestamps_in_utc() -> Result<()> {
        let mut lines = Vec::new();
        for time_zone in ["+00:00", "Europe/Oslo", "-05:00"] {
            // A cast between time zones keeps the instant.
            let ts = format!(
                "arrow_cast(arrow_cast(TIMESTAMP '2017-12-31 23:30:00', \
                 'Timestamp(µs, \"+00:00\")'), 'Timestamp(µs, \"{time_zone}\")')"
            );
            let table = query(&format!(
                "SELECT {ts} AS ts, iceberg_year({ts}) AS year,
                        iceberg_month({ts}) AS month, iceberg_day({ts}) AS day,
                        iceberg_hour({ts}) AS hour"
            ))
            .await?;
            lines.push(table);
        }
        insta::assert_snapshot!(lines.join("\n"), @"
        +----------------------+------+-------+------------+--------+
        | ts                   | year | month | day        | hour   |
        +----------------------+------+-------+------------+--------+
        | 2017-12-31T23:30:00Z | 47   | 575   | 2017-12-31 | 420767 |
        +----------------------+------+-------+------------+--------+
        +---------------------------+------+-------+------------+--------+
        | ts                        | year | month | day        | hour   |
        +---------------------------+------+-------+------------+--------+
        | 2018-01-01T00:30:00+01:00 | 47   | 575   | 2017-12-31 | 420767 |
        +---------------------------+------+-------+------------+--------+
        +---------------------------+------+-------+------------+--------+
        | ts                        | year | month | day        | hour   |
        +---------------------------+------+-------+------------+--------+
        | 2017-12-31T18:30:00-05:00 | 47   | 575   | 2017-12-31 | 420767 |
        +---------------------------+------+-------+------------+--------+
        ");
        Ok(())
    }

    #[test]
    fn rejects_the_unknown_transform() -> Result<()> {
        let schema = ArrowSchema::new(vec![Field::new("v", DataType::Utf8, true)]);
        let source = datafusion::physical_expr::expressions::col("v", &schema)?;
        let error = transform_expr(&Transform::Unknown, source, &schema).unwrap_err();
        insta::assert_snapshot!(error.strip_backtrace(), @"This feature is not implemented: Unknown Iceberg partition transform");
        Ok(())
    }

    /// Columns go through the array path, and a null stays null.
    #[tokio::test]
    async fn transforms_columns_with_nulls() -> Result<()> {
        let table = query(
            "SELECT column1 AS value, iceberg_bucket(16, column1) AS bucket,
                    iceberg_truncate(10, column1) AS truncate
             FROM (VALUES (34), (-1), (NULL))",
        )
        .await?;
        insta::assert_snapshot!(table, @"
        +-------+--------+----------+
        | value | bucket | truncate |
        +-------+--------+----------+
        | 34    | 3      | 30       |
        | -1    | 8      | -10      |
        |       |        |          |
        +-------+--------+----------+
        ");
        Ok(())
    }

    #[tokio::test]
    async fn rejects_invalid_arguments_at_planning() -> Result<()> {
        let mut errors = Vec::new();
        for sql in [
            "SELECT iceberg_bucket(0, 1)",
            "SELECT iceberg_bucket(-1, 1)",
            "SELECT iceberg_bucket(4294967296, 1)",
            "SELECT iceberg_truncate(1.5, 1)",
            "SELECT iceberg_truncate(NULL, 1)",
            "SELECT iceberg_bucket(column1, 1) FROM (VALUES (16))",
            "SELECT iceberg_bucket(16, true)",
            "SELECT iceberg_hour(DATE '2017-11-16')",
        ] {
            let error = session().sql(sql).await.unwrap_err();
            errors.push(format!("{sql}: {}", error.strip_backtrace()));
        }
        insta::assert_snapshot!(errors.join("\n"), @"
        SELECT iceberg_bucket(0, 1): Error during planning: iceberg_bucket takes a positive integer literal as its first argument
        SELECT iceberg_bucket(-1, 1): Error during planning: iceberg_bucket takes a positive integer literal as its first argument
        SELECT iceberg_bucket(4294967296, 1): Error during planning: iceberg_bucket takes a positive integer literal as its first argument
        SELECT iceberg_truncate(1.5, 1): Error during planning: iceberg_truncate takes a positive integer literal as its first argument
        SELECT iceberg_truncate(NULL, 1): Error during planning: iceberg_truncate takes a positive integer literal as its first argument
        SELECT iceberg_bucket(column1, 1) FROM (VALUES (16)): Error during planning: iceberg_bucket takes a positive integer literal as its first argument
        SELECT iceberg_bucket(16, true): IcebergError(FeatureUnsupported)
        caused by
        Execution error: FeatureUnsupported => Unsupported data type for bucket transform: Boolean
        SELECT iceberg_hour(DATE '2017-11-16'): IcebergError(FeatureUnsupported)
        caused by
        Execution error: FeatureUnsupported => Unsupported data type for hour transform: Date32
        ");
        Ok(())
    }

    /// A transform returns null only for a null, so its result is nullable only
    /// if its input is.
    #[test]
    fn is_nullable_only_for_nullable_input() -> Result<()> {
        let schema = ArrowSchema::new(vec![
            Field::new("required", DataType::Int64, false),
            Field::new("optional", DataType::Int64, true),
        ]);
        let nullable = |name: &str| -> Result<bool> {
            let source = datafusion::physical_expr::expressions::col(name, &schema)?;
            call(
                bucket(),
                vec![Arc::new(Literal::new(16i64.into())), source],
                &schema,
            )?
            .nullable(&schema)
        };
        assert_eq!(
            [nullable("required")?, nullable("optional")?],
            [false, true]
        );
        Ok(())
    }

    /// SQL checks the argument count with `coerce_types`.
    #[tokio::test]
    async fn rejects_a_wrong_argument_count() -> Result<()> {
        let mut errors = Vec::new();
        for sql in ["SELECT iceberg_bucket(1)", "SELECT iceberg_year(1, 2)"] {
            let error = session().sql(sql).await.unwrap_err();
            errors.push(format!("{sql}: {}", error.strip_backtrace()));
        }
        insta::assert_snapshot!(errors.join("\n"), @"
        SELECT iceberg_bucket(1): Error during planning: Execution error: Function 'iceberg_bucket' user-defined coercion failed with: Error during planning: iceberg_bucket takes 2 argument(s), got 1. No function matches the given name and argument types 'iceberg_bucket(Int64)'. You might need to add explicit type casts.
        	Candidate functions:
        	iceberg_bucket(UserDefined)
        SELECT iceberg_year(1, 2): Error during planning: Execution error: Function 'iceberg_year' user-defined coercion failed with: Error during planning: iceberg_year takes 1 argument(s), got 2. No function matches the given name and argument types 'iceberg_year(Int64, Int64)'. You might need to add explicit type casts.
        	Candidate functions:
        	iceberg_year(UserDefined)
        ");
        Ok(())
    }

    /// DataFusion reads Parquet strings and binaries as views; they get the
    /// same values as the types iceberg-rust reads.
    #[tokio::test]
    async fn transforms_view_types() -> Result<()> {
        let table = query(
            "SELECT iceberg_bucket(16, arrow_cast('iceberg', 'Utf8View')) AS bucket_string,
                    iceberg_truncate(3, arrow_cast('iceberg', 'Utf8View')) AS truncate_string,
                    iceberg_bucket(16, arrow_cast(X'00010203', 'BinaryView')) AS bucket_binary,
                    iceberg_bucket(16, X'00010203') AS bucket_binary_plain",
        )
        .await?;
        insta::assert_snapshot!(table, @"
        +---------------+-----------------+---------------+---------------------+
        | bucket_string | truncate_string | bucket_binary | bucket_binary_plain |
        +---------------+-----------------+---------------+---------------------+
        | 9             | ice             | 9             | 9                   |
        +---------------+-----------------+---------------+---------------------+
        ");
        Ok(())
    }

    #[test]
    fn keeps_order_only_where_the_transform_does() -> Result<()> {
        use datafusion::arrow::compute::SortOptions;
        use datafusion::arrow::datatypes::TimeUnit;
        use datafusion::logical_expr::interval_arithmetic::Interval;

        let ordered = SortProperties::Ordered(SortOptions::default());
        let value = |data_type: DataType| -> Result<ExprProperties> {
            Ok(ExprProperties::new_unknown()
                .with_order(ordered)
                .with_range(Interval::make_unbounded(&data_type)?))
        };
        let width = ExprProperties::new_unknown().with_order(SortProperties::Singleton);
        let timestamp = |time_zone: Option<&str>| {
            DataType::Timestamp(TimeUnit::Microsecond, time_zone.map(Into::into))
        };
        let cases = [
            (bucket(), DataType::Int32),
            (truncate(), DataType::Int32),
            (truncate(), DataType::Int64),
            (truncate(), DataType::Utf8),
            (truncate(), DataType::LargeUtf8),
            (truncate(), DataType::Binary),
            (truncate(), DataType::Decimal128(10, 2)),
            (year(), DataType::Date32),
            (year(), DataType::Int32),
            (month(), timestamp(None)),
            (month(), timestamp(Some("Europe/Oslo"))),
            (day(), timestamp(Some("+00:00"))),
            (hour(), timestamp(Some("-05:00"))),
        ];
        let mut lines = Vec::new();
        for (function, data_type) in cases {
            let mut inputs = vec![value(data_type.clone())?];
            if function.name() == "iceberg_day" {
                // Descending input stays descending.
                inputs[0].sort_properties = SortProperties::Ordered(SortOptions {
                    descending: true,
                    nulls_first: false,
                });
            }
            if matches!(function.name(), "iceberg_bucket" | "iceberg_truncate") {
                inputs.insert(0, width.clone());
            }
            let order = function.inner().output_ordering(&inputs)?;
            lines.push(format!("{}({data_type}): {order:?}", function.name()));
        }
        insta::assert_snapshot!(lines.join("\n"), @r#"
        iceberg_bucket(Int32): Unordered
        iceberg_truncate(Int32): Unordered
        iceberg_truncate(Int64): Unordered
        iceberg_truncate(Utf8): Ordered(SortOptions { descending: false, nulls_first: true })
        iceberg_truncate(LargeUtf8): Ordered(SortOptions { descending: false, nulls_first: true })
        iceberg_truncate(Binary): Ordered(SortOptions { descending: false, nulls_first: true })
        iceberg_truncate(Decimal128(10, 2)): Ordered(SortOptions { descending: false, nulls_first: true })
        iceberg_year(Date32): Ordered(SortOptions { descending: false, nulls_first: true })
        iceberg_year(Int32): Unordered
        iceberg_month(Timestamp(µs)): Ordered(SortOptions { descending: false, nulls_first: true })
        iceberg_month(Timestamp(µs, "Europe/Oslo")): Ordered(SortOptions { descending: false, nulls_first: true })
        iceberg_day(Timestamp(µs, "+00:00")): Ordered(SortOptions { descending: true, nulls_first: false })
        iceberg_hour(Timestamp(µs, "-05:00")): Ordered(SortOptions { descending: false, nulls_first: true })
        "#);
        Ok(())
    }
}
