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
//! [`IcebergWriteExec`](crate::write::IcebergWriteExec) uses them to require its
//! input distributed or sorted by partition, for example by
//! `[id@0, iceberg_bucket(16, name@1)]`. Each applies iceberg-rust's transform,
//! the one the writer computes partition values with.
//!
//! The functions that keep their input's order declare it, so an input already
//! sorted by a timestamp needs no other sort for `iceberg_day` of it.
//!
//! Some functions fail on values far from 1970, where iceberg-rust returns null
//! or wraps: `iceberg_hour` from about 245,000 years, and `iceberg_year` and
//! `iceberg_month` from about 260,000.
//!
//! Register [`functions`] in a session to call them from SQL. A distributed engine
//! must also register them on its workers: plans encode a function by name, so
//! decoding an input distributed or sorted by one fails without them.
//!
//! ```
//! # use datafusion::prelude::SessionContext;
//! let ctx = SessionContext::new();
//! for function in iceberg_datafusion::functions::functions() {
//!     ctx.register_udf(function.as_ref().clone());
//! }
//! ```

use std::sync::Arc;

use datafusion::arrow::array::{Array, ArrayRef, AsArray, new_empty_array};
use datafusion::arrow::datatypes::{
    DataType, Field, FieldRef, Schema as ArrowSchema, TimestampMicrosecondType,
};
use datafusion::common::{
    Result, ScalarValue, exec_err, internal_err, not_impl_err, plan_datafusion_err,
    plan_err,
};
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

/// Every transform function:
/// - `iceberg_bucket(n, value)`: Iceberg's `bucket[n]`
/// - `iceberg_truncate(width, value)`: `truncate[width]`
/// - `iceberg_year(value)`: `year`, in years since 1970
/// - `iceberg_month(value)`: `month`, in months since 1970-01
/// - `iceberg_day(value)`: `day`, as a date
/// - `iceberg_hour(value)`: `hour`, in hours since 1970-01-01 00:00
pub fn functions() -> Vec<Arc<ScalarUDF>> {
    [
        Kind::Bucket,
        Kind::Truncate,
        Kind::Year,
        Kind::Month,
        Kind::Day,
        Kind::Hour,
    ]
    .map(udf)
    .into()
}

fn udf(kind: Kind) -> Arc<ScalarUDF> {
    Arc::new(ScalarUDF::new_from_impl(TransformFunction {
        kind,
        // `coerce_types` checks the argument types.
        signature: Signature::user_defined(Volatility::Immutable),
    }))
}

/// `transform` applied to `source`, an expression over `schema`. Fails for
/// `void`, whose value doesn't depend on a source, and for unknown transforms.
pub(crate) fn transform_expr(
    transform: &Transform,
    source: Arc<dyn PhysicalExpr>,
    schema: &ArrowSchema,
) -> Result<Arc<dyn PhysicalExpr>> {
    let width = |n: u32| Arc::new(Literal::new(ScalarValue::Int64(Some(n.into()))));
    let (kind, args): (_, Vec<Arc<dyn PhysicalExpr>>) = match *transform {
        Transform::Identity => return Ok(source),
        Transform::Bucket(n) => (Kind::Bucket, vec![width(n), source]),
        Transform::Truncate(w) => (Kind::Truncate, vec![width(w), source]),
        Transform::Year => (Kind::Year, vec![source]),
        Transform::Month => (Kind::Month, vec![source]),
        Transform::Day => (Kind::Day, vec![source]),
        Transform::Hour => (Kind::Hour, vec![source]),
        Transform::Void | Transform::Unknown => {
            return not_impl_err!("The Iceberg transform {transform} as an expression");
        }
    };
    call(udf(kind), args, schema)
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

const MICROSECONDS_PER_HOUR: i64 = 3_600_000_000;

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
                .ok_or_else(|| {
                    plan_datafusion_err!(
                        "{} takes a positive integer literal as its first argument",
                        self.name()
                    )
                })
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

    /// Fails if `output`, the transform of `input`, holds a null or wrapped
    /// value in place of one iceberg-rust can't represent. It returns null for a
    /// year or month outside chrono's range and, like Java, wraps an hour that
    /// overflows an `i32`, which only microseconds can. The declared nullability
    /// and order rely on this check.
    // TODO: remove the null check once the iceberg-rust pin includes
    // apache/iceberg-rust#3663, which computes every year and month.
    fn check_representable(&self, input: &ArrayRef, output: &ArrayRef) -> Result<()> {
        let hour_wraps = |micros: i64| {
            i32::try_from(micros.div_euclid(MICROSECONDS_PER_HOUR)).is_err()
        };
        let wraps = self.kind == Kind::Hour
            && input
                .as_primitive_opt::<TimestampMicrosecondType>()
                .is_some_and(|micros| micros.iter().flatten().any(hour_wraps));
        if wraps || output.null_count() > input.null_count() {
            return exec_err!("{} is out of range for a value", self.name());
        }
        Ok(())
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

    /// Casts views, which DataFusion reads Parquet strings and binaries as, to
    /// the types iceberg-rust's transforms read. The transforms reject the types
    /// Iceberg doesn't allow, except that year and month also read others, such
    /// as intervals, so those are rejected here.
    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        let (width, value) = self.split(arg_types)?;
        let value = match value {
            DataType::Utf8View => DataType::Utf8,
            DataType::BinaryView => DataType::Binary,
            DataType::Date32 | DataType::Timestamp(..) => value.clone(),
            other if matches!(self.kind, Kind::Year | Kind::Month) => {
                return plan_err!(
                    "{} takes a date or timestamp, got {other}",
                    self.name()
                );
            }
            other => other.clone(),
        };
        Ok(width.cloned().into_iter().chain([value]).collect())
    }

    /// The value's order, if the transform keeps it. Bucket hashes the value, and
    /// truncating an integer near its type's minimum wraps, as in Java. The time
    /// transforms keep every order, since
    /// [`check_representable`](Self::check_representable) rejects the values they
    /// would misplace.
    fn output_ordering(&self, inputs: &[ExprProperties]) -> Result<SortProperties> {
        let (_, value) = self.split(inputs)?;
        let keeps_order = match self.kind {
            Kind::Bucket => false,
            // Some expressions, such as `CASE`, don't report their type here, so
            // list the types that keep their order.
            Kind::Truncate => matches!(
                value.range.data_type(),
                DataType::Decimal128(..)
                    | DataType::Utf8
                    | DataType::LargeUtf8
                    | DataType::Binary
            ),
            Kind::Year | Kind::Month | Kind::Day | Kind::Hour => true,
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
        // Transforming no rows gives the output type, and fails at planning for
        // an unsupported input type.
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
        let input = value.to_array(args.number_rows)?;
        let values = function
            .transform(Arc::clone(&input))
            .map_err(to_datafusion_error)?;
        self.check_representable(&input, &values)?;
        Ok(ColumnarValue::Array(values))
    }
}

#[cfg(test)]
mod tests {
    use datafusion::arrow::array::{
        Date32Array, Decimal128Array, Int32Array, Int64Array, RecordBatch, StringArray,
        TimestampMicrosecondArray,
    };
    use datafusion::arrow::compute::{SortOptions, cast, sort};
    use datafusion::arrow::datatypes::{Int32Type, TimeUnit};
    use datafusion::arrow::util::pretty::pretty_format_batches;
    use datafusion::logical_expr::interval_arithmetic::Interval;
    use datafusion::physical_expr::expressions::{col, lit};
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

    /// The function of `kind` applied to a column of `values`.
    fn apply(kind: Kind, width: Option<i32>, values: &ArrayRef) -> Result<ArrayRef> {
        let schema =
            ArrowSchema::new(vec![Field::new("v", values.data_type().clone(), true)]);
        let args = width.map(lit).into_iter().chain([col("v", &schema)?]);
        let function = call(udf(kind), args.collect(), &schema)?;
        let batch = RecordBatch::try_new(Arc::new(schema), vec![Arc::clone(values)])?;
        function.evaluate(&batch)?.into_array(values.len())
    }

    /// The inputs are examples from the Iceberg spec, which gives the truncated
    /// values, and the hashes of `34` and `'iceberg'`: 2017239379 and 1210000089.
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

    /// The first four cases are the last timestamps whose hour fits an `i32`, on
    /// either side of 1970, and the ones just past them.
    #[test]
    fn rejects_values_whose_transform_is_out_of_range() -> Result<()> {
        let micros = DataType::Timestamp(TimeUnit::Microsecond, None);
        let nanos = DataType::Timestamp(TimeUnit::Nanosecond, None);
        let mut outcomes = Vec::new();
        for (kind, value, data_type) in [
            (Kind::Hour, 7730941132799999999, &micros),
            (Kind::Hour, 7730941132800000000, &micros),
            (Kind::Hour, -7730941132800000000, &micros),
            (Kind::Hour, -7730941132800000001, &micros),
            (Kind::Hour, i64::MAX, &nanos),
            (Kind::Day, i64::MAX, &micros),
            (Kind::Year, i64::MAX, &micros),
            (Kind::Month, i64::MAX, &micros),
            (Kind::Year, i32::MAX.into(), &DataType::Date32),
            (Kind::Month, i32::MAX.into(), &DataType::Date32),
        ] {
            // A null in the input isn't an error.
            let values = cast(&Int64Array::from(vec![Some(value), None]), data_type)?;
            let outcome = match apply(kind, None, &values) {
                Ok(output) => {
                    let output = cast(&output, &DataType::Int32)?;
                    let output = output.as_primitive::<Int32Type>();
                    format!("{:?}", output.iter().collect::<Vec<_>>())
                }
                Err(error) => error.strip_backtrace(),
            };
            outcomes.push(format!("{kind:?} of {value} as {data_type}: {outcome}"));
        }
        insta::assert_snapshot!(outcomes.join("\n"), @"
        Hour of 7730941132799999999 as Timestamp(µs): [Some(2147483647), None]
        Hour of 7730941132800000000 as Timestamp(µs): Execution error: iceberg_hour is out of range for a value
        Hour of -7730941132800000000 as Timestamp(µs): [Some(-2147483648), None]
        Hour of -7730941132800000001 as Timestamp(µs): Execution error: iceberg_hour is out of range for a value
        Hour of 9223372036854775807 as Timestamp(ns): [Some(2562047), None]
        Day of 9223372036854775807 as Timestamp(µs): [Some(106751991), None]
        Year of 9223372036854775807 as Timestamp(µs): Execution error: iceberg_year is out of range for a value
        Month of 9223372036854775807 as Timestamp(µs): Execution error: iceberg_month is out of range for a value
        Year of 2147483647 as Date32: Execution error: iceberg_year is out of range for a value
        Month of 2147483647 as Date32: Execution error: iceberg_month is out of range for a value
        ");
        Ok(())
    }

    #[test]
    fn rejects_transforms_without_a_function() -> Result<()> {
        let schema = ArrowSchema::new(vec![Field::new("v", DataType::Utf8, true)]);
        let source = col("v", &schema)?;
        let errors = [Transform::Void, Transform::Unknown].map(|transform| {
            transform_expr(&transform, Arc::clone(&source), &schema)
                .unwrap_err()
                .strip_backtrace()
        });
        insta::assert_snapshot!(errors.join("\n"), @"
        This feature is not implemented: The Iceberg transform void as an expression
        This feature is not implemented: The Iceberg transform unknown as an expression
        ");
        Ok(())
    }

    #[tokio::test]
    async fn rejects_invalid_arguments_at_planning() -> Result<()> {
        let mut errors = Vec::new();
        for sql in [
            "SELECT iceberg_bucket(1)",
            "SELECT iceberg_year(1, 2)",
            "SELECT iceberg_bucket(0, 1)",
            "SELECT iceberg_bucket(-1, 1)",
            "SELECT iceberg_bucket(4294967296, 1)",
            "SELECT iceberg_truncate(1.5, 1)",
            "SELECT iceberg_truncate(NULL, 1)",
            "SELECT iceberg_bucket(column1, 1) FROM (VALUES (16))",
            "SELECT iceberg_bucket(16, true)",
            "SELECT iceberg_hour(DATE '2017-11-16')",
            "SELECT iceberg_year(INTERVAL '5' YEAR)",
            "SELECT iceberg_month(1)",
        ] {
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
        SELECT iceberg_year(INTERVAL '5' YEAR): Error during planning: Execution error: Function 'iceberg_year' user-defined coercion failed with: Error during planning: iceberg_year takes a date or timestamp, got Interval(MonthDayNano). No function matches the given name and argument types 'iceberg_year(Interval(MonthDayNano))'. You might need to add explicit type casts.
        	Candidate functions:
        	iceberg_year(UserDefined)
        SELECT iceberg_month(1): Error during planning: Execution error: Function 'iceberg_month' user-defined coercion failed with: Error during planning: iceberg_month takes a date or timestamp, got Int64. No function matches the given name and argument types 'iceberg_month(Int64)'. You might need to add explicit type casts.
        	Candidate functions:
        	iceberg_month(UserDefined)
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
            let source = col(name, &schema)?;
            call(udf(Kind::Bucket), vec![lit(16_i64), source], &schema)?.nullable(&schema)
        };
        assert_eq!(
            [nullable("required")?, nullable("optional")?],
            [false, true]
        );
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

    /// DataFusion skips a sort where a function says it keeps its input's order,
    /// so each one that says so must return sorted values for sorted input. The
    /// values include nulls, both sides of the epoch and the integer minimums,
    /// where truncation wraps.
    #[test]
    fn keeps_order_only_where_the_transform_does() -> Result<()> {
        let longs: ArrayRef = Arc::new(Int64Array::from(vec![
            None,
            Some(i64::MIN),
            Some(-11),
            Some(-1),
            Some(0),
            Some(10),
            Some(i64::MAX),
        ]));
        let ints: ArrayRef = Arc::new(Int32Array::from(vec![
            None,
            Some(i32::MIN),
            Some(-11),
            Some(-1),
            Some(0),
            Some(10),
            Some(i32::MAX),
        ]));
        let decimals: ArrayRef = Arc::new(
            Decimal128Array::from(vec![None, Some(-9999), Some(-1), Some(0), Some(9999)])
                .with_precision_and_scale(4, 2)?,
        );
        let strings: ArrayRef = Arc::new(StringArray::from(vec![
            None,
            Some(""),
            Some("a"),
            Some("abc"),
            Some("abd"),
            Some("aé"),
            Some("éab"),
        ]));
        let dates: ArrayRef = Arc::new(Date32Array::from(vec![
            None,
            Some(-366),
            Some(-1),
            Some(0),
            Some(364),
            Some(17486),
        ]));
        let timestamps: ArrayRef = Arc::new(TimestampMicrosecondArray::from(vec![
            None,
            Some(-86_400_000_001),
            Some(-1),
            Some(0),
            Some(3_600_000_000),
            Some(1_510_871_468_000_000),
        ]));
        let timestamptzs = cast(
            &timestamps,
            &DataType::Timestamp(TimeUnit::Microsecond, Some("Europe/Oslo".into())),
        )?;

        let sorted = SortProperties::Ordered(SortOptions::default());
        let (mut declared, mut actual) = (Vec::new(), Vec::new());
        for (kind, width, values) in [
            (Kind::Bucket, Some(16), &ints),
            (Kind::Truncate, Some(10), &ints),
            (Kind::Truncate, Some(10), &longs),
            (Kind::Truncate, Some(10), &decimals),
            (Kind::Truncate, Some(2), &strings),
            (
                Kind::Truncate,
                Some(2),
                &cast(&strings, &DataType::LargeUtf8)?,
            ),
            (Kind::Truncate, Some(2), &cast(&strings, &DataType::Binary)?),
            (Kind::Year, None, &dates),
            (Kind::Year, None, &timestamps),
            (Kind::Month, None, &dates),
            (Kind::Month, None, &timestamptzs),
            (Kind::Day, None, &dates),
            (Kind::Day, None, &timestamps),
            (Kind::Hour, None, &timestamps),
        ] {
            let name = format!("{kind:?} of {}", values.data_type());
            let value = ExprProperties::new_unknown()
                .with_order(sorted)
                .with_range(Interval::make_unbounded(values.data_type())?);
            let width_properties = width.map(|_| ExprProperties::new_unknown());
            let inputs: Vec<_> = width_properties.into_iter().chain([value]).collect();
            let order = udf(kind).output_ordering(&inputs)?;
            declared.push((name.clone(), order == sorted));

            let output = apply(kind, width, values)?;
            actual.push((name, sort(&output, None)? == output));
        }
        assert_eq!(declared, actual);
        Ok(())
    }

    /// A `CASE` doesn't report its type to `output_ordering`. Truncating it must
    /// still sort, because the integer minimum wraps to a large positive value.
    #[tokio::test]
    async fn sorts_by_truncate_of_an_expression_without_a_known_type() -> Result<()> {
        let value = "CASE WHEN x < 0 THEN x ELSE x END";
        let table = query(&format!(
            "SELECT x, iceberg_truncate(10, {value}) AS truncated
             FROM (SELECT arrow_cast(column1, 'Int32') AS x
                   FROM (VALUES (-2147483648), (-2147483640), (5))
                   ORDER BY {value} LIMIT 3)
             ORDER BY iceberg_truncate(10, {value})"
        ))
        .await?;
        insta::assert_snapshot!(table, @"
        +-------------+-------------+
        | x           | truncated   |
        +-------------+-------------+
        | -2147483640 | -2147483640 |
        | 5           | 0           |
        | -2147483648 | 2147483646  |
        +-------------+-------------+
        ");
        Ok(())
    }
}
