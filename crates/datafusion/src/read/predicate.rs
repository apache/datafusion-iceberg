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

use std::cmp::Ordering;

use datafusion::arrow::datatypes::DataType;
use datafusion::logical_expr::expr::{InList, ScalarFunction};
use datafusion::logical_expr::{BinaryExpr, Expr, Like, Operator};
use datafusion::scalar::ScalarValue;
use iceberg::expr::{BinaryExpression, Predicate, PredicateOperator, Reference};
use iceberg::spec::{Datum, PrimitiveLiteral, PrimitiveType, Type};

/// A filter converted to an iceberg [`Predicate`].
enum Converted {
    /// Matches exactly the rows the filter matches.
    Exact(Predicate),
    /// Implied by the filter but not equivalent to it, because an unconvertible
    /// AND operand was dropped, or because the filter matches some NaN rows but
    /// not others. Sound to push down, unsound to negate.
    Implied(Predicate),
}

impl Converted {
    fn into_predicate(self) -> Predicate {
        match self {
            Converted::Exact(predicate) | Converted::Implied(predicate) => predicate,
        }
    }
}

/// Converts DataFusion filters ([`Expr`]) to an iceberg [`Predicate`].
/// If none of the filters could be converted, return `None` which adds no predicates to the scan operation.
/// If the conversion was successful, return the converted predicates combined with an AND operator.
///
/// The filters must be type-coerced, as DataFusion's analyzer leaves them: each
/// literal has the type of the column it's compared with. A literal of another
/// type can make binding the predicate fail the scan or, for a decimal compared
/// with a `long` column, skip files wrongly (apache/iceberg-rust#3815).
pub fn convert_filters_to_predicate(filters: &[Expr]) -> Option<Predicate> {
    filters
        .iter()
        .filter_map(predicate)
        .map(Converted::into_predicate)
        .reduce(Predicate::and)
}

/// Converts a filter expression, or returns `None` if no part of it can be
/// pushed down.
fn predicate(expr: &Expr) -> Option<Converted> {
    let exact = match expr {
        Expr::BinaryExpr(BinaryExpr {
            left,
            op: Operator::And,
            right,
        }) => return and(predicate(left), predicate(right)),
        Expr::BinaryExpr(BinaryExpr {
            left,
            op: Operator::Or,
            right,
        }) => return Some(or(predicate(left)?, predicate(right)?)),
        Expr::BinaryExpr(binary) => return comparison(binary),
        // A bare column in filter position is a boolean check (`col = true`, and
        // `col = false` under `NOT`). Both are exact because null matches neither
        // the original expression nor the equality. Handling `NOT col` directly
        // avoids `!(col = true)` -> `col != true`, which metrics pruning cannot
        // use to skip files.
        Expr::Column(column) => Reference::new(column.name()).equal_to(Datum::bool(true)),
        Expr::Not(inner) => match column(inner) {
            Some(column) => column.equal_to(Datum::bool(false)),
            None => match predicate(inner)? {
                Converted::Exact(p) => !p,
                Converted::Implied(_) => return None,
            },
        },
        Expr::InList(InList {
            expr,
            list,
            negated,
        }) => {
            let column = column(expr)?;
            let datums = list.iter().map(literal).collect::<Option<Vec<_>>>()?;
            match float_values(&datums) {
                Some(values) => return Some(float_in_list(column, &values, *negated)),
                None if *negated => column.is_not_in(datums),
                None => column.is_in(datums),
            }
        }
        Expr::IsNull(expr) => column(expr)?.is_null(),
        Expr::IsNotNull(expr) => column(expr)?.is_not_null(),
        // Only a simple prefix pattern (`'prefix%'`) is pushed down. Iceberg's
        // StartsWith is case-sensitive, so ILIKE isn't, and neither is an
        // explicit ESCAPE clause.
        // TODO: Support an ESCAPE clause by having `like_prefix` unescape with
        // that character instead of `\`.
        Expr::Like(Like {
            negated,
            expr,
            pattern,
            escape_char: None,
            case_insensitive: false,
        }) => {
            let datum = literal(pattern)?;
            let PrimitiveLiteral::String(pattern) = datum.literal() else {
                return None;
            };
            let prefix = Datum::string(like_prefix(pattern)?);
            let column = column(expr)?;
            if *negated {
                column.not_starts_with(prefix)
            } else {
                column.starts_with(prefix)
            }
        }
        // Scalar functions are identified by name, unlike dedicated `Expr`
        // variants such as `Expr::IsNull`.
        Expr::ScalarFunction(ScalarFunction { func, args }) => {
            match (func.name(), args.as_slice()) {
                ("isnan", [arg]) => resolve_nan_preserving_reference(arg)?.is_nan(),
                _ => return None,
            }
        }
        _ => return None,
    };
    Some(Converted::Exact(exact))
}

/// Drops an unconvertible operand, which leaves a predicate implied by the
/// conjunction.
fn and(left: Option<Converted>, right: Option<Converted>) -> Option<Converted> {
    match (left, right) {
        (Some(Converted::Exact(left)), Some(Converted::Exact(right))) => {
            Some(Converted::Exact(left.and(right)))
        }
        (Some(left), Some(right)) => Some(Converted::Implied(
            left.into_predicate().and(right.into_predicate()),
        )),
        (Some(kept), None) | (None, Some(kept)) => {
            Some(Converted::Implied(kept.into_predicate()))
        }
        (None, None) => None,
    }
}

/// Takes both operands: dropping one would drop the rows only it matches.
fn or(left: Converted, right: Converted) -> Converted {
    match (left, right) {
        (Converted::Exact(left), Converted::Exact(right)) => {
            Converted::Exact(left.or(right))
        }
        (left, right) => {
            Converted::Implied(left.into_predicate().or(right.into_predicate()))
        }
    }
}

/// Converts `column op literal`, or `literal op column` with `op` swapped.
fn comparison(binary: &BinaryExpr) -> Option<Converted> {
    let (column, op, datum) = match (column(&binary.left), literal(&binary.right)) {
        (Some(column), Some(datum)) => (column, binary.op, datum),
        _ => (
            column(&binary.right)?,
            binary.op.swap()?,
            literal(&binary.left)?,
        ),
    };
    let op = match op {
        Operator::Eq => PredicateOperator::Eq,
        Operator::NotEq => PredicateOperator::NotEq,
        Operator::Lt => PredicateOperator::LessThan,
        Operator::LtEq => PredicateOperator::LessThanOrEq,
        Operator::Gt => PredicateOperator::GreaterThan,
        Operator::GtEq => PredicateOperator::GreaterThanOrEq,
        _ => return None,
    };
    if let PrimitiveLiteral::Double(value) = datum.literal() {
        return Some(float_comparison(column, op, value.0));
    }
    let predicate = Predicate::Binary(BinaryExpression::new(op, column, datum));
    Some(Converted::Exact(predicate))
}

/// Converts `column op value` for a float `value`, so that it keeps the rows
/// DataFusion's comparison matches.
///
/// DataFusion treats -0.0 as equal to 0.0 (see
/// `datafusion::common::float_semantics`), but compares NaN by its bits: a NaN
/// with the sign bit set is less than every number and one without is greater,
/// and two NaNs are equal only if their bits are. Iceberg skips files by its own
/// rules: -0.0 is less than 0.0, and no comparison matches NaN, only `IS NAN` and
/// `IS NOT NAN` do, and those can't tell NaNs apart. So this compares the values
/// other than NaN, with a zero standing for both zeros, and then adds or excludes
/// the NaN rows; see [`with_nan`].
///
/// TODO: When apache/datafusion#26091 makes every NaN equal and greater than every
/// number, a NaN row compares with a number as `Greater` only, and with a NaN
/// literal as `Equal` only, and every number is less than a NaN literal.
/// `float_predicate_pushdown.slt` checks the current rules and fails when they
/// change.
fn float_comparison(column: Reference, op: PredicateOperator, value: f64) -> Converted {
    use Ordering::{Equal, Greater, Less};
    if value.is_nan() {
        // Every number is less than a NaN literal, or greater if the literal's sign
        // bit is set.
        let number = if value.is_sign_negative() {
            Greater
        } else {
            Less
        };
        let numbers = if holds(op, number) {
            Predicate::AlwaysTrue
        } else {
            Predicate::AlwaysFalse
        };
        // A NaN row may be less than, equal to or greater than it, by its bits.
        return with_nan(
            column,
            numbers,
            &[Less, Equal, Greater].map(|o| holds(op, o)),
        );
    }
    let numbers = number_comparison(column.clone(), op, value);
    // A NaN row is less than any number if its sign bit is set, and greater if not.
    with_nan(column, numbers, &[Less, Greater].map(|o| holds(op, o)))
}

/// Compares `column` with a number other than NaN.
fn number_comparison(column: Reference, op: PredicateOperator, value: f64) -> Predicate {
    if value != 0.0 {
        return Predicate::Binary(BinaryExpression::new(
            op,
            column,
            Datum::double(value),
        ));
    }
    // A zero stands for both -0.0 and 0.0, which Iceberg orders -0.0 < 0.0.
    match op {
        PredicateOperator::Eq => zeros(column),
        PredicateOperator::NotEq => column
            .clone()
            .less_than(Datum::double(-0.0))
            .or(column.greater_than(Datum::double(0.0))),
        PredicateOperator::LessThan => column.less_than(Datum::double(-0.0)),
        PredicateOperator::LessThanOrEq => {
            column.less_than_or_equal_to(Datum::double(0.0))
        }
        PredicateOperator::GreaterThan => column.greater_than(Datum::double(0.0)),
        PredicateOperator::GreaterThanOrEq => {
            column.greater_than_or_equal_to(Datum::double(-0.0))
        }
        _ => unreachable!("not a comparison: {op}"),
    }
}

/// Converts `column IN (values)`, or `NOT IN` if `negated`, for float `values`:
/// a row matches if it equals any of them, as compared by [`float_comparison`].
fn float_in_list(column: Reference, values: &[f64], negated: bool) -> Converted {
    // Zeros are matched by `zeros`, as in comparisons: Iceberg compares set members
    // by its own order, so a set holding 0.0 alone would not match -0.0.
    let numbers: Vec<Datum> = values
        .iter()
        .filter(|value| !value.is_nan() && **value != 0.0)
        .map(|value| Datum::double(*value))
        .collect();
    let mut matches = if numbers.is_empty() {
        Predicate::AlwaysFalse
    } else {
        column.clone().is_in(numbers)
    };
    if values.contains(&0.0) {
        matches = matches.or(zeros(column.clone()));
    }
    // A NaN row never equals a number, and may equal a NaN in the list.
    let nan_matches = [false, values.iter().any(|value| value.is_nan())];
    if negated {
        with_nan(column, matches.negate(), &nan_matches.map(|m| !m))
    } else {
        with_nan(column, matches, &nan_matches)
    }
}

/// Matches -0.0 and 0.0.
fn zeros(column: Reference) -> Predicate {
    column
        .clone()
        .greater_than_or_equal_to(Datum::double(-0.0))
        .and(column.less_than_or_equal_to(Datum::double(0.0)))
}

/// Adds the NaN rows to the rows `numbers` matches, or excludes them.
/// `nan_matches` holds whether the filter matches a NaN row, for each way a NaN
/// row can compare with the literal. If it matches in some ways but not others,
/// the NaN rows are kept, and the result is only implied by the filter.
fn with_nan(column: Reference, numbers: Predicate, nan_matches: &[bool]) -> Converted {
    if nan_matches.iter().all(|m| *m) {
        Converted::Exact(numbers.or(column.is_nan()))
    } else if nan_matches.iter().any(|m| *m) {
        Converted::Implied(numbers.or(column.is_nan()))
    } else {
        Converted::Exact(numbers.and(column.is_not_nan()))
    }
}

/// Whether `a op b` holds when `a.cmp(b)` is `ordering`.
fn holds(op: PredicateOperator, ordering: Ordering) -> bool {
    match op {
        PredicateOperator::Eq => ordering.is_eq(),
        PredicateOperator::NotEq => ordering.is_ne(),
        PredicateOperator::LessThan => ordering.is_lt(),
        PredicateOperator::LessThanOrEq => ordering.is_le(),
        PredicateOperator::GreaterThan => ordering.is_gt(),
        PredicateOperator::GreaterThanOrEq => ordering.is_ge(),
        _ => unreachable!("not a comparison: {op}"),
    }
}

/// The values of `datums` if all of them are floats.
fn float_values(datums: &[Datum]) -> Option<Vec<f64>> {
    datums
        .iter()
        .map(|datum| match datum.literal() {
            PrimitiveLiteral::Double(value) => Some(value.0),
            _ => None,
        })
        .collect()
}

fn column(expr: &Expr) -> Option<Reference> {
    match expr {
        Expr::Column(column) => Some(Reference::new(column.name())),
        _ => None,
    }
}

fn literal(expr: &Expr) -> Option<Datum> {
    match expr {
        Expr::Literal(value, _) => scalar_value_to_datum(value),
        _ => None,
    }
}

/// Returns the literal prefix of a `prefix%` LIKE pattern, or `None` for any other
/// pattern. Without an `ESCAPE` clause, DataFusion and Arrow treat `\` as an escape
/// character: `\c` matches a literal `c`, and a trailing `\` matches itself. The prefix
/// is unescaped the same way, and an escaped trailing `%` is not a wildcard.
fn like_prefix(pattern: &str) -> Option<String> {
    let mut prefix = String::with_capacity(pattern.len());
    let mut chars = pattern.chars();
    while let Some(c) = chars.next() {
        match c {
            '\\' => prefix.push(chars.next().unwrap_or('\\')),
            '%' => return chars.as_str().is_empty().then_some(prefix),
            '_' => return None,
            c => prefix.push(c),
        }
    }
    None
}

/// Attempts to resolve a numeric expression argument down to a single column
/// [`Reference`] such that `isnan(arg)` is logically equivalent to
/// `isnan(reference)`.
///
/// Both table providers report filter pushdown as `Inexact`, so DataFusion
/// re-applies the original predicate after scanning. We therefore only need the
/// pushed-down predicate to be implied by the original filter (it may match
/// extra rows, but must never drop a matching one). Every transformation handled
/// here preserves NaN-ness *exactly* — the result is NaN if and only if the
/// wrapped column is NaN — so both `isnan(arg)` and `NOT isnan(arg)` are sound:
///
/// * negation: `-x` is NaN iff `x` is NaN
/// * `abs(x)`: `abs(x)` is NaN iff `x` is NaN
/// * `x + c`, `c + x`, `x - c`, `c - x` for a finite literal `c`
/// * `x * c`, `c * x`, `x / c` for a finite, non-zero literal `c`
///
/// Multiplication/division by zero and `c / x` are intentionally rejected: e.g.
/// `x * 0` is NaN when `x` is `±inf`, so it does not imply `x` is NaN.
fn resolve_nan_preserving_reference(expr: &Expr) -> Option<Reference> {
    match expr {
        Expr::Column(column) => Some(Reference::new(column.name())),
        Expr::Negative(inner) => resolve_nan_preserving_reference(inner),
        Expr::ScalarFunction(ScalarFunction { func, args })
            if func.name() == "abs" && args.len() == 1 =>
        {
            resolve_nan_preserving_reference(&args[0])
        }
        Expr::BinaryExpr(binary) => resolve_nan_preserving_binary(binary),
        _ => None,
    }
}

/// Resolves the column reference from an arithmetic expression that combines a
/// single column with a finite literal while preserving NaN-ness. See
/// [`resolve_nan_preserving_reference`] for the soundness argument.
///
/// Expressions with column references on both sides (e.g. `(x + 1) * (x - 2)`)
/// are not supported. Handling them safely would require both operands to
/// resolve to the *same* column (`x + y` cannot be expressed as a single
/// `col IS NAN`) and the operator combination itself to be NaN-preserving:
/// `(x + 1) * (x - 2)` is NaN iff `x` is NaN, but `(x + 1) - (x - 2)` is NaN
/// for `x = inf` (`inf - inf`) even though `x` is not.
///
/// TODO: support NaN-preserving expressions with column references on both
/// sides, see <https://github.com/apache/iceberg-rust/issues/2154>.
fn resolve_nan_preserving_binary(binary: &BinaryExpr) -> Option<Reference> {
    let (left, right) = (&binary.left, &binary.right);
    match binary.op {
        // `x + c`, `c + x`, `x - c` and `c - x` are NaN iff `x` is NaN, for any
        // finite literal `c`. The column may be on either side.
        Operator::Plus | Operator::Minus => {
            if finite_literal(right).is_some() {
                resolve_nan_preserving_reference(left)
            } else if finite_literal(left).is_some() {
                resolve_nan_preserving_reference(right)
            } else {
                None
            }
        }

        // `x * c` and `c * x` are NaN iff `x` is NaN, but only when `c` is
        // non-zero. Per IEEE-754:
        //   - inf is not NaN
        //   - inf * 0 is NaN
        // so multiplying by zero is rejected. The column may be on either side.
        Operator::Multiply => {
            if matches!(finite_literal(right), Some(c) if c != 0.0) {
                resolve_nan_preserving_reference(left)
            } else if matches!(finite_literal(left), Some(c) if c != 0.0) {
                resolve_nan_preserving_reference(right)
            } else {
                None
            }
        }

        // `x / c` is NaN iff `x` is NaN, for a finite non-zero literal `c`.
        // `c / x` is rejected and the column must be the dividend (left side).
        // Per IEEE-754:
        //   - 0 is not NaN
        //   - 0 / 0 is NaN
        // so `c / x` is not NaN-preserving.
        Operator::Divide => {
            if matches!(finite_literal(right), Some(c) if c != 0.0) {
                resolve_nan_preserving_reference(left)
            } else {
                None
            }
        }

        _ => None,
    }
}

/// Returns the value of `expr` as an `f64` if it is a finite numeric literal
/// (i.e. not a non-literal, non-numeric, or infinite/NaN value). The numeric
/// conversion is delegated to DataFusion's [`ScalarValue::cast_to`]; the value
/// is only used to inspect finiteness and sign (precision loss is irrelevant).
fn finite_literal(expr: &Expr) -> Option<f64> {
    let Expr::Literal(value, _) = expr else {
        return None;
    };
    match value.cast_to(&DataType::Float64).ok()? {
        ScalarValue::Float64(Some(v)) if v.is_finite() => Some(v),
        _ => None,
    }
}

const MILLIS_PER_DAY: i64 = 24 * 60 * 60 * 1000;

/// Convert a scalar value to an iceberg datum.
fn scalar_value_to_datum(value: &ScalarValue) -> Option<Datum> {
    match value {
        ScalarValue::Boolean(Some(v)) => Some(Datum::bool(*v)),
        ScalarValue::Int8(Some(v)) => Some(Datum::int(*v as i32)),
        ScalarValue::Int16(Some(v)) => Some(Datum::int(*v as i32)),
        ScalarValue::Int32(Some(v)) => Some(Datum::int(*v)),
        ScalarValue::Int64(Some(v)) => Some(Datum::long(*v)),
        ScalarValue::Float32(Some(v)) => Some(Datum::double(*v as f64)),
        ScalarValue::Float64(Some(v)) => Some(Datum::double(*v)),
        ScalarValue::Utf8(Some(v)) => Some(Datum::string(v.clone())),
        ScalarValue::LargeUtf8(Some(v)) => Some(Datum::string(v.clone())),
        ScalarValue::Binary(Some(v)) => Some(Datum::binary(v.clone())),
        ScalarValue::LargeBinary(Some(v)) => Some(Datum::binary(v.clone())),
        ScalarValue::Date32(Some(v)) => Some(Datum::date(*v)),
        ScalarValue::Date64(Some(v)) => Some(Datum::date((*v / MILLIS_PER_DAY) as i32)),
        // Timestamp conversions
        // Note: TimestampSecond and TimestampMillisecond are not handled here because
        // DataFusion's type coercion always converts them to match the column type
        // (either TimestampMicrosecond or TimestampNanosecond) before predicate pushdown.
        // See unit tests for how those conversions would work if needed.
        ScalarValue::TimestampMicrosecond(Some(v), None) => {
            Some(Datum::timestamp_micros(*v))
        }
        ScalarValue::TimestampNanosecond(Some(v), None) => {
            Some(Datum::timestamp_nanos(*v))
        }
        // Note: Arrow stores tz-aware timestamps as UTC epoch values; the tz
        // only affects display. The same is true for iceberg's tz-aware datum
        // types.
        ScalarValue::TimestampMicrosecond(Some(v), Some(_)) => {
            Some(Datum::timestamptz_micros(*v))
        }
        ScalarValue::TimestampNanosecond(Some(v), Some(_)) => {
            Some(Datum::timestamptz_nanos(*v))
        }
        ScalarValue::Decimal128(Some(v), precision, scale) => {
            decimal_to_datum(*v, *precision, *scale)
        }
        _ => None,
    }
}

/// Converts a `Decimal128` literal to an Iceberg decimal with the same value,
/// precision and scale. Returns `None` for a value with more digits than its
/// precision, which Arrow allows and Iceberg doesn't, and for a negative scale,
/// which iceberg-rust's `PrimitiveType::Decimal` can't represent.
fn decimal_to_datum(value: i128, precision: u8, scale: i8) -> Option<Datum> {
    let precision = u32::from(precision);
    let scale = u32::try_from(scale).ok()?;
    // `try_from_bytes` reads Iceberg's serialization of a decimal, its unscaled
    // value in big-endian two's complement, so the value is kept exactly. It
    // doesn't validate the datum; `to` checks that the value fits the precision.
    //
    // TODO: Use `Datum::decimal_from_mantissa` instead if iceberg-rust makes it
    // public (apache/iceberg-rust#3918). It builds the datum and checks the
    // precision in one call.
    let datum = Datum::try_from_bytes(
        &value.to_be_bytes(),
        PrimitiveType::Decimal { precision, scale },
    )
    .ok()?;
    datum.to(&Type::decimal(precision, scale).ok()?).ok()
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use datafusion::arrow::datatypes::{DataType, Field, Schema, TimeUnit};
    use datafusion::common::DFSchema;
    use datafusion::logical_expr::utils::split_conjunction;
    use datafusion::logical_expr::{Operator, binary_expr};
    use datafusion::prelude::{Expr, SessionContext, col, lit};
    use iceberg::expr::{Predicate, Reference};
    use iceberg::spec::{Datum, Type};
    use parquet::arrow::PARQUET_FIELD_ID_META_KEY;

    use super::convert_filters_to_predicate;

    fn create_test_schema() -> DFSchema {
        let arrow_schema =
            Schema::new(vec![
                Field::new("foo", DataType::Int32, true).with_metadata(HashMap::from([
                    (PARQUET_FIELD_ID_META_KEY.to_string(), "1".to_string()),
                ])),
                Field::new("bar", DataType::Utf8, true).with_metadata(HashMap::from([(
                    PARQUET_FIELD_ID_META_KEY.to_string(),
                    "2".to_string(),
                )])),
                Field::new("ts", DataType::Timestamp(TimeUnit::Second, None), true)
                    .with_metadata(HashMap::from([(
                        PARQUET_FIELD_ID_META_KEY.to_string(),
                        "3".to_string(),
                    )])),
                Field::new("qux", DataType::Float64, true).with_metadata(HashMap::from(
                    [(PARQUET_FIELD_ID_META_KEY.to_string(), "4".to_string())],
                )),
                Field::new("b", DataType::Boolean, true).with_metadata(HashMap::from([
                    (PARQUET_FIELD_ID_META_KEY.to_string(), "5".to_string()),
                ])),
            ]);
        DFSchema::try_from_qualified_schema("my_table", &arrow_schema).unwrap()
    }

    fn convert_to_iceberg_predicate(sql: &str) -> Option<Predicate> {
        let df_schema = create_test_schema();
        let expr = SessionContext::new()
            .parse_sql_expr(sql, &df_schema)
            .unwrap();
        let exprs: Vec<Expr> = split_conjunction(&expr).into_iter().cloned().collect();
        convert_filters_to_predicate(&exprs[..])
    }

    #[test]
    fn test_predicate_conversion_with_single_condition() {
        let predicate = convert_to_iceberg_predicate("foo = 1").unwrap();
        assert_eq!(predicate, Reference::new("foo").equal_to(Datum::long(1)));

        let predicate = convert_to_iceberg_predicate("foo != 1").unwrap();
        assert_eq!(
            predicate,
            Reference::new("foo").not_equal_to(Datum::long(1))
        );

        let predicate = convert_to_iceberg_predicate("foo > 1").unwrap();
        assert_eq!(
            predicate,
            Reference::new("foo").greater_than(Datum::long(1))
        );

        let predicate = convert_to_iceberg_predicate("foo >= 1").unwrap();
        assert_eq!(
            predicate,
            Reference::new("foo").greater_than_or_equal_to(Datum::long(1))
        );

        let predicate = convert_to_iceberg_predicate("foo < 1").unwrap();
        assert_eq!(predicate, Reference::new("foo").less_than(Datum::long(1)));

        let predicate = convert_to_iceberg_predicate("foo <= 1").unwrap();
        assert_eq!(
            predicate,
            Reference::new("foo").less_than_or_equal_to(Datum::long(1))
        );

        let predicate = convert_to_iceberg_predicate("foo is null").unwrap();
        assert_eq!(predicate, Reference::new("foo").is_null());

        let predicate = convert_to_iceberg_predicate("foo is not null").unwrap();
        assert_eq!(predicate, Reference::new("foo").is_not_null());

        let predicate = convert_to_iceberg_predicate("foo in (5, 6)").unwrap();
        assert_eq!(
            predicate,
            Reference::new("foo").is_in([Datum::long(5), Datum::long(6)])
        );

        let predicate = convert_to_iceberg_predicate("foo not in (5, 6)").unwrap();
        assert_eq!(
            predicate,
            Reference::new("foo").is_not_in([Datum::long(5), Datum::long(6)])
        );

        let predicate = convert_to_iceberg_predicate("not foo = 1").unwrap();
        assert_eq!(predicate, !Reference::new("foo").equal_to(Datum::long(1)));
    }

    #[test]
    fn test_predicate_conversion_with_single_unsupported_condition() {
        for sql in [
            "foo + 1 = 1",
            "length(bar) = 1",
            "foo in (1, 2, foo)",
            "1 in (foo)",
            "foo + 1 is null",
            "foo = qux",
            "1 = 1",
            "foo is distinct from 1",
        ] {
            assert_eq!(convert_to_iceberg_predicate(sql), None, "sql: {sql}");
        }
    }

    #[test]
    fn test_predicate_conversion_with_single_condition_rev() {
        let foo = || Reference::new("foo");
        for (sql, expected) in [
            ("1 = foo", foo().equal_to(Datum::long(1))),
            ("1 != foo", foo().not_equal_to(Datum::long(1))),
            ("1 < foo", foo().greater_than(Datum::long(1))),
            ("1 <= foo", foo().greater_than_or_equal_to(Datum::long(1))),
            ("1 > foo", foo().less_than(Datum::long(1))),
            ("1 >= foo", foo().less_than_or_equal_to(Datum::long(1))),
        ] {
            assert_eq!(
                convert_to_iceberg_predicate(sql),
                Some(expected),
                "sql: {sql}"
            );
        }
    }

    #[test]
    fn test_predicate_conversion_with_boolean_column() {
        let b = |value| Reference::new("b").equal_to(Datum::bool(value));
        let foo = || Reference::new("foo");
        for (sql, expected) in [
            ("b", b(true)),
            ("not b", b(false)),
            (
                "b and foo > 1",
                b(true).and(foo().greater_than(Datum::long(1))),
            ),
            (
                "b or foo > 1",
                b(true).or(foo().greater_than(Datum::long(1))),
            ),
            (
                "(b and foo > 1) or foo < 0",
                b(true)
                    .and(foo().greater_than(Datum::long(1)))
                    .or(foo().less_than(Datum::long(0))),
            ),
            (
                "not (b and foo > 1)",
                !(b(true).and(foo().greater_than(Datum::long(1)))),
            ),
        ] {
            assert_eq!(
                convert_to_iceberg_predicate(sql),
                Some(expected),
                "sql: {sql}"
            );
        }
    }

    #[test]
    fn test_predicate_conversion_with_and_condition() {
        let sql = "foo > 1 and bar = 'test'";
        let predicate = convert_to_iceberg_predicate(sql).unwrap();
        let expected_predicate = Predicate::and(
            Reference::new("foo").greater_than(Datum::long(1)),
            Reference::new("bar").equal_to(Datum::string("test")),
        );
        assert_eq!(predicate, expected_predicate);
    }

    #[test]
    fn test_predicate_conversion_with_and_condition_unsupported() {
        let sql = "foo > 1 and length(bar) = 1";
        let predicate = convert_to_iceberg_predicate(sql).unwrap();
        let expected_predicate = Reference::new("foo").greater_than(Datum::long(1));
        assert_eq!(predicate, expected_predicate);
    }

    #[test]
    fn test_predicate_conversion_with_and_condition_both_unsupported() {
        let sql = "foo in (1, 2, foo) and length(bar) = 1";
        let predicate = convert_to_iceberg_predicate(sql);
        assert_eq!(predicate, None);
    }

    #[test]
    fn test_predicate_conversion_with_or_condition_unsupported() {
        let sql = "foo > 1 or length(bar) = 1";
        let predicate = convert_to_iceberg_predicate(sql);
        assert_eq!(predicate, None);
    }

    #[test]
    fn test_predicate_conversion_with_or_condition_supported() {
        let sql = "foo > 1 or bar = 'test'";
        let predicate = convert_to_iceberg_predicate(sql).unwrap();
        let expected_predicate = Predicate::or(
            Reference::new("foo").greater_than(Datum::long(1)),
            Reference::new("bar").equal_to(Datum::string("test")),
        );
        assert_eq!(predicate, expected_predicate);
    }

    #[test]
    fn test_predicate_conversion_with_complex_binary_expr() {
        let sql = "(foo > 1 and bar = 'test') or foo < 0 ";
        let predicate = convert_to_iceberg_predicate(sql).unwrap();

        let inner_predicate = Predicate::and(
            Reference::new("foo").greater_than(Datum::long(1)),
            Reference::new("bar").equal_to(Datum::string("test")),
        );
        let expected_predicate = Predicate::or(
            inner_predicate,
            Reference::new("foo").less_than(Datum::long(0)),
        );
        assert_eq!(predicate, expected_predicate);
    }

    #[test]
    fn test_predicate_conversion_with_one_and_expr_supported() {
        let sql = "(foo > 1 and length(bar) = 1 ) or foo < 0 ";
        let predicate = convert_to_iceberg_predicate(sql).unwrap();

        let inner_predicate = Reference::new("foo").greater_than(Datum::long(1));
        let expected_predicate = Predicate::or(
            inner_predicate,
            Reference::new("foo").less_than(Datum::long(0)),
        );
        assert_eq!(predicate, expected_predicate);
    }

    #[test]
    fn test_predicate_conversion_with_complex_binary_expr_unsupported() {
        let sql = "(foo > 1 or length(bar) = 1 ) and foo < 0 ";
        let predicate = convert_to_iceberg_predicate(sql).unwrap();
        let expected_predicate = Reference::new("foo").less_than(Datum::long(0));
        assert_eq!(predicate, expected_predicate);
    }

    #[test]
    fn test_predicate_conversion_with_not_of_partial_and() {
        for sql in [
            "not (foo > 1 and length(bar) = 1)",
            "not ((foo > 1 and length(bar) = 1) or foo < 0)",
        ] {
            assert_eq!(convert_to_iceberg_predicate(sql), None, "sql: {sql}");
        }

        let predicate =
            convert_to_iceberg_predicate("not (foo > 1 and bar = 'test')").unwrap();
        let expected_predicate = !Predicate::and(
            Reference::new("foo").greater_than(Datum::long(1)),
            Reference::new("bar").equal_to(Datum::string("test")),
        );
        assert_eq!(predicate, expected_predicate);
    }

    #[test]
    fn test_predicate_conversion_with_float_literals() {
        let qux = || col("qux");
        // Every comparison with a number, a zero, NaN and NaN with the sign bit
        // set. They are named here, since a NaN literal displays without its sign.
        let mut filters = Vec::new();
        for (name, value) in [
            ("1.5", 1.5),
            ("0", 0.0),
            ("NaN", f64::NAN),
            ("-NaN", -f64::NAN),
        ] {
            for op in [
                Operator::Eq,
                Operator::NotEq,
                Operator::Lt,
                Operator::LtEq,
                Operator::Gt,
                Operator::GtEq,
            ] {
                let filter = binary_expr(qux(), op, lit(value));
                filters.push((format!("qux {op} {name}"), filter));
            }
        }
        filters.extend(
            [
                // -0.0 is the same zero, a REAL literal the same number, and a
                // literal on the left the same comparison.
                qux().eq(lit(-0.0)),
                qux().gt(lit(1.5f32)),
                lit(1.5).lt(qux()),
                qux().in_list(vec![lit(1.5), lit(0.0), lit(f64::NAN)], false),
                qux().in_list(vec![lit(1.5), lit(2.5)], true),
                qux().in_list(vec![lit(1.5), lit(f64::NAN)], true),
                qux().in_list(vec![lit(-0.0), lit(f64::NAN)], false),
                qux().in_list(vec![lit(-0.0)], true),
                // `NOT` negates an exact conversion only.
                !qux().eq(lit(1.5)),
                !qux().lt(lit(1.5)),
            ]
            .map(|filter| (filter.to_string(), filter)),
        );

        let converted = filters
            .into_iter()
            .map(|(name, filter)| {
                let predicate = convert_filters_to_predicate(&[filter])
                    .map_or("not pushed".to_string(), |p| p.to_string());
                format!("{name} => {predicate}")
            })
            .collect::<Vec<_>>()
            .join("\n");

        insta::assert_snapshot!(converted, @"
        qux = 1.5 => (qux = 1.5) AND (qux IS NOT NAN)
        qux != 1.5 => (qux != 1.5) OR (qux IS NAN)
        qux < 1.5 => (qux < 1.5) OR (qux IS NAN)
        qux <= 1.5 => (qux <= 1.5) OR (qux IS NAN)
        qux > 1.5 => (qux > 1.5) OR (qux IS NAN)
        qux >= 1.5 => (qux >= 1.5) OR (qux IS NAN)
        qux = 0 => ((qux >= -0) AND (qux <= 0)) AND (qux IS NOT NAN)
        qux != 0 => ((qux < -0) OR (qux > 0)) OR (qux IS NAN)
        qux < 0 => (qux < -0) OR (qux IS NAN)
        qux <= 0 => (qux <= 0) OR (qux IS NAN)
        qux > 0 => (qux > 0) OR (qux IS NAN)
        qux >= 0 => (qux >= -0) OR (qux IS NAN)
        qux = NaN => qux IS NAN
        qux != NaN => TRUE
        qux < NaN => TRUE
        qux <= NaN => TRUE
        qux > NaN => qux IS NAN
        qux >= NaN => qux IS NAN
        qux = -NaN => qux IS NAN
        qux != -NaN => TRUE
        qux < -NaN => qux IS NAN
        qux <= -NaN => qux IS NAN
        qux > -NaN => TRUE
        qux >= -NaN => TRUE
        qux = Float64(-0) => ((qux >= -0) AND (qux <= 0)) AND (qux IS NOT NAN)
        qux > Float32(1.5) => (qux > 1.5) OR (qux IS NAN)
        Float64(1.5) < qux => (qux > 1.5) OR (qux IS NAN)
        qux IN ([Float64(1.5), Float64(0), Float64(NaN)]) => ((qux IN (1.5)) OR ((qux >= -0) AND (qux <= 0))) OR (qux IS NAN)
        qux NOT IN ([Float64(1.5), Float64(2.5)]) => (qux NOT IN (1.5, 2.5)) OR (qux IS NAN)
        qux NOT IN ([Float64(1.5), Float64(NaN)]) => (qux NOT IN (1.5)) OR (qux IS NAN)
        qux IN ([Float64(-0), Float64(NaN)]) => ((qux >= -0) AND (qux <= 0)) OR (qux IS NAN)
        qux NOT IN ([Float64(-0)]) => ((qux < -0) OR (qux > 0)) OR (qux IS NAN)
        NOT qux = Float64(1.5) => NOT ((qux = 1.5) AND (qux IS NOT NAN))
        NOT qux < Float64(1.5) => not pushed
        ");
    }

    #[test]
    fn test_predicate_conversion_with_cast() {
        for sql in [
            "ts >= timestamp '2023-01-05T00:00:00'",
            "ts >= date '2023-01-05T11:00:00'",
            "cast(foo as varchar) < '5'",
            "not isnan(cast(bar as double))",
        ] {
            assert_eq!(convert_to_iceberg_predicate(sql), None, "sql: {sql}");
        }
    }

    #[test]
    fn test_scalar_value_to_datum_timestamp() {
        use datafusion::common::ScalarValue;

        // Test TimestampMicrosecond - maps directly to Datum::timestamp_micros
        let ts_micros = 1672876800000000i64; // 2023-01-05 00:00:00 UTC in microseconds
        let datum = super::scalar_value_to_datum(&ScalarValue::TimestampMicrosecond(
            Some(ts_micros),
            None,
        ));
        assert_eq!(datum, Some(Datum::timestamp_micros(ts_micros)));

        // Test TimestampNanosecond - maps to Datum::timestamp_nanos to preserve precision
        let ts_nanos = 1672876800000000500i64; // 2023-01-05 00:00:00.000000500 UTC in nanoseconds
        let datum = super::scalar_value_to_datum(&ScalarValue::TimestampNanosecond(
            Some(ts_nanos),
            None,
        ));
        assert_eq!(datum, Some(Datum::timestamp_nanos(ts_nanos)));

        let datum = super::scalar_value_to_datum(&ScalarValue::TimestampMicrosecond(
            Some(ts_micros),
            Some("+01:00".into()),
        ));
        assert_eq!(datum, Some(Datum::timestamptz_micros(ts_micros)));

        let datum = super::scalar_value_to_datum(&ScalarValue::TimestampNanosecond(
            Some(ts_nanos),
            Some("UTC".into()),
        ));
        assert_eq!(datum, Some(Datum::timestamptz_nanos(ts_nanos)));

        // Test None timestamp
        let datum =
            super::scalar_value_to_datum(&ScalarValue::TimestampMicrosecond(None, None));
        assert_eq!(datum, None);

        // Note: TimestampSecond and TimestampMillisecond are not supported because
        // DataFusion's type coercion converts them to TimestampMicrosecond or TimestampNanosecond
        // before they reach scalar_value_to_datum in SQL queries.
        //
        // These return None (not pushed down):
        let ts_seconds = 1672876800i64; // 2023-01-05 00:00:00 UTC in seconds
        let datum = super::scalar_value_to_datum(&ScalarValue::TimestampSecond(
            Some(ts_seconds),
            None,
        ));
        assert_eq!(datum, None);

        let ts_millis = 1672876800000i64; // 2023-01-05 00:00:00 UTC in milliseconds
        let datum = super::scalar_value_to_datum(&ScalarValue::TimestampMillisecond(
            Some(ts_millis),
            None,
        ));
        assert_eq!(datum, None);
    }

    /// An Iceberg decimal parsed from `value`, so the expected datums don't come
    /// from the conversion they test.
    fn decimal(value: &str, precision: u32, scale: u32) -> Datum {
        Datum::decimal_from_str(value)
            .unwrap()
            .to(&Type::decimal(precision, scale).unwrap())
            .unwrap()
    }

    #[test]
    fn test_scalar_value_to_datum_decimal() {
        use datafusion::common::ScalarValue;

        let cases = [
            (
                ScalarValue::Decimal128(Some(1234), 10, 2),
                Some(decimal("12.34", 10, 2)),
            ),
            (
                ScalarValue::Decimal128(Some(-1234), 10, 2),
                Some(decimal("-12.34", 10, 2)),
            ),
            // Trailing zeros and scale are kept: 1.20 is not 1.2 at scale 1.
            (
                ScalarValue::Decimal128(Some(120), 5, 2),
                Some(decimal("1.20", 5, 2)),
            ),
            (
                ScalarValue::Decimal128(Some(0), 1, 0),
                Some(decimal("0", 1, 0)),
            ),
            (
                ScalarValue::Decimal128(Some(5), 3, 3),
                Some(decimal("0.005", 3, 3)),
            ),
            (
                ScalarValue::Decimal128(Some(10_i128.pow(38) - 1), 38, 0),
                Some(decimal(&"9".repeat(38), 38, 0)),
            ),
            (
                ScalarValue::Decimal128(Some(1 - 10_i128.pow(38)), 38, 10),
                Some(decimal(
                    &format!("-{}.{}", "9".repeat(28), "9".repeat(10)),
                    38,
                    10,
                )),
            ),
            // More digits than the precision allows, which Arrow doesn't check.
            (ScalarValue::Decimal128(Some(1000), 3, 0), None),
            (ScalarValue::Decimal128(Some(10_i128.pow(38)), 38, 0), None),
            // iceberg-rust's decimal scale is unsigned.
            (ScalarValue::Decimal128(Some(12), 10, -2), None),
            // Iceberg's precision is at most 38, and iceberg-rust's at least 1.
            (ScalarValue::Decimal128(Some(1), 39, 0), None),
            (ScalarValue::Decimal128(Some(0), 0, 0), None),
            (ScalarValue::Decimal128(None, 10, 2), None),
        ];
        for (value, expected) in cases {
            assert_eq!(super::scalar_value_to_datum(&value), expected, "{value:?}");
        }
    }

    #[test]
    fn test_predicate_conversion_with_decimal() {
        use datafusion::common::ScalarValue;
        use datafusion::prelude::{col, lit};

        let price = || col("price");
        let value = |v| lit(ScalarValue::Decimal128(Some(v), 10, 2));
        let cases = [
            (
                price().gt(value(1234)),
                Reference::new("price").greater_than(decimal("12.34", 10, 2)),
            ),
            (
                value(-1234).lt_eq(price()),
                Reference::new("price")
                    .greater_than_or_equal_to(decimal("-12.34", 10, 2)),
            ),
            (
                price().in_list(vec![value(100), value(-5)], false),
                Reference::new("price")
                    .is_in([decimal("1.00", 10, 2), decimal("-0.05", 10, 2)]),
            ),
            (
                price().in_list(vec![value(100)], true),
                Reference::new("price").is_not_in([decimal("1.00", 10, 2)]),
            ),
        ];
        for (expr, expected) in cases {
            assert_eq!(
                convert_filters_to_predicate(std::slice::from_ref(&expr)),
                Some(expected),
                "{expr}"
            );
        }

        // An IN list with a value Iceberg can't hold isn't pushed down at all:
        // the other values alone would skip rows that match it.
        let expr = price().in_list(
            vec![value(100), lit(ScalarValue::Decimal128(Some(1000), 3, 0))],
            false,
        );
        assert_eq!(convert_filters_to_predicate(&[expr]), None);
    }

    #[test]
    fn test_scalar_value_to_datum_binary() {
        use datafusion::common::ScalarValue;

        let bytes = vec![1u8, 2u8, 3u8];
        let datum =
            super::scalar_value_to_datum(&ScalarValue::Binary(Some(bytes.clone())));
        assert_eq!(datum, Some(Datum::binary(bytes.clone())));

        let datum =
            super::scalar_value_to_datum(&ScalarValue::LargeBinary(Some(bytes.clone())));
        assert_eq!(datum, Some(Datum::binary(bytes)));

        let datum = super::scalar_value_to_datum(&ScalarValue::Binary(None));
        assert_eq!(datum, None);
    }

    #[test]
    fn test_predicate_conversion_with_binary() {
        let sql = "foo = 1 and bar = X'0102'";
        let predicate = convert_to_iceberg_predicate(sql).unwrap();
        // Binary literals are converted to Datum::binary
        // Note: SQL literal 1 is converted to Long by DataFusion
        let expected_predicate = Reference::new("foo")
            .equal_to(Datum::long(1))
            .and(Reference::new("bar").equal_to(Datum::binary(vec![1u8, 2u8])));
        assert_eq!(predicate, expected_predicate);
    }

    #[test]
    fn test_scalar_value_to_datum_boolean() {
        use datafusion::common::ScalarValue;

        // Test boolean true
        let datum = super::scalar_value_to_datum(&ScalarValue::Boolean(Some(true)));
        assert_eq!(datum, Some(Datum::bool(true)));

        // Test boolean false
        let datum = super::scalar_value_to_datum(&ScalarValue::Boolean(Some(false)));
        assert_eq!(datum, Some(Datum::bool(false)));

        // Test None boolean
        let datum = super::scalar_value_to_datum(&ScalarValue::Boolean(None));
        assert_eq!(datum, None);
    }

    #[test]
    fn test_predicate_conversion_with_like_starts_with() {
        let sql = "bar LIKE 'test%'";
        let predicate = convert_to_iceberg_predicate(sql).unwrap();
        assert_eq!(
            predicate,
            Reference::new("bar").starts_with(Datum::string("test"))
        );
    }

    #[test]
    fn test_predicate_conversion_with_not_like_starts_with() {
        let sql = "bar NOT LIKE 'test%'";
        let predicate = convert_to_iceberg_predicate(sql).unwrap();
        assert_eq!(
            predicate,
            Reference::new("bar").not_starts_with(Datum::string("test"))
        );
    }

    #[test]
    fn test_predicate_conversion_with_like_empty_prefix() {
        let sql = "bar LIKE '%'";
        let predicate = convert_to_iceberg_predicate(sql).unwrap();
        assert_eq!(
            predicate,
            Reference::new("bar").starts_with(Datum::string(""))
        );
    }

    #[test]
    fn test_predicate_conversion_with_like_complex_pattern() {
        // Patterns with wildcards in the middle cannot be pushed down
        let sql = "bar LIKE 'te%st'";
        let predicate = convert_to_iceberg_predicate(sql);
        assert_eq!(predicate, None);
    }

    #[test]
    fn test_predicate_conversion_with_like_underscore_wildcard() {
        // Patterns with underscore wildcard cannot be pushed down
        let sql = "bar LIKE 'test_'";
        let predicate = convert_to_iceberg_predicate(sql);
        assert_eq!(predicate, None);
    }

    #[test]
    fn test_predicate_conversion_with_like_no_wildcard() {
        // Patterns without trailing % cannot be pushed down as StartsWith
        let sql = "bar LIKE 'test'";
        let predicate = convert_to_iceberg_predicate(sql);
        assert_eq!(predicate, None);
    }

    #[test]
    fn test_predicate_conversion_with_ilike() {
        // Case-insensitive LIKE (ILIKE) is not supported
        let sql = "bar ILIKE 'test%'";
        let predicate = convert_to_iceberg_predicate(sql);
        assert_eq!(predicate, None);
    }

    #[test]
    fn test_predicate_conversion_with_like_escape_clause() {
        // An explicit ESCAPE clause is not supported
        let sql = "bar LIKE 'test%' ESCAPE '#'";
        let predicate = convert_to_iceberg_predicate(sql);
        assert_eq!(predicate, None);
    }

    #[test]
    fn test_predicate_conversion_with_like_and_other_conditions() {
        let sql = "bar LIKE 'test%' AND foo > 1";
        let predicate = convert_to_iceberg_predicate(sql).unwrap();
        let expected_predicate = Predicate::and(
            Reference::new("bar").starts_with(Datum::string("test")),
            Reference::new("foo").greater_than(Datum::long(1)),
        );
        assert_eq!(predicate, expected_predicate);
    }

    #[test]
    fn test_predicate_conversion_with_like_special_characters() {
        // Test LIKE with special characters in prefix
        let sql = "bar LIKE 'test-abc_123%'";
        let predicate = convert_to_iceberg_predicate(sql);
        // This should not be pushed down because it contains underscore
        assert_eq!(predicate, None);
    }

    #[test]
    fn test_predicate_conversion_with_like_unicode() {
        // Test LIKE with unicode characters in prefix
        let sql = "bar LIKE '测试%'";
        let predicate = convert_to_iceberg_predicate(sql).unwrap();
        assert_eq!(
            predicate,
            Reference::new("bar").starts_with(Datum::string("测试"))
        );
    }

    #[test]
    fn test_predicate_conversion_with_like_escaped_trailing_percent() {
        // 'a\%' matches only the literal string "a%", so it is not a prefix pattern
        let sql = r"bar LIKE 'a\%'";
        let predicate = convert_to_iceberg_predicate(sql);
        assert_eq!(predicate, None);
    }

    #[test]
    fn test_predicate_conversion_with_like_escaped_wildcards_in_prefix() {
        let sql = r"bar LIKE 'a\%b\_c%'";
        let predicate = convert_to_iceberg_predicate(sql).unwrap();
        assert_eq!(
            predicate,
            Reference::new("bar").starts_with(Datum::string("a%b_c"))
        );
    }

    #[test]
    fn test_predicate_conversion_with_like_escaped_backslash() {
        let sql = r"bar LIKE 'a\\%'";
        let predicate = convert_to_iceberg_predicate(sql).unwrap();
        assert_eq!(
            predicate,
            Reference::new("bar").starts_with(Datum::string(r"a\"))
        );
    }

    #[test]
    fn test_predicate_conversion_with_like_escaped_regular_character() {
        // An escaped character that isn't a wildcard matches itself
        let sql = r"bar LIKE 'a\b%'";
        let predicate = convert_to_iceberg_predicate(sql).unwrap();
        assert_eq!(
            predicate,
            Reference::new("bar").starts_with(Datum::string("ab"))
        );
    }

    #[test]
    fn test_predicate_conversion_with_not_like_escaped_prefix() {
        let sql = r"bar NOT LIKE 'a\%%'";
        let predicate = convert_to_iceberg_predicate(sql).unwrap();
        assert_eq!(
            predicate,
            Reference::new("bar").not_starts_with(Datum::string("a%"))
        );
    }

    #[test]
    fn test_predicate_conversion_with_isnan() {
        let predicate = convert_to_iceberg_predicate("isnan(qux)").unwrap();
        assert_eq!(predicate, Reference::new("qux").is_nan());
    }

    #[test]
    fn test_predicate_conversion_with_not_isnan() {
        let predicate = convert_to_iceberg_predicate("NOT isnan(qux)").unwrap();
        assert_eq!(predicate, !Reference::new("qux").is_nan());
    }

    #[test]
    fn test_predicate_conversion_with_isnan_and_other_condition() {
        let sql = "isnan(qux) AND foo > 1";
        let predicate = convert_to_iceberg_predicate(sql).unwrap();
        let expected_predicate = Predicate::and(
            Reference::new("qux").is_nan(),
            Reference::new("foo").greater_than(Datum::long(1)),
        );
        assert_eq!(predicate, expected_predicate);
    }

    #[test]
    fn test_predicate_conversion_with_isnan_negation() {
        // -x is NaN iff x is NaN
        let predicate = convert_to_iceberg_predicate("isnan(-qux)").unwrap();
        assert_eq!(predicate, Reference::new("qux").is_nan());

        let predicate = convert_to_iceberg_predicate("NOT isnan(-qux)").unwrap();
        assert_eq!(predicate, !Reference::new("qux").is_nan());
    }

    #[test]
    fn test_predicate_conversion_with_isnan_abs() {
        // abs(x) is NaN iff x is NaN
        let predicate = convert_to_iceberg_predicate("isnan(abs(qux))").unwrap();
        assert_eq!(predicate, Reference::new("qux").is_nan());
    }

    #[test]
    fn test_predicate_conversion_with_isnan_additive() {
        // x + c, c + x, x - c, c - x are NaN iff x is NaN (for finite c)
        for sql in [
            "isnan(qux + 1)",
            "isnan(1 + qux)",
            "isnan(qux - 1)",
            "isnan(1 - qux)",
            "isnan(qux + 1.5)",
        ] {
            let predicate = convert_to_iceberg_predicate(sql).unwrap();
            assert_eq!(predicate, Reference::new("qux").is_nan(), "sql: {sql}");
        }
    }

    #[test]
    fn test_predicate_conversion_with_isnan_multiplicative() {
        // x * c, c * x, x / c are NaN iff x is NaN (for finite non-zero c)
        for sql in ["isnan(qux * 2)", "isnan(2 * qux)", "isnan(qux / 2)"] {
            let predicate = convert_to_iceberg_predicate(sql).unwrap();
            assert_eq!(predicate, Reference::new("qux").is_nan(), "sql: {sql}");
        }
    }

    #[test]
    fn test_predicate_conversion_with_isnan_nested_expr() {
        // Nested NaN-preserving transformations resolve to the inner column
        let predicate =
            convert_to_iceberg_predicate("isnan(-(abs(qux) + 1) * 3)").unwrap();
        assert_eq!(predicate, Reference::new("qux").is_nan());
    }

    #[test]
    fn test_predicate_conversion_with_isnan_and_other_complex_condition() {
        let sql = "isnan(qux + 1) AND foo > 1";
        let predicate = convert_to_iceberg_predicate(sql).unwrap();
        let expected_predicate = Predicate::and(
            Reference::new("qux").is_nan(),
            Reference::new("foo").greater_than(Datum::long(1)),
        );
        assert_eq!(predicate, expected_predicate);
    }

    #[test]
    fn test_predicate_conversion_with_isnan_unsupported_arg() {
        // Multiplying/dividing by zero does not preserve NaN-ness: `x * 0` is NaN
        // when `x` is ±inf, so it cannot be pushed down.
        assert_eq!(convert_to_iceberg_predicate("isnan(qux * 0)"), None);
        assert_eq!(convert_to_iceberg_predicate("isnan(qux / 0)"), None);

        // `c / x` is not NaN-preserving (e.g. `0 / 0` is NaN while `0` is not).
        assert_eq!(convert_to_iceberg_predicate("isnan(1 / qux)"), None);

        // Expressions referencing more than one column cannot be reduced to a
        // single column reference.
        assert_eq!(convert_to_iceberg_predicate("isnan(qux + foo)"), None);

        // Unknown scalar functions are not pushed down.
        assert_eq!(convert_to_iceberg_predicate("isnan(sqrt(qux))"), None);
    }
}
