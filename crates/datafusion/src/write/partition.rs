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

//! What a partitioned write requires of its input: the table's columns in
//! table order, and the partition keys to distribute and sort it by.

use std::sync::Arc;

use datafusion::arrow::datatypes::Schema as ArrowSchema;
use datafusion::common::{ScalarValue, internal_datafusion_err, plan_err};
use datafusion::error::Result;
use datafusion::functions::core::get_field;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr::expressions::{Literal, col};
use iceberg::arrow::{schema_to_arrow_schema, strip_metadata_from_schema};
use iceberg::spec::{
    NestedFieldRef, PartitionSpec, Schema as IcebergSchema, Transform, Type,
};

use crate::functions::{call, transform_expr};
use crate::to_datafusion_error;

/// Checks that `input_schema` has `table_schema`'s columns, in table order, with
/// the same names and types, ignoring metadata. The writer computes partition
/// values from the columns by position.
///
/// At any nesting depth, a field may be non-nullable where the table's is
/// optional, as when inserting from a `NOT NULL` source, but not nullable where
/// the table's is required.
pub(crate) fn check_table_layout(
    table_schema: &IcebergSchema,
    input_schema: &ArrowSchema,
) -> Result<()> {
    let expected_arrow_schema =
        schema_to_arrow_schema(table_schema).map_err(to_datafusion_error)?;
    let input_schema_cleaned =
        strip_metadata_from_schema(input_schema).map_err(to_datafusion_error)?;
    let expected_schema_cleaned = strip_metadata_from_schema(&expected_arrow_schema)
        .map_err(to_datafusion_error)?;

    // Without metadata, `contains` is equality except for that nullability rule.
    if !expected_schema_cleaned.contains(&input_schema_cleaned) {
        return plan_err!(
            "Input schema is not compatible with Iceberg table schema.\n\
             Expected schema: {expected_schema_cleaned}\n\
             Input schema: {input_schema_cleaned}"
        );
    }
    Ok(())
}

/// One key per partition field of `spec` over `input_schema`, which holds
/// `table_schema`'s columns: the field's transform of its source column, for
/// example `iceberg_bucket(16, id@0)`. Rows with equal keys are in the same
/// partition. A void field is null in every row, so it has no key.
pub(crate) fn partition_keys(
    spec: &PartitionSpec,
    table_schema: &IcebergSchema,
    input_schema: &ArrowSchema,
) -> Result<Vec<Arc<dyn PhysicalExpr>>> {
    let mut keys = Vec::with_capacity(spec.fields().len());
    for field in spec.fields() {
        // Checked first, because a void field's source column may have been dropped.
        if field.transform == Transform::Void {
            continue;
        }
        let source = source_column(table_schema, field.source_id, input_schema)?;
        keys.push(transform_expr(&field.transform, source, input_schema)?);
    }
    Ok(keys)
}

/// The column of field `id`, read with `get_field` if it is nested in structs.
fn source_column(
    table_schema: &IcebergSchema,
    id: i32,
    input_schema: &ArrowSchema,
) -> Result<Arc<dyn PhysicalExpr>> {
    let path = path_to(table_schema.as_struct().fields(), id).ok_or_else(|| {
        internal_datafusion_err!("Partition source field {id} is not in the table schema")
    })?;
    let column = col(path[0], input_schema)?;
    if path.len() == 1 {
        return Ok(column);
    }
    let mut args = vec![column];
    for name in &path[1..] {
        args.push(Arc::new(Literal::new(ScalarValue::from(*name))));
    }
    call(get_field(), args, input_schema)
}

/// The names leading from `fields` to the field with `id`, through structs, the
/// only nested types Iceberg allows a partition source in.
fn path_to(fields: &[NestedFieldRef], id: i32) -> Option<Vec<&str>> {
    fields.iter().find_map(|field| {
        if field.id == id {
            return Some(vec![field.name.as_str()]);
        }
        let Type::Struct(nested) = field.field_type.as_ref() else {
            return None;
        };
        let mut path = path_to(nested.fields(), id)?;
        path.insert(0, field.name.as_str());
        Some(path)
    })
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use datafusion::arrow::array::{
        Array, ArrayRef, Date32Array, Int32Array, RecordBatch, StringArray, StructArray,
        TimestampMicrosecondArray,
    };
    use datafusion::arrow::buffer::NullBuffer;
    use datafusion::arrow::datatypes::{DataType, Field};
    use iceberg::arrow::PartitionValueCalculator;
    use iceberg::spec::{ListType, MapType, NestedField, PrimitiveType, StructType};

    use super::*;

    fn id_and_name() -> IcebergSchema {
        IcebergSchema::builder()
            .with_fields(vec![
                NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int))
                    .into(),
                NestedField::required(2, "name", Type::Primitive(PrimitiveType::String))
                    .into(),
            ])
            .build()
            .unwrap()
    }

    #[test]
    fn accepts_the_tables_columns_with_any_metadata() {
        let metadata = HashMap::from([("extra".to_string(), "metadata".to_string())]);
        let input = ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false).with_metadata(metadata.clone()),
            Field::new("name", DataType::Utf8, false).with_metadata(metadata),
        ]);

        check_table_layout(&id_and_name(), &input).unwrap();
    }

    #[test]
    fn rejects_reordered_columns() {
        let input = ArrowSchema::new(vec![
            Field::new("name", DataType::Utf8, false),
            Field::new("id", DataType::Int32, false),
        ]);

        let error = check_table_layout(&id_and_name(), &input).unwrap_err();

        insta::assert_snapshot!(error, @r#"
        Error during planning: Input schema is not compatible with Iceberg table schema.
        Expected schema: Field { "id": Int32 }, Field { "name": Utf8 }
        Input schema: Field { "name": Utf8 }, Field { "id": Int32 }
        "#);
    }

    /// A column `c` of each shape, whose innermost int is required or optional:
    /// the column itself, or a struct field, list element or map value in it.
    fn column_of(shape: &str, required: bool) -> IcebergSchema {
        let int = || Type::Primitive(PrimitiveType::Int);
        let column = match shape {
            "int" => NestedField::new(1, "c", int(), required),
            "struct" => NestedField::required(
                1,
                "c",
                Type::Struct(StructType::new(vec![
                    NestedField::new(2, "x", int(), required).into(),
                ])),
            ),
            "list" => NestedField::required(
                1,
                "c",
                Type::List(ListType::new(
                    NestedField::list_element(2, int(), required).into(),
                )),
            ),
            "map" => NestedField::required(
                1,
                "c",
                Type::Map(MapType::new(
                    NestedField::map_key_element(2, int()).into(),
                    NestedField::map_value_element(3, int(), required).into(),
                )),
            ),
            _ => unreachable!(),
        };
        IcebergSchema::builder()
            .with_fields(vec![column.into()])
            .build()
            .unwrap()
    }

    /// An input value fits an optional table field whether or not it can be
    /// null, at any depth, but a required one only if it can't.
    #[test]
    fn accepts_non_nullable_input_for_optional_columns_at_any_depth() {
        let mut outcomes = Vec::new();
        for shape in ["int", "struct", "list", "map"] {
            for (table, input) in
                [(false, false), (false, true), (true, true), (true, false)]
            {
                let input_schema =
                    schema_to_arrow_schema(&column_of(shape, input)).unwrap();
                let outcome =
                    match check_table_layout(&column_of(shape, table), &input_schema) {
                        Ok(()) => "ok".to_string(),
                        Err(error) => error.to_string(),
                    };
                let required = |required| if required { "required" } else { "optional" };
                outcomes.push(format!(
                    "{shape}: {} input into {} table: {outcome}",
                    required(input),
                    required(table)
                ));
            }
        }

        insta::assert_snapshot!(outcomes.join("\n"), @r#"
        int: optional input into optional table: ok
        int: required input into optional table: ok
        int: required input into required table: ok
        int: optional input into required table: Error during planning: Input schema is not compatible with Iceberg table schema.
        Expected schema: Field { "c": Int32 }
        Input schema: Field { "c": nullable Int32 }
        struct: optional input into optional table: ok
        struct: required input into optional table: ok
        struct: required input into required table: ok
        struct: optional input into required table: Error during planning: Input schema is not compatible with Iceberg table schema.
        Expected schema: Field { "c": Struct("x": non-null Int32) }
        Input schema: Field { "c": Struct("x": Int32) }
        list: optional input into optional table: ok
        list: required input into optional table: ok
        list: required input into required table: ok
        list: optional input into required table: Error during planning: Input schema is not compatible with Iceberg table schema.
        Expected schema: Field { "c": List(non-null Int32, field: 'element') }
        Input schema: Field { "c": List(Int32, field: 'element') }
        map: optional input into optional table: ok
        map: required input into optional table: ok
        map: required input into required table: ok
        map: optional input into required table: Error during planning: Input schema is not compatible with Iceberg table schema.
        Expected schema: Field { "c": Map("key_value": non-null Struct("key": non-null Int32, "value": non-null Int32), unsorted) }
        Input schema: Field { "c": Map("key_value": non-null Struct("key": non-null Int32, "value": Int32), unsorted) }
        "#);
    }

    /// A v1 table keeps a dropped partition field as a void one, and the field's
    /// source column can then be dropped too.
    #[test]
    fn a_void_field_needs_no_source_column() {
        let id = NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int));
        let table_schema = IcebergSchema::builder()
            .with_fields(vec![id.into()])
            .build()
            .unwrap();
        let spec = PartitionSpec::builder(Arc::new(id_and_name()))
            .add_partition_field("name", "name_null", Transform::Void)
            .unwrap()
            .add_partition_field("id", "id", Transform::Identity)
            .unwrap()
            .build()
            .unwrap();
        let input_schema = schema_to_arrow_schema(&table_schema).unwrap();

        let keys = partition_keys(&spec, &table_schema, &input_schema).unwrap();

        assert_eq!(keys, [col("id", &input_schema).unwrap()]);
    }

    /// The keys of every transform hold the values the writer computes with
    /// iceberg-rust's `PartitionValueCalculator`, also for a source nested in a
    /// struct that is null in one row.
    #[test]
    fn keys_hold_the_partition_values_iceberg_computes() {
        let geo = StructType::new(vec![
            NestedField::optional(10, "zone", Type::Primitive(PrimitiveType::String))
                .into(),
        ]);
        let address = StructType::new(vec![
            NestedField::optional(5, "city", Type::Primitive(PrimitiveType::String))
                .into(),
            NestedField::optional(9, "geo", Type::Struct(geo)).into(),
        ]);
        let schema = IcebergSchema::builder()
            .with_fields(vec![
                NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int))
                    .into(),
                NestedField::optional(2, "name", Type::Primitive(PrimitiveType::String))
                    .into(),
                NestedField::required(3, "ts", Type::Primitive(PrimitiveType::Timestamp))
                    .into(),
                NestedField::required(4, "d", Type::Primitive(PrimitiveType::Date))
                    .into(),
                NestedField::optional(6, "address", Type::Struct(address)).into(),
                // Iceberg allows one time transform per source column.
                NestedField::required(
                    7,
                    "day_ts",
                    Type::Primitive(PrimitiveType::Timestamp),
                )
                .into(),
                NestedField::required(
                    8,
                    "hour_ts",
                    Type::Primitive(PrimitiveType::Timestamptz),
                )
                .into(),
            ])
            .build()
            .unwrap();
        let spec = PartitionSpec::builder(Arc::new(schema.clone()))
            .add_partition_field("id", "id", Transform::Identity)
            .unwrap()
            .add_partition_field("name", "name_bucket", Transform::Bucket(16))
            .unwrap()
            .add_partition_field("name", "name_trunc", Transform::Truncate(3))
            .unwrap()
            .add_partition_field("d", "d_year", Transform::Year)
            .unwrap()
            .add_partition_field("ts", "ts_month", Transform::Month)
            .unwrap()
            .add_partition_field("day_ts", "day", Transform::Day)
            .unwrap()
            .add_partition_field("hour_ts", "hour", Transform::Hour)
            .unwrap()
            .add_partition_field("id", "id_void", Transform::Void)
            .unwrap()
            .add_partition_field("address.city", "city", Transform::Identity)
            .unwrap()
            .add_partition_field("address.geo.zone", "zone", Transform::Identity)
            .unwrap()
            .build()
            .unwrap();
        let arrow_schema = Arc::new(schema_to_arrow_schema(&schema).unwrap());

        let keys = partition_keys(&spec, &schema, &arrow_schema).unwrap();
        let display: Vec<String> = keys.iter().map(|key| key.to_string()).collect();
        insta::assert_snapshot!(display.join("\n"), @"
        id@0
        iceberg_bucket(16, name@1)
        iceberg_truncate(3, name@1)
        iceberg_year(d@3)
        iceberg_month(ts@2)
        iceberg_day(day_ts@5)
        iceberg_hour(hour_ts@6)
        get_field(address@4, city)
        get_field(address@4, geo, zone)
        ");

        // 2017-11-16 22:31:08 and a day earlier in every time column; the second
        // row's address is null, with a city and a zone left underneath.
        let DataType::Struct(address_fields) = arrow_schema.field(4).data_type() else {
            unreachable!()
        };
        let DataType::Struct(geo_fields) = address_fields[1].data_type() else {
            unreachable!()
        };
        let geos = StructArray::try_new(
            geo_fields.clone(),
            vec![Arc::new(StringArray::from(vec![Some("CET"), Some("CET")]))],
            None,
        )
        .unwrap();
        let addresses = StructArray::try_new(
            address_fields.clone(),
            vec![
                Arc::new(StringArray::from(vec![Some("Paris"), Some("Oslo")])),
                Arc::new(geos),
            ],
            Some(NullBuffer::from(vec![true, false])),
        )
        .unwrap();
        let timestamps = TimestampMicrosecondArray::from(vec![
            1_510_871_468_000_000,
            1_510_785_068_000_000,
        ]);
        let batch = RecordBatch::try_new(
            Arc::clone(&arrow_schema),
            vec![
                Arc::new(Int32Array::from(vec![1, 2])),
                Arc::new(StringArray::from(vec![Some("iceberg"), None])),
                Arc::new(timestamps.clone()),
                Arc::new(Date32Array::from(vec![17486, 17485])),
                Arc::new(addresses) as ArrayRef,
                Arc::new(timestamps.clone()),
                Arc::new(timestamps.with_timezone("+00:00")),
            ],
        )
        .unwrap();

        let ours: Vec<ArrayRef> = keys
            .iter()
            .map(|key| key.evaluate(&batch).unwrap().into_array(2).unwrap())
            .collect();
        let theirs = PartitionValueCalculator::try_new(&spec, &schema)
            .unwrap()
            .calculate(&batch)
            .unwrap();
        let theirs = theirs.as_any().downcast_ref::<StructArray>().unwrap();
        // The keys leave out the void field, `id_void`, the eighth.
        let mut expected = theirs.columns().to_vec();
        assert_eq!(expected.remove(7).null_count(), 2);
        assert_eq!(ours, expected);
    }
}
