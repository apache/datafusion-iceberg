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

//! `INSERT INTO` through a catalog-backed provider: plain, nested and
//! partitioned tables, and the plans that write them.

use std::collections::HashSet;
use std::error::Error;
use std::sync::Arc;

use datafusion::arrow::array::{
    Array, ArrayRef, Int32Array, RecordBatch, StringArray, UInt64Array,
};
use datafusion::arrow::datatypes::{DataType, Field, Schema as ArrowSchema};
use datafusion::arrow::util::pretty::pretty_format_batches;
use datafusion::datasource::{MemTable, TableProvider};
use datafusion::error::DataFusionError;
use datafusion::execution::context::{SessionConfig, SessionContext};
use datafusion::logical_expr::dml::InsertOp;
use datafusion::physical_plan::empty::EmptyExec;
use datafusion::physical_plan::execution_plan::replace_children_if_necessary;
use datafusion::physical_plan::{collect, displayable};
use futures::TryStreamExt;
use iceberg::TableIdent;
use iceberg::spec::{
    Literal, NestedField, PrimitiveLiteral, PrimitiveType, Schema, Struct, StructType,
    Transform, Type,
};
use iceberg_datafusion::write::IcebergWriteExec;
use iceberg_datafusion::{IcebergCatalogProvider, IcebergTableProvider};
use iceberg_datafusion_test_tools::{
    FixtureCatalog, IcebergTestHarness, TableBuilder, display_schema,
};

#[tokio::test]
async fn test_insert_into() -> Result<(), Box<dyn Error>> {
    let fixtures = FixtureCatalog::try_new().await?;
    fixtures
        .table(
            TableIdent::from_strs(["test_insert_into", "my_table"])?,
            Schema::builder()
                .with_fields(vec![
                    NestedField::required(1, "foo1", Type::Primitive(PrimitiveType::Int))
                        .into(),
                    NestedField::required(
                        2,
                        "foo2",
                        Type::Primitive(PrimitiveType::String),
                    )
                    .into(),
                ])
                .build()?,
        )
        .create()
        .await?;
    let ctx = SessionContext::new();
    ctx.register_catalog(
        "catalog",
        Arc::new(
            IcebergCatalogProvider::catalog_builder(fixtures.catalog())
                .build()
                .await?,
        ),
    );

    // Verify table schema
    let provider = ctx.catalog("catalog").unwrap();
    let schema = provider.schema("test_insert_into").unwrap();
    let table = schema.table("my_table").await.unwrap().unwrap();
    let table_schema = table.schema();

    let expected = [("foo1", &DataType::Int32), ("foo2", &DataType::Utf8)];
    for (field, exp) in table_schema.fields().iter().zip(expected.iter()) {
        assert_eq!(field.name(), exp.0);
        assert_eq!(field.data_type(), exp.1);
        assert!(!field.is_nullable())
    }

    // Insert data into the table
    let df = ctx
        .sql("INSERT INTO catalog.test_insert_into.my_table VALUES (1, 'alan'), (2, 'turing')")
        .await
        .unwrap();

    // Verify the insert operation result
    let batches = df.collect().await.unwrap();
    assert_eq!(batches.len(), 1);
    let batch = &batches[0];
    assert!(
        batch.num_rows() == 1 && batch.num_columns() == 1,
        "Results should only have one row and one column that has the number of rows inserted"
    );
    // Verify the number of rows inserted
    let rows_inserted = batch
        .column(0)
        .as_any()
        .downcast_ref::<UInt64Array>()
        .unwrap();
    assert_eq!(rows_inserted.value(0), 2);

    // Query the table to verify the inserted data
    let df = ctx
        .sql("SELECT * FROM catalog.test_insert_into.my_table ORDER BY foo1")
        .await
        .unwrap();

    let batches = df.collect().await.unwrap();

    // Verify the data
    insta::assert_snapshot!(display_schema(&batches[0].schema()), @r#"
    Field { "foo1": Int32, metadata: {"PARQUET:field_id": "1"} }
    Field { "foo2": Utf8, metadata: {"PARQUET:field_id": "2"} }
    "#);
    insta::assert_snapshot!(pretty_format_batches(&batches)?.to_string(), @r"
    +------+--------+
    | foo1 | foo2   |
    +------+--------+
    | 1    | alan   |
    | 2    | turing |
    +------+--------+
    ");

    Ok(())
}

fn get_nested_struct_type() -> StructType {
    // Create a nested struct type with:
    // - address: STRUCT<street: STRING, city: STRING, zip: INT>
    // - contact: STRUCT<email: STRING, phone: STRING>
    StructType::new(vec![
        NestedField::optional(
            10,
            "address",
            Type::Struct(StructType::new(vec![
                NestedField::optional(
                    11,
                    "street",
                    Type::Primitive(PrimitiveType::String),
                )
                .into(),
                NestedField::optional(12, "city", Type::Primitive(PrimitiveType::String))
                    .into(),
                NestedField::optional(13, "zip", Type::Primitive(PrimitiveType::Int))
                    .into(),
            ])),
        )
        .into(),
        NestedField::optional(
            20,
            "contact",
            Type::Struct(StructType::new(vec![
                NestedField::optional(
                    21,
                    "email",
                    Type::Primitive(PrimitiveType::String),
                )
                .into(),
                NestedField::optional(
                    22,
                    "phone",
                    Type::Primitive(PrimitiveType::String),
                )
                .into(),
            ])),
        )
        .into(),
    ])
}

#[tokio::test]
async fn test_insert_into_nested() -> Result<(), Box<dyn Error>> {
    let fixtures = FixtureCatalog::try_new().await?;

    // Create a schema with nested fields
    let schema = Schema::builder()
        .with_fields(vec![
            NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int)).into(),
            NestedField::required(2, "name", Type::Primitive(PrimitiveType::String))
                .into(),
            NestedField::optional(3, "profile", Type::Struct(get_nested_struct_type()))
                .into(),
        ])
        .build()?;

    // Create the table with the nested schema
    fixtures
        .table(
            TableIdent::from_strs(["test_insert_nested", "nested_table"])?,
            schema,
        )
        .create()
        .await?;
    let ctx = SessionContext::new();
    ctx.register_catalog(
        "catalog",
        Arc::new(
            IcebergCatalogProvider::catalog_builder(fixtures.catalog())
                .build()
                .await?,
        ),
    );

    // Verify table schema
    let provider = ctx.catalog("catalog").unwrap();
    let schema = provider.schema("test_insert_nested").unwrap();
    let table = schema.table("nested_table").await.unwrap().unwrap();
    let table_schema = table.schema();

    // Verify the schema has the expected structure
    assert_eq!(table_schema.fields().len(), 3);
    assert_eq!(table_schema.field(0).name(), "id");
    assert_eq!(table_schema.field(1).name(), "name");
    assert_eq!(table_schema.field(2).name(), "profile");
    assert!(matches!(
        table_schema.field(2).data_type(),
        DataType::Struct(_)
    ));

    // In DataFusion, we need to use named_struct to create struct values
    // Insert data with nested structs
    let insert_sql = r#"
    INSERT INTO catalog.test_insert_nested.nested_table
    SELECT
        1 as id,
        'Alice' as name,
        named_struct(
            'address', named_struct(
                'street', '123 Main St',
                'city', 'San Francisco',
                'zip', 94105
            ),
            'contact', named_struct(
                'email', 'alice@example.com',
                'phone', '555-1234'
            )
        ) as profile
    UNION ALL
    SELECT
        2 as id,
        'Bob' as name,
        named_struct(
            'address', named_struct(
                'street', '456 Market St',
                'city', 'San Jose',
                'zip', 95113
            ),
            'contact', named_struct(
                'email', 'bob@example.com',
                'phone', NULL
            )
        ) as profile
    "#;

    // Execute the insert
    let df = ctx.sql(insert_sql).await.unwrap();
    let batches = df.collect().await.unwrap();

    // Verify the insert operation result
    assert_eq!(batches.len(), 1);
    let batch = &batches[0];
    assert!(batch.num_rows() == 1 && batch.num_columns() == 1);

    // Verify the number of rows inserted
    let rows_inserted = batch
        .column(0)
        .as_any()
        .downcast_ref::<UInt64Array>()
        .unwrap();
    assert_eq!(rows_inserted.value(0), 2);

    // Query the table to verify the inserted data
    let df = ctx
        .sql("SELECT * FROM catalog.test_insert_nested.nested_table ORDER BY id")
        .await
        .unwrap();

    let batches = df.collect().await.unwrap();

    // Verify the data
    insta::assert_snapshot!(display_schema(&batches[0].schema()), @r#"
    Field { "id": Int32, metadata: {"PARQUET:field_id": "1"} }
    Field { "name": Utf8, metadata: {"PARQUET:field_id": "2"} }
    Field { "profile": nullable Struct("address": Struct("street": Utf8, metadata: {"PARQUET:field_id": "6"}, "city": Utf8, metadata: {"PARQUET:field_id": "7"}, "zip": Int32, metadata: {"PARQUET:field_id": "8"}), metadata: {"PARQUET:field_id": "4"}, "contact": Struct("email": Utf8, metadata: {"PARQUET:field_id": "9"}, "phone": Utf8, metadata: {"PARQUET:field_id": "10"}), metadata: {"PARQUET:field_id": "5"}), metadata: {"PARQUET:field_id": "3"} }
    "#);
    insta::assert_snapshot!(pretty_format_batches(&batches)?.to_string(), @r"
    +----+-------+-------------------------------------------------------------------------------------------------------------------------+
    | id | name  | profile                                                                                                                 |
    +----+-------+-------------------------------------------------------------------------------------------------------------------------+
    | 1  | Alice | {address: {street: 123 Main St, city: San Francisco, zip: 94105}, contact: {email: alice@example.com, phone: 555-1234}} |
    | 2  | Bob   | {address: {street: 456 Market St, city: San Jose, zip: 95113}, contact: {email: bob@example.com, phone: }}              |
    +----+-------+-------------------------------------------------------------------------------------------------------------------------+
    ");

    // Query with explicit field access to verify nested data
    let df = ctx
        .sql(
            r#"
            SELECT
                id,
                name,
                profile.address.street,
                profile.address.city,
                profile.address.zip,
                profile.contact.email,
                profile.contact.phone
            FROM catalog.test_insert_nested.nested_table
            ORDER BY id
        "#,
        )
        .await
        .unwrap();

    let batches = df.collect().await.unwrap();

    // Verify the flattened data
    insta::assert_snapshot!(display_schema(&batches[0].schema()), @r#"
    Field { "id": Int32, metadata: {"PARQUET:field_id": "1"} }
    Field { "name": Utf8, metadata: {"PARQUET:field_id": "2"} }
    Field { "catalog.test_insert_nested.nested_table.profile[address][street]": nullable Utf8, metadata: {"PARQUET:field_id": "6"} }
    Field { "catalog.test_insert_nested.nested_table.profile[address][city]": nullable Utf8, metadata: {"PARQUET:field_id": "7"} }
    Field { "catalog.test_insert_nested.nested_table.profile[address][zip]": nullable Int32, metadata: {"PARQUET:field_id": "8"} }
    Field { "catalog.test_insert_nested.nested_table.profile[contact][email]": nullable Utf8, metadata: {"PARQUET:field_id": "9"} }
    Field { "catalog.test_insert_nested.nested_table.profile[contact][phone]": nullable Utf8, metadata: {"PARQUET:field_id": "10"} }
    "#);
    insta::assert_snapshot!(pretty_format_batches(&batches)?.to_string(), @r"
    +----+-------+------------------------------------------------------------------+----------------------------------------------------------------+---------------------------------------------------------------+-----------------------------------------------------------------+-----------------------------------------------------------------+
    | id | name  | catalog.test_insert_nested.nested_table.profile[address][street] | catalog.test_insert_nested.nested_table.profile[address][city] | catalog.test_insert_nested.nested_table.profile[address][zip] | catalog.test_insert_nested.nested_table.profile[contact][email] | catalog.test_insert_nested.nested_table.profile[contact][phone] |
    +----+-------+------------------------------------------------------------------+----------------------------------------------------------------+---------------------------------------------------------------+-----------------------------------------------------------------+-----------------------------------------------------------------+
    | 1  | Alice | 123 Main St                                                      | San Francisco                                                  | 94105                                                         | alice@example.com                                               | 555-1234                                                        |
    | 2  | Bob   | 456 Market St                                                    | San Jose                                                       | 95113                                                         | bob@example.com                                                 |                                                                 |
    +----+-------+------------------------------------------------------------------+----------------------------------------------------------------+---------------------------------------------------------------+-----------------------------------------------------------------+-----------------------------------------------------------------+
    ");

    Ok(())
}

#[tokio::test]
async fn test_insert_into_partitioned() -> Result<(), Box<dyn Error>> {
    let fixtures = FixtureCatalog::try_new().await?;

    // Create a schema with string and nullable float/double partition columns
    let schema = Schema::builder()
        .with_fields(vec![
            NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int)).into(),
            NestedField::required(2, "category", Type::Primitive(PrimitiveType::String))
                .into(),
            NestedField::required(3, "value", Type::Primitive(PrimitiveType::String))
                .into(),
            NestedField::optional(
                4,
                "float_partition",
                Type::Primitive(PrimitiveType::Float),
            )
            .into(),
            NestedField::optional(
                5,
                "double_partition",
                Type::Primitive(PrimitiveType::Double),
            )
            .into(),
        ])
        .build()?;

    // Identity-partition on category and both floating-point values
    let table_ident =
        TableIdent::from_strs(["test_partitioned_write", "partitioned_table"])?;
    fixtures
        .table(table_ident.clone(), schema)
        .partition_by("category", Transform::Identity)
        .partition_by("float_partition", Transform::Identity)
        .partition_by("double_partition", Transform::Identity)
        .create()
        .await?;

    // One task must return all five partition files in the same Avro payload.
    let ctx =
        SessionContext::new_with_config(SessionConfig::new().with_target_partitions(1));
    ctx.register_catalog(
        "catalog",
        Arc::new(
            IcebergCatalogProvider::catalog_builder(fixtures.catalog())
                .build()
                .await?,
        ),
    );

    // Insert data with multiple partition values in a single batch
    let df = ctx
        .sql(
            r#"
            INSERT INTO catalog.test_partitioned_write.partitioned_table
            VALUES
                (1, 'electronics', 'laptop', CAST(123.456 AS REAL), CAST(123.456 AS DOUBLE)),
                (2, 'electronics', 'phone', CAST(123.456 AS REAL), CAST(123.456 AS DOUBLE)),
                (3, 'books', 'novel', CAST('NaN' AS REAL), CAST('NaN' AS DOUBLE)),
                (4, 'books', 'textbook', CAST('Infinity' AS REAL), CAST('Infinity' AS DOUBLE)),
                (5, 'clothing', 'shirt', CAST('-Infinity' AS REAL), CAST('-Infinity' AS DOUBLE)),
                (6, 'clothing', 'coat', CAST(NULL AS REAL), CAST(NULL AS DOUBLE))
            "#,
        )
        .await
        .unwrap();

    let batches = df.collect().await.unwrap();
    assert_eq!(batches.len(), 1);
    let batch = &batches[0];
    let rows_inserted = batch
        .column(0)
        .as_any()
        .downcast_ref::<UInt64Array>()
        .unwrap();
    assert_eq!(rows_inserted.value(0), 6);

    // Read all rows without a filter, including NaN, infinities, and null.
    let df = ctx
        .sql("SELECT * FROM catalog.test_partitioned_write.partitioned_table ORDER BY id")
        .await
        .unwrap();

    let batches = df.collect().await.unwrap();

    // Verify the data
    insta::assert_snapshot!(display_schema(&batches[0].schema()), @r#"
    Field { "id": Int32, metadata: {"PARQUET:field_id": "1"} }
    Field { "category": Utf8, metadata: {"PARQUET:field_id": "2"} }
    Field { "value": Utf8, metadata: {"PARQUET:field_id": "3"} }
    Field { "float_partition": nullable Float32, metadata: {"PARQUET:field_id": "4"} }
    Field { "double_partition": nullable Float64, metadata: {"PARQUET:field_id": "5"} }
    "#);
    insta::assert_snapshot!(pretty_format_batches(&batches)?.to_string(), @r"
    +----+-------------+----------+-----------------+------------------+
    | id | category    | value    | float_partition | double_partition |
    +----+-------------+----------+-----------------+------------------+
    | 1  | electronics | laptop   | 123.456         | 123.456          |
    | 2  | electronics | phone    | 123.456         | 123.456          |
    | 3  | books       | novel    | NaN             | NaN              |
    | 4  | books       | textbook | inf             | inf              |
    | 5  | clothing    | shirt    | -inf            | -inf             |
    | 6  | clothing    | coat     |                 |                  |
    +----+-------------+----------+-----------------+------------------+
    ");

    // Verify the committed files, rows, and partition values.
    let table = fixtures.catalog().load_table(&table_ident).await?;

    let snapshot = table.metadata().current_snapshot().unwrap();
    let manifest_list = table.manifest_list_reader(snapshot).load().await?;
    let mut file_count = 0;
    let mut row_count = 0;
    let mut partitions = HashSet::new();
    for entry in manifest_list.entries() {
        let manifest = table.manifest_reader().read(entry).await?;
        for entry in manifest.entries() {
            file_count += 1;
            row_count += entry.data_file().record_count();
            partitions.insert(entry.data_file().partition().clone());
        }
    }
    assert_eq!(file_count, 5);
    assert_eq!(row_count, 6);
    let partition = |category: &str, float: Option<f32>, double: Option<f64>| {
        Struct::from_iter([
            Some(Literal::string(category)),
            float.map(Literal::float),
            double.map(Literal::double),
        ])
    };
    assert_eq!(
        partitions,
        HashSet::from([
            partition("electronics", Some(123.456), Some(123.456)),
            partition("books", Some(f32::NAN), Some(f64::NAN)),
            partition("books", Some(f32::INFINITY), Some(f64::INFINITY)),
            partition("clothing", Some(f32::NEG_INFINITY), Some(f64::NEG_INFINITY)),
            partition("clothing", None, None),
        ])
    );

    let table_location = table.metadata().location();
    let file_io = table.file_io();

    // List files under each expected partition path
    let electronics_path = format!("{table_location}/data/category=electronics");
    let books_path = format!("{table_location}/data/category=books");
    let clothing_path = format!("{table_location}/data/category=clothing");

    // Verify partition directories exist and contain data files
    assert!(
        file_io.exists(&electronics_path).await?,
        "Expected partition directory: {electronics_path}"
    );
    assert!(
        file_io.exists(&books_path).await?,
        "Expected partition directory: {books_path}"
    );
    assert!(
        file_io.exists(&clothing_path).await?,
        "Expected partition directory: {clothing_path}"
    );

    Ok(())
}

#[tokio::test]
async fn rejects_non_append_inserts() -> Result<(), Box<dyn Error>> {
    let fixtures = FixtureCatalog::try_new().await?;
    let ident = TableIdent::from_strs(["sales", "orders"])?;
    let schema = Schema::builder()
        .with_fields([NestedField::required(
            1,
            "id",
            Type::Primitive(PrimitiveType::Int),
        )
        .into()])
        .build()?;
    fixtures.table(ident.clone(), schema).create().await?;
    let provider = IcebergTableProvider::from_catalog(fixtures.catalog(), ident).await?;
    let ctx = SessionContext::new();
    for op in [InsertOp::Overwrite, InsertOp::Replace] {
        let input = Arc::new(EmptyExec::new(provider.schema()));
        let error = provider
            .insert_into(&ctx.state(), input, op)
            .await
            .unwrap_err();
        assert!(
            matches!(error, DataFusionError::NotImplemented(ref message)
            if message == &format!("IcebergTableProvider supports only append inserts, got {op}")),
            "{error}"
        );
    }
    Ok(())
}

/// The rows the insert tests write, in a single input partition.
const ROWS: &str = "VALUES (1, 1), (2, 2), (3, 1), (4, 2)";

const INT: Type = Type::Primitive(PrimitiveType::Int);
const DATE: Type = Type::Primitive(PrimitiveType::Date);

/// A harness over table `t` with required int columns `id` and `cat`.
async fn insert_harness(
    fixtures: &FixtureCatalog,
    partition_fields: impl IntoIterator<Item = (&'static str, Transform)>,
    properties: &[(&str, &str)],
) -> Result<IcebergTestHarness, Box<dyn Error>> {
    harness_with_columns(
        fixtures,
        [("id", INT), ("cat", INT)],
        partition_fields,
        properties,
    )
    .await
}

/// A harness over table `t` with the given required columns.
async fn harness_with_columns(
    fixtures: &FixtureCatalog,
    columns: impl IntoIterator<Item = (&'static str, Type)>,
    partition_fields: impl IntoIterator<Item = (&'static str, Transform)>,
    properties: &[(&str, &str)],
) -> Result<IcebergTestHarness, Box<dyn Error>> {
    let fields = (1..)
        .zip(columns)
        .map(|(id, (name, data_type))| NestedField::required(id, name, data_type).into());
    let mut table = fixtures.table(
        TableIdent::from_strs(["default", "t"])?,
        Schema::builder().with_fields(fields).build()?,
    );
    for (source, transform) in partition_fields {
        table = table.partition_by(source, transform);
    }
    for &(key, value) in properties {
        table = table.property(key, value);
    }
    create_in_harness(fixtures, table).await
}

/// Creates `table` in `fixtures` and returns a harness over its catalog.
async fn create_in_harness(
    fixtures: &FixtureCatalog,
    table: TableBuilder,
) -> Result<IcebergTestHarness, Box<dyn Error>> {
    table.create().await?;
    Ok(IcebergTestHarness::builder()
        .with_catalog(
            "iceberg",
            Arc::new(
                IcebergCatalogProvider::catalog_builder(fixtures.catalog())
                    .build()
                    .await?,
            ),
        )
        .build()
        .await?)
}

/// Run an insert and read the committed rows back in id order.
async fn insert(
    transform: Option<Transform>,
    fanout: bool,
    source: &str,
) -> Result<(String, String), Box<dyn Error>> {
    let fixtures = FixtureCatalog::try_new().await?;
    let harness = insert_harness(
        &fixtures,
        transform.map(|transform| ("cat", transform)),
        &[("write.datafusion.fanout.enabled", &fanout.to_string())],
    )
    .await?;
    let (plan, _) = harness
        .query(&format!("INSERT INTO iceberg.default.t {source}"))
        .await?;
    let (_, rows) = harness
        .query("SELECT * FROM iceberg.default.t ORDER BY id")
        .await?;
    Ok((plan, rows))
}

/// The clustered writer needs its input sorted by partition, so `IcebergWriteExec`
/// requires that order and the optimizer adds the sort.
#[tokio::test]
async fn sorts_partitioned_writes_by_partition_without_fanout()
-> Result<(), Box<dyn Error>> {
    let (plan, rows) = insert(Some(Transform::Identity), false, ROWS).await?;

    insta::assert_snapshot!(plan, @r#"
    DataSinkExec: sink=IcebergCommitSink(table=default.t, schema=[1: id: required int, 2: cat: required int])
      IcebergWriteExec: table=default.t, result_schema=Schema { fields: [Field { name: "data_files", data_type: LargeBinary }], metadata: {} }
        ProjectionExec: expr=[column1@0 as id, column2@1 as cat]
          SortExec: expr=[column2@1 ASC NULLS LAST], preserve_partitioning=[false]
            DataSourceExec: partitions=1, partition_sizes=[1]
    "#);
    insta::assert_snapshot!(rows, @r"
    +----+-----+
    | id | cat |
    +----+-----+
    | 1  | 1   |
    | 2  | 2   |
    | 3  | 1   |
    | 4  | 2   |
    +----+-----+
    ");

    Ok(())
}

/// Each input partition is written by its own task, so the sort keeps the
/// partitions apart rather than merging them, and the write stays parallel.
#[tokio::test]
async fn sorts_each_input_partition_without_fanout() -> Result<(), Box<dyn Error>> {
    let (plan, rows) = insert(
        Some(Transform::Identity),
        false,
        "VALUES (1, 1), (2, 2) UNION ALL VALUES (3, 1), (4, 2)",
    )
    .await?;

    insta::assert_snapshot!(plan, @r#"
    DataSinkExec: sink=IcebergCommitSink(table=default.t, schema=[1: id: required int, 2: cat: required int])
      CoalescePartitionsExec
        IcebergWriteExec: table=default.t, result_schema=Schema { fields: [Field { name: "data_files", data_type: LargeBinary }], metadata: {} }
          ProjectionExec: expr=[column1@0 as id, column2@1 as cat]
            UnionExec
              SortExec: expr=[column2@1 ASC NULLS LAST], preserve_partitioning=[false]
                DataSourceExec: partitions=1, partition_sizes=[1]
              SortExec: expr=[column2@1 ASC NULLS LAST], preserve_partitioning=[false]
                DataSourceExec: partitions=1, partition_sizes=[1]
    "#);
    insta::assert_snapshot!(rows, @r"
    +----+-----+
    | id | cat |
    +----+-----+
    | 1  | 1   |
    | 2  | 2   |
    | 3  | 1   |
    | 4  | 2   |
    +----+-----+
    ");

    Ok(())
}

/// The partition value and row count of each data file of table `t`, which is
/// partitioned by one integer field.
async fn files_by_int_partition(
    fixtures: &FixtureCatalog,
) -> Result<Vec<(Option<i32>, u64)>, Box<dyn Error>> {
    let table = fixtures
        .catalog()
        .load_table(&TableIdent::from_strs(["default", "t"])?)
        .await?;
    let mut files: Vec<_> = table
        .scan()
        .build()?
        .plan_files()
        .await?
        .map_ok(|task| {
            let key = match task.partition().unwrap().fields() {
                [Some(Literal::Primitive(PrimitiveLiteral::Int(key)))] => Some(*key),
                [None] => None,
                _ => panic!("expected one integer partition key"),
            };
            (key, task.record_count().unwrap())
        })
        .try_collect()
        .await?;
    files.sort_unstable();
    Ok(files)
}

/// Each input task supplies a row for both truncated keys. Hash distribution
/// lets one writer collect the two rows for each key into one data file.
#[tokio::test]
async fn hash_distributes_writes_by_transformed_partition() -> Result<(), Box<dyn Error>>
{
    let fixtures = FixtureCatalog::try_new().await?;
    let harness = insert_harness(
        &fixtures,
        [("cat", Transform::Truncate(10))],
        &[
            ("write.distribution-mode", "hash"),
            ("write.datafusion.fanout.enabled", "false"),
        ],
    )
    .await?;

    let (plan, _) = harness
        .query("INSERT INTO iceberg.default.t VALUES (1, 11), (2, 21) UNION ALL VALUES (3, 19), (4, 29)")
        .await?;

    assert_eq!(
        files_by_int_partition(&fixtures).await?,
        [(Some(10), 2), (Some(20), 2)]
    );
    insta::assert_snapshot!(plan, @r#"
    DataSinkExec: sink=IcebergCommitSink(table=default.t, schema=[1: id: required int, 2: cat: required int])
      CoalescePartitionsExec
        IcebergWriteExec: table=default.t, result_schema=Schema { fields: [Field { name: "data_files", data_type: LargeBinary }], metadata: {} }
          SortExec: expr=[iceberg_truncate(10, cat@1) ASC NULLS LAST], preserve_partitioning=[true]
            RepartitionExec: partitioning=Hash([iceberg_truncate(10, cat@1)], 16), input_partitions=2
              ProjectionExec: expr=[column1@0 as id, column2@1 as cat]
                UnionExec
                  DataSourceExec: partitions=1, partition_sizes=[1]
                  DataSourceExec: partitions=1, partition_sizes=[1]
    "#);
    Ok(())
}

/// Hash mode also lets the optimizer parallelize a single input that exceeds
/// the session batch size. The fanout writer accepts the resulting rows unsorted.
#[tokio::test]
async fn hash_distributes_a_single_input_with_fanout() -> Result<(), Box<dyn Error>> {
    let fixtures = FixtureCatalog::try_new().await?;
    let harness = insert_harness(
        &fixtures,
        [("cat", Transform::Identity)],
        &[("write.distribution-mode", "HASH")],
    )
    .await?;
    harness
        .query("SET datafusion.execution.batch_size = 2")
        .await?;
    // Isolate the writer's request from parallelism introduced by a projection.
    harness
        .query("SET datafusion.optimizer.enable_round_robin_repartition = false")
        .await?;
    let (plan, _) = harness
        .query(&format!("INSERT INTO iceberg.default.t {ROWS}"))
        .await?;
    insta::assert_snapshot!(plan, @r#"
    DataSinkExec: sink=IcebergCommitSink(table=default.t, schema=[1: id: required int, 2: cat: required int])
      CoalescePartitionsExec
        IcebergWriteExec: table=default.t, result_schema=Schema { fields: [Field { name: "data_files", data_type: LargeBinary }], metadata: {} }
          RepartitionExec: partitioning=Hash([cat@1], 16), input_partitions=1
            ProjectionExec: expr=[column1@0 as id, column2@1 as cat]
              DataSourceExec: partitions=1, partition_sizes=[1]
    "#);
    Ok(())
}

#[tokio::test]
async fn reuses_input_order_with_a_void_partition_field() -> Result<(), Box<dyn Error>> {
    let fixtures = FixtureCatalog::try_new().await?;
    let harness = insert_harness(
        &fixtures,
        [("cat", Transform::Identity), ("id", Transform::Void)],
        &[("write.datafusion.fanout.enabled", "false")],
    )
    .await?;
    let (plan, _) = harness
        .query(&format!(
            "INSERT INTO iceberg.default.t SELECT * FROM ({ROWS}) ORDER BY column2 DESC"
        ))
        .await?;
    insta::assert_snapshot!(plan, @r#"
    DataSinkExec: sink=IcebergCommitSink(table=default.t, schema=[1: id: required int, 2: cat: required int])
      IcebergWriteExec: table=default.t, result_schema=Schema { fields: [Field { name: "data_files", data_type: LargeBinary }], metadata: {} }
        ProjectionExec: expr=[column1@0 as id, column2@1 as cat]
          SortExec: expr=[column2@1 DESC], preserve_partitioning=[false]
            DataSourceExec: partitions=1, partition_sizes=[1]
    "#);
    Ok(())
}

/// The aggregate groups rows by the identity key of a mixed partition spec.
/// Its exchange also satisfies the writer. The local sort covers both fields.
#[tokio::test]
async fn reuses_aggregate_distribution_for_a_mixed_partition_spec()
-> Result<(), Box<dyn Error>> {
    let fixtures = FixtureCatalog::try_new().await?;
    let harness = insert_harness(
        &fixtures,
        [
            ("id", Transform::Identity),
            ("cat", Transform::Truncate(10)),
        ],
        &[
            ("write.distribution-mode", "hash"),
            ("write.datafusion.fanout.enabled", "false"),
        ],
    )
    .await?;
    let (plan, _) = harness
        .query(
            "INSERT INTO iceberg.default.t
                SELECT id, COALESCE(MIN(cat), 0::INT)
                FROM (VALUES (1::INT, 11::INT), (2::INT, 21::INT)
                      UNION ALL VALUES (1::INT, 19::INT), (2::INT, 29::INT)) AS t(id, cat)
                GROUP BY id",
        )
        .await?;
    insta::assert_snapshot!(plan, @r#"
    DataSinkExec: sink=IcebergCommitSink(table=default.t, schema=[1: id: required int, 2: cat: required int])
      CoalescePartitionsExec
        IcebergWriteExec: table=default.t, result_schema=Schema { fields: [Field { name: "data_files", data_type: LargeBinary }], metadata: {} }
          SortExec: expr=[id@0 ASC NULLS LAST, iceberg_truncate(10, cat@1) ASC NULLS LAST], preserve_partitioning=[true]
            ProjectionExec: expr=[id@0 as id, CASE WHEN min(t.cat)@1 IS NOT NULL THEN min(t.cat)@1 ELSE 0 END as cat]
              AggregateExec: mode=FinalPartitioned, gby=[id@0 as id], aggr=[min(t.cat)]
                RepartitionExec: partitioning=Hash([id@0], 16), input_partitions=2
                  AggregateExec: mode=Partial, gby=[id@0 as id], aggr=[min(t.cat)]
                    ProjectionExec: expr=[column1@0 as id, column2@1 as cat]
                      UnionExec
                        DataSourceExec: partitions=1, partition_sizes=[1]
                        DataSourceExec: partitions=1, partition_sizes=[1]
    "#);
    Ok(())
}

#[tokio::test]
async fn explicit_none_keeps_input_partitions() -> Result<(), Box<dyn Error>> {
    let fixtures = FixtureCatalog::try_new().await?;
    let harness = insert_harness(
        &fixtures,
        [("cat", Transform::Identity)],
        &[("write.distribution-mode", "None")],
    )
    .await?;
    let (plan, _) = harness
        .query("INSERT INTO iceberg.default.t VALUES (1, 1), (2, 2) UNION ALL VALUES (3, 1), (4, 2)")
        .await?;
    insta::assert_snapshot!(plan, @r#"
    DataSinkExec: sink=IcebergCommitSink(table=default.t, schema=[1: id: required int, 2: cat: required int])
      CoalescePartitionsExec
        IcebergWriteExec: table=default.t, result_schema=Schema { fields: [Field { name: "data_files", data_type: LargeBinary }], metadata: {} }
          ProjectionExec: expr=[column1@0 as id, column2@1 as cat]
            UnionExec
              DataSourceExec: partitions=1, partition_sizes=[1]
              DataSourceExec: partitions=1, partition_sizes=[1]
    "#);
    Ok(())
}

#[tokio::test]
async fn rejects_unknown_distribution_mode() -> Result<(), Box<dyn Error>> {
    let fixtures = FixtureCatalog::try_new().await?;
    let harness = insert_harness(
        &fixtures,
        [("cat", Transform::Identity)],
        &[("write.distribution-mode", "hsah")],
    )
    .await?;
    let error = harness
        .physical_plan("INSERT INTO iceberg.default.t VALUES (1, 1)")
        .await
        .unwrap_err();
    insta::assert_snapshot!(error, @"Error during planning: Invalid Iceberg write.distribution-mode 'hsah', expected 'none', 'hash', or 'range'");
    Ok(())
}

#[tokio::test]
async fn rejects_unknown_distribution_mode_on_unpartitioned_tables()
-> Result<(), Box<dyn Error>> {
    let fixtures = FixtureCatalog::try_new().await?;
    let harness =
        insert_harness(&fixtures, [], &[("write.distribution-mode", "hsah")]).await?;
    let error = harness
        .physical_plan("INSERT INTO iceberg.default.t VALUES (1, 1)")
        .await
        .unwrap_err();
    insta::assert_snapshot!(error, @"Error during planning: Invalid Iceberg write.distribution-mode 'hsah', expected 'none', 'hash', or 'range'");
    Ok(())
}

#[tokio::test]
async fn plans_range_distribution_like_hash() -> Result<(), Box<dyn Error>> {
    let fixtures = FixtureCatalog::try_new().await?;
    let harness = insert_harness(
        &fixtures,
        [("cat", Transform::Identity)],
        &[("write.distribution-mode", "range")],
    )
    .await?;
    let (plan, _) = harness
        .query("INSERT INTO iceberg.default.t VALUES (1, 1), (2, 2) UNION ALL VALUES (3, 1), (4, 2)")
        .await?;
    insta::assert_snapshot!(plan, @r#"
    DataSinkExec: sink=IcebergCommitSink(table=default.t, schema=[1: id: required int, 2: cat: required int])
      CoalescePartitionsExec
        IcebergWriteExec: table=default.t, result_schema=Schema { fields: [Field { name: "data_files", data_type: LargeBinary }], metadata: {} }
          RepartitionExec: partitioning=Hash([cat@1], 16), input_partitions=2
            ProjectionExec: expr=[column1@0 as id, column2@1 as cat]
              UnionExec
                DataSourceExec: partitions=1, partition_sizes=[1]
                DataSourceExec: partitions=1, partition_sizes=[1]
    "#);
    Ok(())
}

#[tokio::test]
async fn hash_mode_preserves_unpartitioned_inputs() -> Result<(), Box<dyn Error>> {
    let fixtures = FixtureCatalog::try_new().await?;
    let harness =
        insert_harness(&fixtures, [], &[("write.distribution-mode", "hash")]).await?;
    let (plan, _) = harness
        .query("INSERT INTO iceberg.default.t VALUES (1, 11) UNION ALL VALUES (2, 21)")
        .await?;
    insta::assert_snapshot!(plan, @r#"
    DataSinkExec: sink=IcebergCommitSink(table=default.t, schema=[1: id: required int, 2: cat: required int])
      CoalescePartitionsExec
        IcebergWriteExec: table=default.t, result_schema=Schema { fields: [Field { name: "data_files", data_type: LargeBinary }], metadata: {} }
          ProjectionExec: expr=[column1@0 as id, column2@1 as cat]
            UnionExec
              DataSourceExec: partitions=1, partition_sizes=[1]
              DataSourceExec: partitions=1, partition_sizes=[1]
    "#);
    Ok(())
}

/// The fanout writer accepts rows in any order, so no sort is required.
#[tokio::test]
async fn writes_partitioned_tables_unsorted_with_fanout() -> Result<(), Box<dyn Error>> {
    let (plan, rows) = insert(Some(Transform::Identity), true, ROWS).await?;

    insta::assert_snapshot!(plan, @r#"
    DataSinkExec: sink=IcebergCommitSink(table=default.t, schema=[1: id: required int, 2: cat: required int])
      IcebergWriteExec: table=default.t, result_schema=Schema { fields: [Field { name: "data_files", data_type: LargeBinary }], metadata: {} }
        ProjectionExec: expr=[column1@0 as id, column2@1 as cat]
          DataSourceExec: partitions=1, partition_sizes=[1]
    "#);
    insta::assert_snapshot!(rows, @r"
    +----+-----+
    | id | cat |
    +----+-----+
    | 1  | 1   |
    | 2  | 2   |
    | 3  | 1   |
    | 4  | 2   |
    +----+-----+
    ");

    Ok(())
}

/// An unpartitioned table has no partition column to sort by, so no sort is
/// required.
#[tokio::test]
async fn inserts_into_an_unpartitioned_table_without_fanout() -> Result<(), Box<dyn Error>>
{
    let (plan, rows) = insert(None, false, ROWS).await?;

    insta::assert_snapshot!(plan, @r#"
    DataSinkExec: sink=IcebergCommitSink(table=default.t, schema=[1: id: required int, 2: cat: required int])
      IcebergWriteExec: table=default.t, result_schema=Schema { fields: [Field { name: "data_files", data_type: LargeBinary }], metadata: {} }
        ProjectionExec: expr=[column1@0 as id, column2@1 as cat]
          DataSourceExec: partitions=1, partition_sizes=[1]
    "#);
    insta::assert_snapshot!(rows, @r"
    +----+-----+
    | id | cat |
    +----+-----+
    | 1  | 1   |
    | 2  | 2   |
    | 3  | 1   |
    | 4  | 2   |
    +----+-----+
    ");

    Ok(())
}

/// The writer computes partition values from the table's columns by position,
/// so a partitioned write over any other columns fails at planning, and an
/// optimizer rule can't replace the input with one either.
#[tokio::test]
async fn rejects_partitioned_writes_of_other_columns() -> Result<(), Box<dyn Error>> {
    let fixtures = FixtureCatalog::try_new().await?;
    let table = fixtures
        .table(
            TableIdent::from_strs(["default", "t"])?,
            Schema::builder()
                .with_fields(vec![NestedField::required(1, "id", INT).into()])
                .build()?,
        )
        .partition_by("id", Transform::Identity)
        .create()
        .await?;
    let schema = table.schema()?;
    let mut fields = schema.fields().to_vec();
    fields.push(Arc::new(Field::new("extra", DataType::Int32, false)));
    let other = Arc::new(EmptyExec::new(Arc::new(ArrowSchema::new(fields))));
    let write = IcebergWriteExec::try_new(
        table.table().clone(),
        Arc::new(EmptyExec::new(schema)),
    )?;

    for error in [
        IcebergWriteExec::try_new(table.table().clone(), Arc::clone(&other) as _)
            .unwrap_err(),
        replace_children_if_necessary(Arc::new(write), vec![other]).unwrap_err(),
    ] {
        insta::allow_duplicates! {
            insta::assert_snapshot!(error, @r#"
            Error during planning: Input schema is not compatible with Iceberg table schema.
            Expected schema: Field { "id": Int32 }
            Input schema: Field { "id": Int32 }, Field { "extra": Int32 }
            "#);
        }
    }

    Ok(())
}

/// A `NOT NULL` source, here literals, fits a partitioned table's optional
/// columns, as it does an unpartitioned table's (#27).
#[tokio::test]
async fn inserts_a_not_null_source_into_optional_partitioned_columns()
-> Result<(), Box<dyn Error>> {
    let fixtures = FixtureCatalog::try_new().await?;
    let schema = Schema::builder()
        .with_fields(vec![
            NestedField::optional(1, "id", INT).into(),
            NestedField::optional(2, "category", Type::Primitive(PrimitiveType::String))
                .into(),
        ])
        .build()?;
    let table = fixtures
        .table(TableIdent::from_strs(["default", "t"])?, schema)
        .partition_by("category", Transform::Identity);
    let harness = create_in_harness(&fixtures, table).await?;

    harness
        .query(
            "INSERT INTO iceberg.default.t SELECT 1, 'books' UNION ALL SELECT 2, 'games'",
        )
        .await?;

    let (_, rows) = harness
        .query("SELECT * FROM iceberg.default.t ORDER BY id")
        .await?;
    insta::assert_snapshot!(rows, @"
    +----+----------+
    | id | category |
    +----+----------+
    | 1  | books    |
    | 2  | games    |
    +----+----------+
    ");

    Ok(())
}

/// `iceberg_month` keeps its input's order, so input already sorted by the
/// source column, in either direction, needs no sort by partition.
/// `iceberg_bucket` doesn't keep it.
#[tokio::test]
async fn reuses_an_input_order_the_transform_keeps() -> Result<(), Box<dyn Error>> {
    let mut plans = Vec::new();
    for (transform, order) in [
        (Transform::Month, "ASC"),
        (Transform::Month, "DESC"),
        (Transform::Bucket(4), "ASC"),
    ] {
        let fixtures = FixtureCatalog::try_new().await?;
        let harness = harness_with_columns(
            &fixtures,
            [("id", INT), ("d", DATE)],
            [("d", transform)],
            &[("write.datafusion.fanout.enabled", "false")],
        )
        .await?;
        let (plan, _) = harness
            .query(&format!(
                "INSERT INTO iceberg.default.t SELECT * FROM (VALUES
                 (1, DATE '2017-12-01'), (2, DATE '2017-11-16'), (3, DATE '2017-11-30'))
                 ORDER BY column2 {order}"
            ))
            .await?;
        plans.push(plan);
    }

    insta::assert_snapshot!(plans.join("\n"), @r#"
    DataSinkExec: sink=IcebergCommitSink(table=default.t, schema=[1: id: required int, 2: d: required date])
      IcebergWriteExec: table=default.t, result_schema=Schema { fields: [Field { name: "data_files", data_type: LargeBinary }], metadata: {} }
        ProjectionExec: expr=[column1@0 as id, column2@1 as d]
          SortExec: expr=[column2@1 ASC NULLS LAST], preserve_partitioning=[false]
            DataSourceExec: partitions=1, partition_sizes=[1]

    DataSinkExec: sink=IcebergCommitSink(table=default.t, schema=[1: id: required int, 2: d: required date])
      IcebergWriteExec: table=default.t, result_schema=Schema { fields: [Field { name: "data_files", data_type: LargeBinary }], metadata: {} }
        ProjectionExec: expr=[column1@0 as id, column2@1 as d]
          SortExec: expr=[column2@1 DESC], preserve_partitioning=[false]
            DataSourceExec: partitions=1, partition_sizes=[1]

    DataSinkExec: sink=IcebergCommitSink(table=default.t, schema=[1: id: required int, 2: d: required date])
      IcebergWriteExec: table=default.t, result_schema=Schema { fields: [Field { name: "data_files", data_type: LargeBinary }], metadata: {} }
        SortExec: expr=[iceberg_bucket(4, d@1) ASC NULLS LAST], preserve_partitioning=[false]
          ProjectionExec: expr=[column1@0 as id, column2@1 as d]
            DataSourceExec: partitions=1, partition_sizes=[1]
    "#);

    Ok(())
}

/// Input sorted by `d, id` is sorted by `iceberg_month(d)`, but not by `id`
/// within a month, so a table partitioned by both still needs a sort: without
/// it, the rows of `id` 1 would be apart and the clustered writer would fail.
#[tokio::test]
async fn sorts_by_every_partition_field_within_a_kept_order() -> Result<(), Box<dyn Error>>
{
    let fixtures = FixtureCatalog::try_new().await?;
    let harness = harness_with_columns(
        &fixtures,
        [("id", INT), ("d", DATE)],
        [("d", Transform::Month), ("id", Transform::Identity)],
        &[("write.datafusion.fanout.enabled", "false")],
    )
    .await?;

    let (plan, _) = harness
        .query(
            "INSERT INTO iceberg.default.t SELECT * FROM (VALUES
             (1, DATE '2017-11-01'), (2, DATE '2017-11-02'), (1, DATE '2017-11-03'))
             ORDER BY column2, column1",
        )
        .await?;
    insta::assert_snapshot!(plan, @r#"
    DataSinkExec: sink=IcebergCommitSink(table=default.t, schema=[1: id: required int, 2: d: required date])
      IcebergWriteExec: table=default.t, result_schema=Schema { fields: [Field { name: "data_files", data_type: LargeBinary }], metadata: {} }
        SortExec: expr=[iceberg_month(d@1) ASC NULLS LAST, id@0 ASC NULLS LAST], preserve_partitioning=[false]
          ProjectionExec: expr=[column1@0 as id, column2@1 as d]
            DataSourceExec: partitions=1, partition_sizes=[1]
    "#);
    let (_, rows) = harness
        .query("SELECT * FROM iceberg.default.t ORDER BY d")
        .await?;
    insta::assert_snapshot!(rows, @"
    +----+------------+
    | id | d          |
    +----+------------+
    | 1  | 2017-11-01 |
    | 2  | 2017-11-02 |
    | 1  | 2017-11-03 |
    +----+------------+
    ");

    Ok(())
}

/// A table's own `_partition` column is a column like any other to the writer.
/// The test checks the data files instead of reading the rows back, because
/// iceberg-rust reserves the name for a metadata column and can't read it.
#[tokio::test]
async fn partitions_by_a_column_named_partition() -> Result<(), Box<dyn Error>> {
    let fixtures = FixtureCatalog::try_new().await?;
    let harness = harness_with_columns(
        &fixtures,
        [("id", INT), ("_partition", INT)],
        [("_partition", Transform::Truncate(10))],
        &[],
    )
    .await?;

    harness
        .query("INSERT INTO iceberg.default.t VALUES (1, 11), (2, 21), (3, 19)")
        .await?;

    assert_eq!(
        files_by_int_partition(&fixtures).await?,
        [(Some(10), 2), (Some(20), 1)]
    );

    Ok(())
}

/// When the insert's input ends in a projection that renames and reorders
/// columns, the partition values and keys must come from the columns written,
/// not from the columns at those positions in the projection's input (#35).
#[tokio::test]
async fn partitions_by_the_written_columns_through_a_reordering_projection()
-> Result<(), Box<dyn Error>> {
    let mut plans = Vec::new();
    for properties in [
        &[][..],
        &[
            ("write.distribution-mode", "hash"),
            ("write.datafusion.fanout.enabled", "false"),
        ],
    ] {
        let fixtures = FixtureCatalog::try_new().await?;
        let harness = harness_with_columns(
            &fixtures,
            [("id", INT), ("val", INT)],
            [("id", Transform::Identity)],
            properties,
        )
        .await?;
        let (plan, _) = harness
            .query(
                "INSERT INTO iceberg.default.t
                 SELECT column2 AS id, column1 AS val
                 FROM (VALUES (1, 100), (2, 200))",
            )
            .await?;
        plans.push(plan);

        assert_eq!(
            files_by_int_partition(&fixtures).await?,
            [(Some(100), 1), (Some(200), 1)]
        );
        // The filter skips files by their partition values, so it finds the row
        // only if they are right.
        let (_, rows) = harness
            .query("SELECT * FROM iceberg.default.t WHERE id = 100")
            .await?;
        insta::allow_duplicates! {
            insta::assert_snapshot!(rows, @"
            +-----+-----+
            | id  | val |
            +-----+-----+
            | 100 | 1   |
            +-----+-----+
            ");
        }
    }
    insta::assert_snapshot!(plans.join("\n"), @r#"
    DataSinkExec: sink=IcebergCommitSink(table=default.t, schema=[1: id: required int, 2: val: required int])
      IcebergWriteExec: table=default.t, result_schema=Schema { fields: [Field { name: "data_files", data_type: LargeBinary }], metadata: {} }
        ProjectionExec: expr=[column2@1 as id, column1@0 as val]
          DataSourceExec: partitions=1, partition_sizes=[1]

    DataSinkExec: sink=IcebergCommitSink(table=default.t, schema=[1: id: required int, 2: val: required int])
      IcebergWriteExec: table=default.t, result_schema=Schema { fields: [Field { name: "data_files", data_type: LargeBinary }], metadata: {} }
        ProjectionExec: expr=[column2@1 as id, column1@0 as val]
          SortExec: expr=[column2@1 ASC NULLS LAST], preserve_partitioning=[false]
            DataSourceExec: partitions=1, partition_sizes=[1]
    "#);

    Ok(())
}

/// A partition field can read a column nested in a struct. Its value is null for
/// a row whose struct is null.
#[tokio::test]
async fn partitions_by_a_nested_column() -> Result<(), Box<dyn Error>> {
    let fixtures = FixtureCatalog::try_new().await?;
    let address = StructType::new(vec![NestedField::optional(10, "zip", INT).into()]);
    let schema = Schema::builder()
        .with_fields(vec![
            NestedField::required(1, "id", INT).into(),
            NestedField::optional(2, "address", Type::Struct(address)).into(),
        ])
        .build()?;
    // The default name, `address.zip_trunc`, has a dot, which iceberg-rust can't
    // write in a manifest until apache/iceberg-rust#3956.
    let table = fixtures
        .table(TableIdent::from_strs(["default", "t"])?, schema)
        .partition_by_named("address.zip", Transform::Truncate(10), "zip_trunc")
        .property("write.distribution-mode", "hash")
        .property("write.datafusion.fanout.enabled", "false");
    let harness = create_in_harness(&fixtures, table).await?;

    let (plan, _) = harness
        .query(
            "INSERT INTO iceberg.default.t
             VALUES (1, named_struct('zip', 11)), (2, named_struct('zip', 21)), (4, NULL)
             UNION ALL VALUES (3, named_struct('zip', 19))",
        )
        .await?;

    insta::assert_snapshot!(plan, @r#"
    DataSinkExec: sink=IcebergCommitSink(table=default.t, schema=[1: id: required int, 2: address: optional struct<int>])
      CoalescePartitionsExec
        IcebergWriteExec: table=default.t, result_schema=Schema { fields: [Field { name: "data_files", data_type: LargeBinary }], metadata: {} }
          SortExec: expr=[iceberg_truncate(10, get_field(address@1, zip)) ASC NULLS LAST], preserve_partitioning=[true]
            RepartitionExec: partitioning=Hash([iceberg_truncate(10, get_field(address@1, zip))], 16), input_partitions=2
              ProjectionExec: expr=[column1@0 as id, column2@1 as address]
                UnionExec
                  DataSourceExec: partitions=1, partition_sizes=[1]
                  DataSourceExec: partitions=1, partition_sizes=[1]
    "#);
    assert_eq!(
        files_by_int_partition(&fixtures).await?,
        [(None, 1), (Some(10), 2), (Some(20), 1)]
    );

    Ok(())
}

/// The hour of the second timestamp doesn't fit an `i32`. iceberg-rust wraps it
/// in the partition value, but a sort by `iceberg_hour` fails, and then the
/// insert commits nothing.
#[tokio::test]
async fn fails_to_sort_by_an_out_of_range_transform() -> Result<(), Box<dyn Error>> {
    let mut outcomes = Vec::new();
    for fanout in ["true", "false"] {
        let fixtures = FixtureCatalog::try_new().await?;
        let harness = harness_with_columns(
            &fixtures,
            [
                ("id", INT),
                ("ts", Type::Primitive(PrimitiveType::Timestamp)),
            ],
            [("ts", Transform::Hour)],
            &[("write.datafusion.fanout.enabled", fanout)],
        )
        .await?;
        let insert = harness
            .query(
                "INSERT INTO iceberg.default.t
                 SELECT column1, arrow_cast(column2, 'Timestamp(µs)')
                 FROM (VALUES (1, 0), (2, 7730941132800000000))",
            )
            .await;
        let outcome = match insert {
            Ok(_) => "ok".to_string(),
            Err(error) => error.strip_backtrace(),
        };
        let files = files_by_int_partition(&fixtures).await?;
        outcomes.push(format!("fanout={fanout}: {outcome}, files: {files:?}"));
    }

    insta::assert_snapshot!(outcomes.join("\n"), @"
    fanout=true: ok, files: [(Some(-2147483648), 1), (Some(0), 1)]
    fanout=false: Execution error: iceberg_hour is out of range for a value, files: []
    ");

    Ok(())
}

/// Iceberg v1 tables keep a dropped partition field as a void one. A table
/// with no other field is unpartitioned, so writing it needs no sort or exchange.
#[tokio::test]
async fn writes_a_table_with_only_void_partition_fields() -> Result<(), Box<dyn Error>> {
    let fixtures = FixtureCatalog::try_new().await?;
    let harness = insert_harness(
        &fixtures,
        [("cat", Transform::Void)],
        &[
            ("write.distribution-mode", "hash"),
            ("write.datafusion.fanout.enabled", "false"),
        ],
    )
    .await?;

    let (plan, _) = harness
        .query("INSERT INTO iceberg.default.t VALUES (1, 1), (2, 2) UNION ALL VALUES (3, 1), (4, 2)")
        .await?;
    insta::assert_snapshot!(plan, @r#"
    DataSinkExec: sink=IcebergCommitSink(table=default.t, schema=[1: id: required int, 2: cat: required int])
      CoalescePartitionsExec
        IcebergWriteExec: table=default.t, result_schema=Schema { fields: [Field { name: "data_files", data_type: LargeBinary }], metadata: {} }
          ProjectionExec: expr=[column1@0 as id, column2@1 as cat]
            UnionExec
              DataSourceExec: partitions=1, partition_sizes=[1]
              DataSourceExec: partitions=1, partition_sizes=[1]
    "#);
    let (_, rows) = harness
        .query("SELECT * FROM iceberg.default.t ORDER BY id")
        .await?;
    insta::assert_snapshot!(rows, @"
    +----+-----+
    | id | cat |
    +----+-----+
    | 1  | 1   |
    | 2  | 2   |
    | 3  | 1   |
    | 4  | 2   |
    +----+-----+
    ");

    Ok(())
}

/// An invalid fanout property fails the insert at planning, before any file is
/// written.
#[tokio::test]
async fn rejects_inserts_with_an_invalid_fanout_property() -> Result<(), Box<dyn Error>> {
    let fixtures = FixtureCatalog::try_new().await?;
    let ident = TableIdent::from_strs(["default", "t"])?;
    fixtures
        .table(
            ident.clone(),
            Schema::builder()
                .with_fields(vec![
                    NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int))
                        .into(),
                ])
                .build()?,
        )
        .property("write.datafusion.fanout.enabled", "yes")
        .create()
        .await?;
    let provider = IcebergTableProvider::from_catalog(fixtures.catalog(), ident).await?;
    let input = Arc::new(EmptyExec::new(provider.schema()));

    let error = provider
        .insert_into(&SessionContext::new().state(), input, InsertOp::Append)
        .await
        .unwrap_err();

    insta::assert_snapshot!(error, @r"
    IcebergError(DataInvalid)
    caused by
    Execution error: DataInvalid => Invalid value for write.datafusion.fanout.enabled: provided string was not `true` or `false`
    ");

    Ok(())
}

/// The files that each partition of a multi-partition source writes are
/// gathered into one commit.
#[tokio::test]
async fn test_insert_into_partitioned_source() -> Result<(), Box<dyn Error>> {
    let fixtures = FixtureCatalog::try_new().await?;
    let table = fixtures
        .table(
            TableIdent::from_strs(["test_partitioned_source", "my_table"])?,
            Schema::builder()
                .with_fields(vec![
                    NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int))
                        .into(),
                    NestedField::required(
                        2,
                        "name",
                        Type::Primitive(PrimitiveType::String),
                    )
                    .into(),
                ])
                .build()?,
        )
        .create()
        .await?;
    // Pinned, so that the plan doesn't depend on the machine's core count.
    let ctx =
        SessionContext::new_with_config(SessionConfig::new().with_target_partitions(8));
    ctx.register_catalog(
        "catalog",
        Arc::new(
            IcebergCatalogProvider::catalog_builder(fixtures.catalog())
                .build()
                .await?,
        ),
    );

    // A source of three partitions, one row each.
    let schema = table.schema()?;
    let partitions = (1..=3)
        .map(|id| {
            Ok(vec![RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int32Array::from(vec![id])) as ArrayRef,
                    Arc::new(StringArray::from(vec![format!("name{id}")])),
                ],
            )?])
        })
        .collect::<Result<Vec<_>, Box<dyn Error>>>()?;
    ctx.register_table("source", Arc::new(MemTable::try_new(schema, partitions)?))?;

    let plan = ctx
        .sql("INSERT INTO catalog.test_partitioned_source.my_table SELECT * FROM source")
        .await?
        .create_physical_plan()
        .await?;
    insta::assert_snapshot!(displayable(plan.as_ref()).indent(false), @r"
    DataSinkExec: sink=IcebergCommitSink(table=test_partitioned_source.my_table)
      CoalescePartitionsExec
        IcebergWriteExec: table=test_partitioned_source.my_table
          DataSourceExec: partitions=3, partition_sizes=[1, 1, 1]
    ");

    let batches = collect(plan, ctx.task_ctx()).await?;
    insta::assert_snapshot!(pretty_format_batches(&batches)?, @r"
    +-------+
    | count |
    +-------+
    | 3     |
    +-------+
    ");
    let batches = ctx
        .sql("SELECT * FROM catalog.test_partitioned_source.my_table ORDER BY id")
        .await?
        .collect()
        .await?;
    insta::assert_snapshot!(pretty_format_batches(&batches)?, @r"
    +----+-------+
    | id | name  |
    +----+-------+
    | 1  | name1 |
    | 2  | name2 |
    | 3  | name3 |
    +----+-------+
    ");

    Ok(())
}
