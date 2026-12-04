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

//! The catalog and schema providers, and the schema of what they scan.

use std::collections::HashMap;
use std::error::Error;
use std::sync::Arc;

use datafusion::arrow::array::Int32Array;
use datafusion::arrow::datatypes::{DataType, Field, Schema as ArrowSchema};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::arrow::util::pretty::pretty_format_batches;
use datafusion::catalog::CatalogProvider;
use datafusion::datasource::MemTable;
use datafusion::execution::context::SessionContext;
use datafusion::parquet::arrow::PARQUET_FIELD_ID_META_KEY;
use iceberg::spec::{NestedField, PrimitiveType, Schema, Type};
use iceberg::{NamespaceIdent, TableIdent};
use iceberg_datafusion::IcebergCatalogProvider;
use iceberg_datafusion_test_tools::FixtureCatalog;

/// The schema of the tables here: `foo1 INT NOT NULL, foo2 STRING NOT NULL`.
fn foo_schema() -> Schema {
    Schema::builder()
        .with_fields(vec![
            NestedField::required(1, "foo1", Type::Primitive(PrimitiveType::Int)).into(),
            NestedField::required(2, "foo2", Type::Primitive(PrimitiveType::String))
                .into(),
        ])
        .build()
        .unwrap()
}

#[tokio::test]
async fn test_provider_plan_stream_schema() -> Result<(), Box<dyn Error>> {
    let fixtures = FixtureCatalog::try_new().await?;
    fixtures
        .table(
            TableIdent::from_strs(["test_provider_get_table_schema", "my_table"])?,
            foo_schema(),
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

    let provider = ctx.catalog("catalog").unwrap();
    let schema = provider.schema("test_provider_get_table_schema").unwrap();

    let table = schema.table("my_table").await.unwrap().unwrap();
    let table_schema = table.schema();

    let expected = [("foo1", &DataType::Int32), ("foo2", &DataType::Utf8)];

    for (field, exp) in table_schema.fields().iter().zip(expected.iter()) {
        assert_eq!(field.name(), exp.0);
        assert_eq!(field.data_type(), exp.1);
        assert!(!field.is_nullable())
    }

    let df = ctx
        .sql("select foo2 from catalog.test_provider_get_table_schema.my_table")
        .await
        .unwrap();

    let logical_schema = df.schema().inner().clone();
    let task_ctx = Arc::new(df.task_ctx());
    let plan = df.create_physical_plan().await.unwrap();
    assert_eq!(
        plan.properties().partitioning.partition_count(),
        ctx.copied_config().target_partitions()
    );
    let stream = plan.execute(0, task_ctx).unwrap();

    // Ensure both the plan and the stream conform to the same schema
    assert_eq!(logical_schema.fields(), plan.schema().fields());
    assert_eq!(plan.schema(), stream.schema());
    assert_eq!(
        stream.schema().as_ref(),
        &ArrowSchema::new(vec![
            Field::new("foo2", DataType::Utf8, false).with_metadata(HashMap::from([(
                PARQUET_FIELD_ID_META_KEY.to_string(),
                "2".to_string(),
            )]))
        ]),
    );

    Ok(())
}

#[tokio::test]
async fn test_provider_list_table_names() -> Result<(), Box<dyn Error>> {
    let fixtures = FixtureCatalog::try_new().await?;
    fixtures
        .table(
            TableIdent::from_strs(["test_provider_list_table_names", "my_table"])?,
            foo_schema(),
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

    let provider = ctx.catalog("catalog").unwrap();
    let schema = provider.schema("test_provider_list_table_names").unwrap();

    let result = schema.table_names();

    insta::assert_debug_snapshot!(&result, @r#"
        [
            "my_table",
            "my_table$snapshots",
            "my_table$manifests",
            "my_table$history",
        ]
    "#);

    Ok(())
}

#[tokio::test]
async fn test_provider_list_schema_names() -> Result<(), Box<dyn Error>> {
    let fixtures = FixtureCatalog::try_new().await?;
    fixtures
        .catalog()
        .create_namespace(
            &NamespaceIdent::new("test_provider_list_schema_names".to_string()),
            HashMap::new(),
        )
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

    let provider = ctx.catalog("catalog").unwrap();

    let expected = ["test_provider_list_schema_names"];
    let result = provider.schema_names();

    assert!(
        expected
            .iter()
            .all(|item| result.contains(&item.to_string()))
    );
    Ok(())
}

#[tokio::test]
async fn fixed_catalog_exposes_only_configured_tables() -> Result<(), Box<dyn Error>> {
    let fixtures = FixtureCatalog::try_new().await?;
    let orders = TableIdent::from_strs(["sales", "orders"])?;
    fixtures
        .table(orders.clone(), foo_schema())
        .create()
        .await?;
    let other = TableIdent::from_strs(["sales", "other"])?;
    fixtures.table(other, foo_schema()).create().await?;
    let catalog = IcebergCatalogProvider::catalog_builder(fixtures.catalog())
        .with_fixed_tables([orders])
        .build()
        .await?;
    let schema = catalog.schema("sales").unwrap();
    assert!(schema.table("other").await?.is_none());
    assert!(schema.table("other$history").await?.is_none());
    let ctx = SessionContext::new();
    ctx.register_catalog("fixed", Arc::new(catalog));
    ctx.sql("INSERT INTO fixed.sales.orders VALUES (42, 'paid')")
        .await?
        .collect()
        .await?;
    assert!(
        ctx.sql("CREATE TABLE fixed.sales.new_table (id INT)")
            .await
            .is_err()
    );
    assert!(ctx.sql("DROP TABLE fixed.sales.orders").await.is_err());
    Ok(())
}

#[tokio::test]
async fn static_builder_accumulates_tables_by_identifier() -> Result<(), Box<dyn Error>> {
    let fixtures = FixtureCatalog::try_new().await?;
    let orders = fixtures
        .table(TableIdent::from_strs(["sales", "orders"])?, foo_schema())
        .create()
        .await?;
    let shipments = fixtures
        .table(TableIdent::from_strs(["sales", "shipments"])?, foo_schema())
        .create()
        .await?;
    let catalog = IcebergCatalogProvider::static_builder()
        .add_static_table(orders.table().clone())
        .add_static_table(shipments.table().clone())
        .build()?;

    let schema = catalog.schema("sales").unwrap();
    assert!(schema.table("orders").await?.is_some());
    assert!(schema.table("shipments").await?.is_some());
    assert!(
        IcebergCatalogProvider::static_builder()
            .add_static_table(orders.table().clone())
            .add_static_table(orders.table().clone())
            .build()
            .is_err()
    );
    Ok(())
}

/// `CREATE TABLE … AS` can't write rows, so it refuses input with a row in
/// any partition, and creates the table when every partition is empty.
#[tokio::test]
async fn create_table_as_checks_every_input_partition() -> Result<(), Box<dyn Error>> {
    let fixtures = FixtureCatalog::try_new().await?;
    fixtures
        .catalog()
        .create_namespace(&NamespaceIdent::new("ns".to_string()), HashMap::new())
        .await?;
    let ctx = SessionContext::new();
    ctx.register_catalog(
        "c",
        Arc::new(
            IcebergCatalogProvider::catalog_builder(fixtures.catalog())
                .build()
                .await?,
        ),
    );
    let schema = Arc::new(ArrowSchema::new(vec![Field::new(
        "id",
        DataType::Int32,
        false,
    )]));
    let batch = |ids: Vec<i32>| {
        RecordBatch::try_new(schema.clone(), vec![Arc::new(Int32Array::from(ids))])
    };
    // One row, in the middle partition and after an empty batch, so a check of
    // only the first or last partition, or the first batch, misses it. The
    // CTAS input keeps this layout.
    let partitions = vec![vec![], vec![batch(vec![])?, batch(vec![1])?], vec![]];
    ctx.register_table("src", Arc::new(MemTable::try_new(schema, partitions)?))?;

    let err = ctx
        .sql("CREATE TABLE c.ns.t AS SELECT * FROM src")
        .await
        .unwrap_err();
    insta::assert_snapshot!(err, @"Execution error: register_table does not support tables with data.");

    // Creating `t` now also shows the refused statement didn't create it.
    ctx.sql("CREATE TABLE c.ns.t AS SELECT * FROM src WHERE id > 1")
        .await?;
    let count = ctx
        .sql("SELECT count(*) FROM c.ns.t")
        .await?
        .collect()
        .await?;
    insta::assert_snapshot!(pretty_format_batches(&count)?, @r"
    +----------+
    | count(*) |
    +----------+
    | 0        |
    +----------+
    ");
    Ok(())
}
