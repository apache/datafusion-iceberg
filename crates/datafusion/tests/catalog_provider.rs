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

use datafusion::arrow::datatypes::{DataType, Field, Schema as ArrowSchema};
use datafusion::arrow::util::pretty::pretty_format_batches;
use datafusion::catalog::CatalogProvider;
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
            IcebergCatalogProvider::from_catalog(fixtures.catalog())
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
    assert_eq!(plan.properties().partitioning.partition_count(), 1);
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
            IcebergCatalogProvider::from_catalog(fixtures.catalog())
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
            IcebergCatalogProvider::from_catalog(fixtures.catalog())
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
async fn known_namespace_finds_external_creates_and_drops() -> Result<(), Box<dyn Error>>
{
    let fixtures = FixtureCatalog::try_new().await?;
    let ident = TableIdent::from_strs(["sales", "orders"])?;
    // Neither the namespace nor the table exists when the provider is built.
    let warehouse = IcebergCatalogProvider::from_catalog(fixtures.catalog())
        .with_namespaces([ident.namespace().clone()])
        .build()
        .await?;
    let schema = warehouse.schema("sales").unwrap();
    let ctx = SessionContext::new();
    ctx.register_catalog("warehouse", Arc::new(warehouse));

    fixtures.table(ident.clone(), foo_schema()).create().await?;
    assert!(schema.table_names().is_empty());
    ctx.sql("SELECT * FROM warehouse.sales.orders")
        .await?
        .collect()
        .await?;
    assert!(schema.table_exist("orders"));
    assert!(schema.table_exist("orders$snapshots"));

    fixtures.catalog().drop_table(&ident).await?;
    assert!(schema.table("orders").await?.is_none());
    assert!(schema.table_names().is_empty());
    Ok(())
}

#[tokio::test]
async fn fixed_identifiers_allow_appends_and_restrict_membership()
-> Result<(), Box<dyn Error>> {
    let fixtures = FixtureCatalog::try_new().await?;
    let orders = TableIdent::from_strs(["sales", "orders"])?;
    let private = TableIdent::from_strs(["sales", "private"])?;
    fixtures
        .table(orders.clone(), foo_schema())
        .create()
        .await?;
    fixtures.table(private, foo_schema()).create().await?;
    let reporting = IcebergCatalogProvider::from_catalog(fixtures.catalog())
        .with_fixed_tables([orders.clone()])
        .build()
        .await?;
    let schema = reporting.schema("sales").unwrap();
    assert!(schema.table("private").await?.is_none());
    assert!(schema.table("private$history").await?.is_none());

    let ctx = SessionContext::new();
    ctx.register_catalog("reporting", Arc::new(reporting));
    ctx.sql("INSERT INTO reporting.sales.orders VALUES (42, 'paid')")
        .await?
        .collect()
        .await?;
    let rows = ctx
        .sql("SELECT foo2 FROM reporting.sales.orders")
        .await?
        .collect()
        .await?;
    insta::assert_snapshot!(pretty_format_batches(&rows)?.to_string(), @r"
    +------+
    | foo2 |
    +------+
    | paid |
    +------+");
    assert!(schema.table("orders$snapshots").await?.is_some());
    let create = ctx
        .sql("CREATE TABLE reporting.sales.new_table (id INT)")
        .await
        .unwrap_err();
    assert!(
        create
            .to_string()
            .contains("fixed Iceberg table registration"),
        "{create}"
    );
    assert!(ctx.sql("DROP TABLE reporting.sales.orders").await.is_err());
    assert!(fixtures.catalog().table_exists(&orders).await?);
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
    Ok(())
}

#[tokio::test]
async fn saved_live_plans_follow_appends_while_static_tables_keep_their_snapshot()
-> Result<(), Box<dyn Error>> {
    let fixtures = FixtureCatalog::try_new().await?;
    let ident = TableIdent::from_strs(["sales", "orders"])?;
    fixtures.table(ident.clone(), foo_schema()).create().await?;
    let ctx = SessionContext::new();
    let warehouse = IcebergCatalogProvider::from_catalog(fixtures.catalog())
        .build()
        .await?;
    ctx.register_catalog("live", Arc::new(warehouse));

    ctx.sql("INSERT INTO live.sales.orders VALUES (1, 'first')")
        .await?
        .collect()
        .await?;
    let saved = ctx
        .sql("SELECT foo1 FROM live.sales.orders ORDER BY foo1")
        .await?;
    ctx.sql("CREATE VIEW orders_view AS SELECT * FROM live.sales.orders")
        .await?;
    let first = fixtures.catalog().load_table(&ident).await?;
    let first_snapshot = first.metadata().current_snapshot_id().unwrap();
    ctx.sql("INSERT INTO live.sales.orders VALUES (2, 'second')")
        .await?
        .collect()
        .await?;
    let second = fixtures.catalog().load_table(&ident).await?;
    // A detached entry on a live catalog takes precedence over discovery.
    let exported = IcebergCatalogProvider::from_catalog(fixtures.catalog())
        .add_static_table(second.clone())
        .build()
        .await?;
    let historical = IcebergCatalogProvider::static_builder()
        .add_snapshot(second, first_snapshot)
        .build()?;
    ctx.register_catalog("exported", Arc::new(exported));
    ctx.register_catalog("historical", Arc::new(historical));

    ctx.sql("INSERT INTO live.sales.orders VALUES (3, 'third')")
        .await?
        .collect()
        .await?;
    let rows = saved.collect().await?;
    insta::assert_snapshot!(pretty_format_batches(&rows)?.to_string(), @r"
    +------+
    | foo1 |
    +------+
    | 1    |
    | 2    |
    | 3    |
    +------+");
    let rows = ctx
        .sql(
            "SELECT (SELECT MAX(foo1) FROM orders_view) AS live_view,
           (SELECT MAX(foo1) FROM exported.sales.orders) AS exported,
           (SELECT MAX(foo1) FROM historical.sales.orders) AS historical",
        )
        .await?
        .collect()
        .await?;
    insta::assert_snapshot!(pretty_format_batches(&rows)?.to_string(), @r"
    +-----------+----------+------------+
    | live_view | exported | historical |
    +-----------+----------+------------+
    | 3         | 2        | 1          |
    +-----------+----------+------------+");
    let err = ctx
        .sql("INSERT INTO historical.sales.orders VALUES (4, 'fourth')")
        .await?
        .collect()
        .await
        .unwrap_err();
    assert!(
        err.to_string()
            .contains("Write operations are not supported"),
        "{err}"
    );
    Ok(())
}
