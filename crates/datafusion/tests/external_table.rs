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

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use datafusion::arrow::array::{Int64Array, RecordBatch};
    use datafusion::datasource::source::DataSourceExec;
    use datafusion::error::Result;
    use iceberg::TableIdent;
    use iceberg::spec::{NestedField, PrimitiveType, Schema, Type};
    use iceberg_datafusion::IcebergTableProviderFactory;
    use iceberg_datafusion::read::IcebergDataSource;
    use iceberg_datafusion_test_tools::{
        FixtureCatalog, IcebergTestHarness, create_taxi_table,
    };

    #[tokio::test]
    async fn registers_the_fixture_with_the_iceberg_schema() -> Result<()> {
        let (_, batches) = IcebergTestHarness::builder()
            .with_iceberg_table_factory(IcebergTableProviderFactory::new())
            .with_table(create_taxi_table().await?)
            .query("DESCRIBE taxi")
            .await?;

        insta::assert_snapshot!(batches, @r"
    +---------------------+---------------+-------------+
    | column_name         | data_type     | is_nullable |
    +---------------------+---------------+-------------+
    | vendor_id           | Int32         | YES         |
    | pickup_at           | Timestamp(µs) | YES         |
    | dropoff_at          | Timestamp(µs) | YES         |
    | passenger_count     | Int64         | YES         |
    | trip_distance       | Float64       | YES         |
    | pickup_location_id  | Int32         | YES         |
    | dropoff_location_id | Int32         | YES         |
    | payment_type        | Int64         | YES         |
    | fare_amount         | Float64       | YES         |
    | tip_amount          | Float64       | YES         |
    | tolls_amount        | Float64       | YES         |
    | total_amount        | Float64       | YES         |
    | pickup_date         | Date32        | YES         |
    +---------------------+---------------+-------------+
    ");

        Ok(())
    }

    #[tokio::test]
    async fn snapshot_option_selects_historical_rows_and_is_not_a_storage_property()
    -> Result<()> {
        let fixtures = FixtureCatalog::try_new().await?;
        let mut table = fixtures
            .table(
                TableIdent::from_strs(["default", "items"]).unwrap(),
                Schema::builder()
                    .with_fields(vec![
                        NestedField::optional(
                            1,
                            "id",
                            Type::Primitive(PrimitiveType::Long),
                        )
                        .into(),
                    ])
                    .build()
                    .unwrap(),
            )
            .create()
            .await?;
        table.append().file(id_batch(vec![1])).commit().await?; // snapshot 1
        table.append().file(id_batch(vec![2])).commit().await?; // snapshot 2

        let harness = IcebergTestHarness::builder()
            .with_iceberg_table_factory(IcebergTableProviderFactory::new())
            .with_table(table)
            .with_table_option("iceberg.snapshot_id", "1")
            .with_table_option("fixture.storage", "retained")
            .build()
            .await?;
        let (_, rows) = harness.query("SELECT * FROM items ORDER BY id").await?;
        insta::assert_snapshot!(rows, @"
        +----+
        | id |
        +----+
        | 1  |
        +----+
        ");

        let plan = harness.scan().await?;
        let source = plan
            .downcast_ref::<DataSourceExec>()
            .unwrap()
            .data_source()
            .downcast_ref::<IcebergDataSource>()
            .unwrap();
        let properties = source.file_io().config().props();
        assert_eq!(
            properties.get("fixture.storage").map(String::as_str),
            Some("retained")
        );
        assert!(!properties.contains_key("iceberg.snapshot_id"));
        Ok(())
    }

    #[tokio::test]
    async fn rejects_a_malformed_snapshot_option() -> Result<()> {
        let error = IcebergTestHarness::builder()
            .with_iceberg_table_factory(IcebergTableProviderFactory::new())
            .with_table(create_taxi_table().await?)
            .with_table_option("iceberg.snapshot_id", "invalid")
            .build()
            .await
            .err()
            .expect("snapshot option must be an integer");
        insta::assert_snapshot!(error.to_string(), @"Error during planning: iceberg.snapshot_id must be a valid Iceberg snapshot ID: invalid digit found in string");
        Ok(())
    }

    #[tokio::test]
    async fn rejects_a_missing_snapshot_instead_of_using_current() -> Result<()> {
        let error = IcebergTestHarness::builder()
            .with_iceberg_table_factory(IcebergTableProviderFactory::new())
            .with_table(create_taxi_table().await?)
            .with_table_option("iceberg.snapshot_id", "999")
            .build()
            .await
            .err()
            .expect("snapshot must exist");
        insta::assert_snapshot!(error.to_string(), @"Execution error: snapshot id 999 not found in table default.taxi");
        Ok(())
    }

    #[tokio::test]
    async fn rejects_schema_definitions_for_existing_iceberg_tables() -> Result<()> {
        let harness = IcebergTestHarness::builder()
            .with_iceberg_table_factory(IcebergTableProviderFactory::new())
            .with_table(create_taxi_table().await?)
            .build()
            .await?;
        let error = harness
            .query(&format!(
                "CREATE EXTERNAL TABLE invalid (id INT) STORED AS ICEBERG \
                 LOCATION '{}'",
                harness.table().metadata_location()?
            ))
            .await
            .unwrap_err();

        insta::assert_snapshot!(error.to_string(), @"This feature is not implemented: Currently we only support reading existing icebergs tables in external table command. To create new table, please use catalog provider.");

        Ok(())
    }

    fn id_batch(ids: Vec<i64>) -> RecordBatch {
        RecordBatch::try_from_iter([("id", Arc::new(Int64Array::from(ids)) as _)])
            .unwrap()
    }
}
