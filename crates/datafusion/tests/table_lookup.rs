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

//! Each query looks its tables up in the catalog afresh, so it sees the tables
//! other clients created or dropped, and the changes they made to a table's
//! schema, after the catalog was registered.

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::error::Error;
    use std::sync::Arc;

    use datafusion::arrow::util::pretty::pretty_format_batches;
    use datafusion::prelude::{SessionConfig, SessionContext};
    use iceberg::spec::{PrimitiveType, Type};
    use iceberg::transaction::{
        AddColumn, ApplyTransactionAction, Transaction, UpdateSchemaAction,
    };
    use iceberg::{NamespaceIdent, TableIdent};
    use iceberg_datafusion::IcebergCatalogProvider;
    use iceberg_datafusion_test_tools::FixtureCatalog;

    type Result<T> = std::result::Result<T, Box<dyn Error>>;

    /// Creates a catalog with the empty namespace `ns`. Returns a session with
    /// the catalog registered as `c`, and another client of the same catalog.
    async fn setup() -> Result<(Session, OtherClient)> {
        let fixtures = FixtureCatalog::try_new().await?;
        fixtures
            .catalog()
            .create_namespace(&NamespaceIdent::new("ns".to_string()), HashMap::new())
            .await?;
        Ok((Session::new(&fixtures).await?, OtherClient { fixtures }))
    }

    /// A DataFusion session with the catalog registered as `c`.
    struct Session {
        ctx: SessionContext,
    }

    impl Session {
        async fn new(fixtures: &FixtureCatalog) -> Result<Self> {
            let ctx = SessionContext::new_with_config(
                SessionConfig::new().with_information_schema(true),
            );
            let provider = IcebergCatalogProvider::catalog_builder(fixtures.catalog())
                .build()
                .await?;
            ctx.register_catalog("c", Arc::new(provider));
            Ok(Self { ctx })
        }

        async fn sql(&self, sql: &str) -> Result<String> {
            let batches = self.ctx.sql(sql).await?.collect().await?;
            Ok(pretty_format_batches(&batches)?.to_string())
        }
    }

    /// Another client of the catalog, changing it as another engine would,
    /// without the session knowing.
    struct OtherClient {
        fixtures: FixtureCatalog,
    }

    impl OtherClient {
        async fn update_schema(
            &self,
            change: impl FnOnce(UpdateSchemaAction) -> UpdateSchemaAction,
        ) -> Result<()> {
            let ident = TableIdent::from_strs(["ns", "t"])?;
            let catalog = self.fixtures.catalog();
            let table = catalog.load_table(&ident).await?;
            let tx = Transaction::new(&table);
            change(tx.update_schema())
                .apply(tx)?
                .commit(catalog.as_ref())
                .await?;
            Ok(())
        }

        async fn drop_namespace(&self, name: &str) -> Result<()> {
            let namespace = NamespaceIdent::new(name.to_string());
            self.fixtures.catalog().drop_namespace(&namespace).await?;
            Ok(())
        }

        /// Runs `sql` in a session of its own, started now.
        async fn sql(&self, sql: &str) -> Result<String> {
            Session::new(&self.fixtures).await?.sql(sql).await
        }
    }

    #[tokio::test]
    async fn inserts_into_a_column_another_client_added() -> Result<()> {
        let (session, other_client) = setup().await?;
        session
            .sql("CREATE TABLE c.ns.t (id INT NOT NULL, name VARCHAR NOT NULL)")
            .await?;
        session.sql("INSERT INTO c.ns.t VALUES (1, 'a')").await?;

        other_client
            .update_schema(|schema| {
                schema.add_column(AddColumn::optional(
                    "email",
                    Type::Primitive(PrimitiveType::String),
                ))
            })
            .await?;

        session
            .sql("INSERT INTO c.ns.t (id, name) VALUES (2, 'b')")
            .await?;
        session
            .sql("INSERT INTO c.ns.t VALUES (3, 'c', 'c@example.com')")
            .await?;
        let rows = session.sql("SELECT * FROM c.ns.t ORDER BY id").await?;
        insta::assert_snapshot!(rows, @r"
    +----+------+---------------+
    | id | name | email         |
    +----+------+---------------+
    | 1  | a    |               |
    | 2  | b    |               |
    | 3  | c    | c@example.com |
    +----+------+---------------+
    ");

        Ok(())
    }

    /// Dropping a column and adding it back is how a column's type is changed
    /// when the change isn't an allowed promotion.
    #[tokio::test]
    async fn reads_a_column_another_client_dropped_and_added_back() -> Result<()> {
        let (session, other_client) = setup().await?;
        session
            .sql("CREATE TABLE c.ns.t (id INT NOT NULL, price DOUBLE NOT NULL)")
            .await?;
        session.sql("INSERT INTO c.ns.t VALUES (1, 1.5)").await?;

        other_client
            .update_schema(|schema| schema.delete_column("price"))
            .await?;
        other_client
            .update_schema(|schema| {
                schema.add_column(AddColumn::optional(
                    "price",
                    Type::Primitive(PrimitiveType::Decimal {
                        precision: 10,
                        scale: 2,
                    }),
                ))
            })
            .await?;
        other_client
            .sql("INSERT INTO c.ns.t VALUES (2, 2.25)")
            .await?;

        let rows = session
            .sql("SELECT *, price * 2 AS doubled FROM c.ns.t ORDER BY id")
            .await?;
        insta::assert_snapshot!(rows, @r"
    +----+-------+---------+
    | id | price | doubled |
    +----+-------+---------+
    | 1  |       |         |
    | 2  | 2.25  | 4.50    |
    +----+-------+---------+
    ");
        let nulls = session
            .sql("SELECT count(*) AS nulls FROM c.ns.t WHERE price IS NULL")
            .await?;
        insta::assert_snapshot!(nulls, @r"
    +-------+
    | nulls |
    +-------+
    | 1     |
    +-------+
    ");

        Ok(())
    }

    #[tokio::test]
    async fn uses_a_table_another_client_created() -> Result<()> {
        let (session, other_client) = setup().await?;
        other_client
            .sql("CREATE TABLE c.ns.t (id INT NOT NULL)")
            .await?;
        other_client.sql("INSERT INTO c.ns.t VALUES (1)").await?;

        let error = session
            .sql("CREATE TABLE c.ns.t (id INT NOT NULL)")
            .await
            .unwrap_err();
        insta::assert_snapshot!(error.to_string(), @"Execution error: Table 'c.ns.t' already exists");
        session
            .sql("CREATE TABLE IF NOT EXISTS c.ns.t (id INT NOT NULL)")
            .await?;

        // Row 1 shows that `IF NOT EXISTS` left the table alone.
        session.sql("INSERT INTO c.ns.t VALUES (2)").await?;
        let rows = session.sql("SELECT * FROM c.ns.t ORDER BY id").await?;
        insta::assert_snapshot!(rows, @r"
    +----+
    | id |
    +----+
    | 1  |
    | 2  |
    +----+
    ");
        let snapshots = session
            .sql("SELECT count(*) AS snapshots FROM c.ns.\"t$snapshots\"")
            .await?;
        insta::assert_snapshot!(snapshots, @r"
    +-----------+
    | snapshots |
    +-----------+
    | 2         |
    +-----------+
    ");

        Ok(())
    }

    /// `DROP TABLE` looks the table up, then deregisters it and reports success
    /// whatever deregistering returned, so the drop has to find the table in
    /// the catalog too or it would drop nothing.
    #[tokio::test]
    async fn drops_a_table_another_client_created() -> Result<()> {
        let (session, other_client) = setup().await?;
        other_client
            .sql("CREATE TABLE c.ns.t (id INT NOT NULL)")
            .await?;

        session.sql("DROP TABLE c.ns.t").await?;
        let error = other_client.sql("SELECT * FROM c.ns.t").await.unwrap_err();
        insta::assert_snapshot!(error.to_string(), @"Error during planning: table 'c.ns.t' not found");

        Ok(())
    }

    #[tokio::test]
    async fn forgets_a_table_another_client_dropped() -> Result<()> {
        let (session, other_client) = setup().await?;
        session
            .sql("CREATE TABLE c.ns.kept (id INT NOT NULL)")
            .await?;
        session
            .sql("CREATE TABLE c.ns.dropped (id INT NOT NULL)")
            .await?;
        session.sql("INSERT INTO c.ns.dropped VALUES (1)").await?;
        other_client.sql("DROP TABLE c.ns.dropped").await?;

        // Listing columns looks up every listed table, `dropped` included.
        let columns = session
            .sql(
                "SELECT table_name, column_name, data_type \
                 FROM information_schema.columns \
                 WHERE table_schema = 'ns' \
                 ORDER BY table_name, column_name",
            )
            .await?;
        insta::assert_snapshot!(columns, @r"
    +------------+-------------+-----------+
    | table_name | column_name | data_type |
    +------------+-------------+-----------+
    | kept       | id          | Int32     |
    +------------+-------------+-----------+
    ");
        let error = session.sql("SELECT * FROM c.ns.dropped").await.unwrap_err();
        insta::assert_snapshot!(error.to_string(), @"Error during planning: table 'c.ns.dropped' not found");
        let error = session.sql("DROP TABLE c.ns.dropped").await.unwrap_err();
        insta::assert_snapshot!(error.to_string(), @"Execution error: Table 'c.ns.dropped' doesn't exist.");
        session.sql("DROP TABLE IF EXISTS c.ns.dropped").await?;

        session
            .sql("CREATE TABLE c.ns.dropped (id INT NOT NULL)")
            .await?;
        let rows = session
            .sql("SELECT count(*) AS n FROM c.ns.dropped")
            .await?;
        insta::assert_snapshot!(rows, @r"
    +---+
    | n |
    +---+
    | 0 |
    +---+
    ");

        Ok(())
    }

    #[tokio::test]
    async fn forgets_a_namespace_another_client_dropped() -> Result<()> {
        let (session, other_client) = setup().await?;
        session.sql("CREATE TABLE c.ns.t (id INT NOT NULL)").await?;
        other_client.sql("DROP TABLE c.ns.t").await?;
        other_client.drop_namespace("ns").await?;

        let error = session.sql("SELECT * FROM c.ns.t").await.unwrap_err();
        insta::assert_snapshot!(error.to_string(), @"Error during planning: table 'c.ns.t' not found");
        let tables = session
            .sql("SELECT count(*) AS n FROM information_schema.tables WHERE table_schema = 'ns'")
            .await?;
        insta::assert_snapshot!(tables, @r"
    +---+
    | n |
    +---+
    | 0 |
    +---+
    ");

        Ok(())
    }

    #[tokio::test]
    async fn refuses_to_create_a_table_named_like_a_metadata_table() -> Result<()> {
        let (session, other_client) = setup().await?;

        let error = session
            .sql("CREATE TABLE c.ns.\"t$snapshots\" (id INT NOT NULL)")
            .await
            .unwrap_err();
        insta::assert_snapshot!(error.to_string(), @"Error during planning: Iceberg table name t$snapshots can't contain '$', which marks a metadata table");
        let namespace = NamespaceIdent::new("ns".to_string());
        let tables = other_client
            .fixtures
            .catalog()
            .list_tables(&namespace)
            .await?;
        assert!(tables.is_empty(), "{tables:?}");

        Ok(())
    }

    /// The catalog has no table named `t$snapshots`, and `DROP TABLE` reports
    /// success when deregistering finds nothing, so this must be refused.
    /// DataFusion's `drop_table` replaces any error from deregistering with
    /// "doesn't exist", so the message is DataFusion's, not the `$` check's.
    #[tokio::test]
    async fn refuses_to_drop_a_metadata_table() -> Result<()> {
        let (session, _) = setup().await?;
        session.sql("CREATE TABLE c.ns.t (id INT NOT NULL)").await?;

        let error = session
            .sql("DROP TABLE c.ns.\"t$snapshots\"")
            .await
            .unwrap_err();
        insta::assert_snapshot!(error.to_string(), @"Execution error: Table 'c.ns.t$snapshots' doesn't exist.");

        Ok(())
    }

    #[tokio::test]
    async fn refuses_ctas_when_first_partition_is_empty_and_later_has_rows() -> Result<()>
    {
        let (session, other_client) = setup().await?;

        let single_partition_error = session
            .sql("CREATE TABLE c.ns.u AS VALUES (1), (2)")
            .await
            .unwrap_err();
        let multi_partition_error = session
            .sql(
                "CREATE TABLE c.ns.t AS \
                 SELECT id FROM (VALUES (1)) t(id) WHERE id > 1 \
                 UNION ALL \
                 SELECT 2",
            )
            .await
            .unwrap_err();
        assert_eq!(
            multi_partition_error.to_string(),
            single_partition_error.to_string(),
        );
        insta::assert_snapshot!(
            multi_partition_error.to_string(),
            @"Execution error: register_table does not support tables with data."
        );

        let namespace = NamespaceIdent::new("ns".to_string());
        let tables = other_client
            .fixtures
            .catalog()
            .list_tables(&namespace)
            .await?;
        assert!(tables.is_empty(), "{tables:?}");

        Ok(())
    }

    #[tokio::test]
    async fn allows_empty_multi_partition_ctas() -> Result<()> {
        let (session, _) = setup().await?;

        session
            .sql(
                "CREATE TABLE c.ns.t AS \
                 SELECT id FROM (VALUES (1)) t(id) WHERE id > 1 \
                 UNION ALL \
                 SELECT id FROM (VALUES (2)) t(id) WHERE id > 2",
            )
            .await?;

        let rows = session.sql("SELECT count(*) AS n FROM c.ns.t").await?;
        insta::assert_snapshot!(rows, @r"
    +---+
    | n |
    +---+
    | 0 |
    +---+
    ");

        Ok(())
    }
}
