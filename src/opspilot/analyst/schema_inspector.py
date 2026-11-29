
from typing import Any

from opspilot.tools.dbhub_client import DBHubClient


class SchemaInspector:
    """Discovers database schema metadata through DBHub."""

    def __init__(self, db_client: DBHubClient) -> None:
        self.db_client = db_client

    async def get_tables(self) -> list[dict[str, Any]]:
        """Return all tables available in the business schema."""

        query = """
            SELECT
                table_name,
                table_type
            FROM information_schema.tables
            WHERE table_schema = 'business'
            ORDER BY table_name;
        """

        result = await self.db_client.execute_sql(query)

        if not result.get("success"):
            raise RuntimeError("Failed to retrieve database tables")

        statements = result.get("data", {}).get("statements", [])

        if not statements:
            return []

        return statements[0].get("rows", [])


    async def get_columns(
        self,
        table_name: str,
    ) -> list[dict[str, Any]]:
        """Return column metadata for a business table."""

        query = """
            SELECT
                column_name,
                data_type,
                is_nullable,
                column_default,
                ordinal_position
            FROM information_schema.columns
            WHERE table_schema = 'business'
              AND table_name = :table_name
            ORDER BY ordinal_position;
        """

        # Validate table name against discovered business tables.
        tables = await self.get_tables()
        allowed_tables = {
            table["table_name"] for table in tables
        }

        if table_name not in allowed_tables:
            raise ValueError(
                f"Unknown business table: {table_name}"
            )

        # DBHub execute_sql currently accepts SQL text and
        # does not expose parameter binding through this client.
        safe_table_name = table_name.replace("'", "''")

        query = query.replace(
            ":table_name",
            f"'{safe_table_name}'",
        )

        result = await self.db_client.execute_sql(query)

        if not result.get("success"):
            raise RuntimeError(
                f"Failed to retrieve columns for {table_name}"
            )

        statements = result.get("data", {}).get("statements", [])

        if not statements:
            return []

        return statements[0].get("rows", [])



    
    async def get_constraints(
        self,
        table_name: str,
    ) -> list[dict[str, Any]]:
        """Return primary and foreign key constraints."""

        tables = await self.get_tables()
        allowed_tables = {
            table["table_name"] for table in tables
        }

        if table_name not in allowed_tables:
            raise ValueError(
                f"Unknown business table: {table_name}"
            )

        query = f"""
            SELECT
                c.conname AS constraint_name,
                CASE c.contype
                    WHEN 'p' THEN 'PRIMARY KEY'
                    WHEN 'f' THEN 'FOREIGN KEY'
                END AS constraint_type,
                a.attname AS column_name,
                rn.nspname AS referenced_schema,
                rt.relname AS referenced_table,
                ra.attname AS referenced_column
            FROM pg_catalog.pg_constraint c
            JOIN pg_catalog.pg_class t
                ON c.conrelid = t.oid
            JOIN pg_catalog.pg_namespace n
                ON t.relnamespace = n.oid
            JOIN LATERAL unnest(c.conkey)
                WITH ORDINALITY AS key_cols(attnum, ord)
                ON TRUE
            JOIN pg_catalog.pg_attribute a
                ON a.attrelid = t.oid
                AND a.attnum = key_cols.attnum
            LEFT JOIN pg_catalog.pg_class rt
                ON c.confrelid = rt.oid
            LEFT JOIN pg_catalog.pg_namespace rn
                ON rt.relnamespace = rn.oid
            LEFT JOIN LATERAL unnest(c.confkey)
                WITH ORDINALITY AS ref_cols(attnum, ord)
                ON ref_cols.ord = key_cols.ord
            LEFT JOIN pg_catalog.pg_attribute ra
                ON ra.attrelid = rt.oid
                AND ra.attnum = ref_cols.attnum
            WHERE n.nspname = 'business'
              AND t.relname = '{table_name}'
              AND c.contype IN ('p', 'f')
            ORDER BY
                c.conname,
                key_cols.ord;
        """

        result = await self.db_client.execute_sql(query)

        if not result.get("success"):
            raise RuntimeError(
                f"Failed to retrieve constraints for {table_name}"
            )

        statements = result.get("data", {}).get("statements", [])

        if not statements:
            return []

        return statements[0].get("rows", [])


    async def get_schema(self) -> dict[str, Any]:
        """Return complete metadata for the business schema."""

        tables = await self.get_tables()

        schema_metadata = {
            "schema": "business",
            "tables": {}
        }

        for table in tables:
            table_name = table["table_name"]

            columns = await self.get_columns(table_name)
            constraints = await self.get_constraints(table_name)

            schema_metadata["tables"][table_name] = {
                "columns": columns,
                "constraints": constraints
            }

        return schema_metadata

