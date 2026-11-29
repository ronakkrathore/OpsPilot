import asyncio

import pytest

from opspilot.tools.dbhub_client import DBHubClient
from opspilot.analyst.schema_inspector import SchemaInspector


EXPECTED_TABLES = {
    "customers",
    "products",
    "orders",
    "order_items",
    "inventory",
    "returns",
}


@pytest.fixture
def run_with_inspector():
    """Run a test with a connected inspector in one async task."""

    def run(test_function):
        async def runner():
            client = DBHubClient()

            try:
                await client.connect()
                inspector = SchemaInspector(client)
                await test_function(inspector)
            finally:
                await client.disconnect()

        asyncio.run(runner())

    return run


def test_get_tables(run_with_inspector):
    async def check(inspector):
        tables = await inspector.get_tables()

        discovered_tables = {
            table["table_name"] for table in tables
        }

        assert discovered_tables == EXPECTED_TABLES

    run_with_inspector(check)


def test_get_columns(run_with_inspector):
    async def check(inspector):
        columns = await inspector.get_columns("customers")

        column_names = {
            column["column_name"] for column in columns
        }

        assert "customer_id" in column_names
        assert "full_name" in column_names
        assert "email" in column_names
        assert "signup_date" in column_names

    run_with_inspector(check)


def test_get_constraints(run_with_inspector):
    async def check(inspector):
        constraints = await inspector.get_constraints("orders")

        primary_keys = [
            c for c in constraints
            if c["constraint_type"] == "PRIMARY KEY"
        ]

        foreign_keys = [
            c for c in constraints
            if c["constraint_type"] == "FOREIGN KEY"
        ]

        assert any(
            c["column_name"] == "order_id"
            for c in primary_keys
        )

        assert any(
            c["column_name"] == "customer_id"
            and c["referenced_table"] == "customers"
            and c["referenced_column"] == "customer_id"
            for c in foreign_keys
        )

    run_with_inspector(check)


def test_get_schema(run_with_inspector):
    async def check(inspector):
        schema = await inspector.get_schema()

        assert schema["schema"] == "business"
        assert set(schema["tables"].keys()) == EXPECTED_TABLES

        for table in EXPECTED_TABLES:
            assert "columns" in schema["tables"][table]
            assert "constraints" in schema["tables"][table]
            assert len(schema["tables"][table]["columns"]) > 0

    run_with_inspector(check)


def test_get_columns_rejects_unknown_table(run_with_inspector):
    async def check(inspector):
        with pytest.raises(
            ValueError,
            match="Unknown business table"
        ):
            await inspector.get_columns("unknown_table")

    run_with_inspector(check)


def test_get_constraints_rejects_unknown_table(run_with_inspector):
    async def check(inspector):
        with pytest.raises(
            ValueError,
            match="Unknown business table"
        ):
            await inspector.get_constraints("unknown_table")

    run_with_inspector(check)