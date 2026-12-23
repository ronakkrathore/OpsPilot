import asyncio
import pytest

from opspilot.analyst.schema_inspector import SchemaInspector
from opspilot.analyst.sql_executor import SQLExecutor
from opspilot.tools.dbhub_client import DBHubClient


@pytest.fixture
def run_with_executor():
    def run(test_function):
        async def runner():
            client = DBHubClient()

            try:
                await client.connect()

                inspector = SchemaInspector(client)
                schema = await inspector.get_schema()

                executor = SQLExecutor(client)

                await test_function(executor, schema)

            finally:
                await client.disconnect()

        asyncio.run(runner())

    return run


def test_execute_real_select(run_with_executor):
    async def check(executor, schema):
        result = await executor.execute(
            """
            SELECT order_id, status
            FROM business.orders
            ORDER BY order_id
            LIMIT 5
            """,
            schema,
        )

        assert result["success"] is True
        assert result["returned_rows"] == 5
        assert result["row_count"] == 5
        assert "order_id" in result["columns"]
        assert "status" in result["columns"]

    run_with_executor(check)


def test_execute_empty_result(run_with_executor):
    async def check(executor, schema):
        result = await executor.execute(
            """
            SELECT order_id, status
            FROM business.orders
            WHERE 1 = 0
            """,
            schema,
        )

        assert result["success"] is True
        assert result["rows"] == []
        assert result["row_count"] == 0
        assert result["returned_rows"] == 0
        assert result["columns"] == []

    run_with_executor(check)


def test_reject_write_query_before_execution(run_with_executor):
    async def check(executor, schema):
        with pytest.raises(ValueError):
            await executor.execute(
                "DELETE FROM business.orders",
                schema,
            )

    run_with_executor(check)

def test_execute_respects_application_row_limit(run_with_executor):
    async def check(executor, schema):
        limited_executor = SQLExecutor(
            executor.db_client,
            max_rows=2,
        )

        result = await limited_executor.execute(
            """
            SELECT order_id
            FROM business.orders
            ORDER BY order_id
            LIMIT 5
            """,
            schema,
        )

        assert result["row_count"] == 5
        assert result["returned_rows"] == 2
        assert len(result["rows"]) == 2
        assert result["truncated"] is True

    run_with_executor(check)