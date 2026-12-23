import asyncio

import pytest

from opspilot.analyst.sql_executor import SQLExecutor


@pytest.fixture
def schema():
    return {
        "schema": "business",
        "tables": {
            "orders": {},
        },
    }


class FakeDBHubClient:
    """Mock DBHub client for executor tests."""

    def __init__(self, response):
        self.response = response
        self.executed_sql = None
        self.call_count = 0

    async def execute_sql(self, sql):
        self.executed_sql = sql
        self.call_count += 1
        return self.response


@pytest.fixture
def dbhub_response():
    return {
        "success": True,
        "data": {
            "statements": [
                {
                    "sql": "SELECT order_id FROM business.orders",
                    "rows": [
                        {"order_id": 1},
                        {"order_id": 2},
                        {"order_id": 3},
                    ],
                    "count": 3,
                }
            ],
            "source_id": "opspilot",
        },
    }


def test_successful_execution(schema, dbhub_response):
    client = FakeDBHubClient(dbhub_response)
    executor = SQLExecutor(client)

    result = asyncio.run(
        executor.execute(
            "SELECT order_id FROM business.orders",
            schema,
        )
    )

    assert result["success"] is True
    assert result["row_count"] == 3
    assert result["returned_rows"] == 3
    assert result["columns"] == ["order_id"]
    assert result["truncated"] is False
    assert result["source_id"] == "opspilot"


def test_executor_uses_validated_sql(schema, dbhub_response):
    client = FakeDBHubClient(dbhub_response)
    executor = SQLExecutor(client)

    asyncio.run(
        executor.execute(
            "SELECT order_id FROM business.orders",
            schema,
        )
    )

    assert "business.orders" in client.executed_sql


def test_rejects_invalid_sql_before_execution(schema, dbhub_response):
    client = FakeDBHubClient(dbhub_response)
    executor = SQLExecutor(client)

    with pytest.raises(ValueError):
        asyncio.run(
            executor.execute(
                "DELETE FROM business.orders",
                schema,
            )
        )

    assert client.call_count == 0


def test_result_row_limit(schema, dbhub_response):
    client = FakeDBHubClient(dbhub_response)
    executor = SQLExecutor(client, max_rows=2)

    result = asyncio.run(
        executor.execute(
            "SELECT order_id FROM business.orders",
            schema,
        )
    )

    assert len(result["rows"]) == 2
    assert result["row_count"] == 3
    assert result["returned_rows"] == 2
    assert result["truncated"] is True


def test_empty_result(schema):
    response = {
        "success": True,
        "data": {
            "statements": [
                {
                    "sql": "SELECT order_id FROM business.orders",
                    "rows": [],
                    "count": 0,
                }
            ],
            "source_id": "opspilot",
        },
    }

    client = FakeDBHubClient(response)
    executor = SQLExecutor(client)

    result = asyncio.run(
        executor.execute(
            "SELECT order_id FROM business.orders",
            schema,
        )
    )

    assert result["rows"] == []
    assert result["columns"] == []
    assert result["row_count"] == 0
    assert result["truncated"] is False


def test_rejects_unsuccessful_dbhub_response(schema):
    client = FakeDBHubClient({"success": False})
    executor = SQLExecutor(client)

    with pytest.raises(RuntimeError, match="unsuccessful"):
        asyncio.run(
            executor.execute(
                "SELECT order_id FROM business.orders",
                schema,
            )
        )


def test_rejects_invalid_dbhub_response(schema):
    client = FakeDBHubClient({"success": True})
    executor = SQLExecutor(client)

    with pytest.raises(RuntimeError, match="execution data"):
        asyncio.run(
            executor.execute(
                "SELECT order_id FROM business.orders",
                schema,
            )
        )


def test_rejects_invalid_max_rows():
    client = FakeDBHubClient({})

    with pytest.raises(ValueError, match="positive integer"):
        SQLExecutor(client, max_rows=0)

def test_rejects_inconsistent_row_count(schema):
    response = {
        "success": True,
        "data": {
            "statements": [
                {
                    "sql": "SELECT order_id FROM business.orders",
                    "rows": [
                        {"order_id": 1},
                        {"order_id": 2},
                    ],
                    "count": 3,
                }
            ]
        },
    }

    client = FakeDBHubClient(response)
    executor = SQLExecutor(client)

    with pytest.raises(RuntimeError, match="inconsistent row count"):
        asyncio.run(
            executor.execute(
                "SELECT order_id FROM business.orders",
                schema,
            )
        )