import asyncio
import pytest
from opspilot.analyst.pipeline import AnalystPipeline
from unittest.mock import Mock

class FakeDBHubClient:
    def __init__(self):
        self.executed_sql = None

    async def execute_sql(self, sql):
        self.executed_sql = sql

        return {
            "success": True,
            "data": {
                "statements": [
                    {
                        "sql": sql,
                        "rows": [
                            {"total_orders": 250}
                        ],
                        "count": 1,
                    }
                ],
                "source_id": "opspilot",
            },
        }


@pytest.fixture
def schema():
    return {
        "schema": "business",
        "tables": {
            "orders": {
                "columns": [
                    {"column_name": "order_id", "data_type": "integer"},
                ],
                "constraints": [],
            },
        },
    }


def test_pipeline_initialization():
    client = FakeDBHubClient()

    async def fake_generator(prompt):
        return "SELECT COUNT(*) AS total_orders FROM business.orders"

    pipeline = AnalystPipeline(client, fake_generator)

    assert pipeline.db_client is client
    assert pipeline.sql_generator is not None
    assert pipeline.sql_validator is not None
    assert pipeline.sql_executor is not None


def test_pipeline_rejects_empty_question():
    client = FakeDBHubClient()

    async def fake_generator(prompt):
        return "SELECT 1"

    pipeline = AnalystPipeline(client, fake_generator)

    with pytest.raises(ValueError, match="Business question"):
        asyncio.run(pipeline.run(""))


def test_pipeline_executes_generated_sql():
    client = FakeDBHubClient()

    async def fake_generator(prompt):
        assert "DATABASE SCHEMA:" in prompt
        assert "How many orders do we have?" in prompt

        return """
            SELECT COUNT(*) AS total_orders
            FROM business.orders
        """

    pipeline = AnalystPipeline(client, fake_generator)

    # Replace schema discovery with a deterministic test schema.
    async def fake_get_schema():
        return {
            "schema": "business",
            "tables": {
                "orders": {
                    "columns": [
                        {
                            "column_name": "order_id",
                            "data_type": "integer",
                        },
                    ],
                    "constraints": [],
                },
            },
        }

    pipeline.schema_inspector.get_schema = fake_get_schema

    result = asyncio.run(
        pipeline.run("How many orders do we have?")
    )

    assert result["success"] is True
    assert result["result"]["rows"][0]["total_orders"] == 250
    assert client.executed_sql is not None


def test_pipeline_rejects_unsafe_generated_sql():
    client = FakeDBHubClient()

    async def fake_generator(prompt):
        return "DELETE FROM business.orders"

    pipeline = AnalystPipeline(client, fake_generator)

    async def fake_get_schema():
        return {
            "schema": "business",
            "tables": {
                "orders": {
                    "columns": [
                        {
                            "column_name": "order_id",
                            "data_type": "integer",
                        },
                    ],
                    "constraints": [],
                },
            },
        }

    pipeline.schema_inspector.get_schema = fake_get_schema

    with pytest.raises(ValueError):
        asyncio.run(
            pipeline.run("Delete all orders")
        )

    assert client.executed_sql is None



def test_pipeline_runs_python_analysis():
    client = FakeDBHubClient()
    sandbox = Mock()

    sandbox.execute.return_value = {
        "success": True,
        "result": 750,
    }

    async def fake_generator(prompt):
        return "SELECT 1"

    pipeline = AnalystPipeline(
        client,
        fake_generator,
        python_sandbox=sandbox,
    )

    analysis_data = {
        "orders": [
            {"amount": 100},
            {"amount": 200},
            {"amount": 450},
        ]
    }

    result = pipeline.run_python_analysis(
        code="result = sum(row['amount'] for row in data['orders'])",
        data=analysis_data,
    )

    assert result == {
        "success": True,
        "result": 750,
    }

    sandbox.execute.assert_called_once_with(
        code="result = sum(row['amount'] for row in data['orders'])",
        data=analysis_data,
    )


def test_pipeline_rejects_non_dictionary_analysis_data():
    client = FakeDBHubClient()

    async def fake_generator(prompt):
        return "SELECT 1"

    pipeline = AnalystPipeline(client, fake_generator)

    with pytest.raises(
        ValueError,
        match="Analysis data must be a dictionary",
    ):
        pipeline.run_python_analysis(
            code="result = 1",
            data=[],
        )


def test_pipeline_propagates_python_sandbox_failure():
    client = FakeDBHubClient()
    sandbox = Mock()

    sandbox.execute.return_value = {
        "success": False,
        "error": "Execution timed out",
    }

    async def fake_generator(prompt):
        return "SELECT 1"

    pipeline = AnalystPipeline(
        client,
        fake_generator,
        python_sandbox=sandbox,
    )

    result = pipeline.run_python_analysis(
        code="while True: pass",
        data={},
    )

    assert result["success"] is False
    assert result["error"] == "Execution timed out"
