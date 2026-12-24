from unittest.mock import AsyncMock, Mock
import pytest
from opspilot.analyst.analysis_planner import AnalysisPlanner
from opspilot.analyst.nodes import create_plan_analysis_node
from opspilot.analyst.sql_generator import SQLQueryGenerator
from opspilot.analyst.nodes import create_generate_sql_node
from opspilot.analyst.nodes import create_final_response_node
from opspilot.analyst.schema_inspector import SchemaInspector
from opspilot.analyst.nodes import create_schema_discovery_node
from opspilot.analyst.sql_executor import SQLExecutor
from opspilot.analyst.nodes import create_execute_sql_node
from src.opspilot.analyst.nodes import create_visualization_node


@pytest.mark.asyncio
async def test_plan_analysis_node():
    planner = AsyncMock(spec=AnalysisPlanner)
    planner.plan.return_value = {
        "analysis_mode": "sql_only",
        "analysis_plan": "Calculate total revenue.",
        "visualization_required": False,
        "visualization_type": None,
    }

    node = create_plan_analysis_node(planner)

    result = await node({
        "question": "What is the total revenue?"
    })

    assert result == {
        "analysis_mode": "sql_only",
        "analysis_plan": "Calculate total revenue.",
        "visualization_required": False,
        "visualization_type": None,
        "visualization": None,
    }

    planner.plan.assert_awaited_once_with(
        "What is the total revenue?"
    )


@pytest.mark.asyncio
async def test_plan_analysis_node_rejects_empty_question():
    planner = AsyncMock(spec=AnalysisPlanner)
    node = create_plan_analysis_node(planner)

    with pytest.raises(ValueError, match="Business question cannot be empty"):
        await node({"question": "   "})

    planner.plan.assert_not_awaited()


@pytest.fixture
def mock_sql_generator():
    generator = Mock(spec=SQLQueryGenerator)
    generator.build_prompt.return_value = "Generate a SELECT query."
    return generator


@pytest.fixture
def mock_sql_llm():
    return AsyncMock()


@pytest.mark.asyncio
async def test_generate_sql_node(
    mock_sql_generator,
    mock_sql_llm,
):
    mock_sql_llm.generate.return_value = "SELECT COUNT(*) FROM public.orders;"

    node = create_generate_sql_node(
        sql_generator=mock_sql_generator,
        llm=mock_sql_llm,
    )

    state = {
        "question": "How many orders exist?",
        "schema": {
            "schema": "public",
            "tables": {"orders": {"columns": [{"column_name": "id", "data_type": "integer"}]}},
        },
    }

    result = await node(state)

    assert result["generated_sql"] == "SELECT COUNT(*) FROM public.orders;"
    assert result["sql_prompt"] == "Generate a SELECT query."

    mock_sql_generator.build_prompt.assert_called_once_with(
        question="How many orders exist?",
        schema=state["schema"],
    )
    mock_sql_llm.generate.assert_awaited_once_with(
        "Generate a SELECT query."
    )


@pytest.mark.asyncio
async def test_generate_sql_node_rejects_missing_schema(
    mock_sql_generator,
    mock_sql_llm,
):
    node = create_generate_sql_node(
        sql_generator=mock_sql_generator,
        llm=mock_sql_llm,
    )

    with pytest.raises(ValueError, match="Schema metadata"):
        await node({"question": "Show orders"})

    mock_sql_llm.generate.assert_not_awaited()


@pytest.mark.asyncio
async def test_generate_sql_node_rejects_empty_llm_response(
    mock_sql_generator,
    mock_sql_llm,
):
    mock_sql_llm.generate.return_value = "   "

    node = create_generate_sql_node(
        sql_generator=mock_sql_generator,
        llm=mock_sql_llm,
    )

    with pytest.raises(ValueError, match="empty response"):
        await node({
            "question": "Show orders",
            "schema": {"schema": "public", "tables": {"orders": {}}},
        })


@pytest.mark.asyncio
async def test_schema_discovery_node():
    inspector = AsyncMock(spec=SchemaInspector)
    expected_schema = {
        "schema": "business",
        "tables": {
            "orders": {
                "columns": [
                    {"column_name": "id", "data_type": "integer"}
                ],
                "constraints": [],
            }
        },
    }
    inspector.get_schema.return_value = expected_schema

    node = create_schema_discovery_node(inspector)

    result = await node({})

    assert result == {"schema": expected_schema}
    inspector.get_schema.assert_awaited_once()


@pytest.mark.asyncio
async def test_schema_discovery_node_rejects_empty_schema():
    inspector = AsyncMock(spec=SchemaInspector)
    inspector.get_schema.return_value = {
        "schema": "business",
        "tables": {},
    }

    node = create_schema_discovery_node(inspector)

    with pytest.raises(ValueError, match="empty or invalid"):
        await node({})


@pytest.mark.asyncio
async def test_schema_discovery_node_rejects_invalid_schema():
    inspector = AsyncMock(spec=SchemaInspector)
    inspector.get_schema.return_value = None

    node = create_schema_discovery_node(inspector)

    with pytest.raises(ValueError, match="empty or invalid"):
        await node({})



@pytest.mark.asyncio
async def test_execute_sql_node():
    executor = AsyncMock(spec=SQLExecutor)

    expected_result = {
        "success": True,
        "sql": "SELECT COUNT(*) FROM business.orders;",
        "columns": ["count"],
        "rows": [{"count": 250}],
        "row_count": 1,
        "returned_rows": 1,
        "truncated": False,
        "source_id": "opspilot",
    }

    executor.execute.return_value = expected_result

    node = create_execute_sql_node(executor)

    state = {
        "generated_sql": "SELECT COUNT(*) FROM business.orders;",
        "schema": {
            "schema": "business",
            "tables": {"orders": {}},
        },
    }

    result = await node(state)

    assert result == {"sql_result": expected_result}

    executor.execute.assert_awaited_once_with(
        sql=state["generated_sql"],
        schema=state["schema"],
    )


@pytest.mark.asyncio
async def test_execute_sql_node_rejects_missing_sql():
    executor = AsyncMock(spec=SQLExecutor)
    node = create_execute_sql_node(executor)

    with pytest.raises(ValueError, match="Generated SQL"):
        await node({
            "schema": {"schema": "business", "tables": {}},
        })

    executor.execute.assert_not_awaited()


@pytest.mark.asyncio
async def test_execute_sql_node_rejects_missing_schema():
    executor = AsyncMock(spec=SQLExecutor)
    node = create_execute_sql_node(executor)

    with pytest.raises(ValueError, match="Schema metadata"):
        await node({
            "generated_sql": "SELECT 1;",
        })

    executor.execute.assert_not_awaited()


@pytest.mark.asyncio
async def test_execute_sql_node_propagates_execution_error():
    executor = AsyncMock(spec=SQLExecutor)
    executor.execute.side_effect = RuntimeError("SQL validation failed")

    node = create_execute_sql_node(executor)

    with pytest.raises(RuntimeError, match="SQL validation failed"):
        await node({
            "generated_sql": "SELECT 1;",
            "schema": {"schema": "business", "tables": {}},
        })


from unittest.mock import Mock, patch

import pytest

from opspilot.analyst.python_sandbox import PythonSandbox
from opspilot.analyst.nodes import create_execute_python_node


@pytest.fixture
def mock_sandbox():
    return Mock(spec=PythonSandbox)


@pytest.mark.asyncio
async def test_execute_python_node(mock_sandbox):
    mock_sandbox.execute.return_value = {
        "success": True,
        "result": 750,
    }

    node = create_execute_python_node(mock_sandbox)

    state = {
        "python_code": "result = sum(row['revenue'] for row in data['rows'])",
        "sql_result": {
            "success": True,
            "columns": ["revenue"],
            "rows": [
                {"revenue": 250},
                {"revenue": 500},
            ],
        },
    }

    with patch("opspilot.analyst.nodes.asyncio.to_thread") as mock_to_thread:
        async def fake_to_thread(func, **kwargs):
            return func(**kwargs)

        mock_to_thread.side_effect = fake_to_thread

        result = await node(state)

    assert result == {
        "python_result": {
            "success": True,
            "result": 750,
        }
    }

    mock_sandbox.execute.assert_called_once_with(
        code=state["python_code"],
        data={
            "columns": ["revenue"],
            "rows": [
                {"revenue": 250},
                {"revenue": 500},
            ],
        },
    )


@pytest.mark.asyncio
async def test_execute_python_node_rejects_missing_code(mock_sandbox):
    node = create_execute_python_node(mock_sandbox)

    with pytest.raises(ValueError, match="Python analysis code"):
        await node({
            "sql_result": {
                "success": True,
                "columns": [],
                "rows": [],
            },
        })

    mock_sandbox.execute.assert_not_called()


@pytest.mark.asyncio
async def test_execute_python_node_rejects_failed_sql_result(mock_sandbox):
    node = create_execute_python_node(mock_sandbox)

    with pytest.raises(ValueError, match="SQL results"):
        await node({
            "python_code": "result = 1",
            "sql_result": {
                "success": False,
                "rows": [],
                "columns": [],
            },
        })

    mock_sandbox.execute.assert_not_called()


@pytest.mark.asyncio
async def test_execute_python_node_preserves_sandbox_failure(mock_sandbox):
    mock_sandbox.execute.return_value = {
        "success": False,
        "error": "Execution timed out",
    }

    node = create_execute_python_node(mock_sandbox)

    with patch("opspilot.analyst.nodes.asyncio.to_thread") as mock_to_thread:
        async def fake_to_thread(func, **kwargs):
            return func(**kwargs)

        mock_to_thread.side_effect = fake_to_thread

        result = await node({
            "python_code": "while True: pass",
            "sql_result": {
                "success": True,
                "columns": ["revenue"],
                "rows": [{"revenue": 100}],
            },
        })

    assert result["python_result"]["success"] is False
    assert result["python_result"]["error"] == "Execution timed out"


@pytest.mark.asyncio
async def test_generate_python_node(mock_sql_llm):
    from opspilot.analyst.nodes import create_generate_python_node

    mock_sql_llm.generate.return_value = "result = sum(row['revenue'] for row in data['rows'])"

    node = create_generate_python_node(mock_sql_llm)

    state = {
        "question": "What is the total revenue?",
        "analysis_plan": "Calculate the sum of revenue values.",
        "sql_result": {
            "success": True,
            "columns": ["revenue"],
            "rows": [{"revenue": 100}, {"revenue": 200}],
        },
    }

    result = await node(state)

    assert result["python_code"] == (
        "result = sum(row['revenue'] for row in data['rows'])"
    )
    assert "What is the total revenue?" in result["python_prompt"]
    assert 'data["rows"]' in result["python_prompt"]
    mock_sql_llm.generate.assert_called_once()


@pytest.mark.asyncio
async def test_generate_python_node_rejects_missing_question(mock_sql_llm):
    from opspilot.analyst.nodes import create_generate_python_node

    node = create_generate_python_node(mock_sql_llm)

    with pytest.raises(ValueError, match="Business question"):
        await node({
            "analysis_plan": "Calculate revenue",
            "sql_result": {"success": True, "columns": [], "rows": []},
        })

    mock_sql_llm.generate.assert_not_called()


@pytest.mark.asyncio
async def test_generate_python_node_rejects_missing_plan(mock_sql_llm):
    from opspilot.analyst.nodes import create_generate_python_node

    node = create_generate_python_node(mock_sql_llm)

    with pytest.raises(ValueError, match="Analysis plan"):
        await node({
            "question": "Calculate revenue",
            "sql_result": {"success": True, "columns": [], "rows": []},
        })

    mock_sql_llm.generate.assert_not_called()


@pytest.mark.asyncio
async def test_generate_python_node_rejects_invalid_sql_result(mock_sql_llm):
    from opspilot.analyst.nodes import create_generate_python_node

    node = create_generate_python_node(mock_sql_llm)

    with pytest.raises(ValueError, match="SQL results"):
        await node({
            "question": "Calculate revenue",
            "analysis_plan": "Sum revenue",
            "sql_result": {"success": False},
        })

    mock_sql_llm.generate.assert_not_called()


@pytest.mark.asyncio
async def test_generate_python_node_rejects_empty_response(mock_sql_llm):
    from opspilot.analyst.nodes import create_generate_python_node

    mock_sql_llm.generate.return_value = "   "
    node = create_generate_python_node(mock_sql_llm)

    with pytest.raises(ValueError, match="empty response"):
        await node({
            "question": "Calculate revenue",
            "analysis_plan": "Sum revenue",
            "sql_result": {"success": True, "columns": [], "rows": []},
        })


@pytest.mark.asyncio
async def test_generate_python_node_removes_markdown_fences(mock_sql_llm):
    from opspilot.analyst.nodes import create_generate_python_node

    mock_sql_llm.generate.return_value = (
        "```python\nresult = len(data['rows'])\n```"
    )

    node = create_generate_python_node(mock_sql_llm)

    result = await node({
        "question": "Count rows",
        "analysis_plan": "Count returned records",
        "sql_result": {"success": True, "columns": [], "rows": []},
    })

    assert result["python_code"] == "result = len(data['rows'])"



@pytest.mark.asyncio
async def test_final_response_sql_only():
    llm = Mock()
    llm.generate = AsyncMock(return_value="Total revenue was 5000.")

    node = create_final_response_node(llm)

    result = await node({
        "question": "What was the total revenue?",
        "analysis_mode": "sql_only",
        "sql_result": {
            "success": True,
            "rows": [{"total_revenue": 5000}],
        },
    })

    assert result["final_answer"] == "Total revenue was 5000."
    llm.generate.assert_awaited_once()

    prompt = llm.generate.await_args.args[0]
    assert "What was the total revenue?" in prompt
    assert "5000" in prompt


@pytest.mark.asyncio
async def test_final_response_sql_python():
    llm = Mock()
    llm.generate = AsyncMock(return_value="Average order value was 250.")

    node = create_final_response_node(llm)

    result = await node({
        "question": "Calculate the average order value.",
        "analysis_mode": "sql_python",
        "sql_result": {"success": True, "rows": []},
        "python_result": {
            "success": True,
            "result": {"average_order_value": 250},
        },
    })

    assert result["final_answer"] == "Average order value was 250."

    prompt = llm.generate.await_args.args[0]
    assert "average_order_value" in prompt
    assert "250" in prompt


@pytest.mark.asyncio
async def test_final_response_rejects_missing_question():
    llm = Mock()
    node = create_final_response_node(llm)

    with pytest.raises(ValueError, match="Business question"):
        await node({
            "analysis_mode": "sql_only",
            "sql_result": {"success": True},
        })


@pytest.mark.asyncio
async def test_final_response_rejects_failed_sql():
    llm = Mock()
    node = create_final_response_node(llm)

    with pytest.raises(ValueError, match="SQL results"):
        await node({
            "question": "Show revenue",
            "analysis_mode": "sql_only",
            "sql_result": {"success": False},
        })


@pytest.mark.asyncio
async def test_final_response_rejects_missing_python_results():
    llm = Mock()
    node = create_final_response_node(llm)

    with pytest.raises(ValueError, match="Python analysis results"):
        await node({
            "question": "Calculate average revenue",
            "analysis_mode": "sql_python",
            "sql_result": {"success": True},
        })


@pytest.mark.asyncio
async def test_final_response_rejects_empty_llm_response():
    llm = Mock()
    llm.generate = AsyncMock(return_value="   ")

    node = create_final_response_node(llm)

    with pytest.raises(ValueError, match="empty response"):
        await node({
            "question": "Show revenue",
            "analysis_mode": "sql_only",
            "sql_result": {"success": True, "rows": []},
        })

@pytest.mark.asyncio
async def test_final_response_includes_all_requested_statistics():
    llm = Mock()
    llm.generate = AsyncMock(
        return_value=(
            "Mean: 36857.22, Median: 34674.84, "
            "Standard deviation: 23502.63."
        )
    )

    node = create_final_response_node(llm)

    result = await node({
        "question": (
            "Calculate the mean, median, and standard deviation "
            "of total order value."
        ),
        "analysis_mode": "sql_only",
        "sql_result": {
            "success": True,
            "columns": [
                "mean_order_value",
                "median_order_value",
                "stddev_order_value",
            ],
            "rows": [{
                "mean_order_value": "36857.222120000000",
                "median_order_value": 34674.835,
                "stddev_order_value": "23502.62535193",
            }],
        },
    })

    assert result["final_answer"]
    assert "mean" in result["final_answer"].lower()
    assert "median" in result["final_answer"].lower()
    assert "standard deviation" in result["final_answer"].lower()

    prompt = llm.generate.await_args.args[0]

    assert "mean_order_value" in prompt
    assert "median_order_value" in prompt
    assert "stddev_order_value" in prompt

@pytest.mark.asyncio
async def test_generate_sql_node_includes_python_analysis_instructions(
    mock_sql_generator,
    mock_sql_llm,
):
    mock_sql_llm.generate.return_value = (
        "SELECT order_id, total_order_value FROM business.orders;"
    )

    node = create_generate_sql_node(
        sql_generator=mock_sql_generator,
        llm=mock_sql_llm,
    )

    state = {
        "question": "Identify outliers in order values using IQR.",
        "analysis_mode": "sql_python",
        "analysis_plan": (
            "Calculate Q1, Q3, IQR, lower and upper bounds, "
            "outlier count, and five largest outliers using Python."
        ),
        "schema": {
            "schema": "business",
            "tables": {"orders": {"columns": []}},
        },
    }

    result = await node(state)

    prompt = result["sql_prompt"]

    assert "DOWNSTREAM PYTHON ANALYSIS MODE" in prompt
    assert "SQL RESPONSIBILITY" in prompt
    assert "ANALYSIS PLAN" in prompt
    assert state["analysis_plan"] in prompt
    assert "Do not calculate final statistical summaries" in prompt
    assert result["generated_sql"] == (
        "SELECT order_id, total_order_value FROM business.orders;"
    )

    mock_sql_llm.generate.assert_awaited_once_with(prompt)

@pytest.mark.asyncio
async def test_generate_python_node_includes_sql_output_schema(mock_sql_llm):
    from opspilot.analyst.nodes import create_generate_python_node

    mock_sql_llm.generate.return_value = (
        "result = len(data['rows'])"
    )

    node = create_generate_python_node(mock_sql_llm)

    state = {
        "question": "Identify order value outliers using IQR.",
        "analysis_plan": (
            "Calculate Q1, Q3, IQR, bounds, and identify outliers."
        ),
        "sql_result": {
            "success": True,
            "columns": ["order_id", "total_order_value"],
            "rows": [
                {"order_id": 1, "total_order_value": "2500.50"},
                {"order_id": 2, "total_order_value": "3200.75"},
            ],
        },
    }

    result = await node(state)
    prompt = result["python_prompt"]

    assert "order_id" in prompt
    assert "total_order_value" in prompt
    assert "2500.50" in prompt
    assert "3200.75" in prompt
    assert "exact column names" in prompt.lower()
    assert "numeric strings" in prompt.lower()

    mock_sql_llm.generate.assert_awaited_once_with(prompt)

@pytest.mark.asyncio
async def test_execute_python_node_handles_empty_sql_results(mock_sandbox):
    node = create_execute_python_node(mock_sandbox)

    result = await node({
        "python_code": "result = len(data['rows'])",
        "sql_result": {
            "success": True,
            "columns": [],
            "rows": [],
        },
    })

    assert result["python_result"]["success"] is False
    assert "returned no rows" in result["python_result"]["error"]

    mock_sandbox.execute.assert_not_called()


import pytest
from unittest.mock import AsyncMock

from src.opspilot.analyst.nodes import create_visualization_node


def visualization_state(**overrides):
    state = {
        "question": "What is the revenue by region?",
        "visualization_required": True,
        "visualization_type": "bar",
        "sql_result": {
            "success": True,
            "columns": ["region", "revenue"],
            "rows": [
                {"region": "North", "revenue": 1000},
                {"region": "South", "revenue": 1500},
            ],
        },
    }
    state.update(overrides)
    return state


VALID_VISUALIZATION_JSON = """
{
    "title": "Revenue by Region",
    "description": "Revenue distribution across regions",
    "x_axis": {
        "field": "region",
        "label": "Region",
        "data_type": "category"
    },
    "y_axis": {
        "field": "revenue",
        "label": "Revenue",
        "data_type": "number"
    },
    "series": [],
    "config": {}
}
"""


@pytest.mark.asyncio
async def test_visualization_not_required():
    llm = AsyncMock()
    node = create_visualization_node(llm)

    result = await node(
        visualization_state(visualization_required=False)
    )

    assert result == {"visualization": None}
    llm.generate_json.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "sql_result",
    [
        None,
        "invalid",
        {},
        {"success": False},
    ],
)
async def test_visualization_skips_unavailable_sql_results(sql_result):
    llm = AsyncMock()
    node = create_visualization_node(llm)

    result = await node(
        visualization_state(sql_result=sql_result)
    )

    assert result == {"visualization": None}
    llm.generate_json.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "rows",
    [
        None,
        "invalid",
        [],
    ],
)
async def test_visualization_skips_invalid_or_empty_rows(rows):
    llm = AsyncMock()
    node = create_visualization_node(llm)

    sql_result = visualization_state()["sql_result"]
    sql_result["rows"] = rows

    result = await node(
        visualization_state(sql_result=sql_result)
    )

    assert result == {"visualization": None}
    llm.generate_json.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "columns",
    [
        None,
        "invalid",
        [],
    ],
)
async def test_visualization_skips_invalid_or_empty_columns(columns):
    llm = AsyncMock()
    node = create_visualization_node(llm)

    sql_result = visualization_state()["sql_result"]
    sql_result["columns"] = columns

    result = await node(
        visualization_state(sql_result=sql_result)
    )

    assert result == {"visualization": None}
    llm.generate_json.assert_not_called()


@pytest.mark.asyncio
async def test_visualization_generates_valid_chart():
    llm = AsyncMock()
    llm.generate_json.return_value = VALID_VISUALIZATION_JSON

    node = create_visualization_node(llm)
    result = await node(visualization_state())

    chart = result["visualization"]["charts"][0]

    assert chart["chart_type"] == "bar"
    assert chart["title"] == "Revenue by Region"
    assert chart["x_axis"]["field"] == "region"
    assert chart["y_axis"]["field"] == "revenue"
    assert chart["data"] == visualization_state()["sql_result"]["rows"]
    assert chart["series"] == []

    llm.generate_json.assert_awaited_once()


@pytest.mark.asyncio
async def test_visualization_parses_markdown_fenced_json():
    llm = AsyncMock()
    llm.generate_json.return_value = (
        "```json\n" + VALID_VISUALIZATION_JSON + "\n```"
    )

    node = create_visualization_node(llm)
    result = await node(visualization_state())

    assert result["visualization"] is not None
    assert result["visualization"]["charts"][0]["title"] == (
        "Revenue by Region"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response",
    [
        "",
        "   ",
        None,
        "not valid json",
        "```json\ninvalid json\n```",
    ],
)
async def test_visualization_handles_empty_or_malformed_response(response):
    llm = AsyncMock()
    llm.generate_json.return_value = response

    node = create_visualization_node(llm)
    result = await node(visualization_state())

    assert result == {"visualization": None}


@pytest.mark.asyncio
async def test_visualization_handles_invalid_chart_metadata():
    llm = AsyncMock()
    llm.generate_json.return_value = """
    {
        "description": "Missing required title",
        "x_axis": {
            "field": "region",
            "label": "Region"
        }
    }
    """

    node = create_visualization_node(llm)
    result = await node(visualization_state())

    assert result == {"visualization": None}


@pytest.mark.asyncio
async def test_visualization_rejects_unavailable_axis_field():
    llm = AsyncMock()
    llm.generate_json.return_value = VALID_VISUALIZATION_JSON.replace(
        '"field": "region"',
        '"field": "unknown_region"',
        1,
    )

    node = create_visualization_node(llm)
    result = await node(visualization_state())

    assert result == {"visualization": None}


@pytest.mark.asyncio
async def test_visualization_rejects_unavailable_series_field():
    llm = AsyncMock()
    llm.generate_json.return_value = """
    {
        "title": "Revenue by Region",
        "x_axis": {
            "field": "region",
            "label": "Region",
            "data_type": "category"
        },
        "y_axis": {
            "field": "revenue",
            "label": "Revenue",
            "data_type": "number"
        },
        "series": [
            {
                "field": "unknown_metric",
                "label": "Unknown Metric"
            }
        ]
    }
    """

    node = create_visualization_node(llm)
    result = await node(visualization_state())

    assert result == {"visualization": None}


@pytest.mark.asyncio
async def test_visualization_handles_llm_exception():
    llm = AsyncMock()
    llm.generate_json.side_effect = RuntimeError("LLM unavailable")

    node = create_visualization_node(llm)
    result = await node(visualization_state())

    assert result == {"visualization": None}
