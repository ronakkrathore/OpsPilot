import pytest
from opspilot.analyst.graph import route_after_planning
from unittest.mock import Mock, AsyncMock
from opspilot.analyst.analysis_planner import AnalysisPlanner
from opspilot.analyst.python_sandbox import PythonSandbox
from opspilot.analyst.schema_inspector import SchemaInspector
from opspilot.analyst.sql_executor import SQLExecutor
from opspilot.analyst.sql_generator import SQLQueryGenerator
from opspilot.analyst.graph import build_analyst_graph
from opspilot.analyst.graph import route_after_sql_execution
from opspilot.analyst.graph import route_after_sql_success
from opspilot.analyst.graph import route_after_sql_failure
from opspilot.analyst.graph import prepare_sql_retry
from opspilot.analyst.graph import route_after_python_execution

def test_route_after_planning_sql_only():
    state = {
        "analysis_mode": "sql_only",
    }

    assert route_after_planning(state) == "sql_only"


def test_route_after_planning_sql_python():
    state = {
        "analysis_mode": "sql_python",
    }

    assert route_after_planning(state) == "sql_python"


def test_route_after_planning_rejects_missing_mode():
    with pytest.raises(ValueError, match="Invalid or missing analysis mode"):
        route_after_planning({})


def test_route_after_planning_rejects_invalid_mode():
    with pytest.raises(ValueError, match="Invalid or missing analysis mode"):
        route_after_planning({
            "analysis_mode": "invalid",
        })

def test_build_analyst_graph():
    schema_inspector = Mock(spec=SchemaInspector)
    planner = Mock(spec=AnalysisPlanner)
    sql_generator = Mock(spec=SQLQueryGenerator)
    sql_executor = Mock(spec=SQLExecutor)
    python_sandbox = Mock(spec=PythonSandbox)
    llm = Mock()

    graph = build_analyst_graph(
        schema_inspector=schema_inspector,
        planner=planner,
        sql_generator=sql_generator,
        sql_executor=sql_executor,
        python_sandbox=python_sandbox,
        llm=llm,
    )

    assert graph is not None
    assert hasattr(graph, "ainvoke")


@pytest.mark.asyncio
async def test_analyst_graph_sql_only_execution():
    schema_inspector = Mock(spec=SchemaInspector)
    schema_inspector.get_schema = AsyncMock(return_value={
        "schema": "business",
        "tables": {
            "orders": {
                "columns": [
                    {"name": "order_id", "data_type": "integer"},
                    {"name": "amount", "data_type": "numeric"},
                ],
                "constraints": [],
            },
        },
    })

    planner = Mock(spec=AnalysisPlanner)
    planner.plan = AsyncMock(return_value={
        "analysis_mode": "sql_only",
        "analysis_plan": "Calculate total order revenue.",
        "visualization_required": False,
        "visualization_type": None,
    })

    sql_generator = Mock(spec=SQLQueryGenerator)
    sql_generator.build_prompt.return_value = "Generate SQL for total revenue."

    llm = Mock()
    llm.generate = AsyncMock(
        side_effect=[
            "SELECT SUM(amount) AS total_revenue FROM business.orders;",
            "Total revenue was 5000.",
        ]
    )

    sql_executor = Mock(spec=SQLExecutor)
    sql_executor.execute = AsyncMock(return_value={
        "success": True,
        "columns": ["total_revenue"],
        "rows": [{"total_revenue": 1500}],
        "row_count": 1,
        "returned_rows": 1,
        "truncated": False,
        "source_id": "opspilot",
    })

    python_sandbox = Mock(spec=PythonSandbox)

    graph = build_analyst_graph(
        schema_inspector=schema_inspector,
        planner=planner,
        sql_generator=sql_generator,
        sql_executor=sql_executor,
        python_sandbox=python_sandbox,
        llm=llm,
    )

    result = await graph.ainvoke({
        "question": "What is the total order revenue?",
    })

    assert result["analysis_mode"] == "sql_only"
    assert result["generated_sql"].startswith("SELECT")
    assert result["sql_result"]["success"] is True
    assert result["sql_result"]["rows"] == [
        {"total_revenue": 1500}
    ]
    assert result["final_answer"] == "Total revenue was 5000."

    schema_inspector.get_schema.assert_awaited_once()
    planner.plan.assert_awaited_once()
    sql_executor.execute.assert_awaited_once()

    # Python analysis must be skipped.
    python_sandbox.execute.assert_not_called()


@pytest.mark.asyncio
async def test_analyst_graph_sql_python_execution():
    schema_inspector = Mock(spec=SchemaInspector)
    schema_inspector.get_schema = AsyncMock(return_value={
        "schema": "business",
        "tables": {
            "orders": {
                "columns": [
                    {"name": "amount", "data_type": "numeric"},
                ],
                "constraints": [],
            },
        },
    })

    planner = Mock(spec=AnalysisPlanner)
    planner.plan = AsyncMock(return_value={
        "analysis_mode": "sql_python",
        "analysis_plan": "Calculate the average and standard deviation of order amounts.",
        "visualization_required": False,
        "visualization_type": None,
    })

    sql_generator = Mock(spec=SQLQueryGenerator)
    sql_generator.build_prompt.return_value = "Generate SQL for order amounts."

    llm = Mock()
    llm.generate = AsyncMock(
        side_effect=[
            "SELECT AVG(amount) AS average_revenue FROM business.orders;",
            "result = 200",
            "The average revenue was 200.",
        ]
    )

    sql_executor = Mock(spec=SQLExecutor)
    sql_executor.execute = AsyncMock(return_value={
        "success": True,
        "columns": ["amount"],
        "rows": [
            {"amount": 100},
            {"amount": 200},
            {"amount": 300},
        ],
        "row_count": 3,
        "returned_rows": 3,
        "truncated": False,
        "source_id": "opspilot",
    })

    python_sandbox = Mock(spec=PythonSandbox)
    python_sandbox.execute.return_value = {
        "success": True,
        "result": 200,
    }

    graph = build_analyst_graph(
        schema_inspector=schema_inspector,
        planner=planner,
        sql_generator=sql_generator,
        sql_executor=sql_executor,
        python_sandbox=python_sandbox,
        llm=llm,
    )

    result = await graph.ainvoke({
        "question": "Calculate the average order amount using Python.",
    })

    assert result["analysis_mode"] == "sql_python"
    assert result["sql_result"]["success"] is True
    assert result["python_code"].startswith("result =")
    assert result["python_result"]["success"] is True
    assert result["python_result"]["result"] == 200
    assert result["final_answer"] == "The average revenue was 200."

    assert llm.generate.await_count == 3
    sql_executor.execute.assert_awaited_once()
    python_sandbox.execute.assert_called_once()

@pytest.mark.asyncio
async def test_analyst_graph_handles_python_execution_failure():
    schema_inspector = Mock(spec=SchemaInspector)
    schema_inspector.get_schema = AsyncMock(return_value={
        "schema": "business",
        "tables": {
            "orders": {
                "columns": [{"name": "amount", "data_type": "numeric"}],
                "constraints": [],
            },
        },
    })

    planner = Mock(spec=AnalysisPlanner)
    planner.plan = AsyncMock(return_value={
        "analysis_mode": "sql_python",
        "analysis_plan": "Calculate average order amount.",
        "visualization_required": False,
        "visualization_type": None,
    })

    sql_generator = Mock(spec=SQLQueryGenerator)
    sql_generator.build_prompt.return_value = "Generate SQL."

    llm = Mock()
    llm.generate = AsyncMock(
        side_effect=[
            "SELECT amount FROM business.orders;",
            "result = sum(row['amount'] for row in data['rows'])",
        ]
    )

    sql_executor = Mock(spec=SQLExecutor)
    sql_executor.execute = AsyncMock(return_value={
        "success": True,
        "columns": ["amount"],
        "rows": [{"amount": 100}, {"amount": 200}],
        "row_count": 2,
        "returned_rows": 2,
        "truncated": False,
        "source_id": "opspilot",
    })

    python_sandbox = Mock(spec=PythonSandbox)
    python_sandbox.execute.return_value = {
        "success": False,
        "error": "Execution timed out",
    }

    graph = build_analyst_graph(
        schema_inspector=schema_inspector,
        planner=planner,
        sql_generator=sql_generator,
        sql_executor=sql_executor,
        python_sandbox=python_sandbox,
        llm=llm,
    )

    result = await graph.ainvoke({
        "question": "Calculate the total order amount using Python.",
    })

    assert result["python_result"]["success"] is False
    assert "Python analysis failed" in result["final_answer"]
    assert "Execution timed out" in result["final_answer"]

    llm.generate.assert_awaited()
    sql_executor.execute.assert_awaited_once()
    python_sandbox.execute.assert_called_once()

def test_route_after_sql_execution_success():
    state = {
        "sql_result": {
            "success": True,
            "rows": [{"total_revenue": 5000}],
        }
    }

    assert route_after_sql_execution(state) == "success"


def test_route_after_sql_execution_failure():
    state = {
        "sql_result": {
            "success": False,
            "error": "SQL execution failed",
        }
    }

    assert route_after_sql_execution(state) == "retry"


def test_route_after_sql_execution_invalid_result():
    state = {"sql_result": None}

    assert route_after_sql_execution(state) == "retry"

def test_route_after_sql_success_sql_only():
    assert route_after_sql_success({
        "analysis_mode": "sql_only",
    }) == "sql_only"


def test_route_after_sql_success_sql_python():
    assert route_after_sql_success({
        "analysis_mode": "sql_python",
    }) == "sql_python"


def test_route_after_sql_success_invalid_mode():
    assert route_after_sql_success({
        "analysis_mode": "invalid",
    }) == "error"

def test_route_after_sql_failure_allows_first_retry():
    assert route_after_sql_failure({"retry_count": 0}) == "retry"


def test_route_after_sql_failure_allows_second_retry():
    assert route_after_sql_failure({"retry_count": 1}) == "retry"


def test_route_after_sql_failure_stops_after_max_retries():
    assert route_after_sql_failure({"retry_count": 2}) == "error"


def test_route_after_sql_failure_rejects_invalid_retry_count():
    assert route_after_sql_failure({"retry_count": -1}) == "error"
    assert route_after_sql_failure({"retry_count": "invalid"}) == "error"

def test_prepare_sql_retry_increments_count_and_preserves_error():
    state = {
        "retry_count": 0,
        "sql_result": {
            "success": False,
            "error": "column does not exist",
        },
    }

    result = prepare_sql_retry(state)

    assert result["retry_count"] == 1
    assert result["error"] == "column does not exist"


def test_prepare_sql_retry_handles_missing_sql_result():
    result = prepare_sql_retry({
        "retry_count": 1,
    })

    assert result["retry_count"] == 2
    assert result["error"] == "SQL execution returned an invalid result"


def test_prepare_sql_retry_rejects_invalid_retry_count():
    with pytest.raises(ValueError, match="Invalid SQL retry count"):
        prepare_sql_retry({
            "retry_count": -1,
        })

@pytest.mark.asyncio
async def test_analyst_graph_retries_failed_sql_execution():
    schema_inspector = Mock(spec=SchemaInspector)
    schema_inspector.get_schema = AsyncMock(return_value={
        "schema": "business",
        "tables": {
            "orders": {
                "columns": [
                    {"name": "amount", "data_type": "numeric"},
                ],
                "constraints": [],
            },
        },
    })

    planner = Mock(spec=AnalysisPlanner)
    planner.plan = AsyncMock(return_value={
        "analysis_mode": "sql_only",
        "analysis_plan": "Calculate total order revenue.",
        "visualization_required": False,
        "visualization_type": None,
    })

    sql_generator = Mock(spec=SQLQueryGenerator)
    sql_generator.build_prompt.return_value = "Generate SQL."

    llm = Mock()
    llm.generate = AsyncMock(side_effect=[
        "SELECT SUM(invalid_column) FROM business.orders;",
        "SELECT SUM(amount) FROM business.orders;",
        "Total revenue is 1500.",
    ])

    sql_executor = Mock(spec=SQLExecutor)
    sql_executor.execute = AsyncMock(side_effect=[
        {
            "success": False,
            "error": "column invalid_column does not exist",
        },
        {
            "success": True,
            "columns": ["sum"],
            "rows": [{"sum": 1500}],
            "row_count": 1,
            "returned_rows": 1,
            "truncated": False,
            "source_id": "opspilot",
        },
    ])

    python_sandbox = Mock(spec=PythonSandbox)

    graph = build_analyst_graph(
        schema_inspector=schema_inspector,
        planner=planner,
        sql_generator=sql_generator,
        sql_executor=sql_executor,
        python_sandbox=python_sandbox,
        llm=llm,
    )

    result = await graph.ainvoke({
        "question": "What is the total order revenue?",
    })

    assert result["retry_count"] == 1
    assert result["sql_result"]["success"] is True
    assert result["generated_sql"].startswith("SELECT SUM(amount)")
    assert result["final_answer"] == "Total revenue is 1500."

    assert sql_executor.execute.await_count == 2
    assert llm.generate.await_count == 3

    # Verify the second SQL-generation prompt contains the previous error.
    second_prompt = llm.generate.await_args_list[1].args[0]
    assert "column invalid_column does not exist" in second_prompt

@pytest.mark.asyncio
async def test_analyst_graph_stops_after_max_sql_retries():
    schema_inspector = Mock(spec=SchemaInspector)
    schema_inspector.get_schema = AsyncMock(return_value={
        "schema": "business",
        "tables": {
            "orders": {
                "columns": [
                    {"name": "amount", "data_type": "numeric"},
                ],
                "constraints": [],
            },
        },
    })

    planner = Mock(spec=AnalysisPlanner)
    planner.plan = AsyncMock(return_value={
        "analysis_mode": "sql_only",
        "analysis_plan": "Calculate total order revenue.",
        "visualization_required": False,
        "visualization_type": None,
    })

    sql_generator = Mock(spec=SQLQueryGenerator)
    sql_generator.build_prompt.return_value = "Generate SQL."

    llm = Mock()
    llm.generate = AsyncMock(side_effect=[
        "SELECT invalid_column FROM business.orders;",
        "SELECT another_invalid_column FROM business.orders;",
        "SELECT still_invalid FROM business.orders;",
    ])

    sql_executor = Mock(spec=SQLExecutor)
    sql_executor.execute = AsyncMock(return_value={
        "success": False,
        "error": "Column does not exist.",
    })

    python_sandbox = Mock(spec=PythonSandbox)

    graph = build_analyst_graph(
        schema_inspector=schema_inspector,
        planner=planner,
        sql_generator=sql_generator,
        sql_executor=sql_executor,
        python_sandbox=python_sandbox,
        llm=llm,
    )

    result = await graph.ainvoke({
        "question": "What is the total order revenue?",
    })

    assert result["retry_count"] == 2
    assert result["sql_result"]["success"] is False
    assert result["final_answer"] == (
        "SQL execution failed: Column does not exist."
    )

    # Initial attempt + exactly two retries.
    assert sql_executor.execute.await_count == 3
    assert llm.generate.await_count == 3


def test_route_after_python_execution_success():
    state = {
        "python_result": {
            "success": True,
            "result": {"average_order_value": 500},
        }
    }

    assert route_after_python_execution(state) == "success"


def test_route_after_python_execution_failure():
    state = {
        "python_result": {
            "success": False,
            "error": "Execution timed out",
        }
    }

    assert route_after_python_execution(state) == "error"


def test_route_after_python_execution_invalid_result():
    state = {"python_result": None}

    assert route_after_python_execution(state) == "error"