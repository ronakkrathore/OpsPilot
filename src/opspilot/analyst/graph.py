from langgraph.graph import END, START, StateGraph

from opspilot.analyst.analysis_planner import AnalysisPlanner
from opspilot.analyst.nodes import (
    create_execute_python_node,
    create_execute_sql_node,
    create_generate_python_node,
    create_generate_sql_node,
    create_plan_analysis_node,
    create_schema_discovery_node,
    create_final_response_node,
    create_visualization_node
)
from opspilot.analyst.python_sandbox import PythonSandbox
from opspilot.analyst.schema_inspector import SchemaInspector
from opspilot.analyst.sql_executor import SQLExecutor
from opspilot.analyst.sql_generator import SQLQueryGenerator
from opspilot.analyst.state import AnalystState

MAX_SQL_RETRIES = 2


def route_after_planning(state: AnalystState) -> str:
    """Choose the execution path based on the analysis plan."""

    analysis_mode = state.get("analysis_mode")

    if analysis_mode == "sql_only":
        return "sql_only"

    if analysis_mode == "sql_python":
        return "sql_python"

    raise ValueError("Invalid or missing analysis mode")

def route_after_sql_execution(state: AnalystState) -> str:
    """Route based on whether SQL execution succeeded."""

    sql_result = state.get("sql_result")

    if not isinstance(sql_result, dict):
        return "retry"

    if sql_result.get("success") is True:
        return "success"

    return "retry"

def route_after_sql_failure(state: AnalystState) -> str:
    """Decide whether SQL execution should be retried."""

    retry_count = state.get("retry_count", 0)

    if not isinstance(retry_count, int) or retry_count < 0:
        return "error"

    if retry_count < MAX_SQL_RETRIES:
        return "retry"

    return "error"

def prepare_sql_retry(state: AnalystState) -> dict:
    """Prepare the state for another SQL generation attempt."""

    retry_count = state.get("retry_count", 0)

    if not isinstance(retry_count, int) or retry_count < 0:
        raise ValueError("Invalid SQL retry count")

    sql_result = state.get("sql_result")
    error = (
        sql_result.get("error", "Unknown SQL execution error")
        if isinstance(sql_result, dict)
        else "SQL execution returned an invalid result"
    )

    return {
        "retry_count": retry_count + 1,
        "error": error,
    }

def route_after_sql_success(state: AnalystState) -> str:
    """Choose the next step after successful SQL execution."""

    analysis_mode = state.get("analysis_mode")

    if analysis_mode == "sql_only":
        return "sql_only"

    if analysis_mode == "sql_python":
        return "sql_python"

    return "error"

def route_after_python_execution(state: AnalystState) -> str:
    """Route based on whether Python analysis succeeded."""

    python_result = state.get("python_result")

    if not isinstance(python_result, dict):
        return "error"

    if python_result.get("success") is True:
        return "success"

    return "error"

def route_after_visualization_check(state: AnalystState) -> str:
    """Determine whether chart generation is required."""

    if state.get("visualization_required") is True:
        return "visualize"

    return "skip"

def create_error_response(state: AnalystState) -> dict:
    """Create a user-friendly response for analysis failures."""

    sql_result = state.get("sql_result")
    python_result = state.get("python_result")

    if isinstance(python_result, dict) and python_result.get("success") is False:
        error = python_result.get("error", "Unknown Python execution error")
        message = f"Python analysis failed: {error}"

    elif isinstance(sql_result, dict) and sql_result.get("success") is False:
        error = sql_result.get("error", "Unknown SQL execution error")
        message = f"SQL execution failed: {error}"

    else:
        message = "The analysis could not be completed due to an unexpected error."

    return {"final_answer": message}

def build_analyst_graph(
    schema_inspector: SchemaInspector,
    planner: AnalysisPlanner,
    sql_generator: SQLQueryGenerator,
    sql_executor: SQLExecutor,
    python_sandbox: PythonSandbox,
    llm,
):
    """Build and compile the Analyst LangGraph workflow."""

    builder = StateGraph(AnalystState)

    # Create nodes
    builder.add_node(
        "discover_schema",
        create_schema_discovery_node(schema_inspector),
    )

    builder.add_node(
        "plan_analysis",
        create_plan_analysis_node(planner),
    )

    builder.add_node(
        "generate_sql",
        create_generate_sql_node(sql_generator, llm),
    )

    builder.add_node(
        "execute_sql",
        create_execute_sql_node(sql_executor),
    )

    builder.add_node(
        "generate_python",
        create_generate_python_node(llm),
    )

    builder.add_node(
        "execute_python",
        create_execute_python_node(python_sandbox),
    )

    builder.add_node(
        "check_visualization",
        lambda state: {},
    )

    builder.add_node(
        "generate_visualization",
        create_visualization_node(llm),
    )

    builder.add_node("final_response", create_final_response_node(llm))
    builder.add_node("check_analysis_mode", lambda state: {})
    builder.add_node("error_response", create_error_response)
    builder.add_node("check_sql_retry_limit", lambda state: {})
    builder.add_node("prepare_sql_retry", prepare_sql_retry)

    # Main workflow
    builder.add_edge(START, "discover_schema")
    builder.add_edge("discover_schema", "plan_analysis")

    # Choose the execution path
    builder.add_conditional_edges(
        "plan_analysis",
        route_after_planning,
        {
            "sql_only": "generate_sql",
            "sql_python": "generate_sql",
        },
    )

    builder.add_edge("generate_sql", "execute_sql")

    builder.add_conditional_edges(
        "execute_sql",
        route_after_sql_execution,
        {
            "success": "check_analysis_mode",
            "retry": "check_sql_retry_limit",
        },
    )
    builder.add_conditional_edges(
        "check_sql_retry_limit",
        route_after_sql_failure,
        {
            "retry": "prepare_sql_retry",
            "error": "error_response",
        },
    )

    builder.add_edge("prepare_sql_retry", "generate_sql")

    builder.add_conditional_edges(
        "check_analysis_mode",
        route_after_sql_success,
        {
            "sql_only": "check_visualization",
            "sql_python": "generate_python",
            "error": "error_response",
        },
    )

    builder.add_edge("generate_python", "execute_python")
    builder.add_conditional_edges(
        "execute_python",
        route_after_python_execution,
        {
            "success": "check_visualization",
            "error": "error_response",
        },
    )
    builder.add_conditional_edges(
        "check_visualization",
        route_after_visualization_check,
        {
            "visualize": "generate_visualization",
            "skip": "final_response",
        },
    )

    builder.add_edge("generate_visualization", "final_response")
    builder.add_edge("error_response", END)
    builder.add_edge("final_response", END)

    return builder.compile()
