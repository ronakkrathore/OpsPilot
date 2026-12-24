from typing import Any, Literal, TypedDict


class AnalystState(TypedDict, total=False):
    """Shared state passed between Analyst graph nodes."""

    # Original business question
    question: str

    # Planning
    analysis_mode: Literal["sql_only", "sql_python"]
    analysis_plan: str
    visualization_required: bool
    visualization_type: Literal[
        "bar", "line", "area", "scatter", "histogram",
        "boxplot", "heatmap", "pie", "treemap", "composed",
    ] | None

    # Database schema and SQL
    schema: dict[str, Any]
    sql_prompt: str
    generated_sql: str
    sql_result: dict[str, Any]

    # Python analysis
    python_prompt: str
    python_code: str
    python_result: dict[str, Any]

    # Visualization output
    visualization: dict[str, Any] | None

    # Final response
    final_answer: str

    # Execution and error tracking
    error: str
    retry_count: int
