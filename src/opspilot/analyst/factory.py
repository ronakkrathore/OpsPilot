from typing import Any

from opspilot.analyst.pipeline import AnalystPipeline
from opspilot.llm.groq_provider import GroqProvider


def create_analyst_pipeline(
    db_client: Any,
    max_rows: int = 1000,
) -> AnalystPipeline:
    """Create an Analyst pipeline using Groq as its LLM provider."""

    provider = GroqProvider()

    return AnalystPipeline(
        db_client=db_client,
        sql_generator_fn=provider.generate,
        max_rows=max_rows,
    )