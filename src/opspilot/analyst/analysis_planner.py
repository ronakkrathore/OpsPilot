import json
from typing import Any
from opspilot.llm.groq_provider import GroqProvider


class AnalysisPlanner:
    """Decide whether a business question needs SQL or SQL plus Python."""

    def __init__(self, llm: Any):
        self.llm = llm

    async def plan(self, question: str) -> dict:
        """Generate and validate a structured analysis plan."""

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Business question cannot be empty")

        prompt = f"""
            You are the planning component of an enterprise data analyst.

            Analyze the user's business question and decide which execution
            approach is appropriate.

            AVAILABLE APPROACHES:

            1. sql_only:
            Use for database retrieval, filtering, joins, grouping,
            straightforward aggregations, and simple calculations.

            2. sql_python:
            Use when the requested analysis involves statistical methods,
            distribution analysis, outlier detection, forecasting,
            complex numerical analysis, or multi-step analytical computations.

            EXECUTION POLICY:

            - Statistical analysis must use sql_python.
            - Outlier detection methods such as IQR and Z-score must use sql_python.
            - SQL should retrieve the underlying records required for analysis.
            - Python should perform the statistical calculations.
            - SQL-only should be reserved for straightforward database queries
            and aggregations that do not require the above analytical methods.
            - Do not select sql_only merely because PostgreSQL supports a
            statistical function that could perform the calculation.
            - Do not generate SQL or Python code.
            - Do not invent database tables, columns, or business facts.
            - Return only valid JSON.
            - Keep the analysis plan concise.

            Required JSON structure:

            {{
                "analysis_mode": "sql_only",
                "analysis_plan": "Brief explanation of the required analysis"
            }}

            The analysis_mode must be either "sql_only" or "sql_python".

            USER QUESTION:
            {question}
            """

        response = await self.llm.generate(prompt)

        try:
            result = json.loads(response)
        except json.JSONDecodeError as exc:
            raise ValueError(
                "Planner returned invalid JSON"
            ) from exc

        if not isinstance(result, dict):
            raise ValueError("Planner response must be a JSON object")

        mode = result.get("analysis_mode")
        plan = result.get("analysis_plan")

        if mode not in ("sql_only", "sql_python"):
            raise ValueError("Planner returned an invalid analysis mode")

        if not isinstance(plan, str) or not plan.strip():
            raise ValueError("Planner returned an invalid analysis plan")

        return {
            "analysis_mode": mode,
            "analysis_plan": plan.strip(),
        }
