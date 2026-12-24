
import json
from typing import Any


class AnalysisPlanner:
    """Plan the analysis approach and determine visualization needs."""

    VALID_MODES = ("sql_only", "sql_python")

    VALID_CHART_TYPES = (
        "bar",
        "line",
        "area",
        "scatter",
        "histogram",
        "boxplot",
        "heatmap",
        "pie",
        "treemap",
        "composed",
    )

    def __init__(self, llm: Any):
        self.llm = llm

    async def plan(self, question: str) -> dict:
        """Generate and validate a structured analysis plan."""

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Business question cannot be empty")

        prompt = f"""
        You are the planning component of an enterprise data analyst.

        Analyze the user's business question and determine:

        1. The appropriate execution approach.
        2. Whether a visualization is required.
        3. The most appropriate chart type, if required.

        EXECUTION APPROACHES:

        - sql_only: Retrieval, filtering, joins, grouping,
          straightforward aggregations, and simple calculations.
        - sql_python: Statistical analysis, distribution analysis,
          outlier detection, forecasting, and complex numerical analysis.

        EXECUTION POLICY:

        - Statistical analysis must use sql_python.
        - Outlier detection methods such as IQR and Z-score must use sql_python.
        - SQL should retrieve underlying records required for analysis.
        - Python should perform the statistical calculations
        - Do not generate SQL or Python code.
        - Do not invent database tables, columns, or business facts.

        VISUALIZATION POLICY:

        - Set visualization_required to true when the user explicitly
          requests a chart, graph, plot, or visualization.
        - Also use true when a visualization materially improves
          understanding of a requested analytical result.
        - Do not generate a chart for simple factual answers,
          counts, or direct lookups unless explicitly requested.
        - Choose chart types based on the requested analysis:
          bar: category comparisons and rankings.
          line: trends over time.
          area: cumulative or time-series patterns.
          scatter: relationships between numerical variables.
          histogram: numerical distributions.
          boxplot: spread and outlier comparisons.
          heatmap: relationships across two categorical dimensions.
          pie: simple part-to-whole comparisons.
          treemap: hierarchical part-to-whole comparisons.
          composed: combining multiple compatible series.
        - If visualization_required is false,
          visualization_type must be null.
        - Do not select a chart type when the available analysis
          cannot reasonably support it.

        Return only valid JSON with this exact structure:

        {{
            "analysis_mode": "sql_only",
            "analysis_plan": "Brief explanation",
            "visualization_required": false,
            "visualization_type": null
        }}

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
        visualization_required = result.get("visualization_required")
        visualization_type = result.get("visualization_type")

        if mode not in self.VALID_MODES:
            raise ValueError("Planner returned an invalid analysis mode")

        if not isinstance(plan, str) or not plan.strip():
            raise ValueError("Planner returned an invalid analysis plan")

        if not isinstance(visualization_required, bool):
            raise ValueError("Planner returned an invalid visualization_required value")

        if visualization_required:
            if visualization_type not in self.VALID_CHART_TYPES:
                raise ValueError("Planner returned an invalid visualization type")
        elif visualization_type is not None:
            raise ValueError(
                "Visualization type must be null when visualization is not required"
            )

        return {
            "analysis_mode": mode,
            "analysis_plan": plan.strip(),
            "visualization_required": visualization_required,
            "visualization_type": visualization_type,
        }

