from opspilot.analyst.analysis_planner import AnalysisPlanner
from opspilot.analyst.state import AnalystState
from typing import Any
from opspilot.analyst.sql_generator import SQLQueryGenerator
from opspilot.analyst.schema_inspector import SchemaInspector
from opspilot.analyst.sql_executor import SQLExecutor
import asyncio
from opspilot.analyst.python_sandbox import PythonSandbox
import logging
import json

from opspilot.visualization.schemas import VisualizationSpec

logger = logging.getLogger(__name__)


def create_generate_sql_node(
    sql_generator: SQLQueryGenerator,
    llm: Any,
):
    """Create the node responsible for generating or correcting SQL."""

    async def generate_sql(state: AnalystState) -> dict:
        question = state.get("question")
        schema = state.get("schema")
        sql_result = state.get("sql_result")
        retry_count = state.get("retry_count", 0)

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Business question cannot be empty")

        if not isinstance(schema, dict):
            raise ValueError("Schema metadata is missing or invalid")

        if not isinstance(retry_count, int) or retry_count < 0:
            raise ValueError("Retry count must be a non-negative integer")

        prompt = sql_generator.build_prompt(
            question=question,
            schema=schema,
        )

        analysis_mode = state.get("analysis_mode")
        analysis_plan = state.get("analysis_plan")

        if analysis_mode == "sql_python":
            if not isinstance(analysis_plan, str) or not analysis_plan.strip():
                raise ValueError("Analysis plan is missing or invalid")

            prompt += f"""

            DOWNSTREAM PYTHON ANALYSIS MODE:

            ANALYSIS PLAN:
            {analysis_plan}

            SQL RESPONSIBILITY:
            - Retrieve the source records required by the analysis plan.
            - Return the identifiers and input values needed for Python analysis.
            - Calculate row-level measures when necessary to produce those records.
            For example, calculate total order value for each order.
            - Do not calculate final statistical summaries, percentiles, IQR,
            outlier bounds, outlier counts, rankings, or other final analysis
            results requested in the question.
            - Do not collapse the observations into a single summary row.
            - Preserve one row per observation being analyzed, where applicable.
            - Use descriptive column aliases so Python can identify the values.
            - Return all necessary records, subject to the existing query limits.

            Python will perform the analysis described in the plan.

            Return only the SQL query.
            """

        if retry_count > 0:
            if not isinstance(sql_result, dict):
                raise ValueError("Previous SQL execution result is missing")

            error = sql_result.get("error", "Unknown SQL execution error")

            prompt += f"""

            PREVIOUS SQL ATTEMPT:
            {state.get("generated_sql", "")}

            EXECUTION ERROR:
            {error}

            CORRECTION INSTRUCTIONS:
            - Correct the previous SQL query using the execution error.
            - Preserve the original business question.
            - Use only tables and columns present in the supplied schema.
            - Return only the corrected SQL query.
            """

        generated_sql = await llm.generate(prompt)

        if not isinstance(generated_sql, str) or not generated_sql.strip():
            raise ValueError("SQL generator returned an empty response")

        logger.info(
            "Analyst SQL generated (mode=%s, retry=%s)",
            analysis_mode,
            retry_count,
        )

        logger.debug("Generated SQL:\n%s", generated_sql)

        return {
            "sql_prompt": prompt,
            "generated_sql": generated_sql.strip(),
        }

    return generate_sql



def create_plan_analysis_node(planner: AnalysisPlanner):
    """Create the node responsible for planning an analysis."""

    async def plan_analysis(state: AnalystState) -> dict:
        question = state.get("question")

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Business question cannot be empty")

        plan = await planner.plan(question)

        logger.info(
            "Analyst analysis mode selected: %s",
            plan["analysis_mode"],
        )

        logger.info(
            "Analyst visualization required: %s (type=%s)",
            plan["visualization_required"],
            plan["visualization_type"],
        )

        return {
            "analysis_mode": plan["analysis_mode"],
            "analysis_plan": plan["analysis_plan"],
            "visualization_required": plan["visualization_required"],
            "visualization_type": plan["visualization_type"],
            "visualization": None,
        }

    return plan_analysis


def create_schema_discovery_node(
    schema_inspector: SchemaInspector,
):
    """Create the node responsible for discovering database schema."""

    async def discover_schema(state: AnalystState) -> dict:
        schema = await schema_inspector.get_schema()

        if (
            not isinstance(schema, dict)
            or not isinstance(schema.get("schema"), str)
            or not isinstance(schema.get("tables"), dict)
            or not schema["tables"]
        ):
            raise ValueError("Database schema is empty or invalid")

        return {
            "schema": schema,
        }

    return discover_schema


def create_execute_sql_node(executor: SQLExecutor):
    """Create the node responsible for validated SQL execution."""

    async def execute_sql(state: AnalystState) -> dict:
        generated_sql = state.get("generated_sql")
        schema = state.get("schema")

        if not isinstance(generated_sql, str) or not generated_sql.strip():
            raise ValueError("Generated SQL is missing or empty")

        if not isinstance(schema, dict):
            raise ValueError("Schema metadata is missing or invalid")

        result = await executor.execute(
            sql=generated_sql,
            schema=schema,
        )
        logger.info(
                "Analyst SQL execution completed: success=%s, rows=%s",
                result.get("success"),
                len(result.get("rows", [])),
            )
        return {
            "sql_result": result,
        }

    

    return execute_sql


def create_execute_python_node(sandbox: PythonSandbox):
    """Create the node responsible for executing Python analysis."""

    async def execute_python(state: AnalystState) -> dict:
        python_code = state.get("python_code")
        sql_result = state.get("sql_result")

        if not isinstance(python_code, str) or not python_code.strip():
            raise ValueError("Python analysis code is missing or empty")

        if not isinstance(sql_result, dict) or sql_result.get("success") is not True:
            raise ValueError("SQL results are missing or invalid")

        rows = sql_result.get("rows")
        columns = sql_result.get("columns")

        if not isinstance(rows, list) or not isinstance(columns, list):
            raise ValueError("SQL result rows or columns are invalid")

        # Only pass the query results to the sandbox.
        analysis_data = {
            "columns": columns,
            "rows": rows,
        }

        if not rows:
            return {
                "python_result": {
                    "success": False,
                    "error": "SQL query returned no rows for Python analysis.",
                }
            }

        logger.info(
            "Analyst Python execution started: input_rows=%s",
            len(rows),
        )

        result = await asyncio.to_thread(
            sandbox.execute,
            code=python_code,
            data=analysis_data,
        )

        logger.info(
            "Analyst Python execution completed: success=%s",
            result.get("success"),
        )

        if not isinstance(result, dict):
            raise RuntimeError("Python sandbox returned an invalid response")

        return {
            "python_result": result,
        }

    return execute_python


def create_generate_python_node(llm: Any):
    """Create the node responsible for generating Python analysis code."""

    async def generate_python(state: AnalystState) -> dict:
        question = state.get("question")
        analysis_plan = state.get("analysis_plan")
        sql_result = state.get("sql_result")

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Business question cannot be empty")

        if not isinstance(analysis_plan, str) or not analysis_plan.strip():
            raise ValueError("Analysis plan is missing or invalid")

        if (
            not isinstance(sql_result, dict)
            or sql_result.get("success") is not True
        ):
            raise ValueError("SQL results are missing or invalid")

        rows = sql_result.get("rows")
        columns = sql_result.get("columns")

        if not isinstance(rows, list) or not isinstance(columns, list):
            raise ValueError("SQL result rows or columns are invalid")

        prompt = f"""
            You are a Python data analyst working inside an isolated execution sandbox.

            Write Python code to perform the requested analysis using the supplied SQL results.

            BUSINESS QUESTION:
            {question}

            ANALYSIS PLAN:
            {analysis_plan}

            AVAILABLE SQL COLUMNS:
            {columns}

            SAMPLE SQL ROWS:
            {rows[:5]}

            DATA STRUCTURE:
            The sandbox provides a variable named `data`:
            - data["columns"]: list of column names
            - data["rows"]: list of dictionaries representing database rows

            RULES:
            - Use only the supplied `data` variable.
            - Use the exact column names shown in AVAILABLE SQL COLUMNS.
            - Do not guess column names or assume columns that are not present.
            - Use SAMPLE SQL ROWS to understand the returned data structure.
            - Handle numeric strings by converting them to numeric values before calculations.
            - Handle missing or invalid values explicitly.
            - If the dataset is empty or lacks the required columns, produce a clear error.
            - Perform the calculations described in the analysis plan using Python.
            - Do not repeat calculations that SQL has already performed.
            - Do not connect to databases, APIs, files, or the internet.
            - Do not import modules or install packages.
            - Use only Python built-in functionality.
            - Do not generate SQL.
            - Store the final result in a variable named `result`.
            - Return only executable Python code.
            - Do not include Markdown fences or explanations.
            """

        generated_code = await llm.generate(prompt)

        if not isinstance(generated_code, str) or not generated_code.strip():
            raise ValueError("Python code generator returned an empty response")

        generated_code = generated_code.strip()

        if generated_code.startswith("```"):
            generated_code = generated_code.removeprefix("```python").removeprefix("```")
            generated_code = generated_code.removesuffix("```").strip()

        logger.info("Analyst Python code generated")
        logger.debug("Generated Python code:\n%s", generated_code)

        return {
            "python_prompt": prompt,
            "python_code": generated_code,
        }

    

    return generate_python


def create_final_response_node(llm: Any):
    """Create the node responsible for synthesizing the final answer."""

    async def generate_final_response(state: AnalystState) -> dict:
        question = state.get("question")
        analysis_mode = state.get("analysis_mode")
        sql_result = state.get("sql_result")
        python_result = state.get("python_result")

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Business question cannot be empty")

        if analysis_mode not in ("sql_only", "sql_python"):
            raise ValueError("Invalid or missing analysis mode")

        if (
            not isinstance(sql_result, dict)
            or sql_result.get("success") is not True
        ):
            raise ValueError("SQL results are missing or invalid")

        if analysis_mode == "sql_python":
            if (
                not isinstance(python_result, dict)
                or python_result.get("success") is not True
            ):
                raise ValueError("Python analysis results are missing or invalid")

            analysis_results = {
                "sql_results": sql_result,
                "python_results": python_result,
            }
        else:
            analysis_results = {
                "sql_results": sql_result,
            }

        prompt = f"""
            You are an enterprise business data analyst.

            Your task is to answer the business question accurately and completely
            using only the supplied analysis results.

            BUSINESS QUESTION:
            {question}

            ANALYSIS RESULTS:
            {analysis_results}

            
            INSTRUCTIONS:
            1. Identify every metric, statistic, or finding requested in the question.
            2. Extract the corresponding values from the analysis results.
            3. Present requested numerical results explicitly when useful.
            4. Use clear labels and appropriate numerical precision.
            5. Explain important trends and findings without inventing conclusions.
            6. If a requested value is unavailable, explicitly state that.
            7. Do not omit a requested metric.
            8. Do not generate SQL or Python code.
            9. Use concise, professional business language.
            10. NEVER generate ASCII charts, text-based graphs, bar diagrams,
                line diagrams, or visual representations using characters.
            11. Do not reproduce chart data as a textual diagram.
            12. When the question requests a visualization, provide only a brief
                written interpretation of the data and its key trends.
            13. Do not create a separate chart heading or describe how a chart
                should look. The frontend handles chart rendering.
            14. Do not invent trends, seasonal patterns, or explanations that
                cannot be supported by the supplied results.


            Before responding, verify that every part of the business question has been answered.

            Return only the final answer.
            """

        response = await llm.generate(prompt)


        if not isinstance(response, str) or not response.strip():
            raise ValueError("Final response generator returned an empty response")

        return {
            "final_answer": response.strip(),
        }

    return generate_final_response


def create_visualization_node(llm: Any):
    """Create a node that generates chart metadata from SQL results."""

    async def generate_visualization(state: AnalystState) -> dict:
        logger.info(
            "Visualization node entered: required=%s, type=%s",
            state.get("visualization_required"),
            state.get("visualization_type"),
        )
        if state.get("visualization_required") is not True:
            return {"visualization": None}

        chart_type = state.get("visualization_type")
        sql_result = state.get("sql_result")

        if not isinstance(sql_result, dict) or sql_result.get("success") is not True:
            logger.warning("Visualization skipped: SQL results unavailable")
            return {"visualization": None}

        rows = sql_result.get("rows")
        columns = sql_result.get("columns")

        if not isinstance(rows, list) or not rows:
            logger.warning("Visualization skipped: SQL results contain no rows")
            return {"visualization": None}

        if not isinstance(columns, list) or not columns:
            logger.warning("Visualization skipped: SQL result columns unavailable")
            return {"visualization": None}

        try:
            prompt = f"""
            You are an expert data visualization designer.

            Generate chart metadata for an enterprise analytics application.

            BUSINESS QUESTION:
            {state.get("question")}

            PLANNED CHART TYPE:
            {chart_type}

            AVAILABLE DATA COLUMNS:
            {columns}

            SAMPLE DATA (first 5 rows):
            {rows[:5]}

            INSTRUCTIONS:
            1. Use exactly the planned chart type.
            2. Select appropriate fields for the chart axes.
            3. Use only fields present in the available columns.
            4. Choose clear, business-friendly axis labels.
            5. Set appropriate data types: number, category, or date.
            6. Define series only when needed.
            7. Do not generate or modify data values.
            8. Do not invent fields or metrics.
            9. Keep the title concise and descriptive.
            10. Return valid JSON only, without Markdown fences.

            REQUIRED JSON STRUCTURE:
            {{
                "title": "Chart title",
                "description": "Short chart description",
                "x_axis": {{
                    "field": "column_name",
                    "label": "Axis label",
                    "data_type": "category"
                }},
                "y_axis": {{
                    "field": "column_name",
                    "label": "Axis label",
                    "data_type": "number"
                }},
                "series": [],
                "config": {{}}
            }}

            For a histogram or boxplot, use the numeric field as the y_axis.
            For a scatter plot, use numeric fields for both axes.
            For a heatmap, select appropriate categorical axes and a numeric value field.
            """

            response = await llm.generate_json(prompt)
            logger.info(
                "Visualization JSON response: %s",
                response,
            )

            if not isinstance(response, str) or not response.strip():
                raise ValueError("Visualization generator returned an empty response")

            content = response.strip()

            if content.startswith("```"):
                content = content.split("\n", 1)[1]
                content = content.rsplit("```", 1)[0].strip()

            logger.info("Parsing visualization JSON")
            metadata = json.loads(content)
            logger.info("Visualization metadata parsed successfully")

            chart_data = {
                "chart_type": chart_type,
                "title": metadata["title"],
                "description": metadata.get("description"),
                "x_axis": metadata.get("x_axis"),
                "y_axis": metadata.get("y_axis"),
                "series": metadata.get("series", []),
                "data": rows,
                "config": metadata.get("config", {}),
            }

            visualization_spec = VisualizationSpec.model_validate(chart_data)
            logger.info("Visualization schema validation passed")

            # Ensure every referenced field exists in the actual SQL results.
            available_columns = set(columns)

            referenced_fields = []

            if visualization_spec.x_axis:
                referenced_fields.append(visualization_spec.x_axis.field)

            if visualization_spec.y_axis:
                referenced_fields.append(visualization_spec.y_axis.field)

            referenced_fields.extend(
                series.field for series in visualization_spec.series
            )

            invalid_fields = set(referenced_fields) - available_columns

            if invalid_fields:
                raise ValueError(
                    f"Visualization references unavailable columns: {invalid_fields}"
                )

            logger.info("Visualization generated successfully")

            return {
                "visualization": {
                    "charts": [
                        visualization_spec.model_dump(mode="json")
                    ]
                }
            }

        except Exception:
            logger.exception("Visualization generation failed")
            return {"visualization": None}

    return generate_visualization