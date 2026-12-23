from collections.abc import Awaitable, Callable
from typing import Any

from opspilot.analyst.schema_inspector import SchemaInspector
from opspilot.analyst.sql_executor import SQLExecutor
from opspilot.analyst.sql_generator import SQLQueryGenerator
from opspilot.analyst.sql_validator import SQLQueryValidator
from opspilot.analyst.python_sandbox import PythonSandbox

SQLGeneratorFunction = Callable[[str], Awaitable[str]]


class AnalystPipeline:
    """Coordinate schema discovery, SQL generation, validation and execution."""

    def __init__(
        self,
        db_client: Any,
        sql_generator_fn: SQLGeneratorFunction,
        max_rows: int = 1000,
        python_sandbox: PythonSandbox | None = None,
    ):
        self.db_client = db_client
        self.schema_inspector = SchemaInspector(db_client)
        self.sql_generator = SQLQueryGenerator()
        self.sql_validator = SQLQueryValidator()
        self.sql_executor = SQLExecutor(
            db_client=db_client,
            validator=self.sql_validator,
            max_rows=max_rows,
        )
        self.sql_generator_fn = sql_generator_fn
        self.python_sandbox = python_sandbox or PythonSandbox()

    async def run(self, question: str) -> dict:
        """Answer a business question using the database."""

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Business question cannot be empty")

        # 1. Discover the current database schema.
        schema = await self.schema_inspector.get_schema()

        # 2. Build the SQL generation prompt.
        prompt = self.sql_generator.build_prompt(
            question=question,
            schema=schema,
        )

        # 3. Generate SQL using the injected LLM function.
        generated_sql = await self.sql_generator_fn(prompt)

        if not isinstance(generated_sql, str) or not generated_sql.strip():
            raise ValueError("SQL generator returned an empty response")

        # 4. Validate and execute the generated SQL.
        result = await self.sql_executor.execute(
            sql=generated_sql,
            schema=schema,
        )

        return {
            "success": True,
            "question": question,
            "generated_sql": generated_sql,
            "result": result,
        }

    
    def run_python_analysis(self, code: str, data: dict) -> dict:
        """Execute Python analysis on explicitly supplied query results."""

        if not isinstance(data, dict):
            raise ValueError("Analysis data must be a dictionary")

        return self.python_sandbox.execute(
            code=code,
            data=data,
        )
