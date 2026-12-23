from typing import Any

from opspilot.analyst.sql_validator import SQLQueryValidator


class SQLExecutor:
    """Validate and execute read-only SQL queries through DBHub."""

    def __init__(
        self,
        db_client: Any,
        validator: SQLQueryValidator | None = None,
        max_rows: int = 1000,
    ):
        if not isinstance(max_rows, int) or isinstance(max_rows, bool) or max_rows <= 0:
            raise ValueError("max_rows must be a positive integer")

        self.db_client = db_client
        self.validator = validator or SQLQueryValidator()
        self.max_rows = max_rows

    async def execute(self, sql: str, schema: dict) -> dict:
        """Validate SQL, execute it through DBHub, and limit returned rows."""

        # 1. Validate before sending anything to DBHub.
        validated_sql = self.validator.validate(sql, schema)

        # 2. Execute through the existing MCP client.
        response = await self.db_client.execute_sql(validated_sql)

        # 3. Check the DBHub response.
        if not isinstance(response, dict):
            raise RuntimeError("DBHub returned an invalid response")

        if response.get("success") is not True:
            raise RuntimeError("DBHub reported unsuccessful SQL execution")

        data = response.get("data")

        if not isinstance(data, dict):
            raise RuntimeError("DBHub response is missing execution data")

        statements = data.get("statements")

        if not isinstance(statements, list) or len(statements) != 1:
            raise RuntimeError(
                "Expected exactly one SQL execution result from DBHub"
            )

        statement = statements[0]

        if not isinstance(statement, dict):
            raise RuntimeError("DBHub returned an invalid statement result")

        rows = statement.get("rows")
        count = statement.get("count")

        if not isinstance(rows, list):
            raise RuntimeError("DBHub returned an invalid rows structure")

        if (
            not isinstance(count, int)
            or isinstance(count, bool)
            or count < 0
        ):
            raise RuntimeError("DBHub returned an invalid row count")

        if not all(isinstance(row, dict) for row in rows):
            raise RuntimeError("DBHub returned rows in an unexpected format")

        if count != len(rows):
            raise RuntimeError(
                "DBHub returned an inconsistent row count"
            )

        # 4. Apply the result limit.
        limited_rows = rows[:self.max_rows]

        columns = (
            list(limited_rows[0].keys())
            if limited_rows
            else []
        )

        return {
            "success": True,
            "sql": statement.get("sql", validated_sql),
            "columns": columns,
            "rows": limited_rows,
            "row_count": count,
            "returned_rows": len(limited_rows),
            "truncated": len(rows) > self.max_rows,
            "source_id": data.get("source_id"),
        }