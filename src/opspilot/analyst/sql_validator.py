import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError


class SQLQueryValidator:
    """Validate generated SQL before execution."""

    FORBIDDEN_NODES = {
        "Insert",
        "Update",
        "Delete",
        "Merge",
        "Create",
        "Drop",
        "Alter",
        "TruncateTable",
        "Command",
        "Copy",
        "Set",
        "Use",
        "Grant",
        "Revoke",
        "Transaction",
        "Commit",
        "Rollback",
        "Execute",
        "Call",
        "Explain",
        "Analyze",
        "Pragma",
        "Into",
        "Lock",
    }

    DANGEROUS_FUNCTIONS = {
        "pg_sleep",
        "pg_read_file",
        "pg_read_binary_file",
        "pg_ls_dir",
        "lo_import",
        "lo_export",
        "dblink",
        "set_config",
        "nextval",
        "setval",
        "pg_notify",
        "pg_cancel_backend",
        "pg_terminate_backend",
        "pg_advisory_lock",
        "pg_advisory_unlock",
    }

    def validate(self, query: str, schema: dict) -> str:
        """
        Validate a generated SQL query.

        Returns normalized SQL if valid.
        Raises ValueError if the query violates the policy.
        """

        if not isinstance(query, str) or not query.strip():
            raise ValueError("SQL query cannot be empty")

        if (
            not isinstance(schema, dict)
            or not isinstance(schema.get("schema"), str)
            or not isinstance(schema.get("tables"), dict)
            or not schema["tables"]
        ):
            raise ValueError("Invalid schema metadata")

        try:
            statements = sqlglot.parse(query, read="postgres")
        except ParseError as exc:
            raise ValueError("Invalid PostgreSQL syntax") from exc

        # Reject empty input and multiple statements.
        if len(statements) != 1 or statements[0] is None:
            raise ValueError("Exactly one SQL statement is allowed")

        expression = statements[0]

        # Accept SELECT and set operations such as UNION.
        if not isinstance(expression, (exp.Select, exp.SetOperation)):
            raise ValueError("Only SELECT queries are allowed")

        self._check_forbidden_nodes(expression)
        self._check_tables(expression, schema)
        self._check_functions(expression)

        return expression.sql(dialect="postgres")

    def _check_forbidden_nodes(self, expression: exp.Expression) -> None:
        """Reject modification, administrative, and locking operations."""

        for node in expression.walk():
            if node.__class__.__name__ in self.FORBIDDEN_NODES:
                raise ValueError(
                    f"Forbidden SQL operation: {node.__class__.__name__}"
                )

    def _check_tables(
        self,
        expression: exp.Expression,
        schema: dict,
    ) -> None:
        """Ensure all physical tables belong to the allowed schema."""

        schema_name = schema["schema"]
        allowed_tables = set(schema["tables"])

        # Preserve PostgreSQL identifier case-sensitivity for CTE names.
        cte_names = set()

        for cte in expression.find_all(exp.CTE):
            alias = cte.args.get("alias")

            if isinstance(alias, exp.TableAlias):
                cte_name = self._normalize_identifier(alias.this)

                if cte_name is not None:
                    cte_names.add(cte_name)

        for table in expression.find_all(exp.Table):

            table_name = self._normalize_identifier(table.this)
            table_schema = self._normalize_identifier(table.args.get("db"))
            table_catalog = self._normalize_identifier(
                table.args.get("catalog")
            )

            # Reject table-valued functions and other non-identifier sources.
            if table_name is None:
                raise ValueError("Table-valued expressions are not allowed")

            # A CTE reference does not need a database schema qualifier.
            if (
                table_name in cte_names
                and table_schema is None
                and table_catalog is None
            ):
                continue

            if table_catalog is not None:
                raise ValueError("Cross-database references are not allowed")

            if table_schema != schema_name:
                raise ValueError(
                    f"Table must belong to schema '{schema_name}'"
                )

            if table_name not in allowed_tables:
                raise ValueError(
                    f"Table '{table_name}' is not in the allowed schema"
                )

    def _check_functions(self, expression: exp.Expression) -> None:
        """Reject known PostgreSQL functions with dangerous side effects."""

        for node in expression.find_all(exp.Func):
            function_name = node.sql_name().lower()

            if function_name == "anonymous":
                function_name = node.name.lower()

            if function_name in self.DANGEROUS_FUNCTIONS:
                raise ValueError(
                    f"Disallowed SQL function: {function_name}"
                )

    @staticmethod
    def _normalize_identifier(identifier: exp.Expression | None) -> str | None:
        """Normalize identifiers using PostgreSQL case-sensitivity rules."""

        if not isinstance(identifier, exp.Identifier):
            return None

        name = identifier.this

        if identifier.args.get("quoted"):
            return name

        return name.lower()