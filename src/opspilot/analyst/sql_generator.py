from collections import deque

class SQLQueryGenerator:
    """Build prompts for generating PostgreSQL queries."""

    def _get_related_tables(
        self,
        schema: dict,
        selected_tables: list[str],
    ) -> dict:
        """Find shortest FK paths connecting selected tables."""

        available_tables = schema["tables"]
        schema_name = schema["schema"]

        graph = {
            table_name: set()
            for table_name in available_tables
        }

        # Build graph from valid, in-schema foreign keys.
        for table_name, metadata in available_tables.items():
            if not isinstance(metadata, dict):
                raise ValueError(
                    f"Invalid metadata for table: {table_name}"
                )

            constraints = metadata.get("constraints", [])

            if not isinstance(constraints, list):
                raise ValueError(
                    f"Invalid constraints for table: {table_name}"
                )

            for constraint in constraints:
                if not isinstance(constraint, dict):
                    raise ValueError(
                        f"Invalid constraint metadata for table: {table_name}"
                    )

                if constraint.get("constraint_type") != "FOREIGN KEY":
                    continue

                required_fields = (
                    "column_name",
                    "referenced_schema",
                    "referenced_table",
                    "referenced_column",
                )

                if not all(
                    isinstance(constraint.get(field), str)
                    and constraint[field].strip()
                    for field in required_fields
                ):
                    raise ValueError(
                        f"Invalid foreign key metadata for table: {table_name}"
                    )

                referenced_schema = constraint["referenced_schema"]
                referenced_table = constraint["referenced_table"]

                if (
                    referenced_schema == schema_name
                    and referenced_table in available_tables
                ):
                    graph[table_name].add(referenced_table)
                    graph[referenced_table].add(table_name)

        included = set(selected_tables)

        # Find shortest paths between selected tables.
        for i, start_table in enumerate(selected_tables):
            for target_table in selected_tables[i + 1:]:
                queue = deque([(start_table, [start_table])])
                visited = {start_table}
                path_found = None

                while queue:
                    current_table, path = queue.popleft()

                    if current_table == target_table:
                        path_found = path
                        break

                    for neighbor in sorted(graph[current_table]):
                        if neighbor not in visited:
                            visited.add(neighbor)
                            queue.append(
                                (neighbor, path + [neighbor])
                            )

                if path_found is None:
                    raise ValueError(
                        f"No relationship path found between "
                        f"{start_table} and {target_table}"
                    )

                included.update(path_found)

        return {
            name: metadata
            for name, metadata in available_tables.items()
            if name in included
        }

    def build_prompt(
        self,
        question: str,
        schema: dict,
        selected_tables: list[str] | None = None,
    ) -> str:
        """Build an SQL generation prompt using discovered schema metadata."""

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Business question cannot be empty")

        if (
            not isinstance(schema, dict)
            or not isinstance(schema.get("schema"), str)
            or not schema["schema"].strip()
            or not isinstance(schema.get("tables"), dict)
            or not schema["tables"]
        ):
            raise ValueError("Invalid or empty schema metadata")

        available_tables = schema["tables"]

        if selected_tables is not None:
            if not isinstance(selected_tables, list) or not selected_tables:
                raise ValueError(
                    "Invalid selected tables: expected a non-empty list"
                )

            if not all(
                isinstance(table, str) and table.strip()
                for table in selected_tables
            ):
                raise ValueError(
                    "Invalid selected tables: names must be non-empty strings"
                )

            if len(selected_tables) != len(set(selected_tables)):
                raise ValueError(
                    "Invalid selected tables: duplicates are not allowed"
                )

            unknown_tables = set(selected_tables) - set(available_tables)

            if unknown_tables:
                raise ValueError(
                    f"Unknown tables selected: {sorted(unknown_tables)}"
                )

            tables_to_include = self._get_related_tables(
                schema,
                selected_tables,
            )
        else:
            tables_to_include = available_tables

        schema_description = []

        for table_name, metadata in tables_to_include.items():
            if not isinstance(metadata, dict):
                raise ValueError(
                    f"Invalid metadata for table: {table_name}"
                )

            columns = metadata.get("columns")

            if not isinstance(columns, list) or not columns:
                raise ValueError(
                    f"Invalid columns for table: {table_name}"
                )

            schema_description.append(
                f"\nTable: {schema['schema']}.{table_name}"
            )
            schema_description.append("Columns:")

            for column in columns:
                if (
                    not isinstance(column, dict)
                    or not isinstance(column.get("column_name"), str)
                    or not isinstance(column.get("data_type"), str)
                ):
                    raise ValueError(
                        f"Invalid column metadata for table: {table_name}"
                    )

                schema_description.append(
                    f"- {column['column_name']} ({column['data_type']})"
                )

            constraints = metadata.get("constraints", [])

            if not isinstance(constraints, list):
                raise ValueError(
                    f"Invalid constraints for table: {table_name}"
                )

            if constraints:
                schema_description.append(
                    "Relationships and constraints:"
                )

                for constraint in constraints:
                    if not isinstance(constraint, dict):
                        raise ValueError(
                            f"Invalid constraint metadata for table: {table_name}"
                        )

                    constraint_type = constraint.get("constraint_type")

                    if constraint_type == "PRIMARY KEY":
                        column_name = constraint.get("column_name")

                        if not isinstance(column_name, str):
                            raise ValueError(
                                f"Invalid primary key metadata for table: {table_name}"
                            )

                        schema_description.append(
                            f"- Primary key: {column_name}"
                        )

                    elif constraint_type == "FOREIGN KEY":
                        required_fields = (
                            "column_name",
                            "referenced_schema",
                            "referenced_table",
                            "referenced_column",
                        )

                        if not all(
                            isinstance(constraint.get(field), str)
                            and constraint[field].strip()
                            for field in required_fields
                        ):
                            raise ValueError(
                                f"Invalid foreign key metadata for table: {table_name}"
                            )

                        schema_description.append(
                            f"- Foreign key: {constraint['column_name']} "
                            f"references "
                            f"{constraint['referenced_schema']}."
                            f"{constraint['referenced_table']}."
                            f"{constraint['referenced_column']}"
                        )

        schema_context = "\n".join(schema_description)

        prompt = f"""
        You are an expert PostgreSQL query generator for an enterprise
        operations analytics system.

        Your task is to translate the user's business question into
        a valid PostgreSQL SELECT query.

        DATABASE SCHEMA:
        {schema_context}

        RULES:
        1. Generate only SELECT queries.
        2. Use only the tables and columns listed in the schema.
        3. Use discovered foreign-key relationships when joining tables.
        4. Always qualify table names with their schema.
        5. Do not invent columns, tables, or relationships.
        6. Do not generate INSERT, UPDATE, DELETE, DROP, ALTER,
        CREATE, TRUNCATE, or other modification statements.
        7. Do not use SELECT * unless explicitly necessary.
        8. Use meaningful aliases for calculated columns.
        9. If the question cannot be answered using the available
        schema, return an explanation instead of inventing SQL.
        10. Return SQL only, without Markdown code fences.

        USER QUESTION:
        {question}

        GENERATED SQL:
        """.strip()

        return prompt