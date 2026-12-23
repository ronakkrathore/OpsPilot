import pytest

from opspilot.analyst.sql_generator import SQLQueryGenerator


def extract_schema_context(prompt):
    """Extract only the database schema section from the prompt."""
    return prompt.split("DATABASE SCHEMA:", 1)[1].split("RULES:", 1)[0]


def extract_table_names(prompt):
    """Extract table names from the schema section."""
    schema_context = extract_schema_context(prompt)

    return {
        line.split("business.", 1)[1].strip()
        for line in schema_context.splitlines()
        if line.strip().startswith("Table: business.")
    }


@pytest.fixture
def generator():
    return SQLQueryGenerator()


@pytest.fixture
def sample_schema():
    return {
        "schema": "business",
        "tables": {
            "orders": {
                "columns": [
                    {"column_name": "order_id", "data_type": "integer"},
                    {"column_name": "customer_id", "data_type": "integer"},
                    {"column_name": "status", "data_type": "character varying"},
                ],
                "constraints": [
                    {
                        "constraint_type": "PRIMARY KEY",
                        "column_name": "order_id",
                    },
                    {
                        "constraint_type": "FOREIGN KEY",
                        "column_name": "customer_id",
                        "referenced_schema": "business",
                        "referenced_table": "customers",
                        "referenced_column": "customer_id",
                    },
                ],
            },
        },
    }


@pytest.fixture
def relationship_schema():
    return {
        "schema": "business",
        "tables": {
            "customers": {
                "columns": [
                    {"column_name": "customer_id", "data_type": "integer"},
                ],
                "constraints": [
                    {
                        "constraint_type": "PRIMARY KEY",
                        "column_name": "customer_id",
                    },
                ],
            },
            "orders": {
                "columns": [
                    {"column_name": "order_id", "data_type": "integer"},
                    {"column_name": "customer_id", "data_type": "integer"},
                ],
                "constraints": [
                    {
                        "constraint_type": "FOREIGN KEY",
                        "column_name": "customer_id",
                        "referenced_schema": "business",
                        "referenced_table": "customers",
                        "referenced_column": "customer_id",
                    },
                ],
            },
            "order_items": {
                "columns": [
                    {"column_name": "order_item_id", "data_type": "integer"},
                    {"column_name": "order_id", "data_type": "integer"},
                    {"column_name": "product_id", "data_type": "integer"},
                ],
                "constraints": [
                    {
                        "constraint_type": "FOREIGN KEY",
                        "column_name": "order_id",
                        "referenced_schema": "business",
                        "referenced_table": "orders",
                        "referenced_column": "order_id",
                    },
                    {
                        "constraint_type": "FOREIGN KEY",
                        "column_name": "product_id",
                        "referenced_schema": "business",
                        "referenced_table": "products",
                        "referenced_column": "product_id",
                    },
                ],
            },
            "products": {
                "columns": [
                    {"column_name": "product_id", "data_type": "integer"},
                ],
                "constraints": [],
            },
            "inventory": {
                "columns": [
                    {"column_name": "inventory_id", "data_type": "integer"},
                ],
                "constraints": [],
            },
        },
    }


# --------------------------------------------------
# Basic prompt generation tests
# --------------------------------------------------

def test_build_prompt_includes_question(generator, sample_schema):
    prompt = generator.build_prompt(
        "How many orders do we have?",
        sample_schema,
    )

    assert "How many orders do we have?" in prompt


def test_build_prompt_includes_schema(generator, sample_schema):
    prompt = generator.build_prompt(
        "Show me the orders",
        sample_schema,
    )

    assert "business.orders" in prompt
    assert "order_id" in prompt
    assert "customer_id" in prompt


def test_build_prompt_includes_foreign_keys(generator, sample_schema):
    prompt = generator.build_prompt(
        "Show orders and customers",
        sample_schema,
    )

    assert "references business.customers.customer_id" in prompt


# --------------------------------------------------
# Input validation tests
# --------------------------------------------------

def test_build_prompt_rejects_empty_question(generator, sample_schema):
    with pytest.raises(ValueError, match="Business question"):
        generator.build_prompt("", sample_schema)


def test_build_prompt_rejects_empty_schema(generator):
    with pytest.raises(ValueError, match="schema metadata"):
        generator.build_prompt("Show all orders", {})


def test_build_prompt_rejects_invalid_schema(generator):
    with pytest.raises(ValueError, match="schema metadata"):
        generator.build_prompt(
            "Show all orders",
            {"tables": {"orders": {}}},
        )


def test_build_prompt_rejects_unknown_selected_table(
    generator,
    sample_schema,
):
    with pytest.raises(ValueError, match="Unknown tables"):
        generator.build_prompt(
            "Show all payments",
            sample_schema,
            selected_tables=["payments"],
        )


def test_build_prompt_with_selected_tables(generator, sample_schema):
    prompt = generator.build_prompt(
        "Show all orders",
        sample_schema,
        selected_tables=["orders"],
    )

    assert "business.orders" in prompt


# --------------------------------------------------
# Relationship and BFS tests
# --------------------------------------------------

def test_single_selected_table_is_not_expanded(
    generator,
    relationship_schema,
):
    prompt = generator.build_prompt(
        "Show order item details",
        relationship_schema,
        selected_tables=["order_items"],
    )

    included_tables = extract_table_names(prompt)

    assert included_tables == {"order_items"}


def test_minimum_path_between_selected_tables(
    generator,
    relationship_schema,
):
    prompt = generator.build_prompt(
        "Show customer product revenue",
        relationship_schema,
        selected_tables=["customers", "products"],
    )

    included_tables = extract_table_names(prompt)

    assert included_tables == {
        "customers",
        "orders",
        "order_items",
        "products",
    }


def test_minimum_path_excludes_unnecessary_tables(
    generator,
    relationship_schema,
):
    prompt = generator.build_prompt(
        "Show customer and product details",
        relationship_schema,
        selected_tables=["customers", "products"],
    )

    included_tables = extract_table_names(prompt)

    assert "inventory" not in included_tables
    assert "customers" in included_tables
    assert "products" in included_tables


def test_disconnected_tables_raise_error(
    generator,
    relationship_schema,
):
    with pytest.raises(
        ValueError,
        match="No relationship path found",
    ):
        generator.build_prompt(
            "Show customer and inventory details",
            relationship_schema,
            selected_tables=["customers", "inventory"],
        )

def test_equal_length_paths_are_deterministic(generator):
    schema = {
        "schema": "business",
        "tables": {
            "a": {
                "columns": [{"column_name": "id", "data_type": "integer"}],
                "constraints": [
                    {
                        "constraint_type": "FOREIGN KEY",
                        "column_name": "id",
                        "referenced_schema": "business",
                        "referenced_table": "c",
                        "referenced_column": "id",
                    },
                    {
                        "constraint_type": "FOREIGN KEY",
                        "column_name": "id",
                        "referenced_schema": "business",
                        "referenced_table": "b",
                        "referenced_column": "id",
                    },
                ],
            },
            "b": {
                "columns": [{"column_name": "id", "data_type": "integer"}],
                "constraints": [
                    {
                        "constraint_type": "FOREIGN KEY",
                        "column_name": "id",
                        "referenced_schema": "business",
                        "referenced_table": "d",
                        "referenced_column": "id",
                    },
                ],
            },
            "c": {
                "columns": [{"column_name": "id", "data_type": "integer"}],
                "constraints": [
                    {
                        "constraint_type": "FOREIGN KEY",
                        "column_name": "id",
                        "referenced_schema": "business",
                        "referenced_table": "d",
                        "referenced_column": "id",
                    },
                ],
            },
            "d": {
                "columns": [{"column_name": "id", "data_type": "integer"}],
                "constraints": [],
            },
        },
    }

    result = generator._get_related_tables(schema, ["a", "d"])

    assert set(result) == {"a", "b", "d"}

@pytest.mark.parametrize(
    "selected_tables",
    [
        ["orders", "orders"],
        ["orders", ""],
        ["orders", "   "],
        ["orders", 123],
        "orders",
        [None],
    ],
)
def test_build_prompt_rejects_invalid_selected_tables(
    generator,
    sample_schema,
    selected_tables,
):
    with pytest.raises(ValueError, match="selected tables"):
        generator.build_prompt(
            "Show orders",
            sample_schema,
            selected_tables=selected_tables,
        )

def test_ignores_foreign_key_to_external_schema(generator):
    schema = {
        "schema": "business",
        "tables": {
            "orders": {
                "columns": [
                    {"column_name": "customer_id", "data_type": "integer"},
                ],
                "constraints": [
                    {
                        "constraint_type": "FOREIGN KEY",
                        "column_name": "customer_id",
                        "referenced_schema": "external",
                        "referenced_table": "customers",
                        "referenced_column": "customer_id",
                    },
                ],
            },
            "customers": {
                "columns": [
                    {"column_name": "customer_id", "data_type": "integer"},
                ],
                "constraints": [],
            },
        },
    }

    result = generator._get_related_tables(
        schema,
        ["orders", "customers"],
    )

    # External-schema relationships must not connect business tables.
    assert set(result) == {"orders", "customers"}


def test_ignores_foreign_key_to_external_schema(generator):
    schema = {
        "schema": "business",
        "tables": {
            "orders": {
                "columns": [
                    {"column_name": "customer_id", "data_type": "integer"},
                ],
                "constraints": [
                    {
                        "constraint_type": "FOREIGN KEY",
                        "column_name": "customer_id",
                        "referenced_schema": "external",
                        "referenced_table": "customers",
                        "referenced_column": "customer_id",
                    },
                ],
            },
            "customers": {
                "columns": [
                    {"column_name": "customer_id", "data_type": "integer"},
                ],
                "constraints": [],
            },
        },
    }

    with pytest.raises(ValueError, match="No relationship path found"):
        generator._get_related_tables(
            schema,
            ["orders", "customers"],
        )


def test_rejects_malformed_constraints_structure(generator):
    schema = {
        "schema": "business",
        "tables": {
            "orders": {
                "columns": [
                    {"column_name": "order_id", "data_type": "integer"},
                ],
                "constraints": "invalid",
            },
        },
    }

    with pytest.raises(ValueError, match="constraints"):
        generator._get_related_tables(schema, ["orders"])

def test_rejects_incomplete_foreign_key_metadata(generator):
    schema = {
        "schema": "business",
        "tables": {
            "orders": {
                "columns": [
                    {"column_name": "customer_id", "data_type": "integer"},
                ],
                "constraints": [
                    {
                        "constraint_type": "FOREIGN KEY",
                        "column_name": "customer_id",
                        "referenced_schema": "business",
                        "referenced_column": "customer_id",
                    },
                ],
            },
        },
    }

    with pytest.raises(ValueError, match="foreign key metadata"):
        generator._get_related_tables(schema, ["orders"])