import pytest

from opspilot.analyst.sql_validator import SQLQueryValidator


@pytest.fixture
def validator():
    return SQLQueryValidator()


@pytest.fixture
def schema():
    return {
        "schema": "business",
        "tables": {
            "customers": {},
            "orders": {},
            "order_items": {},
            "products": {},
        },
    }


def test_valid_select(validator, schema):
    query = "SELECT order_id FROM business.orders"

    result = validator.validate(query, schema)

    assert "SELECT" in result
    assert "business.orders" in result


def test_valid_join(validator, schema):
    query = """
        SELECT o.order_id, c.customer_id
        FROM business.orders AS o
        JOIN business.customers AS c
            ON o.customer_id = c.customer_id
    """

    result = validator.validate(query, schema)

    assert "JOIN" in result


def test_valid_cte(validator, schema):
    query = """
        WITH recent_orders AS (
            SELECT order_id
            FROM business.orders
        )
        SELECT order_id
        FROM recent_orders
    """

    result = validator.validate(query, schema)

    assert "recent_orders" in result


def test_valid_union(validator, schema):
    query = """
        SELECT customer_id FROM business.orders
        UNION
        SELECT customer_id FROM business.customers
    """

    result = validator.validate(query, schema)

    assert "UNION" in result


def test_reject_empty_query(validator, schema):
    with pytest.raises(ValueError, match="cannot be empty"):
        validator.validate("", schema)


def test_reject_multiple_statements(validator, schema):
    query = """
        SELECT order_id FROM business.orders;
        DELETE FROM business.orders;
    """

    with pytest.raises(ValueError, match="Exactly one"):
        validator.validate(query, schema)


def test_reject_insert(validator, schema):
    query = """
        INSERT INTO business.orders (customer_id)
        VALUES (1)
    """

    with pytest.raises(ValueError, match="Only SELECT"):
        validator.validate(query, schema)


def test_reject_update_inside_cte(validator, schema):
    query = """
        WITH changed AS (
            UPDATE business.orders
            SET status = 'Shipped'
            RETURNING order_id
        )
        SELECT order_id FROM changed
    """

    with pytest.raises(ValueError):
        validator.validate(query, schema)


def test_reject_unknown_table(validator, schema):
    query = "SELECT * FROM business.payments"

    with pytest.raises(ValueError, match="not in the allowed schema"):
        validator.validate(query, schema)


def test_reject_unqualified_table(validator, schema):
    query = "SELECT * FROM orders"

    with pytest.raises(ValueError, match="must belong"):
        validator.validate(query, schema)


def test_reject_external_schema(validator, schema):
    query = "SELECT * FROM public.users"

    with pytest.raises(ValueError, match="must belong"):
        validator.validate(query, schema)


def test_reject_select_into(validator, schema):
    query = """
        SELECT order_id
        INTO business.new_orders
        FROM business.orders
    """

    with pytest.raises(ValueError):
        validator.validate(query, schema)


def test_reject_dangerous_function(validator, schema):
    query = "SELECT pg_sleep(10)"

    with pytest.raises(ValueError, match="Disallowed SQL function"):
        validator.validate(query, schema)

def test_quoted_cte_name_is_case_sensitive(validator, schema):
    query = """
        WITH "Orders" AS (
            SELECT order_id
            FROM business.orders
        )
        SELECT order_id
        FROM orders
    """

    with pytest.raises(ValueError, match="must belong"):
        validator.validate(query, schema)


def test_exact_quoted_cte_reference_is_valid(validator, schema):
    query = """
        WITH "Orders" AS (
            SELECT order_id
            FROM business.orders
        )
        SELECT order_id
        FROM "Orders"
    """

    result = validator.validate(query, schema)

    assert '"Orders"' in result