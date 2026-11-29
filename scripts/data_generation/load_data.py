
import os
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL
from sqlalchemy import create_engine, text, Date, DateTime

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "generated"

TABLES = [
    "customers",
    "products",
    "orders",
    "order_items",
    "inventory",
    "returns",
]


def get_database_url() -> URL:
    """Build the PostgreSQL connection URL from environment variables."""

    required_variables = [
        "POSTGRES_DB",
        "POSTGRES_USER",
        "POSTGRES_PASSWORD",
    ]

    missing = [
        variable
        for variable in required_variables
        if not os.environ.get(variable)
    ]

    if missing:
        raise RuntimeError(
            f"Missing environment variables: {', '.join(missing)}"
        )

    return URL.create(
        drivername="postgresql+psycopg",
        username=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
        host="127.0.0.1",
        port=5432,
        database=os.environ["POSTGRES_DB"],
    )


def load_data() -> None:
    """Load generated CSV datasets into PostgreSQL."""

    engine = create_engine(get_database_url())

    try:
        with engine.begin() as connection:
            # Verify database connection.
            database = connection.execute(
                text("SELECT current_database()")
            ).scalar_one()

            print(f"Connected to database: {database}")

            for table_name in TABLES:
                file_path = DATA_DIR / f"{table_name}.csv"

                if not file_path.exists():
                    raise FileNotFoundError(
                        f"Dataset not found: {file_path}"
                    )

                date_columns = {
                    "customers": ["signup_date"],
                    "products": ["created_at"],
                    "orders": ["order_date"],
                    "inventory": ["last_updated"],
                    "returns": ["return_date"],
                }

                dataframe = pd.read_csv(
                    file_path,
                    parse_dates=date_columns.get(table_name, []),
                )

                sql_types = {}

                if table_name == "customers":
                    sql_types["signup_date"] = Date()

                elif table_name in ["products", "inventory", "orders", "returns"]:
                    timestamp_columns = {
                        "products": "created_at",
                        "orders": "order_date",
                        "inventory": "last_updated",
                        "returns": "return_date",
                    }
                    sql_types[timestamp_columns[table_name]] = DateTime()

                dataframe.to_sql(
                    name=table_name,
                    con=connection,
                    schema="business",
                    if_exists="append",
                    index=False,
                    method="multi",
                    chunksize=500,
                    dtype=sql_types,
                )

                print(
                    f"Loaded {len(dataframe)} records "
                    f"into business.{table_name}"
                )

        print("\nAll datasets loaded successfully!")

    finally:
        engine.dispose()


if __name__ == "__main__":
    load_data()
