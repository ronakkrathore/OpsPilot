
from sqlalchemy import URL, create_engine
from sqlalchemy.engine import Engine

from opspilot.config import get_settings


def create_app_engine() -> Engine:
    """Create the SQLAlchemy engine for application persistence."""

    settings = get_settings()

    if not settings.app_db_password:
        raise ValueError("APP_DB_PASSWORD is not configured")

    database_url = URL.create(
        drivername="postgresql+psycopg",
        username=settings.app_db_user,
        password=settings.app_db_password,
        host=settings.app_db_host,
        port=settings.app_db_port,
        database=settings.app_db_name,
    )

    return create_engine(
        database_url,
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=5,
    )
