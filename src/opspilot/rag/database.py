import psycopg
from pgvector.psycopg import register_vector

from opspilot.config import get_settings


def get_rag_connection() -> psycopg.Connection:
    """Create a PostgreSQL connection using the RAG service account."""

    settings = get_settings()

    if not settings.rag_db_password:
        raise ValueError("RAG_DB_PASSWORD is not configured")

    conn = psycopg.connect(
        host=settings.rag_db_host,
        port=settings.rag_db_port,
        dbname=settings.rag_db_name,
        user=settings.rag_db_user,
        password=settings.rag_db_password,
        connect_timeout=10,
    )

    register_vector(conn)

    return conn