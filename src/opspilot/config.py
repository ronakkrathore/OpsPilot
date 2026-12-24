
import os
from dataclasses import dataclass

from dotenv import load_dotenv


load_dotenv()


@dataclass(frozen=True)
class Settings:
    """Application configuration loaded from environment variables."""

    groq_api_key: str | None
    groq_model: str | None

    # RAG database
    rag_db_host: str = "127.0.0.1"
    rag_db_port: int = 5432
    rag_db_name: str = "opspilot"
    rag_db_user: str = "rag_service"
    rag_db_password: str | None = None

    # Application persistence database
    app_db_host: str = "127.0.0.1"
    app_db_port: int = 5432
    app_db_name: str = "opspilot"
    app_db_user: str = "app_service"
    app_db_password: str | None = None


def get_settings() -> Settings:
    """Load application settings."""

    return Settings(
        groq_api_key=os.getenv("GROQ_API_KEY"),
        groq_model=os.getenv("GROQ_MODEL"),

        rag_db_host=os.getenv("RAG_DB_HOST", "127.0.0.1"),
        rag_db_port=int(os.getenv("RAG_DB_PORT", "5432")),
        rag_db_name=os.getenv("POSTGRES_DB", "opspilot"),
        rag_db_user=os.getenv("RAG_DB_USER", "rag_service"),
        rag_db_password=os.getenv("RAG_DB_PASSWORD"),

        app_db_host=os.getenv("APP_DB_HOST", "127.0.0.1"),
        app_db_port=int(os.getenv("APP_DB_PORT", "5432")),
        app_db_name=os.getenv("APP_DB_NAME", "opspilot"),
        app_db_user=os.getenv("APP_DB_USER", "app_service"),
        app_db_password=os.getenv("APP_DB_PASSWORD"),
    )
