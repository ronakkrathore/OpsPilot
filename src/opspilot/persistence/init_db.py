from opspilot.persistence.connection import create_app_engine
from opspilot.persistence.models import Base


def init_db() -> None:
    engine = create_app_engine()

    try:
        Base.metadata.create_all(engine)
        print("Application persistence tables created successfully.")
    finally:
        engine.dispose()


if __name__ == "__main__":
    init_db()