from sqlalchemy import select

from opspilot.persistence.connection import create_app_engine
from opspilot.persistence.models import Conversation, Message


def main() -> None:
    engine = create_app_engine()

    try:
        with engine.begin() as session_connection:
            from sqlalchemy.orm import Session

            with Session(bind=session_connection) as session:
                conversation = Conversation(title="Persistence test")

                session.add(conversation)
                session.flush()

                message = Message(
                    conversation_id=conversation.id,
                    role="user",
                    content="Testing conversation persistence.",
                )

                session.add(message)
                session.flush()

                saved_conversation = session.scalar(
                    select(Conversation).where(
                        Conversation.id == conversation.id
                    )
                )

                saved_message = session.scalar(
                    select(Message).where(
                        Message.conversation_id == conversation.id
                    )
                )

                assert saved_conversation is not None
                assert saved_message is not None

                print("Conversation:", saved_conversation.title)
                print("Message:", saved_message.content)
                print("Database user: app_service")

                session.delete(saved_conversation)

        print("Persistence CRUD test passed.")

    finally:
        engine.dispose()


if __name__ == "__main__":
    main()