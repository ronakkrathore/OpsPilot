
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from opspilot.persistence.connection import create_app_engine
from opspilot.persistence.models import Conversation, Message


class ConversationRepository:
    """Handle conversation and message persistence."""

    def __init__(self, engine=None):
        self.engine = engine or create_app_engine()

    def create_conversation(self, title: str) -> Conversation:
        """Create and return a new conversation."""

        with Session(self.engine) as session:
            conversation = Conversation(title=title)
            session.add(conversation)
            session.commit()
            session.refresh(conversation)

            return conversation

    def get_conversation(self, conversation_id: UUID) -> Conversation | None:
        """Retrieve a conversation with its messages."""

        with Session(self.engine) as session:
            statement = (
                select(Conversation)
                .options(selectinload(Conversation.messages))
                .where(Conversation.id == conversation_id)
            )

            return session.scalar(statement)

    def list_conversations(self) -> list[Conversation]:
        """Return conversations ordered by most recently updated."""

        with Session(self.engine) as session:
            statement = select(Conversation).order_by(
                Conversation.updated_at.desc()
            )

            return list(session.scalars(statement).all())

    def add_message(
        self,
        conversation_id: UUID,
        role: str,
        content: str,
        metadata: dict | None = None,
    ) -> Message:
        """Save a message and update conversation activity."""

        with Session(self.engine) as session:
            conversation = session.get(Conversation, conversation_id)

            if conversation is None:
                raise ValueError("Conversation not found.")

            message = Message(
                conversation_id=conversation_id,
                role=role,
                content=content,
                metadata_json=metadata,
            )

            conversation.updated_at = func.now()

            session.add(message)
            session.commit()
            session.refresh(message)

            return message

    def delete_conversation(self, conversation_id: UUID) -> bool:
        """Delete a conversation and its associated messages."""

        with Session(self.engine) as session:
            conversation = session.get(Conversation, conversation_id)

            if conversation is None:
                return False

            session.delete(conversation)
            session.commit()

            return True

    def close(self) -> None:
        """Dispose of the repository's database engine."""

        self.engine.dispose()
