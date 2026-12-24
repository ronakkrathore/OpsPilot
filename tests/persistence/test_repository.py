
import os
import time
from datetime import datetime, timedelta, timezone
from uuid import UUID

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session

from opspilot.persistence.models import Base, Conversation, Message
from opspilot.persistence.repository import ConversationRepository


@pytest.fixture
def repository():
    database_url = os.getenv("OPSPILOT_TEST_DATABASE_URL")

    if not database_url:
        pytest.skip(
            "Set OPSPILOT_TEST_DATABASE_URL to run persistence tests."
        )

    engine = create_engine(database_url, pool_pre_ping=True)

    # Safety check: never run these tests against a non-test database.
    database_name = engine.url.database or ""
    if not database_name.endswith("_test"):
        engine.dispose()
        pytest.fail(
            "OPSPILOT_TEST_DATABASE_URL must point to a database "
            "whose name ends with '_test'."
        )

    try:
        with engine.begin() as connection:
            connection.execute(
                text('CREATE SCHEMA IF NOT EXISTS "app"')
            )

        Base.metadata.create_all(engine)

        yield ConversationRepository(engine=engine)

    finally:
        Base.metadata.drop_all(engine)
        engine.dispose()


def test_create_conversation(repository):
    conversation = repository.create_conversation("Test conversation")

    assert isinstance(conversation.id, UUID)
    assert conversation.title == "Test conversation"
    assert conversation.created_at is not None
    assert conversation.updated_at is not None


def test_get_conversation(repository):
    created = repository.create_conversation("Retrieve me")

    retrieved = repository.get_conversation(created.id)

    assert retrieved is not None
    assert retrieved.id == created.id
    assert retrieved.title == "Retrieve me"
    assert retrieved.messages == []


def test_get_missing_conversation_returns_none(repository):
    result = repository.get_conversation(UUID(
        "00000000-0000-0000-0000-000000000001"
    ))

    assert result is None


def test_list_conversations(repository):
    first = repository.create_conversation("First")
    second = repository.create_conversation("Second")

    # Set deterministic timestamps to verify descending ordering.
    with Session(repository.engine) as session:
        first_record = session.get(Conversation, first.id)
        second_record = session.get(Conversation, second.id)

        first_record.updated_at = datetime(
            2026, 1, 1, tzinfo=timezone.utc
        )
        second_record.updated_at = datetime(
            2026, 1, 2, tzinfo=timezone.utc
        )
        session.commit()

    conversations = repository.list_conversations()

    assert [item.id for item in conversations] == [
        second.id,
        first.id,
    ]


def test_add_message(repository):
    conversation = repository.create_conversation("Message test")

    message = repository.add_message(
        conversation_id=conversation.id,
        role="user",
        content="Show me total sales.",
        metadata={"source": "test"},
    )

    assert isinstance(message.id, UUID)
    assert message.conversation_id == conversation.id
    assert message.role == "user"
    assert message.content == "Show me total sales."
    assert message.metadata_json == {"source": "test"}


def test_add_message_without_metadata(repository):
    conversation = repository.create_conversation("No metadata")

    message = repository.add_message(
        conversation_id=conversation.id,
        role="assistant",
        content="Here is the result.",
    )

    assert message.metadata_json is None


def test_add_message_updates_conversation_timestamp(repository):
    conversation = repository.create_conversation("Timestamp test")
    original_updated_at = conversation.updated_at

    # Ensure the next transaction gets a later timestamp.
    time.sleep(0.02)

    repository.add_message(
        conversation_id=conversation.id,
        role="user",
        content="Update activity.",
    )

    updated = repository.get_conversation(conversation.id)

    assert updated is not None
    assert updated.updated_at > original_updated_at


def test_add_message_to_missing_conversation_raises(repository):
    missing_id = UUID("00000000-0000-0000-0000-000000000002")

    with pytest.raises(ValueError, match="Conversation not found"):
        repository.add_message(
            conversation_id=missing_id,
            role="user",
            content="This should fail.",
        )


def test_delete_conversation(repository):
    conversation = repository.create_conversation("Delete me")

    repository.add_message(
        conversation_id=conversation.id,
        role="user",
        content="Test message",
    )

    deleted = repository.delete_conversation(conversation.id)

    assert deleted is True
    assert repository.get_conversation(conversation.id) is None


def test_delete_conversation_cascades_messages(repository):
    conversation = repository.create_conversation("Cascade test")

    message = repository.add_message(
        conversation_id=conversation.id,
        role="user",
        content="This message should be deleted.",
    )

    assert repository.delete_conversation(conversation.id) is True

    with Session(repository.engine) as session:
        assert session.get(Message, message.id) is None


def test_delete_missing_conversation_returns_false(repository):
    missing_id = UUID("00000000-0000-0000-0000-000000000003")

    assert repository.delete_conversation(missing_id) is False
