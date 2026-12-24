
from opspilot.persistence.repository import ConversationRepository


def main():
    repository = ConversationRepository()

    try:
        conversation = repository.create_conversation(
            "Repository test"
        )

        repository.add_message(
            conversation.id,
            "user",
            "How many orders are in the database?",
        )

        repository.add_message(
            conversation.id,
            "assistant",
            "There are 250 orders.",
            metadata={
                "route": "analyst",
                "status": "success",
            },
        )

        saved = repository.get_conversation(conversation.id)

        assert saved is not None
        assert len(saved.messages) == 2

        print("Title:", saved.title)
        print("Messages:", len(saved.messages))
        print("First message:", saved.messages[0].content)
        print("Second message:", saved.messages[1].content)
        print("Metadata:", saved.messages[1].metadata_json)

        assert repository.delete_conversation(conversation.id)

        print("Repository test passed.")

    finally:
        repository.close()


if __name__ == "__main__":
    main()
