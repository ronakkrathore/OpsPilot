from typing import Any, Literal, TypedDict


class SupervisorState(TypedDict, total=False):
    question: str

    # Routing
    route: Literal[
        "analyst",
        "rag",
        "both",
        "clarification",
    ]

    # Agent outputs
    analyst_result: dict[str, Any]
    rag_result: dict[str, Any]
    visualization: dict[str, Any] | None

    # Final response
    final_answer: str
    sources: list[Any]
    error: str