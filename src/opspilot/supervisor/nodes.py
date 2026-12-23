from typing import Literal

from opspilot.llm.groq_provider import GroqProvider
from opspilot.supervisor.state import SupervisorState


VALID_ROUTES = {
    "analyst",
    "rag",
    "both",
    "clarification",
}


def build_routing_node(llm: GroqProvider):
    """Build a node that classifies the user's question."""

    async def routing_node(state: SupervisorState) -> dict:
        question = state["question"]

        prompt = f"""
            You are the routing component of an enterprise operations assistant.

            Classify the user's question into exactly ONE route:

            analyst:
            Questions requiring structured business data, SQL queries,
            calculations, numerical analysis, or trends.

            rag:
            Questions requiring internal policies, SOPs, procedures,
            guidelines, or company documentation.

            both:
            Questions that genuinely require BOTH structured business data
            and internal documentation to produce a complete answer.

            clarification:
            Questions that are ambiguous, lack necessary context,
            or cannot confidently be assigned to another route.

            Rules:
            - Do not answer the user's question.
            - Choose both only when both agents are genuinely needed.
            - Return only one route name.
            - Do not include explanations or additional text.

            User question:
            {question}

            Route:
            """

        try:
            response = await llm.generate(prompt)
            route = response.strip().lower()

            if route not in VALID_ROUTES:
                route = "clarification"

            return {"route": route}

        except Exception as exc:
            return {
                "route": "clarification",
                "error": f"Supervisor routing failed: {exc}",
            }

    return routing_node