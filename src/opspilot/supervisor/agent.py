from opspilot.llm.groq_provider import GroqProvider
from opspilot.supervisor.graph import build_supervisor_graph


class SupervisorAgent:
    """Route user questions to the appropriate specialist agent."""

    def __init__(self):
        self.llm = GroqProvider()
        self.graph = build_supervisor_graph(self.llm)

    async def run(self, question: str) -> dict:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")

        return await self.graph.ainvoke({
            "question": question.strip(),
        })