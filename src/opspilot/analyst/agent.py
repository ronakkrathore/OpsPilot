
from opspilot.analyst.analysis_planner import AnalysisPlanner
from opspilot.analyst.graph import build_analyst_graph
from opspilot.analyst.python_sandbox import PythonSandbox
from opspilot.analyst.schema_inspector import SchemaInspector
from opspilot.analyst.sql_executor import SQLExecutor
from opspilot.analyst.sql_generator import SQLQueryGenerator
from opspilot.llm.groq_provider import GroqProvider
from opspilot.tools.dbhub_client import DBHubClient


class AnalystAgent:
    """Compose and run the Analyst LangGraph workflow."""

    def __init__(self):
        self.db_client = DBHubClient()
        self.llm = GroqProvider()

        self.schema_inspector = SchemaInspector(self.db_client)
        self.planner = AnalysisPlanner(self.llm)
        self.sql_generator = SQLQueryGenerator()
        self.sql_executor = SQLExecutor(self.db_client)
        self.python_sandbox = PythonSandbox()

        self.graph = build_analyst_graph(
            schema_inspector=self.schema_inspector,
            planner=self.planner,
            sql_generator=self.sql_generator,
            sql_executor=self.sql_executor,
            python_sandbox=self.python_sandbox,
            llm=self.llm,
        )

    async def run(self, question: str) -> dict:
        """Execute a business question through the Analyst graph."""

        await self.db_client.connect()

        try:
            return await self.graph.ainvoke({
                "question": question,
            })
        finally:
            await self.db_client.disconnect()
