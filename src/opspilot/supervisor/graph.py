from langgraph.graph import END, START, StateGraph

from opspilot.analyst.agent import AnalystAgent
from opspilot.rag.agent import RAGAgent
from opspilot.supervisor.nodes import build_routing_node
from opspilot.supervisor.state import SupervisorState
from opspilot.supervisor.combined import (
    run_combined_agents,
    synthesize_combined_answer,
    decompose_combined_question
)

def route_query(state: SupervisorState) -> str:
    return state["route"]


def build_supervisor_graph(
    llm,
    analyst=None,
    rag=None,
):
    """Build the Supervisor routing graph."""

    def get_analyst():
        nonlocal analyst
        if analyst is None:
            analyst = AnalystAgent()
        return analyst

    def get_rag():
        nonlocal rag
        if rag is None:
            rag = RAGAgent()
        return rag

    builder = StateGraph(SupervisorState)


    async def analyst_node(state: SupervisorState) -> dict:
        try:
            result = await get_analyst().run(state["question"])

            return {
                "analyst_result": result,
                "visualization": result.get("visualization"),
                "final_answer": result.get("final_answer", ""),
                "sources": [],
                "error": result.get("error", ""),
            }

        except Exception as exc:
            return {
                "analyst_result": {},
                "visualization": None,
                "final_answer": "I couldn't complete the business data analysis.",
                "sources": [],
                "error": f"Analyst execution failed: {exc}",
            }

    async def rag_node(state: SupervisorState) -> dict:
        try:
            result = await get_rag().run(state["question"])

            return {
                "rag_result": result,
                "final_answer": result["final_answer"],
                "sources": result["sources"],
                "error": result.get("error", ""),
                "visualization": None,
            }

        except Exception as exc:
            return {
                "rag_result": {},
                "visualization": None,
                "final_answer": "I couldn't retrieve an answer from internal documentation.",
                "sources": [],
                "error": f"RAG execution failed: {exc}",
            }

    async def both_node(state: SupervisorState) -> dict:
        question = state["question"]

        try:
            decomposed = await decompose_combined_question(
                question=question,
                llm=llm,
            )
        except Exception as exc:
            return {
                "analyst_result": {},
                "rag_result": {},
                "final_answer": (
                    "I couldn't safely separate your question into "
                    "business-data and documentation tasks. "
                    "Please try rephrasing it."
                ),
                "sources": [],
                "error": f"Question decomposition failed: {exc}",
            }

        combined_result = await run_combined_agents(
            analyst_question=decomposed["analyst_question"],
            rag_question=decomposed["rag_question"],
            analyst=get_analyst(),
            rag=get_rag(),
        )

        answer = await synthesize_combined_answer(
            question=question,
            analyst_result=combined_result["analyst_result"],
            rag_result=combined_result["rag_result"],
            errors=combined_result["errors"],
            llm=llm,
        )

        return {
            "analyst_result": combined_result["analyst_result"],
            "rag_result": combined_result["rag_result"],
            "visualization": combined_result["analyst_result"].get("visualization"),
            "final_answer": answer,
            "sources": combined_result["rag_result"].get("sources", []),
            "error": "; ".join(combined_result["errors"]),
        }

    async def clarification_node(state: SupervisorState) -> dict:
        if state.get("error"):
            return {
                "final_answer": (
                    "I couldn't determine how to route your question "
                    "because the routing service is temporarily unavailable. "
                    "Please try again."
                )
            }

        return {
            "final_answer": (
                "Could you clarify whether your question concerns "
                "business data, internal documentation, or both?"
            )
        }


    builder.add_node("route", build_routing_node(llm))
    builder.add_node("analyst", analyst_node)
    builder.add_node("rag", rag_node)
    builder.add_node("clarification", clarification_node)
    builder.add_node("both", both_node)

    

    builder.add_edge(START, "route")

    builder.add_conditional_edges(
        "route",
        route_query,
        {
            "analyst": "analyst",
            "rag": "rag",
            "both": "both",
            "clarification": "clarification",
        },
    )

    for node in ("analyst", "rag", "both", "clarification"):
        builder.add_edge(node, END)

    return builder.compile()