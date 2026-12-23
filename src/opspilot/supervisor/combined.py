import asyncio
from typing import Any
import re
import json
from opspilot.analyst.agent import AnalystAgent
from opspilot.rag.agent import RAGAgent


async def run_combined_agents(
    analyst_question: str,
    rag_question: str,
    analyst: AnalystAgent,
    rag: RAGAgent,
) -> dict[str, Any]:
    """Run Analyst and RAG concurrently with independent error handling."""

    async def run_analyst():
        try:
            result = await analyst.run(analyst_question)
            return {
                "result": result,
                "error": result.get("error", ""),
            }
        except Exception as exc:
            return {
                "result": {},
                "error": f"Analyst execution failed: {exc}",
            }

    async def run_rag():
        try:
            result = await rag.run(rag_question)
            return {
                "result": result,
                "error": result.get("error", ""),
            }
        except Exception as exc:
            return {
                "result": {},
                "error": f"RAG execution failed: {exc}",
            }

    analyst_output, rag_output = await asyncio.gather(
        run_analyst(),
        run_rag(),
    )

    errors = [
        error
        for error in (analyst_output["error"], rag_output["error"])
        if error
    ]

    return {
        "analyst_result": analyst_output["result"],
        "rag_result": rag_output["result"],
        "errors": errors,
        "analyst_success": not analyst_output["error"],
        "rag_success": not rag_output["error"],
    }

def build_synthesis_prompt(
    question: str,
    analyst_result: dict,
    rag_result: dict,
) -> str:
    """Build a prompt to synthesize Analyst and RAG results."""

    analyst_answer = analyst_result.get("final_answer", "")
    rag_answer = rag_result.get("final_answer", "")

    sources = rag_result.get("sources", [])

    source_details = "\n".join(
        (
            f"- {source.document_id}, "
            f"{source.filename}, "
            f"pages {source.page_start}-{source.page_end}"
        )
        for source in sources
    )

    return f"""
        You are Northstar's enterprise operations assistant.

        Answer the user's question using the two specialist outputs below.

        ANALYST RESULT:
        {analyst_answer}

        RAG DOCUMENTATION RESULT:
        {rag_answer}

        AVAILABLE RAG SOURCES:
        {source_details or "No sources available."}

        RULES:
        1. Use Analyst results for business data and calculations.
        2. Use RAG results for internal policies and procedures.
        3. Do not invent figures, policies, or requirements.
        4. Do not treat a policy as proof of actual business compliance.
        5. Distinguish calculated findings from documented requirements.
        6. Preserve relevant citations from the RAG result.
        7. Identify conflicts or insufficient evidence explicitly.
        8. Answer the user's question clearly and concisely.

        USER QUESTION:
        {question}

        FINAL ANSWER:
        """.strip()


def preserve_rag_citations(
    synthesized_answer: str,
    rag_answer: str,
) -> str:
    """Ensure citations from the RAG answer survive synthesis."""

    citation_pattern = r"\[([A-Z][A-Z0-9-]+,\s*page\s+\d+)\]"

    original_citations = set(
        re.findall(citation_pattern, rag_answer, flags=re.IGNORECASE)
    )

    synthesized_citations = set(
        re.findall(
            citation_pattern,
            synthesized_answer,
            flags=re.IGNORECASE,
        )
    )

    missing_citations = original_citations - synthesized_citations

    if missing_citations:
        citation_text = "\n".join(
            f"- [{citation}]" for citation in sorted(missing_citations)
        )

        synthesized_answer += (
            "\n\nAdditional supporting RAG citations:\n"
            + citation_text
        )

    return synthesized_answer

async def synthesize_combined_answer(
    question: str,
    analyst_result: dict,
    rag_result: dict,
    errors: list[str],
    llm,
) -> str:
    """Synthesize successful specialist outputs."""

    analyst_available = bool(analyst_result.get("final_answer"))
    rag_available = bool(rag_result.get("final_answer"))

    if not analyst_available and not rag_available:
        return "I couldn't complete the requested analysis because both specialist agents failed."

    if errors:
        available_answers = []

        if analyst_available:
            available_answers.append(
                f"Business analysis:\n{analyst_result['final_answer']}"
            )

        if rag_available:
            available_answers.append(
                f"Documentation findings:\n{rag_result['final_answer']}"
            )

        return (
            "\n\n".join(available_answers)
            + "\n\nNote: This is a partial answer because "
            + "; ".join(errors)
        )

    prompt = build_synthesis_prompt(
        question=question,
        analyst_result=analyst_result,
        rag_result=rag_result,
    )

    synthesized_answer = await llm.generate(prompt)

    return preserve_rag_citations(
        synthesized_answer=synthesized_answer,
        rag_answer=rag_result.get("final_answer", ""),
    )

async def decompose_combined_question(
    question: str,
    llm,
) -> dict[str, str]:
    """Split a combined question into specialist-specific questions."""

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Business question cannot be empty")

    prompt = f"""
    You are a task decomposition component for an enterprise
    operations assistant.

    Split the user's question into two specialist-specific questions.

    ANALYST:
    - Handles structured business data.
    - Handles database queries, SQL, numerical calculations,
      and quantitative analysis.
    - Include only tasks answerable using business database records.

    RAG:
    - Handles internal policies, SOPs, procedures, and documentation.
    - Include only tasks answerable using internal company documents.

    RULES:
    - Preserve the user's original intent.
    - Do not answer the question.
    - Do not invent additional requirements.
    - Do not put policy questions in the Analyst task.
    - Do not put database calculations in the RAG task.
    - Each task must be independently understandable.
    - Return valid JSON only.

    Required structure:
    {{
        "analyst_question": "Database-related task",
        "rag_question": "Documentation-related task"
    }}

    USER QUESTION:
    {question}
    """

    response = await llm.generate(prompt)

    try:
        result = json.loads(response)
    except json.JSONDecodeError as exc:
        raise ValueError(
            "Question decomposition returned invalid JSON"
        ) from exc

    if not isinstance(result, dict):
        raise ValueError("Decomposition response must be a JSON object")

    analyst_question = result.get("analyst_question")
    rag_question = result.get("rag_question")

    if (
        not isinstance(analyst_question, str)
        or not analyst_question.strip()
    ):
        raise ValueError("Invalid Analyst question from decomposition")

    if (
        not isinstance(rag_question, str)
        or not rag_question.strip()
    ):
        raise ValueError("Invalid RAG question from decomposition")

    return {
        "analyst_question": analyst_question.strip(),
        "rag_question": rag_question.strip(),
    }