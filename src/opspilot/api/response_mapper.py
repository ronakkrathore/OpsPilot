
from opspilot.api.schemas import QueryResponse, SourceResponse
from opspilot.visualization.schemas import VisualizationResult


def _specialist_succeeded(result: dict) -> bool:
    return (
        isinstance(result, dict)
        and isinstance(result.get("final_answer"), str)
        and bool(result["final_answer"].strip())
        and not result.get("error")
    )


def map_supervisor_response(
    question: str,
    result: dict,
) -> QueryResponse:
    if not isinstance(result, dict):
        raise TypeError("Supervisor result must be a dictionary.")

    route = result.get("route", "clarification")
    error = result.get("error") or None

    analyst_result = result.get("analyst_result") or {}
    rag_result = result.get("rag_result") or {}

    if route == "both":
        analyst_ok = _specialist_succeeded(analyst_result)
        rag_ok = _specialist_succeeded(rag_result)

        if analyst_ok and rag_ok:
            status = "success"
        elif analyst_ok or rag_ok:
            status = "partial"
        else:
            status = "error"

    elif route == "analyst":
        status = (
            "success"
            if not error and _specialist_succeeded(analyst_result)
            else "error"
        )

    elif route == "rag":
        status = (
            "success"
            if not error and _specialist_succeeded(rag_result)
            else "error"
        )

    else:
        status = "error" if error else "success"

    sources = [
        source
        if isinstance(source, SourceResponse)
        else SourceResponse.model_validate(source, from_attributes=True)
        for source in (result.get("sources") or [])
    ]

    visualization_data = result.get("visualization")
    visualization = (
        VisualizationResult.model_validate(visualization_data)
        if visualization_data is not None
        else None
    )

    return QueryResponse(
        question=question,
        route=route,
        status=status,
        final_answer=result.get("final_answer", ""),
        sources=sources,
        error=error,
        visualization=visualization,
    )

