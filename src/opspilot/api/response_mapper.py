from opspilot.api.schemas import QueryResponse, SourceResponse


def map_supervisor_response(
    question: str,
    result: dict,
) -> QueryResponse:
    route = result.get("route", "clarification")
    error = result.get("error") or None

    analyst_result = result.get("analyst_result") or {}
    rag_result = result.get("rag_result") or {}

    if route == "both":
        analyst_ok = (
            bool(analyst_result)
            and not analyst_result.get("error")
        )
        rag_ok = (
            bool(rag_result)
            and not rag_result.get("error")
        )

        if analyst_ok and rag_ok:
            status = "success"
        elif analyst_ok or rag_ok:
            status = "partial"
        else:
            status = "error"

    elif route == "analyst":
        status = (
            "error"
            if error or not analyst_result
            or analyst_result.get("error")
            else "success"
        )

    elif route == "rag":
        status = (
            "error"
            if error or not rag_result
            or rag_result.get("error")
            else "success"
        )

    else:
        status = "error" if error else "success"

    sources = [
        source
        if isinstance(source, SourceResponse)
        else SourceResponse.model_validate(source, from_attributes=True)
        for source in (result.get("sources") or [])
    ]

    return QueryResponse(
        question=question,
        route=route,
        status=status,
        final_answer=result.get("final_answer", ""),
        sources=sources,
        error=error,
    )
