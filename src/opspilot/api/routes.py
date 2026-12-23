
import logging

from fastapi import APIRouter, Depends, HTTPException, Request

from opspilot.api.response_mapper import map_supervisor_response
from opspilot.api.schemas import QueryRequest, QueryResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["Query"])


def get_supervisor(request: Request):
    return request.app.state.supervisor


@router.post("/query", response_model=QueryResponse)
async def query(
    payload: QueryRequest,
    supervisor=Depends(get_supervisor),
) -> QueryResponse:
    try:
        result = await supervisor.run(payload.question)

        return map_supervisor_response(
            question=payload.question,
            result=result,
        )

    except Exception as exc:
        logger.exception("Unexpected error while processing query")

        raise HTTPException(
            status_code=500,
            detail="An internal error occurred while processing the query.",
        ) from exc
