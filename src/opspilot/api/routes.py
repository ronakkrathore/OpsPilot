
import logging
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from starlette.concurrency import run_in_threadpool

from opspilot.api.response_mapper import map_supervisor_response
from opspilot.api.schemas import (
    ConversationDetail,
    ConversationSummary,
    MessageResponse,
    QueryRequest,
    QueryResponse,
)
from opspilot.persistence.repository import ConversationRepository

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["Query"])


def get_supervisor(request: Request):
    return request.app.state.supervisor


def get_repository(request: Request) -> ConversationRepository:
    return request.app.state.conversation_repository


@router.post("/query", response_model=QueryResponse)
async def query(
    payload: QueryRequest,
    supervisor=Depends(get_supervisor),
    repository=Depends(get_repository),
) -> QueryResponse:
    try:
        # Reuse an existing conversation or create a new one.
        if payload.conversation_id:
            conversation = await run_in_threadpool(
                repository.get_conversation,
                payload.conversation_id,
            )
            if conversation is None:
                raise HTTPException(
                    status_code=404,
                    detail="Conversation not found.",
                )
        else:
            title = payload.question[:60].strip()
            if len(payload.question) > 60:
                title = title.rsplit(" ", 1)[0] or title

            conversation = await run_in_threadpool(
                repository.create_conversation,
                title,
            )

        # Persist the user's message before processing.
        await run_in_threadpool(
            repository.add_message,
            conversation.id,
            "user",
            payload.question,
        )

        result = await supervisor.run(payload.question)

        response = map_supervisor_response(
            question=payload.question,
            result=result,
        )

        # Persist the assistant response and its metadata.
        await run_in_threadpool(
            repository.add_message,
            conversation.id,
            "assistant",
            response.final_answer,
            {
                "route": response.route,
                "status": response.status,
                "sources": [
                    source.model_dump(mode="json")
                    for source in response.sources
                ],
                "visualization": (
                    response.visualization.model_dump(mode="json")
                    if response.visualization is not None
                    else None
                ),
            },
        )

        return response.model_copy(
            update={"conversation_id": conversation.id}
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Unexpected error while processing query")
        raise HTTPException(
            status_code=500,
            detail="An internal error occurred while processing the query.",
        ) from exc


@router.get("/conversations", response_model=list[ConversationSummary])
async def list_conversations(
    repository=Depends(get_repository),
) -> list[ConversationSummary]:
    conversations = await run_in_threadpool(
        repository.list_conversations
    )

    return [
        ConversationSummary(
            id=conversation.id,
            title=conversation.title,
            created_at=conversation.created_at,
            updated_at=conversation.updated_at,
        )
        for conversation in conversations
    ]


@router.get(
    "/conversations/{conversation_id}",
    response_model=ConversationDetail,
)
async def get_conversation(
    conversation_id: UUID,
    repository=Depends(get_repository),
) -> ConversationDetail:
    conversation = await run_in_threadpool(
        repository.get_conversation,
        conversation_id,
    )

    if conversation is None:
        raise HTTPException(
            status_code=404,
            detail="Conversation not found.",
        )

    messages = [
        MessageResponse(
            id=message.id,
            role=message.role,
            content=message.content,
            created_at=message.created_at,
            metadata=message.metadata_json,
        )
        for message in conversation.messages
    ]

    return ConversationDetail(
        id=conversation.id,
        title=conversation.title,
        created_at=conversation.created_at,
        updated_at=conversation.updated_at,
        messages=messages,
    )


@router.delete(
    "/conversations/{conversation_id}",
    status_code=204,
)
async def delete_conversation(
    conversation_id: UUID,
    repository=Depends(get_repository),
) -> Response:
    conversation = await run_in_threadpool(
        repository.get_conversation,
        conversation_id,
    )

    if conversation is None:
        raise HTTPException(
            status_code=404,
            detail="Conversation not found.",
        )

    await run_in_threadpool(
        repository.delete_conversation,
        conversation_id,
    )

    return Response(status_code=204)