from uuid import UUID
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator
from opspilot.visualization.schemas import VisualizationResult

class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=5000)
    conversation_id: UUID | None = None

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Question cannot be empty.")
        return value


class SourceResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    document_id: str
    filename: str
    page_start: int
    page_end: int


class QueryResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str
    route: Literal["analyst", "rag", "both", "clarification"]
    status: Literal["success", "partial", "error"]
    final_answer: str
    sources: list[SourceResponse] = Field(default_factory=list)
    error: str | None = None
    conversation_id: UUID | None = None
    visualization: VisualizationResult | None = None


class MessageResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: UUID
    role: Literal["user", "assistant"]
    content: str
    created_at: datetime
    metadata: dict | None = None


class ConversationSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: UUID
    title: str
    created_at: datetime
    updated_at: datetime


class ConversationDetail(ConversationSummary):
    messages: list[MessageResponse] = Field(default_factory=list)