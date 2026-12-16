from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    """Single chat message with role and text content."""

    role: str = Field(..., min_length=1)
    content: str


class ChatRequest(BaseModel):
    """OpenAI-compatible chat completion request payload."""

    model: str | None = None
    messages: list[ChatMessage] = Field(..., min_length=1)
    temperature: float | None = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, gt=0)


class ChatChoice(BaseModel):
    """Single chat completion choice."""

    index: int = 0
    message: ChatMessage
    finish_reason: str = "stop"


class UsageInfo(BaseModel):
    """Token usage summary for a chat completion."""

    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)


class ChatResponse(BaseModel):
    """OpenAI-compatible chat completion response with gateway metadata."""

    id: str
    model: str
    choices: list[ChatChoice]
    usage: UsageInfo
    cost_usd: float
    route: str
    routed_to: str = ""
    route_reason: str = ""
    fallback_from: str | None = None
    attempts: int = 1
    cache_status: str
    request_id: str
