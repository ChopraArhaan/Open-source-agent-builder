"""Request and response schemas for the FastAPI layer."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.agent_builder.config.schema import ExecutionConfig
from src.agent_builder.memory.models import StoredMessage
from src.agent_builder.models import LLMMessage, RunEvent


class RunOverrides(BaseModel):
    """Per-request execution, LLM, and tool overrides."""

    model_config = ConfigDict(extra="forbid")

    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, gt=0)
    max_iterations: int | None = Field(default=None, ge=1)
    timeout_seconds: float | None = Field(default=None, gt=0.0)
    max_repeats: int | None = Field(default=None, ge=2)
    system_prompt: str | None = Field(default=None, min_length=1)
    provider: str | None = Field(default=None, min_length=1)
    model: str | None = Field(default=None, min_length=1)
    tools: list[str] | None = None

    @field_validator("tools")
    @classmethod
    def _validate_unique_tools(cls, v: list[str] | None) -> list[str] | None:
        if v is None:
            return None
        seen: set[str] = set()
        duplicates: list[str] = []
        for tool in v:
            if tool in seen and tool not in duplicates:
                duplicates.append(tool)
            seen.add(tool)
        if duplicates:
            raise ValueError(f"Duplicate tools found in overrides: {duplicates}")
        return v


class RunRequest(BaseModel):
    """Payload for invoking an agent."""

    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(min_length=1, description="User instruction or prompt")
    session_messages: list[LLMMessage] = Field(
        default_factory=list,
        description="Optional prior conversation context",
    )
    session_id: str | None = Field(
        default=None,
        description="Optional persisted session ID for multi-turn memory",
    )
    overrides: RunOverrides | None = Field(
        default=None,
        description="Optional per-request execution, LLM, and tool overrides",
    )
    include_trace: bool = Field(
        default=False,
        description="Include ExecutionTracer summary in the response or final SSE event",
    )


class RunResponse(BaseModel):
    """Synchronous outcome of an agent execution."""

    agent_name: str
    final_answer: str
    events: list[RunEvent]
    session_id: str | None = None
    trace: dict[str, Any] | None = None


class CreateSessionRequest(BaseModel):
    """Payload for creating a new persisted conversation session."""

    agent: str = Field(min_length=1, description="Agent name bound to this session")
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Optional JSON-safe session metadata",
    )


class SessionResponse(BaseModel):
    """Full representation of a persisted session including its messages."""

    session_id: str
    agent: str
    created_at: datetime
    updated_at: datetime
    metadata: dict[str, Any]
    messages: list[StoredMessage]


class SessionSummaryResponse(BaseModel):
    """Compact summary of a persisted session for list endpoints."""

    session_id: str
    agent: str
    created_at: datetime
    updated_at: datetime
    metadata: dict[str, Any]
    message_count: int


class AgentSummary(BaseModel):
    """High-level summary of an available agent."""

    name: str
    version: str
    description: str
    tools: list[str]
    provider: str
    model: str
    temperature: float
    max_tokens: int | None = None
    execution: ExecutionConfig


class ProviderSummary(BaseModel):
    """Supported LLM provider metadata for the UI (no hardcoded model lists)."""

    name: str
    requires_api_key: bool
    env_var: str | None = None


class ToolSummary(BaseModel):
    """Specification of an available tool."""

    name: str
    description: str
    parameters: dict[str, Any]
    timeout_seconds: float
