from __future__ import annotations

from dataclasses import dataclass, field
from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, Field


AgentName = Literal["research", "data", "summary", "code"]
ProviderName = Literal["openai", "nvidia"]


class HistoryTurn(BaseModel):
    """One earlier question/answer pair, held by the browser and resent with each request."""

    question: str = Field(min_length=1, max_length=2_000)
    answer: str = Field(default="", max_length=4_000)


class ChatRequest(BaseModel):
    query: str = Field(min_length=1, max_length=12_000)
    session_id: str | None = Field(default=None, max_length=128)
    history: list[HistoryTurn] = Field(default_factory=list, max_length=6)


class HealthResponse(BaseModel):
    status: str
    demo_mode: bool
    rag_ready: bool
    database_ready: bool


@dataclass(slots=True)
class Citation:
    source_id: str
    title: str
    uri: str | None = None
    chunk_id: str | None = None
    excerpt: str | None = None
    # Full evidence text the agent was given; used for RAGAS contexts, never sent to the browser.
    context: str | None = field(default=None, repr=False)

    def as_dict(self) -> dict[str, str | None]:
        return {
            "source_id": self.source_id,
            "title": self.title,
            "uri": self.uri,
            "chunk_id": self.chunk_id,
            "excerpt": self.excerpt,
        }


@dataclass(slots=True)
class TraceEvent:
    kind: str
    message: str
    agent: str | None = None
    provider: str | None = None
    model: str | None = None
    reason: str | None = None
    duration_ms: float | None = None
    details: dict[str, object] = field(default_factory=dict)

    def as_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "message": self.message,
            "agent": self.agent,
            "provider": self.provider,
            "model": self.model,
            "reason": self.reason,
            "duration_ms": self.duration_ms,
            "details": self.details,
        }


@dataclass(slots=True)
class AgentResult:
    agent: AgentName
    content: str
    citations: list[Citation] = field(default_factory=list)
    traces: list[TraceEvent] = field(default_factory=list)
    error: str | None = None
    # Single-agent plans skip the worker's own LLM call: the prepared prompt and the agent's
    # system prompt become the streamed final answer instead.
    deferred_prompt: str | None = None
    system_prompt: str | None = None


def _merge_lists(left: list, right: list) -> list:
    return [*left, *right]


class GraphState(TypedDict, total=False):
    query: str
    original_query: str
    history: list[HistoryTurn]
    session_id: str
    planned_agents: list[AgentName]
    plan_reason: str
    complexity_score: int
    needs_current_info: bool
    agent_results: Annotated[list[AgentResult], _merge_lists]
    traces: Annotated[list[TraceEvent], _merge_lists]
    citations: Annotated[list[Citation], _merge_lists]
    final_prompt: str
    final_system_prompt: str
    final_provider: ProviderName
    final_model: str
    final_route_reason: str

