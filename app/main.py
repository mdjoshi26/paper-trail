from __future__ import annotations

import json
import logging
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.agents import AgentDependencies
from app.config import Settings, get_settings
from app.data_tool import DataService
from app.graph import MultiAgentGraph
from app.mcp_client import TavilyMCPClient
from app.models import ChatRequest, Citation, HealthResponse, TraceEvent
from app.prompts import SYNTHESIS_PROMPT
from app.providers import LLMGateway, ProviderError
from app.rag import RAGService
from app.routing import ProviderRouter


logger = logging.getLogger("papertrail")


def encode_sse(event: str, payload: dict[str, object]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def create_app(settings: Settings | None = None) -> FastAPI:
    config = settings or get_settings()
    logging.basicConfig(level=config.log_level)

    router = ProviderRouter(config)
    llm = LLMGateway(config)
    rag = RAGService(config)
    data = DataService(config)
    tavily = TavilyMCPClient(config)
    dependencies = AgentDependencies(router=router, llm=llm, rag=rag, data=data, tavily=tavily)
    orchestration = MultiAgentGraph(dependencies)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        data.initialize()
        logger.info(
            "Application started demo_mode=%s rag_ready=%s tavily_configured=%s",
            config.effective_demo_mode,
            rag.ready,
            tavily.configured,
        )
        yield

    app = FastAPI(
        title="PaperTrail Research Paper Assistant",
        version="1.0.0",
        lifespan=lifespan,
    )
    static_dir = Path(__file__).resolve().parent.parent / "static"
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(static_dir / "index.html")

    @app.get("/api/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            demo_mode=config.effective_demo_mode,
            rag_ready=rag.ready,
            database_ready=data.ready,
        )

    @app.post("/api/chat")
    async def chat(request: ChatRequest) -> StreamingResponse:
        query = request.query.strip()
        if not query:
            raise HTTPException(status_code=422, detail="Query cannot be blank")
        if len(query) > config.max_query_chars:
            raise HTTPException(status_code=413, detail="Query exceeds configured limit")
        session_id = request.session_id or str(uuid.uuid4())

        async def event_stream() -> AsyncIterator[str]:
            yield encode_sse(
                "status",
                {
                    "message": "Orchestration started",
                    "session_id": session_id,
                    "demo_mode": config.effective_demo_mode,
                },
            )
            try:
                history = request.history[-config.history_max_turns :] if config.history_max_turns else []
                state = await orchestration.invoke(query, session_id, history)
                for trace in state.get("traces", []):
                    yield encode_sse("trace", trace.as_dict())

                for citation in _deduplicate_citations(state.get("citations", [])):
                    yield encode_sse("citation", citation.as_dict())

                provider = state["final_provider"]
                model = state["final_model"]
                emitted_token = False
                try:
                    async for token in llm.stream(
                        provider,
                        model,
                        state.get("final_system_prompt", SYNTHESIS_PROMPT),
                        state["final_prompt"],
                    ):
                        emitted_token = True
                        yield encode_sse("token", {"text": token})
                except ProviderError as primary_error:
                    if emitted_token:
                        raise ProviderError(
                            "Final provider stream ended after partial output; refusing to append a duplicate fallback answer"
                        ) from primary_error
                    alternate = "nvidia" if provider == "openai" else "openai"
                    alternate_model = config.nvidia_model if alternate == "nvidia" else config.openai_model
                    fallback = TraceEvent(
                        kind="provider_fallback",
                        agent="supervisor",
                        provider=alternate,
                        model=alternate_model,
                        message="Final synthesis switched providers after an API failure.",
                        reason=str(primary_error),
                    )
                    yield encode_sse("trace", fallback.as_dict())
                    async for token in llm.stream(
                        alternate,
                        alternate_model,
                        state.get("final_system_prompt", SYNTHESIS_PROMPT),
                        state["final_prompt"],
                    ):
                        yield encode_sse("token", {"text": token})

                yield encode_sse(
                    "done",
                    {
                        "session_id": session_id,
                        "agents": state.get("planned_agents", []),
                        "standalone_query": state.get("query"),
                    },
                )
            except Exception as exc:
                logger.exception("Chat orchestration failed")
                yield encode_sse(
                    "error",
                    {
                        "message": "The request could not be completed.",
                        "detail": str(exc) if config.app_env != "production" else None,
                    },
                )

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    return app


def _deduplicate_citations(citations: list[Citation]) -> list[Citation]:
    unique: dict[tuple[str, str | None], Citation] = {}
    for citation in citations:
        unique[(citation.source_id, citation.chunk_id)] = citation
    return list(unique.values())


app = create_app()

