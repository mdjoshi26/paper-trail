from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass

from app.code_tool import inspect_code
from app.data_tool import SCHEMA_DESCRIPTION, DataService, extract_sql, format_table
from app.mcp_client import TavilyMCPClient
from app.models import AgentName, AgentResult, Citation, TraceEvent
from app.prompts import (
    CODE_PROMPT,
    DATA_PROMPT,
    RESEARCH_PROMPT,
    SQL_WRITER_PROMPT,
    SUMMARY_PROMPT,
)
from app.providers import LLMGateway, ProviderError
from app.rag import RAGService, dominant_paper, format_retrieved_context
from app.routing import ProviderRouter, RouteDecision


PAPER_SCOPED_K = 3
TIMEOUT_EVIDENCE_CHARS = 8_000
# Appended to a worker's prompt only when several agents run; its system prompt is unchanged.
WORKER_NOTE_INSTRUCTION = (
    "\n\nOUTPUT FORMAT: other agents are working on the same question and a synthesis step "
    "will merge your note with theirs. Reply with at most 8 concise bullet findings, each "
    "with its citation ids copied exactly, plus one line on any gap in the evidence. No "
    "introduction or conclusion."
)


def _unique_chunks(chunks: list) -> list:
    seen: set[str] = set()
    return [chunk for chunk in chunks if not (chunk.chunk_id in seen or seen.add(chunk.chunk_id))]


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)


@dataclass(slots=True)
class AgentDependencies:
    router: ProviderRouter
    llm: LLMGateway
    rag: RAGService
    data: DataService
    tavily: TavilyMCPClient


class BaseAgent:
    name: AgentName
    system_prompt: str

    def __init__(self, dependencies: AgentDependencies):
        self.deps = dependencies

    async def run(self, query: str, *, defer_generation: bool = False) -> AgentResult:
        started = time.perf_counter()
        settings = self.deps.router.settings
        decision = self.deps.router.choose(query, self.name)
        traces = [self._route_trace(decision)]
        citations: list[Citation] = []
        try:
            prompt, tool_traces, citations = await self.build_prompt(query)
            traces.extend(tool_traces)
            if defer_generation:
                traces.append(
                    TraceEvent(
                        kind="agent_complete",
                        agent=self.name,
                        message=(
                            f"{self.name.title()} Agent prepared its evidence; as the only agent planned, "
                            "its answer streams directly as the final response."
                        ),
                        duration_ms=_elapsed_ms(started),
                    )
                )
                return AgentResult(
                    agent=self.name,
                    content="",
                    citations=citations,
                    traces=traces,
                    deferred_prompt=prompt,
                    system_prompt=self.system_prompt,
                )
            try:
                content, fallback_trace = await asyncio.wait_for(
                    self._generate_with_fallback(decision, prompt + WORKER_NOTE_INSTRUCTION),
                    timeout=settings.worker_timeout_seconds,
                )
            except TimeoutError:
                return self._timed_out(prompt, citations, traces, started)
            if fallback_trace:
                traces.append(fallback_trace)
            traces.append(
                TraceEvent(
                    kind="agent_complete",
                    agent=self.name,
                    message=f"{self.name.title()} Agent completed.",
                    duration_ms=round((time.perf_counter() - started) * 1000, 1),
                    details={
                        "note_max_output_tokens": settings.worker_max_output_tokens,
                        "openai_reasoning_effort": settings.worker_reasoning_effort,
                        "timeout_s": settings.worker_timeout_seconds,
                    },
                )
            )
            return AgentResult(
                agent=self.name,
                content=content,
                citations=citations,
                traces=traces,
            )
        except Exception as exc:
            traces.append(
                TraceEvent(
                    kind="agent_error",
                    agent=self.name,
                    message=f"{self.name.title()} Agent failed without collapsing the graph.",
                    reason=str(exc),
                    duration_ms=round((time.perf_counter() - started) * 1000, 1),
                )
            )
            return AgentResult(
                agent=self.name,
                content="",
                citations=citations,
                traces=traces,
                error=str(exc),
            )

    async def build_prompt(self, query: str) -> tuple[str, list[TraceEvent], list[Citation]]:
        raise NotImplementedError

    def _timed_out(
        self, prompt: str, citations: list[Citation], traces: list[TraceEvent], started: float
    ) -> AgentResult:
        """The note took too long; keep the tool evidence so synthesis can still cite it."""
        limit = self.deps.router.settings.worker_timeout_seconds
        error = f"Worker note exceeded the {limit:g}s timeout; synthesis uses its retrieved evidence instead."
        traces.append(
            TraceEvent(
                kind="agent_error",
                agent=self.name,
                message=f"{self.name.title()} Agent timed out without collapsing the graph.",
                reason=error,
                duration_ms=_elapsed_ms(started),
                details={"timeout_s": limit, "evidence_kept": True, "citations_kept": len(citations)},
            )
        )
        return AgentResult(
            agent=self.name,
            content=prompt[:TIMEOUT_EVIDENCE_CHARS],
            citations=citations,
            traces=traces,
            error=error,
        )

    async def _generate_with_fallback(
        self, decision: RouteDecision, prompt: str
    ) -> tuple[str, TraceEvent | None]:
        settings = self.deps.router.settings
        try:
            content = await self.deps.llm.generate(
                decision.provider,
                decision.model,
                self.system_prompt,
                prompt,
                max_output_tokens=settings.worker_max_output_tokens,
                reasoning_effort=settings.worker_reasoning_effort,
            )
            return content, None
        except ProviderError as primary_error:
            alternate = "nvidia" if decision.provider == "openai" else "openai"
            alternate_model = (
                self.deps.router.settings.nvidia_model
                if alternate == "nvidia"
                else self.deps.router.settings.openai_model
            )
            content = await self.deps.llm.generate(
                alternate,
                alternate_model,
                self.system_prompt,
                prompt,
                max_output_tokens=settings.worker_max_output_tokens,
                reasoning_effort=settings.worker_reasoning_effort,
            )
            return content, TraceEvent(
                kind="provider_fallback",
                agent=self.name,
                provider=alternate,
                model=alternate_model,
                message=f"Primary provider failed; {self.name} used the alternate provider.",
                reason=str(primary_error),
            )

    async def _web_search(
        self, query: str, id_prefix: str, purpose: str
    ) -> tuple[str, list[Citation], TraceEvent]:
        """Call the shared Tavily MCP tool; a web failure degrades to paper-only evidence."""
        try:
            web = await self.deps.tavily.search(query, id_prefix=id_prefix)
        except Exception as exc:
            return (
                f"Live web search failed ({exc}). Answer from the other evidence and say that "
                "current information could not be retrieved.",
                [],
                TraceEvent(
                    kind="mcp_tool_call",
                    agent=self.name,
                    message=f"{self.name.title()} Agent's Tavily MCP call failed; continuing without web evidence.",
                    reason=str(exc),
                    details={"server": "Tavily Remote MCP", "called": True, "error": True, "results": 0},
                ),
            )
        message = (
            f"{self.name.title()} Agent invoked shared MCP tool {web.tool_name} {purpose}."
            if web.called
            else "Tavily MCP not configured (no TAVILY_API_KEY); no web search performed."
        )
        return (
            web.text,
            web.citations,
            TraceEvent(
                kind="mcp_tool_call",
                agent=self.name,
                message=message,
                details={"server": "Tavily Remote MCP", "called": web.called, "results": len(web.citations)},
            ),
        )

    def _route_trace(self, decision: RouteDecision) -> TraceEvent:
        return TraceEvent(
            kind="llm_route",
            agent=self.name,
            provider=decision.provider,
            model=decision.model,
            message=f"Routed {self.name} generation to {decision.provider}.",
            reason=decision.reason,
            details={"complexity_score": decision.complexity_score},
        )


class ResearchAgent(BaseAgent):
    name: AgentName = "research"
    system_prompt = RESEARCH_PROMPT

    async def build_prompt(self, query: str) -> tuple[str, list[TraceEvent], list[Citation]]:
        started = time.perf_counter()
        match, chunks = await asyncio.gather(
            asyncio.to_thread(self.deps.data.resolve_paper, query),
            self.deps.rag.retrieve(query),
        )
        scoped: list = []
        if match:
            # A named paper ("Lewis et al.", "the ReAct paper") may not win a corpus-wide
            # similarity search against surveys that discuss it, so search inside it too.
            # Its abstract is always included: it states the paper's core claims, which the
            # top similarity hits (often results tables) may not.
            abstract, best = await asyncio.gather(
                self.deps.rag.paper_abstract(match.paper_id),
                self.deps.rag.retrieve(query, k=PAPER_SCOPED_K, where={"source": match.paper_id}),
            )
            scoped = _unique_chunks(abstract + best)
            chunks = _unique_chunks(scoped + chunks)
        traces = [
            TraceEvent(
                kind="rag_retrieval",
                agent=self.name,
                message=(
                    f"Retrieved {len(chunks)} paper chunk(s) by vector similarity"
                    + (f", including {len(scoped)} from the named paper {match.paper_id}." if match else ".")
                ),
                reason=match.reason if match else None,
                duration_ms=_elapsed_ms(started),
                details={
                    "top_k": self.deps.rag.settings.rag_top_k,
                    "paper_filter": match.paper_id if match else None,
                    "papers": sorted({chunk.source for chunk in chunks}),
                },
            )
        ]
        citations = [chunk.citation() for chunk in chunks]
        live_context = "Live retrieval was not required for this query."
        if self.deps.router.needs_current_info(query):
            live_context, web_citations, web_trace = await self._web_search(
                query, "web", "for recent developments"
            )
            citations.extend(web_citations)
            traces.append(web_trace)
        prompt = (
            f"Question:\n{query}\n\nPAPER EVIDENCE:\n{format_retrieved_context(chunks)}"
            f"\n\nLIVE WEB EVIDENCE:\n{live_context}"
        )
        return prompt, traces, citations


class DataAgent(BaseAgent):
    name: AgentName = "data"
    system_prompt = DATA_PROMPT

    async def build_prompt(self, query: str) -> tuple[str, list[TraceEvent], list[Citation]]:
        # The web check does not depend on the SQL, so it runs while the SQL is written and executed.
        web_task = (
            asyncio.create_task(
                self._web_search(query, "web-data", "to check figures newer than the snapshot")
            )
            if self.deps.router.needs_current_info(query)
            else None
        )
        try:
            return await self._query_snapshot(query, web_task)
        finally:
            if web_task and not web_task.done():
                web_task.cancel()

    async def _query_snapshot(
        self, query: str, web_task: asyncio.Task | None
    ) -> tuple[str, list[TraceEvent], list[Citation]]:
        started = time.perf_counter()
        sql, sql_source, rejection = await self._write_sql(query)
        try:
            result = await asyncio.to_thread(self.deps.data.run_query, sql)
        except Exception as exc:
            # Model-written SQL can be valid yet fail at runtime; retry once with the template.
            rejection = f"{sql_source} SQL failed: {exc}"
            sql, sql_source = self.deps.data.template_sql(query), "template"
            result = await asyncio.to_thread(self.deps.data.run_query, sql)
        traces = [
            TraceEvent(
                kind="data_query",
                agent=self.name,
                message=f"Data Agent executed read-only SQLite and returned {len(result.rows)} row(s).",
                reason=rejection,
                details={"sql": result.sql, "sql_source": sql_source},
                duration_ms=_elapsed_ms(started),
            )
        ]
        citations = [
            Citation(
                source_id="papers-db",
                title="arXiv + Semantic Scholar metadata snapshot (SQLite)",
                uri=None,
                chunk_id="papers",
                context=f"SQL: {result.sql}\n{format_table(result)}",
            )
        ]
        live_context = "Not requested."
        if web_task:
            live_context, web_citations, web_trace = await web_task
            citations.extend(web_citations)
            traces.append(web_trace)
        prompt = f"Question:\n{query}\n\nLOCAL SQL RESULT:\n{format_table(result)}\n\nLIVE CONTEXT:\n{live_context}"
        return prompt, traces, citations

    async def _write_sql(self, query: str) -> tuple[str, str, str | None]:
        """Ask the routed model for SQL; fall back to a template when unavailable or unsafe."""
        if self.deps.router.settings.effective_demo_mode:
            return self.deps.data.template_sql(query), "template", "Demo mode: model SQL generation skipped."
        decision = self.deps.router.choose(query, self.name)
        try:
            reply = await self.deps.llm.generate(
                decision.provider,
                decision.model,
                SQL_WRITER_PROMPT,
                f"Schema:\n{SCHEMA_DESCRIPTION}\n\nQuestion:\n{query}",
                max_output_tokens=400,
            )
            sql = extract_sql(reply)
            self.deps.data.execute_readonly(f"SELECT * FROM ({sql}) LIMIT 0")
            return sql, f"llm:{decision.provider}", None
        except Exception as exc:
            return self.deps.data.template_sql(query), "template", f"Model SQL rejected: {exc}"


class SummaryAgent(BaseAgent):
    name: AgentName = "summary"
    system_prompt = SUMMARY_PROMPT

    async def build_prompt(self, query: str) -> tuple[str, list[TraceEvent], list[Citation]]:
        started = time.perf_counter()
        match = await asyncio.to_thread(self.deps.data.resolve_paper, query)
        if match:
            paper_id, reason = match.paper_id, f"Resolved paper from metadata: {match.reason}."
        else:
            probe = await self.deps.rag.retrieve(query, k=6)
            paper_id = dominant_paper(probe, minimum=4)
            reason = (
                f"Most retrieved chunks came from {paper_id}."
                if paper_id
                else "No single paper dominated retrieval; summarizing across papers."
            )

        if paper_id:
            chunks = await self.deps.rag.paper_chunks(paper_id)
            scope = f"whole paper {paper_id}"
        else:
            chunks = await self.deps.rag.retrieve(
                query, k=min(10, self.deps.rag.settings.rag_top_k + 5)
            )
            scope = "cross-paper topic"
        traces = [
            TraceEvent(
                kind="paper_resolution",
                agent=self.name,
                message=f"Summary scope: {scope}.",
                reason=reason,
                details={"paper_id": paper_id},
            ),
            TraceEvent(
                kind="rag_retrieval",
                agent=self.name,
                message=f"Summary Agent loaded {len(chunks)} chunk(s) in reading order across sections.",
                duration_ms=_elapsed_ms(started),
                details={"sections": sorted({chunk.section_type or "body" for chunk in chunks})},
            ),
        ]
        prompt = f"Summary request:\n{query}\n\nSCOPE: {scope}\n\nPAPER CHUNKS:\n{format_retrieved_context(chunks)}"
        return prompt, traces, [chunk.citation() for chunk in chunks]


class CodeAgent(BaseAgent):
    name: AgentName = "code"
    system_prompt = CODE_PROMPT

    async def build_prompt(self, query: str) -> tuple[str, list[TraceEvent], list[Citation]]:
        inspection = inspect_code(query)
        facts = "\n".join(f"- {fact}" for fact in inspection.facts)
        if inspection.error:
            facts += f"\n- {inspection.error}"
        started = time.perf_counter()
        method_chunks = await self.deps.rag.retrieve(query, k=4, where={"section_type": "method"})
        if len(method_chunks) < 2:
            method_chunks = await self.deps.rag.retrieve(query, k=4)
        retrieval_ms = _elapsed_ms(started)
        traces = [
            TraceEvent(
                kind="code_inspection",
                agent=self.name,
                message=f"Statically inspected {inspection.language} input.",
                details={"valid": inspection.valid, "error": inspection.error},
            ),
            TraceEvent(
                kind="rag_retrieval",
                agent=self.name,
                message=f"Retrieved {len(method_chunks)} method-section chunk(s) to ground the implementation.",
                duration_ms=retrieval_ms,
                details={"filter": {"section_type": "method"}},
            ),
        ]
        prompt = (
            f"Programming request:\n{query}\n\nSTATIC INSPECTION:\n{facts}"
            f"\n\nMETHOD EXCERPTS:\n{format_retrieved_context(method_chunks)}"
        )
        return prompt, traces, [chunk.citation() for chunk in method_chunks]


def build_agents(dependencies: AgentDependencies) -> dict[AgentName, BaseAgent]:
    return {
        "research": ResearchAgent(dependencies),
        "data": DataAgent(dependencies),
        "summary": SummaryAgent(dependencies),
        "code": CodeAgent(dependencies),
    }
