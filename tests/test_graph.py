import asyncio

from app.agents import AgentDependencies
from app.data_tool import DataService
from app.graph import MultiAgentGraph
from app.mcp_client import TavilyMCPClient
from app.providers import LLMGateway
from app.rag import RAGService
from app.routing import ProviderRouter


def build_graph(settings) -> MultiAgentGraph:
    data = DataService(settings)
    data.initialize()
    deps = AgentDependencies(
        router=ProviderRouter(settings),
        llm=LLMGateway(settings),
        rag=RAGService(settings),
        data=data,
        tavily=TavilyMCPClient(settings),
    )
    return MultiAgentGraph(deps)


def test_fan_out_runs_every_planned_agent(settings) -> None:
    graph = build_graph(settings)
    state = asyncio.run(
        graph.invoke("How many papers per year are there, and summarize the ReAct paper", "test")
    )
    assert set(state["planned_agents"]) >= {"data", "summary"}
    assert {result.agent for result in state["agent_results"]} == set(state["planned_agents"])
    assert all(result.error is None for result in state["agent_results"])
    kinds = {trace.kind for trace in state["traces"]}
    assert {"agent_route", "llm_route", "data_query", "paper_resolution"} <= kinds


def test_summary_agent_reads_whole_resolved_paper(settings) -> None:
    graph = build_graph(settings)
    state = asyncio.run(graph.invoke("Summarize the ReAct paper", "test"))
    resolution = next(trace for trace in state["traces"] if trace.kind == "paper_resolution")
    assert resolution.details["paper_id"] == "2210.03629"
    assert all(citation.source_id == "2210.03629" for citation in state["citations"])


def test_worker_failure_does_not_crash_graph(settings, monkeypatch) -> None:
    graph = build_graph(settings)

    def broken(*args, **kwargs):
        raise RuntimeError("database offline")

    monkeypatch.setattr(graph.dependencies.data, "run_query", broken)
    state = asyncio.run(graph.invoke("How many papers per year are in the corpus?", "test"))
    data_result = next(result for result in state["agent_results"] if result.agent == "data")
    assert data_result.error and "database offline" in data_result.error
    assert "final_prompt" in state


def test_code_requests_keep_capable_route_through_synthesis(settings) -> None:
    state = asyncio.run(build_graph(settings).invoke("Implement reciprocal rank fusion in Python", "test"))
    assert state["final_provider"] == "openai"


def test_simple_requests_use_cost_route_for_synthesis(settings) -> None:
    state = asyncio.run(build_graph(settings).invoke("How does ReAct use a Wikipedia API?", "test"))
    assert state["planned_agents"] == ["research"]
    assert state["final_provider"] == "nvidia"


def test_summary_requests_use_openai(settings) -> None:
    state = asyncio.run(build_graph(settings).invoke("Summarize the ReAct paper", "test"))
    summary_route = next(t for t in state["traces"] if t.kind == "llm_route" and t.agent == "summary")
    assert summary_route.provider == "openai"
    assert state["final_provider"] == "openai"


def test_mcp_client_imports_resolve() -> None:
    from mcp import ClientSession  # noqa: F401
    from mcp.client.streamable_http import streamablehttp_client  # noqa: F401


def test_unconfigured_tavily_is_reported_honestly(settings) -> None:
    state = asyncio.run(build_graph(settings).invoke("What are the latest results on SWE-bench?", "test"))
    call = next(trace for trace in state["traces"] if trace.kind == "mcp_tool_call")
    assert call.details["called"] is False
    assert "not configured" in call.message


def test_tavily_rate_limit_body_is_an_error() -> None:
    from types import SimpleNamespace

    import pytest

    from app.mcp_client import TavilyMCPClient

    body = '{"error": "Search failed", "status": 429, "detail": {"error": "blocked due to excessive requests"}}'
    result = SimpleNamespace(structuredContent=None, content=[SimpleNamespace(text=body)])
    with pytest.raises(RuntimeError, match="429"):
        TavilyMCPClient._raise_for_error_body(result)


def test_tavily_failure_degrades_to_paper_evidence(settings, monkeypatch) -> None:
    graph = build_graph(settings)

    async def rate_limited(*args, **kwargs):
        raise RuntimeError("Tavily search failed (status 429): blocked")

    monkeypatch.setattr(graph.dependencies.tavily, "search", rate_limited)
    state = asyncio.run(graph.invoke("What are the latest results on SWE-bench?", "test"))
    research = next(result for result in state["agent_results"] if result.agent == "research")
    assert research.error is None
    call = next(trace for trace in state["traces"] if trace.kind == "mcp_tool_call")
    assert call.details["error"] is True and "429" in call.reason


def test_forced_provider_overrides_every_route(settings) -> None:
    forced = settings.model_copy(update={"router_force_provider": "openai"})
    state = asyncio.run(build_graph(forced).invoke("Summarize the ReAct paper", "test"))
    routes = [trace for trace in state["traces"] if trace.kind == "llm_route"]
    assert routes and all(trace.provider == "openai" for trace in routes)
    assert all("ROUTER_FORCE_PROVIDER" in trace.reason for trace in routes)


def test_citations_carry_evidence_but_do_not_send_it(settings) -> None:
    state = asyncio.run(build_graph(settings).invoke("Summarize the ReAct paper", "test"))
    citation = state["citations"][0]
    assert citation.context and citation.context.startswith(citation.excerpt[:40])
    assert "context" not in citation.as_dict()
    retrieval = next(trace for trace in state["traces"] if trace.kind == "rag_retrieval")
    assert retrieval.duration_ms is not None


def test_data_agent_evidence_includes_sql_result(settings) -> None:
    state = asyncio.run(build_graph(settings).invoke("How many papers per year are in the corpus?", "test"))
    database = next(citation for citation in state["citations"] if citation.source_id == "papers-db")
    assert database.context and database.context.startswith("SQL: ")


def test_research_agent_searches_inside_a_named_paper(settings) -> None:
    state = asyncio.run(build_graph(settings).invoke("What did Yao et al. propose about acting?", "test"))
    retrieval = next(trace for trace in state["traces"] if trace.kind == "rag_retrieval" and trace.agent == "research")
    assert retrieval.details["paper_filter"] == "2210.03629"
    assert any(citation.chunk_id.endswith("#c001") for citation in state["citations"])  # the abstract


def test_single_agent_answer_streams_directly(settings) -> None:
    from app.prompts import SUMMARY_PROMPT, SYNTHESIS_PROMPT

    state = asyncio.run(build_graph(settings).invoke("Summarize the ReAct paper", "test"))
    assert state["planned_agents"] == ["summary"]
    assert state["final_system_prompt"] == SUMMARY_PROMPT != SYNTHESIS_PROMPT
    assert state["agent_results"][0].content == ""  # no separate worker LLM call
    final = [trace for trace in state["traces"] if trace.kind == "llm_route" and trace.agent == "supervisor"]
    assert final[-1].details["direct_answer"] == "summary"


def test_multi_agent_plans_still_synthesize(settings) -> None:
    from app.prompts import SYNTHESIS_PROMPT

    state = asyncio.run(
        build_graph(settings).invoke("How many papers per year are there, and summarize the ReAct paper", "test")
    )
    assert len(state["planned_agents"]) > 1
    assert state["final_system_prompt"] == SYNTHESIS_PROMPT
    assert all(result.content for result in state["agent_results"])


def test_failed_single_agent_falls_back_to_synthesis(settings, monkeypatch) -> None:
    from app.prompts import SYNTHESIS_PROMPT

    graph = build_graph(settings)

    def broken(*args, **kwargs):
        raise RuntimeError("database offline")

    monkeypatch.setattr(graph.dependencies.data, "run_query", broken)
    state = asyncio.run(graph.invoke("How many papers per year are in the corpus?", "test"))
    assert state["planned_agents"] == ["data"]
    assert state["final_system_prompt"] == SYNTHESIS_PROMPT
    assert "database offline" in state["final_prompt"]


def test_direct_answers_use_final_answer_routing(settings) -> None:
    state = asyncio.run(
        build_graph(settings).invoke("Compare ReAct and Reflexion, and critique their limitations", "test")
    )
    assert len(state["planned_agents"]) == 1
    assert state["final_provider"] == "openai"


MULTI_AGENT_QUESTION = "How many papers per year are there, and summarize the ReAct paper"


def test_multi_agent_workers_write_short_low_effort_notes(settings) -> None:
    graph = build_graph(settings)
    calls = []

    async def record(provider, model, system_prompt, user_prompt, **kwargs):
        calls.append((system_prompt, user_prompt, kwargs))
        return "- finding [2210.03629#c001]"

    graph.dependencies.llm.generate = record
    state = asyncio.run(graph.invoke(MULTI_AGENT_QUESTION, "test"))
    notes = [call for call in calls if "OUTPUT FORMAT" in call[1]]
    assert len(notes) == len(state["planned_agents"]) >= 2
    for system_prompt, _, kwargs in notes:
        assert kwargs["reasoning_effort"] == settings.worker_reasoning_effort == "low"
        assert kwargs["max_output_tokens"] == settings.worker_max_output_tokens
    # Each worker keeps its own system prompt.
    assert len({system_prompt for system_prompt, _, _ in notes}) == len(notes)


def test_slow_worker_times_out_without_collapsing_the_graph(settings) -> None:
    graph = build_graph(settings.model_copy(update={"worker_timeout_seconds": 0.05}))

    async def slow(*args, **kwargs):
        await asyncio.sleep(1)
        return "too late"

    graph.dependencies.llm.generate = slow
    state = asyncio.run(graph.invoke(MULTI_AGENT_QUESTION, "test"))
    results = state["agent_results"]
    assert len(results) >= 2 and all(result.error and "timeout" in result.error for result in results)
    summary = next(result for result in results if result.agent == "summary")
    assert summary.citations, "retrieved evidence is kept for citations"
    assert "Raw evidence this agent retrieved" in state["final_prompt"]
    timeouts = [t for t in state["traces"] if t.kind == "agent_error" and t.details.get("evidence_kept")]
    assert len(timeouts) == len(results)


def test_single_agent_plan_has_no_worker_timeout(settings) -> None:
    graph = build_graph(settings.model_copy(update={"worker_timeout_seconds": 0.05}))
    state = asyncio.run(graph.invoke("Summarize the ReAct paper", "test"))
    assert state["planned_agents"] == ["summary"]
    assert state["agent_results"][0].error is None


def test_data_agent_still_reports_its_web_check(settings) -> None:
    graph = build_graph(settings)
    result = asyncio.run(graph.agents["data"].run("What are the current citation counts of the most cited RAG papers?"))
    kinds = [trace.kind for trace in result.traces]
    assert result.error is None
    assert kinds.index("data_query") < kinds.index("mcp_tool_call")
