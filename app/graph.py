from __future__ import annotations

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from app.agents import AgentDependencies, BaseAgent, build_agents
from app.context import clean_rewrite, fallback_rewrite, format_history, is_follow_up
from app.models import AgentResult, Citation, GraphState, HistoryTurn, TraceEvent
from app.prompts import CONTEXTUALIZE_PROMPT, SYNTHESIS_PROMPT


class MultiAgentGraph:
    def __init__(self, dependencies: AgentDependencies):
        self.dependencies = dependencies
        self.agents = build_agents(dependencies)
        self.graph = self._compile()

    def _compile(self):
        builder = StateGraph(GraphState)
        builder.add_node("contextualize", self._contextualize)
        builder.add_node("supervisor", self._supervisor)
        for name, agent in self.agents.items():
            builder.add_node(name, self._worker_node(agent))
            builder.add_edge(name, "synthesize")
        builder.add_node("synthesize", self._synthesize)
        builder.add_edge(START, "contextualize")
        builder.add_edge("contextualize", "supervisor")
        builder.add_conditional_edges("supervisor", self._dispatch)
        builder.add_edge("synthesize", END)
        return builder.compile()

    async def _contextualize(self, state: GraphState) -> dict:
        """Turn a follow-up into a standalone question using browser-supplied history."""
        query = state["query"]
        history = state.get("history", [])
        follow_up, gate_reason = is_follow_up(query, history)
        if not history:
            return {"original_query": query}
        if not follow_up:
            return {
                "original_query": query,
                "traces": [
                    TraceEvent(
                        kind="context_rewrite",
                        agent="supervisor",
                        message="Earlier turns supplied but not needed; question used as written.",
                        reason=gate_reason,
                        details={"history_turns": len(history), "rewritten": False},
                    )
                ],
            }

        settings = self.dependencies.router.settings
        decision = self.dependencies.router.choose(query, "contextualize")
        source = f"llm:{decision.provider}"
        error = None
        rewritten = ""
        if settings.effective_demo_mode:
            source, error = "fallback", "Demo mode: model rewrite skipped."
        else:
            try:
                reply = await self.dependencies.llm.generate(
                    decision.provider,
                    decision.model,
                    CONTEXTUALIZE_PROMPT,
                    f"Earlier turns:\n{format_history(history)}\n\nFollow-up question:\n{query}",
                    max_output_tokens=400,
                )
                rewritten = clean_rewrite(reply)
            except Exception as exc:
                source, error = "fallback", f"Model rewrite failed: {exc}"
        if not rewritten:
            if source != "fallback":
                source, error = "fallback", "Model returned an empty rewrite."
            rewritten = fallback_rewrite(query, history)

        return {
            "query": rewritten,
            "original_query": query,
            "traces": [
                TraceEvent(
                    kind="context_rewrite",
                    agent="supervisor",
                    provider=decision.provider if source.startswith("llm") else None,
                    model=decision.model if source.startswith("llm") else None,
                    message="Follow-up rewritten as a standalone question from earlier turns.",
                    reason=gate_reason + (f"; {error}" if error else ""),
                    details={
                        "history_turns": len(history),
                        "rewritten": True,
                        "original": query,
                        "standalone": rewritten,
                        "source": source,
                    },
                )
            ],
        }

    async def _supervisor(self, state: GraphState) -> dict:
        agents, reason = self.dependencies.router.plan_agents(state["query"])
        complexity = self.dependencies.router.complexity_score(state["query"], "research")
        current = self.dependencies.router.needs_current_info(state["query"])
        return {
            "planned_agents": agents,
            "plan_reason": reason,
            "complexity_score": complexity,
            "needs_current_info": current,
            "traces": [
                TraceEvent(
                    kind="agent_route",
                    agent="supervisor",
                    message="Supervisor created a state-driven worker plan.",
                    reason=reason,
                    details={
                        "agents": agents,
                        "complexity_score": complexity,
                        "needs_current_info": current,
                    },
                )
            ],
        }

    def _dispatch(self, state: GraphState) -> list[Send]:
        return [Send(name, state) for name in state["planned_agents"]]

    @staticmethod
    def _worker_node(agent: BaseAgent):
        async def run(state: GraphState) -> dict:
            # With one worker there is nothing to combine, so its answer is the final answer.
            single = len(state.get("planned_agents", [])) == 1
            result = await agent.run(state["query"], defer_generation=single)
            return {
                "agent_results": [result],
                "traces": result.traces,
                "citations": result.citations,
            }

        return run

    async def _synthesize(self, state: GraphState) -> dict:
        results = state.get("agent_results", [])
        if len(results) == 1 and results[0].deferred_prompt and not results[0].error:
            return self._direct_answer(state, results[0])
        sections = []
        for result in results:
            if result.error and result.content:
                sections.append(
                    f"## {result.agent.title()} Agent\nERROR: {result.error}\n"
                    f"Raw evidence this agent retrieved:\n{result.content}"
                )
            elif result.error:
                sections.append(f"## {result.agent.title()} Agent\nERROR: {result.error}")
            else:
                sections.append(f"## {result.agent.title()} Agent\n{result.content}")

        # Code and whole-paper summary answers keep the capable route through synthesis, not
        # just in the worker; other fan-ins follow the complexity score.
        planned = state.get("planned_agents", [])
        decision = self.dependencies.router.choose(
            state["query"],
            "code" if "code" in planned else "summary" if "summary" in planned else "synthesis",
            synthesis=True,
        )
        unique_citations = self._deduplicate_citations(state.get("citations", []))
        citation_index = "\n".join(
            f"- {citation.source_id}: {citation.title}"
            + (f" ({citation.uri})" if citation.uri else "")
            for citation in unique_citations
        ) or "- No citations were retrieved."
        asked = state.get("original_query", state["query"])
        question = (
            f"Original question:\n{asked}"
            if asked == state["query"]
            else f"Question as asked:\n{asked}\n\nStandalone form used by the agents:\n{state['query']}"
        )
        final_prompt = (
            f"{question}\n\nWORKER OUTPUTS:\n"
            + "\n\n".join(sections)
            + f"\n\nAVAILABLE CITATIONS:\n{citation_index}"
        )
        return {
            "final_prompt": final_prompt,
            "final_system_prompt": SYNTHESIS_PROMPT,
            "final_provider": decision.provider,
            "final_model": decision.model,
            "final_route_reason": decision.reason,
            "citations": [],
            "traces": [
                TraceEvent(
                    kind="llm_route",
                    agent="supervisor",
                    provider=decision.provider,
                    model=decision.model,
                    message="Supervisor routed final synthesis.",
                    reason=decision.reason,
                    details={"complexity_score": decision.complexity_score},
                )
            ],
        }

    def _direct_answer(self, state: GraphState, result: AgentResult) -> dict:
        """Single-agent plan: stream the agent's own answer instead of a second synthesis call."""
        # This is the final answer, so it gets the same final-answer routing policy as synthesis.
        decision = self.dependencies.router.choose(state["query"], result.agent, synthesis=True)
        return {
            "final_prompt": result.deferred_prompt,
            "final_system_prompt": result.system_prompt,
            "final_provider": decision.provider,
            "final_model": decision.model,
            "final_route_reason": decision.reason,
            "citations": [],
            "traces": [
                TraceEvent(
                    kind="llm_route",
                    agent="supervisor",
                    provider=decision.provider,
                    model=decision.model,
                    message=(
                        f"Single-agent plan: the {result.agent} agent's answer streams directly; "
                        "no separate synthesis call."
                    ),
                    reason=decision.reason,
                    details={"complexity_score": decision.complexity_score, "direct_answer": result.agent},
                )
            ],
        }

    async def invoke(
        self, query: str, session_id: str, history: list[HistoryTurn] | None = None
    ) -> GraphState:
        return await self.graph.ainvoke(
            {
                "query": query,
                "history": history or [],
                "session_id": session_id,
                "agent_results": [],
                "traces": [],
                "citations": [],
            }
        )

    @staticmethod
    def _deduplicate_citations(citations: list[Citation]) -> list[Citation]:
        unique: dict[tuple[str, str | None], Citation] = {}
        for citation in citations:
            unique[(citation.source_id, citation.chunk_id)] = citation
        return list(unique.values())


__all__ = ["MultiAgentGraph", "SYNTHESIS_PROMPT"]

