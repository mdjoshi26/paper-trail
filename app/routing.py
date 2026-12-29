from __future__ import annotations

import re
from dataclasses import dataclass

from app.config import Settings
from app.models import AgentName, ProviderName


CURRENT_TERMS = {
    "today",
    "current",
    "currently",
    "latest",
    "recent",
    "recently",
    "news",
    "this week",
    "this month",
    "this year",
    "2026",
    "state of the art",
    "state-of-the-art",
    "sota",
    "release",
    "released",
    "announced",
    "since then",
    "nowadays",
}

COMPLEX_TERMS = {
    "compare",
    "contrast",
    "versus",
    " vs",
    "evaluate",
    "critique",
    "debug",
    "implement",
    "architecture",
    "tradeoff",
    "trade-off",
    "multi-step",
    "synthesize",
    "conflict",
    "derive",
    "prove",
    "optimize",
    "design",
}

CODE_TOKENS = ("code", "python", "implement", "pseudocode", "function", "bug", "stack trace", "```")
DATA_TOKENS = (
    "how many",
    "count",
    "number of",
    "most cited",
    "citation count",
    "citations",
    "per year",
    "by year",
    "published in",
    "which authors",
    "top papers",
    "list papers",
    "list all",
    "statistics",
    "table",
    "sql",
    "trend",
    "breakdown",
)
SUMMARY_TOKENS = ("summarize", "summary", "summarise", "overview", "tl;dr", "tldr", "key points", "key contributions", "main contributions")
RESEARCH_TOKENS = (
    "explain",
    "how does",
    "what is",
    "what are",
    "why",
    "according",
    "which paper",
    "research",
    "evidence",
    "find",
    "current",
    "latest",
    "recent",
)


@dataclass(frozen=True, slots=True)
class RouteDecision:
    provider: ProviderName
    model: str
    reason: str
    complexity_score: int


class ProviderRouter:
    """Transparent hybrid cost/capability router used by every agent."""

    def __init__(self, settings: Settings):
        self.settings = settings

    def complexity_score(self, query: str, agent: AgentName | str) -> int:
        text = query.lower()
        words = re.findall(r"[a-z0-9_+-]+", text)
        score = 1
        score += min(len(words) // 45, 3)
        score += sum(1 for term in COMPLEX_TERMS if term in text)
        score += text.count("```" )
        if agent == "code":
            score += 2
        if len(query) > 2_000:
            score += 2
        return min(score, 10)

    def needs_current_info(self, query: str) -> bool:
        text = query.lower()
        return any(term in text for term in CURRENT_TERMS)

    def choose(self, query: str, agent: AgentName | str, *, synthesis: bool = False) -> RouteDecision:
        score = self.complexity_score(query, agent)
        if synthesis:
            score = min(10, score + 2)

        forced = self.settings.router_force_provider
        if forced:
            return RouteDecision(
                provider=forced,
                model=self.settings.openai_model if forced == "openai" else self.settings.nvidia_model,
                reason=f"Forced to {forced} by ROUTER_FORCE_PROVIDER (provider comparison run); policy score {score}/10.",
                complexity_score=score,
            )

        if agent == "summary":
            return RouteDecision(
                provider="openai",
                model=self.settings.openai_model,
                reason=(
                    f"Capability route: Summary reads a whole paper in reading order (long context); "
                    f"selected OpenAI regardless of complexity score {score}/10."
                ),
                complexity_score=score,
            )

        if agent == "code" or score >= 5:
            return RouteDecision(
                provider="openai",
                model=self.settings.openai_model,
                reason=(
                    f"Capability route: complexity score {score}/10 or code workload; "
                    "selected OpenAI for multi-step reasoning."
                ),
                complexity_score=score,
            )

        return RouteDecision(
            provider="nvidia",
            model=self.settings.nvidia_model,
            reason=(
                f"Cost route: complexity score {score}/10; selected NVIDIA for a "
                "focused lookup or structured-data response."
            ),
            complexity_score=score,
        )

    def plan_agents(self, query: str) -> tuple[list[AgentName], str]:
        text = query.lower()
        agents: list[AgentName] = []
        matched: dict[str, str] = {}

        for agent, tokens in (
            ("code", CODE_TOKENS),
            ("data", DATA_TOKENS),
            ("summary", SUMMARY_TOKENS),
            ("research", RESEARCH_TOKENS),
        ):
            hit = next((token for token in tokens if token in text), None)
            if hit:
                agents.append(agent)
                matched[agent] = hit

        if not agents:
            agents.append("research")
            matched["research"] = "default for open questions"

        if self.complexity_score(query, "research") >= 5 and "summary" not in agents:
            agents.append("summary")
            matched["summary"] = "high complexity score"

        reason = "Selected agents from query intent: " + ", ".join(
            f"{agent} ({matched[agent]!r})" for agent in agents
        ) + "."
        return agents, reason
