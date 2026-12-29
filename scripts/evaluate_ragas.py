# ruff: noqa: E402  (the Python version check must run before chromadb is imported)
"""Run the fixed question set through the full graph and score it with RAGAS.

RAGAS contexts are the exact evidence the agents were given (paper chunks, SQL results,
web results), taken from the citations in the final graph state. Token counts and cost come
from provider-reported usage on every generation call, not only the final one.

    python -m scripts.evaluate_ragas                     # normal routing -> evaluation/results.json
    python -m scripts.evaluate_ragas --provider openai   # every call on OpenAI -> results_openai.json
    python -m scripts.evaluate_ragas --provider nvidia   # every call on NVIDIA -> results_nvidia.json
"""

from __future__ import annotations

from scripts._python_version import require_chromadb_compatible_python

require_chromadb_compatible_python()

import argparse
import asyncio
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

from datasets import Dataset
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas import evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness

from app.agents import AgentDependencies
from app.config import Settings, get_settings
from app.data_tool import DataService
from app.graph import MultiAgentGraph
from app.mcp_client import TavilyMCPClient
from app.models import GraphState
from app.prompts import SYNTHESIS_PROMPT
from app.providers import LLMGateway, UsageRecord, usage_ledger
from app.rag import RAGService
from app.routing import ProviderRouter


def output_path(provider: str) -> Path:
    name = "results.json" if provider == "routed" else f"results_{provider}.json"
    return Path("evaluation") / name


def evidence_contexts(state: GraphState) -> list[str]:
    seen: set[tuple[str, str | None]] = set()
    contexts = []
    for citation in state.get("citations", []):
        key = (citation.source_id, citation.chunk_id)
        if citation.context and key not in seen:
            seen.add(key)
            contexts.append(citation.context)
    return contexts


def usage_summary(records: list[UsageRecord], settings: Settings) -> dict:
    rates = {
        "openai": (settings.openai_input_usd_per_m, settings.openai_output_usd_per_m),
        "nvidia": (settings.nvidia_input_usd_per_m, settings.nvidia_output_usd_per_m),
    }
    per_provider: dict[str, dict[str, float]] = defaultdict(lambda: {"calls": 0, "input_tokens": 0, "output_tokens": 0})
    cost = 0.0
    for record in records:
        bucket = per_provider[record.provider]
        bucket["calls"] += 1
        bucket["input_tokens"] += record.input_tokens
        bucket["output_tokens"] += record.output_tokens
        input_rate, output_rate = rates[record.provider]
        cost += (record.input_tokens * input_rate + record.output_tokens * output_rate) / 1_000_000
    return {"by_provider": dict(per_provider), "estimated_cost_usd": round(cost, 6)}


async def build_rows(settings: Settings, limit: int | None) -> tuple[list[dict], list[dict]]:
    if settings.effective_demo_mode:
        raise RuntimeError("Evaluation requires both OPENAI_API_KEY and NVIDIA_API_KEY and DEMO_MODE=false")
    llm = LLMGateway(settings)
    data = DataService(settings)
    data.initialize()
    graph = MultiAgentGraph(
        AgentDependencies(ProviderRouter(settings), llm, RAGService(settings), data, TavilyMCPClient(settings))
    )
    questions = json.loads(Path("evaluation/questions.json").read_text(encoding="utf-8"))[:limit]
    rows, samples = [], []
    for index, item in enumerate(questions, start=1):
        print(f"[{index}/{len(questions)}] {item['question']}", flush=True)
        records: list[UsageRecord] = []
        token = usage_ledger.set(records)
        try:
            started = time.perf_counter()
            state = await graph.invoke(item["question"], f"eval-{index}")
            graph_ms = (time.perf_counter() - started) * 1000
            synthesis_started = time.perf_counter()
            answer = await llm.generate(
                state["final_provider"],
                state["final_model"],
                state.get("final_system_prompt", SYNTHESIS_PROMPT),
                state["final_prompt"],
            )
            synthesis_ms = (time.perf_counter() - synthesis_started) * 1000
            total_ms = (time.perf_counter() - started) * 1000
        finally:
            usage_ledger.reset(token)

        # Agents retrieve in parallel, so the retrieval stage costs the slowest one.
        retrieval_times = [
            trace.duration_ms for trace in state["traces"] if trace.kind == "rag_retrieval" and trace.duration_ms
        ]
        contexts = evidence_contexts(state)
        rows.append(
            {
                "question": item["question"],
                "answer": answer,
                "contexts": contexts or ["No evidence was retrieved."],
                "ground_truth": item["ground_truth"],
            }
        )
        samples.append(
            {
                "question": item["question"],
                "agents": state.get("planned_agents", []),
                "final_provider": state["final_provider"],
                "final_model": state["final_model"],
                "agent_providers": sorted(
                    {trace.provider for trace in state["traces"] if trace.kind == "llm_route" and trace.provider}
                ),
                "contexts": len(contexts),
                "retrieval_ms": round(max(retrieval_times), 1) if retrieval_times else None,
                "agents_and_routing_ms": round(graph_ms, 1),
                "final_synthesis_ms": round(synthesis_ms, 1),
                "total_ms": round(total_ms, 1),
                "usage": usage_summary(records, settings),
            }
        )
    return rows, samples


def median_of(samples: list[dict], key: str) -> float | None:
    values = [sample[key] for sample in samples if sample[key] is not None]
    return round(statistics.median(values), 1) if values else None


async def main() -> None:
    parser = argparse.ArgumentParser(description="RAGAS + latency + cost evaluation over evaluation/questions.json")
    parser.add_argument("--provider", choices=["routed", "openai", "nvidia"], default="routed",
                        help="routed = normal router; openai/nvidia = force every generation call to one provider")
    parser.add_argument("--limit", type=int, default=None, help="only run the first N questions (smoke test)")
    parser.add_argument("--judge-model", default=None, help="RAGAS judge model (default: OPENAI_MODEL)")
    args = parser.parse_args()

    base = get_settings()
    settings = base if args.provider == "routed" else base.model_copy(update={"router_force_provider": args.provider})
    rows, samples = await build_rows(settings, args.limit)

    # Reasoning models only accept the default temperature and a single completion per call,
    # so RAGAS must not override either; otherwise every judge call fails and scores are NaN.
    judge = LangchainLLMWrapper(
        ChatOpenAI(model=args.judge_model or settings.openai_model, api_key=settings.openai_api_key, temperature=1),
        bypass_temperature=True,
        bypass_n=True,
    )
    embeddings = LangchainEmbeddingsWrapper(
        OpenAIEmbeddings(model=settings.openai_embedding_model, api_key=settings.openai_api_key)
    )
    scores = evaluate(
        Dataset.from_list(rows),
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=judge,
        embeddings=embeddings,
    )
    frame = scores.to_pandas()
    metric_names = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
    for sample, (_, row) in zip(samples, frame.iterrows()):
        sample["ragas"] = {name: None if row[name] != row[name] else round(float(row[name]), 4) for name in metric_names}
    failed = {name: int(frame[name].isna().sum()) for name in metric_names}

    costs = [sample["usage"]["estimated_cost_usd"] for sample in samples]
    result = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "provider_mode": args.provider,
        "judge_model": args.judge_model or settings.openai_model,
        "questions": len(samples),
        "ragas": {name: round(float(frame[name].mean()), 4) for name in metric_names},
        "ragas_failed_scores": failed,
        "latency_median_ms": {
            "retrieval": median_of(samples, "retrieval_ms"),
            "agents_and_routing": median_of(samples, "agents_and_routing_ms"),
            "final_synthesis": median_of(samples, "final_synthesis_ms"),
            "total": median_of(samples, "total_ms"),
        },
        "cost_per_query_usd": {
            "mean": round(statistics.mean(costs), 6),
            "max": round(max(costs), 6),
            "prices_per_million_tokens": {
                "openai": [settings.openai_input_usd_per_m, settings.openai_output_usd_per_m],
                "nvidia": [settings.nvidia_input_usd_per_m, settings.nvidia_output_usd_per_m],
            },
        },
        "samples": samples,
    }
    output = output_path(args.provider)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    summary = {key: result[key] for key in ("provider_mode", "ragas", "ragas_failed_scores", "latency_median_ms", "cost_per_query_usd")}
    print(json.dumps(summary, indent=2))
    print(f"Full results written to {output}")
    if any(failed.values()):
        print("Some RAGAS scores failed (NaN). Re-run with --limit 1 to inspect the judge error.")


if __name__ == "__main__":
    asyncio.run(main())
