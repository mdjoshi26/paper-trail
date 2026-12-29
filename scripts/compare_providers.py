"""Print a provider comparison table from evaluate_ragas result files.

Run the evaluator once per mode first:

    python -m scripts.evaluate_ragas                    # routed
    python -m scripts.evaluate_ragas --provider openai
    python -m scripts.evaluate_ragas --provider nvidia
    python -m scripts.compare_providers
"""

from __future__ import annotations

import json
from pathlib import Path

MODES = {
    "routed": Path("evaluation/results.json"),
    "openai": Path("evaluation/results_openai.json"),
    "nvidia": Path("evaluation/results_nvidia.json"),
}
METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]


def fmt(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def seconds(ms: float | None) -> str:
    return "n/a" if ms is None else f"{ms / 1000:.1f} s"


def main() -> None:
    results = {mode: json.loads(path.read_text(encoding="utf-8")) for mode, path in MODES.items() if path.exists()}
    if not results:
        raise SystemExit("No result files found. Run scripts.evaluate_ragas first (see module docstring).")
    missing = [mode for mode in MODES if mode not in results]

    header = ["Mode", *METRICS, "Median total", "Median synthesis", "Mean cost/query", "Questions"]
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for mode, result in results.items():
        latency = result["latency_median_ms"]
        print(
            "| "
            + " | ".join(
                [
                    mode,
                    *(fmt(result["ragas"].get(metric)) for metric in METRICS),
                    seconds(latency["total"]),
                    seconds(latency["final_synthesis"]),
                    f"${result['cost_per_query_usd']['mean']:.4f}",
                    str(result["questions"]),
                ]
            )
            + " |"
        )

    if "routed" in results:
        finals = [sample["final_provider"] for sample in results["routed"]["samples"]]
        share = {provider: finals.count(provider) for provider in sorted(set(finals))}
        print(f"\nRouted mode final-synthesis provider split: {share}")
    if missing:
        print(f"Missing runs: {', '.join(missing)}")


if __name__ == "__main__":
    main()
