from __future__ import annotations

import argparse
import json
import statistics
import time

import httpx


def measure_once(url: str, query: str, timeout: float) -> dict[str, float | str | None]:
    started = time.perf_counter()
    first_token: float | None = None
    event_name = "message"
    error: str | None = None
    with httpx.Client(timeout=timeout) as client:
        with client.stream(
            "POST",
            f"{url.rstrip('/')}/api/chat",
            json={"query": query},
            headers={"Accept": "text/event-stream"},
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if line.startswith("event:"):
                    event_name = line.removeprefix("event:").strip()
                elif line.startswith("data:"):
                    payload = json.loads(line.removeprefix("data:").strip())
                    if event_name == "token" and first_token is None:
                        first_token = time.perf_counter()
                    if event_name == "error":
                        error = str(payload.get("detail") or payload.get("message"))
    finished = time.perf_counter()
    return {
        "ttft_ms": round((first_token - started) * 1000, 1) if first_token else None,
        "total_ms": round((finished - started) * 1000, 1),
        "error": error,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure deployed SSE time-to-first-token and total latency.")
    parser.add_argument("url", help="Cloud Run service URL")
    parser.add_argument("--query", default="Summarize the ReAct paper with citations.")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=300.0)
    args = parser.parse_args()
    samples = [measure_once(args.url, args.query, args.timeout) for _ in range(args.runs)]
    valid_ttft = [sample["ttft_ms"] for sample in samples if sample["ttft_ms"] is not None]
    result = {
        "url": args.url,
        "runs": samples,
        "median_ttft_ms": round(statistics.median(valid_ttft), 1) if valid_ttft else None,
        "median_total_ms": round(statistics.median(sample["total_ms"] for sample in samples), 1),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
