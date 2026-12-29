# Evaluation Report

All numbers below were measured on 27–28 October 2026 against the final index (66 papers,
3,359 chunks) and the deployed revision `papertrail-00005-6nc`. Raw per-question output is
in `evaluation/results.json` (routed), `evaluation/results_openai.json`, and
`evaluation/results_nvidia.json`.

## Summary

| | Routed (production policy) | OpenAI only | NVIDIA only |
|---|---:|---:|---:|
| Faithfulness | 0.842 | **0.920** | 0.828 |
| Answer relevance | **0.828** | 0.763 | 0.804 |
| Context precision | 0.837 | 0.837 | 0.837 |
| Context recall | 0.914 | 0.914 | 0.914 |
| Median total, end-to-end (offline) | 9.6 s | **5.0 s** | 7.1 s |
| Mean cost per query | **$0.0000** | $0.0066 | **$0.0000** |

Deployed warm time to first token (TTFT): **1.3 s** for single-agent questions,
**16.5 s** for a two-agent question. Cold start: **31.5 s** TTFT, with no failed request.

## Test set and method

`evaluation/questions.json` holds 12 fixed questions about specific papers in the corpus:
ReAct, RAG (Lewis et al.), Self-RAG, Lost in the Middle, Toolformer, Reflexion,
chain-of-thought prompting, DPR, HyDE, RAGAS, Generative Agents, and AutoGen. Each reference
answer is written as short atomic sentences taken from the paper's abstract or method
section, so context recall is scored per claim rather than all-or-nothing.

`python -m scripts.evaluate_ragas` sends each question through the full LangGraph graph
(contextualize → supervisor → workers → synthesize), then generates the final answer.
The RAGAS **contexts are the exact evidence the agents received** (paper chunks, SQL
results, web results), taken from the citations in the final graph state, not a separate
retrieval. Every LLM call records its provider-reported token usage.

- **Judge:** `gpt-6.1-sol` (temperature 1, the only value the model accepts), with OpenAI
  `text-embedding-3-small` for answer relevance.
- **Modes:** `routed` uses the production router. `--provider openai` and
  `--provider nvidia` pin every generation call to one provider (`ROUTER_FORCE_PROVIDER`),
  so all three modes see the same retrieval and differ only in the generating model.
- **Failures:** all 48 metric scores per mode (12 questions × 4 metrics, 144 in total) were
  computed, with 0 NaN in every mode.

## RAGAS metrics

### Per question (routed mode)

| # | Question (abridged) | Faithfulness | Answer relevance | Context precision | Context recall |
|---:|---|---:|---:|---:|---:|
| 1 | ReAct: what it interleaves, what it acts on | 0.857 | 0.845 | 0.804 | 0.667 |
| 2 | RAG: the two formulations in Lewis et al. | 0.300 | 0.715 | 0.887 | 0.750 |
| 3 | Self-RAG: when to retrieve, self-critique | 0.969 | 0.917 | 0.786 | 1.000 |
| 4 | Lost in the Middle: position finding | 0.857 | 0.791 | 1.000 | 1.000 |
| 5 | Toolformer: self-supervised tool use | 0.706 | 0.921 | 0.877 | 1.000 |
| 6 | Reflexion: core mechanism | 0.909 | 0.669 | 0.818 | 1.000 |
| 7 | Chain-of-thought: what and when | 0.840 | 0.835 | 1.000 | 1.000 |
| 8 | DPR: training and baseline | 0.706 | 0.697 | 0.450 | 0.750 |
| 9 | HyDE: zero-shot dense retrieval | 0.955 | 0.921 | 0.450 | 1.000 |
| 10 | RAGAS: reference-free aspects | 1.000 | 0.935 | 0.967 | 1.000 |
| 11 | Generative Agents: architecture | 1.000 | 0.867 | 1.000 | 0.800 |
| 12 | AutoGen: programming model | 1.000 | 0.830 | 1.000 | 1.000 |
| | **Mean** | **0.842** | **0.828** | **0.837** | **0.914** |

### Observations

- **Retrieval is strong:** context recall is 1.0 on 8 of 12 questions, and the same in all
  three modes, as expected, because retrieval does not depend on the generating provider.
- **Lowest context precision (Q8 DPR, Q9 HyDE, 0.45):** precision rewards relevant chunks
  ranked first. For HyDE all 5 chunks come from the HyDE paper itself, but several are
  experiment or setup sections that do not state the reference claims. For DPR, 2 of the 5
  chunks come from a related paper (Dense X Retrieval) that also discusses dense passage
  retrieval. Recall stays high (1.0 and 0.75), so the needed evidence is present, just not
  always ranked first.
- **Lowest faithfulness (Q2, 0.30 routed / 0.43 NVIDIA / 0.86 OpenAI):** Q2 retrieves 10
  contexts, the most of any question: 5 from Lewis et al. plus 5 from other RAG papers
  (Graph RAG, a RAG survey, CRAG). With more loosely related evidence, the NVIDIA model
  made more claims that RAGAS could not trace to the contexts, while OpenAI stayed closer
  to the evidence, consistent with its higher faithfulness overall.
- **Faithfulness vs relevance trade-off:** OpenAI scores highest on faithfulness but lowest
  on answer relevance (0.763); NVIDIA is the reverse. RAGAS answer relevance penalises
  content that does not directly answer the question, so a model that adds qualifications
  about the evidence can lose relevance while gaining faithfulness.

## Latency

### Per-stage breakdown (offline evaluation, 12 questions per mode)

All 12 questions are single-agent (Research), so the agent does its retrieval and the
final LLM call streams its answer directly (no separate synthesis call). "Agents and
routing" is everything before the final LLM call: follow-up check, supervisor plan,
retrieval, paper resolution, and routing. "Final LLM call" is a non-streamed generation of
the whole answer.

| Mode | Retrieval (median) | Agents and routing (median) | Final LLM call (median) | Total (median) | Total p90 | Total max |
|---|---:|---:|---:|---:|---:|---:|
| Routed (all NVIDIA) | 0.52 s | 0.52 s | 9.3 s | 9.6 s | 11.7 s | 48.2 s |
| OpenAI | 0.59 s | 0.60 s | 4.1 s | 5.0 s | 6.4 s | 9.0 s |
| NVIDIA | 0.57 s | 0.57 s | 6.1 s | 7.1 s | 10.7 s | 38.8 s |

Retrieval (query embedding plus Chroma search) stays under 1 s in the median; the LLM
call is 82–98% of the total. The NVIDIA free endpoint has a long tail (38–48 s outliers),
which explains why the two NVIDIA-generated runs have different medians (9.6 s vs 7.1 s)
for the same model.

### Per query (routed mode)

| # | Agent | Provider | Retrieval | Agents and routing | LLM call | Total |
|---:|---|---|---:|---:|---:|---:|
| 1 | Research | NVIDIA | 1.4 s | 1.5 s | 3.6 s | 5.1 s |
| 2 | Research | NVIDIA | 0.54 s | 0.55 s | 6.1 s | 6.7 s |
| 3 | Research | NVIDIA | 0.49 s | 0.50 s | 47.7 s | 48.2 s |
| 4 | Research | NVIDIA | 0.76 s | 0.77 s | 3.8 s | 4.6 s |
| 5 | Research | NVIDIA | 0.82 s | 0.82 s | 7.7 s | 8.6 s |
| 6 | Research | NVIDIA | 0.54 s | 0.55 s | 33.4 s | 33.9 s |
| 7 | Research | NVIDIA | 0.34 s | 0.34 s | 11.4 s | 11.7 s |
| 8 | Research | NVIDIA | 0.25 s | 0.26 s | 9.0 s | 9.3 s |
| 9 | Research | NVIDIA | 0.20 s | 0.21 s | 9.7 s | 9.9 s |
| 10 | Research | NVIDIA | 0.45 s | 0.45 s | 10.3 s | 10.7 s |
| 11 | Research | NVIDIA | 0.54 s | 0.54 s | 10.8 s | 11.3 s |
| 12 | Research | NVIDIA | 0.50 s | 0.50 s | 6.8 s | 7.3 s |

Questions 3 and 6 show the NVIDIA endpoint's latency tail (48 s and 34 s) on an otherwise
normal retrieval; the per-question numbers for the OpenAI-only and NVIDIA-only runs are in
their result files.

### Deployed TTFT, warm vs cold (Cloud Run, `min-instances=0`)

Measured with SSE from a laptop client against
`https://papertrail-796023488448.us-west1.run.app`. TTFT is the time from sending the
request to the first `token` event. Warm values are medians of 5 consecutive runs.

| Query | Agents (route) | Warm TTFT median (min–max) | Warm total median | Retrieval median |
|---|---|---:|---:|---:|
| How does Self-RAG decide when to retrieve? | Research (NVIDIA) | **1.3 s** (1.1–2.2) | 7.8 s | 0.69 s |
| Summarize the ReAct paper | Summary (OpenAI) | **1.3 s** (1.1–1.4) | 12.7 s | 0.01 s (fetch by paper id) |
| Summarize the ReAct paper with citations. | Data + Summary (OpenAI final) | 13.5 s (10.3–16.2) | 23.3 s | — |
| What are the current citation counts of the most cited RAG papers? | Data + Research, both call Tavily (NVIDIA) | 16.5 s (10.3–21.5) | 27.7 s | 0.39 s |

| Cold start | Value |
|---|---:|
| Idle time before the request | ≈ 30 min (scaled to zero) |
| Query | "Summarize the ReAct paper with citations." (Data + Summary) |
| Cold TTFT | **31.5 s** |
| Cold total | 42.1 s |
| Warm TTFT for the same query | 13.5 s |
| Startup overhead (cold − warm) | ≈ 18 s |
| Failed requests | 0 |

**Representative (warm) latency is 1.3 s TTFT for single-agent questions**, in line with the
reference deployment's ~1.5–2 s warm figure. A single-agent plan streams the agent's own
answer, so the first token arrives right after retrieval. The cold-start overhead (~18 s for
container start and app initialisation, which opens the Chroma index and rebuilds SQLite
from the seed CSVs) is comparable to the reference's ~20–25 s cold TTFT.

Multi-agent questions are slower because two LLM calls run in sequence: each worker writes
a short note, then the final answer synthesizes them. The latency controls in
`docs/architecture.md` (short notes at low reasoning effort, 25 s worker timeout, Data
agent's web check in parallel with its SQL) brought local two-agent TTFT down from
about 17–28 s to about 12–19 s.

## Cost per query

Estimated from provider-reported token counts (`usage` on every call) at the configured
prices: OpenAI `gpt-6.1-sol` at **$2.00 / $10.00 per 1M input/output tokens**, and NVIDIA
`nvidia/nemotron-3-ultra-550b-a55b` at **$0**, using the free NVIDIA API catalog endpoint.
The OpenAI rate is the Standard-tier price on the `gpt-6.1-sol` model page (confirmed
28 October 2026). Cached input tokens ($0.10 / 1M) are billed at the full input rate here,
so the OpenAI figures are a slight upper bound.

| Mode | LLM calls / query | Mean input tokens | Mean output tokens | Mean cost / query | Max cost / query |
|---|---:|---:|---:|---:|---:|
| Routed (all NVIDIA) | 1.0 | 2,135 | 360 | $0.0000 | $0.0000 |
| OpenAI only | 1.0 | 1,945 | 274 | **$0.0066** | $0.0090 |
| NVIDIA only | 1.0 | 2,135 | 369 | $0.0000 | $0.0000 |

OpenAI's output count includes its reasoning tokens. Input token counts differ slightly
between providers because the tokenizers differ.

Other costs:

| Item | Cost |
|---|---|
| Corpus embedding, one-time (3,359 chunks, 927,749 tokens, `text-embedding-3-small` at $0.02/1M) | $0.019 total |
| Query embedding (≈ 20 tokens) | < $0.000001 per query |
| Tavily Remote MCP (only for "latest"/"current" questions) | Free plan credits |
| Cloud Run (`min-instances=0`, 1 vCPU, 2 GiB) | Idle cost $0; covered by GCP free tier / credits |
| RAGAS judge (evaluation only, not per user query) | Several `gpt-6.1-sol` judge calls per question; not included in the per-query cost |

A multi-agent question makes one LLM call per worker plus the final call (3 calls for two
agents); with the routing policy those calls are on NVIDIA unless the question is complex or
involves Summary or Code, where each OpenAI call costs roughly the per-call figure above.

## Provider comparison

| | OpenAI `gpt-6.1-sol` | NVIDIA `nemotron-3-ultra-550b-a55b` |
|---|---|---|
| Faithfulness | **0.920** | 0.828 |
| Answer relevance | 0.763 | **0.804** |
| Context precision / recall | 0.837 / 0.914 | 0.837 / 0.914 (same retrieval) |
| Median end-to-end | **5.0 s** | 7.1 s |
| Tail latency (max) | **9.0 s** | 38.8 s |
| Cost per query | $0.0066 | **$0** |

**What the comparison shows.** OpenAI is the more grounded model (+0.09 faithfulness), and
it is faster and more predictable. NVIDIA is free, slightly more on-topic, and good enough
for focused single-paper lookups, but it is more likely to add unsupported background on
broad questions (Q2) and has a long latency tail.

**How this supports the routing policy** (`docs/architecture.md`, Provider routing):

- Focused lookups and metadata questions go to **NVIDIA** (cost route). On these 12
  focused questions, routed mode reached 0.842 faithfulness at $0, versus 0.920 at $0.0066
  per query for OpenAI everywhere.
- Long-context summaries, code, and complex comparison/critique questions go to
  **OpenAI** (capability route), where its higher faithfulness matters most.

**Routing split in this evaluation.** All 12 test questions are focused, single-paper
Research questions with complexity scores below 5, so routed mode sent all 12 to NVIDIA by
design, and routed mode's quality matches the NVIDIA-only run. The router does choose
OpenAI under normal use: in the deployed app, "Summarize the ReAct paper" routes to OpenAI
(capability route, shown in its `llm_route` trace and postmark), and comparison questions
such as "Compare Self-RAG and HyDE versus standard RAG: critique the retrieval tradeoffs…"
score ≥ 5 and route to OpenAI.

## Limitations

- 12 questions is a small set; single-question scores move a lot between runs, so
  differences under ~0.05 should not be read as meaningful.
- The test set covers single-agent Research questions only. Multi-agent latency was
  measured on the deployment, but its RAGAS quality was not scored.
- The judge is one of the two compared providers (`gpt-6.1-sol`), which may favour OpenAI
  answers on faithfulness.
- NVIDIA latency depends on the free endpoint's load at measurement time.

## Reproduce

```bash
source .venv312/bin/activate
python -m scripts.evaluate_ragas                    # routed -> evaluation/results.json
python -m scripts.evaluate_ragas --provider openai  # -> evaluation/results_openai.json
python -m scripts.evaluate_ragas --provider nvidia  # -> evaluation/results_nvidia.json
python -m scripts.compare_providers                 # comparison table

URL=https://papertrail-796023488448.us-west1.run.app
# default query is "Summarize the ReAct paper with citations." (Data + Summary)
python -m scripts.measure_deployment $URL --runs 1  # after ~15 min idle: cold start
python -m scripts.measure_deployment $URL --runs 5  # warm, same query
python -m scripts.measure_deployment $URL --runs 5 --query "How does Self-RAG decide when to retrieve?"
python -m scripts.measure_deployment $URL --runs 5 --query "Summarize the ReAct paper"
python -m scripts.measure_deployment $URL --runs 5 --query "What are the current citation counts of the most cited RAG papers?"
```
