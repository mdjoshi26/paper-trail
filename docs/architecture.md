# Architecture — PaperTrail Research Paper Assistant

PaperTrail answers questions about a corpus of AI research papers (RAG, retrieval, agents,
multi-agent systems, tool use, reasoning, evaluation, and foundation models). A LangGraph
supervisor fans each question out to specialized agents, routes every generation call
between two LLM providers, and streams a cited answer with an inspectable trace.

| Topic | Section |
|---|---|
| Orchestration diagram: nodes/agents, communication paths, state schema | [Overview](#overview), [State schema](#state-schema) |
| Agent responsibilities and tool access per agent | [Agents and tool access](#agents-and-tool-access) |
| LLM routing table and the routing dimension behind each decision | [Provider routing](#provider-routing) |
| RAG pipeline: corpus, chunking, retrieval k, augmentation prompt template | [RAG pipeline](#rag-pipeline) |
| Durable-state design | [Durable state](#durable-state-not-claimed) |

## Overview

```mermaid
flowchart TD
    U[Browser chat] -->|POST /api/chat + last 3 turns| API[FastAPI SSE endpoint]
    API --> CX[Contextualize: follow-up rewrite]
    CX --> S[LangGraph Supervisor]
    S -->|Send| R[Research Agent]
    S -->|Send| D[Data Agent]
    S -->|Send| M[Summary Agent]
    S -->|Send| C[Code Agent]
    R -->|top-k vector search + named-paper search| CH[(Chroma: paper chunks)]
    R -->|resolve named paper| DB
    R --> TV[Tavily Remote MCP]
    D -->|text-to-SQL, read-only| DB[(SQLite: paper metadata)]
    D --> TV
    M -->|resolve paper| DB
    M -->|whole-paper fetch by paper_id| CH
    C --> AST[Python AST inspection]
    C -->|method-section filter| CH
    R --> SYN{Supervisor: synthesize or direct answer}
    D --> SYN
    M --> SYN
    C --> SYN
    SYN --> PR{Provider router}
    PR -->|complex / code| OA[OpenAI GPT-6.1 Sol]
    PR -->|focused / cost route| NV[NVIDIA Nemotron 3 Ultra]
    OA -->|token SSE| U
    NV -->|token SSE| U
```

The supervisor uses dynamic `Send` fan-out: one or more workers run from explicit state,
and their results converge on the supervisor's synthesis node. A worker failure is returned
as an `AgentResult.error` and recorded as an `agent_error` trace; it never terminates the
graph (see `tests/test_graph.py::test_worker_failure_does_not_crash_graph`). A provider
failure triggers one retry through the alternate provider and emits a `provider_fallback`
trace.

### What the supervisor reads after the workers return

The synthesis node decides the final step from state, not from a fixed sequence:

| State it reads | Decision |
|---|---|
| `planned_agents` has one agent and its `AgentResult` has no error | **Direct answer:** the agent did its tool work (retrieval, SQL, paper fetch) but skipped its own LLM call; its prepared prompt and system prompt become the streamed final answer. This removes a second, sequential LLM call and cuts time to first token for most questions. |
| One agent, but it failed | **Synthesis** with the error recorded, so the answer explains what could not be retrieved. |
| Several agents | **Synthesis** of every worker output and error into one cited answer. |
| A worker in a multi-agent plan has `error` set and also kept `content` (timeout) | Synthesis receives the error plus that worker's raw retrieved evidence, so its citations still reach the answer. |
| `planned_agents` contains `code` or `summary` | Final answer takes the capable (OpenAI) route; otherwise the complexity score decides. |

Each outcome emits an `llm_route` trace from the supervisor; a direct answer is labelled
"Single-agent plan: the … agent's answer streams directly".

### Latency controls for multi-agent plans

When several agents run, each still makes its own routed LLM call under its own system
prompt, but that call only produces a note for synthesis, so it is kept short:

- **Short notes:** the worker prompt asks for at most 8 cited bullet findings, capped at
  `WORKER_MAX_OUTPUT_TOKENS` (900).
- **Lower reasoning effort:** OpenAI worker notes run at `WORKER_REASONING_EFFORT=low`;
  the streamed final answer keeps `FINAL_REASONING_EFFORT=medium`. NVIDIA calls already run
  with thinking disabled. This changes how hard a call thinks, not which provider is chosen.
- **Worker timeout:** a note that takes longer than `WORKER_TIMEOUT_SECONDS` (25 s) is
  abandoned. The worker returns `AgentResult.error` with its retrieved evidence, emits an
  `agent_error` trace (`details.evidence_kept: true`), and synthesis continues. Single-agent
  plans have no timeout, because there is nothing else to answer from.
- **Parallel tool work:** the Data agent runs its Tavily check while it writes and runs the
  SQL, not after it.

The note limits (token cap, reasoning effort, timeout) are recorded on each worker's
`agent_complete` trace. Measured locally on two-agent
questions (Data + Research, Data + Summary), time to first token dropped from about 17–28 s
to about 12–19 s.

## State schema

`GraphState` (`app/models.py`) is the only channel between nodes. Fields marked
*reducer* are merged across parallel workers instead of overwritten.

```mermaid
classDiagram
    class GraphState {
        query: str
        original_query: str
        session_id: str
        history: list~HistoryTurn~
        planned_agents: list~AgentName~
        plan_reason: str
        complexity_score: int
        needs_current_info: bool
        agent_results: list~AgentResult~ reducer
        traces: list~TraceEvent~ reducer
        citations: list~Citation~ reducer
        final_prompt: str
        final_system_prompt: str
        final_provider: openai | nvidia
        final_model: str
        final_route_reason: str
    }
    class AgentResult {
        agent: research | data | summary | code
        content: str
        citations: list~Citation~
        traces: list~TraceEvent~
        error: str | None
        deferred_prompt: str | None
        system_prompt: str | None
    }
    class TraceEvent {
        kind: str
        agent: str
        provider / model
        message / reason
        duration_ms
        details: dict
    }
    class Citation {
        source_id / chunk_id
        title / uri / excerpt
        context (internal, for RAGAS)
    }
    GraphState "1" o-- "*" AgentResult
    GraphState "1" o-- "*" TraceEvent
    GraphState "1" o-- "*" Citation
```

Who writes what: `contextualize` writes `query`/`original_query`; `supervisor` writes
`planned_agents`, `plan_reason`, `complexity_score`, `needs_current_info`; each worker
appends to `agent_results`, `traces`, `citations`; `synthesize` writes the `final_*` fields
that the SSE endpoint streams from.

| Field | Purpose |
|---|---|
| `query`, `session_id` | Request identity; `query` is the standalone form the agents work from |
| `original_query`, `history` | The question as typed, and the earlier turns the browser sent with it |
| `planned_agents`, `plan_reason` | Inspectable supervisor decision, including the matched intent keyword per agent |
| `complexity_score`, `needs_current_info` | Routing inputs |
| `agent_results` | Reducer-merged worker outputs/errors |
| `traces` | Reducer-merged graph, tool, and model events |
| `citations` | Reducer-merged paper-chunk, database, and web sources |
| `final_prompt`, `final_system_prompt` | Evidence-preserving final input, and the prompt it runs under (the synthesis prompt, or the single agent's own prompt on a direct answer) |
| `final_provider`, `final_model`, `final_route_reason` | Final generation route |

## Durable state (not claimed)

PaperTrail does **not** claim conversation or agent state that survives Cloud Run instance
replacement, so per §2.7/§4.4 it needs no Firestore, Cloud SQL, or GCS store:

- **Graph state** lives only for the duration of one request and is discarded afterwards.
  No LangGraph checkpointer is configured. `session_id` is an observability label for the
  trace, not a memory key.
- **Conversation context** for follow-ups is held by the browser and sent with every
  request (see below). Any instance can serve any request, so scaling, restarts, and
  redeploys lose nothing the server was responsible for. Reloading the page clears it,
  and the UI says so.
- **The RAG index** is a read-only Chroma directory baked into the container image at
  build time; it is a deployment artifact, not user state.
- **The SQLite metadata database** is rebuilt at startup in `/tmp` from the committed seed
  CSVs and is only read by the Data agent's read-only SQL.

If cross-session memory were added later, the natural path would be the Firestore
LangGraph checkpointer keyed by a user id.

### Follow-up questions (client-held history)

Follow-up context is sent by the client with each request; the server is stateless and
stores no conversation state. The browser keeps the last three question/answer pairs of the
current tab (answers truncated to 1,500 characters) and posts them as `history`. History is
lost on page reload by design, and because every request carries its own context, a
follow-up still works after a Cloud Run instance restart or redeploy.

The `contextualize` node runs before the supervisor:

1. With no history, the question passes through unchanged.
2. A cheap gate (`app/context.py`) checks for back-references (`it`, `its`, `this paper`,
   `what about`, …) or a very short question. A self-contained question skips the model
   call and is used as written.
3. A follow-up is rewritten into one standalone question by the routed model (normally
   the NVIDIA cost route), for example "What are its limitations?" becomes "What are the
   main limitations of the ReAct paper (Yao et al., 2022)?". If the call fails, a
   deterministic fallback appends the previous question.

Every decision emits a `context_rewrite` trace with the original and standalone question,
and the UI shows the rewrite as "Read as …" under the question. Planning, retrieval, and
paper resolution all use the standalone form; synthesis sees both forms. The
Chroma index and the SQLite metadata snapshot are read-mostly deployment artifacts: the
index is baked into the container image, and SQLite is rebuilt from the committed seed
CSVs at startup.

## Agents and tool access

Each agent has its own system prompt (`app/prompts.py`) and a different set of tools.

| Agent | Responsibility | Distinct tools | System prompt | Provider / model |
|---|---|---|---|---|
| Supervisor | Intent classification, fan-out, provider routing, result integration | LangGraph state and routing policy (planning is deterministic code, no LLM call) | `SYNTHESIS_PROMPT` (multi-agent answer), `CONTEXTUALIZE_PROMPT` (follow-up rewrite) | Final answer: routed (see below) |
| Research | Grounded answers about methods and findings, plus newer developments | Top-k Chroma similarity search across all papers; when the question names a paper (arXiv id, short name, title, or "Surname et al."), that paper's abstract plus its 3 closest chunks; Tavily MCP search | `RESEARCH_PROMPT` | NVIDIA Nemotron 3 Ultra; OpenAI GPT-6.1 Sol when complex |
| Data | Questions about the collection itself: counts, years, authors, citation counts | Model-written read-only SQL over SQLite (validated, with a template fallback); Tavily MCP search | `DATA_PROMPT`, `SQL_WRITER_PROMPT` | NVIDIA; OpenAI when complex |
| Summary | Structured summary of one named paper, or of a topic across papers | Paper resolver over SQLite (arXiv id, short name, or title overlap); whole-paper chunk fetch in reading order from Chroma | `SUMMARY_PROMPT` | OpenAI, always |
| Code | Implementing or reviewing code for a technique from a paper | Python AST static inspection; Chroma retrieval restricted to `section_type = method` | `CODE_PROMPT` | OpenAI, always |

The supervisor plans agents from intent keywords in the question (`app/routing.py`):
"how many", "most cited", "citations", "per year" → Data; "summarize", "overview",
"key contributions" → Summary; "implement", "python", fenced code → Code; "explain",
"how does", "what is", "latest", "current" → Research. Research is also the default when
nothing matches, and a question with complexity score ≥ 5 (compare, critique, tradeoff, …)
adds Summary. Every matched keyword is recorded in `plan_reason` and shown in the
`agent_route` trace, so anyone inspecting the trace can see why each agent ran.

Research and Summary both read Chroma, but they read it differently. Research runs a
similarity search across the whole corpus. Summary first decides *which* paper the request
means, then loads that paper's chunks by `paper_id` in reading order, covering abstract,
introduction, method, experiments, and conclusion within a 14-chunk budget. Summary has no
web access. Research uses the paper resolver only to add a named paper's own chunks to its
corpus-wide search, because a survey that discusses a paper often outranks the paper itself.

### MCP tool sharing

Research and Data share the same Tavily Remote MCP server (Streamable HTTP, API key as a
query parameter) for different purposes:

- **Research** calls it for developments newer than the papers ("latest", "state of the
  art", "since then").
- **Data** calls it to check figures newer than the dated Semantic Scholar snapshot
  (for example current citation counts or new benchmark results).

Each agent's web results get their own citation ids (`web-N` for Research, `web-data-N`
for Data) so they never overwrite each other when citations are merged. Every call emits
an `mcp_tool_call` trace naming the agent, server, and discovered tool. This is the
how the two agents share one MCP tool.

## Provider routing

Routing is hybrid cost/capability logic in `app/routing.py`, not a fixed agent-to-model
mapping.

| Decision | Condition | Provider / model | Routing dimension | Rationale |
|---|---|---|---|---|
| Summary agent call | always | OpenAI `gpt-6.1-sol` | Capability | Reads up to 14 chunks of one paper in reading order (long context) |
| Code agent call | always | OpenAI `gpt-6.1-sol` | Capability | Code generation and review need the stronger model |
| Research / Data agent call, follow-up rewrite | complexity score ≥ 5 | OpenAI `gpt-6.1-sol` | Cost (score-based) | Multi-step comparison, critique, or tradeoff reasoning is worth paying for |
| Research / Data agent call, follow-up rewrite | complexity score < 5 | NVIDIA `nvidia/nemotron-3.5-super-vl-120b-a12b` | Cost (score-based) | Focused lookups and SQL explanation are bounded work; free tier |
| Final answer (direct answer or synthesis) | Code or Summary ran | OpenAI | Capability | Long-context and code answers keep the capable route through the final step |
| Final answer (direct answer or synthesis) | otherwise | score + 2: OpenAI if ≥ 5, else NVIDIA | Hybrid | The final answer carries the most weight, so it gets a capability bonus on top of the cost score |
| Any call | chosen provider errors | the other provider | Availability | One retry, recorded as a `provider_fallback` trace |
| Evaluation only | `ROUTER_FORCE_PROVIDER` set | the forced provider | — | Side-by-side provider comparison; stated in every route reason |

Per agent in practice: Summary and Code use OpenAI; Research and Data use NVIDIA unless
the question is complex; the final answer uses OpenAI for summaries, code, and complex
questions, and NVIDIA for focused lookups and metadata questions.

The complexity score uses query length, comparison/critique terms (`compare`, `versus`,
`critique`, `implement`, …), fenced code, the agent type, and whether the call is the
final synthesis. Every call emits an `llm_route` trace with provider, exact model, score,
and reason, and the UI repeats the plan and final route under each answer.

## RAG pipeline

**Corpus.** 66 arXiv papers listed by id and topic in `data/corpus_sources.json`.
`scripts/fetch_corpus.py` pulls titles, authors, dates, and categories from the arXiv API,
downloads each PDF, and extracts the text with `pypdf`. It also takes a dated
citation-count snapshot from the Semantic Scholar batch API. The metadata is written to
`data/seed/papers.csv` and `data/seed/paper_authors.csv` for the Data agent.

**Chunking** (`app/chunking.py`).

0. Repair extraction damage: some PDFs embed fonts whose character codes are offset by 29,
   so pypdf returns `$FW` for "Act"; such runs are shifted back (ReAct, Reflexion, Tree of
   Thoughts). Chunks made of unrecoverable glyphs are dropped.
1. Detect section headings in the extracted text: numbered headings (`3`, `3.1`,
   `III.`) and named headings (Abstract, Introduction, Related Work, …).
2. Classify each section as abstract, introduction, related_work, background, method,
   experiments, analysis, conclusion, appendix, or body, matching keywords on word
   boundaries ("Abstractive Question Answering" is not the abstract). Subsections inherit
   their parent's type.
3. Drop everything from References/Bibliography onward, so citation lists don't pollute
   retrieval.
4. Within each section, split into 1,400-character chunks with 220-character overlap,
   breaking on word boundaries. Chunks never span two sections.
5. Chunk ids are `<arxiv id>#c<index>` (for example `2005.11401#c012`), and that id is
   what answers cite.

**Storage.** `scripts/ingest.py` embeds batches of 64 chunks with OpenAI
`text-embedding-3-small` and upserts them into a persistent Chroma collection
(`arxiv_papers`, cosine space). Metadata per chunk: `source`, `title`, `uri`, `year`,
`first_author`, `topic`, `section`, `section_type`, `chunk_index`.

**Retrieval.** Research uses top-k=5 similarity; when the question names a paper it also
adds that paper's abstract (first abstract chunks in reading order) and its 3 closest
chunks. Code uses k=4 with a `section_type = method` filter, falling back to unfiltered
search when fewer than two method chunks match. Summary fetches a whole paper by `source`
and keeps reading order.

**Retrieval k summary.**

| Agent | k | Filter |
|---|---|---|
| Research | 5 (`RAG_TOP_K`) + named paper's abstract (≤ 2) + 3 paper-scoped chunks, de-duplicated | `source = <paper_id>` for the scoped part |
| Code | 4 | `section_type = method`, unfiltered fallback |
| Summary, named paper | whole paper, up to 14 chunks (`SUMMARY_MAX_CHUNKS`) | `source = <paper_id>`, reading order |
| Summary, topic | 10 | none |

**Augmentation prompt template.** Each agent's system prompt (`app/prompts.py`) carries
the citation rules; the user prompt carries the evidence. Every retrieved chunk is
rendered by `format_retrieved_context` (`app/rag.py`) as:

```text
[chunk=2005.11401#c012; paper="Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks (2020)"; section=Methods; score=0.812]
<chunk text>
```

and the agents assemble their user prompts as:

```text
# Research Agent (system: RESEARCH_PROMPT)
Question:
{standalone question}

PAPER EVIDENCE:
{formatted chunks}

LIVE WEB EVIDENCE:
{Tavily results as "[web-N] title (url)" + content | "Live retrieval was not required for this query."}

# Summary Agent (system: SUMMARY_PROMPT)
Summary request:
{question}

SCOPE: whole paper {arxiv id} | cross-paper topic

PAPER CHUNKS:
{formatted chunks in reading order}

# Code Agent (system: CODE_PROMPT)
Programming request:
{question}

STATIC INSPECTION:
{AST facts for supplied code}

METHOD EXCERPTS:
{formatted method-section chunks}

# Data Agent (system: DATA_PROMPT)
Question:
{question}

LOCAL SQL RESULT:
{executed SQL + result table}

LIVE CONTEXT:
{Tavily results as "[web-data-N] title (url)" + content | "Not requested."}
```

In a multi-agent plan each worker's prompt also ends with the short-note instruction
(≤ 8 cited bullets). The synthesis prompt (system: `SYNTHESIS_PROMPT`) is:

```text
Original question:            (or "Question as asked" + "Standalone form" for follow-ups)
{question}

WORKER OUTPUTS:
## Research Agent
{note | ERROR: … + raw evidence on timeout}
## Data Agent
{note}

AVAILABLE CITATIONS:
- 2005.11401: Retrieval-Augmented Generation for … (https://arxiv.org/abs/2005.11401)
- web-1: … (https://…)
```

**Generation.** Agent and synthesis prompts require `[chunk_id]` citations for paper
claims and `[web-N]` for web claims. The UI lists every cited chunk with its paper title,
year, arXiv link, chunk id, and excerpt.

**Evaluation.** `scripts/evaluate_ragas.py` runs the fixed questions in
`evaluation/questions.json` through the full graph and scores faithfulness, answer
relevance, context precision, and context recall. RAGAS contexts are the exact evidence the
agents received (each citation carries its full chunk, SQL result, or web text internally;
it is never sent to the browser). Every LLM call's provider-reported token usage is recorded
for cost per query. `--provider openai|nvidia` pins every call to one provider (a
`ROUTER_FORCE_PROVIDER` setting, visible in each route reason), and
`scripts/compare_providers.py` tabulates the routed and pinned runs side by side.

## Streaming and frontend

`static/index.html` is a single vanilla HTML/CSS/JS file served by FastAPI; there is no
framework or build step. The browser makes a POST to `/api/chat` with
`{query, session_id, history}` and reads the response body with `ReadableStream`. The API emits SSE frames named `status`, `trace`, `citation`,
`token`, `error`, and `done`.

Each turn shows:

- **Relay strip:** the four agents, lit when planned, each labelled with the provider it was
  routed to and marked when it called the Tavily MCP tool or failed.
- **Postmark:** the final provider and model, with the route reason in the colophon below
  the answer, along with time to first token and total time.
- **Answer:** streamed token by token; `[chunk_id]` and `[web-N]` citations become numbered
  margin notes with paper title, year, arXiv link, chunk id, and excerpt.
- **Orchestration log:** a collapsible timeline of every trace event (rewrite, plan,
  routes, retrievals, SQL, MCP calls, fallbacks, errors) with durations and details.

The "New notebook ↺" button reloads the page, which clears the browser-held history. The
full UI specification is in `docs/frontend_vibecode_prompt.md`.

Text is rendered with `textContent` (no `innerHTML` of model output), and citation URLs are
restricted to HTTP(S).
