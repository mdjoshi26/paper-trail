# PaperTrail: Multi-Agent Research Paper Assistant

**Live deployment:** <https://papertrail-796023488448.us-west1.run.app>

PaperTrail is a FastAPI and LangGraph application. It answers
questions about a corpus of 66 arXiv papers on RAG, retrieval, LLM agents, multi-agent
systems, tool use, reasoning, evaluation, and foundation models. A supervisor sends each
question to Research, Data, Summary, and Code agents, routes generation between OpenAI and
NVIDIA, cites paper chunks from Chroma, shares Tavily Remote MCP between two agents, and
streams the answer plus an inspectable trace to a single-page vanilla JavaScript frontend.

Example questions:

| Question | What runs |
|---|---|
| "How does Self-RAG decide when to retrieve?" | Research: vector search over paper chunks (NVIDIA) |
| "Summarize the ReAct paper" | Summary: resolves the paper, reads it in section order (OpenAI) |
| "Which papers in the corpus are the most cited?" | Data: text-to-SQL over the metadata snapshot |
| "What are the latest developments in agent benchmarks since SWE-bench?" | Research + Tavily MCP for post-publication news |
| "What are the current citation counts of the most cited RAG papers?" | Data + Research, both calling Tavily MCP |
| "Implement reciprocal rank fusion in Python" | Code: AST inspection + method-section retrieval (OpenAI) |
| then "What are its limitations?" | Follow-up rewritten from the previous turn ("Read as …") |

## Architecture at a glance

- LangGraph supervisor: `contextualize → supervisor → Send fan-out to workers → synthesize`,
  with worker failures and timeouts isolated as `AgentResult.error`
- **Research Agent:** top-k Chroma similarity search, named-paper scoped search, Tavily MCP
- **Data Agent:** model-written, validated read-only SQL over arXiv/Semantic Scholar metadata, Tavily MCP
- **Summary Agent:** paper resolver + whole-paper chunk fetch in reading order
- **Code Agent:** Python AST static inspection + method-section retrieval
- Section-aware chunking that repairs PDF extraction damage and drops reference lists;
  chunk ids like `2005.11401#c012`
- Hybrid router: NVIDIA for focused lookups and metadata questions; OpenAI for whole-paper
  summaries (long context), code, and complex comparisons. Every decision is in the trace.
- POST `/api/chat` streaming `status`, `trace`, `citation`, `token`, `error`, and `done` SSE events
- Stateless Cloud Run service with no durable-conversation claim. Follow-ups work because
  the browser resends its last 3 turns; nothing is stored server-side and reload clears it.

Details: `docs/architecture.md` (diagrams, state schema, routing table, RAG design) and
`docs/evaluation.md` (RAGAS, latency, cost, provider comparison).

## Provider requirements

| Service | Needed for | Required? | Environment variable |
|---|---|---|---|
| OpenAI API | `gpt-6.1-sol` generation (capability route), `text-embedding-3-small` embeddings (ingestion and every query), RAGAS judge | **Yes** | `OPENAI_API_KEY` |
| NVIDIA API catalog (build.nvidia.com) | `nvidia/nemotron-3.5-super-vl-120b-a12b` generation (cost route), via the OpenAI-compatible endpoint `https://integrate.api.nvidia.com/v1` | **Yes** | `NVIDIA_API_KEY` |
| Tavily | Remote MCP web search (`https://mcp.tavily.com/mcp/?tavilyApiKey=…`, Streamable HTTP) shared by Research and Data | Recommended; without it the app runs and the trace says no web search was performed | `TAVILY_API_KEY` |
| Google Cloud | Cloud Run, Cloud Build, Artifact Registry, Secret Manager | For deployment | — |

The exact deployable model IDs are pinned in `.env.example` and `deploy/cloudrun.env.yaml`:

```text
gpt-6.1-sol
nvidia/nemotron-3.5-super-vl-120b-a12b
text-embedding-3-small
```

If either generation key is missing, the app starts in deterministic **demo mode**
(`/api/health` reports `"demo_mode": true`). Demo mode exercises the graph, routing, and UI
without model calls; it is for local interface checks only.

## Cost and access

"Measured" figures come from the evaluation runs on 27–28 October 2026
(`docs/evaluation.md`); list prices and their sources are given below the table.

| Item | Access used | Cost |
|---|---|---|
| OpenAI `gpt-6.1-sol` | Direct API key, pay-as-you-go | $2 / 1M input, $10 / 1M output tokens. **Measured: $0.0066 per query** when OpenAI generates the answer |
| NVIDIA Nemotron 3 Ultra | Build/NIM API key | Free prototype endpoint (quotas and terms may change). **Measured: $0 per query** |
| OpenAI `text-embedding-3-small` | Same OpenAI key | $0.02 / 1M tokens. Building the index once: 927,749 tokens ≈ **$0.02**; each query ≈ 20 tokens |
| Tavily Remote MCP | Free plan | Free plan credits; called only for "latest"/"current" questions |
| Cloud Run | GCP free tier / credits | `min-instances=0`, so idle cost is $0 |
| Running the full evaluation (3 modes + RAGAS judge) | OpenAI key | Answers: 12 × $0.0066 in OpenAI mode, $0 in the NVIDIA and routed modes; plus the `gpt-6.1-sol` RAGAS judge calls for all 36 answers |

With the production routing policy most focused questions run on NVIDIA at $0; summaries,
code, and complex comparisons use OpenAI at roughly $0.005–0.01 per answer.

Price sources (checked 2026-10-24): [OpenAI `gpt-6.1-sol` model page](https://developers.openai.com/api/docs/models/gpt-6.1-sol)
and [NVIDIA Nemotron 3.5 Super model page](https://build.nvidia.com/nvidia/nemotron-3.5-super-vl-120b-a12b).
Per-query costs above are computed from provider-reported token counts at these prices;
provider pricing and free-tier terms can change after this date.

## Local setup

Use **Python 3.12 or 3.13** (3.13 is the container target). Python 3.14 does not work:
`chromadb` 1.2.1 depends on pydantic v1.

```bash
python3.13 -m venv .venv          # or python3.12
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
cp .env.example .env
```

Put `OPENAI_API_KEY`, `NVIDIA_API_KEY`, and `TAVILY_API_KEY` in `.env`. Never commit
`.env`; it is excluded by `.gitignore`, `.dockerignore`, and `.gcloudignore`.

### Build the corpus and index

The source archive does not include the downloaded papers or the Chroma index (they are
generated artifacts). Rebuild them from the repository root, running scripts as modules:

```bash
python -m scripts.fetch_corpus     # free: arXiv API + PDFs, Semantic Scholar snapshot (~4 min)
python -m scripts.ingest --reset   # needs OPENAI_API_KEY: embeds 3,359 chunks into Chroma (~$0.02)
python -m scripts.init_db          # rebuilds data/app.db from data/seed/*.csv
```

`fetch_corpus` reads the paper ids and topics in `data/corpus_sources.json`. It downloads
titles, authors, dates, and categories from the arXiv API and each PDF from arxiv.org
(paced at one request every 3 seconds, as arXiv asks of automated clients), then extracts
the text into `data/corpus_downloads/`. It also records citation counts from the Semantic
Scholar batch API (pass `--skip-metrics` to skip this). The metadata is written to
`data/seed/papers.csv` and `data/seed/paper_authors.csv`, which are committed: the app
rebuilds SQLite from them at startup.

Ingestion repairs PDF text, splits each paper into sections, drops References onward,
chunks each section (1,400 characters, 220 overlap), and embeds the chunks into the
persistent Chroma collection `arxiv_papers` in `chroma_index/`.

### Run and test

```bash
uvicorn main:app --reload --port 8080
python -m pytest -q                # 64 tests, no API keys needed
```

Open <http://localhost:8080>.

```bash
curl http://localhost:8080/api/health
# {"status":"ok","demo_mode":false,"rag_ready":true,"database_ready":true}
curl -N -X POST http://localhost:8080/api/chat \
  -H 'Content-Type: application/json' \
  -d '{"query":"How many papers per year are in the corpus, and summarize the ReAct paper"}'
```

### Configuration

All settings are environment variables (see `.env.example`). The ones you may want to change:

| Variable | Default | Effect |
|---|---|---|
| `RAG_TOP_K` | 5 | Chunks retrieved per Research query |
| `SUMMARY_MAX_CHUNKS` | 14 | Chunk budget for a whole-paper summary |
| `HISTORY_MAX_TURNS` | 3 | Earlier turns accepted for follow-up rewriting |
| `FINAL_REASONING_EFFORT` / `WORKER_REASONING_EFFORT` | medium / low | OpenAI reasoning effort for the final answer / multi-agent worker notes |
| `WORKER_MAX_OUTPUT_TOKENS`, `WORKER_TIMEOUT_SECONDS` | 900, 25 | Size cap and timeout for worker notes in multi-agent plans |
| `ROUTER_FORCE_PROVIDER` | unset | Evaluation only: pin every call to `openai` or `nvidia` |

## Evaluation

With both provider keys configured and the index built:

```bash
python -m scripts.evaluate_ragas --limit 2           # cheap smoke test
python -m scripts.evaluate_ragas                     # routed -> evaluation/results.json
python -m scripts.evaluate_ragas --provider openai   # all calls on OpenAI -> results_openai.json
python -m scripts.evaluate_ragas --provider nvidia   # all calls on NVIDIA -> results_nvidia.json
python -m scripts.compare_providers                  # side-by-side markdown table
```

Each run scores the 12 questions in `evaluation/questions.json` with RAGAS (faithfulness,
answer relevance, context precision, context recall) and records per-stage latency and
provider-reported token usage. Deployed latency:

```bash
URL=https://papertrail-796023488448.us-west1.run.app
python -m scripts.measure_deployment $URL --runs 5 --query "How does Self-RAG decide when to retrieve?"
```

Results from the submitted runs are in `docs/evaluation.md`.

## Google Cloud Run deployment

These commands deploy to a fresh GCP project with Artifact Registry, Cloud Build, Cloud Run,
and Secret Manager. Build the Chroma index locally first (see above): it is baked into the
image.

### One-time project setup

```bash
export PROJECT_ID="your-gcp-project-id"
export REGION="us-west1"
export REPOSITORY="agent-images"
export SERVICE="papertrail"

gcloud auth login
gcloud config set project "$PROJECT_ID"
gcloud services enable --project "$PROJECT_ID" \
  run.googleapis.com \
  cloudbuild.googleapis.com \
  artifactregistry.googleapis.com \
  secretmanager.googleapis.com

gcloud artifacts repositories create "$REPOSITORY" --project "$PROJECT_ID" \
  --repository-format=docker \
  --location="$REGION" \
  --description="PaperTrail agent containers"
```

Create the secrets interactively, so the keys never appear in source control or shell
history:

```bash
read -s OPENAI_VALUE
printf '%s' "$OPENAI_VALUE" | gcloud secrets create openai-api-key --project "$PROJECT_ID" --data-file=-
unset OPENAI_VALUE

read -s NVIDIA_VALUE
printf '%s' "$NVIDIA_VALUE" | gcloud secrets create nvidia-api-key --project "$PROJECT_ID" --data-file=-
unset NVIDIA_VALUE

read -s TAVILY_VALUE
printf '%s' "$TAVILY_VALUE" | gcloud secrets create tavily-api-key --project "$PROJECT_ID" --data-file=-
unset TAVILY_VALUE
```

Grant the default runtime service account access to the three secrets:

```bash
export PROJECT_NUMBER="$(gcloud projects describe "$PROJECT_ID" --format='value(projectNumber)')"
export RUNTIME_SA="${PROJECT_NUMBER}-compute@developer.gserviceaccount.com"

for SECRET in openai-api-key nvidia-api-key tavily-api-key; do
  gcloud secrets add-iam-policy-binding "$SECRET" --project "$PROJECT_ID" \
    --member="serviceAccount:${RUNTIME_SA}" \
    --role="roles/secretmanager.secretAccessor"
done
```

### Build and deploy

```bash
export IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPOSITORY}/${SERVICE}:v1"
gcloud builds submit --project "$PROJECT_ID" --region "$REGION" --tag "$IMAGE" .
```

Non-secret settings live in `deploy/cloudrun.env.yaml` rather than one long
`--set-env-vars` line: a terminal line wrap inside that line puts newline characters into
the values and the container fails to start.

```bash
gcloud run deploy "$SERVICE" --project "$PROJECT_ID" \
  --image "$IMAGE" \
  --region "$REGION" \
  --platform managed \
  --allow-unauthenticated \
  --memory 2Gi \
  --cpu 1 \
  --concurrency 10 \
  --timeout 300 \
  --min-instances 0 \
  --max-instances 3 \
  --env-vars-file deploy/cloudrun.env.yaml \
  --set-secrets="OPENAI_API_KEY=openai-api-key:latest,NVIDIA_API_KEY=nvidia-api-key:latest,TAVILY_API_KEY=tavily-api-key:latest"
```

To redeploy after a change, build with a new tag (`:v2`, …) and run the same deploy command.
Every command passes `--project "$PROJECT_ID"` explicitly, so a different default project in
`gcloud config` cannot send a build or deploy to the wrong place.

To rotate an API key, add a new secret version and redeploy (the service reads `:latest`):

```bash
read -s OPENAI_VALUE
printf '%s' "$OPENAI_VALUE" | gcloud secrets versions add openai-api-key --project "$PROJECT_ID" --data-file=-
unset OPENAI_VALUE
```

To roll back, route traffic to an earlier revision:

```bash
gcloud run revisions list --project "$PROJECT_ID" --service "$SERVICE" --region "$REGION"
gcloud run services update-traffic "$SERVICE" --project "$PROJECT_ID" --region "$REGION" --to-revisions <revision>=100
```

If the container fails to start, read its logs:

```bash
gcloud logging read --project "$PROJECT_ID" "resource.type=cloud_run_revision AND resource.labels.service_name=$SERVICE" \
  --limit 30 --format="value(textPayload)"
```

### Verify

```bash
export SERVICE_URL="$(gcloud run services describe "$SERVICE" --project "$PROJECT_ID" --region "$REGION" --format='value(status.url)')"
curl "$SERVICE_URL/api/health"
curl -N -X POST "$SERVICE_URL/api/chat" \
  -H 'Content-Type: application/json' \
  -d '{"query":"How does Self-RAG decide when to retrieve?"}'
```

Then in the browser:

1. A paper question ("How does Self-RAG decide when to retrieve?") streams a cited answer
   with numbered margin notes linking to arXiv chunks.
2. A current-information question ("latest developments in agent benchmarks since
   SWE-bench") shows an `mcp_tool_call` (Tavily) in the orchestration log.
3. "What are the current citation counts of the most cited RAG papers?" shows the executed
   SQL and both Data and Research calling Tavily.
4. "Summarize the ReAct paper" routes to OpenAI; a focused lookup routes to NVIDIA. Each
   answer's postmark and colophon show the provider, model, and route reason.
5. A follow-up ("What are its limitations?") shows a "Read as …" rewrite.
6. The first request after the service scales to zero completes without error
   (measured cold TTFT: 31.5 s).

## Repository layout

```text
app/            FastAPI app, LangGraph graph, agents, routing, RAG, MCP client, prompts
static/         index.html: the vanilla HTML/CSS/JS frontend
scripts/        corpus fetch, ingestion, DB init, RAGAS evaluation, deployment latency
data/           corpus_sources.json and seed CSVs (papers and PDFs are downloaded)
evaluation/     questions.json and the evaluation result files
deploy/         cloudrun.env.yaml (non-secret Cloud Run settings)
docs/           architecture.md, evaluation.md, frontend_vibecode_prompt.md
tests/          pytest suite (runs in demo mode, no keys)
main.py         uvicorn entry point (main:app)
Dockerfile      python:3.13-slim multi-stage build, non-root user
```

## Source archive

Create the zip from the parent directory, excluding secrets and generated artifacts:

```bash
cd ..
zip -r papertrail.zip Agentic_Asg2 \
  -x "Agentic_Asg2/.env" "Agentic_Asg2/.venv*/*" "*/__pycache__/*" "*.pyc" "*.DS_Store" \
     "Agentic_Asg2/.pytest_cache/*" "Agentic_Asg2/.ruff_cache/*" "Agentic_Asg2/tmp/*" \
     "Agentic_Asg2/chroma_index/*" "Agentic_Asg2/data/app.db" \
     "Agentic_Asg2/data/corpus_pdfs/*" "Agentic_Asg2/data/corpus_downloads/*"
unzip -l papertrail.zip | grep -E "/\.env$|\.venv" || echo "clean"
```

Keep `evaluation/results*.json` in the archive: they are the raw data behind
`docs/evaluation.md`.
