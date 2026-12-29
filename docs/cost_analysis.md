# Cost Analysis

Commercial model prices and free tiers change frequently. This file therefore defines the **measurement method** instead of hard-coding an evergreen dollar total.

## Implemented routing configuration

| Role | Provider | Current reference model |
|---|---|---|
| Focused paper lookup / single-paper summary / SQL explanation | NVIDIA | `nvidia/nemotron-3.5-super-vl-120b-a12b` |
| Code/high-complexity/final synthesis | OpenAI | `gpt-6.1-sol` |
| RAGAS judge | OpenAI | Evaluator default configured by RAGAS |
| Embedding | OpenAI | `text-embedding-3-small` |

This is not a permanent role-to-provider mapping. `app/routing.py` calculates a complexity
score for each generation call, and normal test cases exercise both providers. The UI
shows the selected provider, exact model, score, and rationale.

As checked on 2026-10-24, OpenAI lists standard `gpt-6.1-sol` prices of $2 per million
input tokens and $10 per million output tokens. NVIDIA exposes a free prototype endpoint
for Nemotron 3 Ultra and lists several separately priced partner endpoints. The final
report must use the actual endpoint and prices used during the measured run rather than
assuming the prototype remains free.

## What to record for a verification pass

For each query or evaluation batch, record:

1. provider and exact model ID;
2. input/output tokens when the SDK exposes them;
3. current provider price used for the estimate;
4. embedding tokens/cost for corpus ingestion (66 papers; `scripts/ingest.py` prints the
   token count);
5. Tavily usage under the currently available free plan;
6. Cloud Run compute estimate;
7. persistence cost when material.

## Why there is no NVIDIA-only "free path"

An earlier version allowed `LLM_BACKEND=nvidia` to route every role to a single provider. That no longer exists: the design routes across two different providers so each request can trade cost against capability and fall back on provider failure.

The implemented low-cost configuration pairs NVIDIA with OpenAI and deliberately routes
ordinary inputs through both during verification.

## Persistence

This application is stateless between requests and does not claim durable conversation
memory, so it does not provision a billable state database. Chroma is a read-mostly
corpus index baked into the image, and the SQLite paper-metadata database is rebuilt from
committed seed CSVs at startup. arXiv and Semantic Scholar are free, unauthenticated APIs
used only when the corpus is rebuilt. GCS/GCSFuse, Firestore, or Cloud SQL would be needed
if durable multi-turn memory were added later.

## Release-time action

Before publishing a dollar estimate, re-check each provider's official pricing page and date-stamp the estimate in this file.
