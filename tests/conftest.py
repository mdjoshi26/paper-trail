import csv
from pathlib import Path

import pytest

from app.config import Settings


PAPERS = [
    ("2210.03629", "ReAct: Synergizing Reasoning and Acting in Language Models", "2022-10-06", 2022, "agents", "Shunyu Yao", 5000),
    ("2005.11401", "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks", "2020-05-22", 2020, "rag", "Patrick Lewis", 9000),
    ("2302.13971", "LLaMA: Open and Efficient Foundation Language Models", "2023-02-27", 2023, "foundation-models", "Hugo Touvron", 12000),
    ("2307.09288", "Llama 2: Open Foundation and Fine-Tuned Chat Models", "2023-07-18", 2023, "foundation-models", "Hugo Touvron", 11000),
]

PAPER_TEXT = """ReAct: Synergizing Reasoning and Acting
Shunyu Yao
Abstract
We explore the use of LLMs to generate both reasoning traces and task-specific actions in an interleaved manner.
1 Introduction
Reasoning and acting have been studied separately. ReAct prompts models to interleave thoughts and actions for question answering.
2 ReAct: Synergizing Reasoning and Acting
The action space is augmented with language thoughts that do not affect the environment but compose useful information.
2.1 Search Actions
The agent can call search, lookup, and finish actions against a Wikipedia API to retrieve evidence for each step.
3 Experiments
We evaluate on HotpotQA and FEVER, comparing against chain-of-thought and acting-only baselines across many settings.
References
Wei et al. Chain of thought prompting. 2022. This text must never be indexed by the corpus builder.
"""


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    seed = tmp_path / "seed"
    seed.mkdir()
    with (seed / "papers.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["paper_id", "title", "published", "year", "primary_category", "categories", "topic",
                         "author_count", "first_author", "citation_count", "influential_citation_count",
                         "reference_count", "venue", "metrics_retrieved_at", "abs_url"])
        for paper_id, title, published, year, topic, author, citations in PAPERS:
            writer.writerow([paper_id, title, published, year, "cs.CL", "cs.CL", topic, 3, author,
                             citations, "", "", "", "2026-10-25", f"https://arxiv.org/abs/{paper_id}"])
    with (seed / "paper_authors.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["paper_id", "position", "author"])
        for paper_id, *_, author, _ in PAPERS:
            writer.writerow([paper_id, 1, author])

    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "2210.03629.txt").write_text(PAPER_TEXT, encoding="utf-8")
    (corpus / "2210.03629.txt.metadata.json").write_text(
        '{"source": "2210.03629", "title": "ReAct", "uri": "https://arxiv.org/abs/2210.03629", "year": 2022}',
        encoding="utf-8",
    )
    return Settings(
        _env_file=None,
        demo_mode=True,
        sqlite_path=tmp_path / "app.db",
        seed_dir=seed,
        corpus_dir=corpus,
        chroma_persist_dir=tmp_path / "chroma_missing",
    )
