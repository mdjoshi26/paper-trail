# ruff: noqa: E402  (the Python version check must run before chromadb is imported)
from __future__ import annotations

from scripts._python_version import require_chromadb_compatible_python

require_chromadb_compatible_python()

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import chromadb
import tiktoken
from openai import OpenAI

from app.chunking import chunk_paper
from app.config import get_settings


MIN_PAPERS = 30


@dataclass(slots=True)
class Paper:
    paper_id: str
    metadata: dict
    text: str


def load_papers(corpus_dir: Path) -> list[Paper]:
    papers: list[Paper] = []
    for path in sorted(corpus_dir.glob("*.txt")):
        metadata_path = path.with_suffix(path.suffix + ".metadata.json")
        if not metadata_path.exists():
            print(f"Skipping {path.name}: no metadata file (run scripts.fetch_corpus first)")
            continue
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        text = path.read_text(encoding="utf-8", errors="ignore")
        if text.strip():
            papers.append(Paper(paper_id=str(metadata["source"]), metadata=metadata, text=text))
    return papers


def ingest(corpus_dir: Path, *, reset: bool = False) -> None:
    settings = get_settings()
    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is required to produce corpus embeddings")
    papers = load_papers(corpus_dir)
    if len(papers) < MIN_PAPERS:
        raise RuntimeError(
            f"Corpus has only {len(papers)} papers. Run `python -m scripts.fetch_corpus` first; "
            "retrieval needs a real multi-paper corpus."
        )

    settings.chroma_persist_dir.mkdir(parents=True, exist_ok=True)
    chroma = chromadb.PersistentClient(path=str(settings.chroma_persist_dir))
    if reset:
        try:
            chroma.delete_collection(settings.chroma_collection)
        except Exception:
            pass
    collection = chroma.get_or_create_collection(
        settings.chroma_collection,
        metadata={"hnsw:space": "cosine"},
    )
    openai = OpenAI(api_key=settings.openai_api_key)

    records: list[tuple[str, str, dict[str, str | int]]] = []
    section_types: Counter[str] = Counter()
    for paper in papers:
        for chunk in chunk_paper(paper.paper_id, paper.text):
            section_types[chunk.section_type] += 1
            records.append(
                (
                    chunk.chunk_id,
                    chunk.text,
                    {
                        "source": paper.paper_id,
                        "title": str(paper.metadata.get("title", paper.paper_id)),
                        "uri": str(paper.metadata.get("uri", "")),
                        "year": int(paper.metadata.get("year") or 0),
                        "first_author": str(paper.metadata.get("first_author", "")),
                        "topic": str(paper.metadata.get("topic", "")),
                        "section": chunk.section,
                        "section_type": chunk.section_type,
                        "chunk_index": chunk.chunk_index,
                    },
                )
            )

    batch_size = 64
    encoding = tiktoken.get_encoding("o200k_base")
    approximate_tokens = sum(len(encoding.encode(record[1])) for record in records)
    for offset in range(0, len(records), batch_size):
        batch = records[offset : offset + batch_size]
        texts = [record[1] for record in batch]
        response = openai.embeddings.create(model=settings.openai_embedding_model, input=texts)
        collection.upsert(
            ids=[record[0] for record in batch],
            documents=texts,
            metadatas=[record[2] for record in batch],
            embeddings=[item.embedding for item in response.data],
        )
        print(f"Indexed {min(offset + batch_size, len(records))}/{len(records)} chunks")
    estimated_embedding_cost = (
        approximate_tokens / 1_000_000 * settings.openai_embedding_input_usd_per_m
    )
    print(
        f"Complete: {len(papers)} papers, {len(records)} chunks, "
        f"~{approximate_tokens:,} embedding tokens, "
        f"configured embedding estimate ${estimated_embedding_cost:.6f}"
    )
    print("Chunks per section type: " + ", ".join(f"{k}={v}" for k, v in section_types.most_common()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chunk, embed, and persist the paper corpus in Chroma.")
    parser.add_argument("--corpus-dir", type=Path, default=None)
    parser.add_argument("--reset", action="store_true")
    args = parser.parse_args()
    ingest(args.corpus_dir or get_settings().corpus_dir, reset=args.reset)
