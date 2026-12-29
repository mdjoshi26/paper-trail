from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, replace
from functools import cached_property

from openai import AsyncOpenAI

from app.chunking import chunk_paper
from app.config import Settings
from app.models import Citation


# Sections that best represent a paper when its full text does not fit the summary budget.
SUMMARY_SECTION_PRIORITY = (
    "abstract",
    "introduction",
    "method",
    "experiments",
    "analysis",
    "conclusion",
)


@dataclass(slots=True)
class RetrievedChunk:
    chunk_id: str
    text: str
    source: str
    title: str
    uri: str | None
    score: float
    section: str | None = None
    section_type: str | None = None
    year: int | None = None
    chunk_index: int = 0

    def citation(self) -> Citation:
        title = f"{self.title} ({self.year})" if self.year else self.title
        return Citation(
            source_id=self.source,
            title=title,
            uri=self.uri,
            chunk_id=self.chunk_id,
            excerpt=self.text[:280],
            context=self.text,
        )


def _chunk_from_metadata(
    chunk_id: str, text: str, metadata: dict | None, score: float
) -> RetrievedChunk:
    metadata = metadata or {}
    year = metadata.get("year")
    return RetrievedChunk(
        chunk_id=str(chunk_id),
        text=str(text),
        source=str(metadata.get("source", "unknown")),
        title=str(metadata.get("title", metadata.get("source", "Unknown paper"))),
        uri=str(metadata["uri"]) if metadata.get("uri") else None,
        score=score,
        section=str(metadata["section"]) if metadata.get("section") else None,
        section_type=str(metadata["section_type"]) if metadata.get("section_type") else None,
        year=int(year) if year else None,
        chunk_index=int(metadata.get("chunk_index", 0)),
    )


class RAGService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._embedding_client = (
            AsyncOpenAI(api_key=settings.openai_api_key)
            if settings.openai_api_key
            else None
        )

    @property
    def ready(self) -> bool:
        directory = self.settings.chroma_persist_dir
        return directory.exists() and any(directory.iterdir())

    @property
    def uses_vector_store(self) -> bool:
        return self.ready and self._embedding_client is not None

    async def retrieve(
        self, query: str, k: int | None = None, where: dict | None = None
    ) -> list[RetrievedChunk]:
        limit = k or self.settings.rag_top_k
        if self.uses_vector_store:
            return await self._retrieve_chroma(query, limit, where)
        return self._retrieve_local_demo(query, limit, where)

    async def paper_chunks(self, paper_id: str, limit: int | None = None) -> list[RetrievedChunk]:
        """Fetch one paper's chunks in reading order, trimmed to the summary budget."""
        budget = limit or self.settings.summary_max_chunks
        if self.uses_vector_store:
            collection = self._collection()
            result = collection.get(
                where={"source": paper_id},
                include=["documents", "metadatas"],
            )
            chunks = [
                _chunk_from_metadata(chunk_id, text, metadata, 1.0)
                for chunk_id, text, metadata in zip(
                    result.get("ids") or [],
                    result.get("documents") or [],
                    result.get("metadatas") or [],
                )
            ]
        else:
            chunks = [chunk for chunk in self._demo_chunks if chunk.source == paper_id]
        chunks.sort(key=lambda chunk: chunk.chunk_index)
        return select_summary_chunks(chunks, budget)

    async def paper_abstract(self, paper_id: str, limit: int = 2) -> list[RetrievedChunk]:
        """A paper's abstract chunks in reading order (the first ones, not the most similar)."""
        where = {"$and": [{"source": paper_id}, {"section_type": "abstract"}]}
        if self.uses_vector_store:
            result = self._collection().get(where=where, include=["documents", "metadatas"])
            chunks = [
                _chunk_from_metadata(chunk_id, text, metadata, 1.0)
                for chunk_id, text, metadata in zip(
                    result.get("ids") or [],
                    result.get("documents") or [],
                    result.get("metadatas") or [],
                )
            ]
        else:
            chunks = [chunk for chunk in self._demo_chunks if _matches_where(chunk, where)]
        chunks.sort(key=lambda chunk: chunk.chunk_index)
        return chunks[:limit]

    def _collection(self):
        import chromadb

        client = chromadb.PersistentClient(path=str(self.settings.chroma_persist_dir))
        return client.get_collection(self.settings.chroma_collection)

    async def _retrieve_chroma(self, query: str, k: int, where: dict | None) -> list[RetrievedChunk]:
        assert self._embedding_client is not None
        embedding = await self._embedding_client.embeddings.create(
            model=self.settings.openai_embedding_model,
            input=query,
        )
        result = self._collection().query(
            query_embeddings=[embedding.data[0].embedding],
            n_results=k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        ids = (result.get("ids") or [[]])[0]
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        return [
            _chunk_from_metadata(chunk_id, text, metadata, max(0.0, 1.0 - float(distance or 0.0)))
            for chunk_id, text, metadata, distance in zip(ids, documents, metadatas, distances)
        ]

    @cached_property
    def _demo_chunks(self) -> list[RetrievedChunk]:
        """Chunk the downloaded paper text in memory for the credential-free demo path."""
        corpus = self.settings.corpus_dir
        if not corpus.exists():
            return []
        chunks: list[RetrievedChunk] = []
        for path in sorted(corpus.glob("*.txt")):
            metadata_path = path.with_suffix(path.suffix + ".metadata.json")
            metadata = (
                json.loads(metadata_path.read_text(encoding="utf-8"))
                if metadata_path.exists()
                else {}
            )
            paper_id = str(metadata.get("source", path.stem))
            text = path.read_text(encoding="utf-8", errors="ignore")
            for record in chunk_paper(paper_id, text):
                chunks.append(
                    _chunk_from_metadata(
                        record.chunk_id,
                        record.text,
                        {
                            **metadata,
                            "source": paper_id,
                            "section": record.section,
                            "section_type": record.section_type,
                            "chunk_index": record.chunk_index,
                        },
                        0.0,
                    )
                )
        return chunks

    def _retrieve_local_demo(self, query: str, k: int, where: dict | None) -> list[RetrievedChunk]:
        """Lexical fallback for UI/testing only; production retrieval is Chroma vector search."""
        query_terms = set(re.findall(r"[a-z0-9]+", query.lower()))
        scored: list[tuple[float, RetrievedChunk]] = []
        for chunk in self._demo_chunks:
            if not _matches_where(chunk, where):
                continue
            terms = set(re.findall(r"[a-z0-9]+", chunk.text.lower()))
            score = len(query_terms & terms) / math.sqrt(max(1, len(query_terms)))
            scored.append((score, chunk))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [replace(chunk, score=score) for score, chunk in scored[:k]]


def _matches_where(chunk: RetrievedChunk, where: dict | None) -> bool:
    if not where:
        return True
    if "$and" in where:
        return all(_matches_where(chunk, clause) for clause in where["$and"])
    for key, condition in where.items():
        value = getattr(chunk, key, None)
        if isinstance(condition, dict) and "$in" in condition:
            if value not in condition["$in"]:
                return False
        elif value != condition:
            return False
    return True


def select_summary_chunks(chunks: list[RetrievedChunk], budget: int) -> list[RetrievedChunk]:
    """Keep a paper's reading order while covering each major section within the budget."""
    if len(chunks) <= budget:
        return chunks
    by_type: dict[str, list[RetrievedChunk]] = {}
    for chunk in chunks:
        by_type.setdefault(chunk.section_type or "body", []).append(chunk)
    present = [section for section in SUMMARY_SECTION_PRIORITY if section in by_type]
    per_section = max(1, budget // max(1, len(present)))
    selected: list[RetrievedChunk] = []
    for section in present:
        selected.extend(by_type[section][:per_section])
    if len(selected) < budget:
        chosen = {chunk.chunk_id for chunk in selected}
        selected.extend(chunk for chunk in chunks if chunk.chunk_id not in chosen)
    selected = selected[:budget]
    selected.sort(key=lambda chunk: chunk.chunk_index)
    return selected


def dominant_paper(chunks: list[RetrievedChunk], minimum: int = 3) -> str | None:
    """Return the paper that most retrieved chunks agree on, if the agreement is strong."""
    if not chunks:
        return None
    paper, count = Counter(chunk.source for chunk in chunks).most_common(1)[0]
    return paper if count >= minimum else None


def format_retrieved_context(chunks: list[RetrievedChunk]) -> str:
    if not chunks:
        return "No paper chunks were available. Do not invent claims about the corpus."
    sections = []
    for chunk in chunks:
        paper = f"{chunk.title} ({chunk.year})" if chunk.year else chunk.title
        sections.append(
            f"[chunk={chunk.chunk_id}; paper=\"{paper}\"; section={chunk.section or 'unknown'}; "
            f"score={chunk.score:.3f}]\n{chunk.text}"
        )
    return "\n\n".join(sections)
