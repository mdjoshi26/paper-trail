from __future__ import annotations

import argparse
import csv
import json
import re
import time
import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path

import httpx
from pypdf import PdfReader


ARXIV_API = "https://export.arxiv.org/api/query"
ARXIV_PDF = "https://arxiv.org/pdf/{paper_id}"
SEMANTIC_SCHOLAR_BATCH = "https://api.semanticscholar.org/graph/v1/paper/batch"
ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV_NS = "{http://arxiv.org/schemas/atom}"

PAPER_COLUMNS = [
    "paper_id",
    "title",
    "published",
    "year",
    "primary_category",
    "categories",
    "topic",
    "author_count",
    "first_author",
    "citation_count",
    "influential_citation_count",
    "reference_count",
    "venue",
    "metrics_retrieved_at",
    "abs_url",
]


def _clean(text: str | None) -> str:
    return " ".join((text or "").split())


def fetch_arxiv_metadata(client: httpx.Client, paper_ids: list[str]) -> dict[str, dict]:
    """Query the arXiv Atom API for titles, authors, dates, and categories."""
    response = client.get(
        ARXIV_API,
        params={"id_list": ",".join(paper_ids), "max_results": len(paper_ids)},
    )
    response.raise_for_status()
    root = ET.fromstring(response.text)
    metadata: dict[str, dict] = {}
    for entry in root.findall(f"{ATOM}entry"):
        entry_id = _clean(entry.findtext(f"{ATOM}id"))
        match = re.search(r"abs/(.+?)(v\d+)?$", entry_id)
        if not match:
            continue
        paper_id = match.group(1)
        published = _clean(entry.findtext(f"{ATOM}published"))[:10]
        authors = [_clean(author.findtext(f"{ATOM}name")) for author in entry.findall(f"{ATOM}author")]
        primary = entry.find(f"{ARXIV_NS}primary_category")
        metadata[paper_id] = {
            "paper_id": paper_id,
            "title": _clean(entry.findtext(f"{ATOM}title")),
            "abstract": _clean(entry.findtext(f"{ATOM}summary")),
            "published": published,
            "year": int(published[:4]),
            "authors": authors,
            "primary_category": primary.get("term") if primary is not None else "",
            "categories": " ".join(
                category.get("term", "") for category in entry.findall(f"{ATOM}category")
            ),
            "abs_url": f"https://arxiv.org/abs/{paper_id}",
        }
    return metadata


def fetch_citation_metrics(client: httpx.Client, paper_ids: list[str]) -> dict[str, dict]:
    """Optional Semantic Scholar snapshot; an unavailable API leaves the metric columns empty."""
    for attempt in range(4):
        response = client.post(
            SEMANTIC_SCHOLAR_BATCH,
            params={"fields": "citationCount,influentialCitationCount,referenceCount,venue"},
            json={"ids": [f"ARXIV:{paper_id}" for paper_id in paper_ids]},
        )
        if response.status_code == 429:
            time.sleep(5 * (attempt + 1))
            continue
        response.raise_for_status()
        metrics: dict[str, dict] = {}
        for paper_id, item in zip(paper_ids, response.json()):
            if item:
                metrics[paper_id] = item
        return metrics
    print("Semantic Scholar rate-limited every attempt; citation columns left empty.")
    return {}


def download_text(client: httpx.Client, paper_id: str, pdf_dir: Path, delay: float) -> str:
    pdf_path = pdf_dir / f"{paper_id}.pdf"
    if not pdf_path.exists():
        time.sleep(delay)  # arXiv asks automated clients to pace requests.
        response = client.get(ARXIV_PDF.format(paper_id=paper_id))
        response.raise_for_status()
        if not response.content.startswith(b"%PDF"):
            raise RuntimeError(f"{paper_id} did not return a PDF")
        pdf_path.write_bytes(response.content)
    reader = PdfReader(pdf_path)
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def write_seed(papers: list[dict], metrics: dict[str, dict], seed_dir: Path) -> None:
    seed_dir.mkdir(parents=True, exist_ok=True)
    retrieved_at = date.today().isoformat() if metrics else ""
    with (seed_dir / "papers.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=PAPER_COLUMNS)
        writer.writeheader()
        for paper in papers:
            metric = metrics.get(paper["paper_id"], {})
            writer.writerow(
                {
                    "paper_id": paper["paper_id"],
                    "title": paper["title"],
                    "published": paper["published"],
                    "year": paper["year"],
                    "primary_category": paper["primary_category"],
                    "categories": paper["categories"],
                    "topic": paper["topic"],
                    "author_count": len(paper["authors"]),
                    "first_author": paper["authors"][0] if paper["authors"] else "",
                    "citation_count": metric.get("citationCount", ""),
                    "influential_citation_count": metric.get("influentialCitationCount", ""),
                    "reference_count": metric.get("referenceCount", ""),
                    "venue": metric.get("venue") or "",
                    "metrics_retrieved_at": retrieved_at if metric else "",
                    "abs_url": paper["abs_url"],
                }
            )
    with (seed_dir / "paper_authors.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["paper_id", "position", "author"])
        for paper in papers:
            for position, author in enumerate(paper["authors"], start=1):
                writer.writerow([paper["paper_id"], position, author])


def fetch(
    manifest: Path,
    output_dir: Path,
    pdf_dir: Path,
    seed_dir: Path,
    *,
    delay: float,
    skip_metrics: bool,
) -> None:
    sources = json.loads(manifest.read_text(encoding="utf-8"))
    topics = {source["id"]: source["topic"] for source in sources}
    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_dir.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "PaperTrail/1.0 (research corpus builder)"}
    with httpx.Client(headers=headers, follow_redirects=True, timeout=90.0) as client:
        metadata = fetch_arxiv_metadata(client, list(topics))
        missing = sorted(set(topics) - set(metadata))
        if missing:
            print(f"arXiv returned no metadata for: {', '.join(missing)} (skipped)")

        papers: list[dict] = []
        for paper_id, topic in topics.items():
            if paper_id not in metadata:
                continue
            paper = {**metadata[paper_id], "topic": topic}
            try:
                text = download_text(client, paper_id, pdf_dir, delay)
            except Exception as exc:
                print(f"Skipped {paper_id}: {exc}")
                continue
            if len(text) < 2_000:
                print(f"Skipped {paper_id}: extracted only {len(text)} characters")
                continue
            destination = output_dir / f"{paper_id}.txt"
            destination.write_text(text, encoding="utf-8")
            destination.with_suffix(".txt.metadata.json").write_text(
                json.dumps(
                    {
                        "source": paper_id,
                        "title": paper["title"],
                        "uri": paper["abs_url"],
                        "year": paper["year"],
                        "first_author": paper["authors"][0] if paper["authors"] else "",
                        "topic": topic,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            papers.append(paper)
            print(f"Fetched {paper_id} ({paper['year']}): {paper['title'][:70]} — {len(text):,} chars")

        metrics = {} if skip_metrics else fetch_citation_metrics(client, [paper["paper_id"] for paper in papers])

    write_seed(papers, metrics, seed_dir)
    print(
        f"Complete: {len(papers)}/{len(topics)} papers, "
        f"{len(metrics)} with citation metrics; seed CSVs written to {seed_dir}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download the arXiv paper corpus and metadata snapshot.")
    parser.add_argument("--manifest", type=Path, default=Path("data/corpus_sources.json"))
    parser.add_argument("--output", type=Path, default=Path("data/corpus_downloads"))
    parser.add_argument("--pdf-dir", type=Path, default=Path("data/corpus_pdfs"))
    parser.add_argument("--seed-dir", type=Path, default=Path("data/seed"))
    parser.add_argument("--delay", type=float, default=3.0, help="Seconds between arXiv PDF downloads")
    parser.add_argument("--skip-metrics", action="store_true", help="Do not call Semantic Scholar")
    args = parser.parse_args()
    fetch(
        args.manifest,
        args.output,
        args.pdf_dir,
        args.seed_dir,
        delay=args.delay,
        skip_metrics=args.skip_metrics,
    )
