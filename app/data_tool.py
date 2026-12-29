from __future__ import annotations

import csv
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from app.config import Settings


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS papers (
    paper_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    published TEXT NOT NULL,
    year INTEGER NOT NULL,
    primary_category TEXT,
    categories TEXT,
    topic TEXT NOT NULL,
    author_count INTEGER NOT NULL,
    first_author TEXT,
    citation_count INTEGER,
    influential_citation_count INTEGER,
    reference_count INTEGER,
    venue TEXT,
    metrics_retrieved_at TEXT,
    abs_url TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS paper_authors (
    paper_id TEXT NOT NULL REFERENCES papers(paper_id),
    position INTEGER NOT NULL,
    author TEXT NOT NULL,
    PRIMARY KEY (paper_id, position)
);
"""

# Shown to the SQL-writing model so it can only reference real columns.
SCHEMA_DESCRIPTION = """Table papers (one row per arXiv paper in the corpus):
  paper_id TEXT (arXiv id, e.g. '2005.11401'), title TEXT, published TEXT (YYYY-MM-DD),
  year INTEGER, primary_category TEXT (e.g. 'cs.CL'), categories TEXT (space-separated),
  topic TEXT (one of: rag, retrieval, agents, multi-agent, tool-use, reasoning, evaluation,
  code, alignment, foundation-models), author_count INTEGER, first_author TEXT,
  citation_count INTEGER (Semantic Scholar snapshot, may be NULL),
  influential_citation_count INTEGER (may be NULL), reference_count INTEGER (may be NULL),
  venue TEXT (may be NULL or empty), metrics_retrieved_at TEXT (snapshot date), abs_url TEXT
Table paper_authors (one row per author per paper):
  paper_id TEXT, position INTEGER (1 = first author), author TEXT"""

INTEGER_COLUMNS = {
    "year",
    "author_count",
    "citation_count",
    "influential_citation_count",
    "reference_count",
    "position",
}

STOPWORDS = {
    "a", "an", "the", "of", "for", "and", "in", "on", "to", "with", "via", "is", "are",
    "by", "from", "language", "large", "models", "model", "llm", "llms", "paper", "using",
}


# "Lewis et al.", "Lewis et al. (2020)", "Yao et al., 2023"
AUTHOR_CITATION = re.compile(r"\b([A-Z][A-Za-z'-]+) et al\.?,?\s*\(?((?:19|20)\d{2})?")

@dataclass(slots=True)
class DataQueryResult:
    sql: str
    columns: list[str]
    rows: list[tuple[object, ...]]
    summary: str


@dataclass(frozen=True, slots=True)
class PaperMatch:
    paper_id: str
    title: str
    reason: str


class DataService:
    """Read-only structured access to the arXiv paper metadata snapshot."""

    def __init__(self, settings: Settings):
        self.settings = settings

    @property
    def ready(self) -> bool:
        return self.settings.sqlite_path.exists()

    def initialize(self, seed_dir: Path | None = None, *, reset: bool = False) -> None:
        path = self.settings.sqlite_path
        path.parent.mkdir(parents=True, exist_ok=True)
        seed = seed_dir or self.settings.seed_dir
        with sqlite3.connect(path) as connection:
            if reset:
                connection.executescript(
                    "DROP TABLE IF EXISTS paper_authors; DROP TABLE IF EXISTS papers;"
                )
            connection.executescript(SCHEMA_SQL)
            existing = connection.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
            if existing == 0:
                self._load_csv(connection, seed / "papers.csv", "papers")
                self._load_csv(connection, seed / "paper_authors.csv", "paper_authors")
            connection.commit()

    @staticmethod
    def _load_csv(connection: sqlite3.Connection, path: Path, table: str) -> None:
        if not path.exists():
            return
        with path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        if not rows:
            return
        columns = list(rows[0].keys())
        values = [
            {
                column: (
                    None
                    if row[column] in ("", None)
                    else int(row[column]) if column in INTEGER_COLUMNS else row[column]
                )
                for column in columns
            }
            for row in rows
        ]
        placeholders = ", ".join(f":{column}" for column in columns)
        connection.executemany(
            f"INSERT OR REPLACE INTO {table} ({', '.join(columns)}) VALUES ({placeholders})",
            values,
        )

    def template_sql(self, query: str) -> str:
        """Deterministic fallback when model-written SQL is unavailable or rejected."""
        text = query.lower()
        if "author" in text:
            return (
                "SELECT author, COUNT(*) AS papers FROM paper_authors "
                "GROUP BY author ORDER BY papers DESC, author LIMIT 15"
            )
        if any(term in text for term in ("cited", "citation", "influential", "impact", "popular")):
            return (
                "SELECT paper_id, title, year, citation_count, influential_citation_count, "
                "metrics_retrieved_at FROM papers WHERE citation_count IS NOT NULL "
                "ORDER BY citation_count DESC LIMIT 10"
            )
        if any(term in text for term in ("per year", "by year", "each year", "trend", "timeline", "over time")):
            return (
                "SELECT year, COUNT(*) AS papers, GROUP_CONCAT(DISTINCT topic) AS topics "
                "FROM papers GROUP BY year ORDER BY year"
            )
        if any(term in text for term in ("topic", "category", "categories", "area", "breakdown")):
            return (
                "SELECT topic, COUNT(*) AS papers, MIN(year) AS earliest, MAX(year) AS latest, "
                "ROUND(AVG(citation_count), 0) AS avg_citations FROM papers "
                "GROUP BY topic ORDER BY papers DESC"
            )
        return (
            "SELECT paper_id, title, year, topic, first_author FROM papers "
            "ORDER BY published DESC LIMIT 15"
        )

    def run_query(self, sql: str) -> DataQueryResult:
        if not self.ready:
            self.initialize()
        columns, rows = self.execute_readonly(sql)
        return DataQueryResult(
            sql=sql,
            columns=columns,
            rows=rows,
            summary=f"Executed a read-only query and returned {len(rows)} row(s).",
        )

    def execute_readonly(self, sql: str) -> tuple[list[str], list[tuple[object, ...]]]:
        cleaned = sql.strip().rstrip(";").strip()
        normalized = " ".join(cleaned.lower().split())
        if not normalized.startswith(("select ", "with ")):
            raise ValueError("Only SELECT statements are allowed")
        forbidden = (
            " insert ", " update ", " delete ", " drop ", " alter ", " attach ", " detach ",
            " create ", " replace ", " pragma ", " vacuum ", ";",
        )
        padded = f" {normalized} "
        if any(token in padded for token in forbidden):
            raise ValueError("Unsafe SQL rejected")

        uri = f"file:{self.settings.sqlite_path.resolve()}?mode=ro"
        with sqlite3.connect(uri, uri=True) as connection:
            cursor = connection.execute(cleaned)
            rows = cursor.fetchmany(100)
            columns = [description[0] for description in cursor.description or []]
        return columns, rows

    def resolve_paper(self, query: str) -> PaperMatch | None:
        """Identify the specific paper a request names, by arXiv id, short name, or title overlap."""
        if not self.ready:
            self.initialize()
        _, papers = self.execute_readonly("SELECT paper_id, title FROM papers")
        lowered = query.lower()

        for paper_id, title in papers:
            if re.search(rf"\b{re.escape(str(paper_id))}\b", query):
                return PaperMatch(str(paper_id), str(title), "arXiv id named in the request")

        # Longest short names first so "Llama 2" wins over "LLaMA" when both could match.
        named = sorted(
            ((paper_id, title, str(title).split(":", 1)[0].strip()) for paper_id, title in papers if ":" in str(title)),
            key=lambda item: len(item[2]),
            reverse=True,
        )
        for paper_id, title, short_name in named:
            if len(short_name) <= 30 and re.search(
                rf"(?<![\w-]){re.escape(short_name.lower())}(?![\w-])", lowered
            ):
                return PaperMatch(str(paper_id), str(title), f"short name '{short_name}' named in the request")

        query_terms = set(re.findall(r"[a-z0-9-]+", lowered)) - STOPWORDS
        best: tuple[float, str, str] | None = None
        for paper_id, title in papers:
            title_terms = set(re.findall(r"[a-z0-9-]+", str(title).lower())) - STOPWORDS
            if len(title_terms) < 2:
                continue
            overlap = len(query_terms & title_terms) / len(title_terms)
            if overlap >= 0.6 and (best is None or overlap > best[0]):
                best = (overlap, str(paper_id), str(title))
        if best:
            return PaperMatch(best[1], best[2], f"{best[0]:.0%} of title terms appear in the request")
        return self._resolve_by_author(query, query_terms)

    def _resolve_by_author(self, query: str, query_terms: set[str]) -> PaperMatch | None:
        """Match "Lewis et al." (optionally with a year) to the paper with that first author."""
        cited = AUTHOR_CITATION.search(query)
        if not cited:
            return None
        surname, year = cited.group(1).lower(), cited.group(2)
        _, papers = self.execute_readonly("SELECT paper_id, title, first_author, year FROM papers")
        candidates = [
            (str(paper_id), str(title), int(paper_year or 0))
            for paper_id, title, first_author, paper_year in papers
            if str(first_author).split() and str(first_author).split()[-1].lower() == surname
        ]
        if year:
            candidates = [candidate for candidate in candidates if candidate[2] == int(year)]
        if len(candidates) > 1:
            # Several papers share the surname: keep the one whose title shares the most terms.
            scored = sorted(
                ((len(query_terms & set(re.findall(r"[a-z0-9-]+", title.lower()))), paper_id, title, paper_year)
                 for paper_id, title, paper_year in candidates),
                reverse=True,
            )
            if scored[0][0] == 0 or scored[0][0] == scored[1][0]:
                return None
            candidates = [scored[0][1:]]
        if len(candidates) != 1:
            return None
        paper_id, title, _ = candidates[0]
        label = f"{cited.group(1)} et al." + (f" ({year})" if year else "")
        return PaperMatch(paper_id, title, f"first author cited as '{label}' in the request")


def format_table(result: DataQueryResult) -> str:
    header = " | ".join(result.columns)
    separator = " | ".join("---" for _ in result.columns)
    body = "\n".join(" | ".join(str(value) for value in row) for row in result.rows)
    return f"SQL: `{result.sql}`\n\n{header}\n{separator}\n{body}"


def extract_sql(text: str) -> str:
    """Pull a single SQL statement out of a model reply that may include fences or prose."""
    fenced = re.search(r"```(?:sql)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    candidate = fenced.group(1) if fenced else text
    match = re.search(r"\b(select|with)\b.*", candidate, flags=re.DOTALL | re.IGNORECASE)
    if not match:
        raise ValueError("Model reply contained no SELECT statement")
    return match.group(0).strip().split(";")[0].strip()
