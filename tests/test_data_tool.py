import pytest

from app.data_tool import DataService, extract_sql


def service(settings) -> DataService:
    data = DataService(settings)
    data.initialize()
    return data


def test_seed_loads_papers_and_authors(settings) -> None:
    data = service(settings)
    _, rows = data.execute_readonly("SELECT COUNT(*) FROM papers")
    assert rows[0][0] == 4
    _, rows = data.execute_readonly("SELECT author FROM paper_authors WHERE paper_id = '2210.03629'")
    assert rows == [("Shunyu Yao",)]


def test_citation_template_orders_by_count(settings) -> None:
    data = service(settings)
    result = data.run_query(data.template_sql("Which papers are the most cited?"))
    assert "citation_count DESC" in result.sql
    assert result.rows[0][0] == "2302.13971"


def test_trailing_semicolon_is_allowed(settings) -> None:
    columns, rows = service(settings).execute_readonly("SELECT year FROM papers ORDER BY year LIMIT 1;")
    assert columns == ["year"] and rows == [(2020,)]


@pytest.mark.parametrize(
    "sql",
    ["DELETE FROM papers", "DROP TABLE papers", "SELECT 1; DELETE FROM papers", "PRAGMA table_info(papers)"],
)
def test_rejects_unsafe_sql(settings, sql: str) -> None:
    with pytest.raises(ValueError):
        service(settings).execute_readonly(sql)


def test_extract_sql_from_fenced_reply() -> None:
    reply = "Here you go:\n```sql\nSELECT title FROM papers WHERE year = 2023;\n```"
    assert extract_sql(reply) == "SELECT title FROM papers WHERE year = 2023"


@pytest.mark.parametrize(
    ("query", "paper_id"),
    [
        ("Summarize 2005.11401 for me", "2005.11401"),
        ("Give me the key contributions of ReAct", "2210.03629"),
        ("Summarize the Llama 2 paper", "2307.09288"),
        ("overview of retrieval-augmented generation for knowledge-intensive nlp tasks", "2005.11401"),
    ],
)
def test_resolve_paper(settings, query: str, paper_id: str) -> None:
    match = service(settings).resolve_paper(query)
    assert match is not None and match.paper_id == paper_id


def test_resolve_paper_returns_none_for_topic_question(settings) -> None:
    assert service(settings).resolve_paper("What are common failure modes of agents?") is None


def test_resolve_paper_by_first_author(settings) -> None:
    service = DataService(settings)
    service.initialize()
    match = service.resolve_paper("What are the two RAG formulations compared by Lewis et al.?")
    assert match and match.paper_id == "2005.11401"
    # Two papers share the surname Touvron; a year picks one, otherwise title terms decide.
    assert service.resolve_paper("What did Touvron et al. (2022) release?") is None
    assert service.resolve_paper("What chat fine-tuning did Touvron et al. describe?").paper_id == "2307.09288"
