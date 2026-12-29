import asyncio

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.context import clean_rewrite, is_follow_up
from app.main import create_app
from app.models import ChatRequest, HistoryTurn
from tests.test_graph import build_graph


REACT_TURN = HistoryTurn(
    question="Summarize the ReAct paper",
    answer="ReAct interleaves reasoning traces with actions [2210.03629#c001].",
)


def test_no_history_leaves_question_untouched(settings) -> None:
    state = asyncio.run(build_graph(settings).invoke("What are its limitations?", "test"))
    assert state["query"] == state["original_query"] == "What are its limitations?"
    assert not any(trace.kind == "context_rewrite" for trace in state["traces"])


def test_follow_up_is_rewritten_from_history(settings) -> None:
    state = asyncio.run(
        build_graph(settings).invoke("What are its limitations?", "test", [REACT_TURN])
    )
    assert state["original_query"] == "What are its limitations?"
    assert "ReAct" in state["query"]
    rewrite = next(trace for trace in state["traces"] if trace.kind == "context_rewrite")
    assert rewrite.details["rewritten"] is True
    assert rewrite.details["standalone"] == state["query"]
    assert "Question as asked" in state["final_prompt"]


def test_follow_up_reaches_the_right_paper(settings) -> None:
    state = asyncio.run(
        build_graph(settings).invoke("Give me a summary of it", "test", [REACT_TURN])
    )
    resolution = next(trace for trace in state["traces"] if trace.kind == "paper_resolution")
    assert resolution.details["paper_id"] == "2210.03629"


def test_standalone_question_ignores_history(settings) -> None:
    question = "How does retrieval-augmented generation combine a retriever with a generator model?"
    state = asyncio.run(build_graph(settings).invoke(question, "test", [REACT_TURN]))
    assert state["query"] == question
    rewrite = next(trace for trace in state["traces"] if trace.kind == "context_rewrite")
    assert rewrite.details["rewritten"] is False


def test_follow_up_gate() -> None:
    assert is_follow_up("What about its benchmarks?", [REACT_TURN])[0]
    assert is_follow_up("And Self-RAG?", [REACT_TURN])[0]
    assert not is_follow_up("What about its benchmarks?", [])[0]
    assert not is_follow_up(
        "Which retrieval benchmarks does the Self-RAG paper report results on?", [REACT_TURN]
    )[0]


def test_clean_rewrite_strips_preamble() -> None:
    assert clean_rewrite('Standalone question: "What are the limitations of ReAct?"\nextra') == (
        "What are the limitations of ReAct?"
    )


def test_request_caps_history_length() -> None:
    with pytest.raises(ValidationError):
        ChatRequest(query="q", history=[{"question": "q", "answer": "a"}] * 7)


def test_chat_endpoint_accepts_history(settings) -> None:
    with TestClient(create_app(settings)) as client:
        response = client.post(
            "/api/chat",
            json={
                "query": "What are its limitations?",
                "history": [{"question": REACT_TURN.question, "answer": REACT_TURN.answer}],
            },
        )
    assert response.status_code == 200
    assert "event: trace" in response.text and "context_rewrite" in response.text
    assert '"standalone_query"' in response.text
