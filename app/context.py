"""Follow-up handling for client-supplied conversation history.

The server stores no conversation state. The browser sends its last few turns with each
request; this module decides whether the new question depends on them and, if so, builds
a standalone version that the supervisor and agents can work from.
"""

from __future__ import annotations

import re

from app.models import HistoryTurn


# Words and phrases that usually point back at an earlier turn.
FOLLOW_UP_CUES = re.compile(
    r"\b(it|its|it's|they|them|their|this|that|these|those|he|she|his|her|"
    r"the paper|the method|the model|the approach|the authors|above|previous|"
    r"earlier|same|also|instead|both|either|more|elaborate|expand|"
    r"what about|how about|and what|compared to that)\b",
    re.IGNORECASE,
)
SHORT_QUESTION_WORDS = 6
MAX_REWRITE_CHARS = 1_000


def is_follow_up(query: str, history: list[HistoryTurn]) -> tuple[bool, str]:
    """Cheap gate so standalone questions skip the rewrite call entirely."""
    if not history:
        return False, "no earlier turns supplied"
    match = FOLLOW_UP_CUES.search(query)
    if match:
        return True, f"refers back to an earlier turn ({match.group(0).lower()!r})"
    if len(re.findall(r"\w+", query)) <= SHORT_QUESTION_WORDS:
        return True, "short question that likely continues the conversation"
    return False, "question is self-contained"


def format_history(history: list[HistoryTurn]) -> str:
    return "\n\n".join(
        f"Turn {index}\nUser: {turn.question}\nAssistant: {turn.answer or '(no answer)'}"
        for index, turn in enumerate(history, start=1)
    )


def fallback_rewrite(query: str, history: list[HistoryTurn]) -> str:
    """Deterministic rewrite used in demo mode or when the model call fails."""
    return f"{query} (follow-up to the earlier question: {history[-1].question})"


def clean_rewrite(reply: str) -> str:
    text = reply.strip().splitlines()[0] if reply.strip() else ""
    text = re.sub(r"^(standalone question|rewritten question|question)\s*:\s*", "", text, flags=re.IGNORECASE)
    return text.strip().strip('"“”\'').strip()[:MAX_REWRITE_CHARS]
