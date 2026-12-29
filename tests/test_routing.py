from app.config import Settings
from app.routing import ProviderRouter


def router() -> ProviderRouter:
    return ProviderRouter(Settings(_env_file=None, demo_mode=True))


def test_simple_lookup_uses_nvidia() -> None:
    decision = router().choose("What is dense retrieval?", "research")
    assert decision.provider == "nvidia"
    assert "Cost route" in decision.reason


def test_summary_agent_always_uses_openai() -> None:
    decision = router().choose("Give a short summary", "summary")
    assert decision.provider == "openai"
    assert "long context" in decision.reason


def test_code_work_uses_openai() -> None:
    decision = router().choose("Debug this Python function", "code")
    assert decision.provider == "openai"
    assert "Capability route" in decision.reason


def test_router_exercises_multiple_providers() -> None:
    providers = {
        router().choose("What is dense retrieval?", "research").provider,
        router().choose("Design and debug a complex architecture", "code").provider,
    }
    assert providers == {"openai", "nvidia"}


def test_agent_plan_can_fan_out() -> None:
    agents, reason = router().plan_agents(
        "How many papers per year are in the corpus, and summarize the latest research on RAG"
    )
    assert {"research", "data", "summary"}.issubset(set(agents))
    assert "'how many'" in reason


def test_open_question_defaults_to_research() -> None:
    agents, _ = router().plan_agents("Hallucination in retrieval pipelines")
    assert agents == ["research"]


def test_current_info_detection() -> None:
    assert router().needs_current_info("What is the state of the art on SWE-bench?")
    assert not router().needs_current_info("How does DPR train its encoders?")

