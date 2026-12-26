import os
from types import SimpleNamespace

import pytest

os.environ.setdefault("GEMINI_API_KEY", "test-api-key")

from app.agents import graph
from app.config import Settings


def _settings(mode="multi_agent", retries=3):
    return SimpleNamespace(
        GEMINI_MODEL="gemini-primary",
        GEMINI_FALLBACK_MODEL="gemini-fallback",
        LLM_MAX_RETRIES=retries,
        REVIEW_MODE=mode,
    )


def test_model_defaults_and_retry_range():
    settings = Settings(_env_file=None, GEMINI_API_KEY="test-api-key")

    assert settings.GEMINI_MODEL == "gemini-3.5-flash-lite"
    assert settings.GEMINI_FALLBACK_MODEL == "gemini-3.5-flash"
    assert settings.LLM_MAX_RETRIES == 3
    assert settings.REVIEW_MODE == "multi_agent"
    assert settings.RAG_RETRIEVAL_MODE == "bm25"
    assert settings.RAG_EMBEDDING_MODEL == "gemini-embedding-001"
    with pytest.raises(ValueError):
        Settings(_env_file=None, GEMINI_API_KEY="test-api-key", LLM_MAX_RETRIES=7)


@pytest.mark.asyncio
async def test_retry_uses_exponential_backoff_then_recovers(monkeypatch):
    settings = _settings(retries=3)
    monkeypatch.setattr(graph, "get_settings", lambda: settings)
    delays = []

    async def record_sleep(delay):
        delays.append(delay)

    monkeypatch.setattr(graph.asyncio, "sleep", record_sleep)
    monkeypatch.setattr(graph.random, "uniform", lambda _start, _end: 0)

    class FakeLLM:
        def __init__(self):
            self.calls = 0

        async def ainvoke(self, _messages):
            self.calls += 1
            if self.calls < 3:
                raise RuntimeError("503 UNAVAILABLE")
            return SimpleNamespace(content="  Recovered review  ")

    llm = FakeLLM()
    monkeypatch.setattr(graph, "_get_llm", lambda _model: llm)

    result = await graph._invoke_with_retry_and_fallback("system", "user")

    assert result == "Recovered review"
    assert delays == [1.5, 3.0]


@pytest.mark.asyncio
async def test_primary_exhaustion_uses_fallback_model(monkeypatch):
    settings = _settings(retries=2)
    monkeypatch.setattr(graph, "get_settings", lambda: settings)

    async def no_wait(_delay):
        return None

    monkeypatch.setattr(graph.asyncio, "sleep", no_wait)
    models = []

    class FakeLLM:
        def __init__(self, model):
            self.model = model

        async def ainvoke(self, _messages):
            if self.model == settings.GEMINI_MODEL:
                raise RuntimeError("429 RESOURCE_EXHAUSTED")
            return SimpleNamespace(content="Fallback review")

    def create_llm(model):
        models.append(model)
        return FakeLLM(model)

    monkeypatch.setattr(graph, "_get_llm", create_llm)

    result = await graph._invoke_with_retry_and_fallback("system", "user")

    assert result == "Fallback review"
    assert models == [
        "gemini-primary",
        "gemini-primary",
        "gemini-fallback",
    ]


@pytest.mark.asyncio
async def test_model_not_found_fails_over_without_retries(monkeypatch):
    settings = _settings(retries=3)
    monkeypatch.setattr(graph, "get_settings", lambda: settings)
    calls = []

    class FakeLLM:
        def __init__(self, model):
            self.model = model

        async def ainvoke(self, _messages):
            calls.append(self.model)
            if self.model == settings.GEMINI_MODEL:
                raise RuntimeError("404 NOT_FOUND: model unavailable")
            return SimpleNamespace(content="Fallback model review")

    monkeypatch.setattr(graph, "_get_llm", FakeLLM)

    result = await graph._invoke_with_retry_and_fallback("system", "user")

    assert result == "Fallback model review"
    assert calls == ["gemini-primary", "gemini-fallback"]


@pytest.mark.asyncio
async def test_final_failure_returns_clean_markdown_warning(monkeypatch):
    settings = _settings(retries=1)
    monkeypatch.setattr(graph, "get_settings", lambda: settings)

    class FailedLLM:
        async def ainvoke(self, _messages):
            raise ValueError("{'error': {'message': 'provider payload'}}")

    monkeypatch.setattr(graph, "_get_llm", lambda _model: FailedLLM())

    result = await graph._invoke_with_retry_and_fallback("system", "user")

    assert result.startswith("**AI review unavailable.**")
    assert "provider payload" not in result
    assert "gemini-fallback" in result


@pytest.mark.asyncio
async def test_structured_helper_returns_validated_review(monkeypatch):
    settings = _settings()
    monkeypatch.setattr(graph, "get_settings", lambda: settings)

    class StructuredChain:
        async def ainvoke(self, _messages):
            return {
                "bug_review": "Bug review",
                "security_review": "Security review",
                "refactoring_review": "Refactoring review",
            }

    class FakeLLM:
        def with_structured_output(self, schema):
            assert schema is graph.StructuredPRReview
            return StructuredChain()

    monkeypatch.setattr(graph, "_get_llm", lambda _model: FakeLLM())

    result = await graph._invoke_with_retry_and_fallback(
        "system",
        "user",
        structured_output=True,
    )

    assert result == graph.StructuredPRReview(
        bug_review="Bug review",
        security_review="Security review",
        refactoring_review="Refactoring review",
    )


def test_list_response_content_is_normalized():
    assert (
        graph._normalize_response_content(
            [" first ", {"type": "text", "text": "second"}, {"type": "image", "data": "ignored"}]
        )
        == "first\nsecond"
    )


def _initial_state():
    return {
        "repo_name": "owner/repository",
        "pr_number": 12,
        "pr_title": "Add feature",
        "pr_author": "contributor",
        "diff_text": "diff --git a/file.py b/file.py",
        "bug_review": None,
        "security_review": None,
        "refactoring_review": None,
        "final_summary": None,
        "error": None,
    }


@pytest.mark.asyncio
async def test_multi_agent_graph_populates_markdown_summary(monkeypatch):
    monkeypatch.setattr(graph, "get_settings", lambda: _settings("multi_agent"))
    calls = []

    async def fake_invoke(system_prompt, _user_prompt, *, structured_output=False):
        assert not structured_output
        calls.append(system_prompt)
        return f"Review {len(calls)}"

    monkeypatch.setattr(graph, "_invoke_with_retry_and_fallback", fake_invoke)
    result = await graph.build_review_graph("multi_agent").ainvoke(_initial_state())

    assert len(calls) == 3
    summary = result["final_summary"]
    assert summary.startswith("<!-- devsentinels-review -->")
    assert "## DevSentinels PR Review" in summary
    assert (
        "**PR #12** · **Author:** @contributor · **Repo:** `owner/repository` · **Mode:** Multi Agent"
        in summary
    )
    assert "| Bug & Logic | Action Required |" in summary
    assert "| Security & Secrets | Action Required |" in summary
    assert "| Refactoring & Performance | Action Required |" in summary
    assert "### Bug & Logic\n\nReview 1" in summary
    assert "### Security & Secrets\n\nReview 2" in summary
    assert "### Refactoring & Performance\n\nReview 3" in summary
    assert "DevSentinels · Mode: Multi Agent · Primary: gemini-primary" in summary
    assert not any(emoji in summary for emoji in ("🛡️", "🐛", "🔒", "🚀", "⚠️", "✅"))


@pytest.mark.asyncio
async def test_single_call_graph_uses_structured_review_and_markdown(monkeypatch):
    monkeypatch.setattr(graph, "get_settings", lambda: _settings("single_call"))
    calls = []

    async def fake_invoke(_system_prompt, _user_prompt, *, structured_output=False):
        calls.append(structured_output)
        return graph.StructuredPRReview(
            bug_review="No bugs",
            security_review="No security issues",
            refactoring_review="No changes suggested",
        )

    monkeypatch.setattr(graph, "_invoke_with_retry_and_fallback", fake_invoke)
    result = await graph.build_review_graph("single_call").ainvoke(_initial_state())

    assert calls == [True]
    summary = result["final_summary"]
    assert "| Bug & Logic | Action Required |" in summary
    assert "| Security & Secrets | Action Required |" in summary
    assert "| Refactoring & Performance | Action Required |" in summary


@pytest.mark.asyncio
async def test_aggregator_shows_concise_pass_and_unavailable_states(monkeypatch):
    monkeypatch.setattr(graph, "get_settings", lambda: _settings("single_call"))
    state = _initial_state()
    state.update(
        bug_review="No issues found.",
        security_review="**AI review unavailable.** Provider could not complete the review.",
        refactoring_review=None,
    )

    result = await graph.aggregator_node(state, "single_call")
    summary = result["final_summary"]

    assert "| Bug & Logic | Pass |" in summary
    assert "| Security & Secrets | Unavailable |" in summary
    assert "| Refactoring & Performance | Unavailable |" in summary
    assert "### Bug & Logic\n\nNo issues found." in summary
    assert "Review unavailable." in summary


@pytest.mark.asyncio
async def test_aggregator_collapses_verbose_findings(monkeypatch):
    monkeypatch.setattr(graph, "get_settings", lambda: _settings())
    state = _initial_state()
    finding = "⚠️ A detailed finding. " * 20
    state["bug_review"] = finding

    result = await graph.aggregator_node(state)
    summary = result["final_summary"]

    assert "<details>\n<summary>View details</summary>" in summary
    assert "A detailed finding." in summary
    assert not any(emoji in summary for emoji in ("🛡️", "🐛", "🔒", "🚀", "⚠️", "✅"))
