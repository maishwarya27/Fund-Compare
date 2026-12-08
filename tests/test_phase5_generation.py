"""Phase 5 tests for Groq generation, config settings, system prompt, and EC-38..EC-41."""

from types import SimpleNamespace

from dotenv import dotenv_values

from src.config import (
    GROQ_FALLBACK_MODEL,
    GROQ_MAX_TOKENS,
    GROQ_MODEL,
    GROQ_TEMPERATURE,
    PROJECT_ROOT,
    SESSION_TTL_MINUTES,
)
from src.phase4_retriever import retrieve_for_comparison
from src.phase5_generator import (
    DISCLAIMER_TEXT,
    FUNDCOMPARE_SYSTEM_PROMPT,
    NO_MATCH_TEXT,
    answer_comparison_query,
    generate_comparison_summary,
)


class _FakeCompletions:
    def __init__(self, handler):
        self._handler = handler
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self._handler(**kwargs)


class _FakeGroqClient:
    def __init__(self, handler):
        self.chat = SimpleNamespace(completions=_FakeCompletions(handler))


def _make_response(content: str, finish_reason: str = "stop"):
    msg = SimpleNamespace(content=content)
    choice = SimpleNamespace(message=msg, finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice])


def test_env_and_config_defaults_match_spec():
    env_vals = dotenv_values(PROJECT_ROOT / ".env")
    assert env_vals["GROQ_MODEL"] == "openai/gpt-oss-20b"
    assert env_vals["GROQ_TEMPERATURE"] == "0.2"
    assert env_vals["GROQ_MAX_TOKENS"] == "500"
    assert env_vals["SESSION_TTL_MINUTES"] == "30"
    assert "GROQ_API_KEY" in env_vals

    assert GROQ_MODEL == "openai/gpt-oss-20b"
    assert GROQ_FALLBACK_MODEL == "llama-3.1-8b-instant"
    assert GROQ_TEMPERATURE == 0.2
    assert GROQ_MAX_TOKENS == 500
    assert SESSION_TTL_MINUTES == 30


def test_system_prompt_enforces_grounding_and_guardrails():
    prompt = FUNDCOMPARE_SYSTEM_PROMPT
    assert "Not Available" in prompt
    assert "NEVER recommend" in prompt
    assert "NEVER predict future returns" in prompt
    assert "No matching mutual funds were found" in prompt
    assert DISCLAIMER_TEXT in prompt


def test_groq_primary_model_called_with_exact_parameters():
    def _handler(**kwargs):
        assert kwargs["model"] == "openai/gpt-oss-20b"
        assert kwargs["temperature"] == 0.2
        assert kwargs["max_tokens"] == 500
        return _make_response(
            "HDFC Defence Fund Direct Growth has an expense ratio of 0.89% (as of 2026-12-04) "
            "and 5Y return is Not Available, while HDFC Flexi Cap Direct Plan Growth has an "
            "expense ratio of 0.74% and 5Y return of 18.82% (as of 2026-12-07)."
        )

    client = _FakeGroqClient(_handler)
    res = answer_comparison_query(
        "Compare HDFC Defence Fund and HDFC Equity Fund on expense ratio and returns",
        groq_client=client,
    )
    gen = res["generation"]
    assert gen["status"] == "ok"
    assert gen["model_used"] == "openai/gpt-oss-20b"
    assert "Not Available" in gen["summary"]
    assert DISCLAIMER_TEXT in gen["summary"]
    assert len(client.chat.completions.calls) == 1


def test_ec39_fallback_model_on_primary_rate_limit():
    def _handler(**kwargs):
        if kwargs["model"] == "openai/gpt-oss-20b":
            raise RuntimeError("429 Rate limit reached")
        return _make_response(
            "HDFC Mid Cap Fund Direct Growth has an expense ratio of 0.73% vs 0.39% for HDFC Short Term Fund Direct Plan Growth."
        )

    client = _FakeGroqClient(_handler)
    retrieval = retrieve_for_comparison(
        "Compare HDFC Mid Cap Fund and HDFC Short Term Fund on expense ratio"
    )
    gen = generate_comparison_summary("Compare expense ratio", retrieval, groq_client=client)
    assert gen["status"] == "ok"
    assert gen["model_used"] == "llama-3.1-8b-instant"
    assert len(client.chat.completions.calls) == 2


def test_ec38_ec39_graceful_fallback_when_all_models_or_key_fail(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "")
    retrieval = retrieve_for_comparison(
        "Compare HDFC Defence Fund and HDFC Mid Cap Fund on returns"
    )
    gen_no_key = generate_comparison_summary("Compare returns", retrieval)
    assert gen_no_key["status"] == "fallback_no_api_key"
    assert len(gen_no_key["records"]) == 2
    assert DISCLAIMER_TEXT in gen_no_key["summary"]

    def _always_fail(**kwargs):
        raise TimeoutError("Groq timeout")

    gen_err = generate_comparison_summary(
        "Compare returns", retrieval, groq_client=_FakeGroqClient(_always_fail)
    )
    assert gen_err["status"] == "fallback_api_error"
    assert len(gen_err["records"]) == 2
    assert DISCLAIMER_TEXT in gen_err["summary"]


def test_ec40_ec41_truncation_trim_and_empty_completion():
    def _truncated(**kwargs):
        return _make_response(
            "HDFC Defence Fund has a 0.89% expense ratio. HDFC Flexi Cap has a 0.74% expense ratio. This trailing fragment",
            finish_reason="length",
        )

    retrieval = retrieve_for_comparison("Compare HDFC Defence Fund and HDFC Equity Fund")
    gen = generate_comparison_summary(
        "Compare", retrieval, groq_client=_FakeGroqClient(_truncated)
    )
    assert gen["status"] == "ok"
    assert "trailing fragment" not in gen["summary"]
    assert DISCLAIMER_TEXT in gen["summary"]

    def _empty(**kwargs):
        return _make_response("")

    gen_empty = generate_comparison_summary(
        "Compare", retrieval, groq_client=_FakeGroqClient(_empty)
    )
    assert gen_empty["status"] == "fallback_api_error"


def test_no_match_skips_groq_and_reports_explicitly():
    called = False

    def _should_not_be_called(**kwargs):
        nonlocal called
        called = True
        return _make_response("unexpected")

    res = answer_comparison_query(
        "family thriller",
        groq_client=_FakeGroqClient(_should_not_be_called),
    )
    assert called is False
    assert res["generation"]["status"] == "no_match"
    assert res["generation"]["summary"] == NO_MATCH_TEXT
