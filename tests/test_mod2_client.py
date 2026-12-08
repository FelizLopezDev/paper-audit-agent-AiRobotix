"""Unit tests for Module 2: GeminiAuditClient, model routing, 429 backoff, and telemetry."""

from unittest.mock import MagicMock, call, patch
from google.genai.errors import ClientError
from pydantic import BaseModel
import pytest

from src.gemini_client import GeminiAuditClient


class SampleSchema(BaseModel):
    verdict: str
    score: int


def test_missing_api_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    with patch("src.gemini_client.dotenv.load_dotenv"):
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        with pytest.raises(
            EnvironmentError, match="Missing GEMINI_API_KEY environment variable"
        ):
            GeminiAuditClient()

    monkeypatch.setenv("GEMINI_API_KEY", "")
    with pytest.raises(
        EnvironmentError, match="Missing GEMINI_API_KEY environment variable"
    ):
        GeminiAuditClient()

    monkeypatch.setenv("GEMINI_API_KEY", "   ")
    with pytest.raises(
        EnvironmentError, match="Missing GEMINI_API_KEY environment variable"
    ):
        GeminiAuditClient()


def test_429_rate_limit_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-fake-api-key")
    monkeypatch.delenv("GEMINI_FAST_MODEL", raising=False)

    err1 = ClientError(
        429, {"error": {"message": "ResourceExhausted", "status": "RESOURCE_EXHAUSTED"}}
    )
    err2 = ClientError(
        429, {"error": {"message": "ResourceExhausted", "status": "RESOURCE_EXHAUSTED"}}
    )
    ok_resp = MagicMock(
        parsed=None,
        text='{"verdict": "Verified", "score": 95}',
        usage_metadata=MagicMock(prompt_token_count=120, candidates_token_count=30),
    )

    client = None
    with patch("src.gemini_client.dotenv.load_dotenv"):
        client = GeminiAuditClient()
    with (
        patch("src.gemini_client.time.sleep") as mock_sleep,
        patch.object(
            client.client.models,
            "generate_content",
            side_effect=[err1, err2, ok_resp],
        ) as mock_generate,
    ):
        result = client.generate_structured(
            prompt="Verify claim 1",
            system_instruction="Strict scientific auditor",
            response_schema=SampleSchema,
            tier="fast",
        )

    assert isinstance(result, SampleSchema)
    assert result.verdict == "Verified"
    assert result.score == 95
    assert mock_generate.call_count == 3
    assert mock_sleep.call_args_list == [call(2), call(4)]

    called_kwargs = mock_generate.call_args.kwargs
    assert called_kwargs["model"] == "gemini-3.5-flash"
    assert called_kwargs["config"].response_mime_type == "application/json"
    assert called_kwargs["config"].response_schema is SampleSchema
    # Deterministic, repeatable sampling on every GenerateContentConfig
    for gen_call in mock_generate.call_args_list:
        assert gen_call.kwargs["config"].temperature == 0.0
        assert gen_call.kwargs["config"].seed == 42


def test_telemetry_cost_calculation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-fake-api-key")
    monkeypatch.delenv("GEMINI_FAST_MODEL", raising=False)
    monkeypatch.delenv("GEMINI_REASONING_MODEL", raising=False)

    fast_resp = MagicMock(
        parsed=SampleSchema(verdict="Verified", score=88),
        text='{"verdict": "Verified", "score": 88}',
        usage_metadata=MagicMock(prompt_token_count=1000, candidates_token_count=500),
    )
    reasoning_resp = MagicMock(
        parsed=None,
        text='{"verdict": "Contradicted", "score": 72}',
        usage_metadata=MagicMock(prompt_token_count=2000, candidates_token_count=1000),
    )

    # Also verify GeminiAuditClient works purely from OS env when no .env exists in cwd
    with patch("src.gemini_client.dotenv.load_dotenv", return_value=False):
        client = GeminiAuditClient()
    with patch.object(
        client.client.models,
        "generate_content",
        side_effect=[fast_resp, reasoning_resp],
    ) as mock_generate:
        res1 = client.generate_structured(
            prompt="Fast extraction",
            system_instruction="Extract claims",
            response_schema=SampleSchema,
            tier="fast",
        )
        res2 = client.generate_structured(
            prompt="Deep audit",
            system_instruction="Audit paper",
            response_schema=SampleSchema,
            tier="reasoning",
        )

    assert res1.score == 88
    assert res2.verdict == "Contradicted"
    assert mock_generate.call_args_list[0].kwargs["model"] == "gemini-3.5-flash"
    assert mock_generate.call_args_list[1].kwargs["model"] == "gemini-3.5-flash"

    metrics = client.telemetry.to_dict()
    assert metrics["calls"] == 2
    assert metrics["input_tokens"] == 3000
    assert metrics["output_tokens"] == 1500
    assert metrics["elapsed_seconds"] >= 0.0
    assert isinstance(metrics["estimated_cost_usd"], float)
    assert metrics["estimated_cost_usd"] >= 0.0
    # Expected: fast (1000*0.15 + 500*0.60)/1e6 = 0.00045; reasoning (2000*1.25 + 1000*10.0)/1e6 = 0.0125 -> 0.01295
    assert metrics["estimated_cost_usd"] == pytest.approx(0.01295, rel=1e-6)
