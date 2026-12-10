"""Gemini API client with 2x-consecutive-404 degradation, last-step 503/429 retries, and thread-safe telemetry."""

from collections.abc import Callable
from dataclasses import dataclass, field
import os
import threading
import time
from typing import Literal

import dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel

DEFAULT_CASCADE_MODELS: list[str] = [
    "gemini-2.5-flash",
    "gemini-3.5-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
]
_ENV_PRIMARY_MODEL = os.getenv("GEMINI_MODEL")
FAST_MODEL = os.getenv("GEMINI_FAST_MODEL", _ENV_PRIMARY_MODEL or DEFAULT_CASCADE_MODELS[0])
REASONING_MODEL = os.getenv("GEMINI_REASONING_MODEL", _ENV_PRIMARY_MODEL or DEFAULT_CASCADE_MODELS[0])
FALLBACK_MODELS: list[str] = [m for m in DEFAULT_CASCADE_MODELS if m != FAST_MODEL]
BACKOFF_DELAYS: tuple[int, ...] = (2, 4)
LAST_STEP_BACKOFF_DELAYS: tuple[int, ...] = (2,)
HTTP_TIMEOUT_MS: int = 28000
CONSECUTIVE_404_DEGRADE_THRESHOLD: int = 2

# Deterministic, repeatable sampling applied to EVERY GenerateContentConfig
# (Step 1 claim extraction + sandbox script generation, Step 3 final verdict, citation repair)
DETERMINISTIC_TEMPERATURE: float = 0.0
DETERMINISTIC_SEED: int = 42

# Estimated pricing per 1,000,000 tokens (USD) for telemetry tracking
_PRICING_PER_1M_USD: dict[str, tuple[float, float]] = {
    "fast": (0.15, 0.60),
    "reasoning": (1.25, 10.00),
}


@dataclass
class TelemetryTracker:
    """Thread-safe accumulator for Gemini API call counts, token usage, latency, model routing, and estimated USD cost."""

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    elapsed_seconds: float = 0.0
    estimated_cost_usd: float = 0.0
    models_used: list[str] = field(default_factory=list)
    model_calls: dict[str, int] = field(default_factory=dict)
    fallback_count: int = 0
    call_records: list[dict] = field(default_factory=list)
    _lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False, compare=False
    )

    def record(
        self,
        input_tokens: int,
        output_tokens: int,
        elapsed_seconds: float,
        tier: Literal["fast", "reasoning"] = "fast",
        model_name: str | None = None,
        fallback_used: bool = False,
    ) -> None:
        in_tok = max(0, int(input_tokens))
        out_tok = max(0, int(output_tokens))
        in_rate, out_rate = _PRICING_PER_1M_USD.get(tier, _PRICING_PER_1M_USD["fast"])
        elapsed_val = max(0.0, float(elapsed_seconds))
        cost_delta = (in_tok * in_rate + out_tok * out_rate) / 1_000_000.0
        clean_model = model_name.strip() if isinstance(model_name, str) and model_name.strip() else None

        with self._lock:
            self.calls += 1
            self.input_tokens += in_tok
            self.output_tokens += out_tok
            self.elapsed_seconds += elapsed_val
            self.estimated_cost_usd += cost_delta
            if clean_model is not None:
                if clean_model not in self.models_used:
                    self.models_used.append(clean_model)
                self.model_calls[clean_model] = self.model_calls.get(clean_model, 0) + 1
            if fallback_used:
                self.fallback_count += 1
            self.call_records.append(
                {
                    "tier": tier,
                    "model_name": clean_model,
                    "fallback_used": bool(fallback_used),
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "elapsed_seconds": round(elapsed_val, 6),
                    "estimated_cost_usd": round(cost_delta, 8),
                }
            )

    def to_dict(self) -> dict:
        with self._lock:
            return {
                "calls": self.calls,
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "elapsed_seconds": round(self.elapsed_seconds, 6),
                "estimated_cost_usd": round(self.estimated_cost_usd, 8),
                "models_used": list(self.models_used),
                "model_calls": dict(self.model_calls),
                "fallback_count": self.fallback_count,
            }


def _extract_error_code(exc: Exception) -> int | None:
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    return int(code) if isinstance(code, int) else None


def _is_invalid_argument_error(exc: Exception) -> bool:
    """Detect HTTP 400 / INVALID_ARGUMENT errors (e.g. unsupported thinking_config)."""
    if _extract_error_code(exc) == 400:
        return True
    msg = str(exc).lower()
    return "400" in msg or "invalid_argument" in msg or "invalid argument" in msg


def _is_not_found_error(exc: Exception) -> bool:
    """Detect HTTP 404 / NOT_FOUND errors."""
    if _extract_error_code(exc) == 404:
        return True
    msg = str(exc).lower()
    return "404" in msg or "not_found" in msg or "not found" in msg


def _is_transient_unavailable_or_timeout(exc: Exception) -> bool:
    """Detect transient HTTP 503 (UNAVAILABLE) or 504 (DEADLINE_EXCEEDED / timeout)."""
    if _extract_error_code(exc) in (503, 504):
        return True
    msg = str(exc).lower()
    cls_name = type(exc).__name__.lower()
    return (
        "503" in msg
        or "504" in msg
        or "unavailable" in msg
        or "high demand" in msg
        or "overloaded" in msg
        or "deadline_exceeded" in msg
        or "deadline exceeded" in msg
        or "gateway timeout" in msg
        or "timed out" in msg
        or "timeout" in cls_name
    )


def _is_rate_limit_error(exc: Exception) -> bool:
    """Detect HTTP 429 / ResourceExhausted rate-limit errors."""
    if _extract_error_code(exc) == 429:
        return True
    msg = str(exc).lower()
    cls_name = type(exc).__name__.lower()
    return (
        "429" in msg
        or "resource_exhausted" in msg
        or "resourceexhausted" in msg
        or "resourceexhausted" in cls_name
    )


def _extract_token_counts(usage: object) -> tuple[int, int]:
    """Safely extract prompt and candidate token counts from google-genai usage_metadata."""
    if usage is None:
        return 0, 0
    if isinstance(usage, dict):
        in_tok = usage.get("prompt_token_count", 0) or 0
        out_tok = usage.get("candidates_token_count", 0) or 0
        return int(in_tok), int(out_tok)
    in_tok = getattr(usage, "prompt_token_count", 0) or 0
    out_tok = getattr(usage, "candidates_token_count", 0) or 0
    return int(in_tok), int(out_tok)


def _build_generation_config(
    model_name: str,
    system_instruction: str,
    response_schema: type[BaseModel],
    tier: Literal["fast", "reasoning"],
    include_thinking: bool = True,
) -> types.GenerateContentConfig:
    """Build a deterministic GenerateContentConfig (temperature=0.0, seed=42).

    thinking_config is omitted on -lite models or after a 400 INVALID_ARGUMENT fallback;
    temperature and seed are always preserved so every cascade step stays repeatable.
    """
    config_kwargs: dict = {
        "system_instruction": system_instruction,
        "response_mime_type": "application/json",
        "response_schema": response_schema,
        "temperature": DETERMINISTIC_TEMPERATURE,
        "seed": DETERMINISTIC_SEED,
    }
    is_lite_model = model_name.lower().endswith("-lite")
    if include_thinking and not is_lite_model and hasattr(types, "ThinkingConfig"):
        thinking_budget = 0 if tier == "fast" else 2048
        config_kwargs["thinking_config"] = types.ThinkingConfig(
            thinking_budget=thinking_budget
        )
    return types.GenerateContentConfig(**config_kwargs)


class GeminiAuditClient:
    """Production Gemini client with gemini-3.5-flash primary routing, 2x-404 threshold, and last-step retry resilience."""

    FAST_MODEL: str = FAST_MODEL
    REASONING_MODEL: str = REASONING_MODEL
    FALLBACK_MODELS: list[str] = FALLBACK_MODELS

    def __init__(self) -> None:
        dotenv.load_dotenv()
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key or not api_key.strip():
            raise EnvironmentError("Missing GEMINI_API_KEY environment variable")

        env_model = os.getenv("GEMINI_MODEL")
        default_primary = (
            env_model.strip()
            if (env_model and env_model.strip())
            else DEFAULT_CASCADE_MODELS[0]
        )
        self.FAST_MODEL = os.getenv("GEMINI_FAST_MODEL", default_primary)
        self.REASONING_MODEL = os.getenv(
            "GEMINI_REASONING_MODEL", default_primary
        )
        self.FALLBACK_MODELS = list(DEFAULT_CASCADE_MODELS)
        self._lock = threading.Lock()
        self._degraded_models: set[str] = set()
        self._consecutive_404_counts: dict[str, int] = {}
        self.fast_failover: bool = False
        self.on_model_switch: Callable[[str, str, str], None] | None = None
        self.telemetry = TelemetryTracker()

        client_kwargs: dict = {"api_key": api_key.strip()}
        if hasattr(types, "HttpOptions") and hasattr(types, "HttpRetryOptions"):
            client_kwargs["http_options"] = types.HttpOptions(
                retry_options=types.HttpRetryOptions(attempts=1),
                timeout=HTTP_TIMEOUT_MS,
            )
        self.client = genai.Client(**client_kwargs)

    def _get_candidate_models(self, primary_model: str) -> list[str]:
        all_ordered = [primary_model] + [
            m for m in self.FALLBACK_MODELS if m != primary_model
        ]
        with self._lock:
            healthy = [m for m in all_ordered if m not in self._degraded_models]
        return healthy if healthy else all_ordered

    def _reset_404_streak(self, model_name: str) -> None:
        with self._lock:
            if model_name in self._consecutive_404_counts:
                self._consecutive_404_counts[model_name] = 0

    def _record_404_and_maybe_degrade(self, model_name: str) -> tuple[int, bool]:
        """Increment consecutive 404 count; only mark degraded if count >= CONSECUTIVE_404_DEGRADE_THRESHOLD (2)."""
        with self._lock:
            new_count = self._consecutive_404_counts.get(model_name, 0) + 1
            self._consecutive_404_counts[model_name] = new_count
            if new_count >= CONSECUTIVE_404_DEGRADE_THRESHOLD:
                self._degraded_models.add(model_name)
                return new_count, True
            return new_count, False

    def generate_structured(
        self,
        prompt: str,
        system_instruction: str,
        response_schema: type[BaseModel],
        tier: Literal["fast", "reasoning"] = "fast",
    ) -> BaseModel:
        if tier not in ("fast", "reasoning"):
            raise ValueError(f"Unsupported model tier: {tier!r}")

        primary_model = self.FAST_MODEL if tier == "fast" else self.REASONING_MODEL
        candidate_models = self._get_candidate_models(primary_model)

        start_time = time.perf_counter()
        response = None
        used_model_name: str | None = None
        last_exc: Exception | None = None

        fast_mode = bool(getattr(self, "fast_failover", False))
        switch_cb = getattr(self, "on_model_switch", None)

        for model_idx, model_name in enumerate(candidate_models):
            has_next_model = (model_idx + 1) < len(candidate_models)
            if fast_mode:
                step_delays: tuple[int, ...] = () if has_next_model else (2,)
            else:
                step_delays = (
                    BACKOFF_DELAYS if has_next_model else LAST_STEP_BACKOFF_DELAYS
                )
            config = _build_generation_config(
                model_name=model_name,
                system_instruction=system_instruction,
                response_schema=response_schema,
                tier=tier,
                include_thinking=True,
            )
            retried_without_thinking = False

            attempt = 0
            while attempt <= len(step_delays):
                try:
                    response = self.client.models.generate_content(
                        model=model_name,
                        contents=prompt,
                        config=config,
                    )
                    used_model_name = model_name
                    self._reset_404_streak(model_name)
                    break
                except Exception as exc:
                    last_exc = exc

                    # Any 400 INVALID_ARGUMENT while thinking_config is set -> retry immediately without thinking_config
                    if (
                        _is_invalid_argument_error(exc)
                        and getattr(config, "thinking_config", None) is not None
                        and not retried_without_thinking
                    ):
                        self._reset_404_streak(model_name)
                        retried_without_thinking = True
                        config = _build_generation_config(
                            model_name=model_name,
                            system_instruction=system_instruction,
                            response_schema=response_schema,
                            tier=tier,
                            include_thinking=False,
                        )
                        continue

                    # 404 NOT_FOUND: require >= 2 consecutive 404s on the same model before session ban
                    if _is_not_found_error(exc):
                        streak, degraded = self._record_404_and_maybe_degrade(
                            model_name
                        )
                        if has_next_model:
                            next_model = candidate_models[model_idx + 1]
                            status_note = (
                                "disabled for session"
                                if degraded
                                else f"streak {streak}/{CONSECUTIVE_404_DEGRADE_THRESHOLD}, kept active"
                            )
                            if callable(switch_cb):
                                switch_cb(model_name, next_model, "404")
                            print(
                                f"  [Gemini] Model '{model_name}' returned 404 NOT_FOUND ({status_note}) "
                                f"-> switching to '{next_model}'...",
                                flush=True,
                            )
                            break
                        raise

                    # Non-404 response proves endpoint exists -> reset any prior 404 streak
                    self._reset_404_streak(model_name)

                    # Transient 503 / 504 / DEADLINE_EXCEEDED: cascade immediately if another model follows
                    if _is_transient_unavailable_or_timeout(exc):
                        err_code = str(_extract_error_code(exc) or ("504" if "504" in str(exc) or "deadline" in str(exc).lower() or "timeout" in type(exc).__name__.lower() else "503"))
                        if fast_mode and has_next_model:
                            # Temporarily mark congested model degraded for this client session so later steps skip the 28s stall
                            self._degraded_models.add(model_name)
                        if has_next_model:
                            next_model = candidate_models[model_idx + 1]
                            if callable(switch_cb):
                                switch_cb(model_name, next_model, err_code)
                            print(
                                f"  [Gemini] Model '{model_name}' transient error ({err_code}); "
                                f"cascading to '{next_model}'...",
                                flush=True,
                            )
                            break
                        if attempt < len(step_delays):
                            delay = step_delays[attempt]
                            print(
                                f"  [Gemini] Last cascade model '{model_name}' returned {err_code}; "
                                f"retrying ({attempt + 1}/{len(step_delays)}) after {delay}s...",
                                flush=True,
                            )
                            time.sleep(delay)
                            attempt += 1
                            continue
                        raise

                    # Transient 429 rate-limit: in fast_failover jump immediately to next stable model; otherwise step_delays
                    if _is_rate_limit_error(exc):
                        if fast_mode and has_next_model:
                            self._degraded_models.add(model_name)
                            next_model = candidate_models[model_idx + 1]
                            if callable(switch_cb):
                                switch_cb(model_name, next_model, "429")
                            print(
                                f"  [Gemini] Model '{model_name}' rate-limited (429); "
                                f"cascading immediately to '{next_model}'...",
                                flush=True,
                            )
                            break
                        if attempt < len(step_delays):
                            delay = step_delays[attempt]
                            print(
                                f"  [Gemini] Model '{model_name}' rate-limited (429); "
                                f"retrying ({attempt + 1}/{len(step_delays)}) after {delay}s...",
                                flush=True,
                            )
                            time.sleep(delay)
                            attempt += 1
                            continue
                        if has_next_model:
                            next_model = candidate_models[model_idx + 1]
                            if callable(switch_cb):
                                switch_cb(model_name, next_model, "429")
                            print(
                                f"  [Gemini] Model '{model_name}' rate-limited (429) after retries; "
                                f"cascading to '{next_model}'...",
                                flush=True,
                            )
                            break
                        raise

                    raise

            if response is not None:
                break

        if response is None and last_exc is not None:
            raise last_exc

        elapsed = time.perf_counter() - start_time
        in_tok, out_tok = _extract_token_counts(
            getattr(response, "usage_metadata", None)
        )
        with self._lock:
            self.telemetry.record(
                input_tokens=in_tok,
                output_tokens=out_tok,
                elapsed_seconds=elapsed,
                tier=tier,
                model_name=used_model_name,
                fallback_used=bool(used_model_name and used_model_name != primary_model),
            )

        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, response_schema):
            return parsed
        if isinstance(parsed, dict):
            return response_schema.model_validate(parsed)
        return response_schema.model_validate_json(response.text)
