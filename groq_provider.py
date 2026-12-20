"""GroqCloud Chat Completions, strict schemas, and a Free Plan request budget."""

import hashlib
import os
import re
import tempfile
from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from functools import cache
from math import isfinite
from pathlib import Path
from time import monotonic, perf_counter, sleep

import httpx
import tiktoken
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    OpenAI,
    OpenAIError,
)

from extraction_evidence import compact_json

BASE_URL = "https://api.groq.com/openai/v1"
CHAT_URL = httpx.URL(f"{BASE_URL}/chat/completions")
DEFAULT_MODEL = "openai/gpt-oss-120b"
FREE_MODELS = {DEFAULT_MODEL, "qwen/qwen3.8-27b"}
FREE_TPM, FREE_RPM, FREE_TPD, FREE_RPD = 8000, 10, 200_000, 100
FRAMING_TOKENS = 256
_MAX_WAIT = 60
_VOCAB_URL = "https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken"
_VOCAB_SHA256 = "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d"


class ProviderFailure(Exception):
    def __init__(
        self,
        code: str,
        message: str,
        *,
        retry: bool = False,
        attempted: bool = False,
        usage: dict | None = None,
    ):
        super().__init__(message)
        self.code, self.retry, self.attempted, self.usage = (
            code,
            retry,
            attempted,
            usage,
        )


def strict_response_format(schema: dict) -> dict:
    allowed = {
        "type",
        "properties",
        "required",
        "additionalProperties",
        "items",
        "anyOf",
        "$ref",
        "$defs",
        "enum",
    }

    def clean(node):
        trimmed = {
            key: value
            for key, value in node.items()
            if key not in {"title", "description"}
        }
        if trimmed.keys() - allowed:
            raise ValueError("The extraction schema uses unsupported keywords")
        if trimmed.get("type") == "object" and (
            trimmed.get("additionalProperties") is not False
            or set(trimmed.get("properties", {})) != set(trimmed.get("required", []))
        ):
            raise ValueError(
                "Strict schema objects must require all fields and reject additional properties"
            )
        if "$ref" in trimmed:
            ref = trimmed["$ref"]
            if not ref.startswith("#/$defs/") or ref.removeprefix(
                "#/$defs/"
            ) not in schema.get("$defs", {}):
                raise ValueError("Unresolved extraction schema reference")
        for key in ("properties", "$defs"):
            if key in trimmed:
                trimmed[key] = {
                    name: clean(child) for name, child in trimmed[key].items()
                }
        if "items" in trimmed:
            trimmed["items"] = clean(trimmed["items"])
        if "anyOf" in trimmed:
            trimmed["anyOf"] = [clean(child) for child in trimmed["anyOf"]]
        return trimmed

    if schema.get("type") != "object":
        raise ValueError("The extraction schema must have an object root")
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "company_extraction",
            "strict": True,
            "schema": clean(schema),
        },
    }


@cache
def _local_harmony():
    # Match tiktoken's public vocabulary cache. Dry runs and inference never need a vocabulary download.
    location = os.environ.get(
        "TIKTOKEN_CACHE_DIR",
        os.environ.get(
            "DATA_GYM_CACHE_DIR", str(Path(tempfile.gettempdir()) / "data-gym-cache")
        ),
    )
    if not location:
        return None
    key = hashlib.sha1(_VOCAB_URL.encode(), usedforsecurity=False).hexdigest()
    try:
        digest = hashlib.sha256((Path(location) / key).read_bytes()).hexdigest()
    except OSError:
        return None
    return tiktoken.get_encoding("o200k_harmony") if digest == _VOCAB_SHA256 else None


@dataclass(frozen=True)
class ChatRequest:
    model: str
    messages: list[dict[str, str]]
    response_format: dict
    max_completion_tokens: int
    estimated_prompt_tokens: int
    estimate_method: str

    @property
    def reserved_tokens(self) -> int:
        # Groq's completion limit includes hidden reasoning tokens.
        return self.estimated_prompt_tokens + self.max_completion_tokens


def prepare_chat(
    model: str,
    messages: list[dict[str, str]],
    response_format: dict,
    max_output_tokens: int,
) -> ChatRequest:
    material = compact_json({"messages": messages, "response_format": response_format})
    encoding = _local_harmony() if model == DEFAULT_MODEL else None
    if encoding is not None:
        estimate = len(encoding.encode_ordinary(material))
        method = "o200k_harmony_with_framing_reserve"
    else:
        # A byte-level count conservatively budgets ordinary UTF-8 input without a local vocabulary.
        estimate = len(material.encode("utf-8"))
        method = "utf8_byte_upper_estimate_with_framing_reserve"
    return ChatRequest(
        model,
        messages,
        response_format,
        max_output_tokens,
        estimate + FRAMING_TOKENS,
        method,
    )


def _number(value):
    try:
        return int(value) if value is not None and int(value) >= 0 else None
    except (TypeError, ValueError, OverflowError):
        return None


def _seconds(value: str | None) -> float | None:
    if not value:
        return None
    try:
        number = float(value)
        return max(0.0, number) if isfinite(number) else None
    except ValueError:
        pass
    units = re.findall(r"(\d+(?:\.\d+)?)(ms|s|m|h|d)", value)
    if units and "".join(f"{number}{unit}" for number, unit in units) == value:
        factors = {"ms": 0.001, "s": 1, "m": 60, "h": 3600, "d": 86400}
        return sum(float(number) * factors[unit] for number, unit in units)
    try:
        reset = parsedate_to_datetime(value)
        return max(
            0.0,
            (
                (reset if reset.tzinfo else reset.replace(tzinfo=UTC))
                - datetime.now(UTC)
            ).total_seconds(),
        )
    except (TypeError, ValueError, OverflowError):
        return None


@dataclass
class _Reservation:
    time: float
    tokens: int


class FreePlanBudget:
    def __init__(self, token_limit: int, request_limit: int):
        if not 1 <= token_limit <= FREE_TPM or not 1 <= request_limit <= FREE_RPM:
            raise ValueError(
                "Rate budgets must stay within the documented Free Plan limits"
            )
        self.token_limit = token_limit
        self.request_limit = request_limit
        self.events: deque[_Reservation] = deque()
        self.remaining_tokens: int | None = None
        self.token_reset = 0.0
        self.not_before = 0.0
        self.retry_not_before = 0.0
        self.exhausted = False
        self.wait_seconds = 0.0
        self.telemetry = dict.fromkeys(
            (
                "local_pacing",
                "provider_limit_wait",
                "http_429_wait",
                "provider_request",
                "reported_processing",
                "processing_reports",
                "http_429_responses",
            ),
            0.0,
        )

    def reserve(self, amount: int, *, deadline: float | None = None) -> _Reservation:
        clock = monotonic()
        while not self.exhausted:
            now = monotonic()
            if deadline is not None and now >= deadline:
                raise ProviderFailure(
                    "deadline", "The domain deadline elapsed before inference"
                )
            while self.events and self.events[0].time <= now - 86400:
                self.events.popleft()
            if (
                len(self.events) >= FREE_RPD
                or sum(event.tokens for event in self.events) >= FREE_TPD
            ):
                self.exhausted = True
                break
            if sum(event.tokens for event in self.events) + amount > FREE_TPD:
                raise ProviderFailure(
                    "daily_quota",
                    "The next request would exceed the local daily free token budget",
                )
            if amount > self.token_limit:
                raise ProviderFailure(
                    "token_budget",
                    "Request exceeds the active Groq token-per-minute limit",
                )
            if self.token_reset <= now:
                self.remaining_tokens = None
            retry_delay = max(0.0, self.retry_not_before - now)
            provider_delay = max(0.0, self.not_before - now)
            if self.remaining_tokens is not None and self.remaining_tokens < amount:
                provider_delay = max(provider_delay, self.token_reset - now)
            delay = max(retry_delay, provider_delay)
            recent = [event for event in self.events if event.time > now - 60]
            consumed = sum(event.tokens for event in recent)
            for count, event in enumerate(recent):
                if (
                    len(recent) - count < self.request_limit
                    and consumed + amount <= self.token_limit
                ):
                    break
                delay = max(delay, event.time + 60 - now)
                consumed -= event.tokens
            if delay <= 0:
                reservation = _Reservation(now, amount)
                self.events.append(reservation)
                if self.remaining_tokens is not None:
                    self.remaining_tokens -= amount
                return reservation
            if now + delay - clock > _MAX_WAIT:
                raise ProviderFailure(
                    "rate_wait", "The Groq rate-limit reset exceeds the bounded wait"
                )
            if deadline is not None and now + delay >= deadline:
                raise ProviderFailure(
                    "deadline",
                    "The Groq rate-limit wait would exceed the domain deadline",
                )
            sleep(delay)
            elapsed = monotonic() - now
            self.wait_seconds += elapsed
            # Overlapping deadlines are assigned once, first to explicit retry,
            # then to provider limits, with the remainder attributable to local pacing.
            retry_wait = min(elapsed, retry_delay)
            provider_wait = max(0.0, min(elapsed, provider_delay) - retry_wait)
            self.telemetry["http_429_wait"] += retry_wait
            self.telemetry["provider_limit_wait"] += provider_wait
            self.telemetry["local_pacing"] += elapsed - retry_wait - provider_wait
        raise ProviderFailure("daily_quota", "Groq's daily free quota is exhausted")

    def observe(self, headers, *, rate_limited: bool = False) -> None:
        limit = _number(headers.get("x-ratelimit-limit-tokens"))
        if limit:
            self.token_limit = min(self.token_limit, limit)
        remaining = _number(headers.get("x-ratelimit-remaining-tokens"))
        now = monotonic()
        reset = _seconds(headers.get("x-ratelimit-reset-tokens"))
        if remaining is not None:
            self.remaining_tokens = remaining
            self.token_reset = now + (reset if reset and reset > 0 else 60)
        if _number(headers.get("x-ratelimit-remaining-requests")) == 0:
            # Groq defines remaining-requests as daily, unlike the token header.
            self.exhausted = True
        retry = _seconds(headers.get("retry-after"))
        if (
            retry is None
            and (retry_ms := _number(headers.get("retry-after-ms"))) is not None
        ):
            retry = retry_ms / 1000
        if rate_limited:
            self.telemetry["http_429_responses"] += 1
            self.retry_not_before = max(
                self.retry_not_before, now + (retry if retry is not None else 1)
            )
        elif retry is not None:
            self.not_before = max(self.not_before, now + retry)


def _groq_endpoint_only(request: httpx.Request) -> None:
    if request.method != "POST" or request.url != CHAT_URL:
        raise httpx.RequestError("Unexpected inference destination", request=request)


def _usage(body: dict) -> dict:
    usage = body.get("usage")
    reported = usage if isinstance(usage, dict) else {}
    prompt_details = reported.get("prompt_tokens_details")
    completion_details = reported.get("completion_tokens_details")
    return {
        "model": body.get("model"),
        "input_tokens": reported.get("prompt_tokens"),
        "output_tokens": reported.get("completion_tokens"),
        "total_tokens": reported.get("total_tokens"),
        "cached_input_tokens": prompt_details.get("cached_tokens")
        if isinstance(prompt_details, dict)
        else None,
        "reasoning_tokens": completion_details.get("reasoning_tokens")
        if isinstance(completion_details, dict)
        else None,
    }


class GroqProvider:
    def __init__(
        self,
        api_key: str,
        *,
        confirmed: bool,
        timeout: float,
        token_limit: int,
        request_limit: int,
        transport: httpx.BaseTransport | None = None,
    ):
        if not api_key.strip():
            raise ProviderFailure(
                "missing_credentials", "Set GROQ_API_KEY for live extraction"
            )
        if confirmed is not True:
            raise ProviderFailure(
                "free_plan_confirmation",
                "Set GROQ_FREE_PLAN_CONFIRMED=true only for a Free Plan account",
            )
        self.budget = FreePlanBudget(token_limit, request_limit)
        self.http = httpx.Client(
            timeout=timeout,
            transport=transport,
            follow_redirects=False,
            event_hooks={"request": [_groq_endpoint_only]},
        )
        try:
            self.client = OpenAI(
                api_key=api_key,
                base_url=BASE_URL,
                max_retries=0,
                timeout=timeout,
                http_client=self.http,
            )
        except (OpenAIError, ValueError, TypeError) as exc:
            self.http.close()
            raise ProviderFailure(
                "client_setup", "Could not initialize the GroqCloud client"
            ) from exc

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.client.close()

    def _api_failure(self, error: APIStatusError) -> ProviderFailure:
        code = error.code if isinstance(error.code, str) else ""
        status = error.status_code
        self.budget.observe(error.response.headers, rate_limited=status == 429)
        body = error.body if isinstance(error.body, dict) else {}
        message = body.get("message") if isinstance(body.get("message"), str) else ""
        daily = bool(
            re.search(
                r"\b(?:RPD|TPD|requests per day|tokens per day|daily quota|daily limit)\b",
                message,
                re.I,
            )
        )
        if status == 402 or (
            status == 429
            and (
                self.budget.exhausted
                or daily
                or code in {"insufficient_quota", "daily_quota_exceeded"}
            )
        ):
            self.budget.exhausted = True
            return ProviderFailure(
                "daily_quota",
                "Groq's free quota is unavailable or exhausted",
                attempted=True,
            )
        if status == 401:
            return ProviderFailure(
                "authentication", "Groq rejected the credentials", attempted=True
            )
        if status == 404 or code in {
            "model_not_found",
            "model_decommissioned",
            "unsupported_model",
        }:
            return ProviderFailure(
                "model_unavailable",
                "The configured Groq model is unavailable",
                attempted=True,
            )
        if status == 403:
            return ProviderFailure(
                "permission", "Groq denied the requested operation", attempted=True
            )
        if status in {408, 409, 429} or status >= 500:
            kind = "rate_limit" if status == 429 else "temporary_api_error"
            return ProviderFailure(
                kind, f"Groq returned HTTP {status}", retry=True, attempted=True
            )
        return ProviderFailure(
            "api_request",
            f"Groq rejected the request with HTTP {status}",
            attempted=True,
        )

    def complete(
        self, request: ChatRequest, *, deadline: float | None = None
    ) -> tuple[str, dict]:
        if request.model not in FREE_MODELS:
            raise ProviderFailure(
                "unsupported_model",
                "Choose a configured Groq Free Plan model with strict schema support",
            )
        reservation = self.budget.reserve(request.reserved_tokens, deadline=deadline)
        options = {}
        if deadline is not None:
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise ProviderFailure(
                    "deadline", "The domain deadline elapsed before inference"
                )
            options["timeout"] = min(remaining, self.http.timeout.read or remaining)
        request_started = perf_counter()
        try:
            raw = self.client.chat.completions.with_raw_response.create(
                model=request.model,
                messages=request.messages,
                response_format=request.response_format,
                max_completion_tokens=request.max_completion_tokens,
                reasoning_effort="low",
                extra_body={"include_reasoning": False},
                **options,
            )
        except APITimeoutError as exc:
            raise ProviderFailure(
                "timeout", "The Groq request timed out", retry=True, attempted=True
            ) from exc
        except APIConnectionError as exc:
            raise ProviderFailure(
                "connection",
                "Could not connect to GroqCloud",
                retry=True,
                attempted=True,
            ) from exc
        except APIStatusError as exc:
            raise self._api_failure(exc) from exc
        except OpenAIError as exc:
            raise ProviderFailure(
                "api_request",
                "The SDK could not complete the Groq request",
                attempted=True,
            ) from exc
        finally:
            self.budget.telemetry["provider_request"] += (
                perf_counter() - request_started
            )

        self.budget.observe(raw.headers)
        try:
            data = raw.http_response.json()
            if not isinstance(data, dict):
                raise ValueError("invalid chat response")
        except ValueError as exc:
            raise ProviderFailure(
                "invalid_response",
                "Groq returned an invalid response envelope",
                retry=True,
                attempted=True,
            ) from exc
        usage = _usage(data)
        reported = data.get("usage")
        if isinstance(reported, dict):
            parts = [reported.get(key) for key in ("prompt_time", "completion_time")]
            if all(
                type(part) in {int, float} and isfinite(part) and part >= 0
                for part in parts
            ):
                self.budget.telemetry["reported_processing"] += sum(parts)
                self.budget.telemetry["processing_reports"] += 1
        total = usage["total_tokens"]
        if type(total) is int and total >= 0:
            reservation.tokens = total
        choices = data.get("choices")
        choice = (
            choices[0]
            if isinstance(choices, list)
            and len(choices) == 1
            and isinstance(choices[0], dict)
            else {}
        )
        message = choice.get("message")
        message = message if isinstance(message, dict) else {}
        reason = choice.get("finish_reason")
        if message.get("refusal") or reason == "content_filter":
            raise ProviderFailure(
                "refusal",
                "The model refused the structured extraction",
                attempted=True,
                usage=usage,
            )
        if reason == "length":
            raise ProviderFailure(
                "incomplete",
                "The completion reached its token limit",
                attempted=True,
                usage=usage,
            )
        if (
            reason != "stop"
            or not isinstance(message.get("content"), str)
            or not message["content"].strip()
        ):
            raise ProviderFailure(
                "invalid_response",
                "Groq returned no completed structured message",
                retry=True,
                attempted=True,
                usage=usage,
            )
        return message["content"], usage
