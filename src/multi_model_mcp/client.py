"""LiteLLM async wrapper with retry, timeout, and key sanitization."""

from __future__ import annotations

import asyncio
import re
import time
from typing import Any, Optional

import litellm
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from .config import ModelConfig, get_api_key

# Drop unsupported params silently instead of erroring
litellm.drop_params = True
# Suppress litellm's own verbose logging
litellm.set_verbose = False


_API_KEY_PATTERN = re.compile(
    r"(sk-[A-Za-z0-9\-_]{10,}|gsk_[A-Za-z0-9]{10,}|AIza[A-Za-z0-9_\-]{35,})"
)


def _sanitize(text: str) -> str:
    return _API_KEY_PATTERN.sub("[REDACTED]", text)


class ModelCallError(Exception):
    def __init__(self, alias: str, message: str):
        super().__init__(message)
        self.alias = alias
        self.message = _sanitize(message)


async def call_model(
    alias: str,
    model_cfg: ModelConfig,
    messages: list[dict[str, str]],
    temperature: float = 0.7,
    max_tokens: int = 4096,
) -> dict[str, Any]:
    """Call a model via LiteLLM. Returns a response dict on success, raises ModelCallError on failure."""
    kwargs: dict[str, Any] = {
        "model": model_cfg.litellm_model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "timeout": model_cfg.timeout,
        "num_retries": 0,  # we handle retries via tenacity
    }

    api_key = get_api_key(model_cfg)
    if api_key:
        kwargs["api_key"] = api_key

    if model_cfg.api_base:
        kwargs["api_base"] = model_cfg.api_base

    retryable = (
        litellm.exceptions.RateLimitError,
        litellm.exceptions.ServiceUnavailableError,
        litellm.exceptions.Timeout,
        asyncio.TimeoutError,
    )

    try:
        start = time.monotonic()
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(model_cfg.max_retries + 1),
            wait=wait_exponential(multiplier=1, min=1, max=10),
            retry=retry_if_exception_type(retryable),
            reraise=True,
        ):
            with attempt:
                response = await litellm.acompletion(**kwargs)

        latency = round(time.monotonic() - start, 3)
    except Exception as exc:
        raise ModelCallError(alias, str(exc)) from exc

    choice = response.choices[0]
    content = (choice.message.content or "").strip()
    usage = getattr(response, "usage", None)

    return {
        "content": content,
        "alias": alias,
        "litellm_model": model_cfg.litellm_model,
        "latency_seconds": latency,
        "usage": {
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
            "total_tokens": getattr(usage, "total_tokens", None),
        } if usage else None,
    }


async def call_model_safe(
    alias: str,
    model_cfg: ModelConfig,
    messages: list[dict[str, str]],
    temperature: float = 0.7,
    max_tokens: int = 4096,
) -> dict[str, Any]:
    """Like call_model but never raises — returns an error dict instead."""
    try:
        return await call_model(alias, model_cfg, messages, temperature, max_tokens)
    except ModelCallError as exc:
        return {
            "alias": alias,
            "litellm_model": model_cfg.litellm_model,
            "error": exc.message,
            "content": None,
        }
    except Exception as exc:
        return {
            "alias": alias,
            "litellm_model": model_cfg.litellm_model,
            "error": _sanitize(str(exc)),
            "content": None,
        }
