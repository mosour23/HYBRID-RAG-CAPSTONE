"""One streamed Groq call, shared by both pipelines.

Waiting for a rate limit is not part of a system's speed, so retries happen here:
the timer restarts on every attempt and the time spent waiting is returned
separately, to be left out of the latency figures.
"""
from __future__ import annotations

import os
import time
from typing import NamedTuple

# Groq retired llama-3.1-8b-instant (the thesis model) on 16 August 2026 and names
# this model as its replacement: https://console.groq.com/docs/deprecations
DEFAULT_MODEL = "openai/gpt-oss-20b"


class DailyLimitReached(RuntimeError):
    """The rate limit resets too far ahead to wait for it."""


class ChatResult(NamedTuple):
    text: str
    ttft: float  # seconds to the first answer token of the successful attempt
    usage: dict[str, int]
    waited: float  # seconds lost to failed attempts and rate-limit waits


def empty_usage() -> dict[str, int]:
    return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


def model_name() -> str:
    return os.getenv("GROQ_MODEL") or DEFAULT_MODEL


def make_client(groq_class, api_key: str):
    # Retries are handled in stream_chat, so the SDK must not add hidden ones.
    # GROQ_BASE_URL (read by the SDK) can point to a local server with the same API.
    return groq_class(api_key=api_key, max_retries=0, timeout=float(os.getenv("GROQ_TIMEOUT", "120")))


def _retry_delay(error, attempt: int) -> float:
    response = getattr(error, "response", None)
    try:
        return float(response.headers["retry-after"]) + 1
    except (AttributeError, KeyError, TypeError, ValueError):
        return min(2 ** attempt, 30)


def stream_chat(client, model: str, messages: list[dict]) -> ChatResult:
    max_retries = int(os.getenv("GROQ_MAX_RETRIES", "8"))
    max_wait = float(os.getenv("GROQ_MAX_WAIT", "120"))
    options = {}
    if "gpt-oss" in model:
        # These models reason before they answer; "low" is the closest to the
        # thesis model, which did not.
        options["reasoning_effort"] = os.getenv("GROQ_REASONING_EFFORT") or "low"
    if os.getenv("LOCAL_LLM"):
        # llama.cpp reports token counts only when asked; Groq always does (x_groq).
        options["extra_body"] = {"stream_options": {"include_usage": True}}

    first_start = time.perf_counter()
    for attempt in range(max_retries + 1):
        start = time.perf_counter()
        try:
            text, ttft, usage = "", None, empty_usage()
            stream = client.chat.completions.create(
                model=model, messages=messages, stream=True,
                temperature=0.0,  # greedy decoding for the paper runs
                **options)
            for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    if ttft is None:
                        ttft = time.perf_counter() - start
                    text += chunk.choices[0].delta.content
                reported = (getattr(getattr(chunk, "x_groq", None), "usage", None)
                            or getattr(chunk, "usage", None))
                if reported is not None:
                    usage = {key: getattr(reported, key) for key in usage}
            return ChatResult(text, ttft or 0.0, usage, start - first_start)
        except Exception as error:
            status = getattr(error, "status_code", None)
            connection_lost = type(error).__name__ in ("APIConnectionError", "APITimeoutError")
            if not (status in (408, 429) or (status or 0) >= 500 or connection_lost):
                raise
            delay = _retry_delay(error, attempt)
            if status == 429 and delay > max_wait:
                raise DailyLimitReached(str(error)) from error
            if attempt == max_retries:
                raise
            print(f"  waiting {delay:.0f}s before retrying ({type(error).__name__})")
            time.sleep(delay)
