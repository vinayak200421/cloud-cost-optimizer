"""Groq-backed JSON response helper for the cloud cost optimizer."""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any

from dotenv import load_dotenv
import groq
from groq import Groq
from jsonschema import ValidationError, validate


class LLMResponseError(RuntimeError):
    """Raised when the LLM cannot provide a usable, valid JSON response."""


def _strip_code_fence(text: str) -> str:
    """Remove a Markdown code fence and surrounding whitespace."""
    stripped = text.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", stripped, flags=re.DOTALL | re.IGNORECASE)
    return fenced.group(1).strip() if fenced else stripped


def _parse_json(text: str) -> dict[str, Any] | list[Any]:
    """Parse strict JSON, allowing surrounding text to be ignored safely."""
    if not isinstance(text, str):
        raise json.JSONDecodeError("LLM response must be text", "", 0)
    candidate = _strip_code_fence(text)

    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        start_positions = [position for position in (candidate.find("{"), candidate.find("[")) if position >= 0]
        if not start_positions:
            raise

        for start in sorted(start_positions):
            try:
                parsed, _ = decoder.raw_decode(candidate[start:])
                break
            except json.JSONDecodeError:
                continue
        else:
            raise

    if not isinstance(parsed, (dict, list)):
        raise json.JSONDecodeError("Expected a JSON object or array", candidate, 0)
    return parsed


def _validate_response(value: dict[str, Any] | list[Any], schema: dict[str, Any] | None) -> None:
    """Validate an LLM response against a JSON Schema."""
    if schema is None:
        return

    try:
        validate(instance=value, schema=schema)
    except ValidationError as exc:
        location = ".".join(str(part) for part in exc.absolute_path) or "root"
        raise ValueError(f"schema validation failed at {location}: {exc.message}") from exc


def _format_api_error(exc: Exception) -> str:
    """Convert common Groq SDK failures into clear CLI-safe messages."""
    if isinstance(exc, groq.APITimeoutError):
        return "Groq request timed out. Try again."
    if isinstance(exc, groq.RateLimitError):
        return "Groq rate limit reached (HTTP 429). Wait a minute and retry."
    if isinstance(exc, groq.AuthenticationError):
        return "Groq authentication failed (HTTP 401). Check GROQ_API_KEY in .env."
    if isinstance(exc, groq.APIConnectionError):
        return "Could not connect to Groq. Check your internet connection."
    return f"Groq request failed: {exc}"


def _create_completion(client: Groq, request: dict[str, Any]) -> Any:
    """Retry rate-limited Groq requests up to three total attempts."""
    for attempt in range(3):
        try:
            return client.chat.completions.create(**request)
        except groq.RateLimitError as exc:
            if attempt == 2:
                raise

            response = getattr(exc, "response", None)
            headers = getattr(response, "headers", {})
            retry_after = headers.get("retry-after") if headers else None
            try:
                wait_seconds = max(0.0, float(retry_after)) if retry_after is not None else 60.0
            except (TypeError, ValueError):
                wait_seconds = 60.0
            print(f"Rate limit hit, waiting {wait_seconds:g}s...")
            time.sleep(wait_seconds)


def call_llm_json(
    system_prompt: str,
    user_prompt: str,
    schema: dict[str, Any] | None = None,
    max_retries: int = 1,
    max_tokens: int = 3000,
) -> dict[str, Any] | list[Any]:
    """Call Groq and return strict JSON validated against an optional schema.

    The LLM is called once, then retried at most once with an error-aware stricter
    prompt if JSON parsing or schema validation fails.
    """
    load_dotenv()

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise LLMResponseError("GROQ_API_KEY is missing. Set it in .env before running this tool.")

    model = os.getenv("LLM_MODEL", "openai/gpt-oss-20b")
    client = Groq(api_key=api_key, timeout=60)
    # The public contract allows at most one retry, regardless of a larger caller value.
    retries = max(0, min(max_retries, 1))

    current_system_prompt = system_prompt
    last_error: Exception | None = None
    reasoning_effort_enabled = True

    for attempt in range(retries + 1):
        try:
            request: dict[str, Any] = {
                "model": model,
                "messages": [
                    {"role": "system", "content": current_system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.2,
                "response_format": {"type": "json_object"},
                "max_completion_tokens": max_tokens,
            }
            if reasoning_effort_enabled:
                request["reasoning_effort"] = "low"

            response = _create_completion(client, request)
            content = response.choices[0].message.content
            if not content:
                raise json.JSONDecodeError("LLM returned an empty response", "", 0)

            parsed = _parse_json(content)
            _validate_response(parsed, schema)
            return parsed

        except LLMResponseError:
            raise
        except (json.JSONDecodeError, ValueError) as exc:
            last_error = exc
            if attempt < retries:
                current_system_prompt = (
                    f"{system_prompt}\n\n"
                    "Your previous response was invalid. Return only corrected JSON. "
                    f"Validation error: {exc}."
                )
                continue
            raise LLMResponseError(
                f"LLM returned invalid JSON or JSON Schema data after retry: {exc}"
            ) from exc
        except Exception as exc:
            error_text = str(exc)
            if attempt < retries and "json_validate_failed" in error_text:
                last_error = exc
                current_system_prompt = (
                    f"{system_prompt}\n\n"
                    "The previous response failed Groq JSON validation. Return only a complete JSON object "
                    "that strictly matches the requested structure."
                )
                continue
            if attempt < retries and "reasoning_effort" in error_text.lower():
                last_error = exc
                reasoning_effort_enabled = False
                continue
            raise LLMResponseError(_format_api_error(exc)) from exc

    raise LLMResponseError(
        f"LLM returned invalid JSON or JSON Schema data after retry: {last_error}"
    )
