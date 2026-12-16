"""Tests for Groq request retries and API error handling."""

from __future__ import annotations

from unittest.mock import MagicMock, call, patch

import groq
import pytest
from httpx import Request, Response

import llm_client
from llm_client import LLMResponseError


def rate_limit_error(retry_after: str | None = None) -> groq.RateLimitError:
    headers = {"retry-after": retry_after} if retry_after is not None else {}
    response = Response(
        status_code=429,
        headers=headers,
        request=Request("POST", "https://api.groq.com/openai/v1/chat/completions"),
    )
    return groq.RateLimitError("rate limit reached", response=response, body=None)


@pytest.mark.parametrize(
    ("max_tokens", "expected_tokens"),
    [(None, 3000), (1000, 1000)],
)
def test_call_llm_json_sets_completion_token_limit(
    monkeypatch,
    max_tokens: int | None,
    expected_tokens: int,
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    client = MagicMock()
    client.chat.completions.create.return_value.choices[0].message.content = '{"ok": true}'

    with patch("llm_client.Groq", return_value=client):
        if max_tokens is None:
            result = llm_client.call_llm_json("system", "user")
        else:
            result = llm_client.call_llm_json("system", "user", max_tokens=max_tokens)

    assert result == {"ok": True}
    assert client.chat.completions.create.call_args.kwargs["max_completion_tokens"] == expected_tokens


def test_rate_limit_retry_uses_retry_after_header(capsys) -> None:
    client = MagicMock()
    client.chat.completions.create.side_effect = [
        rate_limit_error("7"),
        {"choices": []},
    ]

    with patch("llm_client.time.sleep") as mock_sleep:
        result = llm_client._create_completion(client, {"model": "test"})

    assert result == {"choices": []}
    assert client.chat.completions.create.call_count == 2
    mock_sleep.assert_called_once_with(7.0)
    assert "Rate limit hit, waiting 7s..." in capsys.readouterr().out


def test_rate_limit_retry_defaults_to_sixty_seconds(capsys) -> None:
    client = MagicMock()
    client.chat.completions.create.side_effect = [
        rate_limit_error(),
        {"choices": []},
    ]

    with patch("llm_client.time.sleep") as mock_sleep:
        llm_client._create_completion(client, {"model": "test"})

    mock_sleep.assert_called_once_with(60.0)
    assert "Rate limit hit, waiting 60s..." in capsys.readouterr().out


def test_rate_limit_exhaustion_preserves_clear_error(monkeypatch, capsys) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    client = MagicMock()
    client.chat.completions.create.side_effect = [rate_limit_error()] * 3

    with (
        patch("llm_client.Groq", return_value=client),
        patch("llm_client.time.sleep") as mock_sleep,
        pytest.raises(LLMResponseError, match="Groq rate limit reached \\(HTTP 429\\)"),
    ):
        llm_client.call_llm_json("system", "user")

    assert client.chat.completions.create.call_count == 3
    assert mock_sleep.call_args_list == [call(60.0), call(60.0)]
    assert capsys.readouterr().out.count("Rate limit hit, waiting 60s...") == 2
