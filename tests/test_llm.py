from __future__ import annotations

import http.client
import io
import json
import urllib.error
from pathlib import Path

import pytest

from rag_eval_bench.llm import LLMError, PolzaClient, read_env_file


class FakeResponse:
    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def read(self) -> bytes:
        return json.dumps(self._payload).encode("utf-8")

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *args: object) -> bool:
        return False


class FakeOpener:
    def __init__(self, outcomes: list[object]) -> None:
        self._outcomes = list(outcomes)
        self.requests: list[urllib.request.Request] = []
        self.timeouts: list[float | None] = []

    def __call__(self, request: urllib.request.Request, timeout: float | None = None) -> object:
        self.requests.append(request)
        self.timeouts.append(timeout)
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _payload(text: str = '{"ok": true}', cost: float = 0.0012) -> dict:
    return {
        "model": "openai/gpt-4o-mini",
        "choices": [{"message": {"role": "assistant", "content": text}}],
        "usage": {
            "prompt_tokens": 16,
            "completion_tokens": 5,
            "cost_rub": cost,
        },
    }


def _http_error(code: int, message: str) -> urllib.error.HTTPError:
    body = json.dumps({"error": {"message": message}}).encode("utf-8")
    return urllib.error.HTTPError(
        "https://polza.ai/api/v1/chat/completions",
        code,
        message,
        hdrs=None,
        fp=io.BytesIO(body),
    )


def build_client(opener: FakeOpener, **kwargs: object) -> PolzaClient:
    return PolzaClient("test-key", opener=opener, sleep=lambda _: None, **kwargs)


def test_complete_parses_content_usage_and_cost() -> None:
    opener = FakeOpener([FakeResponse(_payload(cost=0.0042))])
    client = build_client(opener)

    completion = client.complete([{"role": "user", "content": "hi"}], model="openai/gpt-4o-mini")

    assert completion.text == '{"ok": true}'
    assert completion.prompt_tokens == 16
    assert completion.completion_tokens == 5
    assert completion.cost_rub == pytest.approx(0.0042)
    assert completion.model == "openai/gpt-4o-mini"


def test_json_mode_and_headers_are_sent() -> None:
    opener = FakeOpener([FakeResponse(_payload())])
    client = build_client(opener)

    client.complete(
        [{"role": "user", "content": "hi"}],
        model="openai/gpt-4o-mini",
        json_mode=True,
        max_tokens=64,
    )

    request = opener.requests[0]
    body = json.loads(request.data.decode("utf-8"))
    assert body["response_format"] == {"type": "json_object"}
    assert body["max_tokens"] == 64
    assert request.get_header("Authorization") == "Bearer test-key"
    assert opener.timeouts[0] == 90


def test_retries_on_rate_limit_then_succeeds() -> None:
    opener = FakeOpener([_http_error(429, "slow down"), FakeResponse(_payload())])
    client = build_client(opener)

    completion = client.complete([{"role": "user", "content": "hi"}], model="m")

    assert completion.text == '{"ok": true}'
    assert len(opener.requests) == 2


def test_client_errors_are_not_retried() -> None:
    opener = FakeOpener([_http_error(400, "bad request")])
    client = build_client(opener)

    with pytest.raises(LLMError, match="bad request"):
        client.complete([{"role": "user", "content": "hi"}], model="m")
    assert len(opener.requests) == 1


def test_network_error_is_retried_and_reported() -> None:
    opener = FakeOpener([urllib.error.URLError("down")] * 3)
    client = build_client(opener, attempts=3)

    with pytest.raises(LLMError, match="network error"):
        client.complete([{"role": "user", "content": "hi"}], model="m")
    assert len(opener.requests) == 3


def test_empty_key_is_rejected() -> None:
    with pytest.raises(LLMError, match="API key"):
        PolzaClient("")


def test_read_env_file_ignores_comments_and_quotes(tmp_path: Path) -> None:
    path = tmp_path / ".env"
    path.write_text(
        "# comment\nPOLZA_API_KEY='secret'\nEMPTY=\nBAD_LINE\n",
        encoding="utf-8",
    )

    values = read_env_file(path)

    assert values == {"POLZA_API_KEY": "secret", "EMPTY": ""}


def test_from_env_prefers_process_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / ".env"
    path.write_text("POLZA_API_KEY=from-file\n", encoding="utf-8")
    monkeypatch.setenv("POLZA_API_KEY", "from-env")

    client = PolzaClient.from_env(path)

    assert client._api_key == "from-env"


def test_dropped_connection_is_retried() -> None:
    opener = FakeOpener([http.client.RemoteDisconnected("closed"), FakeResponse(_payload())])
    client = build_client(opener)

    completion = client.complete([{"role": "user", "content": "hi"}], model="m")

    assert completion.text == '{"ok": true}'
    assert len(opener.requests) == 2
