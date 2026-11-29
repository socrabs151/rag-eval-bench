from __future__ import annotations

import http.client
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

DEFAULT_BASE_URL = "https://polza.ai/api"
DEFAULT_TIMEOUT_SECONDS = 90
DEFAULT_ATTEMPTS = 5
RETRY_STATUSES = {408, 409, 425, 429, 500, 502, 503, 504}


class LLMError(RuntimeError):
    """Raised when a chat completion cannot be obtained."""


@dataclass(frozen=True)
class Completion:
    text: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    cost_rub: float


class ChatModel(Protocol):
    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 300,
        json_mode: bool = False,
    ) -> Completion: ...


class PolzaClient:
    """Minimal client for the OpenAI-compatible polza.ai endpoint."""

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        attempts: int = DEFAULT_ATTEMPTS,
        opener: Any = urllib.request.urlopen,
        sleep: Any = time.sleep,
    ) -> None:
        if not api_key:
            raise LLMError("empty API key")
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._attempts = attempts
        self._opener = opener
        self._sleep = sleep

    @classmethod
    def from_env(cls, path: Path | str = ".env") -> PolzaClient:
        values = read_env_file(path)
        key = os.environ.get("POLZA_API_KEY") or values.get("POLZA_API_KEY", "")
        base = os.environ.get("POLZA_BASE_URL") or values.get("POLZA_BASE_URL", DEFAULT_BASE_URL)
        return cls(key, base_url=base)

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 300,
        json_mode: bool = False,
    ) -> Completion:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        url = f"{self._base_url}/v1/chat/completions"
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        last_error: str = ""
        for attempt in range(1, self._attempts + 1):
            request = urllib.request.Request(
                url,
                data=body,
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                },
                method="POST",
            )
            try:
                with self._opener(request, timeout=self._timeout) as response:
                    data = json.loads(response.read().decode("utf-8"))
                return _to_completion(data, model)
            except urllib.error.HTTPError as error:
                last_error = _describe_http_error(error)
                if error.code not in RETRY_STATUSES or attempt == self._attempts:
                    raise LLMError(f"{error.code}: {last_error}") from error
            except (
                urllib.error.URLError,
                TimeoutError,
                ConnectionError,
                http.client.HTTPException,
            ) as error:
                last_error = str(error)
                if attempt == self._attempts:
                    raise LLMError(f"network error: {last_error}") from error
            self._sleep(min(2**attempt, 15))
        raise LLMError(f"no completion after {self._attempts} attempts: {last_error}")


def _to_completion(data: dict[str, Any], fallback_model: str) -> Completion:
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as error:
        raise LLMError(f"unexpected response shape: {data}") from error
    usage = data.get("usage") or {}
    return Completion(
        text=content or "",
        model=data.get("model") or fallback_model,
        prompt_tokens=int(usage.get("prompt_tokens") or 0),
        completion_tokens=int(usage.get("completion_tokens") or 0),
        cost_rub=float(usage.get("cost_rub") or 0.0),
    )


def _describe_http_error(error: urllib.error.HTTPError) -> str:
    try:
        raw = error.read().decode("utf-8", errors="replace")
    except Exception:  # pragma: no cover - defensive
        return error.reason or "http error"
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return raw[:500]
    message = (payload.get("error") or {}).get("message") or payload.get("message")
    return message or raw[:500]


def read_env_file(path: Path | str) -> dict[str, str]:
    """Read KEY=VALUE pairs from a dotenv file without overriding the process env."""

    file = Path(path)
    if not file.is_file():
        return {}
    values: dict[str, str] = {}
    for line in file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            values[key] = urllib.parse.unquote(value)
    return values
