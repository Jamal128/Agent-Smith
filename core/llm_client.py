"""Multi-provider OpenAI-compatible HTTP client with key rotation and smart rate-limit backoff."""

from __future__ import annotations

import os
import random
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import httpx
from dotenv import load_dotenv

_RETRY_IN_SECONDS_RE = re.compile(r"try again in\s+([0-9]+(?:\.[0-9]+)?)\s*s", re.IGNORECASE)


@dataclass
class LLMResponse:
    """Normalized response returned by :meth:`LLMClient.generate`."""

    content: str
    input_tokens: int
    output_tokens: int
    request_time_ms: float
    retries: int
    api_url: str
    model_name: str
    finish_reason: str = ""


class LLMClientError(Exception):
    """Raised when all API keys and retries are exhausted."""


def _infer_env_prefixes(api_url: str) -> List[str]:
    """Map a provider base URL to its expected environment variable names."""
    url = api_url.lower()
    mapping = [
        ("openrouter.ai", ["OPENROUTER_API_KEY_1", "OPENROUTER_API_KEY_2"]),
        ("groq.com", ["GROQ_API_KEY"]),
        ("generativelanguage.googleapis.com", ["GEMINI_API_KEY", "GOOGLE_API_KEY"]),
        ("mistral.ai", ["MISTRAL_API_KEY"]),
        ("cohere.com", ["COHERE_API_KEY"]),
        ("cohere.ai", ["COHERE_API_KEY"]),
        ("together.xyz", ["TOGETHER_API_KEY"]),
        ("fireworks.ai", ["FIREWORKS_API_KEY"]),
        ("perplexity.ai", ["PERPLEXITY_API_KEY"]),
        ("anyscale.com", ["ANYSCALE_API_KEY"]),
        ("openai.com", ["OPENAI_API_KEY"]),
    ]
    for domain, prefixes in mapping:
        if domain in url:
            return prefixes + ["LLM_API_KEY"]
    return ["LLM_API_KEY"]


def load_api_keys_for_url(api_url: str, env_file: Optional[str] = None) -> List[str]:
    """Load and deduplicate one or multiple API keys for the given provider URL.

    Supports both comma-separated values (``KEY="k1,k2"``) and numbered
    variables (``KEY_1``, ``KEY_2``, ..., ``KEY_20``).
    """
    if env_file:
        load_dotenv(env_file, override=True)
    else:
        load_dotenv(override=True)

    prefixes = _infer_env_prefixes(api_url)
    keys: List[str] = []

    for prefix in prefixes:
        raw = os.getenv(prefix, "").strip()
        if raw:
            for item in raw.split(","):
                cleaned = item.strip().strip('"').strip("'")
                if cleaned and cleaned not in keys:
                    keys.append(cleaned)

        for idx in range(1, 21):
            numbered = os.getenv(f"{prefix}_{idx}", "").strip().strip('"').strip("'")
            if numbered and numbered not in keys:
                keys.append(numbered)

        if keys:
            break

    return keys


def _parse_retry_delay(response: httpx.Response) -> Optional[float]:
    """Extract server-suggested wait seconds from ``Retry-After`` header or error body."""
    retry_after = response.headers.get("retry-after", "").strip()
    if retry_after:
        try:
            return max(0.5, float(retry_after))
        except ValueError:
            pass

    match = _RETRY_IN_SECONDS_RE.search(response.text)
    if match:
        try:
            return max(0.5, float(match.group(1)))
        except ValueError:
            pass
    return None


class LLMClient:
    """Multi-provider OpenAI-compatible HTTP client with token rotation and retry tracking."""

    DEFAULT_STOP_SEQUENCES = ["<end_code>", "</tool_call>", "</invoke>"]
    RETRYABLE_STATUS_CODES = {402, 403, 408, 429, 500, 502, 503, 504}

    def __init__(
        self,
        api_url: str,
        model_name: str,
        api_keys: Optional[List[str]] = None,
        env_file: Optional[str] = None,
        timeout_seconds: float = 60.0,
        max_retries: int = 6,
        temperature: float = 0.0,
    ) -> None:
        self.api_url = api_url.rstrip("/")
        self.model_name = model_name
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.temperature = temperature

        self.api_keys = (
            api_keys if api_keys is not None else load_api_keys_for_url(self.api_url, env_file)
        )
        if not self.api_keys:
            prefixes = ", ".join(_infer_env_prefixes(self.api_url))
            raise ValueError(
                f"No API keys found for '{self.api_url}'. Set one of [{prefixes}] in your environment or .env file."
            )

        self._key_index = 0
        self._client = httpx.Client(timeout=httpx.Timeout(timeout_seconds))

    def _next_key(self) -> str:
        """Return the current API key and advance the round-robin pointer."""
        key = self.api_keys[self._key_index % len(self.api_keys)]
        self._key_index += 1
        return key

    def generate(
        self,
        messages: List[Dict[str, str]],
        stop_sequences: Optional[List[str]] = None,
        max_tokens: Optional[int] = None,
    ) -> LLMResponse:
        """Send a chat completion request, rotating keys and retrying on rate/transient errors."""
        endpoint = f"{self.api_url}/chat/completions"
        stops = stop_sequences if stop_sequences is not None else self.DEFAULT_STOP_SEQUENCES

        payload: Dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "temperature": self.temperature,
        }
        if stops:
            payload["stop"] = stops[:4]
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens

        retries = 0
        last_error = "Unknown error"
        start_time = time.perf_counter()

        for attempt in range(self.max_retries + 1):
            api_key = self._next_key()
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }
            if "openrouter.ai" in self.api_url.lower():
                headers["HTTP-Referer"] = "https://github.com/42-agent-smith"
                headers["X-Title"] = "Agent Smith"

            suggested_wait: Optional[float] = None
            try:
                response = self._client.post(endpoint, headers=headers, json=payload)

                if response.status_code == 200:
                    data = response.json()
                    choices = data.get("choices") or []
                    if not choices:
                        last_error = f"Empty 'choices' in provider response: {data}"
                    else:
                        choice = choices[0]
                        content = (choice.get("message") or {}).get("content") or ""
                        finish_reason = choice.get("finish_reason") or ""
                        usage = data.get("usage") or {}
                        input_tokens = int(usage.get("prompt_tokens", 0))
                        output_tokens = int(usage.get("completion_tokens", 0))
                        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

                        return LLMResponse(
                            content=content,
                            input_tokens=input_tokens,
                            output_tokens=output_tokens,
                            request_time_ms=round(elapsed_ms, 2),
                            retries=retries,
                            api_url=self.api_url,
                            model_name=self.model_name,
                            finish_reason=finish_reason,
                        )

                elif response.status_code in self.RETRYABLE_STATUS_CODES:
                    last_error = f"HTTP {response.status_code}: {response.text[:300]}"
                    suggested_wait = _parse_retry_delay(response)
                else:
                    raise LLMClientError(
                        f"Non-retryable HTTP {response.status_code} from {endpoint}: {response.text[:400]}"
                    )

            except (httpx.TimeoutException, httpx.NetworkError, ValueError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"

            if attempt < self.max_retries:
                retries += 1
                num_keys = max(1, len(self.api_keys))
                # Rotate immediately if another unused key is available; once all keys
                # have been tried in a cycle, honor the server's Retry-After window.
                if attempt + 1 < num_keys:
                    backoff = random.uniform(0.1, 0.35)
                elif suggested_wait is not None:
                    backoff = min(30.0, suggested_wait + random.uniform(0.3, 0.8))
                else:
                    cycle = attempt // num_keys
                    backoff = min(20.0, (1.0 * (2**cycle)) + random.uniform(0.1, 0.5))
                time.sleep(backoff)

        raise LLMClientError(
            f"Failed after {retries} retries against {endpoint} ({self.model_name}). Last error: {last_error}"
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "LLMClient":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
