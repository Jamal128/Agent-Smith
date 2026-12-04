import os
import time
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
import httpx
from dotenv import load_dotenv


@dataclass
class LLMResponse:
    """Normalized response returned by LLMClient.generate()."""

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
    """Map a provider base URL to candidate environment variable prefixes."""
    url = api_url.lower()
    mapping = [
        ("openrouter.ai", ["OPENROUTER_API_KEY"]),
        ("groq.com", ["GROQ_API_KEY"]),
        ("generativelanguage.googleapis.com", ["GEMINI_API_KEY", "GOOGLE_API_KEY"]),
        ("mistral.ai", ["MISTRAL_API_KEY"]),
        ("together.xyz", ["TOGETHER_API_KEY"]),
        ("fireworks.ai", ["FIREWORKS_API_KEY"]),
        ("perplexity.ai", ["PERPLEXITY_API_KEY"]),
        ("anyscale.com", ["ANYSCALE_API_KEY"]),
        ("openai.com", ["OPENAI_API_KEY"]),
    ]
    for domain, prefixes in mapping:
        if domain in url:
            return prefixes + ["LLM_API_KEY"]
    return ["LLM_API_KEY", "OPENROUTER_API_KEY", "OPENAI_API_KEY"]


def load_api_keys_for_url(api_url: str, env_file: Optional[str] = None) -> List[str]:
    """Load and deduplicate one or multiple API keys for the given provider URL."""
    if env_file:
        load_dotenv(env_file, override=True)
    else:
        load_dotenv(override=False)

    prefixes = _infer_env_prefixes(api_url)
    keys: List[str] = []

    for prefix in prefixes:
        # 1. Standard or comma-separated variable (e.g., GROQ_API_KEY="k1,k2")
        raw = os.getenv(prefix, "").strip()
        if raw:
            for item in raw.split(","):
                cleaned = item.strip()
                if cleaned and cleaned not in keys:
                    keys.append(cleaned)

        # 2. Numbered variables (e.g., GROQ_API_KEY_1, GROQ_API_KEY_2, ...)
        for idx in range(1, 21):
            numbered = os.getenv(f"{prefix}_{idx}", "").strip()
            if numbered and numbered not in keys:
                keys.append(numbered)

        if keys:
            break

    return keys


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

        self.api_keys = api_keys if api_keys is not None else load_api_keys_for_url(self.api_url, env_file)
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
            payload["stop"] = stops[:4]  # Most providers cap stop sequences at 4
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
            # Optional recommended headers for OpenRouter ranking/routing
            if "openrouter.ai" in self.api_url.lower():
                headers["HTTP-Referer"] = "https://github.com/42-agent-smith"
                headers["X-Title"] = "Agent Smith"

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
                else:
                    # Non-retryable client error (e.g., 400 invalid model or context length exceeded)
                    raise LLMClientError(
                        f"Non-retryable HTTP {response.status_code} from {endpoint}: {response.text[:400]}"
                    )

            except (httpx.TimeoutException, httpx.NetworkError, ValueError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"

            if attempt < self.max_retries:
                retries += 1
                # If we haven't cycled through all available keys yet, rotate immediately with minimal delay;
                # once all keys have been tried, back off exponentially with jitter.
                cycle = attempt // max(1, len(self.api_keys))
                backoff = min(15.0, (0.5 * (2**cycle)) + random.uniform(0.05, 0.3))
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