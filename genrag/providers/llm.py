"""Configurable async/sync LLM provider abstraction with token & latency tracking."""

from __future__ import annotations

import asyncio
import json
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, AsyncIterator, Callable, Dict, List, Optional

from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from genrag.core.config import GenRAGSettings, get_settings
from genrag.core.exceptions import ConfigurationError, ProviderError
from genrag.core.logging import UsageTracker, get_logger

logger = get_logger(__name__)


@dataclass
class LLMResult:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model: str = ""
    latency_ms: float = 0.0


def extract_json_payload(raw_text: str) -> Any:
    """Safely extracts JSON object or array from model output, stripping Markdown fences."""
    cleaned = (raw_text or "").strip()
    if not cleaned:
        raise ProviderError("Model returned empty JSON output.")

    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned, re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        obj_start = cleaned.find("{")
        arr_start = cleaned.find("[")
        candidates = [idx for idx in (obj_start, arr_start) if idx != -1]
        if candidates:
            start = min(candidates)
            end = max(cleaned.rfind("}"), cleaned.rfind("]"))
            if end > start:
                try:
                    return json.loads(cleaned[start : end + 1])
                except json.JSONDecodeError as exc:
                    raise ProviderError(f"Invalid JSON from LLM: {exc}") from exc
        raise ProviderError(f"Could not parse JSON from LLM output: {cleaned[:200]}")


class LLMProvider(ABC):
    """Abstract base interface for LLM providers."""

    model_name: str

    @abstractmethod
    async def agenerate(
        self,
        messages: List[Dict[str, str]],
        *,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        json_mode: bool = False,
        tracker: Optional[UsageTracker] = None,
        stage: Optional[str] = None,
    ) -> LLMResult:
        raise NotImplementedError

    def generate(
        self,
        messages: List[Dict[str, str]],
        *,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        json_mode: bool = False,
        tracker: Optional[UsageTracker] = None,
        stage: Optional[str] = None,
    ) -> LLMResult:
        return _run_sync(
            self.agenerate(
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=json_mode,
                tracker=tracker,
                stage=stage,
            )
        )

    async def agenerate_json(
        self,
        messages: List[Dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: Optional[int] = None,
        tracker: Optional[UsageTracker] = None,
        stage: Optional[str] = None,
    ) -> Any:
        result = await self.agenerate(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=True,
            tracker=tracker,
            stage=stage,
        )
        return extract_json_payload(result.text)

    def generate_json(
        self,
        messages: List[Dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: Optional[int] = None,
        tracker: Optional[UsageTracker] = None,
        stage: Optional[str] = None,
    ) -> Any:
        return _run_sync(
            self.agenerate_json(
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                tracker=tracker,
                stage=stage,
            )
        )

    async def astream(
        self,
        messages: List[Dict[str, str]],
        *,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> AsyncIterator[str]:
        res = await self.agenerate(messages, temperature=temperature, max_tokens=max_tokens)
        yield res.text


def _run_sync(coro: Any) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    import nest_asyncio

    nest_asyncio.apply()
    loop = asyncio.get_event_loop()
    return loop.run_until_complete(coro)


def _is_retryable_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    non_retryable = (
        "insufficient_quota",
        "credit_balance_exhausted",
        "authenticationerror",
        "invalid_api_key",
        "model_not_found",
        "error code: 401",
        "error code: 403",
        "error code: 404",
        "error code: 400",
    )
    return not any(tok in msg for tok in non_retryable)


class OpenAICompatibleLLMProvider(LLMProvider):
    """Supports Groq, OpenAI, and Ollama via OpenAI-compatible APIs."""

    def __init__(
        self,
        api_key: str,
        model_name: str,
        base_url: Optional[str] = None,
        default_temperature: float = 0.1,
        timeout_seconds: float = 60.0,
        max_retries: int = 3,
    ):
        from openai import AsyncOpenAI

        self.api_key = api_key
        self.model_name = model_name
        self.base_url = base_url
        self.default_temperature = default_temperature
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self._client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout_seconds,
            max_retries=0,
        )

    async def agenerate(
        self,
        messages: List[Dict[str, str]],
        *,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        json_mode: bool = False,
        tracker: Optional[UsageTracker] = None,
        stage: Optional[str] = None,
    ) -> LLMResult:
        temp = self.default_temperature if temperature is None else temperature
        is_gpt_oss = "gpt-oss" in self.model_name.lower()
        effective_max_tokens = max_tokens
        if effective_max_tokens is not None and is_gpt_oss:
            effective_max_tokens = max(effective_max_tokens, 1536)

        kwargs: Dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temp,
        }
        if effective_max_tokens is not None:
            kwargs["max_tokens"] = effective_max_tokens
        if is_gpt_oss:
            kwargs["reasoning_effort"] = "low"
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        t0 = time.perf_counter()

        @retry(
            stop=stop_after_attempt(max(self.max_retries, 1)),
            wait=wait_exponential(multiplier=0.75, min=0.75, max=8.0),
            retry=retry_if_exception(_is_retryable_error),
            reraise=True,
        )
        async def _call() -> Any:
            try:
                return await self._client.chat.completions.create(**kwargs)
            except Exception as exc:
                err_low = str(exc).lower()
                # Retry without strict response_format if endpoint rejects json_object or json_validate_failed
                if json_mode and (
                    "response_format" in err_low or "json_validate_failed" in err_low
                ):
                    fallback_kwargs = dict(kwargs)
                    fallback_kwargs.pop("response_format", None)
                    if "max_tokens" in fallback_kwargs:
                        fallback_kwargs["max_tokens"] = max(int(fallback_kwargs["max_tokens"]), 2048)
                    return await self._client.chat.completions.create(**fallback_kwargs)
                if "reasoning_effort" in err_low and "reasoning_effort" in kwargs:
                    fallback_kwargs = dict(kwargs)
                    fallback_kwargs.pop("reasoning_effort", None)
                    return await self._client.chat.completions.create(**fallback_kwargs)
                raise

        try:
            completion = await _call()
        except Exception as exc:
            raise ProviderError(f"LLM completion failed ({self.model_name}): {exc}") from exc

        latency_ms = (time.perf_counter() - t0) * 1000.0
        content = (completion.choices[0].message.content or "").strip()
        usage = getattr(completion, "usage", None)
        p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
        c_tok = int(getattr(usage, "completion_tokens", 0) or 0)
        if p_tok == 0 and c_tok == 0:
            p_tok = sum(len(m.get("content", "").split()) for m in messages)
            c_tok = len(content.split())

        if tracker is not None:
            tracker.record_llm_call(
                model=self.model_name,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                stage=stage,
                latency_ms=latency_ms,
            )

        return LLMResult(
            text=content,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            model=self.model_name,
            latency_ms=latency_ms,
        )

    async def astream(
        self,
        messages: List[Dict[str, str]],
        *,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> AsyncIterator[str]:
        temp = self.default_temperature if temperature is None else temperature
        kwargs: Dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temp,
            "stream": True,
        }
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens

        try:
            stream = await self._client.chat.completions.create(**kwargs)
            async for chunk in stream:
                delta = chunk.choices[0].delta.content if chunk.choices else None
                if delta:
                    yield delta
        except Exception as exc:
            raise ProviderError(f"LLM streaming failed ({self.model_name}): {exc}") from exc


class GeminiLLMProvider(LLMProvider):
    """Google Gemini adapter using google-generativeai."""

    def __init__(self, api_key: str, model_name: str = "gemini-2.0-flash", default_temperature: float = 0.1):
        self.api_key = api_key
        self.model_name = model_name
        self.default_temperature = default_temperature

    async def agenerate(
        self,
        messages: List[Dict[str, str]],
        *,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        json_mode: bool = False,
        tracker: Optional[UsageTracker] = None,
        stage: Optional[str] = None,
    ) -> LLMResult:
        import google.generativeai as genai

        genai.configure(api_key=self.api_key)
        sys_parts = [m["content"] for m in messages if m.get("role") == "system"]
        user_parts = [m["content"] for m in messages if m.get("role") != "system"]
        prompt = "\n\n".join(user_parts)

        generation_config: Dict[str, Any] = {
            "temperature": self.default_temperature if temperature is None else temperature
        }
        if max_tokens is not None:
            generation_config["max_output_tokens"] = max_tokens
        if json_mode:
            generation_config["response_mime_type"] = "application/json"

        model = genai.GenerativeModel(
            model_name=self.model_name,
            system_instruction="\n".join(sys_parts) if sys_parts else None,
        )

        t0 = time.perf_counter()
        try:
            response = await asyncio.to_thread(
                model.generate_content, prompt, generation_config=generation_config
            )
        except Exception as exc:
            raise ProviderError(f"Gemini completion failed ({self.model_name}): {exc}") from exc

        latency_ms = (time.perf_counter() - t0) * 1000.0
        text = (getattr(response, "text", "") or "").strip()
        meta = getattr(response, "usage_metadata", None)
        p_tok = int(getattr(meta, "prompt_token_count", 0) or len(prompt.split()))
        c_tok = int(getattr(meta, "candidates_token_count", 0) or len(text.split()))
        if tracker is not None:
            tracker.record_llm_call(self.model_name, p_tok, c_tok, stage=stage, latency_ms=latency_ms)

        return LLMResult(
            text=text,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            model=self.model_name,
            latency_ms=latency_ms,
        )


class AnthropicLLMProvider(LLMProvider):
    """Anthropic Claude adapter."""

    def __init__(
        self,
        api_key: str,
        model_name: str = "claude-3-5-haiku-latest",
        default_temperature: float = 0.1,
    ):
        from anthropic import AsyncAnthropic

        self.model_name = model_name
        self.default_temperature = default_temperature
        self._client = AsyncAnthropic(api_key=api_key)

    async def agenerate(
        self,
        messages: List[Dict[str, str]],
        *,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        json_mode: bool = False,
        tracker: Optional[UsageTracker] = None,
        stage: Optional[str] = None,
    ) -> LLMResult:
        system_prompt = "\n".join(m["content"] for m in messages if m.get("role") == "system")
        conv = [
            {"role": m["role"], "content": m["content"]}
            for m in messages
            if m.get("role") in ("user", "assistant")
        ]
        t0 = time.perf_counter()
        try:
            resp = await self._client.messages.create(
                model=self.model_name,
                system=system_prompt or None,
                messages=conv,
                max_tokens=max_tokens or 2048,
                temperature=self.default_temperature if temperature is None else temperature,
            )
        except Exception as exc:
            raise ProviderError(f"Anthropic completion failed ({self.model_name}): {exc}") from exc

        latency_ms = (time.perf_counter() - t0) * 1000.0
        text = "".join(getattr(b, "text", "") for b in resp.content).strip()
        p_tok = int(getattr(resp.usage, "input_tokens", 0) or 0)
        c_tok = int(getattr(resp.usage, "output_tokens", 0) or 0)
        if tracker is not None:
            tracker.record_llm_call(self.model_name, p_tok, c_tok, stage=stage, latency_ms=latency_ms)

        return LLMResult(
            text=text,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            model=self.model_name,
            latency_ms=latency_ms,
        )


class MockLLMProvider(LLMProvider):
    """Deterministic test double for unit tests only."""

    def __init__(
        self,
        responder: Optional[Callable[[List[Dict[str, str]], bool], str]] = None,
        model_name: str = "mock-llm",
    ):
        self.model_name = model_name
        self.responder = responder
        self.calls: List[Dict[str, Any]] = []

    async def agenerate(
        self,
        messages: List[Dict[str, str]],
        *,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        json_mode: bool = False,
        tracker: Optional[UsageTracker] = None,
        stage: Optional[str] = None,
    ) -> LLMResult:
        self.calls.append({"messages": messages, "json_mode": json_mode, "stage": stage})
        text = self.responder(messages, json_mode) if self.responder else "{}"
        p_tok = sum(len(m.get("content", "").split()) for m in messages)
        c_tok = len(text.split())
        if tracker is not None:
            tracker.record_llm_call(self.model_name, p_tok, c_tok, stage=stage, latency_ms=1.0)
        return LLMResult(
            text=text,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            model=self.model_name,
            latency_ms=1.0,
        )


def create_llm_provider(
    settings: Optional[GenRAGSettings] = None,
    *,
    model_override: Optional[str] = None,
    reasoning: bool = False,
) -> LLMProvider:
    cfg = settings or get_settings()
    provider = cfg.resolve_llm_provider()
    model = cfg.resolve_llm_model(override=model_override, reasoning=reasoning)

    if provider == "groq":
        if not cfg.groq_api_key:
            raise ConfigurationError(
                "GROQ_API_KEY is not set. Add GROQ_API_KEY to your .env file or environment variables."
            )
        return OpenAICompatibleLLMProvider(
            api_key=cfg.groq_api_key,
            model_name=model,
            base_url=cfg.groq_base_url,
            default_temperature=cfg.llm_temperature,
            timeout_seconds=cfg.llm_timeout_seconds,
            max_retries=cfg.llm_max_retries,
        )
    if provider == "openai":
        if not cfg.openai_api_key:
            raise ConfigurationError("OPENAI_API_KEY is missing.")
        return OpenAICompatibleLLMProvider(
            api_key=cfg.openai_api_key,
            model_name=model_override or "gpt-4o-mini",
            base_url=cfg.openai_base_url,
            default_temperature=cfg.llm_temperature,
            timeout_seconds=cfg.llm_timeout_seconds,
            max_retries=cfg.llm_max_retries,
        )
    if provider == "ollama":
        return OpenAICompatibleLLMProvider(
            api_key="ollama",
            model_name=model_override or "llama3.1",
            base_url=cfg.ollama_base_url,
            default_temperature=cfg.llm_temperature,
            timeout_seconds=cfg.llm_timeout_seconds,
            max_retries=cfg.llm_max_retries,
        )
    if provider == "gemini":
        if not cfg.gemini_api_key:
            raise ConfigurationError("GEMINI_API_KEY is missing.")
        return GeminiLLMProvider(
            api_key=cfg.gemini_api_key,
            model_name=model_override or "gemini-2.0-flash",
            default_temperature=cfg.llm_temperature,
        )
    if provider == "anthropic":
        if not cfg.anthropic_api_key:
            raise ConfigurationError("ANTHROPIC_API_KEY is missing.")
        return AnthropicLLMProvider(
            api_key=cfg.anthropic_api_key,
            model_name=model_override or "claude-3-5-haiku-latest",
            default_temperature=cfg.llm_temperature,
        )
    if provider == "mock":
        return MockLLMProvider()

    raise ConfigurationError(f"Unsupported LLM provider: {provider}")
