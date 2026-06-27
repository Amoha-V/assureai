"""
AssureAI LLM Adapters
----------------------
Model-agnostic adapters for: Anthropic, OpenAI, Ollama, Gemini,
LiteLLM (covers DeepSeek, Qwen, etc.), LangChain, and a Mock adapter.
"""
from __future__ import annotations

import asyncio
import time
from typing import Any, Callable, Dict, List, Optional

from ..core.types import LLMBackend, LLMRequest, LLMResponse, Message
from ..core.exceptions import AdapterError


# ---------------------------------------------------------------------------
# Mock / Test Adapter
# ---------------------------------------------------------------------------

class MockAdapter:
    """Deterministic adapter for testing — returns a canned response."""

    def __init__(self, response: str = "Mock response.", model: str = "mock"):
        self._response = response
        self._model = model

    def model_name(self) -> str:
        return self._model

    async def generate(self, request: LLMRequest) -> LLMResponse:
        await asyncio.sleep(0.01)  # Simulate network latency
        prompt_tokens = sum(len(m.content.split()) for m in request.messages)
        return LLMResponse(
            content=self._response,
            model=self._model,
            prompt_tokens=prompt_tokens,
            completion_tokens=len(self._response.split()),
            latency_ms=10.0,
        )


# ---------------------------------------------------------------------------
# Callable Adapter (wraps any sync/async function)
# ---------------------------------------------------------------------------

class CallableAdapter:
    """
    Wraps any callable ``fn(messages: list[dict]) -> str`` as an adapter.
    Useful for LangChain chains, CrewAI agents, AutoGen agents, etc.
    """

    def __init__(self, fn: Callable, model: str = "custom"):
        self._fn = fn
        self._model = model

    def model_name(self) -> str:
        return self._model

    async def generate(self, request: LLMRequest) -> LLMResponse:
        messages = [{"role": m.role, "content": m.content} for m in request.messages]
        t0 = time.monotonic()
        try:
            if asyncio.iscoroutinefunction(self._fn):
                content = await self._fn(messages)
            else:
                content = await asyncio.to_thread(self._fn, messages)
        except Exception as e:
            raise AdapterError(f"CallableAdapter error: {e}") from e

        latency = (time.monotonic() - t0) * 1000
        return LLMResponse(
            content=str(content),
            model=self._model,
            prompt_tokens=sum(len(m["content"].split()) for m in messages),
            completion_tokens=len(str(content).split()),
            latency_ms=latency,
        )


# ---------------------------------------------------------------------------
# Anthropic Adapter
# ---------------------------------------------------------------------------

class AnthropicAdapter:
    """Adapter for Anthropic Claude models."""

    def __init__(self, model: str = "claude-sonnet-4-6", api_key: Optional[str] = None, **kwargs):
        self._model = model
        self._kwargs = kwargs
        try:
            import anthropic
            self._client = anthropic.AsyncAnthropic(api_key=api_key)
        except ImportError:
            raise AdapterError("anthropic package required: pip install anthropic")

    def model_name(self) -> str:
        return self._model

    async def generate(self, request: LLMRequest) -> LLMResponse:
        import anthropic
        t0 = time.monotonic()
        system_msgs = [m.content for m in request.messages if m.role == "system"]
        user_msgs = [{"role": m.role, "content": m.content}
                     for m in request.messages if m.role != "system"]
        try:
            resp = await self._client.messages.create(
                model=self._model,
                max_tokens=request.max_tokens,
                system=system_msgs[0] if system_msgs else "You are a helpful assistant.",
                messages=user_msgs,
                temperature=request.temperature,
                **self._kwargs,
            )
        except Exception as e:
            raise AdapterError(f"Anthropic API error: {e}") from e

        latency = (time.monotonic() - t0) * 1000
        content = resp.content[0].text if resp.content else ""
        return LLMResponse(
            content=content,
            model=self._model,
            prompt_tokens=resp.usage.input_tokens,
            completion_tokens=resp.usage.output_tokens,
            latency_ms=latency,
            raw=resp,
        )


# ---------------------------------------------------------------------------
# OpenAI Adapter
# ---------------------------------------------------------------------------

class OpenAIAdapter:
    """Adapter for OpenAI and OpenAI-compatible APIs (Azure, Together, etc.)."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        **kwargs,
    ):
        self._model = model
        self._kwargs = kwargs
        try:
            from openai import AsyncOpenAI
            self._client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        except ImportError:
            raise AdapterError("openai package required: pip install openai")

    def model_name(self) -> str:
        return self._model

    async def generate(self, request: LLMRequest) -> LLMResponse:
        t0 = time.monotonic()
        messages = [{"role": m.role, "content": m.content} for m in request.messages]
        try:
            resp = await self._client.chat.completions.create(
                model=self._model,
                messages=messages,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                **self._kwargs,
            )
        except Exception as e:
            raise AdapterError(f"OpenAI API error: {e}") from e

        latency = (time.monotonic() - t0) * 1000
        choice = resp.choices[0]
        return LLMResponse(
            content=choice.message.content or "",
            model=self._model,
            prompt_tokens=resp.usage.prompt_tokens if resp.usage else 0,
            completion_tokens=resp.usage.completion_tokens if resp.usage else 0,
            latency_ms=latency,
            raw=resp,
        )


# ---------------------------------------------------------------------------
# Ollama Adapter
# ---------------------------------------------------------------------------

class OllamaAdapter:
    """Adapter for locally running Ollama models."""

    def __init__(
        self,
        model: str = "llama3.2",
        host: str = "http://localhost:11434",
        **kwargs,
    ):
        self._model = model
        self._host = host.rstrip("/")
        self._kwargs = kwargs

    def model_name(self) -> str:
        return f"ollama/{self._model}"

    async def generate(self, request: LLMRequest) -> LLMResponse:
        try:
            import httpx
        except ImportError:
            raise AdapterError("httpx required for OllamaAdapter: pip install httpx")

        t0 = time.monotonic()
        messages = [{"role": m.role, "content": m.content} for m in request.messages]
        payload = {
            "model": self._model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": request.temperature,
                "num_predict": request.max_tokens,
                **self._kwargs,
            },
        }

        async with httpx.AsyncClient(timeout=120.0) as client:
            try:
                resp = await client.post(f"{self._host}/api/chat", json=payload)
                resp.raise_for_status()
                data = resp.json()
            except Exception as e:
                raise AdapterError(f"Ollama error: {e}") from e

        latency = (time.monotonic() - t0) * 1000
        content = data.get("message", {}).get("content", "")
        usage = data.get("usage", {})
        return LLMResponse(
            content=content,
            model=self.model_name(),
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            latency_ms=latency,
            raw=data,
        )


# ---------------------------------------------------------------------------
# LiteLLM Adapter (DeepSeek, Qwen, Cohere, Mistral, Gemini, etc.)
# ---------------------------------------------------------------------------

class LiteLLMAdapter:
    """
    Adapter that uses LiteLLM as a universal proxy.
    model string examples: "deepseek/deepseek-chat", "ollama/qwen2.5",
    "gemini/gemini-1.5-flash", "anthropic/claude-3-5-sonnet-20241022"
    """

    def __init__(self, model: str, **kwargs):
        self._model = model
        self._kwargs = kwargs
        try:
            import litellm  # noqa: F401
        except ImportError:
            raise AdapterError("litellm required: pip install litellm")

    def model_name(self) -> str:
        return f"litellm/{self._model}"

    async def generate(self, request: LLMRequest) -> LLMResponse:
        import litellm
        t0 = time.monotonic()
        messages = [{"role": m.role, "content": m.content} for m in request.messages]
        try:
            resp = await litellm.acompletion(
                model=self._model,
                messages=messages,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                **self._kwargs,
            )
        except Exception as e:
            raise AdapterError(f"LiteLLM error: {e}") from e

        latency = (time.monotonic() - t0) * 1000
        content = resp.choices[0].message.content or ""
        return LLMResponse(
            content=content,
            model=self.model_name(),
            prompt_tokens=resp.usage.prompt_tokens if resp.usage else 0,
            completion_tokens=resp.usage.completion_tokens if resp.usage else 0,
            latency_ms=latency,
            raw=resp,
        )


# ---------------------------------------------------------------------------
# Gemini Adapter
# ---------------------------------------------------------------------------

class GeminiAdapter:
    """Adapter for Google Gemini models via the generativeai SDK."""

    def __init__(self, model: str = "gemini-1.5-flash", api_key: Optional[str] = None, **kwargs):
        self._model = model
        self._kwargs = kwargs
        try:
            import google.generativeai as genai
            genai.configure(api_key=api_key)
            self._genai = genai
        except ImportError:
            raise AdapterError("google-generativeai required: pip install google-generativeai")

    def model_name(self) -> str:
        return f"gemini/{self._model}"

    async def generate(self, request: LLMRequest) -> LLMResponse:
        t0 = time.monotonic()
        model = self._genai.GenerativeModel(self._model)
        combined = "\n".join(m.content for m in request.messages)
        try:
            resp = await asyncio.to_thread(model.generate_content, combined)
        except Exception as e:
            raise AdapterError(f"Gemini error: {e}") from e

        latency = (time.monotonic() - t0) * 1000
        content = resp.text if hasattr(resp, "text") else ""
        return LLMResponse(
            content=content,
            model=self.model_name(),
            latency_ms=latency,
            raw=resp,
        )


# ---------------------------------------------------------------------------
# LangChain Adapter
# ---------------------------------------------------------------------------

class LangChainAdapter:
    """
    Wraps any LangChain BaseLanguageModel or chain as an AssureAI backend.
    Works with LangGraph, CrewAI agents (via their underlying LLM), etc.
    """

    def __init__(self, llm_or_chain: Any, model: str = "langchain"):
        self._llm = llm_or_chain
        self._model = model

    def model_name(self) -> str:
        return self._model

    async def generate(self, request: LLMRequest) -> LLMResponse:
        t0 = time.monotonic()
        combined_prompt = "\n".join(
            f"{m.role.upper()}: {m.content}" for m in request.messages
        )
        try:
            if hasattr(self._llm, "ainvoke"):
                result = await self._llm.ainvoke(combined_prompt)
            elif hasattr(self._llm, "apredict"):
                result = await self._llm.apredict(combined_prompt)
            else:
                result = await asyncio.to_thread(self._llm.invoke, combined_prompt)
        except Exception as e:
            raise AdapterError(f"LangChain error: {e}") from e

        latency = (time.monotonic() - t0) * 1000
        content = result if isinstance(result, str) else getattr(result, "content", str(result))
        return LLMResponse(content=content, model=self._model, latency_ms=latency, raw=result)
