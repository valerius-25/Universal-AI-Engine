"""LLM provider adapters: Ollama, OpenAI-compatible cloud API, and deterministic Mock adapter."""

from __future__ import annotations

import json
import math
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import httpx

from app.config import Settings


class LLMProviderError(RuntimeError):
    """Raised when an LLM provider call fails, times out, or runs out of quota/tokens."""


class LLMAllProvidersExhaustedError(LLMProviderError):
    """Raised when every configured global, backup, and local LLM provider is unavailable."""


@dataclass
class LLMRequest:
    messages: list[dict[str, str]]
    model: str
    temperature: float = 0.2
    max_tokens: int = 1200
    timeout_seconds: float = 30.0
    json_mode: bool = False
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMResponse:
    content: str
    provider: str
    model_name: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    execution_time_ms: int
    raw: dict[str, Any] = field(default_factory=dict)
    resource_metrics: dict[str, Any] = field(default_factory=dict)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


class BaseLLMProvider(ABC):
    name: str

    @abstractmethod
    async def generate(self, request: LLMRequest) -> LLMResponse:
        raise NotImplementedError


class OllamaProvider(BaseLLMProvider):
    name = "ollama"

    def __init__(self, settings: Settings) -> None:
        self.base_url = settings.ollama_base_url.rstrip("/")

    async def generate(self, request: LLMRequest) -> LLMResponse:
        start = time.perf_counter()
        # Normalize assistant tool_calls arguments from JSON string -> dict for Ollama native format
        ollama_messages: list[dict[str, Any]] = []
        for m in request.messages:
            if m.get("role") == "assistant" and m.get("tool_calls"):
                norm_tcs = []
                for tc in m["tool_calls"]:
                    fn = dict(tc.get("function") or {})
                    raw_args = fn.get("arguments")
                    if isinstance(raw_args, str):
                        try:
                            fn["arguments"] = json.loads(raw_args)
                        except Exception:
                            fn["arguments"] = {}
                    norm_tcs.append({"function": fn})
                ollama_messages.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": norm_tcs})
            else:
                ollama_messages.append(m)

        payload: dict[str, Any] = {
            "model": request.model,
            "messages": ollama_messages,
            "stream": False,
            "think": False,
            "options": {
                "temperature": request.temperature,
                "num_predict": request.max_tokens,
            },
        }
        if request.json_mode and not request.tools:
            payload["format"] = "json"
        if request.tools:
            payload["tools"] = request.tools

        try:
            async with httpx.AsyncClient(timeout=request.timeout_seconds) as client:
                resp = await client.post(f"{self.base_url}/api/chat", json=payload)
                resp.raise_for_status()
                data = resp.json()
        except Exception as exc:
            raise LLMProviderError(f"Ollama call failed ({self.base_url}): {exc}") from exc

        elapsed_ms = int((time.perf_counter() - start) * 1000)
        msg_obj = data.get("message") or {}
        content = (msg_obj.get("content") or "").strip()
        raw_tool_calls = msg_obj.get("tool_calls") or []
        tool_calls = [
            {
                "id": f"ollama-tc-{i}",
                "name": (tc.get("function") or {}).get("name"),
                "arguments": (tc.get("function") or {}).get("arguments") or {},
            }
            for i, tc in enumerate(raw_tool_calls)
            if isinstance(tc, dict)
        ]
        if not content and not tool_calls:
            raise LLMProviderError(f"Ollama returned empty content for model '{request.model}'")
        prompt_text = "\n".join((m.get("content") or "") for m in request.messages)
        in_tokens = int(data.get("prompt_eval_count") or estimate_tokens(prompt_text))
        out_tokens = int(data.get("eval_count") or estimate_tokens(content))

        # Extract local Ollama runtime metrics (durations are in nanoseconds)
        load_ns = int(data.get("load_duration") or 0)
        prompt_eval_ns = int(data.get("prompt_eval_duration") or 0)
        eval_ns = int(data.get("eval_duration") or 0)
        total_ns = int(data.get("total_duration") or 0)
        tokens_per_sec = (
            round(out_tokens / (eval_ns / 1e9), 2) if eval_ns > 0 and out_tokens > 0 else None
        )
        resource_metrics = {
            "is_local": True,
            "load_time_ms": round(load_ns / 1e6, 2) if load_ns else 0.0,
            "prompt_eval_time_ms": round(prompt_eval_ns / 1e6, 2) if prompt_eval_ns else 0.0,
            "eval_time_ms": round(eval_ns / 1e6, 2) if eval_ns else 0.0,
            "total_duration_ms": round(total_ns / 1e6, 2) if total_ns else float(elapsed_ms),
            "tokens_per_second": tokens_per_sec,
        }
        return LLMResponse(
            content=content,
            provider=self.name,
            model_name=request.model,
            input_tokens=in_tokens,
            output_tokens=out_tokens,
            total_tokens=in_tokens + out_tokens,
            execution_time_ms=elapsed_ms,
            raw=data,
            resource_metrics=resource_metrics,
            tool_calls=tool_calls,
        )


class OpenAICompatibleProvider(BaseLLMProvider):
    """Works with OpenAI, Google Gemini OpenAI-compatible API, Groq, OpenRouter, DeepSeek, Cerebras, etc."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        name: str = "openai_compatible",
        base_url: str | None = None,
        api_key: str | None = None,
        default_model: str | None = None,
    ) -> None:
        self.name = name
        resolved_base = base_url if base_url is not None else (settings.cloud_llm_base_url if settings else "")
        resolved_key = api_key if api_key is not None else (settings.cloud_llm_api_key if settings else "")
        self.base_url = resolved_base.rstrip("/")
        self.api_key = resolved_key
        self.default_model = default_model or (settings.cloud_llm_default_model if settings else "gpt-4o-mini")

    @property
    def is_configured(self) -> bool:
        return bool(self.base_url and self.api_key)

    async def generate(self, request: LLMRequest) -> LLMResponse:
        if not self.api_key:
            raise LLMProviderError(f"API key is not configured for provider '{self.name}'")

        start = time.perf_counter()
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        model_to_use = request.model or self.default_model
        payload: dict[str, Any] = {
            "model": model_to_use,
            "messages": request.messages,
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        }
        if request.json_mode and not request.tools:
            payload["response_format"] = {"type": "json_object"}
        if request.tools:
            payload["tools"] = request.tools
            if request.tool_choice is not None:
                payload["tool_choice"] = request.tool_choice

        try:
            async with httpx.AsyncClient(timeout=request.timeout_seconds) as client:
                resp = await client.post(
                    f"{self.base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                )
                if resp.status_code == 429:
                    raise LLMProviderError(
                        f"Provider '{self.name}' rate/token limit exceeded (HTTP 429) at {self.base_url}"
                    )
                if resp.status_code == 402:
                    raise LLMProviderError(
                        f"Provider '{self.name}' quota/credits exhausted (HTTP 402) at {self.base_url}"
                    )
                resp.raise_for_status()
                data = resp.json()
        except LLMProviderError:
            raise
        except Exception as exc:
            raise LLMProviderError(f"Cloud LLM '{self.name}' failed ({self.base_url}): {exc}") from exc

        elapsed_ms = int((time.perf_counter() - start) * 1000)
        choices = data.get("choices") or []
        content = ""
        tool_calls: list[dict[str, Any]] = []
        if choices:
            msg = choices[0].get("message") or {}
            content = (msg.get("content") or "").strip()
            for idx, tc in enumerate(msg.get("tool_calls") or []):
                fn = tc.get("function") or {}
                raw_args = fn.get("arguments") or "{}"
                if isinstance(raw_args, str):
                    try:
                        parsed_args = json.loads(raw_args)
                    except Exception:
                        parsed_args = {"raw": raw_args}
                else:
                    parsed_args = raw_args
                tc_entry: dict[str, Any] = {
                    "id": tc.get("id") or f"tc-{idx}",
                    "name": fn.get("name"),
                    "arguments": parsed_args,
                }
                if "extra_content" in tc:
                    tc_entry["extra_content"] = tc["extra_content"]
                tool_calls.append(tc_entry)
        if not content and not tool_calls:
            raise LLMProviderError(f"Cloud LLM '{self.name}' returned empty content for model '{model_to_use}'")
        usage = data.get("usage") or {}
        prompt_text = "\n".join((m.get("content") or "") for m in request.messages)
        in_tokens = int(usage.get("prompt_tokens") or estimate_tokens(prompt_text))
        out_tokens = int(usage.get("completion_tokens") or estimate_tokens(content))
        total_tokens = int(usage.get("total_tokens") or (in_tokens + out_tokens))
        return LLMResponse(
            content=content,
            provider=self.name,
            model_name=model_to_use,
            input_tokens=in_tokens,
            output_tokens=out_tokens,
            total_tokens=total_tokens,
            execution_time_ms=elapsed_ms,
            raw=data,
            resource_metrics={"is_local": False, "base_url": self.base_url},
            tool_calls=tool_calls,
        )


class MockLLMProvider(BaseLLMProvider):
    """Deterministic fallback adapter for offline dev & automated pytest runs."""

    name = "mock"

    async def generate(self, request: LLMRequest) -> LLMResponse:
        start = time.perf_counter()
        prompt_text = "\n".join((m.get("content") or "") for m in request.messages)
        agent_name = str(request.metadata.get("agent_name", "general"))

        tool_calls: list[dict[str, Any]] = []
        if request.tools:
            first_fn = (request.tools[0].get("function") or {})
            tool_calls.append(
                {
                    "id": "mock-tc-0",
                    "name": first_fn.get("name", "unknown_tool"),
                    "arguments": {"mock": True, "agent_name": agent_name},
                }
            )
        if request.json_mode:
            content = json.dumps(self._build_structured_mock(agent_name, prompt_text), ensure_ascii=False)
        else:
            content = self._build_text_mock(agent_name, prompt_text)

        elapsed_ms = max(1, int((time.perf_counter() - start) * 1000))
        in_tokens = estimate_tokens(prompt_text)
        out_tokens = estimate_tokens(content)
        return LLMResponse(
            content=content,
            provider=self.name,
            model_name=request.model or "mock-deterministic-v1",
            input_tokens=in_tokens,
            output_tokens=out_tokens,
            total_tokens=in_tokens + out_tokens,
            execution_time_ms=elapsed_ms,
            raw={"mock": True},
            resource_metrics={
                "is_local": self.name in ("ollama", "mock"),
                "tokens_per_second": round(out_tokens / max(elapsed_ms / 1000.0, 0.001), 2),
            },
            tool_calls=tool_calls,
        )

    @staticmethod
    def _build_structured_mock(agent_name: str, prompt_text: str) -> dict[str, Any]:
        if agent_name == "sales":
            return {
                "summary": "Prioritized high-fit leads with direct contact channels and recommended immediate outreach.",
                "recommended_next_step": "Schedule discovery demo within 48 hours and send tailored ROI proposal.",
                "proposed_deal_stage": "proposal",
                "proposed_probability": 45,
                "risk_factors": ["Decision-maker budget approval timeline not yet confirmed"],
            }
        if agent_name == "support":
            return {
                "category": "technical_support",
                "urgency": "high",
                "answer": "Based on the tenant knowledge base, verify API credentials, retry with exponential backoff, and inspect webhook logs.",
                "needs_engineering_task": True,
                "task_title": "Investigate customer integration issue",
                "technical_spec": "1. Reproduce issue with tenant logs. 2. Check rate limits & SLA policy. 3. Respond with root cause and fix ETA.",
            }
        if agent_name == "analytics":
            return {
                "executive_summary": "Revenue is concentrated in top-performing categories while mid-funnel deals show stage stagnation.",
                "key_problems": [
                    "Several high-value deals have remained in discovery/negotiation without follow-up tasks.",
                    "Revenue shows uneven regional distribution with drop-off in secondary segments.",
                ],
                "growth_opportunities": [
                    "Automate follow-ups for leads scored >= 70 to lift lead-to-deal conversion.",
                    "Upsell recurring packages to top repeat customers identified in sales history.",
                ],
                "recommended_actions": [
                    "Run targeted outreach on qualified leads",
                    "Review stalled deals over 14 days old",
                ],
            }
        if agent_name == "customer_search":
            return {
                "summary": "Extracted verified business prospects with contact details and source URLs.",
                "quality_notes": "Filtered duplicates and normalized websites/phone numbers.",
            }
        return {"summary": f"Mock structured output for {agent_name}", "prompt_preview": prompt_text[:120]}

    @staticmethod
    def _build_text_mock(agent_name: str, prompt_text: str) -> str:
        return (
            f"[{agent_name}:mock] Synthesized response based on provided tenant context "
            f"({len(prompt_text)} chars)."
        )
