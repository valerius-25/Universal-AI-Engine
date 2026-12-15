"""Config-driven LLM Router: Cloud-First -> Backup Cloud APIs -> Emergency Local Ollama -> Clean Busy Error.

Supports:
- Dynamic DB overrides (`model_routing_configs`) per tenant / agent / task_type without code edits.
- Automatic multi-tier failover: Primary Cloud -> Backup Cloud #1 (e.g. Groq) -> Backup Cloud #2 (e.g. OpenRouter) -> Local Ollama.
- Explicit Admin override (`force_local=True`) to route a task directly to the local Ollama model (`llama-3.1-8B`).
- Clean overloaded message (`LLMAllProvidersExhaustedError`) instead of fake AI output when all providers fail.
- Full telemetry logging in `llm_usage_logs`.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings, get_settings
from app.db.models import LLMUsageLog, ModelRoutingConfig
from app.llm.providers import (
    BaseLLMProvider,
    LLMAllProvidersExhaustedError,
    LLMProviderError,
    LLMRequest,
    LLMResponse,
    MockLLMProvider,
    OllamaProvider,
    OpenAICompatibleProvider,
    estimate_tokens,
)

logger = logging.getLogger(__name__)


@dataclass
class ResolvedRoute:
    primary_provider: str
    primary_model: str
    fallback_provider: str | None
    fallback_model: str | None
    temperature: float
    max_tokens: int
    timeout_seconds: float
    max_retries: int
    source: str  # db_exact | db_agent | db_default | yaml_agent | yaml_default


class LLMRouter:
    def __init__(
        self,
        settings: Settings | None = None,
        providers: dict[str, BaseLLMProvider] | None = None,
        backup_chain: list[tuple[str, str]] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.routing_defaults = self.settings.load_routing_defaults()

        if providers is not None:
            self.providers = dict(providers)
        else:
            self.providers = {
                "openai_compatible": OpenAICompatibleProvider(
                    self.settings,
                    name="openai_compatible",
                    base_url=self.settings.cloud_llm_base_url,
                    api_key=self.settings.cloud_llm_api_key,
                    default_model=self.settings.cloud_llm_default_model,
                ),
                "cloud_backup_1": OpenAICompatibleProvider(
                    self.settings,
                    name="cloud_backup_1",
                    base_url=self.settings.backup_llm_1_base_url,
                    api_key=self.settings.backup_llm_1_api_key,
                    default_model=self.settings.backup_llm_1_model,
                ),
                "cloud_backup_2": OpenAICompatibleProvider(
                    self.settings,
                    name="cloud_backup_2",
                    base_url=self.settings.backup_llm_2_base_url,
                    api_key=self.settings.backup_llm_2_api_key,
                    default_model=self.settings.backup_llm_2_model,
                ),
                "ollama": OllamaProvider(self.settings),
                "mock": MockLLMProvider(),
            }

        if backup_chain is not None:
            self.backup_chain = list(backup_chain)
        else:
            self.backup_chain = self._build_default_backup_chain()

        # Live counter of concurrent in-flight requests per provider for smart parallel load-balancing
        self._in_flight: dict[str, int] = {}

    def _build_default_backup_chain(self) -> list[tuple[str, str]]:
        chain: list[tuple[str, str]] = []
        if self.settings.backup_llm_1_api_key:
            chain.append(("cloud_backup_1", self.settings.backup_llm_1_model))
        if self.settings.backup_llm_2_api_key:
            chain.append(("cloud_backup_2", self.settings.backup_llm_2_model))
        return chain

    def register_provider(self, name: str, provider: BaseLLMProvider) -> None:
        self.providers[name] = provider

    def set_backup_chain(self, chain: list[tuple[str, str]]) -> None:
        """Configure ordered backup cloud APIs: [(provider_name, model_name), ...]."""
        self.backup_chain = list(chain)

    def get_provider_status(self) -> list[dict[str, Any]]:
        """Expose non-secret status of all registered providers for Admin inspection."""
        status_list: list[dict[str, Any]] = []
        for name, prov in self.providers.items():
            if name == "mock" and not self.settings.allow_mock_fallback:
                continue
            info: dict[str, Any] = {"provider": name}
            if isinstance(prov, OpenAICompatibleProvider):
                info.update(
                    {
                        "type": "cloud_api",
                        "base_url": prov.base_url,
                        "default_model": prov.default_model,
                        "configured": prov.is_configured,
                    }
                )
            elif isinstance(prov, OllamaProvider):
                info.update(
                    {
                        "type": "local_ollama",
                        "base_url": prov.base_url,
                        "default_model": self.settings.ollama_default_model,
                        "configured": True,
                    }
                )
            else:
                info.update({"type": "custom", "configured": True})
            status_list.append(info)
        return status_list

    async def resolve_route(
        self,
        session: AsyncSession,
        tenant_id: str,
        agent_name: str,
        task_type: str | None = None,
    ) -> ResolvedRoute:
        """Resolve routing config dynamically: DB exact -> DB agent -> DB default -> YAML agent -> YAML default."""
        stmt = select(ModelRoutingConfig).where(
            ModelRoutingConfig.tenant_id == tenant_id,
            ModelRoutingConfig.is_active.is_(True),
            ModelRoutingConfig.agent_name.in_([agent_name, "default"]),
        )
        rows = (await session.execute(stmt)).scalars().all()

        exact = next(
            (r for r in rows if r.agent_name == agent_name and r.task_type == task_type and task_type is not None),
            None,
        )
        if exact:
            return self._from_db_row(exact, "db_exact")

        by_agent = next((r for r in rows if r.agent_name == agent_name and r.task_type is None), None)
        if by_agent:
            return self._from_db_row(by_agent, "db_agent")

        by_default = next((r for r in rows if r.agent_name == "default" and r.task_type is None), None)
        if by_default:
            return self._from_db_row(by_default, "db_default")

        agents_cfg = self.routing_defaults.get("agents") or {}
        if agent_name in agents_cfg:
            return self._from_dict(agents_cfg[agent_name], "yaml_agent")

        return self._from_dict(self.routing_defaults.get("default") or {}, "yaml_default")

    def _from_db_row(self, row: ModelRoutingConfig, source: str) -> ResolvedRoute:
        return ResolvedRoute(
            primary_provider=row.primary_provider,
            primary_model=row.primary_model,
            fallback_provider=row.fallback_provider,
            fallback_model=row.fallback_model,
            temperature=row.temperature,
            max_tokens=row.max_tokens,
            timeout_seconds=row.timeout_seconds,
            max_retries=row.max_retries,
            source=source,
        )

    def _from_dict(self, cfg: dict[str, Any], source: str) -> ResolvedRoute:
        return ResolvedRoute(
            primary_provider=str(cfg.get("primary_provider", self.settings.cloud_llm_provider_name)),
            primary_model=str(cfg.get("primary_model", self.settings.cloud_llm_default_model)),
            fallback_provider=cfg.get("fallback_provider", "ollama"),
            fallback_model=cfg.get("fallback_model", self.settings.ollama_default_model),
            temperature=float(cfg.get("temperature", 0.2)),
            max_tokens=int(cfg.get("max_tokens", 1200)),
            timeout_seconds=float(cfg.get("timeout_seconds", 30.0)),
            max_retries=int(cfg.get("max_retries", 1)),
            source=source,
        )

    def estimate_cost(self, provider: str, model_name: str, input_tokens: int, output_tokens: int) -> float:
        pricing = self.routing_defaults.get("pricing_per_1k") or {}
        provider_pricing = pricing.get(provider)
        if not provider_pricing:
            return 0.0
        if "input" in provider_pricing and "output" in provider_pricing:
            in_rate = float(provider_pricing["input"])
            out_rate = float(provider_pricing["output"])
        else:
            model_cfg = provider_pricing.get(model_name) or provider_pricing.get("default") or {}
            in_rate = float(model_cfg.get("input", 0.0))
            out_rate = float(model_cfg.get("output", 0.0))
        return round((input_tokens / 1000.0) * in_rate + (output_tokens / 1000.0) * out_rate, 6)

    def _build_candidate_chain(
        self,
        route: ResolvedRoute,
        *,
        force_local: bool = False,
        local_model_override: str | None = None,
        parallel_slot: int = 0,
    ) -> tuple[list[tuple[str, str, int, bool]], str | None]:
        """Build ordered execution chain: ([(provider_name, model_name, max_retries, is_fallback)], dispatch_reason)."""
        if force_local:
            # Explicit Admin override: go straight to local Ollama model!
            return (
                [
                    (
                        "ollama",
                        local_model_override or self.settings.ollama_default_model,
                        max(0, route.max_retries),
                        False,
                    )
                ],
                "admin_force_local",
            )

        candidates: list[tuple[str, str, int, bool]] = []
        seen: set[tuple[str, str]] = set()
        dispatch_reason: str | None = None

        def _add(prov: str | None, model: str | None, retries: int, is_fb: bool) -> None:
            if not prov or not model:
                return
            key = (prov, model)
            if key not in seen:
                seen.add(key)
                candidates.append((prov, model, retries, is_fb))

        # Smart Parallel Cloud Dispatch:
        # When 2+ independent tasks/steps run concurrently and Primary Cloud is busy (or slot > 0),
        # promote an idle Backup Cloud API (e.g. Groq) to run in parallel for faster wall-clock speed!
        primary_busy = self._in_flight.get(route.primary_provider, 0) > 0
        if (
            self.settings.enable_parallel_provider_spread
            and route.primary_provider != "ollama"
            and self.backup_chain
            and (primary_busy or parallel_slot > 0)
        ):
            cloud_pool: list[tuple[str, str]] = [(route.primary_provider, route.primary_model)] + list(self.backup_chain)
            if parallel_slot > 0:
                chosen_prov, chosen_model = cloud_pool[parallel_slot % len(cloud_pool)]
                if chosen_prov != route.primary_provider:
                    dispatch_reason = "parallel_wave_spread"
                    _add(chosen_prov, chosen_model, max(0, route.max_retries), False)
            elif primary_busy:
                # Pick least-loaded (preferably idle) backup cloud provider
                idle_backup = min(
                    self.backup_chain,
                    key=lambda item: self._in_flight.get(item[0], 0),
                )
                dispatch_reason = "primary_busy_spillover"
                _add(idle_backup[0], idle_backup[1], max(0, route.max_retries), False)

        # 1. Primary configured provider (global cloud API by default)
        _add(route.primary_provider, route.primary_model, max(0, route.max_retries), bool(dispatch_reason))

        # 2. Backup cloud APIs (e.g. Groq free tier, OpenRouter free tier) — only if primary wasn't already local-only
        if route.primary_provider != "ollama":
            for b_prov, b_model in self.backup_chain:
                _add(b_prov, b_model, 0, True)

        # 3. Configured final fallback (typically local `ollama` / `llama-3.1-8B` as emergency last resort)
        _add(route.fallback_provider, route.fallback_model, 0, True)

        # 4. Optional deterministic mock ONLY when explicitly enabled (e.g. automated pytest)
        if self.settings.allow_mock_fallback:
            _add("mock", "mock-deterministic-v1", 0, True)

        return candidates, dispatch_reason

    async def complete(
        self,
        session: AsyncSession,
        *,
        tenant_id: str,
        agent_name: str,
        messages: list[dict[str, str]],
        task_id: str | None = None,
        step_id: str | None = None,
        task_type: str | None = None,
        json_mode: bool = False,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        force_local: bool = False,
        local_model_override: str | None = None,
        parallel_slot: int = 0,
    ) -> LLMResponse:
        route = await self.resolve_route(session, tenant_id, agent_name, task_type=task_type)
        prompt_text = "\n".join((m.get("content") or "") for m in messages)
        est_in_tokens = estimate_tokens(prompt_text)

        candidates, dispatch_reason = self._build_candidate_chain(
            route,
            force_local=force_local,
            local_model_override=local_model_override,
            parallel_slot=parallel_slot,
        )

        last_error: Exception | None = None
        total_retries = 0

        for provider_name, model_name, max_retries, is_fallback in candidates:
            provider = self.providers.get(provider_name)
            if provider is None:
                err_msg = f"Unknown LLM provider: {provider_name}"
                last_error = LLMProviderError(err_msg)
                await self._log_usage(
                    session,
                    tenant_id=tenant_id,
                    task_id=task_id,
                    step_id=step_id,
                    agent_name=agent_name,
                    provider=provider_name,
                    model_name=model_name,
                    input_tokens=est_in_tokens,
                    output_tokens=0,
                    total_tokens=est_in_tokens,
                    execution_time_ms=0,
                    estimated_cost=0.0,
                    status="error",
                    retry_count=total_retries,
                    error_message=err_msg,
                )
                continue

            for attempt in range(max_retries + 1):
                req = LLMRequest(
                    messages=messages,
                    model=model_name,
                    temperature=temperature if temperature is not None else route.temperature,
                    max_tokens=max_tokens if max_tokens is not None else route.max_tokens,
                    timeout_seconds=route.timeout_seconds,
                    json_mode=json_mode,
                    tools=tools,
                    tool_choice=tool_choice,
                    metadata={"agent_name": agent_name, "task_type": task_type, "force_local": force_local},
                )
                attempt_start = time.perf_counter()
                self._in_flight[provider_name] = self._in_flight.get(provider_name, 0) + 1
                try:
                    resp = await asyncio.wait_for(
                        provider.generate(req),
                        timeout=route.timeout_seconds + 1.0,
                    )
                    cost = self.estimate_cost(resp.provider, resp.model_name, resp.input_tokens, resp.output_tokens)
                    metrics = dict(resp.resource_metrics or {})
                    if force_local:
                        metrics["routing_override"] = "admin_force_local"
                    if dispatch_reason and not is_fallback:
                        metrics["parallel_dispatch"] = dispatch_reason
                    await self._log_usage(
                        session,
                        tenant_id=tenant_id,
                        task_id=task_id,
                        step_id=step_id,
                        agent_name=agent_name,
                        provider=resp.provider,
                        model_name=resp.model_name,
                        input_tokens=resp.input_tokens,
                        output_tokens=resp.output_tokens,
                        total_tokens=resp.total_tokens,
                        execution_time_ms=resp.execution_time_ms,
                        estimated_cost=cost,
                        status="fallback_success" if is_fallback else "success",
                        retry_count=total_retries,
                        error_message=None,
                        metrics_json=metrics,
                    )
                    return resp
                except Exception as exc:
                    elapsed_ms = int((time.perf_counter() - attempt_start) * 1000)
                    last_error = exc
                    logger.warning(
                        "LLM call failed (provider=%s, model=%s, attempt=%d): %s",
                        provider_name,
                        model_name,
                        attempt + 1,
                        exc,
                    )
                    await self._log_usage(
                        session,
                        tenant_id=tenant_id,
                        task_id=task_id,
                        step_id=step_id,
                        agent_name=agent_name,
                        provider=provider_name,
                        model_name=model_name,
                        input_tokens=est_in_tokens,
                        output_tokens=0,
                        total_tokens=est_in_tokens,
                        execution_time_ms=elapsed_ms,
                        estimated_cost=0.0,
                        status="error",
                        retry_count=total_retries,
                        error_message=str(exc)[:1000],
                    )
                    total_retries += 1
                finally:
                    self._in_flight[provider_name] = max(0, self._in_flight.get(provider_name, 1) - 1)

        logger.error("All LLM providers exhausted for agent '%s'. Last error: %s", agent_name, last_error)
        raise LLMAllProvidersExhaustedError(self.settings.overloaded_message)

    async def _log_usage(
        self,
        session: AsyncSession,
        *,
        tenant_id: str,
        task_id: str | None,
        step_id: str | None,
        agent_name: str,
        provider: str,
        model_name: str,
        input_tokens: int,
        output_tokens: int,
        total_tokens: int,
        execution_time_ms: int,
        estimated_cost: float,
        status: str,
        retry_count: int,
        error_message: str | None,
        metrics_json: dict[str, Any] | None = None,
    ) -> None:
        log_row = LLMUsageLog(
            tenant_id=tenant_id,
            task_id=task_id,
            step_id=step_id,
            agent_name=agent_name,
            provider=provider,
            model_name=model_name,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            execution_time_ms=execution_time_ms,
            estimated_cost=estimated_cost,
            status=status,
            retry_count=retry_count,
            error_message=error_message,
            metrics_json=metrics_json or {},
        )
        session.add(log_row)
        await session.flush()

    @staticmethod
    async def get_task_usage_summary(
        session: AsyncSession,
        tenant_id: str,
        task_id: str,
    ) -> dict[str, Any]:
        stmt = (
            select(LLMUsageLog)
            .where(LLMUsageLog.tenant_id == tenant_id, LLMUsageLog.task_id == task_id)
            .order_by(LLMUsageLog.created_at.asc())
        )
        logs = (await session.execute(stmt)).scalars().all()

        agg_stmt = select(
            func.count(LLMUsageLog.id),
            func.coalesce(func.sum(LLMUsageLog.input_tokens), 0),
            func.coalesce(func.sum(LLMUsageLog.output_tokens), 0),
            func.coalesce(func.sum(LLMUsageLog.total_tokens), 0),
            func.coalesce(func.sum(LLMUsageLog.execution_time_ms), 0),
            func.coalesce(func.sum(LLMUsageLog.estimated_cost), 0.0),
        ).where(LLMUsageLog.tenant_id == tenant_id, LLMUsageLog.task_id == task_id)
        count, in_tok, out_tok, tot_tok, exec_ms, est_cost = (await session.execute(agg_stmt)).one()

        by_agent: dict[str, dict[str, Any]] = {}
        by_model: dict[str, dict[str, Any]] = {}
        for row in logs:
            bucket = by_agent.setdefault(
                row.agent_name,
                {"calls": 0, "total_tokens": 0, "execution_time_ms": 0, "estimated_cost": 0.0, "errors": 0},
            )
            bucket["calls"] += 1
            bucket["total_tokens"] += row.total_tokens
            bucket["execution_time_ms"] += row.execution_time_ms
            bucket["estimated_cost"] = round(bucket["estimated_cost"] + row.estimated_cost, 6)
            if row.status == "error":
                bucket["errors"] += 1

            model_key = f"{row.provider}/{row.model_name}"
            mb = by_model.setdefault(
                model_key,
                {
                    "provider": row.provider,
                    "model_name": row.model_name,
                    "calls": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0,
                    "execution_time_ms": 0,
                    "estimated_cost": 0.0,
                    "errors": 0,
                },
            )
            mb["calls"] += 1
            mb["input_tokens"] += row.input_tokens
            mb["output_tokens"] += row.output_tokens
            mb["total_tokens"] += row.total_tokens
            mb["execution_time_ms"] += row.execution_time_ms
            mb["estimated_cost"] = round(mb["estimated_cost"] + row.estimated_cost, 6)
            if row.status == "error":
                mb["errors"] += 1

        return {
            "task_id": task_id,
            "total_calls": int(count),
            "input_tokens": int(in_tok),
            "output_tokens": int(out_tok),
            "total_tokens": int(tot_tok),
            "execution_time_ms": int(exec_ms),
            "estimated_cost": round(float(est_cost), 6),
            "by_agent": by_agent,
            "by_model": by_model,
            "logs": [
                {
                    "id": row.id,
                    "step_id": row.step_id,
                    "agent_name": row.agent_name,
                    "provider": row.provider,
                    "model_name": row.model_name,
                    "input_tokens": row.input_tokens,
                    "output_tokens": row.output_tokens,
                    "total_tokens": row.total_tokens,
                    "execution_time_ms": row.execution_time_ms,
                    "estimated_cost": row.estimated_cost,
                    "status": row.status,
                    "retry_count": row.retry_count,
                    "error_message": row.error_message,
                    "resource_metrics": row.metrics_json or {},
                    "created_at": row.created_at.isoformat() if row.created_at else None,
                }
                for row in logs
            ],
        }


_llm_router: LLMRouter | None = None


def get_llm_router() -> LLMRouter:
    global _llm_router
    if _llm_router is None:
        _llm_router = LLMRouter()
    return _llm_router


def set_llm_router(router: LLMRouter) -> None:
    global _llm_router
    _llm_router = router
