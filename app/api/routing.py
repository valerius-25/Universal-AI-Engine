"""Dynamic model routing configuration API (change models per agent/task without code edits)."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.db.models import LLMUsageLog, ModelRoutingConfig
from app.db.session import get_db_session
from app.llm.router import get_llm_router
from app.schemas.schemas import (
    RoutingConfigResponse,
    RoutingConfigUpsertRequest,
    RoutingModeSwitchRequest,
)
from app.security.audit import record_audit_log
from app.security.auth import AuthContext, require_permission

router = APIRouter(prefix="/routing-configs", tags=["LLM Routing"])


@router.get("", response_model=list[RoutingConfigResponse])
async def list_routing_configs(
    auth: AuthContext = Depends(require_permission("routing:read")),
    session: AsyncSession = Depends(get_db_session),
) -> list[RoutingConfigResponse]:
    stmt = (
        select(ModelRoutingConfig)
        .where(ModelRoutingConfig.tenant_id == auth.tenant_id)
        .order_by(ModelRoutingConfig.agent_name.asc())
    )
    rows = (await session.execute(stmt)).scalars().all()
    return [RoutingConfigResponse.model_validate(r) for r in rows]


@router.put("", response_model=RoutingConfigResponse)
async def upsert_routing_config(
    payload: RoutingConfigUpsertRequest,
    auth: AuthContext = Depends(require_permission("routing:write")),
    session: AsyncSession = Depends(get_db_session),
) -> RoutingConfigResponse:
    stmt = select(ModelRoutingConfig).where(
        ModelRoutingConfig.tenant_id == auth.tenant_id,
        ModelRoutingConfig.agent_name == payload.agent_name,
        ModelRoutingConfig.task_type == payload.task_type
        if payload.task_type is not None
        else ModelRoutingConfig.task_type.is_(None),
    )
    existing = (await session.execute(stmt)).scalar_one_or_none()
    if existing is None:
        row = ModelRoutingConfig(
            tenant_id=auth.tenant_id,
            **payload.model_dump(),
        )
        session.add(row)
        action = "routing_config.create"
    else:
        for k, v in payload.model_dump().items():
            setattr(existing, k, v)
        row = existing
        action = "routing_config.update"

    await session.flush()
    await record_audit_log(
        session,
        tenant_id=auth.tenant_id,
        user_id=auth.user_id,
        actor_type="user",
        action=action,
        resource_type="model_routing_config",
        resource_id=row.id,
        details=payload.model_dump(),
        ip_address=auth.ip_address,
    )
    await session.commit()
    await session.refresh(row)
    return RoutingConfigResponse.model_validate(row)


@router.post("/mode", response_model=RoutingConfigResponse)
async def switch_routing_mode_admin(
    payload: RoutingModeSwitchRequest,
    auth: AuthContext = Depends(require_permission("routing:force_local")),
    session: AsyncSession = Depends(get_db_session),
) -> RoutingConfigResponse:
    """Admin command/button to switch tenant default routing between Cloud-First and Force-Local Ollama."""
    settings = get_settings()
    stmt = select(ModelRoutingConfig).where(
        ModelRoutingConfig.tenant_id == auth.tenant_id,
        ModelRoutingConfig.agent_name == "default",
        ModelRoutingConfig.task_type.is_(None),
    )
    row = (await session.execute(stmt)).scalar_one_or_none()
    if row is None:
        row = ModelRoutingConfig(tenant_id=auth.tenant_id, agent_name="default", task_type=None)
        session.add(row)

    local_model = payload.local_model or settings.ollama_default_model
    cloud_model = payload.cloud_model or settings.cloud_llm_default_model

    if payload.mode == "force_local":
        row.primary_provider = "ollama"
        row.primary_model = local_model
        row.fallback_provider = None
        row.fallback_model = None
    else:
        row.primary_provider = settings.cloud_llm_provider_name
        row.primary_model = cloud_model
        row.fallback_provider = "ollama"
        row.fallback_model = local_model

    row.is_active = True
    await session.flush()
    await record_audit_log(
        session,
        tenant_id=auth.tenant_id,
        user_id=auth.user_id,
        actor_type="user",
        action=f"routing.mode_switch.{payload.mode}",
        resource_type="model_routing_config",
        resource_id=row.id,
        details={
            "mode": payload.mode,
            "primary_provider": row.primary_provider,
            "primary_model": row.primary_model,
            "fallback_provider": row.fallback_provider,
            "fallback_model": row.fallback_model,
        },
        ip_address=auth.ip_address,
    )
    await session.commit()
    await session.refresh(row)
    return RoutingConfigResponse.model_validate(row)


@router.get("/providers")
async def get_configured_providers(
    _auth: AuthContext = Depends(require_permission("routing:read")),
) -> dict:
    """Inspect active Global Cloud, Backup Cloud, and Local Ollama providers (without exposing keys)."""
    router_instance = get_llm_router()
    return {
        "providers": router_instance.get_provider_status(),
        "backup_chain": [
            {"provider": prov, "model": model} for prov, model in router_instance.backup_chain
        ],
    }


@router.get("/usage-summary")
async def get_tenant_usage_summary(
    auth: AuthContext = Depends(require_permission("routing:read")),
    session: AsyncSession = Depends(get_db_session),
) -> dict:
    """Return real aggregated Cloud vs Local LLM telemetry from llm_usage_logs for the current tenant."""
    stmt = (
        select(
            LLMUsageLog.provider,
            func.count(LLMUsageLog.id),
            func.coalesce(func.sum(LLMUsageLog.total_tokens), 0),
            func.coalesce(func.sum(LLMUsageLog.execution_time_ms), 0),
            func.coalesce(func.sum(LLMUsageLog.estimated_cost), 0.0),
        )
        .where(LLMUsageLog.tenant_id == auth.tenant_id, LLMUsageLog.status == "success")
        .group_by(LLMUsageLog.provider)
    )
    rows = (await session.execute(stmt)).all()

    cloud = {"calls": 0, "total_tokens": 0, "execution_time_ms": 0, "estimated_cost": 0.0}
    local = {"calls": 0, "total_tokens": 0, "execution_time_ms": 0, "estimated_cost": 0.0}
    for provider, calls, tokens, ms, cost in rows:
        target = local if provider == "ollama" else cloud
        target["calls"] += int(calls or 0)
        target["total_tokens"] += int(tokens or 0)
        target["execution_time_ms"] += int(ms or 0)
        target["estimated_cost"] = round(target["estimated_cost"] + float(cost or 0.0), 6)

    return {"cloud": cloud, "local": local}
