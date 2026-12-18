"""Tasks, DAG execution, resume, LLM usage stats, and HITL Pending Actions endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Response, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.api.deps import get_orchestrator
from app.config import get_settings
from app.db.models import LLMUsageLog, PendingAction, Task
from app.db.session import get_db_session
from app.llm.router import LLMRouter
from app.orchestrator.dag import DAGValidationError, StepSpec, build_preset_steps
from app.schemas.schemas import (
    ActionDecisionRequest,
    ActionDecisionResponse,
    PendingActionResponse,
    TaskCreateRequest,
    TaskResponse,
    TaskResumeRequest,
)
from app.security.audit import record_audit_log
from app.security.auth import AuthContext, require_permission
from app.security.guard import (
    CrossTenantAccessError,
    PromptInjectionError,
    assert_no_cross_tenant_payload,
    assert_safe_payload,
)
from app.security.rbac import has_user_permission

router = APIRouter(tags=["Tasks & Orchestration"])


@router.post("/tasks", response_model=TaskResponse, status_code=status.HTTP_201_CREATED)
async def create_and_run_task(
    payload: TaskCreateRequest,
    response: Response,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    auth: AuthContext = Depends(require_permission("tasks:create")),
    session: AsyncSession = Depends(get_db_session),
) -> TaskResponse:
    # Prompt injection & cross-tenant access guard on user goal & payload
    req_scan_obj = {
        "title": payload.title,
        "goal": payload.goal,
        "input_payload": payload.input_payload,
        "steps": [s.model_dump() for s in (payload.steps or [])],
    }
    try:
        assert_safe_payload(req_scan_obj, path="task_request")
    except PromptInjectionError as exc:
        await record_audit_log(
            session,
            tenant_id=auth.tenant_id,
            user_id=auth.user_id,
            actor_type="user",
            action="security.prompt_injection_blocked",
            resource_type="task",
            details={"rule": exc.matched_pattern, "message": str(exc)},
            ip_address=auth.ip_address,
        )
        await session.commit()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    try:
        assert_no_cross_tenant_payload(req_scan_obj, auth.tenant_slug, auth.tenant_id)
    except CrossTenantAccessError as exc:
        await record_audit_log(
            session,
            tenant_id=auth.tenant_id,
            user_id=auth.user_id,
            actor_type="user",
            action="security.cross_tenant_request_blocked",
            resource_type="task",
            details={"requested_tenant": exc.target_tenant, "caller_tenant": auth.tenant_slug},
            ip_address=auth.ip_address,
        )
        await session.commit()
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(exc),
        ) from exc

    settings = get_settings()
    max_steps = payload.max_steps or settings.default_max_steps

    # Admin-only local model override
    task_input_payload = dict(payload.input_payload)
    if payload.force_local_model:
        if not has_user_permission(auth.role, "routing:force_local"):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Only admin users can force tasks onto the local Ollama model.",
            )
        task_input_payload["_force_local_model"] = True
        if payload.local_model:
            task_input_payload["_local_model_override"] = payload.local_model
        await record_audit_log(
            session,
            tenant_id=auth.tenant_id,
            user_id=auth.user_id,
            actor_type="user",
            action="routing.admin_force_local_task",
            resource_type="task",
            details={"title": payload.title, "local_model": payload.local_model or settings.ollama_default_model},
            ip_address=auth.ip_address,
        )

    try:
        if payload.steps:
            step_specs = [
                StepSpec(
                    step_key=s.step_key,
                    agent_name=s.agent_name,
                    action=s.action,
                    depends_on=s.depends_on,
                    input_data=s.input_data,
                    max_retries=s.max_retries,
                    timeout_seconds=s.timeout_seconds,
                    requires_confirmation=s.requires_confirmation,
                )
                for s in payload.steps
            ]
        else:
            step_specs = build_preset_steps(
                task_type=payload.task_type,
                goal=payload.goal,
                input_payload=task_input_payload,
            )

        orchestrator = get_orchestrator()
        task, created_new = await orchestrator.create_task(
            session,
            tenant_id=auth.tenant_id,
            user_id=auth.user_id,
            title=payload.title,
            goal=payload.goal,
            task_type=payload.task_type,
            steps=step_specs,
            input_payload=task_input_payload,
            max_steps=max_steps,
            idempotency_key=idempotency_key,
            ip_address=auth.ip_address,
        )
    except DAGValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    if created_new and payload.execute_immediately:
        if payload.run_in_background:
            orchestrator.schedule_background_execution(auth.tenant_id, task.id)
            response.status_code = status.HTTP_202_ACCEPTED
        else:
            task = await orchestrator.execute_task(auth.tenant_id, task.id)

    return TaskResponse.model_validate(task)


@router.get("/tasks", response_model=list[TaskResponse])
async def list_tasks(
    status_filter: str | None = Query(default=None, alias="status"),
    limit: int = Query(default=50, ge=1, le=200),
    auth: AuthContext = Depends(require_permission("tasks:read")),
    session: AsyncSession = Depends(get_db_session),
) -> list[TaskResponse]:
    stmt = (
        select(Task)
        .options(selectinload(Task.steps))
        .where(Task.tenant_id == auth.tenant_id)
        .order_by(Task.created_at.desc())
        .limit(limit)
    )
    if status_filter:
        stmt = stmt.where(Task.status == status_filter)
    rows = (await session.execute(stmt)).scalars().all()
    return [TaskResponse.model_validate(r) for r in rows]


@router.get("/tasks/{task_id}", response_model=TaskResponse)
async def get_task(
    task_id: str,
    auth: AuthContext = Depends(require_permission("tasks:read")),
    session: AsyncSession = Depends(get_db_session),
) -> TaskResponse:
    stmt = (
        select(Task)
        .options(selectinload(Task.steps))
        .where(Task.id == task_id, Task.tenant_id == auth.tenant_id)
    )
    task = (await session.execute(stmt)).scalar_one_or_none()
    if task is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Task not found.")
    return TaskResponse.model_validate(task)


@router.post("/tasks/{task_id}/resume", response_model=TaskResponse)
async def resume_task(
    task_id: str,
    response: Response,
    body: TaskResumeRequest | None = None,
    auth: AuthContext = Depends(require_permission("tasks:resume")),
    session: AsyncSession = Depends(get_db_session),
) -> TaskResponse:
    # Ensure task belongs to caller's tenant
    exists = (
        await session.execute(
            select(Task.id).where(Task.id == task_id, Task.tenant_id == auth.tenant_id)
        )
    ).scalar_one_or_none()
    if exists is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Task not found.")

    if body and body.override_step_inputs:
        try:
            assert_safe_payload(body.override_step_inputs, path="override_step_inputs")
        except PromptInjectionError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    orchestrator = get_orchestrator()
    run_bg = bool(body.run_in_background) if body else False
    try:
        task = await orchestrator.resume_task(
            tenant_id=auth.tenant_id,
            task_id=task_id,
            user_id=auth.user_id,
            override_step_inputs=body.override_step_inputs if body else None,
            ip_address=auth.ip_address,
            run_in_background=run_bg,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc

    if run_bg:
        response.status_code = status.HTTP_202_ACCEPTED
    return TaskResponse.model_validate(task)


@router.get("/tasks/{task_id}/dag")
async def get_task_dag_graph(
    task_id: str,
    auth: AuthContext = Depends(require_permission("tasks:read")),
    session: AsyncSession = Depends(get_db_session),
) -> dict:
    """Return structured DAG graph (waves, nodes, edges, parallel flags, LLM provider per step) for visualization."""
    stmt = (
        select(Task)
        .options(selectinload(Task.steps))
        .where(Task.id == task_id, Task.tenant_id == auth.tenant_id)
    )
    task = (await session.execute(stmt)).scalar_one_or_none()
    if task is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Task not found.")

    usage_rows = (
        await session.execute(
            select(LLMUsageLog)
            .where(LLMUsageLog.tenant_id == auth.tenant_id, LLMUsageLog.task_id == task_id)
            .order_by(LLMUsageLog.created_at.asc())
        )
    ).scalars().all()

    latest_usage_by_step: dict[str, LLMUsageLog] = {}
    for row in usage_rows:
        if row.step_id:
            latest_usage_by_step[row.step_id] = row

    # Compute execution wave depth for each step
    steps_by_key = {s.step_key: s for s in task.steps}
    wave_cache: dict[str, int] = {}

    def _wave_of(key: str) -> int:
        if key in wave_cache:
            return wave_cache[key]
        step = steps_by_key[key]
        deps = step.depends_on or []
        if not deps:
            wave_cache[key] = 0
        else:
            wave_cache[key] = 1 + max(_wave_of(d) for d in deps if d in steps_by_key)
        return wave_cache[key]

    waves_map: dict[int, list[str]] = {}
    nodes: list[dict] = []
    edges: list[dict] = []

    for s in task.steps:
        w = _wave_of(s.step_key)
        waves_map.setdefault(w, []).append(s.step_key)
        u = latest_usage_by_step.get(s.id)
        out = s.output_data or {}
        nodes.append(
            {
                "id": s.step_key,
                "step_id": s.id,
                "agent_name": s.agent_name,
                "action": s.action,
                "status": s.status,
                "wave": w,
                "depends_on": list(s.depends_on or []),
                "provider": (u.provider if u else out.get("provider")),
                "model_name": (u.model_name if u else out.get("model_name")),
                "execution_time_ms": u.execution_time_ms if u else None,
                "parallel_dispatch": (u.metrics_json or {}).get("parallel_dispatch") if u else None,
                "error_message": s.error_message,
            }
        )
        for dep in s.depends_on or []:
            edges.append({"from": dep, "to": s.step_key})

    ordered_waves = [waves_map[i] for i in sorted(waves_map.keys())]
    return {
        "task_id": task.id,
        "title": task.title,
        "task_type": task.task_type,
        "status": task.status,
        "total_waves": len(ordered_waves),
        "has_parallel_steps": any(len(w) > 1 for w in ordered_waves),
        "waves": ordered_waves,
        "nodes": nodes,
        "edges": edges,
    }


@router.get("/tasks/{task_id}/stats")
@router.get("/tasks/{task_id}/usage")
async def get_task_llm_stats(
    task_id: str,
    auth: AuthContext = Depends(require_permission("tasks:read")),
    session: AsyncSession = Depends(get_db_session),
) -> dict:
    exists = (
        await session.execute(
            select(Task.id).where(Task.id == task_id, Task.tenant_id == auth.tenant_id)
        )
    ).scalar_one_or_none()
    if exists is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Task not found.")
    return await LLMRouter.get_task_usage_summary(session, auth.tenant_id, task_id)


@router.get("/actions", response_model=list[PendingActionResponse])
async def list_pending_actions(
    status_filter: str | None = Query(default=None, alias="status"),
    auth: AuthContext = Depends(require_permission("tasks:read")),
    session: AsyncSession = Depends(get_db_session),
) -> list[PendingActionResponse]:
    stmt = (
        select(PendingAction)
        .where(PendingAction.tenant_id == auth.tenant_id)
        .order_by(PendingAction.created_at.desc())
    )
    if status_filter:
        stmt = stmt.where(PendingAction.status == status_filter)
    rows = (await session.execute(stmt)).scalars().all()
    return [PendingActionResponse.model_validate(r) for r in rows]


@router.post("/actions/{action_id}/decision", response_model=ActionDecisionResponse)
async def decide_pending_action(
    action_id: str,
    body: ActionDecisionRequest,
    auth: AuthContext = Depends(require_permission("actions:decide")),
) -> ActionDecisionResponse:
    orchestrator = get_orchestrator()
    try:
        action, task = await orchestrator.decide_pending_action(
            tenant_id=auth.tenant_id,
            action_id=action_id,
            decision=body.decision,
            user_id=auth.user_id,
            comment=body.comment,
            ip_address=auth.ip_address,
        )
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc

    return ActionDecisionResponse(
        action=PendingActionResponse.model_validate(action),
        task=TaskResponse.model_validate(task),
    )
