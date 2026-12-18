"""Async DAG Orchestrator supporting parallel execution, retries, timeouts, resume, and HITL."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import selectinload

from app.agents.base import AgentExecutionContext, AgentStepResult, BaseAgent, PendingActionProposal
from app.db.models import PendingAction, Task, TaskStep
from app.db.session import (
    enable_db_rls_bypass,
    get_db_manager,
    reset_db_tenant_context,
    set_db_tenant_context,
)
from app.llm.providers import LLMAllProvidersExhaustedError
from app.llm.router import LLMRouter, get_llm_router
from app.orchestrator.dag import DAGValidationError, StepSpec, validate_dag
from app.security.audit import record_audit_log

logger = logging.getLogger(__name__)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class DAGOrchestrator:
    def __init__(
        self,
        agents: dict[str, BaseAgent],
        llm_router: LLMRouter | None = None,
        session_factory: async_sessionmaker[AsyncSession] | None = None,
    ) -> None:
        self.agents = agents
        self.llm_router = llm_router or get_llm_router()
        self._session_factory = session_factory
        self._background_tasks: set[asyncio.Task[Any]] = set()

    @asynccontextmanager
    async def _tenant_session(self, tenant_id: str):
        """Yield an AsyncSession bound to PostgreSQL RLS `app.current_tenant_id` and reset it on exit."""
        async with self.session_factory() as session:
            await set_db_tenant_context(session, tenant_id)
            try:
                yield session
            finally:
                await reset_db_tenant_context(session)

    def schedule_background_execution(self, tenant_id: str, task_id: str) -> asyncio.Task[Any]:
        """Run `execute_task` asynchronously in the background without holding an HTTP connection open."""
        async def _runner() -> None:
            try:
                await self.execute_task(tenant_id, task_id)
            except Exception:
                logger.exception("Unhandled error in background DAG task %s", task_id)

        bg = asyncio.create_task(_runner(), name=f"dag-task-{task_id}")
        self._background_tasks.add(bg)
        bg.add_done_callback(self._background_tasks.discard)
        return bg

    async def shutdown_background_tasks(self, timeout: float = 5.0) -> None:
        """Gracefully cancel and await tracked background DAG tasks on server shutdown."""
        if not self._background_tasks:
            return
        pending = list(self._background_tasks)
        for t in pending:
            t.cancel()
        await asyncio.wait(pending, timeout=timeout)

    async def recover_interrupted_tasks(self) -> int:
        """On server startup, transition any tasks/steps left stuck in `running` due to restart/crash.

        Marks stuck steps as `failed` and tasks as `interrupted` so callers can inspect status
        and safely continue via `POST /tasks/{id}/resume` without repeating completed steps.
        """
        async with self.session_factory() as session:
            await enable_db_rls_bypass(session)
            try:
                stuck_steps = (
                    await session.execute(select(TaskStep).where(TaskStep.status == "running"))
                ).scalars().all()
                for s in stuck_steps:
                    s.status = "failed"
                    s.error_message = (
                        "Interrupted by server restart; safe to resume via POST /tasks/{id}/resume."
                    )
                    s.completed_at = _utcnow()

                stuck_tasks = (
                    await session.execute(select(Task).where(Task.status == "running"))
                ).scalars().all()
                for t in stuck_tasks:
                    t.status = "interrupted"
                    t.error_message = (
                        "Task was interrupted by server restart. Call POST /tasks/{id}/resume "
                        "to continue from the interrupted step without re-running completed steps."
                    )

                await session.commit()
                if stuck_tasks or stuck_steps:
                    logger.warning(
                        "Recovered %d interrupted task(s) and %d running step(s) on startup.",
                        len(stuck_tasks),
                        len(stuck_steps),
                    )
                return len(stuck_tasks)
            finally:
                await reset_db_tenant_context(session)

    @property
    def session_factory(self) -> async_sessionmaker[AsyncSession]:
        if self._session_factory is not None:
            return self._session_factory
        return get_db_manager().session_factory

    async def create_task(
        self,
        session: AsyncSession,
        *,
        tenant_id: str,
        user_id: str | None,
        title: str,
        goal: str,
        task_type: str,
        steps: list[StepSpec],
        input_payload: dict[str, Any],
        max_steps: int,
        idempotency_key: str | None = None,
        ip_address: str | None = None,
    ) -> tuple[Task, bool]:
        """Validate DAG and create Task + TaskStep rows. Returns (task, created_new)."""
        if idempotency_key:
            existing_stmt = (
                select(Task)
                .options(selectinload(Task.steps))
                .where(Task.tenant_id == tenant_id, Task.idempotency_key == idempotency_key)
            )
            existing = (await session.execute(existing_stmt)).scalar_one_or_none()
            if existing is not None:
                return existing, False

        topo_order = validate_dag(steps, max_steps=max_steps)
        order_map = {key: idx for idx, key in enumerate(topo_order)}

        for s in steps:
            if s.agent_name not in self.agents:
                raise DAGValidationError(
                    f"Unknown agent '{s.agent_name}' in step '{s.step_key}'. "
                    f"Available agents: {', '.join(sorted(self.agents.keys()))}."
                )

        task = Task(
            tenant_id=tenant_id,
            created_by_user_id=user_id,
            title=title,
            goal=goal,
            task_type=task_type,
            status="pending",
            input_payload=input_payload,
            max_steps=max_steps,
            idempotency_key=idempotency_key,
        )
        session.add(task)
        await session.flush()

        for s in sorted(steps, key=lambda x: order_map[x.step_key]):
            step_row = TaskStep(
                tenant_id=tenant_id,
                task_id=task.id,
                order_index=order_map[s.step_key],
                step_key=s.step_key,
                agent_name=s.agent_name,
                action=s.action,
                depends_on=list(s.depends_on),
                input_data=dict(s.input_data),
                status="pending",
                max_retries=s.max_retries,
                timeout_seconds=s.timeout_seconds,
                requires_confirmation=s.requires_confirmation,
            )
            session.add(step_row)

        await record_audit_log(
            session,
            tenant_id=tenant_id,
            user_id=user_id,
            actor_type="user",
            action="task.create",
            resource_type="task",
            resource_id=task.id,
            details={"title": title, "task_type": task_type, "step_count": len(steps)},
            ip_address=ip_address,
        )
        await session.commit()

        loaded = await self._load_task(session, tenant_id, task.id)
        assert loaded is not None
        return loaded, True

    async def execute_task(self, tenant_id: str, task_id: str) -> Task:
        """Execute all runnable DAG waves in parallel until completion, failure, or HITL pause."""
        async with self._tenant_session(tenant_id) as session:
            task = await self._load_task(session, tenant_id, task_id)
            if task is None:
                raise ValueError(f"Task '{task_id}' not found.")
            task.status = "running"
            task.error_message = None
            await session.commit()

        while True:
            async with self._tenant_session(tenant_id) as session:
                task = await self._load_task(session, tenant_id, task_id)
                assert task is not None
                steps_by_key = {s.step_key: s for s in task.steps}

                completed_keys = {k for k, s in steps_by_key.items() if s.status == "completed"}
                failed_steps = [s for s in task.steps if s.status == "failed"]
                waiting_steps = [s for s in task.steps if s.status == "waiting_confirmation"]
                pending_steps = [s for s in task.steps if s.status == "pending"]

                # Find all pending steps whose dependencies are ALL completed
                ready_steps = [
                    s
                    for s in pending_steps
                    if all(dep in completed_keys for dep in (s.depends_on or []))
                ]

                if not ready_steps:
                    # Determine terminal or paused state
                    if waiting_steps:
                        task.status = "waiting_confirmation"
                    elif failed_steps:
                        overloaded_steps = [
                            s for s in failed_steps
                            if s.error_message and "overloaded" in s.error_message.lower()
                        ]
                        if overloaded_steps:
                            task.status = "deferred"
                            task.error_message = overloaded_steps[0].error_message
                        else:
                            task.status = "failed"
                            task.error_message = "; ".join(
                                f"{s.step_key}: {s.error_message}" for s in failed_steps
                            )
                    elif all(s.status in ("completed", "skipped") for s in task.steps):
                        task.status = "completed"
                        task.completed_at = _utcnow()
                        task.result_payload = {
                            s.step_key: s.output_data for s in task.steps
                        }
                    else:
                        # Blocked pending steps (e.g. upstream failed/skipped)
                        task.status = "failed"
                        task.error_message = "DAG execution stalled due to unsatisfied dependencies."
                    await session.commit()
                    return await self._load_task_required(session, tenant_id, task_id)

                # Snapshot shared context before parallel wave
                wave_specs = [
                    (
                        s.id,
                        s.step_key,
                        s.agent_name,
                        s.action,
                        dict(s.input_data or {}),
                        s.max_retries,
                        s.timeout_seconds,
                        s.requires_confirmation,
                        {
                            dep: dict(steps_by_key[dep].output_data or {})
                            for dep in (s.depends_on or [])
                        },
                    )
                    for s in ready_steps
                ]
                task_meta = {
                    "user_id": task.created_by_user_id,
                    "task_type": task.task_type,
                    "goal": task.goal,
                    "input_payload": dict(task.input_payload or {}),
                }

            # Run independent ready steps concurrently with isolated DB sessions per step.
            # Pass parallel_slot (0, 1, 2...) so LLMRouter spreads parallel steps across Primary + Backup Cloud APIs!
            await asyncio.gather(
                *(
                    self._execute_single_step(
                        tenant_id=tenant_id,
                        task_id=task_id,
                        task_meta=task_meta,
                        step_id=step_id,
                        step_key=step_key,
                        agent_name=agent_name,
                        action=action,
                        input_data=input_data,
                        max_retries=max_retries,
                        timeout_seconds=timeout_seconds,
                        requires_confirmation=requires_confirmation,
                        upstream_outputs=upstream_outputs,
                        parallel_slot=slot_idx if len(wave_specs) > 1 else 0,
                    )
                    for slot_idx, (
                        step_id,
                        step_key,
                        agent_name,
                        action,
                        input_data,
                        max_retries,
                        timeout_seconds,
                        requires_confirmation,
                        upstream_outputs,
                    ) in enumerate(wave_specs)
                )
            )

    async def _execute_single_step(
        self,
        *,
        tenant_id: str,
        task_id: str,
        task_meta: dict[str, Any],
        step_id: str,
        step_key: str,
        agent_name: str,
        action: str,
        input_data: dict[str, Any],
        max_retries: int,
        timeout_seconds: float,
        requires_confirmation: bool,
        upstream_outputs: dict[str, dict[str, Any]],
        parallel_slot: int = 0,
    ) -> None:
        agent = self.agents.get(agent_name)
        if agent is None:
            async with self._tenant_session(tenant_id) as session:
                step = await session.get(TaskStep, step_id)
                if step:
                    step.status = "failed"
                    step.error_message = f"Agent '{agent_name}' not registered."
                    await session.commit()
            return

        async with self._tenant_session(tenant_id) as session:
            step = await session.get(TaskStep, step_id)
            assert step is not None
            step.status = "running"
            step.started_at = _utcnow()
            step.error_message = None
            await session.commit()

        last_exc: Exception | None = None
        attempts_allowed = max(0, int(max_retries)) + 1

        for attempt in range(attempts_allowed):
            async with self._tenant_session(tenant_id) as session:
                ctx = AgentExecutionContext(
                    tenant_id=tenant_id,
                    user_id=task_meta["user_id"],
                    task_id=task_id,
                    task_type=task_meta["task_type"],
                    goal=task_meta["goal"],
                    step_id=step_id,
                    step_key=step_key,
                    action=action,
                    input_data=input_data,
                    task_input=task_meta["input_payload"],
                    upstream_outputs=upstream_outputs,
                    llm_router=self.llm_router,
                    force_local=bool(task_meta["input_payload"].get("_force_local_model", False)),
                    local_model_override=task_meta["input_payload"].get("_local_model_override"),
                    parallel_slot=parallel_slot,
                )
                try:
                    result: AgentStepResult = await asyncio.wait_for(
                        agent.execute(session, ctx),
                        timeout=timeout_seconds,
                    )
                    step = await session.get(TaskStep, step_id)
                    assert step is not None
                    step.retry_count = attempt

                    proposal: PendingActionProposal | None = result.pending_action
                    if proposal is None and requires_confirmation:
                        proposal = PendingActionProposal(
                            action_type="step_confirmation",
                            summary=f"Confirmation required before finalizing step '{step_key}' ({agent_name}.{action}).",
                            payload=result.output,
                        )

                    if proposal is not None:
                        pending_action = PendingAction(
                            tenant_id=tenant_id,
                            task_id=task_id,
                            step_id=step_id,
                            action_type=proposal.action_type,
                            agent_name=agent_name,
                            summary=proposal.summary,
                            payload=proposal.payload,
                            status="pending",
                        )
                        session.add(pending_action)
                        await session.flush()
                        step.status = "waiting_confirmation"
                        step.output_data = {
                            **result.output,
                            "pending_action_id": pending_action.id,
                            "awaiting_confirmation": True,
                        }
                        await record_audit_log(
                            session,
                            tenant_id=tenant_id,
                            user_id=task_meta["user_id"],
                            actor_type="agent",
                            action="hitl.pending_action_created",
                            resource_type="pending_action",
                            resource_id=pending_action.id,
                            details={
                                "task_id": task_id,
                                "step_key": step_key,
                                "action_type": proposal.action_type,
                            },
                        )
                    else:
                        step.status = "completed"
                        step.output_data = result.output
                        step.completed_at = _utcnow()

                    await session.commit()
                    return
                except LLMAllProvidersExhaustedError as exc:
                    # Preserve all failed provider telemetry logs in llm_usage_logs and defer cleanly
                    step = await session.get(TaskStep, step_id)
                    if step is not None:
                        step.status = "failed"
                        step.retry_count = attempt
                        step.error_message = str(exc)
                        step.completed_at = _utcnow()
                    await session.commit()
                    return
                except Exception as exc:
                    last_exc = exc
                    await session.rollback()
                    logger.warning(
                        "Step '%s' failed on attempt %d/%d: %s",
                        step_key,
                        attempt + 1,
                        attempts_allowed,
                        exc,
                    )

        # Exhausted retries -> mark step failed
        async with self._tenant_session(tenant_id) as session:
            step = await session.get(TaskStep, step_id)
            if step is not None:
                step.status = "failed"
                step.retry_count = attempts_allowed - 1
                step.error_message = (
                    f"Timeout after {timeout_seconds}s"
                    if isinstance(last_exc, asyncio.TimeoutError)
                    else str(last_exc)
                )
                step.completed_at = _utcnow()
                await session.commit()

    async def resume_task(
        self,
        *,
        tenant_id: str,
        task_id: str,
        user_id: str | None,
        override_step_inputs: dict[str, dict[str, Any]] | None = None,
        ip_address: str | None = None,
        run_in_background: bool = False,
    ) -> Task:
        """Resume a failed/interrupted/deferred task from failed steps WITHOUT re-running completed steps."""
        async with self._tenant_session(tenant_id) as session:
            task = await self._load_task(session, tenant_id, task_id)
            if task is None:
                raise ValueError(f"Task '{task_id}' not found.")
            if task.status == "completed":
                return task
            if task.status == "waiting_confirmation":
                raise ValueError(
                    "Task is waiting for human confirmation. Use POST /actions/{action_id}/decision."
                )

            reset_keys: list[str] = []
            for step in task.steps:
                if step.status in ("failed", "running"):
                    step.status = "pending"
                    step.error_message = None
                    step.retry_count = 0
                    step.completed_at = None
                    if override_step_inputs and step.step_key in override_step_inputs:
                        merged = dict(step.input_data or {})
                        merged.update(override_step_inputs[step.step_key])
                        step.input_data = merged
                    reset_keys.append(step.step_key)

            task.status = "pending" if run_in_background else "running"
            task.error_message = None
            await record_audit_log(
                session,
                tenant_id=tenant_id,
                user_id=user_id,
                actor_type="user",
                action="task.resume",
                resource_type="task",
                resource_id=task.id,
                details={"reset_steps": reset_keys, "run_in_background": run_in_background},
                ip_address=ip_address,
            )
            await session.commit()
            if run_in_background:
                self.schedule_background_execution(tenant_id, task_id)
                return await self._load_task_required(session, tenant_id, task_id)

        return await self.execute_task(tenant_id, task_id)

    async def decide_pending_action(
        self,
        *,
        tenant_id: str,
        action_id: str,
        decision: str,
        user_id: str,
        comment: str | None = None,
        ip_address: str | None = None,
    ) -> tuple[PendingAction, Task]:
        """Approve or reject a HITL PendingAction and continue or cancel the DAG."""
        if decision not in ("approve", "reject"):
            raise ValueError("Decision must be 'approve' or 'reject'.")

        async with self._tenant_session(tenant_id) as session:
            stmt = select(PendingAction).where(
                PendingAction.id == action_id,
                PendingAction.tenant_id == tenant_id,
            )
            action = (await session.execute(stmt)).scalar_one_or_none()
            if action is None:
                raise LookupError(f"Pending action '{action_id}' not found.")
            if action.status != "pending":
                raise ValueError(f"Pending action '{action_id}' is already '{action.status}'.")

            step = await session.get(TaskStep, action.step_id)
            task = await self._load_task(session, tenant_id, action.task_id)
            if step is None or task is None:
                raise LookupError("Associated task or step not found.")

            action.decided_by_user_id = user_id
            action.decision_comment = comment
            action.decided_at = _utcnow()

            if decision == "approve":
                agent = self.agents.get(action.agent_name)
                if agent is not None:
                    applied_result = await agent.execute_approved_action(
                        session,
                        tenant_id=tenant_id,
                        user_id=user_id,
                        action_type=action.action_type,
                        payload=dict(action.payload or {}),
                    )
                else:
                    applied_result = {"approved": True, "payload": action.payload}

                action.status = "approved"
                step.status = "completed"
                step.completed_at = _utcnow()
                step.output_data = {
                    **(step.output_data or {}),
                    "awaiting_confirmation": False,
                    "confirmed": True,
                    "decision": "approved",
                    "execution_result": applied_result,
                }
                await record_audit_log(
                    session,
                    tenant_id=tenant_id,
                    user_id=user_id,
                    actor_type="user",
                    action="hitl.action_approved",
                    resource_type="pending_action",
                    resource_id=action.id,
                    details={"task_id": task.id, "step_key": step.step_key, "comment": comment},
                    ip_address=ip_address,
                )
                await session.commit()
                task_id = task.id
            else:
                action.status = "rejected"
                step.status = "skipped"
                step.completed_at = _utcnow()
                step.output_data = {
                    **(step.output_data or {}),
                    "awaiting_confirmation": False,
                    "confirmed": False,
                    "decision": "rejected",
                    "rejection_comment": comment,
                }
                task.status = "cancelled"
                task.error_message = f"Action '{action.action_type}' rejected by user: {comment or 'no comment'}"
                await record_audit_log(
                    session,
                    tenant_id=tenant_id,
                    user_id=user_id,
                    actor_type="user",
                    action="hitl.action_rejected",
                    resource_type="pending_action",
                    resource_id=action.id,
                    details={"task_id": task.id, "step_key": step.step_key, "comment": comment},
                    ip_address=ip_address,
                )
                await session.commit()
                loaded_task = await self._load_task_required(session, tenant_id, task.id)
                return action, loaded_task

        # If approved, resume executing remaining downstream DAG steps!
        updated_task = await self.execute_task(tenant_id, task_id)
        async with self._tenant_session(tenant_id) as session:
            reloaded_action = await session.get(PendingAction, action_id)
            assert reloaded_action is not None
            return reloaded_action, updated_task

    @staticmethod
    async def _load_task(session: AsyncSession, tenant_id: str, task_id: str) -> Task | None:
        stmt = (
            select(Task)
            .options(selectinload(Task.steps))
            .where(Task.id == task_id, Task.tenant_id == tenant_id)
        )
        return (await session.execute(stmt)).scalar_one_or_none()

    async def _load_task_required(self, session: AsyncSession, tenant_id: str, task_id: str) -> Task:
        task = await self._load_task(session, tenant_id, task_id)
        assert task is not None
        return task
