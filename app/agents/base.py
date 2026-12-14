"""Base agent contract and shared execution context."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.llm.router import LLMRouter


@dataclass
class PendingActionProposal:
    action_type: str  # create_deal | update_deal | bulk_create_leads | step_confirmation
    summary: str
    payload: dict[str, Any]


@dataclass
class AgentStepResult:
    output: dict[str, Any] = field(default_factory=dict)
    pending_action: PendingActionProposal | None = None


@dataclass
class AgentExecutionContext:
    tenant_id: str
    user_id: str | None
    task_id: str
    task_type: str
    goal: str
    step_id: str
    step_key: str
    action: str
    input_data: dict[str, Any]
    task_input: dict[str, Any]
    upstream_outputs: dict[str, dict[str, Any]]
    llm_router: LLMRouter
    force_local: bool = False
    local_model_override: str | None = None
    parallel_slot: int = 0


class BaseAgent(ABC):
    name: str = "base"

    @abstractmethod
    async def execute(
        self,
        session: AsyncSession,
        ctx: AgentExecutionContext,
    ) -> AgentStepResult:
        raise NotImplementedError

    async def execute_approved_action(
        self,
        session: AsyncSession,
        *,
        tenant_id: str,
        user_id: str | None,
        action_type: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        """Default handler when a HITL PendingAction is approved."""
        return {"approved": True, "action_type": action_type, "applied_payload": payload}
