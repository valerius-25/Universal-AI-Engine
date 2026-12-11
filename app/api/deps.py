"""Shared runtime service dependencies (orchestrator singleton with override hooks for tests)."""

from __future__ import annotations

from app.agents.registry import build_default_agents
from app.llm.router import get_llm_router
from app.orchestrator.engine import DAGOrchestrator

_orchestrator: DAGOrchestrator | None = None


def get_orchestrator() -> DAGOrchestrator:
    global _orchestrator
    if _orchestrator is None:
        _orchestrator = DAGOrchestrator(
            agents=build_default_agents(),
            llm_router=get_llm_router(),
        )
    return _orchestrator


def set_orchestrator(orchestrator: DAGOrchestrator | None) -> None:
    global _orchestrator
    _orchestrator = orchestrator
