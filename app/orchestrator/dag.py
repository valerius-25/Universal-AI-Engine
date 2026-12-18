"""DAG validation (cycle detection, dependency resolution, max_steps) and preset workflows."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any


class DAGValidationError(ValueError):
    """Raised when a task DAG is invalid (cycle, missing dependency, too many steps, etc.)."""


@dataclass
class StepSpec:
    step_key: str
    agent_name: str
    action: str = "execute"
    depends_on: list[str] = field(default_factory=list)
    input_data: dict[str, Any] = field(default_factory=dict)
    max_retries: int = 1
    timeout_seconds: float = 45.0
    requires_confirmation: bool = False


def validate_dag(steps: list[StepSpec], max_steps: int) -> list[str]:
    """Validate step uniqueness, max_steps limit, dependency existence, and acyclicity (Kahn's algorithm).

    Returns a valid topological ordering of step keys.
    """
    if not steps:
        raise DAGValidationError("DAG must contain at least one step.")

    if len(steps) > max_steps:
        raise DAGValidationError(
            f"DAG has {len(steps)} steps which exceeds max_steps={max_steps}."
        )

    step_keys: list[str] = []
    seen: set[str] = set()
    for step in steps:
        if not step.step_key or not step.step_key.strip():
            raise DAGValidationError("Every step must have a non-empty step_key.")
        if step.step_key in seen:
            raise DAGValidationError(f"Duplicate step_key detected: '{step.step_key}'.")
        seen.add(step.step_key)
        step_keys.append(step.step_key)

    in_degree: dict[str, int] = {k: 0 for k in step_keys}
    adjacency: dict[str, list[str]] = {k: [] for k in step_keys}

    for step in steps:
        for dep in step.depends_on:
            if dep == step.step_key:
                raise DAGValidationError(f"Self-dependency cycle detected on step '{step.step_key}'.")
            if dep not in seen:
                raise DAGValidationError(
                    f"Step '{step.step_key}' depends on unknown step '{dep}'."
                )
            adjacency[dep].append(step.step_key)
            in_degree[step.step_key] += 1

    queue = deque([k for k in step_keys if in_degree[k] == 0])
    topo_order: list[str] = []

    while queue:
        current = queue.popleft()
        topo_order.append(current)
        for nxt in adjacency[current]:
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                queue.append(nxt)

    if len(topo_order) != len(steps):
        remaining = [k for k, deg in in_degree.items() if deg > 0]
        raise DAGValidationError(
            f"Cycle detected in DAG involving steps: {', '.join(remaining)}."
        )

    return topo_order


def build_preset_steps(task_type: str, goal: str, input_payload: dict[str, Any]) -> list[StepSpec]:
    """Generate sensible multi-step DAGs for built-in business workflows when explicit steps aren't provided."""
    if task_type == "lead_to_deal_pipeline":
        return [
            StepSpec(
                step_key="discover_leads",
                agent_name="customer_search",
                action="search_leads",
                depends_on=[],
                input_data={
                    "query": input_payload.get("query", goal),
                    "city": input_payload.get("city"),
                    "industry": input_payload.get("industry"),
                    "save_to_crm": input_payload.get("save_to_crm", True),
                    "limit": input_payload.get("limit", 5),
                    **(
                        {"offline_only": input_payload["offline_only"]}
                        if "offline_only" in input_payload
                        else {}
                    ),
                    **(
                        {"allow_fallback_directory": input_payload["allow_fallback_directory"]}
                        if "allow_fallback_directory" in input_payload
                        else {}
                    ),
                },
            ),
            StepSpec(
                step_key="qualify_and_propose_deal",
                agent_name="sales",
                action="analyze_and_propose",
                depends_on=["discover_leads"],
                input_data={
                    "propose_deal": input_payload.get("propose_deal", True),
                    "create_followup_task": input_payload.get("create_followup_task", True),
                    "offer_description": input_payload.get("offer_description"),
                    "deal_amount": input_payload.get("deal_amount", 5000.0),
                    "currency": input_payload.get("currency", "USD"),
                },
            ),
        ]

    if task_type == "support_ticket_resolution":
        return [
            StepSpec(
                step_key="resolve_support_inquiry",
                agent_name="support",
                action="analyze_and_answer",
                depends_on=[],
                input_data={
                    "message": input_payload.get("message", goal),
                    "session_id": input_payload.get("session_id"),
                    "customer_id": input_payload.get("customer_id"),
                    "create_crm_task": input_payload.get("create_crm_task", True),
                },
            )
        ]

    if task_type == "sales_analytics_report":
        return [
            StepSpec(
                step_key="generate_analytics_report",
                agent_name="analytics",
                action="generate_report",
                depends_on=[],
                input_data=input_payload,
            )
        ]

    if task_type == "growth_overview_parallel":
        # Demonstrates parallel fan-out (analytics + lead discovery) -> sales synthesis
        return [
            StepSpec(
                step_key="revenue_analytics",
                agent_name="analytics",
                action="generate_report",
                depends_on=[],
                input_data=input_payload,
            ),
            StepSpec(
                step_key="market_prospecting",
                agent_name="customer_search",
                action="search_leads",
                depends_on=[],
                input_data={
                    "query": input_payload.get("query", goal),
                    "save_to_crm": False,
                    "limit": input_payload.get("limit", 3),
                },
            ),
            StepSpec(
                step_key="sales_action_plan",
                agent_name="sales",
                action="analyze_and_propose",
                depends_on=["revenue_analytics", "market_prospecting"],
                input_data={"propose_deal": input_payload.get("propose_deal", False)},
            ),
        ]

    raise DAGValidationError(
        f"No explicit steps provided and unknown preset task_type '{task_type}'. "
        "Provide `steps` or use one of: lead_to_deal_pipeline, support_ticket_resolution, "
        "sales_analytics_report, growth_overview_parallel."
    )
