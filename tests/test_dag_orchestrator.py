"""Tests for DAG Orchestrator: validation, cycle detection, max_steps, parallel execution, retries & timeouts."""

from __future__ import annotations

import asyncio
import time

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.base import AgentExecutionContext, AgentStepResult, BaseAgent


class SleepEchoAgent(BaseAgent):
    name = "sleep_echo"

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def execute(self, session: AsyncSession, ctx: AgentExecutionContext) -> AgentStepResult:
        self.calls.append(ctx.step_key)
        delay = float(ctx.input_data.get("delay", 0.0))
        if delay > 0:
            await asyncio.sleep(delay)
        return AgentStepResult(
            output={
                "step_key": ctx.step_key,
                "echo": ctx.input_data.get("value"),
                "received_upstream": list(ctx.upstream_outputs.keys()),
                "upstream_data": ctx.upstream_outputs,
            }
        )


class FlakyAgent(BaseAgent):
    name = "flaky"

    def __init__(self) -> None:
        self.attempts_by_step: dict[str, int] = {}

    async def execute(self, session: AsyncSession, ctx: AgentExecutionContext) -> AgentStepResult:
        count = self.attempts_by_step.get(ctx.step_key, 0) + 1
        self.attempts_by_step[ctx.step_key] = count
        fail_times = int(ctx.input_data.get("fail_times", 1))
        if count <= fail_times:
            raise RuntimeError(f"Transient failure #{count}")
        return AgentStepResult(output={"recovered_on_attempt": count})


@pytest.mark.asyncio
async def test_dag_cycle_detection_and_max_steps(test_env):
    client = test_env["client"]
    headers = test_env["acme_headers"]

    # 1. Cycle A -> B -> A must return 400
    resp_cycle = await client.post(
        "/tasks",
        headers=headers,
        json={
            "title": "Cyclic task",
            "goal": "Should fail validation",
            "steps": [
                {"step_key": "step_a", "agent_name": "analytics", "depends_on": ["step_b"]},
                {"step_key": "step_b", "agent_name": "sales", "depends_on": ["step_a"]},
            ],
        },
    )
    assert resp_cycle.status_code == 400
    assert "Cycle detected" in resp_cycle.json()["detail"]

    # 2. Exceeding max_steps must return 400
    resp_limit = await client.post(
        "/tasks",
        headers=headers,
        json={
            "title": "Too many steps",
            "goal": "Should exceed limit",
            "max_steps": 2,
            "steps": [
                {"step_key": "s1", "agent_name": "analytics"},
                {"step_key": "s2", "agent_name": "sales", "depends_on": ["s1"]},
                {"step_key": "s3", "agent_name": "support", "depends_on": ["s2"]},
            ],
        },
    )
    assert resp_limit.status_code == 400
    assert "exceeds max_steps=2" in resp_limit.json()["detail"]


@pytest.mark.asyncio
async def test_dag_parallel_execution_and_context_passing(test_env):
    client = test_env["client"]
    headers = test_env["acme_headers"]
    orchestrator = test_env["orchestrator"]

    sleep_agent = SleepEchoAgent()
    orchestrator.agents[sleep_agent.name] = sleep_agent

    t0 = time.perf_counter()
    resp = await client.post(
        "/tasks",
        headers=headers,
        json={
            "title": "Parallel Fan-out & Join",
            "goal": "Run branch_a and branch_b concurrently, then join in final_step",
            "steps": [
                {
                    "step_key": "branch_a",
                    "agent_name": "sleep_echo",
                    "depends_on": [],
                    "input_data": {"delay": 0.25, "value": "A"},
                },
                {
                    "step_key": "branch_b",
                    "agent_name": "sleep_echo",
                    "depends_on": [],
                    "input_data": {"delay": 0.25, "value": "B"},
                },
                {
                    "step_key": "join_step",
                    "agent_name": "sleep_echo",
                    "depends_on": ["branch_a", "branch_b"],
                    "input_data": {"delay": 0.0, "value": "JOIN"},
                },
            ],
        },
    )
    elapsed = time.perf_counter() - t0
    assert resp.status_code == 201
    data = resp.json()
    assert data["status"] == "completed"

    # Both 0.25s branches ran concurrently via asyncio.gather -> total wall time < 0.45s
    assert elapsed < 0.45, f"Expected parallel execution (<0.45s), took {elapsed:.3f}s"

    steps_by_key = {s["step_key"]: s for s in data["steps"]}
    assert sorted(steps_by_key["join_step"]["output_data"]["received_upstream"]) == ["branch_a", "branch_b"]
    assert steps_by_key["join_step"]["output_data"]["upstream_data"]["branch_a"]["echo"] == "A"
    assert steps_by_key["join_step"]["output_data"]["upstream_data"]["branch_b"]["echo"] == "B"


@pytest.mark.asyncio
async def test_dag_step_retry_and_timeout(test_env):
    client = test_env["client"]
    headers = test_env["acme_headers"]
    orchestrator = test_env["orchestrator"]

    flaky = FlakyAgent()
    slow = SleepEchoAgent()
    orchestrator.agents[flaky.name] = flaky
    orchestrator.agents[slow.name] = slow

    # Retry succeeds on 2nd attempt (max_retries=2)
    resp_ok = await client.post(
        "/tasks",
        headers=headers,
        json={
            "title": "Retry test",
            "goal": "Recover after transient error",
            "steps": [
                {
                    "step_key": "flaky_step",
                    "agent_name": "flaky",
                    "max_retries": 2,
                    "input_data": {"fail_times": 1},
                }
            ],
        },
    )
    assert resp_ok.status_code == 201
    body = resp_ok.json()
    assert body["status"] == "completed"
    assert body["steps"][0]["retry_count"] == 1
    assert body["steps"][0]["output_data"]["recovered_on_attempt"] == 2

    # Timeout fails step cleanly
    resp_timeout = await client.post(
        "/tasks",
        headers=headers,
        json={
            "title": "Timeout test",
            "goal": "Step exceeds timeout",
            "steps": [
                {
                    "step_key": "slow_step",
                    "agent_name": "sleep_echo",
                    "max_retries": 0,
                    "timeout_seconds": 0.15,
                    "input_data": {"delay": 0.5},
                }
            ],
        },
    )
    assert resp_timeout.status_code == 201
    t_body = resp_timeout.json()
    assert t_body["status"] == "failed"
    assert "Timeout" in t_body["steps"][0]["error_message"]
