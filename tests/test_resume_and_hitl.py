"""Tests for DAG resume (skipping completed steps) and Human-in-the-loop confirmation (approve / reject)."""

from __future__ import annotations

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.base import AgentExecutionContext, AgentStepResult, BaseAgent


class CountingStatefulAgent(BaseAgent):
    name = "counting_stateful"

    def __init__(self) -> None:
        self.exec_counts: dict[str, int] = {}

    async def execute(self, session: AsyncSession, ctx: AgentExecutionContext) -> AgentStepResult:
        self.exec_counts[ctx.step_key] = self.exec_counts.get(ctx.step_key, 0) + 1
        if ctx.input_data.get("should_fail"):
            raise RuntimeError("Injected step failure")
        return AgentStepResult(
            output={
                "step_key": ctx.step_key,
                "run_number": self.exec_counts[ctx.step_key],
                "upstream_keys": list(ctx.upstream_outputs.keys()),
            }
        )


@pytest.mark.asyncio
async def test_resume_from_failed_step_without_rerunning_completed_steps(test_env):
    client = test_env["client"]
    headers = test_env["acme_headers"]
    orchestrator = test_env["orchestrator"]

    agent = CountingStatefulAgent()
    orchestrator.agents[agent.name] = agent

    # Step 1 succeeds, Step 2 fails, Step 3 stays pending
    resp = await client.post(
        "/tasks",
        headers=headers,
        json={
            "title": "Resumable Pipeline",
            "goal": "Fail on step 2 then resume cleanly",
            "steps": [
                {"step_key": "step_1", "agent_name": "counting_stateful", "max_retries": 0},
                {
                    "step_key": "step_2",
                    "agent_name": "counting_stateful",
                    "depends_on": ["step_1"],
                    "max_retries": 0,
                    "input_data": {"should_fail": True},
                },
                {
                    "step_key": "step_3",
                    "agent_name": "counting_stateful",
                    "depends_on": ["step_2"],
                    "max_retries": 0,
                },
            ],
        },
    )
    assert resp.status_code == 201
    task = resp.json()
    assert task["status"] == "failed"
    assert agent.exec_counts == {"step_1": 1, "step_2": 1}

    # Resume with fixed input on step_2 -> step_1 must NOT re-execute!
    resume_resp = await client.post(
        f"/tasks/{task['id']}/resume",
        headers=headers,
        json={"override_step_inputs": {"step_2": {"should_fail": False}}},
    )
    assert resume_resp.status_code == 200
    resumed = resume_resp.json()
    assert resumed["status"] == "completed"
    assert agent.exec_counts["step_1"] == 1  # Never re-executed!
    assert agent.exec_counts["step_2"] == 2
    assert agent.exec_counts["step_3"] == 1


@pytest.mark.asyncio
async def test_hitl_waiting_confirmation_approve_creates_deal_and_continues_dag(test_env):
    client = test_env["client"]
    headers = test_env["acme_headers"]

    # Record initial deals count
    deals_before = (await client.get("/crm/deals", headers=headers)).json()

    # Step 1: sales proposes a deal (triggers HITL waiting_confirmation)
    # Step 2: analytics runs AFTER step 1 is approved
    resp = await client.post(
        "/tasks",
        headers=headers,
        json={
            "title": "Sales Deal Proposal + Post-Approval Analytics",
            "goal": "Qualify top lead, propose Enterprise deal, then run analytics",
            "steps": [
                {
                    "step_key": "propose_sales_deal",
                    "agent_name": "sales",
                    "action": "analyze_and_propose",
                    "input_data": {"propose_deal": True, "deal_amount": 15000.0},
                },
                {
                    "step_key": "post_deal_analytics",
                    "agent_name": "analytics",
                    "depends_on": ["propose_sales_deal"],
                },
            ],
        },
    )
    assert resp.status_code == 201
    task = resp.json()
    assert task["status"] == "waiting_confirmation"

    steps_by_key = {s["step_key"]: s for s in task["steps"]}
    assert steps_by_key["propose_sales_deal"]["status"] == "waiting_confirmation"
    assert steps_by_key["post_deal_analytics"]["status"] == "pending"

    action_id = steps_by_key["propose_sales_deal"]["output_data"]["pending_action_id"]
    assert action_id

    # Deal must NOT exist yet before approval
    deals_while_pending = (await client.get("/crm/deals", headers=headers)).json()
    assert len(deals_while_pending) == len(deals_before)

    # Approve the pending action
    dec_resp = await client.post(
        f"/actions/{action_id}/decision",
        headers=headers,
        json={"decision": "approve", "comment": "Approved by VP of Sales"},
    )
    assert dec_resp.status_code == 200
    dec_data = dec_resp.json()
    assert dec_data["action"]["status"] == "approved"
    assert dec_data["task"]["status"] == "completed"

    # Both steps completed and Deal was actually persisted in CRM
    final_steps = {s["step_key"]: s for s in dec_data["task"]["steps"]}
    assert final_steps["propose_sales_deal"]["status"] == "completed"
    assert final_steps["post_deal_analytics"]["status"] == "completed"

    deals_after = (await client.get("/crm/deals", headers=headers)).json()
    assert len(deals_after) == len(deals_before) + 1


@pytest.mark.asyncio
async def test_hitl_reject_cancels_task_and_does_not_create_deal(test_env):
    client = test_env["client"]
    headers = test_env["acme_headers"]
    deals_before = (await client.get("/crm/deals", headers=headers)).json()

    resp = await client.post(
        "/tasks",
        headers=headers,
        json={
            "title": "Rejected Deal Proposal",
            "goal": "Propose deal that manager rejects",
            "steps": [
                {
                    "step_key": "propose_sales_deal",
                    "agent_name": "sales",
                    "input_data": {"propose_deal": True, "deal_amount": 99000.0},
                }
            ],
        },
    )
    task = resp.json()
    assert task["status"] == "waiting_confirmation"
    action_id = task["steps"][0]["output_data"]["pending_action_id"]

    dec_resp = await client.post(
        f"/actions/{action_id}/decision",
        headers=headers,
        json={"decision": "reject", "comment": "Amount too high"},
    )
    assert dec_resp.status_code == 200
    dec_data = dec_resp.json()
    assert dec_data["action"]["status"] == "rejected"
    assert dec_data["task"]["status"] == "cancelled"

    deals_after = (await client.get("/crm/deals", headers=headers)).json()
    assert len(deals_after) == len(deals_before)
