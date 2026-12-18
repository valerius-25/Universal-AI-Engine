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


@pytest.mark.asyncio
async def test_background_execution_returns_202_and_completes_asynchronously(test_env):
    """POST /tasks with run_in_background=true returns HTTP 202 immediately without blocking on the DAG."""
    import asyncio
    import time

    client = test_env["client"]
    headers = test_env["acme_headers"]
    orchestrator = test_env["orchestrator"]

    class SlowBGAgent(BaseAgent):
        name = "slow_bg"

        async def execute(self, session: AsyncSession, ctx: AgentExecutionContext) -> AgentStepResult:
            await asyncio.sleep(0.25)
            return AgentStepResult(output={"finished_bg": True})

    orchestrator.agents["slow_bg"] = SlowBGAgent()

    t0 = time.perf_counter()
    resp = await client.post(
        "/tasks",
        headers=headers,
        json={
            "title": "Non-blocking Background DAG",
            "goal": "Return 202 immediately and complete in background",
            "run_in_background": True,
            "steps": [{"step_key": "bg_step", "agent_name": "slow_bg"}],
        },
    )
    elapsed = time.perf_counter() - t0
    assert resp.status_code == 202
    assert elapsed < 0.20, f"Expected immediate 202 response (<0.20s), took {elapsed:.3f}s"
    task_id = resp.json()["id"]

    # Poll GET /tasks/{id} until completed
    final = None
    for _ in range(30):
        await asyncio.sleep(0.05)
        poll = (await client.get(f"/tasks/{task_id}", headers=headers)).json()
        if poll["status"] == "completed":
            final = poll
            break
    assert final is not None
    assert final["progress_pct"] == 100.0
    assert final["steps"][0]["output_data"]["finished_bg"] is True


@pytest.mark.asyncio
async def test_crash_restart_recovery_marks_stuck_tasks_interrupted_and_resumes_cleanly(test_env):
    """Simulates a container crash mid-DAG: step 1 completed, step 2 stuck in `running`.

    Startup recovery transitions the task to `interrupted` and step 2 to `failed`,
    then POST /tasks/{id}/resume finishes steps 2 & 3 WITHOUT re-running step 1.
    """
    from sqlalchemy import select
    from app.db.models import Task, TaskStep

    client = test_env["client"]
    headers = test_env["acme_headers"]
    orchestrator = test_env["orchestrator"]
    db_manager = test_env["db_manager"]

    agent = CountingStatefulAgent()
    orchestrator.agents[agent.name] = agent

    # Create task without executing yet
    created = (
        await client.post(
            "/tasks",
            headers=headers,
            json={
                "title": "Crash Recovery Pipeline",
                "goal": "Recover cleanly after simulated server restart",
                "execute_immediately": False,
                "steps": [
                    {"step_key": "s1", "agent_name": "counting_stateful"},
                    {"step_key": "s2", "agent_name": "counting_stateful", "depends_on": ["s1"]},
                    {"step_key": "s3", "agent_name": "counting_stateful", "depends_on": ["s2"]},
                ],
            },
        )
    ).json()
    task_id = created["id"]

    # Simulate mid-flight state at crash time: s1 completed, s2 running, s3 pending, task running
    async with db_manager.session_factory() as session:
        from app.db.session import enable_db_rls_bypass

        await enable_db_rls_bypass(session)
        task_row = await session.get(Task, task_id)
        assert task_row is not None
        task_row.status = "running"
        steps = (await session.execute(select(TaskStep).where(TaskStep.task_id == task_id))).scalars().all()
        for st in steps:
            if st.step_key == "s1":
                st.status = "completed"
                st.output_data = {"step_key": "s1", "pre_crash": True}
            elif st.step_key == "s2":
                st.status = "running"
        await session.commit()

    # Run startup recovery hook
    recovered_count = await orchestrator.recover_interrupted_tasks()
    assert recovered_count == 1

    after_recovery = (await client.get(f"/tasks/{task_id}", headers=headers)).json()
    assert after_recovery["status"] == "interrupted"
    steps_map = {s["step_key"]: s for s in after_recovery["steps"]}
    assert steps_map["s1"]["status"] == "completed"
    assert steps_map["s2"]["status"] == "failed"
    assert "restart" in (steps_map["s2"]["error_message"] or "").lower()

    # Resume -> executes s2 and s3 only; s1 was NEVER re-executed!
    resumed = (await client.post(f"/tasks/{task_id}/resume", headers=headers)).json()
    assert resumed["status"] == "completed"
    assert "s1" not in agent.exec_counts
    assert agent.exec_counts["s2"] == 1
    assert agent.exec_counts["s3"] == 1

