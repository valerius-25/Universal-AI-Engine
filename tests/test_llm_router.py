"""Tests for Cloud-First LLM Router: primary global -> backup cloud APIs -> local Ollama emergency -> overloaded 503/deferred, plus Admin force-local override."""

from __future__ import annotations

import pytest

from tests.conftest import AlwaysFailProvider


@pytest.mark.asyncio
async def test_cloud_first_default_and_backup_api_failover(test_env):
    """By default calls go to Global Cloud API; if its tokens run out, router switches to Backup Cloud API #1 without touching local Ollama."""
    client = test_env["client"]
    headers = test_env["acme_headers"]
    router = test_env["router"]

    # 1. Default run uses Global Cloud API (`openai_compatible`) first
    r_default = await client.post(
        "/tasks",
        headers=headers,
        json={
            "title": "Default Cloud-First Analytics",
            "goal": "Generate report using primary global cloud API",
            "task_type": "sales_analytics_report",
        },
    )
    assert r_default.status_code == 201
    t_default = r_default.json()
    assert t_default["status"] == "completed"
    assert t_default["steps"][0]["output_data"]["provider"] == "openai_compatible"
    assert t_default["steps"][0]["output_data"]["model_name"] == "gpt-4o-mini"

    # 2. Primary Cloud runs out of tokens (HTTP 429/402) -> automatically switches to Backup Cloud #1 (Groq)
    router.register_provider(
        "openai_compatible",
        AlwaysFailProvider(name="openai_compatible", error_msg="HTTP 429 quota exhausted"),
    )
    r_backup = await client.post(
        "/tasks",
        headers=headers,
        json={
            "title": "Backup Cloud Failover",
            "goal": "Switch to backup cloud API when primary tokens run out",
            "task_type": "sales_analytics_report",
        },
    )
    assert r_backup.status_code == 201
    t_backup = r_backup.json()
    assert t_backup["status"] == "completed"
    assert t_backup["steps"][0]["output_data"]["provider"] == "cloud_backup_1"
    assert t_backup["steps"][0]["output_data"]["model_name"] == "llama-3.3-70b-versatile"

    # Verify stats via GET /tasks/{id}/stats (and alias /usage)
    stats = (await client.get(f"/tasks/{t_backup['id']}/stats", headers=headers)).json()
    assert (await client.get(f"/tasks/{t_backup['id']}/usage", headers=headers)).status_code == 200
    # 2 failed primary attempts (1 initial + 1 retry) + 1 backup success = 3 calls
    assert stats["total_calls"] == 3
    assert [log["status"] for log in stats["logs"]] == ["error", "error", "fallback_success"]
    assert stats["logs"][-1]["provider"] == "cloud_backup_1"

    # Verify progress fields on GET /tasks/{id}
    detail = (await client.get(f"/tasks/{t_backup['id']}", headers=headers)).json()
    assert detail["total_steps"] == 1
    assert detail["completed_steps"] == 1
    assert detail["progress_pct"] == 100.0


@pytest.mark.asyncio
async def test_emergency_fallback_to_local_ollama_only_when_all_clouds_fail(test_env):
    client = test_env["client"]
    headers = test_env["acme_headers"]
    router = test_env["router"]

    # Primary + Backup #1 + Backup #2 all fail -> emergency fallback to local Ollama `llama-3.1-8B`
    router.register_provider("openai_compatible", AlwaysFailProvider("openai_compatible", "402 credits empty"))
    router.register_provider("cloud_backup_1", AlwaysFailProvider("cloud_backup_1", "429 Groq TPM limit"))
    router.register_provider("cloud_backup_2", AlwaysFailProvider("cloud_backup_2", "429 OpenRouter cap"))

    resp = await client.post(
        "/tasks",
        headers=headers,
        json={
            "title": "Emergency Local Ollama Fallback",
            "goal": "Fall back to local llama-3.1-8B when all cloud APIs fail",
            "task_type": "sales_analytics_report",
        },
    )
    assert resp.status_code == 201
    task = resp.json()
    assert task["status"] == "completed"
    out = task["steps"][0]["output_data"]
    assert out["provider"] == "ollama"
    assert out["model_name"] == "llama-3.1-8B"

    stats = (await client.get(f"/tasks/{task['id']}/stats", headers=headers)).json()
    # 2 primary errors + 1 backup_1 error + 1 backup_2 error + 1 ollama fallback_success = 5
    assert stats["total_calls"] == 5
    assert stats["logs"][-1]["provider"] == "ollama"
    assert stats["logs"][-1]["status"] == "fallback_success"
    assert "resource_metrics" in stats["logs"][-1]


@pytest.mark.asyncio
async def test_all_providers_exhausted_returns_clean_overloaded_message(test_env):
    """When ALL cloud APIs AND local Ollama fail, never return fake mock text — return clean busy message."""
    client = test_env["client"]
    headers = test_env["acme_headers"]
    router = test_env["router"]

    for name in ("openai_compatible", "cloud_backup_1", "cloud_backup_2", "ollama"):
        router.register_provider(name, AlwaysFailProvider(name, f"{name} unavailable"))

    # 1. Task becomes `deferred` with clean English message (can be resumed later via /tasks/{id}/resume)
    task_resp = await client.post(
        "/tasks",
        headers=headers,
        json={
            "title": "All Models Down Task",
            "goal": "Test graceful busy handling",
            "task_type": "sales_analytics_report",
        },
    )
    assert task_resp.status_code == 201
    task = task_resp.json()
    assert task["status"] == "deferred"
    assert "overloaded" in task["error_message"].lower()
    assert "later" in task["error_message"].lower()

    # Telemetry logs for all failed attempts are still preserved!
    stats = (await client.get(f"/tasks/{task['id']}/stats", headers=headers)).json()
    assert stats["total_calls"] == 5
    assert all(log["status"] == "error" for log in stats["logs"])

    # 2. Direct RAG query returns HTTP 503 with the same clean English message
    rag_resp = await client.post(
        "/rag/query",
        headers=headers,
        json={"question": "What is our warranty SLA?"},
    )
    assert rag_resp.status_code == 503
    assert "overloaded" in rag_resp.json()["detail"].lower()


@pytest.mark.asyncio
async def test_admin_force_local_override_and_mode_switch_rbac(test_env):
    """Admin can send tasks directly to local Ollama via flag or /routing-configs/mode; non-admins get 403."""
    client = test_env["client"]
    admin = test_env["acme_headers"]
    manager = test_env["acme_manager_headers"]

    # 1. Non-admin manager CANNOT force local model (403)
    denied_task = await client.post(
        "/tasks",
        headers=manager,
        json={
            "title": "Manager Force Local Denied",
            "goal": "Should be forbidden",
            "task_type": "sales_analytics_report",
            "force_local_model": True,
        },
    )
    assert denied_task.status_code == 403

    denied_mode = await client.post(
        "/routing-configs/mode",
        headers=manager,
        json={"mode": "force_local"},
    )
    assert denied_mode.status_code == 403

    # 2. Admin per-task force_local_model=True goes straight to Ollama (1 single call, zero cloud calls!)
    admin_local = await client.post(
        "/tasks",
        headers=admin,
        json={
            "title": "Admin Local Override Task",
            "goal": "Run privately on local llama-3.1-8B",
            "task_type": "sales_analytics_report",
            "force_local_model": True,
        },
    )
    assert admin_local.status_code == 201
    t_local = admin_local.json()
    assert t_local["status"] == "completed"
    assert t_local["steps"][0]["output_data"]["provider"] == "ollama"
    assert t_local["steps"][0]["output_data"]["model_name"] == "llama-3.1-8B"

    stats = (await client.get(f"/tasks/{t_local['id']}/stats", headers=admin)).json()
    assert stats["total_calls"] == 1
    assert stats["logs"][0]["provider"] == "ollama"
    assert stats["logs"][0]["resource_metrics"]["routing_override"] == "admin_force_local"

    # 3. Admin global mode toggle button (`POST /routing-configs/mode`)
    sw_local = await client.post(
        "/routing-configs/mode",
        headers=admin,
        json={"mode": "force_local", "local_model": "llama-3.1-8B"},
    )
    assert sw_local.status_code == 200
    assert sw_local.json()["primary_provider"] == "ollama"

    # Switch back to cloud_first
    sw_cloud = await client.post(
        "/routing-configs/mode",
        headers=admin,
        json={"mode": "cloud_first", "cloud_model": "gpt-4o-mini"},
    )
    assert sw_cloud.status_code == 200
    assert sw_cloud.json()["primary_provider"] == "openai_compatible"
    assert sw_cloud.json()["fallback_provider"] == "ollama"

    # Inspect provider status endpoint
    prov_resp = await client.get("/routing-configs/providers", headers=admin)
    assert prov_resp.status_code == 200
    assert len(prov_resp.json()["backup_chain"]) == 2
