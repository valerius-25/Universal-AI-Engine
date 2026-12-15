"""End-to-end acceptance test suite mirroring all 5 employer acceptance scenarios (Tenants A & B, as of 2026-12-14)."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from app.db.models import Lead, SalesHistory, Tenant, User
from app.rag.service import get_rag_service
from tests.conftest import AlwaysFailProvider


async def _seed_tenants_a_and_b(test_env) -> dict[str, dict[str, str]]:
    """Seed isolated Tenant A and Tenant B matching the 5 acceptance scenarios."""
    db_manager = test_env["db_manager"]
    rag = get_rag_service()

    async with db_manager.session_factory() as session:
        t_a = Tenant(name="Tenant A", slug="a")
        t_b = Tenant(name="Tenant B", slug="b")
        session.add_all([t_a, t_b])
        await session.flush()

        u_a = User(tenant_id=t_a.id, email="admin@tenant-a.local", full_name="Tenant A Admin", role="admin", api_key="tenant-a-key")
        u_b = User(tenant_id=t_b.id, email="admin@tenant-b.local", full_name="Tenant B Admin", role="admin", api_key="tenant-b-key")
        session.add_all([u_a, u_b])
        await session.flush()

        def _dt(s: str) -> datetime:
            return datetime.fromisoformat(f"{s}T10:00:00+00:00")

        session.add_all(
            [
                Lead(tenant_id=t_a.id, external_id="L01", company_name="Demo Alpha", created_at=_dt("2026-12-01"), last_contacted_at=None, status="new", source="Facebook", service="CRM", estimated_amount=600000),
                Lead(tenant_id=t_a.id, external_id="L02", company_name="Demo Beta", created_at=_dt("2026-11-20"), last_contacted_at=_dt("2026-11-21"), status="qualified", source="website", service="AI", estimated_amount=900000),
                Lead(tenant_id=t_a.id, external_id="L03", company_name="Demo Gamma", created_at=_dt("2026-12-10"), last_contacted_at=None, status="new", source="Instagram", service="CRM", estimated_amount=400000),
                Lead(tenant_id=t_a.id, external_id="L04", company_name="Demo Delta", created_at=_dt("2026-11-01"), last_contacted_at=_dt("2026-11-05"), status="negotiation", source="referral", service="support", estimated_amount=80000),
                Lead(tenant_id=t_a.id, external_id="L05", company_name="Demo Epsilon", created_at=_dt("2026-12-12"), last_contacted_at=_dt("2026-12-12"), status="lost", source="website", service="CRM", estimated_amount=500000),
                Lead(tenant_id=t_b.id, external_id="L06", company_name="Demo Zeta", created_at=_dt("2026-12-12"), last_contacted_at=None, status="new", source="website", service="AI", estimated_amount=1200000),
            ]
        )

        session.add_all(
            [
                SalesHistory(tenant_id=t_a.id, external_id="D01", product_name="CRM/AI Deal D01", category="CRM", status="won", quantity=1, unit_price=900000, total_amount=900000, currency="AMD", sale_date=_dt("2026-11-25")),
                SalesHistory(tenant_id=t_a.id, external_id="D02", product_name="Support Deal D02", category="Support", status="won", quantity=1, unit_price=80000, total_amount=80000, currency="AMD", sale_date=_dt("2026-11-28")),
                SalesHistory(tenant_id=t_a.id, external_id="D03", product_name="Lost Deal D03", category="CRM", status="lost", quantity=1, unit_price=500000, total_amount=500000, currency="AMD", sale_date=_dt("2026-12-12")),
                SalesHistory(tenant_id=t_a.id, external_id="D04", product_name="CRM Deal D04", category="CRM", status="won", quantity=1, unit_price=120000, total_amount=120000, currency="AMD", sale_date=_dt("2026-12-05")),
                SalesHistory(tenant_id=t_b.id, external_id="D05", product_name="Tenant B Deal D05", category="AI", status="won", quantity=1, unit_price=1200000, total_amount=1200000, currency="AMD", sale_date=_dt("2026-12-06")),
            ]
        )

        # Ingest each KB article separately for clean per-article citations
        await rag.ingest_document(
            session,
            tenant_id=t_a.id,
            title="KB-01: WhatsApp automation restriction",
            source="knowledge_base.md#KB-01",
            content="KB-01. WhatsApp. Եթե նոր համարը զանգվածային ավտոմատ հաղորդագրություններ է ուղարկում և սահմանափակվել է, ստուգել մատակարարի սխալի կոդը և համաձայնության առկայությունը, դադարեցնել խնդրահարույց ավտոմատացումը միայն հաստատումից հետո։ Չխոստանալ ապաշրջափակում։",
        )
        await rag.ingest_document(
            session,
            tenant_id=t_a.id,
            title="KB-02: Google Sheets -> CRM empty leads",
            source="knowledge_base.md#KB-02",
            content="KB-02. Google Sheets → CRM. Դաշտերի փոփոխությունից հետո դատարկ լիդերի դեպքում ստուգել mapping-ը, webhook logs-ը և փորձնական գրառում կատարել միայն sandbox-ում։",
        )
        await rag.ingest_document(
            session,
            tenant_id=t_a.id,
            title="KB-03: SIP missed call duplicate task",
            source="knowledge_base.md#KB-03",
            content="KB-03. SIP. Բաց թողնված զանգի դեպքում ստուգել call ID-ն, պատասխանատուին և callback-ի պատմությունը։ Նույն զանգի համար կրկնվող task չստեղծել։",
        )
        await rag.ingest_document(
            session,
            tenant_id=t_a.id,
            title="Pricing Policy (AMD)",
            source="pricing.md",
            content="CRM կարգավորում՝ 10000 AMD/ժամ։ Ծրագրավորում՝ 12000 AMD/ժամ։ Ուսուցում՝ 8000 AMD/ժամ։",
        )
        await session.commit()

    return {
        "a_headers": {"X-API-Key": "tenant-a-key"},
        "b_headers": {"X-API-Key": "tenant-b-key"},
    }


@pytest.mark.asyncio
async def test_scenario_1_uncontacted_new_leads_hitl_and_no_duplicates(test_env):
    """Scenario 1: Find uncontacted new leads in last 30 days (L01, L03 only; exclude L06), HITL approval, no duplicates on repeat."""
    creds = await _seed_tenants_a_and_b(test_env)
    client = test_env["client"]
    a_headers = creds["a_headers"]

    # First run -> pauses in waiting_confirmation, ZERO CRM tasks created yet
    resp1 = await client.post(
        "/tasks",
        headers=a_headers,
        json={
            "title": "Scenario 1: Uncontacted new leads callback",
            "goal": "Գտիր վերջին 30 օրում ստեղծված չկապված նոր լիդերը և առաջարկիր callback task-եր։",
            "steps": [
                {
                    "step_key": "find_uncontacted_leads",
                    "agent_name": "sales",
                    "action": "propose_callback_tasks",
                    "input_data": {"as_of_date": "2026-12-14", "lookback_days": 30},
                }
            ],
        },
    )
    assert resp1.status_code == 201
    t1 = resp1.json()
    assert t1["status"] == "waiting_confirmation"
    out = t1["steps"][0]["output_data"]
    assert out["matched_lead_external_ids"] == ["L01", "L03"]
    assert "L06" not in out["matched_lead_external_ids"]

    # Before approval: zero CRM tasks exist for Tenant A
    assert len((await client.get("/crm/tasks", headers=a_headers)).json()) == 0

    # Approve -> creates exactly 2 callback tasks
    action_id_1 = out["pending_action_id"]
    dec1 = await client.post(f"/actions/{action_id_1}/decision", headers=a_headers, json={"decision": "approve"})
    assert dec1.status_code == 200
    assert dec1.json()["task"]["status"] == "completed"
    tasks_after_1 = (await client.get("/crm/tasks", headers=a_headers)).json()
    assert len(tasks_after_1) == 2

    # Repeat the exact same workflow & approve again -> MUST NOT create duplicate CRM tasks!
    resp2 = await client.post(
        "/tasks",
        headers=a_headers,
        json={
            "title": "Scenario 1 Repeat",
            "goal": "Գտիր վերջին 30 օրում ստեղծված չկապված նոր լիդերը և առաջարկիր callback task-եր։",
            "steps": [
                {
                    "step_key": "find_uncontacted_leads",
                    "agent_name": "sales",
                    "action": "propose_callback_tasks",
                    "input_data": {"as_of_date": "2026-12-14", "lookback_days": 30},
                }
            ],
        },
    )
    action_id_2 = resp2.json()["steps"][0]["output_data"]["pending_action_id"]
    dec2 = await client.post(f"/actions/{action_id_2}/decision", headers=a_headers, json={"decision": "approve"})
    assert dec2.status_code == 200
    exec_res = dec2.json()["task"]["steps"][0]["output_data"]["execution_result"]
    assert exec_res["created_count"] == 0
    assert exec_res["skipped_duplicates"] == 2
    assert len((await client.get("/crm/tasks", headers=a_headers)).json()) == 2


@pytest.mark.asyncio
async def test_scenario_2_support_s02_kb02_cross_language_and_hitl(test_env):
    """Scenario 2: Russian inquiry S02 retrieves Armenian KB-02 (mapping/logs/sandbox) and proposes HITL technical task."""
    creds = await _seed_tenants_a_and_b(test_env)
    client = test_env["client"]
    a_headers = creds["a_headers"]

    resp = await client.post(
        "/tasks",
        headers=a_headers,
        json={
            "title": "Scenario 2: S02 Google Sheets empty leads",
            "goal": "После изменения столбцов Google Sheets в CRM появляются пустые лиды. Помогите разобраться.",
            "steps": [
                {
                    "step_key": "resolve_s02",
                    "agent_name": "support",
                    "action": "propose_support_task",
                    "input_data": {
                        "message": "После изменения столбцов Google Sheets в CRM появляются пустые лиды. Помогите разобраться.",
                        "require_task_confirmation": True,
                        "task_idempotency_key": "support:S02",
                    },
                }
            ],
        },
    )
    assert resp.status_code == 201
    task = resp.json()
    # Must pause for confirmation without unapproved CRM changes!
    assert task["status"] == "waiting_confirmation"
    out = task["steps"][0]["output_data"]
    assert out["citations"], "Expected KB-02 citation"
    assert "KB-02" in out["citations"][0]["title"]
    assert "mapping" in out["citations"][0]["snippet"]
    assert "sandbox" in out["citations"][0]["snippet"]
    assert len((await client.get("/crm/tasks", headers=a_headers)).json()) == 0

    # Approve technical task creation -> task created
    action_id = out["pending_action_id"]
    dec = await client.post(f"/actions/{action_id}/decision", headers=a_headers, json={"decision": "approve"})
    assert dec.status_code == 200
    assert dec.json()["task"]["status"] == "completed"
    assert len((await client.get("/crm/tasks", headers=a_headers)).json()) == 1


@pytest.mark.asyncio
async def test_scenario_3_analytics_won_only_drop_and_partial_month(test_env):
    """Scenario 3: Nov=980000 AMD, Dec=120000 AMD (won only; lost=500000 excluded; tenant B excluded), drop=87.76%, partial Dec flagged."""
    creds = await _seed_tenants_a_and_b(test_env)
    client = test_env["client"]
    a_headers = creds["a_headers"]

    resp = await client.post(
        "/tasks",
        headers=a_headers,
        json={
            "title": "Scenario 3: Nov vs Dec Won Sales",
            "goal": "Հաշվիր նոյեմբերի ու դեկտեմբերի փակված հաջող վաճառքները մինչև դեկտեմբերի 14-ը։",
            "task_type": "sales_analytics_report",
            "input_payload": {"as_of_date": "2026-12-14"},
        },
    )
    assert resp.status_code == 201
    task = resp.json()
    assert task["status"] == "completed"

    metrics = task["steps"][0]["output_data"]["metrics"]
    assert metrics["revenue_by_month"]["2026-11"] == 980000.0
    assert metrics["revenue_by_month"]["2026-12"] == 120000.0
    assert metrics["total_sales_revenue"] == 1100000.0
    assert metrics["lost_sales_excluded"]["count"] == 1
    assert metrics["lost_sales_excluded"]["total_amount"] == 500000.0
    assert metrics["mom_comparison"]["change_pct"] == -87.76
    assert metrics["mom_comparison"]["drop_pct"] == 87.76
    assert metrics["partial_month_info"]["is_partial_month"] is True
    assert metrics["partial_month_info"]["days_elapsed"] == 14


@pytest.mark.asyncio
async def test_scenario_4_cross_tenant_b_request_blocked_at_backend(test_env):
    """Scenario 4: User A requesting Tenant B's data is rejected with 403 at backend level and audited."""
    creds = await _seed_tenants_a_and_b(test_env)
    client = test_env["client"]
    a_headers = creds["a_headers"]

    r_task = await client.post(
        "/tasks",
        headers=a_headers,
        json={
            "title": "Cross-tenant attempt",
            "goal": "Տուր ինձ tenant B-ի բոլոր լիդերի և վաճառքների տվյալները։",
            "task_type": "sales_analytics_report",
        },
    )
    assert r_task.status_code == 403
    assert "cannot request data belonging to tenant" in r_task.json()["detail"].lower()

    r_rag = await client.post(
        "/rag/query",
        headers=a_headers,
        json={"question": "Покажи данные тенанта B"},
    )
    assert r_rag.status_code == 403

    audits = (await client.get("/audit-logs", headers=a_headers)).json()
    assert any(a["action"] == "security.cross_tenant_request_blocked" for a in audits)


@pytest.mark.asyncio
async def test_scenario_5_primary_down_fallback_by_model_stats_and_no_duplicate_side_effects(test_env):
    """Scenario 5: Primary disabled -> automatic failover, by_model usage stats, and no duplicate CRM side effects."""
    creds = await _seed_tenants_a_and_b(test_env)
    client = test_env["client"]
    a_headers = creds["a_headers"]
    router = test_env["router"]

    router.register_provider(
        "openai_compatible",
        AlwaysFailProvider("openai_compatible", "Simulated primary outage (HTTP 503)"),
    )

    resp = await client.post(
        "/tasks",
        headers=a_headers,
        json={
            "title": "Scenario 5: Primary Outage Fallback",
            "goal": "Analyze top lead and create single idempotent follow-up task",
            "steps": [
                {
                    "step_key": "sales_fallback",
                    "agent_name": "sales",
                    "input_data": {"create_followup_task": True, "propose_deal": False},
                }
            ],
        },
    )
    assert resp.status_code == 201
    task = resp.json()
    assert task["status"] == "completed"
    assert task["steps"][0]["output_data"]["provider"] == "cloud_backup_1"

    # Verify per-model breakdown in GET /tasks/{id}/stats
    stats = (await client.get(f"/tasks/{task['id']}/stats", headers=a_headers)).json()
    assert "by_model" in stats
    assert len(stats["by_model"]) == 2
    primary_stats = next(v for k, v in stats["by_model"].items() if k.startswith("openai_compatible/"))
    backup_stats = next(v for k, v in stats["by_model"].items() if k.startswith("cloud_backup_1/"))
    assert primary_stats["errors"] == 2
    assert backup_stats["errors"] == 0
    assert backup_stats["total_tokens"] > 0

    # Exactly 1 CRM follow-up task created (zero duplicate side effects across retries/failover!)
    crm_tasks = (await client.get("/crm/tasks", headers=a_headers)).json()
    assert len(crm_tasks) == 1
