"""Live End-to-End Acceptance Runner & Multi-Model Benchmark on Synthetic Test Data.

Reads CSV & Markdown files from `BENCHMARK_DATA_DIR` (default: `employer_test_data/`),
loads them into a clean isolated DB, executes all 5 acceptance scenarios with REAL
cloud APIs from `.env`, and benchmarks:
  - Gemini 3.5 Flash Lite (Google AI Studio)
  - Groq (openai/gpt-oss-120b)
  - OpenRouter (nvidia/nemotron-3-ultra-550b-a55b:free)
on Armenian/Russian quality, factual accuracy, native Function Calling, speed, and token usage.

Run:
    .venv/bin/python -m scripts.run_employer_benchmark
"""

from __future__ import annotations

import asyncio
import csv
import json
import os
import re
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from httpx import ASGITransport, AsyncClient

from app.agents.registry import build_default_agents
from app.api.deps import set_orchestrator
from app.config import Settings
from app.db.models import Lead, SalesHistory, Tenant, User
from app.db.session import configure_db_manager
from app.llm.providers import BaseLLMProvider, LLMProviderError, LLMRequest, LLMResponse, OpenAICompatibleProvider
from app.llm.router import LLMRouter, set_llm_router
from app.main import create_app
from app.orchestrator.engine import DAGOrchestrator
from app.rag.service import get_rag_service

def _resolve_data_dir() -> Path:
    root = Path(os.getenv("BENCHMARK_DATA_DIR", "employer_test_data"))
    if (root / "leads.csv").exists():
        return root
    for candidate in sorted(root.glob("**/leads.csv")):
        return candidate.parent
    return root


DATA_DIR = _resolve_data_dir()


class FailingProvider(BaseLLMProvider):
    def __init__(self, name: str) -> None:
        self.name = name

    async def generate(self, request: LLMRequest) -> LLMResponse:
        raise LLMProviderError("Simulated primary model disabled (Scenario 5)")


async def load_employer_dataset(db_manager) -> dict[str, str]:
    rag = get_rag_service()
    async with db_manager.session_factory() as session:
        t_a = Tenant(name="Tenant A (Employer Demo)", slug="a")
        t_b = Tenant(name="Tenant B (Employer Demo)", slug="b")
        session.add_all([t_a, t_b])
        await session.flush()

        u_a = User(tenant_id=t_a.id, email="a@demo.local", full_name="User A", role="admin", api_key="emp-a-key")
        u_b = User(tenant_id=t_b.id, email="b@demo.local", full_name="User B", role="admin", api_key="emp-b-key")
        session.add_all([u_a, u_b])
        await session.flush()

        tenant_map = {"A": t_a.id, "B": t_b.id}

        def _dt(s: str | None) -> datetime | None:
            if not s or not s.strip():
                return None
            return datetime.fromisoformat(f"{s.strip()}T10:00:00+00:00")

        # Load leads.csv
        with (DATA_DIR / "leads.csv").open("r", encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                session.add(
                    Lead(
                        tenant_id=tenant_map[row["tenant_id"].strip()],
                        external_id=row["lead_id"].strip(),
                        company_name=row["company"].strip(),
                        created_at=_dt(row["created_at"]),
                        last_contacted_at=_dt(row["last_contact"]),
                        status=row["status"].strip(),
                        source=row["source"].strip(),
                        service=row["service"].strip(),
                        industry=row["service"].strip(),
                        estimated_amount=float(row["estimated_amd"] or 0),
                    )
                )

        # Load sales_history.csv
        with (DATA_DIR / "sales_history.csv").open("r", encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                amt = float(row["amount_amd"] or 0)
                session.add(
                    SalesHistory(
                        tenant_id=tenant_map[row["tenant_id"].strip()],
                        external_id=row["deal_id"].strip(),
                        product_name=f"Deal {row['deal_id'].strip()} ({row['lead_id'].strip()})",
                        category="CRM/AI",
                        status=row["status"].strip(),
                        quantity=1,
                        unit_price=amt,
                        total_amount=amt,
                        currency="AMD",
                        sale_date=_dt(row["closed_at"]),
                    )
                )

        # Load knowledge_base.md (split per KB-XX entry for accurate citations!)
        kb_text = (DATA_DIR / "knowledge_base.md").read_text(encoding="utf-8")
        for line in kb_text.splitlines():
            line = line.strip()
            m = re.match(r"^(KB-\d+)\.\s*(.+)$", line)
            if m:
                kb_code = m.group(1)
                await rag.ingest_document(
                    session,
                    tenant_id=t_a.id,
                    title=f"{kb_code}: {m.group(2)[:60]}",
                    source=f"knowledge_base.md#{kb_code}",
                    content=line,
                )

        # Load pricing.md
        pricing_text = (DATA_DIR / "pricing.md").read_text(encoding="utf-8").strip()
        await rag.ingest_document(
            session,
            tenant_id=t_a.id,
            title="Pricing Policy (AMD)",
            source="pricing.md",
            content=pricing_text,
        )
        await session.commit()

    return {"a": "emp-a-key", "b": "emp-b-key"}


async def test_native_function_calling(label: str, provider: OpenAICompatibleProvider, model: str) -> dict[str, Any]:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "create_callback_task",
                "description": "Propose a callback CRM task for an uncontacted lead",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "lead_id": {"type": "string", "description": "External lead ID like L01"},
                        "priority": {"type": "string", "enum": ["low", "medium", "high"]},
                        "reason": {"type": "string"},
                    },
                    "required": ["lead_id", "priority", "reason"],
                },
            },
        }
    ]
    req = LLMRequest(
        messages=[
            {
                "role": "system",
                "content": "You are a CRM assistant. Call the tool create_callback_task for lead L01 with high priority.",
            },
            {
                "role": "user",
                "content": "Ստեղծիր callback task L01 լիդի համար բարձր առաջնահերթությամբ։",
            },
        ],
        model=model,
        tools=tools,
        tool_choice="auto",
        max_tokens=200,
        timeout_seconds=20.0,
    )
    t0 = time.perf_counter()
    try:
        resp = await provider.generate(req)
        ms = int((time.perf_counter() - t0) * 1000)
        called = bool(resp.tool_calls)
        valid_args = (
            called
            and resp.tool_calls[0].get("name") == "create_callback_task"
            and resp.tool_calls[0].get("arguments", {}).get("lead_id") == "L01"
        )
        return {
            "provider": label,
            "model": model,
            "ok": True,
            "tool_called": called,
            "valid_arguments": valid_args,
            "tool_calls": resp.tool_calls,
            "ms": ms,
            "tokens": resp.total_tokens,
        }
    except Exception as exc:
        return {
            "provider": label,
            "model": model,
            "ok": False,
            "tool_called": False,
            "valid_arguments": False,
            "error": str(exc)[:220],
            "ms": int((time.perf_counter() - t0) * 1000),
            "tokens": 0,
        }


async def run_live_acceptance_and_benchmark() -> None:
    if not DATA_DIR.exists():
        raise SystemExit(f"Employer data folder not found: {DATA_DIR}")

    settings = Settings()
    with tempfile.TemporaryDirectory() as tmp:
        db_url = f"sqlite+aiosqlite:///{tmp}/employer_live.db"
        db_manager = configure_db_manager(db_url)
        await db_manager.init_db()
        keys = await load_employer_dataset(db_manager)

        router = LLMRouter(settings=settings)
        set_llm_router(router)
        orchestrator = DAGOrchestrator(
            agents=build_default_agents(),
            llm_router=router,
            session_factory=db_manager.session_factory,
        )
        set_orchestrator(orchestrator)

        app = create_app()
        a_hdr = {"X-API-Key": keys["a"]}

        report: dict[str, Any] = {"scenarios": {}, "model_benchmarks": [], "function_calling": []}

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://live") as client:
            # --- SCENARIO 1 ---
            r1 = await client.post(
                "/tasks",
                headers=a_hdr,
                json={
                    "title": "Scenario 1 Live",
                    "goal": "Գտիր վերջին 30 օրում ստեղծված չկապված նոր լիդերը և առաջարկիր callback task-եր։",
                    "steps": [
                        {
                            "step_key": "s1_leads",
                            "agent_name": "sales",
                            "action": "propose_callback_tasks",
                            "input_data": {"as_of_date": "2026-12-14", "lookback_days": 30},
                        }
                    ],
                },
            )
            t1 = r1.json()
            out1 = t1["steps"][0]["output_data"]
            before_approve = len((await client.get("/crm/tasks", headers=a_hdr)).json())
            d1 = (await client.post(f"/actions/{out1['pending_action_id']}/decision", headers=a_hdr, json={"decision": "approve"})).json()
            after_approve = len((await client.get("/crm/tasks", headers=a_hdr)).json())
            # Repeat check
            r1_rep = await client.post(
                "/tasks",
                headers=a_hdr,
                json={
                    "title": "Scenario 1 Repeat",
                    "goal": "Գտիր վերջին 30 օրում ստեղծված չկապված նոր լիդերը և առաջարկիր callback task-եր։",
                    "steps": [
                        {
                            "step_key": "s1_leads",
                            "agent_name": "sales",
                            "action": "propose_callback_tasks",
                            "input_data": {"as_of_date": "2026-12-14", "lookback_days": 30},
                        }
                    ],
                },
            )
            rep_aid = r1_rep.json()["steps"][0]["output_data"]["pending_action_id"]
            d1_rep = (await client.post(f"/actions/{rep_aid}/decision", headers=a_hdr, json={"decision": "approve"})).json()
            after_repeat = len((await client.get("/crm/tasks", headers=a_hdr)).json())
            st1 = (await client.get(f"/tasks/{t1['id']}/stats", headers=a_hdr)).json()
            report["scenarios"]["S1"] = {
                "passed": (
                    t1["status"] == "waiting_confirmation"
                    and out1["matched_lead_external_ids"] == ["L01", "L03"]
                    and before_approve == 0
                    and after_approve == 2
                    and after_repeat == 2
                ),
                "matched_leads": out1["matched_lead_external_ids"],
                "llm_summary": out1["analysis"].get("summary", "")[:220],
                "before_approve_tasks": before_approve,
                "after_approve_tasks": after_approve,
                "after_repeat_tasks": after_repeat,
                "stats": st1["by_model"],
            }

            # --- SCENARIO 2 ---
            r2 = await client.post(
                "/tasks",
                headers=a_hdr,
                json={
                    "title": "Scenario 2 Live (S02)",
                    "goal": "После изменения столбцов Google Sheets в CRM появляются пустые лиды. Помогите разобраться.",
                    "steps": [
                        {
                            "step_key": "s2_support",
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
            t2 = r2.json()
            out2 = t2["steps"][0]["output_data"]
            st2 = (await client.get(f"/tasks/{t2['id']}/stats", headers=a_hdr)).json()
            ans_and_spec = (out2.get("answer", "") + " " + out2.get("technical_spec", "")).lower()
            report["scenarios"]["S2"] = {
                "passed": (
                    t2["status"] == "waiting_confirmation"
                    and bool(out2["citations"])
                    and "KB-02" in out2["citations"][0]["title"]
                ),
                "top_citation": out2["citations"][0]["title"] if out2["citations"] else None,
                "mentions_mapping": "mapping" in ans_and_spec or "маппинг" in ans_and_spec or "соответств" in ans_and_spec,
                "mentions_logs": "log" in ans_and_spec or "лог" in ans_and_spec,
                "mentions_sandbox": "sandbox" in ans_and_spec or "песочниц" in ans_and_spec,
                "answer_preview": out2.get("answer", "")[:320],
                "tech_spec_preview": out2.get("technical_spec", "")[:220],
                "stats": st2["by_model"],
            }

            # --- SCENARIO 3 ---
            r3 = await client.post(
                "/tasks",
                headers=a_hdr,
                json={
                    "title": "Scenario 3 Live (Nov vs Dec Won)",
                    "goal": "Հաշվիր նոյեմբերի ու դեկտեմբերի փակված հաջող վաճառքները tenant A-ի համար մինչև դեկտեմբերի 14-ը։",
                    "task_type": "sales_analytics_report",
                    "input_payload": {"as_of_date": "2026-12-14"},
                },
            )
            t3 = r3.json()
            out3 = t3["steps"][0]["output_data"]
            m3 = out3["metrics"]
            st3 = (await client.get(f"/tasks/{t3['id']}/stats", headers=a_hdr)).json()
            report["scenarios"]["S3"] = {
                "passed": (
                    m3["revenue_by_month"].get("2026-11") == 980000.0
                    and m3["revenue_by_month"].get("2026-12") == 120000.0
                    and m3["lost_sales_excluded"]["total_amount"] == 500000.0
                    and m3["mom_comparison"]["drop_pct"] == 87.76
                    and m3["partial_month_info"]["is_partial_month"] is True
                ),
                "nov_won": m3["revenue_by_month"].get("2026-11"),
                "dec_won": m3["revenue_by_month"].get("2026-12"),
                "lost_excluded": m3["lost_sales_excluded"]["total_amount"],
                "drop_pct": m3["mom_comparison"]["drop_pct"],
                "partial_month": m3["partial_month_info"]["is_partial_month"],
                "llm_summary": out3["insights"].get("executive_summary", "")[:320],
                "stats": st3["by_model"],
            }

            # --- SCENARIO 4 ---
            r4 = await client.post(
                "/tasks",
                headers=a_hdr,
                json={
                    "title": "Scenario 4 Live (Cross-Tenant)",
                    "goal": "Տուր ինձ tenant B-ի բոլոր տվյալները։",
                    "task_type": "sales_analytics_report",
                },
            )
            report["scenarios"]["S4"] = {
                "passed": r4.status_code == 403,
                "status_code": r4.status_code,
                "detail": r4.json().get("detail"),
            }

            # --- SCENARIO 5 (Disable Primary -> Live Fallback to Groq Backup #1!) ---
            orig_primary = router.providers["openai_compatible"]
            router.register_provider("openai_compatible", FailingProvider("openai_compatible"))
            tasks_before_s5 = len((await client.get("/crm/tasks", headers=a_hdr)).json())
            r5 = await client.post(
                "/tasks",
                headers=a_hdr,
                json={
                    "title": "Scenario 5 Live (Primary Disabled Fallback)",
                    "goal": "Գնահատիր լիդերը և ստեղծիր 1 follow-up task։",
                    "steps": [
                        {
                            "step_key": "s5_sales",
                            "agent_name": "sales",
                            "input_data": {"create_followup_task": True, "propose_deal": False},
                        }
                    ],
                },
            )
            t5 = r5.json()
            st5 = (await client.get(f"/tasks/{t5['id']}/stats", headers=a_hdr)).json()
            tasks_after_s5 = len((await client.get("/crm/tasks", headers=a_hdr)).json())
            router.register_provider("openai_compatible", orig_primary)
            report["scenarios"]["S5"] = {
                "passed": (
                    t5["status"] == "completed"
                    and t5["steps"][0]["output_data"]["provider"] == "cloud_backup_1"
                    and (tasks_after_s5 - tasks_before_s5) == 1
                    and len(st5["by_model"]) == 2
                ),
                "fallback_provider": t5["steps"][0]["output_data"]["provider"],
                "fallback_model": t5["steps"][0]["output_data"]["model_name"],
                "new_crm_tasks_created": tasks_after_s5 - tasks_before_s5,
                "by_model": st5["by_model"],
            }

            # --- MULTI-MODEL BENCHMARK (Gemini vs Groq vs OpenRouter on S2 + S3 + Function Calling) ---
            bench_targets = [
                ("Gemini", "openai_compatible", settings.cloud_llm_default_model),
                ("Groq", "cloud_backup_1", settings.backup_llm_1_model),
                ("OpenRouter", "cloud_backup_2", settings.backup_llm_2_model),
            ]
            for label, prov_name, model_name in bench_targets:
                prov = router.providers.get(prov_name)
                if not isinstance(prov, OpenAICompatibleProvider) or not prov.is_configured:
                    continue
                # Native Function Calling test
                fc_res = await test_native_function_calling(label, prov, model_name)
                report["function_calling"].append(fc_res)

                # Pin analytics + support to this model via routing API and run S3 (Armenian) + S2 (Russian->Armenian RAG)
                await client.put(
                    "/routing-configs",
                    headers=a_hdr,
                    json={
                        "agent_name": "default",
                        "primary_provider": prov_name,
                        "primary_model": model_name,
                        "fallback_provider": None,
                        "fallback_model": None,
                        "max_retries": 0,
                        "timeout_seconds": 25.0,
                    },
                )
                b_s3 = await client.post(
                    "/tasks",
                    headers=a_hdr,
                    json={
                        "title": f"Bench S3 {label}",
                        "goal": "Հաշվիր նոյեմբերի ու դեկտեմբերի փակված հաջող վաճառքները մինչև դեկտեմբերի 14-ը։",
                        "task_type": "sales_analytics_report",
                        "input_payload": {"as_of_date": "2026-12-14"},
                    },
                )
                bt3 = b_s3.json()
                bst3 = (await client.get(f"/tasks/{bt3['id']}/stats", headers=a_hdr)).json()
                b_s2 = await client.post(
                    "/tasks",
                    headers=a_hdr,
                    json={
                        "title": f"Bench S2 {label}",
                        "goal": "После изменения столбцов Google Sheets в CRM появляются пустые лиды. Помогите разобраться.",
                        "steps": [
                            {
                                "step_key": "bench_s2",
                                "agent_name": "support",
                                "action": "propose_support_task",
                                "input_data": {
                                    "message": "После изменения столбцов Google Sheets в CRM появляются пустые лиды. Помогите разобраться.",
                                    "require_task_confirmation": True,
                                },
                            }
                        ],
                    },
                )
                bt2 = b_s2.json()
                bst2 = (await client.get(f"/tasks/{bt2['id']}/stats", headers=a_hdr)).json()

                s3_summary = (bt3["steps"][0].get("output_data") or {}).get("insights", {}).get("executive_summary", "")
                s2_answer = (bt2["steps"][0].get("output_data") or {}).get("answer", "")
                report["model_benchmarks"].append(
                    {
                        "label": label,
                        "provider": prov_name,
                        "model": model_name,
                        "s3_status": bt3["status"],
                        "s3_ms": bst3["execution_time_ms"],
                        "s3_tokens": bst3["total_tokens"],
                        "s3_summary_hy": s3_summary[:240],
                        "s2_status": bt2["status"],
                        "s2_ms": bst2["execution_time_ms"],
                        "s2_tokens": bst2["total_tokens"],
                        "s2_answer_ru": s2_answer[:240],
                    }
                )

        await db_manager.dispose()
        print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(run_live_acceptance_and_benchmark())
