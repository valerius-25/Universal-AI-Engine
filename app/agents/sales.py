"""Sales Agent: lead/customer scoring, next-best-action prep, CRM task creation, and HITL deal proposals."""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.base import (
    AgentExecutionContext,
    AgentStepResult,
    BaseAgent,
    PendingActionProposal,
)
from app.agents.tools import AgentTool, run_tool_calling_loop
from app.db.models import CRMTask, Deal, Lead, Message, SalesHistory
from app.security.audit import record_audit_log
from app.security.rbac import assert_agent_permission


def _detect_lang(text: str) -> str:
    if re.search(r"[\u0531-\u0556\u0561-\u0587]", text or ""):
        return "hy"
    if re.search(r"[а-яА-ЯёЁ]", text or ""):
        return "ru"
    return "en"


def _default_sales_zero_leads_guidance(goal: str) -> tuple[str, list[str]]:
    lang = _detect_lang(goal)
    if lang == "hy":
        return (
            "Գնահատման համար համապատասխան լիդեր չեն գտնվել (0 լիդ) — գործարք չի առաջարկվել։",
            [
                "Փոխեք կամ ընդլայնեք որոնման հարցումը (հայերեն, ռուսերեն, անգլերեն հոմանիշներով) և կրկին գործարկեք Customer Search Agent-ը:",
                "Որոնեք կոնկրետ քաղաքներով (Երևան, Գյումրի, Վանաձոր) կամ ստուգեք Spyur.am / 2GIS / Google Maps հարթակները:",
                "Ավելացրեք ձեռքով հավաքված կոնտակտները CRM-ում (POST /crm/leads) և գործարկեք Sales Agent-ը դրանց որակավորման համար:",
            ],
        )
    if lang == "ru":
        return (
            "Подходящие лиды для оценки не найдены (0 лидов) — сделка не предложена.",
            [
                "Упростите или расширьте поисковый запрос (синонимы на русском, армянском и английском) и повторите поиск.",
                "Попробуйте поиск по конкретным городам (Ереван, Гюмри, Ванадзор) или используйте внешние каталоги: Spyur.am, 2GIS, Google Maps / Places API.",
                "Проверьте тендерные площадки (armeps.am), профильные каталоги и бизнес-аккаунты в соцсетях, либо загрузите базу контактов в CRM (POST /crm/leads).",
            ],
        )
    return (
        "No leads were found for sales qualification (0 leads) — no deal was proposed.",
        [
            "Broaden or rephrase the search query using local language synonyms and re-run lead discovery.",
            "Search specific cities or consult local directories (Spyur.am, 2GIS, Google Places API).",
            "Import an existing B2B contact list via POST /crm/leads and run Sales Agent directly on those records.",
        ],
    )


def _parse_json_safely(raw: str) -> dict[str, Any]:
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL).strip()
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {"summary": text[:500]}
    except Exception:
        # Try extracting the outermost JSON object if surrounded by extra prose
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            try:
                parsed = json.loads(text[start : end + 1])
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                pass
        return {"summary": text[:500]}


_INDUSTRY_FAMILIES: dict[str, tuple[str, ...]] = {
    "electrical_hardware": (
        "electrical", "hardware", "doityourself", "lighting", "trade", "tools", "construction", "contractor",
        "электр", "строймат", "строител", "хозтовар", "инструмент", "узо", "выключател", "розет", "автомат", "монтаж", "кабел", "освещен",
        "էլեկտր", "շինանյութ", "շինարար", "գործիք", "լուսավոր",
    ),
    "dentistry_medical": (
        "dentist", "dental", "dentistry", "implant", "ortho", "stomatolog", "clinic", "medical", "hospital", "pharmacy",
        "стоматолог", "клиник", "медиц", "имплант", "аптек", "автоклав",
        "ատամնաբուժ", "ստոմատոլոգ", "կլինիկ", "բժշկ", "դեղատուն",
    ),
    "saas_it_b2b": (
        "saas", "software", "fintech", "finops", "cloud", "telemetry", "analytics", "crm", "erp", "logistics", "supply chain",
        "логистик", "софт", "разработ", "облачн", "телеметр",
        "ծրագր", "լոգիստիկ",
    ),
    "hospitality_food": (
        "restaurant", "cafe", "coffee", "bakery", "hotel", "hostel", "hospitality", "bar", "grocery", "supermarket",
        "ресторан", "кафе", "кофейн", "отел", "гостиниц", "пекарн", "продукт",
        "ռեստորան", "սրճարան", "հյուրանոց",
    ),
    "beauty_personal": (
        "beauty", "salon", "hairdresser", "barbershop", "spa", "nails", "cosmetic", "fitness", "gym",
        "салон", "красот", "парикмахер", "барбер", "спа", "фитнес",
        "գեղեցկ", "վարսավիր",
    ),
}

_ARMENIA_CITIES = ("yerevan", "gyumri", "vanadzor", "dilijan", "abovyan", "vagharshapat", "kapan", "armenia", "ереван", "гюмри", "ванадзор", "дилижан", "армени", "երևան", "գյումրի", "վանաձոր", "հայաստան")
_B2B_INTENT_TOKENS = (
    "wholesale", "b2b", "enterprise", "network", "group", "llc", "ltd", "corp", "systems", "center", "clinic", "studio", "tools", "tender",
    "опт", "сеть", "компани", "ооо", "зао", "тендер", "поставк", "дистриб", "подряд",
    "մեծածախ", "ցանց", "սպը", "ընկեր", "կենտրոն", "կլինիկ",
)


def _detect_industry_families(text: str) -> set[str]:
    low = (text or "").lower()
    matched: set[str] = set()
    for family, keywords in _INDUSTRY_FAMILIES.items():
        if any(kw in low for kw in keywords):
            matched.add(family)
    return matched


def _city_matches(lead_city: str, target_city: str) -> bool:
    lc = (lead_city or "").strip().lower()
    tc = (target_city or "").strip().lower()
    if not lc or not tc:
        return False
    if tc in lc or lc in tc:
        return True
    # Any Armenian city matches target "Armenia" / "Армения" / "Հայաստան"
    if any(k in tc for k in ("armenia", "армени", "հայաստան")) and any(c in lc for c in _ARMENIA_CITIES):
        return True
    # Transliterated Yerevan aliases
    yerevan_aliases = ("yerevan", "ереван", "երևան")
    if any(a in tc for a in yerevan_aliases) and any(a in lc for a in yerevan_aliases):
        return True
    return False


def score_lead_dict(
    lead: dict[str, Any],
    *,
    target_industry: str | None = None,
    target_city: str | None = None,
    offer_text: str | None = None,
) -> int:
    """Deterministic, explainable B2B lead scorer (0–100).

    - Without target context: scores contactability & profile completeness (backward-compatible).
    - With target_industry / target_city / offer_text: combines contactability (0-35),
      industry/offer relevance (0-40, with mismatch penalty), geography fit (0-15), and B2B intent (0-10).
    """
    email = str(lead.get("email") or "").strip()
    phone = str(lead.get("phone") or "").strip()
    website = str(lead.get("website") or "").strip()
    industry = str(lead.get("industry") or "").strip()
    city = str(lead.get("city") or "").strip()
    company_name = str(lead.get("company_name") or "").strip()
    notes = str(lead.get("notes") or lead.get("snippet") or "").strip()
    estimated_amount = float(lead.get("estimated_amount") or 0.0)

    has_target_context = bool((target_industry or "").strip() or (offer_text or "").strip())
    if not has_target_context:
        score = 35
        if email:
            score += 20
        if phone:
            score += 15
        if website:
            score += 15
        if industry:
            score += 10
        if city:
            score += 5
        return min(100, score)

    # 1. Contactability (max 35)
    score = 0
    if email:
        score += 14 if not email.lower().startswith("info@") else 11
    if phone:
        score += 12
    if website:
        is_map_only = "openstreetmap.org" in website.lower()
        score += 4 if is_map_only else 9

    # 2. Industry & Offer Fit (max 40; mismatch penalty prevents false positives!)
    target_blob = f"{target_industry or ''} {offer_text or ''}"
    lead_blob = f"{company_name} {industry} {notes}"
    target_families = _detect_industry_families(target_blob)
    lead_families = _detect_industry_families(lead_blob)

    if target_families and lead_families:
        if target_families & lead_families:
            score += 36
            # Bonus for explicit keyword overlap with offer/industry text
            target_tokens = {
                t for t in re.findall(r"[0-9a-zA-Zа-яА-ЯёЁ\u0531-\u0556\u0561-\u0587]{4,}", target_blob.lower())
            }
            if any(tok in lead_blob.lower() for tok in target_tokens):
                score += 4
        else:
            # Clear domain mismatch (e.g., Beauty Salon / Dentistry when selling Electrical Hardware)
            score -= 25
    elif target_industry and industry and (
        target_industry.lower() in industry.lower() or industry.lower() in target_industry.lower()
    ):
        score += 35
    else:
        target_tokens = {
            t for t in re.findall(r"[0-9a-zA-Zа-яА-ЯёЁ\u0531-\u0556\u0561-\u0587]{4,}", target_blob.lower())
        }
        hits = sum(1 for tok in target_tokens if tok in lead_blob.lower())
        score += min(28, hits * 10)

    # 3. Geography Fit (max 15)
    if target_city and target_city.strip():
        if _city_matches(city, target_city):
            score += 15
        elif not city:
            score += 4
    elif city:
        score += 10

    # 4. Commercial / B2B Intent Signal (max 10)
    if estimated_amount >= 1000:
        score += 6
    if any(tok in lead_blob.lower() for tok in _B2B_INTENT_TOKENS):
        score += 4

    return max(0, min(100, score))


def _parse_as_of_date(raw: str | None) -> datetime:
    if not raw:
        return datetime.now(timezone.utc)
    s = str(raw).strip()
    if len(s) == 10:
        dt = datetime.fromisoformat(f"{s}T23:59:59+00:00")
    else:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _as_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class SalesAgent(BaseAgent):
    name = "sales"

    async def execute(
        self,
        session: AsyncSession,
        ctx: AgentExecutionContext,
    ) -> AgentStepResult:
        assert_agent_permission(self.name, "leads:read")

        # Dedicated Agentic Function Calling loop for Sales
        if ctx.action == "tool_agent" or bool(ctx.input_data.get("use_tool_calling", False)):
            return await self._execute_with_tool_calling(session, ctx)

        # Dedicated HITL callback-task discovery workflow for uncontacted new leads
        if ctx.action == "propose_callback_tasks" or bool(ctx.input_data.get("propose_callback_tasks", False)):
            return await self._propose_callback_tasks(session, ctx)

        # Collect candidate leads from upstream DAG steps OR tenant CRM database
        candidate_leads: list[dict[str, Any]] = []
        has_upstream_lead_search = False
        for upstream_output in ctx.upstream_outputs.values():
            if isinstance(upstream_output, dict) and isinstance(upstream_output.get("leads"), list):
                has_upstream_lead_search = True
                candidate_leads.extend(upstream_output["leads"])

        lead_id = ctx.input_data.get("lead_id") or ctx.task_input.get("lead_id")
        db_leads: list[Lead] = []
        if lead_id:
            row = (
                await session.execute(
                    select(Lead).where(Lead.id == lead_id, Lead.tenant_id == ctx.tenant_id)
                )
            ).scalar_one_or_none()
            if row:
                db_leads.append(row)
        elif not candidate_leads and not has_upstream_lead_search:
            stmt = (
                select(Lead)
                .where(Lead.tenant_id == ctx.tenant_id)
                .order_by(Lead.score.desc(), Lead.created_at.desc())
                .limit(5)
            )
            db_leads = list((await session.execute(stmt)).scalars().all())

        scored_leads: list[dict[str, Any]] = []
        for lead_row in db_leads:
            new_score = max(lead_row.score, score_lead_dict({
                "email": lead_row.email,
                "phone": lead_row.phone,
                "website": lead_row.website,
                "industry": lead_row.industry,
                "city": lead_row.city,
            }))
            lead_row.score = new_score
            if lead_row.status == "new" and new_score >= 70:
                lead_row.status = "qualified"
            scored_leads.append(
                {
                    "lead_id": lead_row.id,
                    "company_name": lead_row.company_name,
                    "industry": lead_row.industry,
                    "email": lead_row.email,
                    "phone": lead_row.phone,
                    "website": lead_row.website,
                    "score": new_score,
                    "status": lead_row.status,
                }
            )

        offer_description = ctx.input_data.get("offer_description") or ctx.task_input.get("offer_description")
        target_industry = ctx.input_data.get("industry") or ctx.task_input.get("industry")
        target_city = ctx.input_data.get("city") or ctx.task_input.get("city")
        scoring_offer_text = offer_description or (ctx.goal if target_industry else None)

        for item in candidate_leads:
            item_score = score_lead_dict(
                item,
                target_industry=target_industry,
                target_city=target_city,
                offer_text=scoring_offer_text,
            )
            scored_leads.append(
                {
                    "lead_id": item.get("lead_id"),
                    "company_name": item.get("company_name", "Unknown Prospect"),
                    "industry": item.get("industry"),
                    "city": item.get("city"),
                    "address": item.get("address"),
                    "email": item.get("email"),
                    "phone": item.get("phone"),
                    "website": item.get("website"),
                    "source": item.get("source"),
                    "already_in_crm": bool(item.get("already_in_crm", False)),
                    "snippet": item.get("snippet"),
                    "score": item_score,
                    "status": "qualified" if item_score >= 70 else "new",
                }
            )

        scored_leads.sort(key=lambda x: x["score"], reverse=True)
        top_lead = scored_leads[0] if scored_leads else None

        # Pull historical context (recent CRM messages + tenant sales_history) for deeper sales qualification
        assert_agent_permission(self.name, "messages:read")
        recent_messages = (
            await session.execute(
                select(Message)
                .where(Message.tenant_id == ctx.tenant_id)
                .order_by(Message.created_at.desc())
                .limit(5)
            )
        ).scalars().all()
        recent_sales = (
            await session.execute(
                select(SalesHistory)
                .where(SalesHistory.tenant_id == ctx.tenant_id)
                .order_by(SalesHistory.sale_date.desc())
                .limit(5)
            )
        ).scalars().all()
        history_context = {
            "recent_messages": [
                {"channel": m.channel, "subject": m.subject, "sentiment": m.sentiment, "body": m.body[:180]}
                for m in recent_messages
            ],
            "recent_sales_summary": [
                {"product": s.product_name, "category": s.category, "amount": s.total_amount}
                for s in recent_sales
            ],
        }

        if scored_leads:
            sales_system_prompt = (
                "You are a B2B Sales Strategist fluent in Armenian (հայերեն), Russian, and English. "
                "Always write all text values in the same language as the user's goal (use clear, natural "
                "business Armenian when the goal is in Armenian), while keeping JSON keys strictly in English. "
                "Be concise so the JSON is never truncated: keep summary to 2-3 sentences and each fit_reason to 1 short sentence. "
                "Evaluate each discovered lead for B2B deal fit against the user's goal/offer (mark irrelevant "
                "leads as not_fit), analyze customer/sales history, and return strict valid JSON with keys: "
                "summary, lead_evaluations (list of {company_name, fit_verdict ('high'|'medium'|'low'|'not_fit'), "
                "fit_reason}), recommended_next_step, proposed_deal_stage, proposed_probability (0-100), risk_factors (list)."
            )
            sales_user_prompt = (
                f"Goal: {ctx.goal}\n"
                + (f"Product/Offer: {offer_description}\n" if offer_description else "")
                + f"Scored Leads: {json.dumps(scored_leads[:10], ensure_ascii=False)}\n"
                + f"CRM History: {json.dumps(history_context, ensure_ascii=False)}"
            )
        else:
            sales_system_prompt = (
                "You are a B2B Sales Strategist fluent in Armenian (հայերեն), Russian, and English. "
                "Always write all text values in the same language as the user's goal (use clear, natural "
                "business Armenian when the goal is in Armenian), while keeping JSON keys strictly in English. "
                "Zero leads were found to evaluate. Honestly state that NO leads were found and do NOT invent "
                "companies or deals. Return JSON with keys: summary (honest statement that 0 leads were found), "
                "lead_evaluations (empty list []), recommended_next_step, alternative_lead_sources (list of 4-5 "
                "practical ways to find leads for this offer), proposed_deal_stage (null), proposed_probability (0), "
                "risk_factors (list)."
            )
            sales_user_prompt = (
                f"Goal: {ctx.goal}\n"
                + (f"Product/Offer: {offer_description}\n" if offer_description else "")
                + "Scored Leads: [] (0 leads found in search step)"
            )

        llm_resp = await ctx.llm_router.complete(
            session,
            tenant_id=ctx.tenant_id,
            agent_name=self.name,
            task_id=ctx.task_id,
            step_id=ctx.step_id,
            task_type=ctx.task_type,
            json_mode=True,
            force_local=ctx.force_local,
            local_model_override=ctx.local_model_override,
            parallel_slot=ctx.parallel_slot,
            messages=[
                {"role": "system", "content": sales_system_prompt},
                {"role": "user", "content": sales_user_prompt},
            ],
        )
        analysis = _parse_json_safely(llm_resp.content)
        if not scored_leads:
            analysis["lead_evaluations"] = []
            analysis["proposed_deal_stage"] = None
            analysis["proposed_probability"] = 0

        # Optionally create a follow-up CRM task immediately (idempotent on retries/failovers)
        created_crm_task_id: str | None = None
        if bool(ctx.input_data.get("create_followup_task", True)) and top_lead:
            assert_agent_permission(self.name, "crm_tasks:write")
            idem_key = f"sales-followup:{ctx.task_id}:{top_lead.get('lead_id') or top_lead['company_name']}"
            existing_task = (
                await session.execute(
                    select(CRMTask).where(
                        CRMTask.tenant_id == ctx.tenant_id,
                        CRMTask.idempotency_key == idem_key,
                    )
                )
            ).scalar_one_or_none()
            if existing_task is not None:
                created_crm_task_id = existing_task.id
            else:
                crm_task = CRMTask(
                    tenant_id=ctx.tenant_id,
                    lead_id=top_lead.get("lead_id"),
                    title=f"Follow-up with {top_lead['company_name']}",
                    description=str(analysis.get("recommended_next_step") or "Schedule qualification call."),
                    priority="high" if top_lead["score"] >= 80 else "medium",
                    status="open",
                    created_by_agent=self.name,
                    idempotency_key=idem_key,
                )
                session.add(crm_task)
                await session.flush()
                created_crm_task_id = crm_task.id

        output: dict[str, Any] = {
            "scored_leads": scored_leads,
            "top_lead": top_lead,
            "history_used": {
                "messages_count": len(recent_messages),
                "sales_records_count": len(recent_sales),
            },
            "analysis": analysis,
            "created_crm_task_id": created_crm_task_id,
            "provider": llm_resp.provider,
            "model_name": llm_resp.model_name,
        }
        if not scored_leads:
            zero_msg, default_alts = _default_sales_zero_leads_guidance(ctx.goal)
            llm_alts = analysis.get("alternative_lead_sources")
            output["no_leads_found"] = True
            output["message"] = zero_msg
            output["alternative_ways_to_find_leads"] = (
                [str(item) for item in llm_alts if str(item).strip()]
                if isinstance(llm_alts, list) and llm_alts
                else default_alts
            )

        # Creating or modifying a Deal is a high-impact action -> Human-in-the-loop confirmation!
        propose_deal = bool(ctx.input_data.get("propose_deal", False))
        if propose_deal and top_lead:
            assert_agent_permission(self.name, "deals:propose")
            deal_amount = float(ctx.input_data.get("deal_amount", 5000.0))
            deal_payload = {
                "lead_id": top_lead.get("lead_id"),
                "title": f"Enterprise Deal — {top_lead['company_name']}",
                "stage": str(analysis.get("proposed_deal_stage") or "proposal"),
                "amount": deal_amount,
                "currency": str(ctx.input_data.get("currency", "USD")),
                "probability": int(analysis.get("proposed_probability") or 45),
                "notes": str(analysis.get("recommended_next_step") or "Proposed by Sales Agent"),
            }
            return AgentStepResult(
                output={**output, "proposed_deal": deal_payload},
                pending_action=PendingActionProposal(
                    action_type="create_deal",
                    summary=(
                        f"Approve creating Deal '{deal_payload['title']}' "
                        f"(${deal_payload['amount']:.2f}, stage={deal_payload['stage']})."
                    ),
                    payload=deal_payload,
                ),
            )

        return AgentStepResult(output=output)

    async def _propose_callback_tasks(
        self,
        session: AsyncSession,
        ctx: AgentExecutionContext,
    ) -> AgentStepResult:
        """Find uncontacted `new` leads created within the last N days and propose HITL callback CRM tasks."""
        assert_agent_permission(self.name, "leads:read")
        assert_agent_permission(self.name, "crm_tasks:write")

        as_of = _parse_as_of_date(
            ctx.input_data.get("as_of_date") or ctx.task_input.get("as_of_date")
        )
        lookback_days = int(ctx.input_data.get("lookback_days", 30))
        cutoff = as_of - timedelta(days=lookback_days)

        rows = (
            await session.execute(
                select(Lead)
                .where(
                    Lead.tenant_id == ctx.tenant_id,
                    Lead.status == "new",
                    Lead.last_contacted_at.is_(None),
                )
                .order_by(Lead.created_at.asc())
            )
        ).scalars().all()

        matched_leads: list[dict[str, Any]] = []
        proposed_tasks: list[dict[str, Any]] = []
        for lead in rows:
            created_utc = _as_utc(lead.created_at)
            if created_utc is None or not (cutoff <= created_utc <= as_of):
                continue
            lead_ref = lead.external_id or lead.id
            matched_leads.append(
                {
                    "id": lead.id,
                    "external_id": lead.external_id,
                    "company_name": lead.company_name,
                    "service": lead.service or lead.industry,
                    "source": lead.source,
                    "estimated_amount": lead.estimated_amount,
                    "created_at": created_utc.date().isoformat(),
                }
            )
            proposed_tasks.append(
                {
                    "lead_id": lead.id,
                    "external_lead_id": lead.external_id,
                    "company_name": lead.company_name,
                    "title": f"Callback: {lead.company_name} ({lead_ref})",
                    "description": (
                        f"Initial callback for uncontacted new lead {lead_ref} ({lead.company_name}), "
                        f"service={lead.service or lead.industry or 'CRM'}, source={lead.source}, "
                        f"estimated={lead.estimated_amount:.0f}."
                    ),
                    "priority": "high" if lead.estimated_amount >= 500000 else "medium",
                    "idempotency_key": f"callback:{lead_ref}",
                }
            )

        llm_resp = await ctx.llm_router.complete(
            session,
            tenant_id=ctx.tenant_id,
            agent_name=self.name,
            task_id=ctx.task_id,
            step_id=ctx.step_id,
            task_type=ctx.task_type,
            json_mode=True,
            force_local=ctx.force_local,
            local_model_override=ctx.local_model_override,
            parallel_slot=ctx.parallel_slot,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a B2B Sales Assistant fluent in Armenian (հայերեն), Russian, and English. "
                        "Always write human-readable values in the same language as the goal while keeping JSON keys in English. "
                        "Summarize the uncontacted new leads found and the callback tasks proposed for manager approval. "
                        "Return JSON with keys: summary (string), recommended_next_step (string)."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Goal: {ctx.goal}\nAs of: {as_of.date().isoformat()} (last {lookback_days} days)\n"
                        f"Matched uncontacted new leads: {json.dumps(matched_leads, ensure_ascii=False)}"
                    ),
                },
            ],
        )
        analysis = _parse_json_safely(llm_resp.content)

        output: dict[str, Any] = {
            "as_of_date": as_of.date().isoformat(),
            "lookback_days": lookback_days,
            "matched_lead_external_ids": [m["external_id"] or m["id"] for m in matched_leads],
            "matched_leads": matched_leads,
            "proposed_callback_tasks": proposed_tasks,
            "analysis": analysis,
            "provider": llm_resp.provider,
            "model_name": llm_resp.model_name,
        }

        if not proposed_tasks:
            return AgentStepResult(output=output)

        return AgentStepResult(
            output=output,
            pending_action=PendingActionProposal(
                action_type="create_callback_tasks",
                summary=(
                    f"Approve creating {len(proposed_tasks)} callback CRM task(s) for uncontacted new leads: "
                    f"{', '.join(output['matched_lead_external_ids'])}."
                ),
                payload={"tasks": proposed_tasks},
            ),
        )

    async def _execute_with_tool_calling(
        self,
        session: AsyncSession,
        ctx: AgentExecutionContext,
    ) -> AgentStepResult:
        """Agentic Function Calling loop: LLM calls `list_uncontacted_new_leads` and `propose_callback_tasks`."""
        as_of_default = str(ctx.input_data.get("as_of_date") or ctx.task_input.get("as_of_date") or datetime.now(timezone.utc).date().isoformat())
        lookback_default = int(ctx.input_data.get("lookback_days", 30))

        fetched_leads: dict[str, Lead] = {}
        staged_tasks: list[dict[str, Any]] = []

        async def _tool_list_leads(args: dict[str, Any]) -> dict[str, Any]:
            as_of = _parse_as_of_date(str(args.get("as_of_date") or as_of_default))
            days = int(args.get("lookback_days") or lookback_default)
            cutoff = as_of - timedelta(days=days)
            rows = (
                await session.execute(
                    select(Lead)
                    .where(
                        Lead.tenant_id == ctx.tenant_id,
                        Lead.status == "new",
                        Lead.last_contacted_at.is_(None),
                    )
                    .order_by(Lead.created_at.asc())
                )
            ).scalars().all()
            items = []
            for lead in rows:
                created_utc = _as_utc(lead.created_at)
                if created_utc is None or not (cutoff <= created_utc <= as_of):
                    continue
                ref = lead.external_id or lead.id
                fetched_leads[ref] = lead
                items.append(
                    {
                        "lead_ref": ref,
                        "company_name": lead.company_name,
                        "service": lead.service or lead.industry,
                        "source": lead.source,
                        "estimated_amount": lead.estimated_amount,
                        "created_at": created_utc.date().isoformat(),
                    }
                )
            return {"as_of_date": as_of.date().isoformat(), "lookback_days": days, "leads": items}

        async def _tool_propose_callbacks(args: dict[str, Any]) -> dict[str, Any]:
            refs = args.get("lead_refs") or list(fetched_leads.keys())
            priority = str(args.get("priority") or "high")
            reason = str(args.get("reason") or "Uncontacted new lead callback")
            staged_tasks.clear()
            for ref in refs:
                lead = fetched_leads.get(str(ref))
                if not lead:
                    continue
                staged_tasks.append(
                    {
                        "lead_id": lead.id,
                        "external_lead_id": lead.external_id,
                        "company_name": lead.company_name,
                        "title": f"Callback: {lead.company_name} ({ref})",
                        "description": f"{reason} | source={lead.source}, estimated={lead.estimated_amount:.0f}",
                        "priority": priority,
                        "idempotency_key": f"callback:{ref}",
                    }
                )
            return {"queued_for_approval": len(staged_tasks), "lead_refs": [t["external_lead_id"] or t["lead_id"] for t in staged_tasks]}

        tools = [
            AgentTool(
                name="list_uncontacted_new_leads",
                description="Query tenant CRM for uncontacted leads with status='new' created within lookback_days of as_of_date.",
                parameters={
                    "type": "object",
                    "properties": {
                        "as_of_date": {"type": "string", "description": "Reference date YYYY-MM-DD"},
                        "lookback_days": {"type": "integer", "description": "Number of days to look back"},
                    },
                },
                required_permission="leads:read",
                handler=_tool_list_leads,
            ),
            AgentTool(
                name="propose_callback_tasks",
                description="Stage idempotent callback CRM tasks for human confirmation (HITL). Does NOT create tasks until approved.",
                parameters={
                    "type": "object",
                    "properties": {
                        "lead_refs": {"type": "array", "items": {"type": "string"}},
                        "priority": {"type": "string", "enum": ["low", "medium", "high"]},
                        "reason": {"type": "string"},
                    },
                    "required": ["lead_refs", "priority"],
                },
                required_permission="crm_tasks:write",
                handler=_tool_propose_callbacks,
            ),
        ]

        loop_res = await run_tool_calling_loop(
            session,
            ctx,
            agent_name=self.name,
            max_rounds=3,
            final_json_mode=True,
            tools=tools,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a B2B Sales AI Agent fluent in Armenian (հայերեն), Russian, and English. "
                        "FIRST call `list_uncontacted_new_leads`, THEN call `propose_callback_tasks` for the matched leads, "
                        "and FINALLY return JSON with keys: summary, recommended_next_step in the user's language."
                    ),
                },
                {"role": "user", "content": f"Goal: {ctx.goal}\nReference date: {as_of_default}, lookback_days: {lookback_default}"},
            ],
        )
        analysis = _parse_json_safely(loop_res.final_response.content)
        matched_refs = list(fetched_leads.keys())
        output = {
            "matched_lead_external_ids": matched_refs,
            "proposed_callback_tasks": staged_tasks,
            "analysis": analysis,
            "tool_calling_enabled": True,
            "tool_rounds": loop_res.rounds,
            "tool_trace": loop_res.tool_trace,
            "provider": loop_res.final_response.provider,
            "model_name": loop_res.final_response.model_name,
        }
        if staged_tasks:
            return AgentStepResult(
                output=output,
                pending_action=PendingActionProposal(
                    action_type="create_callback_tasks",
                    summary=f"Approve {len(staged_tasks)} callback task(s) proposed via Function Calling ({', '.join(matched_refs)}).",
                    payload={"tasks": staged_tasks},
                ),
            )
        return AgentStepResult(output=output)

    async def execute_approved_action(
        self,
        session: AsyncSession,
        *,
        tenant_id: str,
        user_id: str | None,
        action_type: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        if action_type == "create_callback_tasks":
            assert_agent_permission(self.name, "crm_tasks:write")
            tasks_data = payload.get("tasks") or []
            created_ids: list[str] = []
            skipped_duplicate_ids: list[str] = []

            for item in tasks_data:
                idem_key = item.get("idempotency_key")
                if idem_key:
                    existing = (
                        await session.execute(
                            select(CRMTask).where(
                                CRMTask.tenant_id == tenant_id,
                                CRMTask.idempotency_key == idem_key,
                            )
                        )
                    ).scalar_one_or_none()
                    if existing is not None:
                        skipped_duplicate_ids.append(existing.id)
                        continue
                row = CRMTask(
                    tenant_id=tenant_id,
                    lead_id=item.get("lead_id"),
                    title=str(item.get("title") or "Lead Callback"),
                    description=item.get("description"),
                    priority=str(item.get("priority") or "medium"),
                    status="open",
                    created_by_agent=self.name,
                    idempotency_key=idem_key,
                )
                session.add(row)
                await session.flush()
                created_ids.append(row.id)

            await record_audit_log(
                session,
                tenant_id=tenant_id,
                user_id=user_id,
                actor_type="agent",
                action="crm.callback_tasks_created_via_hitl",
                resource_type="crm_task",
                details={
                    "created_count": len(created_ids),
                    "skipped_duplicates": len(skipped_duplicate_ids),
                    "task_ids": created_ids,
                },
            )
            return {
                "action_type": action_type,
                "created_count": len(created_ids),
                "skipped_duplicates": len(skipped_duplicate_ids),
                "created_task_ids": created_ids,
                "existing_task_ids": skipped_duplicate_ids,
            }

        assert_agent_permission(self.name, "deals:write")
        if action_type == "create_deal":
            deal = Deal(
                tenant_id=tenant_id,
                lead_id=payload.get("lead_id"),
                customer_id=payload.get("customer_id"),
                title=str(payload.get("title") or "AI Proposed Deal"),
                stage=str(payload.get("stage") or "proposal"),
                amount=float(payload.get("amount") or 0.0),
                currency=str(payload.get("currency") or "USD"),
                probability=int(payload.get("probability") or 40),
                owner_user_id=user_id,
                notes=payload.get("notes"),
            )
            session.add(deal)
            await session.flush()
            await record_audit_log(
                session,
                tenant_id=tenant_id,
                user_id=user_id,
                actor_type="agent",
                action="crm.deal_created_via_hitl",
                resource_type="deal",
                resource_id=deal.id,
                details={"title": deal.title, "amount": deal.amount, "stage": deal.stage},
            )
            return {
                "deal_id": deal.id,
                "title": deal.title,
                "amount": deal.amount,
                "stage": deal.stage,
            }

        if action_type == "update_deal" and payload.get("deal_id"):
            stmt = select(Deal).where(Deal.id == payload["deal_id"], Deal.tenant_id == tenant_id)
            deal = (await session.execute(stmt)).scalar_one_or_none()
            if deal is None:
                raise LookupError(f"Deal '{payload['deal_id']}' not found for tenant.")
            for field in ("stage", "amount", "probability", "notes", "title"):
                if field in payload:
                    setattr(deal, field, payload[field])
            await session.flush()
            await record_audit_log(
                session,
                tenant_id=tenant_id,
                user_id=user_id,
                actor_type="agent",
                action="crm.deal_updated_via_hitl",
                resource_type="deal",
                resource_id=deal.id,
                details=payload,
            )
            return {"deal_id": deal.id, "stage": deal.stage, "amount": deal.amount}

        return await super().execute_approved_action(
            session, tenant_id=tenant_id, user_id=user_id, action_type=action_type, payload=payload
        )
