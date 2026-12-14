"""Sales Agent: lead/customer scoring, next-best-action prep, CRM task creation, and HITL deal proposals."""

from __future__ import annotations

import json
import re
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.base import (
    AgentExecutionContext,
    AgentStepResult,
    BaseAgent,
    PendingActionProposal,
)
from app.db.models import CRMTask, Deal, Lead, Message, SalesHistory
from app.security.audit import record_audit_log
from app.security.rbac import assert_agent_permission


def _parse_json_safely(raw: str) -> dict[str, Any]:
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL)
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {"summary": text[:500]}
    except Exception:
        return {"summary": text[:500]}


def score_lead_dict(lead: dict[str, Any]) -> int:
    score = 35
    if lead.get("email"):
        score += 20
    if lead.get("phone"):
        score += 15
    if lead.get("website"):
        score += 15
    if lead.get("industry"):
        score += 10
    if lead.get("city"):
        score += 5
    return min(100, score)


class SalesAgent(BaseAgent):
    name = "sales"

    async def execute(
        self,
        session: AsyncSession,
        ctx: AgentExecutionContext,
    ) -> AgentStepResult:
        assert_agent_permission(self.name, "leads:read")

        # Collect candidate leads from upstream DAG steps OR tenant CRM database
        candidate_leads: list[dict[str, Any]] = []
        for upstream_output in ctx.upstream_outputs.values():
            if isinstance(upstream_output, dict) and isinstance(upstream_output.get("leads"), list):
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
        elif not candidate_leads:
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

        for item in candidate_leads:
            scored_leads.append(
                {
                    "lead_id": item.get("lead_id"),
                    "company_name": item.get("company_name", "Unknown Prospect"),
                    "industry": item.get("industry"),
                    "email": item.get("email"),
                    "phone": item.get("phone"),
                    "website": item.get("website"),
                    "score": score_lead_dict(item),
                    "status": "qualified" if score_lead_dict(item) >= 70 else "new",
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
                        "You are a B2B Sales Strategist fluent in Armenian (հայերեն), Russian, and English. "
                        "Always write all text values in the same language as the user's goal (use clear, natural "
                        "business Armenian when the goal is in Armenian), while keeping JSON keys strictly in English. "
                        "Analyze scored leads and customer/sales history, then return JSON with keys: "
                        "summary, recommended_next_step, proposed_deal_stage, proposed_probability (0-100), risk_factors (list)."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Goal: {ctx.goal}\n"
                        f"Scored Leads: {json.dumps(scored_leads[:5], ensure_ascii=False)}\n"
                        f"CRM History: {json.dumps(history_context, ensure_ascii=False)}"
                    ),
                },
            ],
        )
        analysis = _parse_json_safely(llm_resp.content)

        # Optionally create a follow-up CRM task immediately (non-destructive action)
        created_crm_task_id: str | None = None
        if bool(ctx.input_data.get("create_followup_task", True)) and top_lead:
            assert_agent_permission(self.name, "crm_tasks:write")
            crm_task = CRMTask(
                tenant_id=ctx.tenant_id,
                lead_id=top_lead.get("lead_id"),
                title=f"Follow-up with {top_lead['company_name']}",
                description=str(analysis.get("recommended_next_step") or "Schedule qualification call."),
                priority="high" if top_lead["score"] >= 80 else "medium",
                status="open",
                created_by_agent=self.name,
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

    async def execute_approved_action(
        self,
        session: AsyncSession,
        *,
        tenant_id: str,
        user_id: str | None,
        action_type: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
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
