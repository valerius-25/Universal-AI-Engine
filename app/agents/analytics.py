"""Analytics Agent: aggregates tenant CRM & sales_history KPIs and produces growth/problem insights."""

from __future__ import annotations

import calendar
import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.base import AgentExecutionContext, AgentStepResult, BaseAgent
from app.db.models import Customer, Deal, Lead, SalesHistory
from app.security.rbac import assert_agent_permission


def _parse_json_safely(raw: str) -> dict[str, Any]:
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL)
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {"executive_summary": text[:500]}
    except Exception:
        return {"executive_summary": text[:500]}


def _parse_as_of(raw: str | None) -> datetime | None:
    if not raw:
        return None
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


class AnalyticsAgent(BaseAgent):
    name = "analytics"

    async def execute(
        self,
        session: AsyncSession,
        ctx: AgentExecutionContext,
    ) -> AgentStepResult:
        assert_agent_permission(self.name, "sales_history:read")
        assert_agent_permission(self.name, "deals:read")
        assert_agent_permission(self.name, "leads:read")
        assert_agent_permission(self.name, "customers:read")

        customers = (
            await session.execute(select(Customer).where(Customer.tenant_id == ctx.tenant_id))
        ).scalars().all()
        leads = (
            await session.execute(select(Lead).where(Lead.tenant_id == ctx.tenant_id))
        ).scalars().all()
        deals = (
            await session.execute(select(Deal).where(Deal.tenant_id == ctx.tenant_id))
        ).scalars().all()
        all_sales = (
            await session.execute(
                select(SalesHistory)
                .where(SalesHistory.tenant_id == ctx.tenant_id)
                .order_by(SalesHistory.sale_date.asc())
            )
        ).scalars().all()

        as_of_dt = _parse_as_of(ctx.input_data.get("as_of_date") or ctx.task_input.get("as_of_date"))
        if as_of_dt is not None:
            filtered_sales = [
                s for s in all_sales if (_as_utc(s.sale_date) or as_of_dt) <= as_of_dt
            ]
        else:
            filtered_sales = list(all_sales)

        # Strictly separate closed-won sales from lost/refunded deals!
        won_sales = [s for s in filtered_sales if (s.status or "won").lower() == "won"]
        lost_sales = [s for s in filtered_sales if (s.status or "won").lower() != "won"]

        total_revenue = round(sum(s.total_amount for s in won_sales), 2)
        total_orders = len(won_sales)
        avg_order_value = round(total_revenue / total_orders, 2) if total_orders else 0.0

        revenue_by_category: dict[str, float] = defaultdict(float)
        revenue_by_region: dict[str, float] = defaultdict(float)
        revenue_by_month: dict[str, float] = defaultdict(float)
        currencies = sorted({s.currency for s in won_sales if s.currency})
        for s in won_sales:
            revenue_by_category[s.category] += s.total_amount
            revenue_by_region[s.region or "unknown"] += s.total_amount
            month_key = s.sale_date.strftime("%Y-%m") if s.sale_date else "unknown"
            revenue_by_month[month_key] += s.total_amount

        sorted_months = {k: round(v, 2) for k, v in sorted(revenue_by_month.items())}
        month_keys = [k for k in sorted_months.keys() if k != "unknown"]

        mom_comparison: dict[str, Any] | None = None
        if len(month_keys) >= 2:
            prev_m, curr_m = month_keys[-2], month_keys[-1]
            prev_val, curr_val = sorted_months[prev_m], sorted_months[curr_m]
            change_pct = round(((curr_val - prev_val) / prev_val) * 100.0, 2) if prev_val else None
            mom_comparison = {
                "previous_month": prev_m,
                "previous_amount": prev_val,
                "current_month": curr_m,
                "current_amount": curr_val,
                "change_pct": change_pct,
                "drop_pct": round(-change_pct, 2) if change_pct is not None and change_pct < 0 else 0.0,
            }

        partial_month_info: dict[str, Any] | None = None
        ref_dt = as_of_dt or datetime.now(timezone.utc)
        if month_keys:
            latest_m = month_keys[-1]
            if latest_m == ref_dt.strftime("%Y-%m"):
                days_in_month = calendar.monthrange(ref_dt.year, ref_dt.month)[1]
                is_partial = ref_dt.day < days_in_month
                partial_month_info = {
                    "month": latest_m,
                    "as_of_date": ref_dt.date().isoformat(),
                    "days_elapsed": ref_dt.day,
                    "days_in_month": days_in_month,
                    "is_partial_month": is_partial,
                    "note": (
                        f"{latest_m} is a partial month ({ref_dt.day}/{days_in_month} days elapsed as of {ref_dt.date().isoformat()})."
                        if is_partial
                        else f"{latest_m} is a complete month."
                    ),
                }

        open_deals = [d for d in deals if d.stage not in ("won", "lost")]
        won_deals = [d for d in deals if d.stage == "won"]
        lost_deals = [d for d in deals if d.stage == "lost"]
        closed_total = len(won_deals) + len(lost_deals)
        win_rate = round((len(won_deals) / closed_total) * 100, 1) if closed_total else 0.0

        stalled_deals = [
            {"deal_id": d.id, "title": d.title, "stage": d.stage, "amount": d.amount, "probability": d.probability}
            for d in open_deals
            if d.probability <= 35
        ]

        avg_lead_score = round(sum(l.score for l in leads) / len(leads), 1) if leads else 0.0
        qualified_leads = sum(1 for l in leads if l.status in ("qualified", "converted") or l.score >= 70)

        metrics: dict[str, Any] = {
            "as_of_date": ref_dt.date().isoformat(),
            "currencies": currencies,
            "customers_count": len(customers),
            "leads_count": len(leads),
            "qualified_leads_count": qualified_leads,
            "avg_lead_score": avg_lead_score,
            "deals_count": len(deals),
            "open_pipeline_value": round(sum(d.amount for d in open_deals), 2),
            "won_deals_value": round(sum(d.amount for d in won_deals), 2),
            "win_rate_pct": win_rate,
            "stalled_deals": stalled_deals,
            "sales_orders_count": total_orders,
            "total_sales_revenue": total_revenue,
            "avg_order_value": avg_order_value,
            "lost_sales_excluded": {
                "count": len(lost_sales),
                "total_amount": round(sum(s.total_amount for s in lost_sales), 2),
                "external_ids": [s.external_id for s in lost_sales if s.external_id],
            },
            "revenue_by_category": {k: round(v, 2) for k, v in revenue_by_category.items()},
            "revenue_by_region": {k: round(v, 2) for k, v in revenue_by_region.items()},
            "revenue_by_month": sorted_months,
            "mom_comparison": mom_comparison,
            "partial_month_info": partial_month_info,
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
                        "You are a Revenue & CRM Business Analyst fluent in Armenian (հայերեն), Russian, and English. "
                        "Always write all narrative text values in the same language as the user's goal "
                        "(use clear, executive business Armenian when the goal is in Armenian), while keeping JSON keys in English. "
                        "Use ONLY the exact precomputed metrics provided (never include lost deals in won revenue; "
                        "explicitly quote monthly won totals, MoM % change, and note if the latest month is a partial month). "
                        "Return JSON with keys: executive_summary, key_problems (list[str]), "
                        "growth_opportunities (list[str]), recommended_actions (list[str])."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Goal: {ctx.goal}\nCRM & Sales Metrics: {json.dumps(metrics, ensure_ascii=False)}",
                },
            ],
        )
        insights = _parse_json_safely(llm_resp.content)

        return AgentStepResult(
            output={
                "metrics": metrics,
                "insights": insights,
                "provider": llm_resp.provider,
                "model_name": llm_resp.model_name,
            }
        )
