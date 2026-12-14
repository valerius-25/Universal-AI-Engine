"""Customer Search Agent: discovers companies/leads via lightweight web search + structured extraction."""

from __future__ import annotations

import json
import logging
import re
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import httpx
from bs4 import BeautifulSoup
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.base import (
    AgentExecutionContext,
    AgentStepResult,
    BaseAgent,
    PendingActionProposal,
)
from app.config import get_settings
from app.db.models import Customer, Lead
from app.security.audit import record_audit_log
from app.security.guard import sanitize_untrusted_text
from app.security.rbac import assert_agent_permission

logger = logging.getLogger(__name__)

EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
PHONE_RE = re.compile(r"(?:\+?\d[\d\s\-()]{7,18}\d)")

# Curated fallback discovery catalog for offline/CI environments & rapid MVP demos
FALLBACK_DIRECTORY: list[dict[str, Any]] = [
    {
        "company_name": "Ararat Smile Dental Clinic",
        "industry": "Dentistry",
        "city": "Yerevan",
        "email": "info@araratsmile.am",
        "phone": "+374 10 521-400",
        "website": "https://araratsmile.am",
        "source": "fallback_directory:yerevan_dental",
        "keywords": ["стоматолог", "dental", "ереван", "yerevan", "clinic", "клиник", "ատամնաբուժ", "ստոմատոլոգ", "երևան", "կլինիկ"],
    },
    {
        "company_name": "Kentron Dental Studio",
        "industry": "Dentistry",
        "city": "Yerevan",
        "email": "reception@kentrondental.am",
        "phone": "+374 11 445-210",
        "website": "https://kentrondental.am",
        "source": "fallback_directory:yerevan_dental",
        "keywords": ["стоматолог", "dental", "ереван", "yerevan", "clinic", "клиник", "ատամնաբուժ", "ստոմատոլոգ", "երևան", "կլինիկ"],
    },
    {
        "company_name": "Cascade Implant & Ortho Center",
        "industry": "Dentistry",
        "city": "Yerevan",
        "email": "hello@cascadeortho.am",
        "phone": "+374 91 334-890",
        "website": "https://cascadeortho.am",
        "source": "fallback_directory:yerevan_dental",
        "keywords": ["стоматолог", "dental", "ереван", "yerevan", "implant", "ortho"],
    },
    {
        "company_name": "Nordic Cloud Logistics AB",
        "industry": "Logistics & Supply Chain",
        "city": "Stockholm",
        "email": "sales@nordiccloudlogistics.se",
        "phone": "+46 8 501 223 10",
        "website": "https://nordiccloudlogistics.se",
        "source": "fallback_directory:b2b_europe",
        "keywords": ["logistics", "логистик", "saas", "b2b", "stockholm", "nordic", "cloud"],
    },
    {
        "company_name": "Baltic FinOps Systems",
        "industry": "SaaS / FinTech",
        "city": "Tallinn",
        "email": "partners@balticfinops.ee",
        "phone": "+372 600 8842",
        "website": "https://balticfinops.ee",
        "source": "fallback_directory:b2b_europe",
        "keywords": ["saas", "fintech", "b2b", "finops", "software", "cloud"],
    },
]


def _extract_ddg_target_url(raw_href: str) -> str:
    if not raw_href:
        return ""
    if "uddg=" in raw_href:
        qs = parse_qs(urlparse(raw_href).query)
        if "uddg" in qs and qs["uddg"]:
            return unquote(qs["uddg"][0])
    return raw_href


def _parse_json_safely(raw: str) -> dict[str, Any]:
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL)
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {"raw": parsed}
    except Exception:
        return {"summary": text[:500]}


class CustomerSearchAgent(BaseAgent):
    name = "customer_search"

    async def execute(
        self,
        session: AsyncSession,
        ctx: AgentExecutionContext,
    ) -> AgentStepResult:
        assert_agent_permission(self.name, "web:search")
        settings = get_settings()

        query = str(ctx.input_data.get("query") or ctx.task_input.get("query") or ctx.goal)
        city = ctx.input_data.get("city") or ctx.task_input.get("city")
        industry = ctx.input_data.get("industry") or ctx.task_input.get("industry")
        limit = max(1, min(int(ctx.input_data.get("limit", 5)), 15))
        save_to_crm = bool(ctx.input_data.get("save_to_crm", False))
        offline_only = bool(ctx.input_data.get("offline_only", False))

        discovered: list[dict[str, Any]] = []
        sources_used: list[str] = []

        if settings.enable_live_web_search and not offline_only:
            web_leads = await self._search_duckduckgo(
                query=query,
                city=city,
                industry=industry,
                limit=limit,
                timeout=settings.web_search_timeout_seconds,
            )
            if web_leads:
                discovered.extend(web_leads)
                sources_used.append("duckduckgo_live_and_site_parser")

        # Fill remaining slots with curated fallback directory
        if len(discovered) < limit:
            fallback_leads = self._fallback_discover(query=query, city=city, industry=industry, limit=limit)
            seen_names = {item["company_name"].lower() for item in discovered}
            added_fallback = False
            for item in fallback_leads:
                if item["company_name"].lower() not in seen_names:
                    discovered.append(item)
                    seen_names.add(item["company_name"].lower())
                    added_fallback = True
                if len(discovered) >= limit:
                    break
            if added_fallback:
                sources_used.append("fallback_directory")

        # Cross-check with tenant CRM (leads & customers) as a second real source
        assert_agent_permission(self.name, "leads:read")
        assert_agent_permission(self.name, "customers:read")
        crm_matches, existing_crm_names = await self._lookup_crm_context(
            session, tenant_id=ctx.tenant_id, query=query, city=city, industry=industry
        )
        for item in discovered:
            item["already_in_crm"] = item["company_name"].lower() in existing_crm_names
        if crm_matches:
            sources_used.append("tenant_crm")

        source_mode = "+".join(sources_used) if sources_used else "fallback_directory"

        # Summarize & enrich findings using the config-driven LLM router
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
                        "You are a B2B lead research analyst fluent in Armenian (հայերեն), Russian, and English. "
                        "Always respond in the same language as the user's query (use clear, natural business Armenian "
                        "when the query is in Armenian), while keeping JSON keys strictly in English. "
                        "Review the discovered companies and return JSON with keys: summary (string), quality_notes (string)."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Query: {query}\nDiscovered leads: {json.dumps(discovered, ensure_ascii=False)}",
                },
            ],
        )
        llm_summary = _parse_json_safely(llm_resp.content)

        output: dict[str, Any] = {
            "query": query,
            "source_mode": source_mode,
            "sources_used": sources_used,
            "crm_matches_count": len(crm_matches),
            "crm_matches": crm_matches,
            "leads_found": len(discovered),
            "leads": discovered,
            "llm_summary": llm_summary,
            "provider": llm_resp.provider,
            "model_name": llm_resp.model_name,
        }

        if save_to_crm and discovered:
            assert_agent_permission(self.name, "leads:write")
            require_hitl = (
                len(discovered) >= settings.hitl_bulk_lead_threshold
                or bool(ctx.input_data.get("require_confirmation", False))
            )
            if require_hitl:
                return AgentStepResult(
                    output=output,
                    pending_action=PendingActionProposal(
                        action_type="bulk_create_leads",
                        summary=(
                            f"Approve bulk creation of {len(discovered)} leads for query '{query}'."
                        ),
                        payload={"leads": discovered, "query": query},
                    ),
                )
            saved_ids = await self._persist_leads(session, ctx.tenant_id, ctx.user_id, discovered)
            output["saved_lead_ids"] = saved_ids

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
        assert_agent_permission(self.name, "leads:write")
        if action_type == "bulk_create_leads":
            leads_data = payload.get("leads") or []
            saved_ids = await self._persist_leads(session, tenant_id, user_id, leads_data)
            return {"action_type": action_type, "created_count": len(saved_ids), "lead_ids": saved_ids}
        return await super().execute_approved_action(
            session, tenant_id=tenant_id, user_id=user_id, action_type=action_type, payload=payload
        )

    async def _persist_leads(
        self,
        session: AsyncSession,
        tenant_id: str,
        user_id: str | None,
        leads_data: list[dict[str, Any]],
    ) -> list[str]:
        existing_stmt = select(Lead.company_name).where(Lead.tenant_id == tenant_id)
        existing_names = {name.lower() for name in (await session.execute(existing_stmt)).scalars().all()}

        created_ids: list[str] = []
        for item in leads_data:
            name = str(item.get("company_name") or "").strip()
            if not name or name.lower() in existing_names:
                continue
            lead = Lead(
                tenant_id=tenant_id,
                company_name=name,
                industry=item.get("industry"),
                email=item.get("email"),
                phone=item.get("phone"),
                website=item.get("website"),
                city=item.get("city"),
                source=str(item.get("source") or "customer_search"),
                status="new",
                score=0,
                notes=item.get("snippet") or item.get("notes"),
            )
            session.add(lead)
            await session.flush()
            created_ids.append(lead.id)
            existing_names.add(name.lower())

        await record_audit_log(
            session,
            tenant_id=tenant_id,
            user_id=user_id,
            actor_type="agent",
            action="crm.leads_bulk_created",
            resource_type="lead",
            details={"agent": self.name, "created_count": len(created_ids), "lead_ids": created_ids},
        )
        return created_ids

    async def _search_duckduckgo(
        self,
        *,
        query: str,
        city: str | None,
        industry: str | None,
        limit: int,
        timeout: float,
    ) -> list[dict[str, Any]]:
        search_q = " ".join(part for part in [query, city or ""] if part).strip()
        url = "https://html.duckduckgo.com/html/"
        headers = {"User-Agent": "Mozilla/5.0 (compatible; UniversalAgentEngineMVP/0.1)"}
        try:
            async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
                resp = await client.post(url, data={"q": search_q}, headers=headers)
                if resp.status_code != 200:
                    return []
                html = resp.text
        except Exception as exc:
            logger.info("Live DuckDuckGo search unavailable, falling back to local discovery: %s", exc)
            return []

        soup = BeautifulSoup(html, "html.parser")
        results: list[dict[str, Any]] = []
        for block in soup.select(".result"):
            title_el = block.select_one(".result__a")
            snippet_el = block.select_one(".result__snippet")
            if not title_el:
                continue
            raw_title = sanitize_untrusted_text(title_el.get_text(" ", strip=True), max_len=140)
            raw_snippet = sanitize_untrusted_text(
                snippet_el.get_text(" ", strip=True) if snippet_el else "",
                max_len=300,
            )
            target_url = _extract_ddg_target_url(str(title_el.get("href") or ""))
            if not raw_title or not target_url.startswith("http"):
                continue

            combined = f"{raw_title} {raw_snippet}"
            email_match = EMAIL_RE.search(combined)
            phone_match = PHONE_RE.search(combined)
            domain = urlparse(target_url).netloc

            email_val = email_match.group(0) if email_match else None
            phone_val = phone_match.group(0).strip() if phone_match else None
            src_label = "duckduckgo_html"

            # Lightweight landing-page parse to enrich contacts if missing in snippet
            if (not email_val or not phone_val) and target_url.startswith("http"):
                page_email, page_phone = await self._enrich_from_website(target_url, timeout=min(4.0, timeout))
                if page_email and not email_val:
                    email_val = page_email
                    src_label = "duckduckgo_html+site_parser"
                if page_phone and not phone_val:
                    phone_val = page_phone
                    src_label = "duckduckgo_html+site_parser"

            results.append(
                {
                    "company_name": raw_title.split(" - ")[0].split(" | ")[0][:120],
                    "industry": industry or "Discovered via Web",
                    "city": city,
                    "email": email_val or (f"info@{domain.removeprefix('www.')}" if domain else None),
                    "phone": phone_val,
                    "website": target_url,
                    "source": src_label,
                    "snippet": raw_snippet,
                }
            )
            if len(results) >= limit:
                break
        return results

    async def _enrich_from_website(self, url: str, timeout: float = 4.0) -> tuple[str | None, str | None]:
        try:
            async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
                resp = await client.get(url, headers={"User-Agent": "Mozilla/5.0 (compatible; AgentEngineMVP/0.1)"})
                if resp.status_code != 200 or "text/html" not in resp.headers.get("content-type", ""):
                    return None, None
                soup = BeautifulSoup(resp.text[:50000], "html.parser")
                text = sanitize_untrusted_text(soup.get_text(" ", strip=True), max_len=4000)
                email_match = EMAIL_RE.search(text)
                phone_match = PHONE_RE.search(text)
                return (
                    email_match.group(0) if email_match else None,
                    phone_match.group(0).strip() if phone_match else None,
                )
        except Exception:
            return None, None

    async def _lookup_crm_context(
        self,
        session: AsyncSession,
        *,
        tenant_id: str,
        query: str,
        city: str | None,
        industry: str | None,
    ) -> tuple[list[dict[str, Any]], set[str]]:
        leads_rows = (
            await session.execute(select(Lead).where(Lead.tenant_id == tenant_id))
        ).scalars().all()
        cust_rows = (
            await session.execute(select(Customer).where(Customer.tenant_id == tenant_id))
        ).scalars().all()

        existing_names = {l.company_name.lower() for l in leads_rows} | {c.name.lower() for c in cust_rows}
        tokens = [
            t
            for t in re.findall(
                r"[0-9a-zA-Zа-яА-ЯёЁ\u0531-\u0556\u0561-\u0587]{3,}",
                f"{query} {city or ''} {industry or ''}".lower(),
            )
        ]

        matches: list[dict[str, Any]] = []
        for l in leads_rows:
            haystack = f"{l.company_name} {l.industry or ''} {l.city or ''} {l.notes or ''}".lower()
            if any(tok in haystack for tok in tokens) or (city and l.city and city.lower() in l.city.lower()):
                matches.append(
                    {
                        "lead_id": l.id,
                        "company_name": l.company_name,
                        "industry": l.industry,
                        "city": l.city,
                        "email": l.email,
                        "phone": l.phone,
                        "website": l.website,
                        "source": "crm_database:leads",
                        "already_in_crm": True,
                    }
                )
        for c in cust_rows:
            haystack = f"{c.name} {c.industry or ''} {c.city or ''} {c.notes or ''}".lower()
            if any(tok in haystack for tok in tokens) or (city and c.city and city.lower() in c.city.lower()):
                matches.append(
                    {
                        "customer_id": c.id,
                        "company_name": c.name,
                        "industry": c.industry,
                        "city": c.city,
                        "email": c.email,
                        "phone": c.phone,
                        "website": c.website,
                        "source": "crm_database:customers",
                        "already_in_crm": True,
                    }
                )
        return matches, existing_names

    def _fallback_discover(
        self,
        *,
        query: str,
        city: str | None,
        industry: str | None,
        limit: int,
    ) -> list[dict[str, Any]]:
        q_lower = f"{query} {city or ''} {industry or ''}".lower()
        scored: list[tuple[int, dict[str, Any]]] = []
        for entry in FALLBACK_DIRECTORY:
            score = sum(1 for kw in entry["keywords"] if kw in q_lower)
            scored.append((score, entry))
        scored.sort(key=lambda pair: pair[0], reverse=True)

        selected = [e for score, e in scored if score > 0][:limit]
        if not selected:
            selected = [e for _, e in scored[:limit]]

        return [
            {
                "company_name": e["company_name"],
                "industry": industry or e["industry"],
                "city": city or e["city"],
                "email": e["email"],
                "phone": e["phone"],
                "website": e["website"],
                "source": e["source"],
            }
            for e in selected
        ]
