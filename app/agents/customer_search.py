"""Customer Search Agent: discovers companies/leads via lightweight web search + structured extraction."""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import time
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urljoin, urlparse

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

# Directory, map-aggregator, marketplace & social domains that are NOT standalone B2B company websites
EXCLUDED_WEB_DOMAINS: tuple[str, ...] = (
    "maps.apple.com",
    "list.am",
    "spyur.am",
    "yell.am",
    "yell.ru",
    "yelp.com",
    "tripadvisor.com",
    "wikipedia.org",
    "youtube.com",
    "youtu.be",
    "tiktok.com",
    "pinterest.com",
    "linkedin.com",
    "facebook.com",
    "instagram.com",
    "t.me",
    "vk.com",
    "ok.ru",
    "avito.ru",
    "wildberries.ru",
    "ozon.ru",
    "amazon.com",
    "aliexpress.com",
    "duckduckgo.com",
    "mirstat.ru",
    "zoon.ru",
    "spravker.ru",
    "orgpage.ru",
    "flamp.ru",
    "maps.me",
)

# Domain-prefix families (blocks any country TLD like yandex.by, am.ozon.com, 2gis.am, google.ru, etc.)
EXCLUDED_WEB_PREFIXES: tuple[str, ...] = (
    "yandex.",
    "2gis.",
    "google.",
    "cataloxy.",
    "ozon.",
    "wildberries.",
    "aliexpress.",
    "amazon.",
)

_JUNK_EMAIL_DOMAINS: tuple[str, ...] = (
    "example.com",
    "example.org",
    "sentry.io",
    "wixpress.com",
    "w3.org",
    "schema.org",
)
_JUNK_EMAIL_EXTS: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp", ".css", ".js")


def _is_excluded_aggregator_url(url: str) -> bool:
    host = urlparse(url).netloc.lower().removeprefix("www.")
    if not host:
        return True
    if any(host.startswith(pref) or f".{pref}" in host for pref in EXCLUDED_WEB_PREFIXES):
        return True
    return any(host == dom or host.endswith(f".{dom}") for dom in EXCLUDED_WEB_DOMAINS)


def _clean_email(raw: str | None) -> str | None:
    if not raw:
        return None
    val = raw.strip().removeprefix("mailto:").split("?")[0].strip()
    m = EMAIL_RE.search(val)
    if not m:
        return None
    email = m.group(0).lower()
    if any(email.endswith(ext) for ext in _JUNK_EMAIL_EXTS):
        return None
    domain = email.split("@", 1)[-1]
    if any(domain == d or domain.endswith(f".{d}") for d in _JUNK_EMAIL_DOMAINS):
        return None
    return email


def _clean_phone(raw: str | None) -> str | None:
    if not raw:
        return None
    val = raw.strip().removeprefix("tel:").strip()
    # Reject ISO dates like 2026-12-23
    if re.fullmatch(r"\d{4}[-/.]\d{2}[-/.]\d{2}", val):
        return None
    digits = re.sub(r"\D", "", val)
    if not (8 <= len(digits) <= 15):
        return None
    return val[:28]


def _extract_contacts_from_html(html: str, base_url: str) -> tuple[str | None, str | None, str | None]:
    """Extract (email, phone, contact_page_url) from HTML using mailto/tel links first, then text regex."""
    soup = BeautifulSoup(html[:80000], "html.parser")
    email_val: str | None = None
    phone_val: str | None = None
    contact_url: str | None = None
    base_host = urlparse(base_url).netloc.lower().removeprefix("www.")

    for a in soup.select("a[href]"):
        href = str(a.get("href") or "").strip()
        href_low = href.lower()
        if not email_val and href_low.startswith("mailto:"):
            email_val = _clean_email(href)
        elif not phone_val and href_low.startswith("tel:"):
            phone_val = _clean_phone(href)
        elif not contact_url and any(
            kw in href_low or kw in a.get_text(" ", strip=True).lower()
            for kw in ("/contact", "contacts", "kontakt", "կապ", "контакт")
        ):
            resolved = urljoin(base_url, href)
            r_host = urlparse(resolved).netloc.lower().removeprefix("www.")
            if resolved.startswith("http") and r_host == base_host and resolved.rstrip("/") != base_url.rstrip("/"):
                contact_url = resolved

    if not email_val or not phone_val:
        text = sanitize_untrusted_text(soup.get_text(" ", strip=True), max_len=6000)
        if not email_val:
            for m in EMAIL_RE.finditer(text):
                cleaned = _clean_email(m.group(0))
                if cleaned:
                    email_val = cleaned
                    break
        if not phone_val:
            for m in PHONE_RE.finditer(text):
                cleaned = _clean_phone(m.group(0))
                if cleaned:
                    phone_val = cleaned
                    break

    return email_val, phone_val, contact_url

LOCAL_ARMENIA_POI_DB = Path(__file__).resolve().parent.parent.parent / "data" / "armenia_pois.sqlite"
_OVERPASS_CACHE: dict[tuple[str, str, str, int], tuple[float, list[dict[str, Any]]]] = {}
_OVERPASS_CACHE_TTL_SECONDS = 3600.0


def _extract_site_name_from_html(html: str, url: str) -> str | None:
    """Extract clean brand/company name from og:site_name or application-name meta tags."""
    soup = BeautifulSoup(html[:40000], "html.parser")
    for sel in ('meta[property="og:site_name"]', 'meta[name="application-name"]', 'meta[name="apple-mobile-web-app-title"]'):
        tag = soup.select_one(sel)
        if tag and tag.get("content"):
            cand = sanitize_untrusted_text(str(tag.get("content")).strip(), max_len=80)
            if len(cand) >= 2:
                return cand
    return None


def _resolve_web_company_name(raw_title: str, site_name: str | None, domain: str) -> str:
    """Prefer real og:site_name or brand+domain when page <title> is a product category."""
    if site_name and len(site_name.strip()) >= 2:
        return site_name.strip()[:120]
    first_part = re.split(r"\s+[-|—–:]\s+", raw_title)[0].strip()
    brand_from_domain = domain.split(".")[0].replace("-", " ").strip().title() if domain else ""
    if not first_part or len(first_part) > 48:
        if brand_from_domain:
            return f"{brand_from_domain} ({domain})"[:120]
    if brand_from_domain and brand_from_domain.lower() not in first_part.lower():
        return f"{brand_from_domain} — {first_part}"[:120]
    return (first_part or raw_title)[:120]


# OpenStreetMap Overpass mirrors (100% free, no API key, real businesses in Armenia & worldwide)
OVERPASS_ENDPOINTS = [
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]

CITY_BBOXES: dict[str, tuple[str, tuple[float, float, float, float]]] = {
    "yerevan": ("Yerevan", (40.10, 44.40, 40.25, 44.60)),
    "ереван": ("Yerevan", (40.10, 44.40, 40.25, 44.60)),
    "երևան": ("Yerevan", (40.10, 44.40, 40.25, 44.60)),
    "gyumri": ("Gyumri", (40.74, 43.80, 40.84, 43.89)),
    "гюмри": ("Gyumri", (40.74, 43.80, 40.84, 43.89)),
    "գյումրի": ("Gyumri", (40.74, 43.80, 40.84, 43.89)),
    "vanadzor": ("Vanadzor", (40.78, 44.44, 40.85, 44.54)),
    "վանաձոր": ("Vanadzor", (40.78, 44.44, 40.85, 44.54)),
    "dilijan": ("Dilijan", (40.72, 44.82, 40.77, 44.90)),
    "armenia": ("Armenia", (38.84, 43.44, 41.30, 46.63)),
    "армени": ("Armenia", (38.84, 43.44, 41.30, 46.63)),
    "հայաստան": ("Armenia", (38.84, 43.44, 41.30, 46.63)),
}

OSM_CATEGORY_RULES: list[tuple[list[str], str, str, str]] = [
    (["ատամնաբուժ", "ստոմատոլոգ", "стоматолог", "dental", "dentist"], "amenity", "dentist", "Dentistry"),
    (
        [
            "էլեկտր",
            "շինանյութ",
            "գործիք",
            "электр",
            "узо",
            "выключател",
            "розет",
            "штепсел",
            "штепцел",
            "автомат",
            "строймат",
            "хозтовар",
            "инструмент",
            "electrical",
            "hardware",
            "lighting",
            "doityourself",
        ],
        "shop",
        "electrical|hardware|doityourself|lighting",
        "Electrical & Hardware",
    ),
    (["շինարար", "строител", "стройк", "construction", "contractor"], "office", "construction_company", "Construction"),
    (["դեղատուն", "аптек", "pharmacy"], "amenity", "pharmacy", "Pharmacy"),
    (["կլինիկ", "բժշկ", "клиник", "clinic", "hospital"], "amenity", "clinic", "Medical Clinic"),
    (["ռեստորան", "ресторан", "restaurant"], "amenity", "restaurant", "Restaurant"),
    (["սրճարան", "кафе", "cafe", "coffee"], "amenity", "cafe", "Cafe"),
    (["հյուրանոց", "отел", "гостиниц", "hotel"], "tourism", "hotel", "Hospitality"),
    (["գեղեցկ", "салон", "beauty", "hairdresser"], "shop", "beauty", "Beauty Salon"),
    (["բանկ", "банк", "bank"], "amenity", "bank", "Banking"),
]

# Curated fallback discovery catalog for offline/CI environments & explicit demo mode
FALLBACK_DIRECTORY: list[dict[str, Any]] = [
    {
        "company_name": "Ararat Smile Dental Clinic",
        "industry": "Dentistry",
        "city": "Yerevan",
        "email": "info@araratsmile.am",
        "phone": "+374 10 521-400",
        "website": "https://araratsmile.am",
        "source": "fallback_directory:yerevan_dental",
        "industry_keywords": ["стоматолог", "dental", "dentist", "clinic", "клиник", "ատամնաբուժ", "ստոմատոլոգ", "կլինիկ"],
        "city_keywords": ["yerevan", "ереван", "երևան"],
    },
    {
        "company_name": "Kentron Dental Studio",
        "industry": "Dentistry",
        "city": "Yerevan",
        "email": "reception@kentrondental.am",
        "phone": "+374 11 445-210",
        "website": "https://kentrondental.am",
        "source": "fallback_directory:yerevan_dental",
        "industry_keywords": ["стоматолог", "dental", "dentist", "clinic", "клиник", "ատամնաբուժ", "ստոմատոլոգ", "կլինիկ"],
        "city_keywords": ["yerevan", "ереван", "երևան"],
    },
    {
        "company_name": "Cascade Implant & Ortho Center",
        "industry": "Dentistry",
        "city": "Yerevan",
        "email": "hello@cascadeortho.am",
        "phone": "+374 91 334-890",
        "website": "https://cascadeortho.am",
        "source": "fallback_directory:yerevan_dental",
        "industry_keywords": ["стоматолог", "dental", "dentist", "implant", "ortho", "ատամնաբուժ", "ստոմատոլոգ"],
        "city_keywords": ["yerevan", "ереван", "երևան"],
    },
    {
        "company_name": "Nordic Cloud Logistics AB",
        "industry": "Logistics & Supply Chain",
        "city": "Stockholm",
        "email": "sales@nordiccloudlogistics.se",
        "phone": "+46 8 501 223 10",
        "website": "https://nordiccloudlogistics.se",
        "source": "fallback_directory:b2b_europe",
        "industry_keywords": ["logistics", "логистик", "supply chain", "saas", "b2b", "cloud"],
        "city_keywords": ["stockholm", "nordic", "sweden", "стокгольм"],
    },
    {
        "company_name": "Baltic FinOps Systems",
        "industry": "SaaS / FinTech",
        "city": "Tallinn",
        "email": "partners@balticfinops.ee",
        "phone": "+372 600 8842",
        "website": "https://balticfinops.ee",
        "source": "fallback_directory:b2b_europe",
        "industry_keywords": ["saas", "fintech", "b2b", "finops", "software", "cloud"],
        "city_keywords": ["tallinn", "baltic", "estonia", "таллин"],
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


def _detect_lang(text: str) -> str:
    if re.search(r"[\u0531-\u0556\u0561-\u0587]", text or ""):
        return "hy"
    if re.search(r"[а-яА-ЯёЁ]", text or ""):
        return "ru"
    return "en"


def _default_zero_leads_guidance(query: str, city: str | None, industry: str | None) -> tuple[str, list[str]]:
    lang = _detect_lang(f"{query} {city or ''} {industry or ''}")
    if lang == "hy":
        return (
            f"«{query}» հարցումով համապատասխան լիդեր չգտնվեցին (0 արդյունք)։",
            [
                "Ընդլայնեք կամ պարզեցրեք որոնման բանալի բառերը հայերենով, ռուսերենով և անգլերենով (օրինակ՝ «շինանյութ», «էլեկտրատեխնիկա», «hardware store»):",
                "Որոնեք ըստ կոնկրետ քաղաքների (Երևան, Գյումրի, Վանաձոր)՝ ամբողջ երկրի փոխարեն:",
                "Ստուգեք տեղական բիզնես տեղեկատուները՝ Spyur.am, 2GIS, Google Maps / Google Places API:",
                "Դիտարկեք պետական գնումների հարթակները (armeps.am), շինարարական տենդերները և Facebook/Instagram բիզնես էջերը:",
                "Ներմուծեք արդեն ունեցած կոնտակտների ցանկը CRM (POST /crm/leads) և գործարկեք Sales Agent-ը դրանց վրա:",
            ],
        )
    if lang == "ru":
        return (
            f"По запросу «{query}» подходящих лидов не найдено (0 результатов).",
            [
                "Упростите или расширьте ключевые слова запроса на русском, армянском и английском (например: «стройматериалы», «էլեկտրատեխնիկա», «electrical hardware»).",
                "Сузьте географию до конкретных городов (Ереван, Гюмри, Ванадзор) — карты часто отдают точнее по городу, чем по всей стране.",
                "Используйте локальные бизнес-справочники: Spyur.am, 2GIS, Google Maps / Google Places API.",
                "Проверьте тендерные и B2B-площадки (например, armeps.am для Армении), отраслевые каталоги и бизнес-страницы в Facebook/Instagram.",
                "Загрузите собственный список контактов/базу в CRM (POST /crm/leads) и запустите Sales Agent для их оценки.",
            ],
        )
    return (
        f"No matching leads were found for query '{query}' (0 results).",
        [
            "Broaden or rephrase keywords in local languages (Armenian, Russian, and English synonyms).",
            "Search by specific cities (e.g., Yerevan, Gyumri, Vanadzor) instead of a country-wide bounding box.",
            "Check local business directories such as Spyur.am, 2GIS, or connect Google Places API.",
            "Explore public procurement portals (e.g., armeps.am), trade directories, and B2B social pages.",
            "Import an existing prospect list into CRM (POST /crm/leads) and run Sales Agent directly on those leads.",
        ],
    )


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
        limit = max(1, min(int(ctx.input_data.get("limit", 5)), 30))
        save_to_crm = bool(ctx.input_data.get("save_to_crm", False))
        offline_only = bool(ctx.input_data.get("offline_only", False))
        default_allow_fallback = offline_only or not settings.enable_live_web_search
        allow_fallback_directory = bool(
            ctx.input_data.get("allow_fallback_directory", default_allow_fallback)
        )

        discovered: list[dict[str, Any]] = []
        sources_used: list[str] = []

        # Source 0: Local Armenia OpenStreetMap POI SQLite index (~3ms, 16,114 real businesses, zero 504 errors!)
        if settings.enable_live_web_search and not offline_only:
            local_osm_leads = self._search_local_armenia_osm(
                query=query,
                city=city,
                industry=industry,
                limit=limit,
            )
            if local_osm_leads:
                discovered.extend(local_osm_leads)
                sources_used.append("local_armenia_osm_map")

        # Source 1: Real OpenStreetMap Overpass API (with 1h cache) + Nominatim fallback if more leads needed
        if settings.enable_live_web_search and not offline_only and len(discovered) < limit:
            osm_leads = await self._search_overpass_osm(
                query=query,
                city=city,
                industry=industry,
                limit=limit - len(discovered),
                timeout=max(10.0, float(settings.web_search_timeout_seconds)),
            )
            if osm_leads:
                seen_names = {item["company_name"].lower() for item in discovered}
                added_osm = False
                for ol in osm_leads:
                    if ol["company_name"].lower() not in seen_names:
                        discovered.append(ol)
                        seen_names.add(ol["company_name"].lower())
                        added_osm = True
                if added_osm:
                    sources_used.append("openstreetmap_overpass")
            if len(discovered) < limit:
                nom_leads = await self._search_nominatim_osm(
                    query=query,
                    city=city,
                    industry=industry,
                    limit=limit - len(discovered),
                    timeout=float(settings.web_search_timeout_seconds),
                )
                if nom_leads:
                    seen_names = {item["company_name"].lower() for item in discovered}
                    added_nom = False
                    for nl in nom_leads:
                        if nl["company_name"].lower() not in seen_names:
                            discovered.append(nl)
                            seen_names.add(nl["company_name"].lower())
                            added_nom = True
                    if added_nom:
                        sources_used.append("openstreetmap_nominatim")

        # Source 2: Live DuckDuckGo HTML search + landing-page contact parser if we still need more leads
        if settings.enable_live_web_search and not offline_only and len(discovered) < limit:
            web_leads = await self._search_duckduckgo(
                query=query,
                city=city,
                industry=industry,
                limit=limit - len(discovered),
                timeout=settings.web_search_timeout_seconds,
            )
            if web_leads:
                seen_names = {item["company_name"].lower() for item in discovered}
                added_web = False
                for wl in web_leads:
                    if wl["company_name"].lower() not in seen_names:
                        discovered.append(wl)
                        seen_names.add(wl["company_name"].lower())
                        added_web = True
                if added_web:
                    sources_used.append("duckduckgo_live_and_site_parser")

        # Curated fallback directory: only in offline/explicit-fallback mode, strictly matched by industry & city
        if allow_fallback_directory and len(discovered) < limit:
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

        source_mode = "+".join(sources_used) if sources_used else "no_results"

        # Summarize & enrich findings using the config-driven LLM router
        if discovered:
            system_prompt = (
                "You are a B2B lead research analyst fluent in Armenian (հայերեն), Russian, and English. "
                "Always respond in the same language as the user's query (use clear, natural business Armenian "
                "when the query is in Armenian), while keeping JSON keys strictly in English. "
                "Review the discovered companies and return JSON with keys: summary (string), quality_notes (string)."
            )
            user_prompt = f"Query: {query}\nDiscovered leads: {json.dumps(discovered, ensure_ascii=False)}"
        else:
            system_prompt = (
                "You are a B2B lead research analyst fluent in Armenian (հայերեն), Russian, and English. "
                "Always respond in the same language as the user's query (use clear, natural business Armenian "
                "when the query is in Armenian), while keeping JSON keys strictly in English. "
                "Zero matching leads were found. Honestly state that NO leads were found — NEVER invent or fabricate "
                "company names. Return JSON with keys: summary (string explaining 0 leads were found), "
                "quality_notes (string explaining possible reasons), and alternative_search_suggestions "
                "(list of 4-5 concrete alternative ways/channels/queries to find these B2B leads)."
            )
            user_prompt = (
                f"Query: {query}\nCity: {city or 'not specified'}\nIndustry: {industry or 'not specified'}\n"
                f"Offline only: {offline_only}\nDiscovered leads: [] (0 found)"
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
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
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
        if not discovered:
            zero_msg, default_alternatives = _default_zero_leads_guidance(query, city, industry)
            llm_alts = llm_summary.get("alternative_search_suggestions")
            alternatives = (
                [str(item) for item in llm_alts if str(item).strip()]
                if isinstance(llm_alts, list) and llm_alts
                else default_alternatives
            )
            output["no_leads_found"] = True
            output["message"] = zero_msg
            output["alternative_ways_to_find_leads"] = alternatives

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

    def _search_local_armenia_osm(
        self,
        *,
        query: str,
        city: str | None,
        industry: str | None,
        limit: int,
        db_path: Path | None = None,
    ) -> list[dict[str, Any]]:
        """Query local Armenia OpenStreetMap POI SQLite index (~3ms, zero network/504 errors)."""
        target_db = db_path or LOCAL_ARMENIA_POI_DB
        if not target_db.exists():
            return []

        combined_q = f"{query} {city or ''} {industry or ''}".lower()
        resolved_city: str | None = None
        for key, (cname, _) in CITY_BBOXES.items():
            if key in combined_q:
                resolved_city = cname
                break
        if resolved_city is None:
            # Only use Armenia map when query/city targets Armenia or an Armenian city
            return []

        osm_tag_key: str | None = None
        osm_tag_vals: list[str] = []
        resolved_industry = industry
        for keywords, t_key, t_val, label in OSM_CATEGORY_RULES:
            if any(kw in combined_q for kw in keywords):
                osm_tag_key = t_key
                osm_tag_vals = [v.strip() for v in t_val.split("|") if v.strip()]
                resolved_industry = resolved_industry or label
                break

        try:
            conn = sqlite3.connect(f"file:{target_db}?mode=ro", uri=True)
            conn.row_factory = sqlite3.Row
            rows: list[sqlite3.Row] = []

            city_clause = ""
            city_params: list[Any] = []
            if resolved_city != "Armenia":
                city_clause = " AND LOWER(city) = LOWER(?)"
                city_params.append(resolved_city)

            if osm_tag_key and osm_tag_vals:
                placeholders = ",".join("?" for _ in osm_tag_vals)
                sql = (
                    f"SELECT * FROM pois WHERE tag_key = ? AND tag_val IN ({placeholders}){city_clause} "
                    f"ORDER BY richness DESC, osm_id ASC LIMIT ?"
                )
                rows = conn.execute(sql, [osm_tag_key, *osm_tag_vals, *city_params, max(limit * 6, 60)]).fetchall()
            else:
                # Direct keyword search in localized business names/descriptions for custom niches
                stop_words = {"armenia", "yerevan", "gyumri", "vanadzor", "dilijan", "ереван", "армения", "армении", "երևան", "հայաստան", "найти", "компании", "компаний", "магазины", "find", "companies"}
                tokens = [
                    t
                    for t in re.findall(r"[0-9a-zA-Zа-яА-ЯёЁ\u0531-\u0556\u0561-\u0587]{4,}", f"{query} {industry or ''}".lower())
                    if t not in stop_words
                ][:5]
                if tokens:
                    like_clauses = " OR ".join("LOWER(name_search) LIKE ?" for _ in tokens)
                    like_params = [f"%{t}%" for t in tokens]
                    sql = (
                        f"SELECT * FROM pois WHERE ({like_clauses}){city_clause} "
                        f"ORDER BY richness DESC, osm_id ASC LIMIT ?"
                    )
                    rows = conn.execute(sql, [*like_params, *city_params, max(limit * 5, 40)]).fetchall()
            conn.close()
        except Exception as exc:
            logger.warning("Local Armenia POI DB query failed: %s", exc)
            return []

        deduped: list[dict[str, Any]] = []
        seen_names: set[str] = set()
        seen_domains: set[str] = set()
        generic_hosts = {"openstreetmap.org", "facebook.com", "instagram.com", "fb.com", "t.me"}

        for row in rows:
            name = str(row["name"]).strip()
            if not name or name.lower() in seen_names:
                continue
            raw_web = str(row["website"] or "").strip()
            osm_url = f"https://www.openstreetmap.org/{row['osm_type']}/{row['osm_id']}"
            website = raw_web or osm_url
            host = urlparse(website).netloc.lower().removeprefix("www.") if website.startswith("http") else ""
            if host and host not in generic_hosts:
                if host in seen_domains:
                    continue
                seen_domains.add(host)
            seen_names.add(name.lower())

            deduped.append(
                {
                    "company_name": sanitize_untrusted_text(name, max_len=140),
                    "industry": resolved_industry or str(row["tag_val"]).title(),
                    "city": row["city"] or resolved_city,
                    "address": sanitize_untrusted_text(row["address"], max_len=160) if row["address"] else None,
                    "email": row["email"],
                    "phone": row["phone"],
                    "website": website,
                    "source": f"local_armenia_osm:{osm_url}",
                }
            )
            if len(deduped) >= limit:
                break
        return deduped

    async def _search_overpass_osm(
        self,
        *,
        query: str,
        city: str | None,
        industry: str | None,
        limit: int,
        timeout: float,
    ) -> list[dict[str, Any]]:
        """Query OpenStreetMap Overpass API (with 1h TTL cache) for real local businesses."""
        combined_q = f"{query} {city or ''} {industry or ''}".lower()

        resolved_city = city
        bbox: tuple[float, float, float, float] | None = None
        for key, (cname, coords) in CITY_BBOXES.items():
            if key in combined_q:
                resolved_city = resolved_city or cname
                bbox = coords
                break
        if bbox is None:
            return []

        osm_tag_key, osm_tag_val, resolved_industry = None, None, industry
        for keywords, t_key, t_val, label in OSM_CATEGORY_RULES:
            if any(kw in combined_q for kw in keywords):
                osm_tag_key, osm_tag_val = t_key, t_val
                resolved_industry = resolved_industry or label
                break
        if not osm_tag_key or not osm_tag_val:
            return []

        cache_key = (resolved_city or "", osm_tag_key, osm_tag_val, limit)
        cached = _OVERPASS_CACHE.get(cache_key)
        if cached and (time.monotonic() - cached[0]) < _OVERPASS_CACHE_TTL_SECONDS:
            return [dict(item) for item in cached[1]]

        s, w, n, e = bbox
        # Use indexed exact-tag unions (much faster than regex `~` on country-wide bboxes)
        tag_vals = [v.strip() for v in osm_tag_val.split("|") if v.strip()]
        if len(tag_vals) == 1:
            query_body = f"node[{osm_tag_key}={tag_vals[0]}]({s},{w},{n},{e});"
        else:
            union_parts = "".join(f"node[{osm_tag_key}={val}]({s},{w},{n},{e});" for val in tag_vals)
            query_body = f"({union_parts});"
        fetch_cap = max(limit * 6, 40)
        overpass_ql = f"[out:json][timeout:10];{query_body}out {fetch_cap};"

        data: dict[str, Any] | None = None
        headers = {"User-Agent": "UniversalAIAgentEngineMVP/0.1", "Accept": "application/json"}
        for endpoint in OVERPASS_ENDPOINTS:
            try:
                async with httpx.AsyncClient(timeout=timeout) as client:
                    resp = await client.post(endpoint, data={"data": overpass_ql}, headers=headers)
                    if resp.status_code == 200:
                        data = resp.json()
                        break
            except Exception as exc:
                logger.info("Overpass endpoint %s unavailable: %s", endpoint, exc)
                continue

        if not data:
            return []

        parsed = self.parse_overpass_elements(
            data.get("elements") or [],
            city=resolved_city,
            industry=resolved_industry or osm_tag_val.title(),
            limit=limit,
        )
        if parsed:
            _OVERPASS_CACHE[cache_key] = (time.monotonic(), [dict(item) for item in parsed])
        return parsed

    @staticmethod
    def parse_overpass_elements(
        elements: list[dict[str, Any]],
        *,
        city: str | None,
        industry: str,
        limit: int,
    ) -> list[dict[str, Any]]:
        """Parse Overpass JSON elements, prioritizing entries with real contacts/websites."""
        parsed: list[tuple[int, dict[str, Any]]] = []
        seen: set[str] = set()
        for el in elements:
            tags = el.get("tags") or {}
            name = (
                tags.get("name:hy")
                or tags.get("name")
                or tags.get("name:en")
                or tags.get("name:ru")
                or ""
            ).strip()
            if not name or name.lower() in seen:
                continue
            seen.add(name.lower())

            phone = tags.get("phone") or tags.get("contact:phone") or tags.get("mobile")
            email = tags.get("email") or tags.get("contact:email")
            website = (
                tags.get("website")
                or tags.get("contact:website")
                or tags.get("contact:facebook")
                or tags.get("contact:instagram")
            )
            street = tags.get("addr:street") or tags.get("addr:street:hy") or ""
            housenumber = tags.get("addr:housenumber") or ""
            address = f"{street} {housenumber}".strip() or None
            el_type = el.get("type", "node")
            el_id = el.get("id")
            osm_url = f"https://www.openstreetmap.org/{el_type}/{el_id}" if el_id else "openstreetmap_overpass"

            richness = (3 if phone else 0) + (3 if website else 0) + (2 if email else 0) + (1 if address else 0)
            parsed.append(
                (
                    richness,
                    {
                        "company_name": sanitize_untrusted_text(name, max_len=140),
                        "industry": industry,
                        "city": city,
                        "address": sanitize_untrusted_text(address, max_len=160) if address else None,
                        "email": email,
                        "phone": phone,
                        "website": website or osm_url,
                        "source": f"openstreetmap_overpass:{osm_url}",
                    },
                )
            )

        parsed.sort(key=lambda pair: pair[0], reverse=True)
        deduped: list[dict[str, Any]] = []
        seen_domains: set[str] = set()
        generic_hosts = {"openstreetmap.org", "facebook.com", "instagram.com", "fb.com", "t.me"}
        for _, item in parsed:
            raw_web = str(item.get("website") or "").strip()
            host = urlparse(raw_web).netloc.lower().removeprefix("www.") if raw_web.startswith("http") else ""
            if host and host not in generic_hosts:
                if host in seen_domains:
                    continue
                seen_domains.add(host)
            deduped.append(item)
            if len(deduped) >= limit:
                break
        return deduped

    async def _search_nominatim_osm(
        self,
        *,
        query: str,
        city: str | None,
        industry: str | None,
        limit: int,
        timeout: float,
    ) -> list[dict[str, Any]]:
        """Fast OpenStreetMap Nominatim search fallback when Overpass mirrors are congested."""
        combined_q = f"{query} {city or ''} {industry or ''}".lower()
        resolved_city = city or next((cname for k, (cname, _) in CITY_BBOXES.items() if k in combined_q), "")
        search_term = industry or next(
            (label if "|" in t_val else t_val for kws, _, t_val, label in OSM_CATEGORY_RULES if any(kw in combined_q for kw in kws)),
            query,
        )
        q_str = f"{search_term} {resolved_city}".strip()
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.get(
                    "https://nominatim.openstreetmap.org/search",
                    params={"q": q_str, "format": "jsonv2", "addressdetails": 1, "extratags": 1, "limit": min(limit, 30)},
                    headers={"User-Agent": "UniversalAIAgentEngineMVP/0.1 (demo@local.dev)"},
                )
                if resp.status_code != 200:
                    return []
                items = resp.json()
        except Exception as exc:
            logger.info("Nominatim search unavailable: %s", exc)
            return []

        results: list[dict[str, Any]] = []
        seen: set[str] = set()
        for item in items:
            name = (item.get("name") or "").strip()
            if not name or name.lower() in seen:
                continue
            seen.add(name.lower())
            et = item.get("extratags") or {}
            osm_url = f"https://www.openstreetmap.org/{item.get('osm_type', 'node')}/{item.get('osm_id', '')}"
            results.append(
                {
                    "company_name": sanitize_untrusted_text(name, max_len=140),
                    "industry": industry or search_term.title(),
                    "city": resolved_city or None,
                    "address": sanitize_untrusted_text(item.get("display_name") or "", max_len=160) or None,
                    "email": et.get("email") or et.get("contact:email"),
                    "phone": et.get("phone") or et.get("contact:phone"),
                    "website": et.get("website") or et.get("contact:website") or et.get("contact:facebook") or osm_url,
                    "source": f"openstreetmap_nominatim:{osm_url}",
                }
            )
            if len(results) >= limit:
                break
        return results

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
        seen_domains: set[str] = set()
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

            # Skip map aggregators, directories, marketplaces, and social portals
            if _is_excluded_aggregator_url(target_url):
                continue

            domain = urlparse(target_url).netloc.lower().removeprefix("www.")
            if domain in seen_domains:
                continue
            seen_domains.add(domain)

            combined = f"{raw_title} {raw_snippet}"
            email_val = _clean_email(combined)
            phone_match = PHONE_RE.search(combined)
            phone_val = _clean_phone(phone_match.group(0)) if phone_match else None
            src_label = "duckduckgo_html"

            # Parse landing page + /contacts page to extract real contacts & og:site_name
            site_name: str | None = None
            page_email, page_phone, site_name = await self._enrich_from_website(
                target_url, timeout=min(4.5, timeout)
            )
            if page_email and not email_val:
                email_val = page_email
                src_label = "duckduckgo_html+site_parser"
            if page_phone and not phone_val:
                phone_val = page_phone
                src_label = "duckduckgo_html+site_parser"

            clean_name = _resolve_web_company_name(raw_title, site_name, domain)
            results.append(
                {
                    "company_name": clean_name,
                    "industry": industry or "Discovered via Web",
                    "city": city,
                    "email": email_val,
                    "phone": phone_val,
                    "website": target_url,
                    "source": src_label,
                    "snippet": raw_snippet,
                }
            )
            if len(results) >= limit:
                break
        return results

    async def _enrich_from_website(
        self, url: str, timeout: float = 4.5
    ) -> tuple[str | None, str | None, str | None]:
        headers = {"User-Agent": "Mozilla/5.0 (compatible; AgentEngineMVP/0.1)"}
        try:
            async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
                resp = await client.get(url, headers=headers)
                if resp.status_code != 200 or "text/html" not in resp.headers.get("content-type", ""):
                    return None, None, None
                site_name = _extract_site_name_from_html(resp.text, str(resp.url))
                email_val, phone_val, contact_url = _extract_contacts_from_html(resp.text, str(resp.url))

                # Follow discovered contact link (or /contacts fallback) if email or phone still missing
                if not email_val or not phone_val:
                    parsed = urlparse(str(resp.url))
                    origin = f"{parsed.scheme}://{parsed.netloc}"
                    candidates = [contact_url] if contact_url else [f"{origin}/contacts", f"{origin}/contact"]
                    for c_url in candidates:
                        if not c_url or c_url.rstrip("/") == str(resp.url).rstrip("/"):
                            continue
                        try:
                            c_resp = await client.get(c_url, headers=headers)
                            if c_resp.status_code == 200 and "text/html" in c_resp.headers.get("content-type", ""):
                                c_email, c_phone, _ = _extract_contacts_from_html(c_resp.text, str(c_resp.url))
                                email_val = email_val or c_email
                                phone_val = phone_val or c_phone
                                if email_val and phone_val:
                                    break
                        except Exception:
                            continue
                return email_val, phone_val, site_name
        except Exception:
            return None, None, None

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

    @staticmethod
    def _matches_industry(entry: dict[str, Any], *, query: str, industry: str | None) -> int:
        """Return a positive score only when the entry genuinely matches the requested industry/domain."""
        entry_industry_lower = entry["industry"].lower()
        industry_kws: list[str] = entry["industry_keywords"]

        if industry and industry.strip():
            req = industry.strip().lower()
            if req in entry_industry_lower or entry_industry_lower in req:
                return 3
            kw_hits = sum(
                1
                for kw in industry_kws
                if kw in req or (len(req) >= 4 and req in kw)
            )
            return kw_hits + 1 if kw_hits > 0 else 0

        q_lower = (query or "").lower()
        kw_hits = sum(1 for kw in industry_kws if kw in q_lower)
        if kw_hits > 0:
            return kw_hits
        industry_words = re.findall(r"[a-zA-Z]{4,}", entry_industry_lower)
        return sum(1 for w in industry_words if w in q_lower)

    @staticmethod
    def _matches_city(entry: dict[str, Any], *, query: str, city: str | None) -> bool:
        """If a city is requested (explicitly or mentioned in query), require the entry's city to match."""
        entry_city_lower = entry["city"].lower()
        city_kws: list[str] = entry["city_keywords"]

        if city and city.strip():
            req_city = city.strip().lower()
            return (
                req_city == entry_city_lower
                or any(kw in req_city or (len(req_city) >= 4 and req_city in kw) for kw in city_kws)
            )

        q_lower = (query or "").lower()
        mentioned_cities: set[str] = set()
        for key, (cname, _) in CITY_BBOXES.items():
            if key in q_lower:
                mentioned_cities.add(cname.lower())
        for item in FALLBACK_DIRECTORY:
            if any(ck in q_lower for ck in item["city_keywords"]):
                mentioned_cities.add(item["city"].lower())

        if mentioned_cities:
            return entry_city_lower in mentioned_cities
        return True

    def _fallback_discover(
        self,
        *,
        query: str,
        city: str | None,
        industry: str | None,
        limit: int,
    ) -> list[dict[str, Any]]:
        """Return only fallback entries that genuinely match BOTH industry and city; never overwrite real metadata."""
        scored: list[tuple[int, dict[str, Any]]] = []
        for entry in FALLBACK_DIRECTORY:
            industry_score = self._matches_industry(entry, query=query, industry=industry)
            if industry_score <= 0:
                continue
            if not self._matches_city(entry, query=query, city=city):
                continue
            scored.append((industry_score, entry))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        selected = [e for _, e in scored[:limit]]

        return [
            {
                "company_name": e["company_name"],
                "industry": e["industry"],
                "city": e["city"],
                "email": e["email"],
                "phone": e["phone"],
                "website": e["website"],
                "source": e["source"],
            }
            for e in selected
        ]
