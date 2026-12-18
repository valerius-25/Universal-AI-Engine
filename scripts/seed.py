"""Idempotent seed script creating 2 tenants, users, routing configs, CRM records, sales history, and RAG docs.

Run with:
    python -m scripts.seed
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.db.models import (
    CRMTask,
    Customer,
    Deal,
    Lead,
    Message,
    ModelRoutingConfig,
    SalesHistory,
    Tenant,
    User,
)
from app.db.session import enable_db_rls_bypass, get_db_manager, reset_db_tenant_context
from app.rag.service import get_rag_service


async def seed_database(session: AsyncSession, settings=None) -> dict[str, dict[str, str]]:
    """Seed two isolated tenants with realistic B2B data. Safe to run repeatedly."""
    await enable_db_rls_bypass(session)
    existing = (
        await session.execute(select(Tenant).where(Tenant.slug == "acme-dental"))
    ).scalar_one_or_none()
    if existing is not None:
        users = (await session.execute(select(User))).scalars().all()
        tenants = (await session.execute(select(Tenant))).scalars().all()
        return {
            "tenants": {t.slug: t.id for t in tenants},
            "api_keys": {u.email: u.api_key for u in users},
        }

    now = datetime.now(timezone.utc)
    rag = get_rag_service()

    # ------------------------------------------------------------------
    # Tenant 1: Acme Dental Supply (MedTech / Dentistry B2B in Armenia)
    # ------------------------------------------------------------------
    t_acme = Tenant(
        name="Acme Dental Supply",
        slug="acme-dental",
        settings_json={"currency": "USD", "region": "Caucasus"},
    )
    t_nordic = Tenant(
        name="Nordic Cloud SaaS",
        slug="nordic-saas",
        settings_json={"currency": "EUR", "region": "Nordics"},
    )
    session.add_all([t_acme, t_nordic])
    await session.flush()

    u_acme_admin = User(
        tenant_id=t_acme.id,
        email="admin@acme-dental.local",
        full_name="Aram Petrosyan",
        role="admin",
        api_key="acme-admin-key",
    )
    u_acme_manager = User(
        tenant_id=t_acme.id,
        email="manager@acme-dental.local",
        full_name="Ani Sargsyan",
        role="manager",
        api_key="acme-manager-key",
    )
    u_acme_viewer = User(
        tenant_id=t_acme.id,
        email="viewer@acme-dental.local",
        full_name="David Grigoryan",
        role="viewer",
        api_key="acme-viewer-key",
    )
    u_nordic_admin = User(
        tenant_id=t_nordic.id,
        email="admin@nordic-saas.local",
        full_name="Erik Lindqvist",
        role="admin",
        api_key="nordic-admin-key",
    )
    session.add_all([u_acme_admin, u_acme_manager, u_acme_viewer, u_nordic_admin])
    await session.flush()

    # Default config-driven model routing rows per tenant: Cloud-First -> Backups -> Local Ollama last resort
    settings = settings or get_settings()
    for tid in (t_acme.id, t_nordic.id):
        session.add(
            ModelRoutingConfig(
                tenant_id=tid,
                agent_name="default",
                task_type=None,
                primary_provider=settings.cloud_llm_provider_name,
                primary_model=settings.cloud_llm_default_model,
                fallback_provider="ollama",
                fallback_model=settings.ollama_default_model,
                temperature=0.2,
                max_tokens=1200,
                timeout_seconds=30.0,
                max_retries=1,
            )
        )

    # --- Acme Dental CRM Data ---
    c1 = Customer(
        tenant_id=t_acme.id,
        name="Yerevan Prime Dental",
        industry="Dentistry",
        email="procurement@yerevanprimedental.am",
        phone="+374 10 550-112",
        website="https://yerevanprimedental.am",
        country="Armenia",
        city="Yerevan",
    )
    c2 = Customer(
        tenant_id=t_acme.id,
        name="Dilijan Family Clinic",
        industry="Dentistry",
        email="clinic@dilijanfamily.am",
        phone="+374 268 23-410",
        country="Armenia",
        city="Dilijan",
    )
    session.add_all([c1, c2])
    await session.flush()

    l1 = Lead(
        tenant_id=t_acme.id,
        company_name="Avan Modern Dentistry",
        contact_name="Lilit Hakobyan",
        industry="Dentistry",
        email="lilit@avandentistry.am",
        phone="+374 93 112-233",
        website="https://avandentistry.am",
        city="Yerevan",
        source="inbound_web",
        status="qualified",
        score=82,
        notes="Interested in 3D intraoral scanners and monthly consumable supply.",
    )
    l2 = Lead(
        tenant_id=t_acme.id,
        company_name="Gyumri Smile Center",
        contact_name="Tigran Melkonyan",
        industry="Dentistry",
        email="info@gyumrismile.am",
        city="Gyumri",
        source="referral",
        status="new",
        score=58,
    )
    session.add_all([l1, l2])
    await session.flush()

    d1 = Deal(
        tenant_id=t_acme.id,
        customer_id=c1.id,
        title="Annual Implant & Scanner Supply 2026",
        stage="won",
        amount=42000.0,
        currency="USD",
        probability=100,
        owner_user_id=u_acme_manager.id,
    )
    d2 = Deal(
        tenant_id=t_acme.id,
        lead_id=l1.id,
        title="Avan Modern Dentistry — 3D Scanner Rollout",
        stage="negotiation",
        amount=18500.0,
        currency="USD",
        probability=30,  # Stalled deal signal for analytics
        owner_user_id=u_acme_manager.id,
        notes="Waiting on CFO financing review for 3 weeks.",
    )
    d3 = Deal(
        tenant_id=t_acme.id,
        customer_id=c2.id,
        title="Dilijan Sterilization Autoclave Upgrade",
        stage="lost",
        amount=9200.0,
        currency="USD",
        probability=0,
        owner_user_id=u_acme_manager.id,
    )
    session.add_all([d1, d2, d3])
    await session.flush()

    session.add(
        CRMTask(
            tenant_id=t_acme.id,
            deal_id=d2.id,
            title="Send financing options to Avan Modern Dentistry",
            description="Prepare 12-month installment schedule.",
            priority="high",
            status="open",
        )
    )
    session.add(
        Message(
            tenant_id=t_acme.id,
            customer_id=c1.id,
            channel="ticket",
            direction="inbound",
            sender="procurement@yerevanprimedental.am",
            subject="Autoclave calibration error E-42 and SLA replacement",
            body="Our clinic autoclave shows error E-42 during cycle sterilization. What is the troubleshooting procedure and warranty SLA?",
            sentiment="negative",
        )
    )

    sales_rows_acme = [
        SalesHistory(
            tenant_id=t_acme.id,
            customer_id=c1.id,
            deal_id=d1.id,
            product_name="ProScan 3D Intraoral Scanner",
            category="Equipment",
            quantity=2,
            unit_price=12500.0,
            total_amount=25000.0,
            sale_date=now - timedelta(days=75),
            region="Yerevan",
        ),
        SalesHistory(
            tenant_id=t_acme.id,
            customer_id=c1.id,
            product_name="Titanium Implant Kit (50 pcs)",
            category="Consumables",
            quantity=10,
            unit_price=850.0,
            total_amount=8500.0,
            sale_date=now - timedelta(days=45),
            region="Yerevan",
        ),
        SalesHistory(
            tenant_id=t_acme.id,
            customer_id=c2.id,
            product_name="Titanium Implant Kit (50 pcs)",
            category="Consumables",
            quantity=4,
            unit_price=850.0,
            total_amount=3400.0,
            sale_date=now - timedelta(days=18),
            region="Tavush",
        ),
    ]
    session.add_all(sales_rows_acme)

    # --- Acme Dental RAG Knowledge Base ---
    await rag.ingest_document(
        session,
        tenant_id=t_acme.id,
        title="Autoclave Troubleshooting & Error Codes (E-40 to E-50)",
        source="kb://acme-dental/autoclave-manual.md",
        doc_type="markdown",
        content=(
            "Error E-42 indicates pressure sensor drift during the sterilization vacuum phase. "
            "Step 1: Power cycle the autoclave and inspect the door silicone gasket for debris. "
            "Step 2: Run calibration diagnostic mode (#CAL-02) using distilled water only. "
            "Step 3: If Error E-42 persists after two calibration runs, immediately open a Priority-1 "
            "warranty replacement ticket. Under Acme Dental Gold SLA, replacement loaner units "
            "are dispatched within 24 business hours in Yerevan and 48 hours across Armenia."
        ),
    )
    await rag.ingest_document(
        session,
        tenant_id=t_acme.id,
        title="Acme Dental B2B Pricing & Installment Policy",
        source="kb://acme-dental/pricing-policy.md",
        doc_type="markdown",
        content=(
            "Clinics purchasing equipment above $10,000 qualify for 12-month 0% installment plans "
            "with a 20% upfront deposit. Consumables subscriptions receive a 12% volume discount "
            "for quarterly auto-replenishment orders."
        ),
    )

    # ------------------------------------------------------------------
    # Tenant 2: Nordic Cloud SaaS (completely isolated dataset)
    # ------------------------------------------------------------------
    c_n1 = Customer(
        tenant_id=t_nordic.id,
        name="Fjord Energy Analytics",
        industry="Energy",
        email="ops@fjordenergy.no",
        country="Norway",
        city="Oslo",
    )
    session.add(c_n1)
    await session.flush()

    l_n1 = Lead(
        tenant_id=t_nordic.id,
        company_name="Helsinki Maritime Systems",
        contact_name="Mika Korhonen",
        industry="Maritime Tech",
        email="mika@helsinkimaritime.fi",
        phone="+358 9 4245 1000",
        website="https://helsinkimaritime.fi",
        city="Helsinki",
        source="conference",
        status="qualified",
        score=88,
    )
    session.add(l_n1)
    await session.flush()

    session.add(
        Deal(
            tenant_id=t_nordic.id,
            customer_id=c_n1.id,
            title="Nordic Telemetry Enterprise License",
            stage="won",
            amount=64000.0,
            currency="EUR",
            probability=100,
            owner_user_id=u_nordic_admin.id,
        )
    )
    session.add(
        SalesHistory(
            tenant_id=t_nordic.id,
            customer_id=c_n1.id,
            product_name="Nordic Telemetry Platform Annual",
            category="SaaS Subscription",
            quantity=1,
            unit_price=64000.0,
            total_amount=64000.0,
            currency="EUR",
            sale_date=now - timedelta(days=30),
            region="Norway",
        )
    )

    await rag.ingest_document(
        session,
        tenant_id=t_nordic.id,
        title="Nordic Cloud Webhook Rate Limits & Retry Policy",
        source="kb://nordic-saas/webhooks-sla.md",
        doc_type="markdown",
        content=(
            "Nordic Cloud SaaS webhook endpoints enforce a rate limit of 300 requests per minute per workspace. "
            "Failed webhook deliveries returning HTTP 429 or 5xx are retried with exponential backoff up to 6 times "
            "over 4 hours. Secret tenant token rotation is performed in Workspace Settings -> Security -> Signing Keys."
        ),
    )

    await session.commit()
    await reset_db_tenant_context(session)
    return {
        "tenants": {t_acme.slug: t_acme.id, t_nordic.slug: t_nordic.id},
        "api_keys": {
            u_acme_admin.email: u_acme_admin.api_key,
            u_acme_manager.email: u_acme_manager.api_key,
            u_acme_viewer.email: u_acme_viewer.api_key,
            u_nordic_admin.email: u_nordic_admin.api_key,
        },
    }


async def _main() -> None:
    db_manager = get_db_manager()
    await db_manager.init_db()
    async with db_manager.session_factory() as session:
        summary = await seed_database(session)
    print("Seed complete:", summary)
    await db_manager.dispose()


if __name__ == "__main__":
    asyncio.run(_main())
