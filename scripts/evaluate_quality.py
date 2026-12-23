"""Reproducible quality evaluation benchmark for Universal AI Agent Engine.

Measures:
1. Lead Scoring quality on 45 labeled B2B leads (HY / RU / EN):
   Baseline (contact-only) vs Upgraded (relevance + contactability + geo + intent)
   -> Accuracy, Precision, Recall, F1, False Positive Rate, Mean Score Separation.
2. Customer Search fallback filter precision across 12 valid & adversarial queries.
3. Cross-language RAG retrieval quality across 15 HY / RU / EN queries:
   -> Top-1 Accuracy, Top-3 Hit Rate, MRR (Mean Reciprocal Rank).

Run:
    .venv/bin/python -m scripts.evaluate_quality
"""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path
from typing import Any

from app.agents.customer_search import CustomerSearchAgent
from app.agents.sales import score_lead_dict
from app.db.models import Tenant
from app.db.session import DatabaseManager
from app.rag.service import RAGService

# ---------------------------------------------------------------------------
# 1. 45 Labeled B2B Leads Dataset (HY / RU / EN)
# ---------------------------------------------------------------------------

ELECTRICAL_CTX = {
    "target_industry": "Electrical & Hardware",
    "target_city": "Armenia",
    "offer_text": "Оптовые поставки электротоваров: розетки, выключатели, автоматы, УЗО, электромонтажные инструменты в Армении",
}

DENTAL_CTX = {
    "target_industry": "Dentistry",
    "target_city": "Yerevan",
    "offer_text": "Ատամնաբուժական սարքավորումների և 3D սկաներների մատակարարում Երևանի կլինիկաներին",
}

SAAS_CTX = {
    "target_industry": "B2B SaaS / Logistics",
    "target_city": "Stockholm",
    "offer_text": "Enterprise telemetry & logistics SaaS automation platform",
}

LABELED_LEADS: list[dict[str, Any]] = [
    # --- A. 15 Positive (Qualified) Electrical & Hardware B2B Leads in Armenia ---
    {"ctx": ELECTRICAL_CTX, "expected": True, "lead": {"company_name": "Իդեալ Համակարգ (Ideal System)", "industry": "Electrical & Hardware", "city": "Yerevan", "email": "sales@idealsystem.am", "phone": "+374 11 555525", "website": "https://idealsystem.am", "notes": "Сеть строй- и электротоваров, оптовые закупки"}},
    {"ctx": ELECTRICAL_CTX, "expected": True, "lead": {"company_name": "Total Tools Armenia", "industry": "Electrical & Hardware", "city": "Yerevan", "email": "b2b@totaltools.am", "phone": "+374 33 221400", "website": "https://totaltools.am", "notes": "Электромонтажные инструменты и комплектующие"}},
    {"ctx": ELECTRICAL_CTX, "expected": True, "lead": {"company_name": "ԵՎՐՕՇԻՆԱՆՅՈՒԹ", "industry": "Hardware / DIY", "city": "Yerevan", "email": "info@euroshin.am", "phone": "+374 10 442100", "website": "https://euroshin.am", "notes": "Շինանյութ և էլեկտրական պարագաներ մեծածախ"}},
    {"ctx": ELECTRICAL_CTX, "expected": True, "lead": {"company_name": "Domus Hypermarket", "industry": "Electrical & Lighting", "city": "Yerevan", "email": "procurement@domus.am", "phone": "+374 10 600000", "website": "https://domus.am", "notes": "Крупная сеть освещения и стройматериалов"}},
    {"ctx": ELECTRICAL_CTX, "expected": True, "lead": {"company_name": "Shen Holding Electrical", "industry": "Construction & Hardware", "city": "Abovyan", "email": "orders@shen.am", "phone": "+374 10 554433", "website": "https://shen.am", "notes": "Закупки кабеля, автоматов, УЗО для стройобъектов"}},
    {"ctx": ELECTRICAL_CTX, "expected": True, "lead": {"company_name": "Gyumri ElectroMontage LLC", "industry": "Electrical Contracting", "city": "Gyumri", "email": "dir@gyumrielectro.am", "phone": "+374 312 45100", "website": "https://gyumrielectro.am", "notes": "Электромонтажные работы и тендеры"}},
    {"ctx": ELECTRICAL_CTX, "expected": True, "lead": {"company_name": "Vanadzor StroySnab", "industry": "Hardware & Tools", "city": "Vanadzor", "email": "supply@vanadzorstroy.am", "phone": "+374 322 21100", "website": "https://vanadzorstroy.am", "notes": "Оптовый склад розеток и выключателей"}},
    {"ctx": ELECTRICAL_CTX, "expected": True, "lead": {"company_name": "Ararat Lighting & Cable", "industry": "Lighting & Electrical", "city": "Yerevan", "email": "buy@araratlight.am", "phone": "+374 10 581212", "website": "https://araratlight.am", "estimated_amount": 4500}},
    {"ctx": ELECTRICAL_CTX, "expected": True, "lead": {"company_name": "Կապան Շինանյութ ՍՊԸ", "industry": "Hardware", "city": "Kapan", "email": "kapan@shinanyut.am", "phone": "+374 285 52211", "website": "https://kapanshin.am", "notes": "Մեծածախ շինանյութ"}},
    {"ctx": ELECTRICAL_CTX, "expected": True, "lead": {"company_name": "ArmBuild Contractors Group", "industry": "Construction", "city": "Yerevan", "email": "tenders@armbuild.am", "phone": "+374 11 223344", "website": "https://armbuild.am", "estimated_amount": 12000}},
    {"ctx": ELECTRICAL_CTX, "expected": True, "lead": {"company_name": "ԷլեկտրոՇուկա Երևան", "industry": "Electrical Store", "city": "Երևան", "email": "sales@electroshuka.am", "phone": "+374 91 554422", "website": "https://electroshuka.am"}},
    {"ctx": ELECTRICAL_CTX, "expected": True, "lead": {"company_name": "Dilijan Build & Hardware", "industry": "DIY & Hardware", "city": "Dilijan", "email": "info@dilijanbuild.am", "phone": "+374 268 23456", "website": "https://dilijanbuild.am", "notes": "Магазин электротоваров и инструмента"}},
    {"ctx": ELECTRICAL_CTX, "expected": True, "lead": {"company_name": "Nor Electro Systems LLC", "industry": "Electrical Engineering", "city": "Armenia", "email": "eng@norelectro.am", "phone": "+374 10 701122", "website": "https://norelectro.am", "estimated_amount": 8000}},
    {"ctx": ELECTRICAL_CTX, "expected": True, "lead": {"company_name": "Yerevan Volt Wholesale", "industry": "Electrical Distribution", "city": "Yerevan", "email": "wholesale@yerevanvolt.am", "phone": "+374 99 112233", "website": "https://yerevanvolt.am"}},
    {"ctx": ELECTRICAL_CTX, "expected": True, "lead": {"company_name": "Sevan Electrical Tools", "industry": "Hardware & Electrical", "city": "Armenia", "email": "contact@sevanelectro.am", "phone": "+374 94 334455", "website": "https://sevanelectro.am", "notes": "B2B поставки автоматов и УЗО"}},

    # --- B. 10 Positive (Qualified) Dental & SaaS B2B Leads ---
    {"ctx": DENTAL_CTX, "expected": True, "lead": {"company_name": "Ararat Smile Dental Clinic", "industry": "Dentistry", "city": "Yerevan", "email": "info@araratsmile.am", "phone": "+374 10 521-400", "website": "https://araratsmile.am"}},
    {"ctx": DENTAL_CTX, "expected": True, "lead": {"company_name": "Kentron Dental Studio", "industry": "Dentistry", "city": "Yerevan", "email": "reception@kentrondental.am", "phone": "+374 11 445-210", "website": "https://kentrondental.am"}},
    {"ctx": DENTAL_CTX, "expected": True, "lead": {"company_name": "Avan Modern Dentistry", "industry": "Dentistry", "city": "Երևան", "email": "clinic@avandental.am", "phone": "+374 10 551-200", "website": "https://avandental.am", "estimated_amount": 18500}},
    {"ctx": DENTAL_CTX, "expected": True, "lead": {"company_name": "Cascade Implant & Ortho Center", "industry": "Dentistry", "city": "Yerevan", "email": "hello@cascadeortho.am", "phone": "+374 91 334-890", "website": "https://cascadeortho.am"}},
    {"ctx": DENTAL_CTX, "expected": True, "lead": {"company_name": "Երևան Ստոմատոլոգիական Կենտրոն", "industry": "Medical Clinic / Dentistry", "city": "Ереван", "email": "admin@yerevandent.am", "phone": "+374 10 223344", "website": "https://yerevandent.am"}},
    {"ctx": DENTAL_CTX, "expected": True, "lead": {"company_name": "Nor Nork Implant Clinic", "industry": "Dentistry", "city": "Yerevan", "email": "dr@nornorkimplant.am", "phone": "+374 10 662211", "website": "https://nornorkimplant.am", "estimated_amount": 9500}},
    {"ctx": SAAS_CTX, "expected": True, "lead": {"company_name": "Nordic Cloud Logistics AB", "industry": "Logistics & Supply Chain", "city": "Stockholm", "email": "sales@nordiccloudlogistics.se", "phone": "+46 8 501 223 10", "website": "https://nordiccloudlogistics.se"}},
    {"ctx": SAAS_CTX, "expected": True, "lead": {"company_name": "Svea Telemetry Systems", "industry": "SaaS / Telemetry", "city": "Stockholm", "email": "cto@sveatelemetry.se", "phone": "+46 8 770 1122", "website": "https://sveatelemetry.se", "estimated_amount": 24000}},
    {"ctx": SAAS_CTX, "expected": True, "lead": {"company_name": "Krona FinOps Cloud", "industry": "SaaS / FinTech", "city": "Stockholm", "email": "team@kronafinops.se", "phone": "+46 8 441 9900", "website": "https://kronafinops.se"}},
    {"ctx": SAAS_CTX, "expected": True, "lead": {"company_name": "Vasa Enterprise ERP", "industry": "Software / ERP", "city": "Stockholm", "email": "partners@vasaerp.se", "phone": "+46 8 331 5566", "website": "https://vasaerp.se"}},

    # --- C. 20 Negative (Non-Qualified) Leads: Wrong Industry w/ Full Contacts, Wrong City, or Uncontactable ---
    # Tricky false positives for naive contact-only scorer: 100% complete contacts, WRONG industry!
    {"ctx": ELECTRICAL_CTX, "expected": False, "lead": {"company_name": "Ararat Smile Dental Clinic", "industry": "Dentistry", "city": "Yerevan", "email": "info@araratsmile.am", "phone": "+374 10 521-400", "website": "https://araratsmile.am"}},
    {"ctx": ELECTRICAL_CTX, "expected": False, "lead": {"company_name": "Kentron Beauty & Spa Salon", "industry": "Beauty Salon", "city": "Yerevan", "email": "hello@kentronbeauty.am", "phone": "+374 10 501122", "website": "https://kentronbeauty.am"}},
    {"ctx": ELECTRICAL_CTX, "expected": False, "lead": {"company_name": "Lavash Traditional Restaurant", "industry": "Restaurant", "city": "Yerevan", "email": "booking@lavash.am", "phone": "+374 10 608800", "website": "https://lavash.am"}},
    {"ctx": ELECTRICAL_CTX, "expected": False, "lead": {"company_name": "Cascade Specialty Coffee", "industry": "Cafe", "city": "Yerevan", "email": "hi@cascadecoffee.am", "phone": "+374 91 223344", "website": "https://cascadecoffee.am"}},
    {"ctx": ELECTRICAL_CTX, "expected": False, "lead": {"company_name": "Yerevan Grand Boutique Hotel", "industry": "Hospitality", "city": "Yerevan", "email": "desk@grandhotel.am", "phone": "+374 10 591600", "website": "https://grandhotel.am"}},
    {"ctx": ELECTRICAL_CTX, "expected": False, "lead": {"company_name": "Nordic Cloud Logistics AB", "industry": "SaaS / Logistics", "city": "Stockholm", "email": "sales@nordiccloudlogistics.se", "phone": "+46 8 501 223 10", "website": "https://nordiccloudlogistics.se"}},
    {"ctx": ELECTRICAL_CTX, "expected": False, "lead": {"company_name": "Alpha Pharm Drugstore", "industry": "Pharmacy", "city": "Yerevan", "email": "info@alphapharm.am", "phone": "+374 60 700500", "website": "https://alphapharm.am"}},
    {"ctx": ELECTRICAL_CTX, "expected": False, "lead": {"company_name": "FitLife Gym Yerevan", "industry": "Fitness", "city": "Yerevan", "email": "club@fitlife.am", "phone": "+374 11 889900", "website": "https://fitlife.am"}},
    {"ctx": DENTAL_CTX, "expected": False, "lead": {"company_name": "Total Tools Armenia", "industry": "Electrical & Hardware", "city": "Yerevan", "email": "b2b@totaltools.am", "phone": "+374 33 221400", "website": "https://totaltools.am"}},
    {"ctx": DENTAL_CTX, "expected": False, "lead": {"company_name": "Domus Lighting Store", "industry": "Lighting & Hardware", "city": "Yerevan", "email": "info@domus.am", "phone": "+374 10 600000", "website": "https://domus.am"}},
    {"ctx": DENTAL_CTX, "expected": False, "lead": {"company_name": "Glamour Barbershop", "industry": "Beauty Salon", "city": "Yerevan", "email": "cut@glamour.am", "phone": "+374 99 445566", "website": "https://glamour.am"}},
    {"ctx": SAAS_CTX, "expected": False, "lead": {"company_name": "Stockholm Bakery & Cafe", "industry": "Bakery / Cafe", "city": "Stockholm", "email": "hello@sthlmbakery.se", "phone": "+46 8 112 3344", "website": "https://sthlmbakery.se"}},
    # Right industry, WRONG country/city (no contacts or mismatched geo)
    {"ctx": ELECTRICAL_CTX, "expected": False, "lead": {"company_name": "Berlin Elektro Handel GmbH", "industry": "Electrical & Hardware", "city": "Berlin", "email": None, "phone": None, "website": "https://berlinelektro.de"}},
    {"ctx": DENTAL_CTX, "expected": False, "lead": {"company_name": "Tbilisi Smile Dental", "industry": "Dentistry", "city": "Tbilisi", "email": None, "phone": "+995 32 2221100", "website": "https://www.openstreetmap.org/node/12345"}},
    # Right industry & city, but NO usable contacts (map pin only, no phone/email/site)
    {"ctx": ELECTRICAL_CTX, "expected": False, "lead": {"company_name": "Хозтовары без контактов", "industry": "Hardware", "city": "Yerevan", "email": None, "phone": None, "website": "https://www.openstreetmap.org/node/991122"}},
    {"ctx": ELECTRICAL_CTX, "expected": False, "lead": {"company_name": "110 էլ. կայան", "industry": None, "city": "Yerevan", "email": None, "phone": None, "website": "https://www.openstreetmap.org/node/778899"}},
    {"ctx": ELECTRICAL_CTX, "expected": False, "lead": {"company_name": "Unknown Shop #42", "industry": "Hardware", "city": "Gyumri", "email": None, "phone": None, "website": None}},
    {"ctx": DENTAL_CTX, "expected": False, "lead": {"company_name": "Unnamed Dental Pin", "industry": "Dentistry", "city": "Yerevan", "email": None, "phone": None, "website": "https://www.openstreetmap.org/node/554433"}},
    {"ctx": SAAS_CTX, "expected": False, "lead": {"company_name": "Random Uncontactable Startup", "industry": "Software", "city": "Tallinn", "email": None, "phone": None, "website": None}},
    {"ctx": ELECTRICAL_CTX, "expected": False, "lead": {"company_name": "Yerevan Flower Boutique", "industry": "Retail / Flowers", "city": "Yerevan", "email": "info@flowers.am", "phone": "+374 91 001122", "website": "https://flowers.am"}},
]


def _compute_classification_metrics(
    predictions: list[tuple[bool, bool, int]],
) -> dict[str, Any]:
    tp = sum(1 for exp, pred, _ in predictions if exp and pred)
    tn = sum(1 for exp, pred, _ in predictions if not exp and not pred)
    fp = sum(1 for exp, pred, _ in predictions if not exp and pred)
    fn = sum(1 for exp, pred, _ in predictions if exp and not pred)
    total = len(predictions)
    acc = (tp + tn) / total if total else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    pos_scores = [sc for exp, _, sc in predictions if exp]
    neg_scores = [sc for exp, _, sc in predictions if not exp]
    avg_pos = sum(pos_scores) / len(pos_scores) if pos_scores else 0.0
    avg_neg = sum(neg_scores) / len(neg_scores) if neg_scores else 0.0
    return {
        "total": total,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": round(acc * 100, 1),
        "precision": round(prec * 100, 1),
        "recall": round(rec * 100, 1),
        "f1": round(f1 * 100, 1),
        "fpr": round(fpr * 100, 1),
        "avg_pos_score": round(avg_pos, 1),
        "avg_neg_score": round(avg_neg, 1),
        "separation_gap": round(avg_pos - avg_neg, 1),
    }


def evaluate_scoring(threshold: int = 70) -> dict[str, Any]:
    baseline_preds: list[tuple[bool, bool, int]] = []
    upgraded_preds: list[tuple[bool, bool, int]] = []

    for row in LABELED_LEADS:
        lead = row["lead"]
        ctx = row["ctx"]
        expected = bool(row["expected"])

        b_score = score_lead_dict(lead)
        u_score = score_lead_dict(
            lead,
            target_industry=ctx["target_industry"],
            target_city=ctx["target_city"],
            offer_text=ctx["offer_text"],
        )
        baseline_preds.append((expected, b_score >= threshold, b_score))
        upgraded_preds.append((expected, u_score >= threshold, u_score))

    return {
        "threshold": threshold,
        "baseline_contact_only": _compute_classification_metrics(baseline_preds),
        "upgraded_relevance_aware": _compute_classification_metrics(upgraded_preds),
    }


def evaluate_fallback_filter() -> dict[str, Any]:
    agent = CustomerSearchAgent()
    cases = [
        # (query, city, industry, expect_non_empty)
        ("стоматологии в Ереване", "Yerevan", "Dentistry", True),
        ("ստոմատոլոգիա Երևան", None, None, True),
        ("dental clinics", "Yerevan", None, True),
        ("B2B SaaS logistics", "Stockholm", "Logistics", True),
        ("fintech cloud", "Tallinn", "SaaS", True),
        # Adversarial mismatches -> MUST return 0 items (no false positives!)
        ("строительные компании в Ереване", "Yerevan", "Construction", False),
        ("строительные компании в Ереване", "Yerevan", None, False),
        ("магазины электротоваров в Ереване", "Yerevan", "Electrical & Hardware", False),
        ("рестораны в Ереване", "Yerevan", "Restaurant", False),
        ("dental clinics", "Berlin", "Dentistry", False),
        ("стоматологии в Гюмри", None, "Dentistry", False),
        ("аптеки в Ереване", "Yerevan", "Pharmacy", False),
    ]
    passed = 0
    false_positives = 0
    metadata_preserved = True
    for query, city, industry, expect_non_empty in cases:
        res = agent._fallback_discover(query=query, city=city, industry=industry, limit=5)
        has_items = len(res) > 0
        if has_items == expect_non_empty:
            passed += 1
        if not expect_non_empty and has_items:
            false_positives += 1
        for item in res:
            if industry and industry not in ("Dentistry", "Logistics", "SaaS") and item["industry"] == industry:
                metadata_preserved = False
    return {
        "total_cases": len(cases),
        "passed": passed,
        "accuracy": round(passed / len(cases) * 100, 1),
        "false_positives": false_positives,
        "metadata_preserved": metadata_preserved,
    }


async def evaluate_rag_retrieval() -> dict[str, Any]:
    docs = [
        ("KB-01 Google Sheets Sync", "Երբ Google Sheets աղյուսակում սյունակների անվանումները փոխվում են, CRM-ում կարող են առաջանալ դատարկ լիդեր։ Ստուգեք webhook mapping-ը և վերականգնեք headers-ը։ Google Sheets columns mapping empty leads."),
        ("KB-02 Autoclave E-42 Calibration", "Autoclave error E-42 during sterilization requires pressure sensor calibration every 30 days. Gold SLA response time is 4 business hours."),
        ("KB-03 Electrical Wholesale Discounts", "Оптовые скидки на автоматы, УЗО, розетки и выключатели: от 500 000 AMD скидка 12%, от 1 500 000 AMD скидка 18%. Бесплатная доставка по Еревану за 24 часа."),
        ("KB-04 Warranty Armenia HY", "Երևանում գործող ատամնաբուժական կլինիկաների սարքավորումների երաշխիքային փոխարինումը կատարվում է 24 աշխատանքային ժամվա ընթացքում։"),
        ("KB-05 Bitrix24 CRM Integration", "Bitrix24 webhook integration syncs leads, deals, and stages every 5 minutes using OAuth2 token refresh and Idempotency-Key deduplication."),
        ("KB-06 Electrical RCD Warranty", "Гарантия на модульные автоматические выключатели и УЗО (RCD) составляет 24 месяца при соблюдении правил электромонтажа и номинальной нагрузки."),
    ]
    queries = [
        ("Что проверить, если после изменения столбцов Google Sheets в CRM появляются пустые лиды?", "KB-01 Google Sheets Sync"),
        ("Google Sheets սյունակները փոխվել են և CRM-ում դատարկ լիդեր են հայտնվում", "KB-01 Google Sheets Sync"),
        ("empty leads after changing Google Sheets headers webhook mapping", "KB-01 Google Sheets Sync"),
        ("Autoclave shows error E-42 during sterilization, what is calibration step and Gold SLA?", "KB-02 Autoclave E-42 Calibration"),
        ("Ошибка E-42 в автоклаве при стерилизации и SLA", "KB-02 Autoclave E-42 Calibration"),
        ("Какая оптовая скидка на автоматы и розетки от 500 000 AMD?", "KB-03 Electrical Wholesale Discounts"),
        ("Условия бесплатной доставки электротоваров по Еревану", "KB-03 Electrical Wholesale Discounts"),
        ("Скидка 18% на выключатели и УЗО при крупном заказе", "KB-03 Electrical Wholesale Discounts"),
        ("Քանի ժամում է կատարվում երաշխիքային փոխարինումը Երևանում?", "KB-04 Warranty Armenia HY"),
        ("Ատամնաբուժական սարքավորումների երաշխիքային փոխարինում", "KB-04 Warranty Armenia HY"),
        ("How often does Bitrix24 webhook sync deals and OAuth2 token?", "KB-05 Bitrix24 CRM Integration"),
        ("Интеграция с Bitrix24 и дедупликация через Idempotency-Key", "KB-05 Bitrix24 CRM Integration"),
        ("Какой срок гарантии на модульные автоматические выключатели и УЗО RCD?", "KB-06 Electrical RCD Warranty"),
        ("Warranty duration for modular circuit breakers RCD 24 months", "KB-06 Electrical RCD Warranty"),
        ("Правила электромонтажа и гарантия на УЗО", "KB-06 Electrical RCD Warranty"),
    ]

    with tempfile.TemporaryDirectory() as tmp:
        db_url = f"sqlite+aiosqlite:///{Path(tmp) / 'eval_rag.db'}"
        db = DatabaseManager(db_url)
        await db.init_db()
        rag = RAGService()

        async with db.session_factory() as session:
            tenant = Tenant(name="Eval Tenant", slug="eval-tenant")
            session.add(tenant)
            await session.flush()
            for title, content in docs:
                await rag.ingest_document(session, tenant_id=tenant.id, title=title, content=content, source="eval_kb")
            await session.commit()

            top1_hits = 0
            top3_hits = 0
            rr_sum = 0.0
            for q, expected_title in queries:
                hits = await rag.search_chunks(session, tenant_id=tenant.id, query=q, top_k=3)
                titles = [h.title for h in hits]
                if titles and titles[0] == expected_title:
                    top1_hits += 1
                if expected_title in titles:
                    top3_hits += 1
                    rank = titles.index(expected_title) + 1
                    rr_sum += 1.0 / rank

        await db.dispose()

    total = len(queries)
    return {
        "total_queries": total,
        "top1_accuracy": round(top1_hits / total * 100, 1),
        "top3_hit_rate": round(top3_hits / total * 100, 1),
        "mrr": round(rr_sum / total, 3),
    }


async def main() -> None:
    scoring = evaluate_scoring(threshold=70)
    fallback = evaluate_fallback_filter()
    rag = await evaluate_rag_retrieval()

    print("=== 1. LEAD SCORING QUALITY (45 labeled HY/RU/EN B2B leads, threshold >= 70) ===")
    print("Baseline (contact-only):   ", scoring["baseline_contact_only"])
    print("Upgraded (relevance-aware):", scoring["upgraded_relevance_aware"])
    print()
    print("=== 2. CUSTOMER SEARCH FALLBACK FILTER (12 valid + adversarial queries) ===")
    print(fallback)
    print()
    print("=== 3. CROSS-LANGUAGE RAG RETRIEVAL (15 HY/RU/EN queries) ===")
    print(rag)


if __name__ == "__main__":
    asyncio.run(main())
