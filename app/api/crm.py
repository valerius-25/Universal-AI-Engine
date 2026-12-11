"""Tenant-isolated CRM REST API (customers, leads, deals, crm_tasks, messages, sales_history) & Audit Logs."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, Header, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import (
    AuditLog,
    CRMTask,
    Customer,
    Deal,
    Lead,
    Message,
    SalesHistory,
)
from app.db.session import get_db_session
from app.schemas.schemas import (
    AuditLogResponse,
    CRMTaskCreate,
    CRMTaskResponse,
    CRMTaskUpdate,
    CustomerCreate,
    CustomerResponse,
    CustomerUpdate,
    DealCreate,
    DealResponse,
    DealUpdate,
    LeadCreate,
    LeadResponse,
    LeadUpdate,
    MessageCreate,
    MessageResponse,
    SalesHistoryCreate,
    SalesHistoryResponse,
)
from app.security.audit import record_audit_log
from app.security.auth import AuthContext, require_permission

router = APIRouter(tags=["CRM & Audit"])


# --- Customers ---


@router.get("/crm/customers", response_model=list[CustomerResponse])
async def list_customers(
    auth: AuthContext = Depends(require_permission("crm:read")),
    session: AsyncSession = Depends(get_db_session),
) -> list[CustomerResponse]:
    rows = (
        await session.execute(
            select(Customer)
            .where(Customer.tenant_id == auth.tenant_id)
            .order_by(Customer.created_at.desc())
        )
    ).scalars().all()
    return [CustomerResponse.model_validate(r) for r in rows]


@router.post("/crm/customers", response_model=CustomerResponse, status_code=status.HTTP_201_CREATED)
async def create_customer(
    payload: CustomerCreate,
    auth: AuthContext = Depends(require_permission("crm:write")),
    session: AsyncSession = Depends(get_db_session),
) -> CustomerResponse:
    row = Customer(tenant_id=auth.tenant_id, **payload.model_dump())
    session.add(row)
    await session.flush()
    await record_audit_log(
        session,
        tenant_id=auth.tenant_id,
        user_id=auth.user_id,
        action="crm.customer.create",
        resource_type="customer",
        resource_id=row.id,
        details={"name": row.name},
        ip_address=auth.ip_address,
    )
    await session.commit()
    await session.refresh(row)
    return CustomerResponse.model_validate(row)


@router.get("/crm/customers/{customer_id}", response_model=CustomerResponse)
async def get_customer(
    customer_id: str,
    auth: AuthContext = Depends(require_permission("crm:read")),
    session: AsyncSession = Depends(get_db_session),
) -> CustomerResponse:
    row = (
        await session.execute(
            select(Customer).where(Customer.id == customer_id, Customer.tenant_id == auth.tenant_id)
        )
    ).scalar_one_or_none()
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Customer not found.")
    return CustomerResponse.model_validate(row)


@router.patch("/crm/customers/{customer_id}", response_model=CustomerResponse)
async def update_customer(
    customer_id: str,
    payload: CustomerUpdate,
    auth: AuthContext = Depends(require_permission("crm:write")),
    session: AsyncSession = Depends(get_db_session),
) -> CustomerResponse:
    row = (
        await session.execute(
            select(Customer).where(Customer.id == customer_id, Customer.tenant_id == auth.tenant_id)
        )
    ).scalar_one_or_none()
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Customer not found.")
    updates = payload.model_dump(exclude_unset=True)
    for k, v in updates.items():
        setattr(row, k, v)
    await record_audit_log(
        session,
        tenant_id=auth.tenant_id,
        user_id=auth.user_id,
        action="crm.customer.update",
        resource_type="customer",
        resource_id=row.id,
        details=updates,
        ip_address=auth.ip_address,
    )
    await session.commit()
    await session.refresh(row)
    return CustomerResponse.model_validate(row)


@router.delete("/crm/customers/{customer_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_customer(
    customer_id: str,
    auth: AuthContext = Depends(require_permission("crm:delete")),
    session: AsyncSession = Depends(get_db_session),
) -> None:
    row = (
        await session.execute(
            select(Customer).where(Customer.id == customer_id, Customer.tenant_id == auth.tenant_id)
        )
    ).scalar_one_or_none()
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Customer not found.")
    await session.delete(row)
    await record_audit_log(
        session,
        tenant_id=auth.tenant_id,
        user_id=auth.user_id,
        action="crm.customer.delete",
        resource_type="customer",
        resource_id=customer_id,
        ip_address=auth.ip_address,
    )
    await session.commit()


# --- Leads (with Idempotency-Key support) ---


@router.get("/crm/leads", response_model=list[LeadResponse])
async def list_leads(
    status_filter: str | None = Query(default=None, alias="status"),
    auth: AuthContext = Depends(require_permission("crm:read")),
    session: AsyncSession = Depends(get_db_session),
) -> list[LeadResponse]:
    stmt = (
        select(Lead)
        .where(Lead.tenant_id == auth.tenant_id)
        .order_by(Lead.score.desc(), Lead.created_at.desc())
    )
    if status_filter:
        stmt = stmt.where(Lead.status == status_filter)
    rows = (await session.execute(stmt)).scalars().all()
    return [LeadResponse.model_validate(r) for r in rows]


@router.post("/crm/leads", response_model=LeadResponse, status_code=status.HTTP_201_CREATED)
async def create_lead(
    payload: LeadCreate,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    auth: AuthContext = Depends(require_permission("crm:write")),
    session: AsyncSession = Depends(get_db_session),
) -> LeadResponse:
    if idempotency_key:
        existing = (
            await session.execute(
                select(Lead).where(
                    Lead.tenant_id == auth.tenant_id,
                    Lead.idempotency_key == idempotency_key,
                )
            )
        ).scalar_one_or_none()
        if existing is not None:
            return LeadResponse.model_validate(existing)

    row = Lead(
        tenant_id=auth.tenant_id,
        idempotency_key=idempotency_key,
        **payload.model_dump(),
    )
    session.add(row)
    await session.flush()
    await record_audit_log(
        session,
        tenant_id=auth.tenant_id,
        user_id=auth.user_id,
        action="crm.lead.create",
        resource_type="lead",
        resource_id=row.id,
        details={"company_name": row.company_name, "source": row.source},
        ip_address=auth.ip_address,
    )
    await session.commit()
    await session.refresh(row)
    return LeadResponse.model_validate(row)


@router.patch("/crm/leads/{lead_id}", response_model=LeadResponse)
async def update_lead(
    lead_id: str,
    payload: LeadUpdate,
    auth: AuthContext = Depends(require_permission("crm:write")),
    session: AsyncSession = Depends(get_db_session),
) -> LeadResponse:
    row = (
        await session.execute(
            select(Lead).where(Lead.id == lead_id, Lead.tenant_id == auth.tenant_id)
        )
    ).scalar_one_or_none()
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Lead not found.")
    updates = payload.model_dump(exclude_unset=True)
    for k, v in updates.items():
        setattr(row, k, v)
    await record_audit_log(
        session,
        tenant_id=auth.tenant_id,
        user_id=auth.user_id,
        action="crm.lead.update",
        resource_type="lead",
        resource_id=row.id,
        details=updates,
        ip_address=auth.ip_address,
    )
    await session.commit()
    await session.refresh(row)
    return LeadResponse.model_validate(row)


@router.get("/crm/leads/{lead_id}", response_model=LeadResponse)
async def get_lead(
    lead_id: str,
    auth: AuthContext = Depends(require_permission("crm:read")),
    session: AsyncSession = Depends(get_db_session),
) -> LeadResponse:
    row = (
        await session.execute(
            select(Lead).where(Lead.id == lead_id, Lead.tenant_id == auth.tenant_id)
        )
    ).scalar_one_or_none()
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Lead not found.")
    return LeadResponse.model_validate(row)


@router.delete("/crm/leads/{lead_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_lead(
    lead_id: str,
    auth: AuthContext = Depends(require_permission("crm:delete")),
    session: AsyncSession = Depends(get_db_session),
) -> None:
    row = (
        await session.execute(
            select(Lead).where(Lead.id == lead_id, Lead.tenant_id == auth.tenant_id)
        )
    ).scalar_one_or_none()
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Lead not found.")
    await session.delete(row)
    await record_audit_log(
        session,
        tenant_id=auth.tenant_id,
        user_id=auth.user_id,
        action="crm.lead.delete",
        resource_type="lead",
        resource_id=lead_id,
        ip_address=auth.ip_address,
    )
    await session.commit()


# --- Deals (with Idempotency-Key support) ---


@router.get("/crm/deals", response_model=list[DealResponse])
async def list_deals(
    stage: str | None = Query(default=None),
    auth: AuthContext = Depends(require_permission("crm:read")),
    session: AsyncSession = Depends(get_db_session),
) -> list[DealResponse]:
    stmt = (
        select(Deal)
        .where(Deal.tenant_id == auth.tenant_id)
        .order_by(Deal.created_at.desc())
    )
    if stage:
        stmt = stmt.where(Deal.stage == stage)
    rows = (await session.execute(stmt)).scalars().all()
    return [DealResponse.model_validate(r) for r in rows]


@router.post("/crm/deals", response_model=DealResponse, status_code=status.HTTP_201_CREATED)
async def create_deal(
    payload: DealCreate,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    auth: AuthContext = Depends(require_permission("crm:write")),
    session: AsyncSession = Depends(get_db_session),
) -> DealResponse:
    if idempotency_key:
        existing = (
            await session.execute(
                select(Deal).where(
                    Deal.tenant_id == auth.tenant_id,
                    Deal.idempotency_key == idempotency_key,
                )
            )
        ).scalar_one_or_none()
        if existing is not None:
            return DealResponse.model_validate(existing)

    row = Deal(
        tenant_id=auth.tenant_id,
        owner_user_id=auth.user_id,
        idempotency_key=idempotency_key,
        **payload.model_dump(),
    )
    session.add(row)
    await session.flush()
    await record_audit_log(
        session,
        tenant_id=auth.tenant_id,
        user_id=auth.user_id,
        action="crm.deal.create",
        resource_type="deal",
        resource_id=row.id,
        details={"title": row.title, "amount": row.amount, "stage": row.stage},
        ip_address=auth.ip_address,
    )
    await session.commit()
    await session.refresh(row)
    return DealResponse.model_validate(row)


@router.patch("/crm/deals/{deal_id}", response_model=DealResponse)
async def update_deal(
    deal_id: str,
    payload: DealUpdate,
    auth: AuthContext = Depends(require_permission("crm:write")),
    session: AsyncSession = Depends(get_db_session),
) -> DealResponse:
    row = (
        await session.execute(
            select(Deal).where(Deal.id == deal_id, Deal.tenant_id == auth.tenant_id)
        )
    ).scalar_one_or_none()
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Deal not found.")
    updates = payload.model_dump(exclude_unset=True)
    for k, v in updates.items():
        setattr(row, k, v)
    await record_audit_log(
        session,
        tenant_id=auth.tenant_id,
        user_id=auth.user_id,
        action="crm.deal.update",
        resource_type="deal",
        resource_id=row.id,
        details=updates,
        ip_address=auth.ip_address,
    )
    await session.commit()
    await session.refresh(row)
    return DealResponse.model_validate(row)


@router.get("/crm/deals/{deal_id}", response_model=DealResponse)
async def get_deal(
    deal_id: str,
    auth: AuthContext = Depends(require_permission("crm:read")),
    session: AsyncSession = Depends(get_db_session),
) -> DealResponse:
    row = (
        await session.execute(
            select(Deal).where(Deal.id == deal_id, Deal.tenant_id == auth.tenant_id)
        )
    ).scalar_one_or_none()
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Deal not found.")
    return DealResponse.model_validate(row)


@router.delete("/crm/deals/{deal_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_deal(
    deal_id: str,
    auth: AuthContext = Depends(require_permission("crm:delete")),
    session: AsyncSession = Depends(get_db_session),
) -> None:
    row = (
        await session.execute(
            select(Deal).where(Deal.id == deal_id, Deal.tenant_id == auth.tenant_id)
        )
    ).scalar_one_or_none()
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Deal not found.")
    await session.delete(row)
    await record_audit_log(
        session,
        tenant_id=auth.tenant_id,
        user_id=auth.user_id,
        action="crm.deal.delete",
        resource_type="deal",
        resource_id=deal_id,
        ip_address=auth.ip_address,
    )
    await session.commit()


# --- CRM Tasks ---


@router.get("/crm/tasks", response_model=list[CRMTaskResponse])
async def list_crm_tasks(
    auth: AuthContext = Depends(require_permission("crm:read")),
    session: AsyncSession = Depends(get_db_session),
) -> list[CRMTaskResponse]:
    rows = (
        await session.execute(
            select(CRMTask)
            .where(CRMTask.tenant_id == auth.tenant_id)
            .order_by(CRMTask.created_at.desc())
        )
    ).scalars().all()
    return [CRMTaskResponse.model_validate(r) for r in rows]


@router.post("/crm/tasks", response_model=CRMTaskResponse, status_code=status.HTTP_201_CREATED)
async def create_crm_task(
    payload: CRMTaskCreate,
    auth: AuthContext = Depends(require_permission("crm:write")),
    session: AsyncSession = Depends(get_db_session),
) -> CRMTaskResponse:
    row = CRMTask(tenant_id=auth.tenant_id, **payload.model_dump())
    session.add(row)
    await session.flush()
    await record_audit_log(
        session,
        tenant_id=auth.tenant_id,
        user_id=auth.user_id,
        action="crm.task.create",
        resource_type="crm_task",
        resource_id=row.id,
        details={"title": row.title, "priority": row.priority},
        ip_address=auth.ip_address,
    )
    await session.commit()
    await session.refresh(row)
    return CRMTaskResponse.model_validate(row)


@router.patch("/crm/tasks/{crm_task_id}", response_model=CRMTaskResponse)
async def update_crm_task(
    crm_task_id: str,
    payload: CRMTaskUpdate,
    auth: AuthContext = Depends(require_permission("crm:write")),
    session: AsyncSession = Depends(get_db_session),
) -> CRMTaskResponse:
    row = (
        await session.execute(
            select(CRMTask).where(CRMTask.id == crm_task_id, CRMTask.tenant_id == auth.tenant_id)
        )
    ).scalar_one_or_none()
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="CRM task not found.")
    for k, v in payload.model_dump(exclude_unset=True).items():
        setattr(row, k, v)
    await session.commit()
    await session.refresh(row)
    return CRMTaskResponse.model_validate(row)


@router.get("/crm/tasks/{crm_task_id}", response_model=CRMTaskResponse)
async def get_crm_task(
    crm_task_id: str,
    auth: AuthContext = Depends(require_permission("crm:read")),
    session: AsyncSession = Depends(get_db_session),
) -> CRMTaskResponse:
    row = (
        await session.execute(
            select(CRMTask).where(CRMTask.id == crm_task_id, CRMTask.tenant_id == auth.tenant_id)
        )
    ).scalar_one_or_none()
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="CRM task not found.")
    return CRMTaskResponse.model_validate(row)


@router.delete("/crm/tasks/{crm_task_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_crm_task(
    crm_task_id: str,
    auth: AuthContext = Depends(require_permission("crm:delete")),
    session: AsyncSession = Depends(get_db_session),
) -> None:
    row = (
        await session.execute(
            select(CRMTask).where(CRMTask.id == crm_task_id, CRMTask.tenant_id == auth.tenant_id)
        )
    ).scalar_one_or_none()
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="CRM task not found.")
    await session.delete(row)
    await record_audit_log(
        session,
        tenant_id=auth.tenant_id,
        user_id=auth.user_id,
        action="crm.task.delete",
        resource_type="crm_task",
        resource_id=crm_task_id,
        ip_address=auth.ip_address,
    )
    await session.commit()


# --- Messages ---


@router.get("/crm/messages", response_model=list[MessageResponse])
async def list_messages(
    auth: AuthContext = Depends(require_permission("crm:read")),
    session: AsyncSession = Depends(get_db_session),
) -> list[MessageResponse]:
    rows = (
        await session.execute(
            select(Message)
            .where(Message.tenant_id == auth.tenant_id)
            .order_by(Message.created_at.desc())
        )
    ).scalars().all()
    return [MessageResponse.model_validate(r) for r in rows]


@router.post("/crm/messages", response_model=MessageResponse, status_code=status.HTTP_201_CREATED)
async def create_message(
    payload: MessageCreate,
    auth: AuthContext = Depends(require_permission("crm:write")),
    session: AsyncSession = Depends(get_db_session),
) -> MessageResponse:
    row = Message(tenant_id=auth.tenant_id, **payload.model_dump())
    session.add(row)
    await session.commit()
    await session.refresh(row)
    return MessageResponse.model_validate(row)


# --- Sales History ---


@router.get("/crm/sales-history", response_model=list[SalesHistoryResponse])
async def list_sales_history(
    auth: AuthContext = Depends(require_permission("crm:read")),
    session: AsyncSession = Depends(get_db_session),
) -> list[SalesHistoryResponse]:
    rows = (
        await session.execute(
            select(SalesHistory)
            .where(SalesHistory.tenant_id == auth.tenant_id)
            .order_by(SalesHistory.sale_date.desc())
        )
    ).scalars().all()
    return [SalesHistoryResponse.model_validate(r) for r in rows]


@router.post("/crm/sales-history", response_model=SalesHistoryResponse, status_code=status.HTTP_201_CREATED)
async def create_sales_history(
    payload: SalesHistoryCreate,
    auth: AuthContext = Depends(require_permission("crm:write")),
    session: AsyncSession = Depends(get_db_session),
) -> SalesHistoryResponse:
    data = payload.model_dump()
    if data["total_amount"] is None:
        data["total_amount"] = round(data["quantity"] * data["unit_price"], 2)
    if data["sale_date"] is None:
        data["sale_date"] = datetime.now(timezone.utc)
    row = SalesHistory(tenant_id=auth.tenant_id, **data)
    session.add(row)
    await session.flush()
    await record_audit_log(
        session,
        tenant_id=auth.tenant_id,
        user_id=auth.user_id,
        action="crm.sales_history.create",
        resource_type="sales_history",
        resource_id=row.id,
        details={"product_name": row.product_name, "total_amount": row.total_amount},
        ip_address=auth.ip_address,
    )
    await session.commit()
    await session.refresh(row)
    return SalesHistoryResponse.model_validate(row)


# --- Audit Logs ---


@router.get("/audit-logs", response_model=list[AuditLogResponse])
async def list_audit_logs(
    limit: int = Query(default=100, ge=1, le=500),
    auth: AuthContext = Depends(require_permission("audit:read")),
    session: AsyncSession = Depends(get_db_session),
) -> list[AuditLogResponse]:
    rows = (
        await session.execute(
            select(AuditLog)
            .where(AuditLog.tenant_id == auth.tenant_id)
            .order_by(AuditLog.created_at.desc())
            .limit(limit)
        )
    ).scalars().all()
    return [AuditLogResponse.model_validate(r) for r in rows]
