"""Tenant onboarding & user API-key provisioning endpoints (multi-tenant admin API)."""

from __future__ import annotations

import re
import secrets
import time
from collections import defaultdict
from datetime import datetime
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Tenant, User
from app.db.session import get_db_session, set_db_tenant_context
from app.security.audit import record_audit_log
from app.security.auth import AuthContext, get_auth_context, require_permission

router = APIRouter(prefix="/tenants", tags=["Tenants"])

SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{1,62}$")
_REGISTRATION_WINDOW_SECONDS = 3600
_REGISTRATION_MAX_PER_IP = 20
_registration_timestamps: dict[str, list[float]] = defaultdict(list)


def _enforce_registration_rate_limit(ip_address: str | None) -> None:
    """Lightweight in-memory per-IP rate limit to prevent public tenant-registration spam."""
    if not ip_address or ip_address in {"testclient", "127.0.0.1", "::1"}:
        return
    now = time.monotonic()
    cutoff = now - _REGISTRATION_WINDOW_SECONDS
    recent = [ts for ts in _registration_timestamps[ip_address] if ts >= cutoff]
    if len(recent) >= _REGISTRATION_MAX_PER_IP:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many tenant registrations from this IP. Please try again later.",
        )
    recent.append(now)
    _registration_timestamps[ip_address] = recent


def _mask_api_key(key: str) -> str:
    if len(key) <= 8:
        return "***"
    return f"{key[:6]}...{key[-4:]}"


class TenantCreateRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=200, examples=["Electro Armenia LLC"])
    slug: str = Field(..., min_length=2, max_length=63, examples=["electro-armenia"])
    admin_email: str | None = Field(
        default=None,
        min_length=5,
        max_length=255,
        examples=["admin@electro-armenia.am"],
        description="Optional admin email. Auto-generated as admin@{slug}.local if omitted.",
    )
    admin_full_name: str = Field(default="Tenant Admin", min_length=1, max_length=200)
    admin_api_key: str | None = Field(
        default=None,
        min_length=8,
        max_length=128,
        description="Optional custom X-API-Key. Leave null to auto-generate a secure key.",
    )
    create_manager_user: bool = Field(
        default=False,
        description="If true, also provisions a manager user with its own API key.",
    )
    settings_json: dict[str, Any] = Field(
        default_factory=dict,
        examples=[{"industry": "Electrical & Hardware", "country": "Armenia"}],
    )

    @field_validator("slug")
    @classmethod
    def validate_slug(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if not SLUG_RE.match(cleaned):
            raise ValueError("slug must be 2-63 lowercase chars (a-z, 0-9, hyphen) starting with a-z/0-9.")
        return cleaned


class ProvisionedUserOut(BaseModel):
    id: str
    email: str
    full_name: str
    role: str
    api_key: str


class TenantCreateResponse(BaseModel):
    id: str
    name: str
    slug: str
    is_active: bool
    settings_json: dict[str, Any]
    created_at: datetime
    users: list[ProvisionedUserOut]


class TenantMeResponse(BaseModel):
    tenant_id: str
    name: str
    slug: str
    is_active: bool
    settings_json: dict[str, Any]
    created_at: datetime
    current_user: dict[str, str]


class TenantUserCreateRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=255, examples=["sales@electro-armenia.am"])
    full_name: str = Field(..., min_length=1, max_length=200, examples=["Armen Grigoryan"])
    role: Literal["admin", "manager", "agent", "viewer"] = "manager"
    api_key: str | None = Field(
        default=None,
        min_length=8,
        max_length=128,
        description="Optional custom X-API-Key. Leave null to auto-generate.",
    )


class TenantUserSummaryOut(BaseModel):
    id: str
    email: str
    full_name: str
    role: str
    api_key_masked: str
    is_active: bool
    created_at: datetime


@router.post("", response_model=TenantCreateResponse, status_code=status.HTTP_201_CREATED)
async def create_tenant(
    payload: TenantCreateRequest,
    request: Request,
    session: AsyncSession = Depends(get_db_session),
) -> TenantCreateResponse:
    """Self-service registration of a new isolated company (tenant) — no existing API key required."""
    ip_address = request.client.host if request.client else None
    _enforce_registration_rate_limit(ip_address)

    existing_slug = (
        await session.execute(select(Tenant.id).where(Tenant.slug == payload.slug))
    ).scalar_one_or_none()
    if existing_slug is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Tenant with slug '{payload.slug}' already exists.",
        )

    admin_key = (
        payload.admin_api_key.strip()
        if payload.admin_api_key
        else f"{payload.slug}-adm-{secrets.token_urlsafe(18)}"
    )
    existing_key = (
        await session.execute(select(User.id).where(User.api_key == admin_key))
    ).scalar_one_or_none()
    if existing_key is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Specified admin_api_key is already in use.",
        )

    tenant = Tenant(
        name=payload.name.strip(),
        slug=payload.slug,
        is_active=True,
        settings_json=payload.settings_json,
    )
    session.add(tenant)
    await session.flush()
    # Bind PostgreSQL RLS context to the newly created tenant so its audit_log insert succeeds cleanly
    await set_db_tenant_context(session, tenant.id)

    admin_email = (
        payload.admin_email.strip().lower()
        if payload.admin_email and payload.admin_email.strip()
        else f"admin@{payload.slug}.local"
    )
    admin_user = User(
        tenant_id=tenant.id,
        email=admin_email,
        full_name=payload.admin_full_name.strip(),
        role="admin",
        api_key=admin_key,
        is_active=True,
    )
    session.add(admin_user)
    await session.flush()

    provisioned = [
        ProvisionedUserOut(
            id=admin_user.id,
            email=admin_user.email,
            full_name=admin_user.full_name,
            role=admin_user.role,
            api_key=admin_user.api_key,
        )
    ]

    if payload.create_manager_user:
        domain = admin_user.email.split("@")[-1] if "@" in admin_user.email else f"{payload.slug}.local"
        manager_user = User(
            tenant_id=tenant.id,
            email=f"manager@{domain}",
            full_name=f"{tenant.name} Manager",
            role="manager",
            api_key=f"{payload.slug}-mgr-{secrets.token_urlsafe(18)}",
            is_active=True,
        )
        session.add(manager_user)
        await session.flush()
        provisioned.append(
            ProvisionedUserOut(
                id=manager_user.id,
                email=manager_user.email,
                full_name=manager_user.full_name,
                role=manager_user.role,
                api_key=manager_user.api_key,
            )
        )

    await record_audit_log(
        session,
        tenant_id=tenant.id,
        user_id=admin_user.id,
        actor_type="user",
        action="tenant.registered",
        resource_type="tenant",
        resource_id=tenant.id,
        ip_address=ip_address,
        details={"tenant_slug": tenant.slug, "tenant_name": tenant.name, "users_created": len(provisioned)},
    )
    await session.commit()

    return TenantCreateResponse(
        id=tenant.id,
        name=tenant.name,
        slug=tenant.slug,
        is_active=tenant.is_active,
        settings_json=tenant.settings_json,
        created_at=tenant.created_at,
        users=provisioned,
    )


@router.get("/me", response_model=TenantMeResponse)
async def get_current_tenant(
    auth: AuthContext = Depends(get_auth_context),
    session: AsyncSession = Depends(get_db_session),
) -> TenantMeResponse:
    """Inspect which tenant (company) and role the active X-API-Key belongs to."""
    tenant = (
        await session.execute(select(Tenant).where(Tenant.id == auth.tenant_id))
    ).scalar_one_or_none()
    if tenant is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Tenant not found.")
    return TenantMeResponse(
        tenant_id=tenant.id,
        name=tenant.name,
        slug=tenant.slug,
        is_active=tenant.is_active,
        settings_json=tenant.settings_json,
        created_at=tenant.created_at,
        current_user={
            "user_id": auth.user_id,
            "email": auth.email,
            "role": auth.role,
        },
    )


@router.get("/me/users", response_model=list[TenantUserSummaryOut])
async def list_current_tenant_users(
    auth: AuthContext = Depends(require_permission("tenants:manage")),
    session: AsyncSession = Depends(get_db_session),
) -> list[TenantUserSummaryOut]:
    """List users belonging to the authenticated admin's tenant (API keys are masked)."""
    rows = (
        await session.execute(
            select(User)
            .where(User.tenant_id == auth.tenant_id)
            .order_by(User.created_at.asc())
        )
    ).scalars().all()
    return [
        TenantUserSummaryOut(
            id=u.id,
            email=u.email,
            full_name=u.full_name,
            role=u.role,
            api_key_masked=_mask_api_key(u.api_key),
            is_active=u.is_active,
            created_at=u.created_at,
        )
        for u in rows
    ]


@router.post("/me/users", response_model=ProvisionedUserOut, status_code=status.HTTP_201_CREATED)
async def create_current_tenant_user(
    payload: TenantUserCreateRequest,
    auth: AuthContext = Depends(require_permission("tenants:manage")),
    session: AsyncSession = Depends(get_db_session),
) -> ProvisionedUserOut:
    """Create a new user & API key inside the authenticated admin's own tenant."""
    email_norm = payload.email.strip().lower()
    dup_email = (
        await session.execute(
            select(User.id).where(User.tenant_id == auth.tenant_id, User.email == email_norm)
        )
    ).scalar_one_or_none()
    if dup_email is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"User with email '{email_norm}' already exists in this tenant.",
        )

    new_key = (
        payload.api_key.strip()
        if payload.api_key
        else f"{auth.tenant_slug}-{payload.role[:3]}-{secrets.token_urlsafe(18)}"
    )
    dup_key = (
        await session.execute(select(User.id).where(User.api_key == new_key))
    ).scalar_one_or_none()
    if dup_key is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Specified api_key is already in use.",
        )

    user = User(
        tenant_id=auth.tenant_id,
        email=email_norm,
        full_name=payload.full_name.strip(),
        role=payload.role,
        api_key=new_key,
        is_active=True,
    )
    session.add(user)
    await session.flush()

    await record_audit_log(
        session,
        tenant_id=auth.tenant_id,
        user_id=auth.user_id,
        actor_type="user",
        action="tenant.user_created",
        resource_type="user",
        resource_id=user.id,
        ip_address=auth.ip_address,
        details={"email": user.email, "role": user.role},
    )
    await session.commit()

    return ProvisionedUserOut(
        id=user.id,
        email=user.email,
        full_name=user.full_name,
        role=user.role,
        api_key=user.api_key,
    )
