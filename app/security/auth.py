"""Multi-tenant authentication & RBAC FastAPI dependencies with OpenAPI Authorize button support."""

from __future__ import annotations

from dataclasses import dataclass

from fastapi import Depends, HTTPException, Request, Security, status
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Tenant, User
from app.db.session import get_db_session, set_db_tenant_context
from app.security.rbac import has_user_permission

api_key_header_scheme = APIKeyHeader(
    name="X-API-Key",
    auto_error=False,
    description="Tenant user API key (e.g. `acme-admin-key`, `acme-manager-key`, `acme-viewer-key`, `nordic-admin-key`).",
)
bearer_scheme = HTTPBearer(
    auto_error=False,
    description="Optional Bearer token alternative (pass the same API key).",
)


@dataclass
class AuthContext:
    tenant_id: str
    tenant_slug: str
    user_id: str
    email: str
    role: str
    ip_address: str | None = None


async def get_auth_context(
    request: Request,
    x_api_key: str | None = Security(api_key_header_scheme),
    bearer: HTTPAuthorizationCredentials | None = Security(bearer_scheme),
    session: AsyncSession = Depends(get_db_session),
) -> AuthContext:
    api_key = x_api_key
    if not api_key and bearer and bearer.credentials:
        api_key = bearer.credentials.strip()

    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing authentication credentials. Provide X-API-Key header.",
        )

    stmt = (
        select(User, Tenant)
        .join(Tenant, User.tenant_id == Tenant.id)
        .where(User.api_key == api_key, User.is_active.is_(True), Tenant.is_active.is_(True))
    )
    row = (await session.execute(stmt)).first()
    if not row:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or inactive API key.",
        )
    user, tenant = row
    # Enforce database-level PostgreSQL Row-Level Security (RLS) for this request's DB session
    await set_db_tenant_context(session, tenant.id)
    ip_addr = request.client.host if request.client else None
    return AuthContext(
        tenant_id=tenant.id,
        tenant_slug=tenant.slug,
        user_id=user.id,
        email=user.email,
        role=user.role,
        ip_address=ip_addr,
    )


def require_permission(permission: str):
    async def _dependency(auth: AuthContext = Depends(get_auth_context)) -> AuthContext:
        if not has_user_permission(auth.role, permission):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role '{auth.role}' lacks required permission '{permission}'.",
            )
        return auth

    return _dependency
