"""RBAC role permissions for users and capability permissions for AI agents."""

from __future__ import annotations


class PermissionDeniedError(PermissionError):
    """Raised when a user or agent lacks required permissions."""


USER_ROLE_PERMISSIONS: dict[str, set[str]] = {
    "admin": {
        "crm:read",
        "crm:write",
        "crm:delete",
        "rag:read",
        "rag:write",
        "tasks:read",
        "tasks:create",
        "tasks:resume",
        "actions:decide",
        "routing:read",
        "routing:write",
        "routing:force_local",
        "audit:read",
        "tenants:manage",
    },
    "manager": {
        "crm:read",
        "crm:write",
        "crm:delete",
        "rag:read",
        "rag:write",
        "tasks:read",
        "tasks:create",
        "tasks:resume",
        "actions:decide",
        "routing:read",
        "audit:read",
    },
    "agent": {
        "crm:read",
        "crm:write",
        "rag:read",
        "tasks:read",
        "tasks:create",
        "routing:read",
    },
    "viewer": {
        "crm:read",
        "rag:read",
        "tasks:read",
        "routing:read",
    },
}

AGENT_PERMISSIONS: dict[str, set[str]] = {
    "customer_search": {
        "web:search",
        "leads:read",
        "leads:write",
        "customers:read",
    },
    "sales": {
        "leads:read",
        "leads:write",
        "customers:read",
        "deals:read",
        "deals:propose",
        "deals:write",
        "crm_tasks:write",
        "messages:read",
    },
    "support": {
        "rag:read",
        "memory:write",
        "customers:read",
        "messages:read",
        "messages:write",
        "crm_tasks:write",
    },
    "analytics": {
        "customers:read",
        "leads:read",
        "deals:read",
        "crm_tasks:read",
        "sales_history:read",
        "messages:read",
    },
}


def has_user_permission(role: str, permission: str) -> bool:
    return permission in USER_ROLE_PERMISSIONS.get(role, set())


def assert_agent_permission(agent_name: str, permission: str) -> None:
    allowed = AGENT_PERMISSIONS.get(agent_name, set())
    if permission not in allowed:
        raise PermissionDeniedError(
            f"Agent '{agent_name}' is not permitted to perform '{permission}'."
        )
