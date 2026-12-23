"""Async SQLAlchemy engine, session management, additive migrations, and PostgreSQL RLS helpers."""

from __future__ import annotations

from collections.abc import AsyncGenerator

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

from app.config import get_settings

TENANT_SCOPED_TABLES: tuple[str, ...] = (
    "model_routing_configs",
    "tasks",
    "task_steps",
    "pending_actions",
    "llm_usage_logs",
    "audit_logs",
    "documents",
    "document_chunks",
    "conversation_messages",
    "customers",
    "leads",
    "deals",
    "crm_tasks",
    "messages",
    "sales_history",
)


class Base(DeclarativeBase):
    pass


async def set_db_tenant_context(session: AsyncSession, tenant_id: str) -> None:
    """Bind PostgreSQL session variable `app.current_tenant_id` for database-level RLS enforcement."""
    if session.bind is not None and session.bind.dialect.name == "postgresql":
        await session.execute(text("SELECT set_config('app.bypass_rls', 'off', false)"))
        await session.execute(
            text("SELECT set_config('app.current_tenant_id', :tid, false)"),
            {"tid": tenant_id},
        )


async def enable_db_rls_bypass(session: AsyncSession) -> None:
    """Explicitly enable RLS bypass for trusted system jobs (startup recovery, seeding)."""
    if session.bind is not None and session.bind.dialect.name == "postgresql":
        await session.execute(text("SELECT set_config('app.bypass_rls', 'on', false)"))


async def reset_db_tenant_context(session: AsyncSession) -> None:
    """Safely clear session-level RLS GUCs before returning a pooled connection.

    Rolls back any failed/open transaction first so `set_config` cannot fail with
    `InFailedSqlTransaction`. If resetting still fails, invalidates the connection so
    a connection carrying stale tenant context is NEVER returned to the pool.
    """
    if session.bind is not None and session.bind.dialect.name == "postgresql":
        try:
            if session.in_transaction():
                await session.rollback()
            await session.execute(text("SELECT set_config('app.current_tenant_id', '', false)"))
            await session.execute(text("SELECT set_config('app.bypass_rls', 'off', false)"))
            await session.commit()
        except Exception:
            try:
                conn = await session.connection()
                await conn.invalidate()
            except Exception:
                pass


class DatabaseManager:
    def __init__(self, database_url: str | None = None) -> None:
        settings = get_settings()
        self.database_url = database_url or settings.database_url
        connect_args = {}
        engine_kwargs: dict[str, object] = {
            "echo": False,
            "future": True,
            "pool_pre_ping": True,
        }
        if self.database_url.startswith("sqlite"):
            connect_args = {"check_same_thread": False}
        else:
            engine_kwargs.update(
                {
                    "pool_size": 10,
                    "max_overflow": 20,
                    "pool_recycle": 1800,
                }
            )
        self.engine: AsyncEngine = create_async_engine(
            self.database_url,
            connect_args=connect_args,
            **engine_kwargs,
        )
        self.session_factory: async_sessionmaker[AsyncSession] = async_sessionmaker(
            bind=self.engine,
            class_=AsyncSession,
            expire_on_commit=False,
            autoflush=False,
        )

    @property
    def is_postgres(self) -> bool:
        return self.engine.dialect.name == "postgresql"

    async def init_db(self) -> None:
        # Ensure all models are imported before create_all
        from app.db import models  # noqa: F401

        async with self.engine.begin() as conn:
            if conn.dialect.name == "postgresql":
                await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            await conn.run_sync(Base.metadata.create_all)
            if conn.dialect.name == "postgresql":
                # Lightweight additive migrations so existing PostgreSQL upgrades cleanly
                for ddl in (
                    "ALTER TABLE leads ADD COLUMN IF NOT EXISTS external_id VARCHAR(64)",
                    "ALTER TABLE leads ADD COLUMN IF NOT EXISTS service VARCHAR(128)",
                    "ALTER TABLE leads ADD COLUMN IF NOT EXISTS estimated_amount DOUBLE PRECISION NOT NULL DEFAULT 0.0",
                    "ALTER TABLE leads ADD COLUMN IF NOT EXISTS last_contacted_at TIMESTAMPTZ",
                    "ALTER TABLE crm_tasks ADD COLUMN IF NOT EXISTS idempotency_key VARCHAR(128)",
                    "ALTER TABLE sales_history ADD COLUMN IF NOT EXISTS external_id VARCHAR(64)",
                    "ALTER TABLE sales_history ADD COLUMN IF NOT EXISTS status VARCHAR(32) NOT NULL DEFAULT 'won'",
                    "ALTER TABLE llm_usage_logs ADD COLUMN IF NOT EXISTS metrics_json JSON NOT NULL DEFAULT '{}'",
                ):
                    await conn.execute(text(ddl))

                # Enable fail-closed PostgreSQL Row-Level Security (RLS) on all tenant-scoped tables
                for tbl in TENANT_SCOPED_TABLES:
                    await conn.execute(text(f"ALTER TABLE {tbl} ENABLE ROW LEVEL SECURITY"))
                    await conn.execute(text(f"ALTER TABLE {tbl} FORCE ROW LEVEL SECURITY"))
                    await conn.execute(text(f"DROP POLICY IF EXISTS tenant_isolation_policy ON {tbl}"))
                    await conn.execute(
                        text(
                            f"CREATE POLICY tenant_isolation_policy ON {tbl} "
                            "USING ("
                            "  current_setting('app.bypass_rls', true) = 'on' "
                            "  OR tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')"
                            ") "
                            "WITH CHECK ("
                            "  current_setting('app.bypass_rls', true) = 'on' "
                            "  OR tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')"
                            ")"
                        )
                    )

                # Grant DML permissions to non-superuser `agent_app` role if it exists
                await conn.execute(
                    text(
                        """
                        DO $$
                        BEGIN
                            IF EXISTS (SELECT FROM pg_catalog.pg_roles WHERE rolname = 'agent_app') THEN
                                GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO agent_app;
                                GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO agent_app;
                            END IF;
                        END
                        $$;
                        """
                    )
                )
            elif conn.dialect.name == "sqlite":
                # Lightweight additive migrations for existing local SQLite dev databases
                sqlite_upgrades: list[tuple[str, str, str]] = [
                    ("leads", "external_id", "VARCHAR(64)"),
                    ("leads", "service", "VARCHAR(128)"),
                    ("leads", "estimated_amount", "FLOAT NOT NULL DEFAULT 0.0"),
                    ("leads", "last_contacted_at", "DATETIME"),
                    ("crm_tasks", "idempotency_key", "VARCHAR(128)"),
                    ("sales_history", "external_id", "VARCHAR(64)"),
                    ("sales_history", "status", "VARCHAR(32) NOT NULL DEFAULT 'won'"),
                    ("llm_usage_logs", "metrics_json", "JSON NOT NULL DEFAULT '{}'"),
                ]
                for table_name, col_name, col_def in sqlite_upgrades:
                    cols = {
                        row[1]
                        for row in (await conn.execute(text(f"PRAGMA table_info({table_name})"))).fetchall()
                    }
                    if col_name not in cols:
                        await conn.execute(
                            text(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_def}")
                        )

    async def dispose(self) -> None:
        await self.engine.dispose()


_db_manager: DatabaseManager | None = None


def get_db_manager() -> DatabaseManager:
    global _db_manager
    if _db_manager is None:
        _db_manager = DatabaseManager()
    return _db_manager


def configure_db_manager(database_url: str) -> DatabaseManager:
    """Reconfigure the global DB manager (used in tests to point to an isolated DB)."""
    global _db_manager
    _db_manager = DatabaseManager(database_url=database_url)
    return _db_manager


async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    manager = get_db_manager()
    async with manager.session_factory() as session:
        try:
            yield session
        finally:
            await reset_db_tenant_context(session)
