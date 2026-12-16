"""Async SQLAlchemy engine and session management."""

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


class Base(DeclarativeBase):
    pass


class DatabaseManager:
    def __init__(self, database_url: str | None = None) -> None:
        settings = get_settings()
        self.database_url = database_url or settings.database_url
        connect_args = {}
        if self.database_url.startswith("sqlite"):
            connect_args = {"check_same_thread": False}
        self.engine: AsyncEngine = create_async_engine(
            self.database_url,
            echo=False,
            future=True,
            pool_pre_ping=True,
            connect_args=connect_args,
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
        yield session
