"""Shared pytest fixtures: supports BOTH fast local SQLite AND real PostgreSQL + pgvector + RLS via TEST_DATABASE_URL."""

from __future__ import annotations

import os
from pathlib import Path

import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text

from app.agents.registry import build_default_agents
from app.api.deps import set_orchestrator
from app.config import Settings
from app.db.session import Base, configure_db_manager, enable_db_rls_bypass
from app.llm.providers import BaseLLMProvider, LLMProviderError, LLMRequest, LLMResponse, MockLLMProvider
from app.llm.router import LLMRouter, set_llm_router
from app.main import create_app
from app.orchestrator.engine import DAGOrchestrator
from scripts.seed import seed_database


class AlwaysFailProvider(BaseLLMProvider):
    """Test helper simulating an unavailable primary provider (e.g., offline Ollama or timeout)."""

    def __init__(self, name: str = "ollama", error_msg: str = "Simulated provider outage") -> None:
        self.name = name
        self.error_msg = error_msg
        self.call_count = 0

    async def generate(self, request: LLMRequest) -> LLMResponse:
        self.call_count += 1
        raise LLMProviderError(f"{self.error_msg} (model={request.model})")


@pytest_asyncio.fixture
async def test_env(tmp_path: Path):
    pg_test_url = os.getenv("TEST_DATABASE_URL", "").strip()
    if pg_test_url:
        db_url = pg_test_url
    else:
        db_file = tmp_path / "test_agent_engine.db"
        db_url = f"sqlite+aiosqlite:///{db_file}"

    db_manager = configure_db_manager(db_url)
    await db_manager.init_db()

    # On persistent PostgreSQL test DB, truncate all tables cleanly before each test
    if db_manager.is_postgres:
        table_names = ", ".join(t.name for t in reversed(Base.metadata.sorted_tables))
        async with db_manager.session_factory() as session:
            await enable_db_rls_bypass(session)
            await session.execute(text(f"TRUNCATE TABLE {table_names} RESTART IDENTITY CASCADE"))
            await session.commit()

    settings = Settings(
        _env_file=None,
        database_url=db_url,
        auto_create_tables=False,
        auto_seed_on_startup=False,
        allow_mock_fallback=False,
        enable_live_web_search=False,
    )

    # Default router in tests: fast mock adapters registered under cloud, backup, and ollama slots
    mock_cloud = MockLLMProvider()
    mock_cloud.name = "openai_compatible"
    mock_backup_1 = MockLLMProvider()
    mock_backup_1.name = "cloud_backup_1"
    mock_backup_2 = MockLLMProvider()
    mock_backup_2.name = "cloud_backup_2"
    mock_ollama = MockLLMProvider()
    mock_ollama.name = "ollama"
    router = LLMRouter(
        settings=settings,
        providers={
            "openai_compatible": mock_cloud,
            "cloud_backup_1": mock_backup_1,
            "cloud_backup_2": mock_backup_2,
            "ollama": mock_ollama,
            "mock": MockLLMProvider(),
        },
        backup_chain=[
            ("cloud_backup_1", "openai/gpt-oss-120b"),
            ("cloud_backup_2", "nvidia/nemotron-3-ultra-550b-a55b:free"),
        ],
    )
    set_llm_router(router)

    orchestrator = DAGOrchestrator(
        agents=build_default_agents(),
        llm_router=router,
        session_factory=db_manager.session_factory,
    )
    set_orchestrator(orchestrator)

    async with db_manager.session_factory() as session:
        seed_info = await seed_database(session, settings=settings)

    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield {
            "client": client,
            "db_manager": db_manager,
            "router": router,
            "orchestrator": orchestrator,
            "settings": settings,
            "seed": seed_info,
            "acme_headers": {"X-API-Key": "acme-admin-key"},
            "acme_manager_headers": {"X-API-Key": "acme-manager-key"},
            "acme_viewer_headers": {"X-API-Key": "acme-viewer-key"},
            "nordic_headers": {"X-API-Key": "nordic-admin-key"},
        }

    await orchestrator.shutdown_background_tasks()
    set_orchestrator(None)
    await db_manager.dispose()
