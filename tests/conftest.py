"""Shared pytest fixtures: isolated async SQLite DB per test, seeded 2 tenants, mock LLM router."""

from __future__ import annotations

from pathlib import Path

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from app.agents.registry import build_default_agents
from app.api.deps import set_orchestrator
from app.config import Settings
from app.db.session import configure_db_manager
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
    db_file = tmp_path / "test_agent_engine.db"
    db_url = f"sqlite+aiosqlite:///{db_file}"
    db_manager = configure_db_manager(db_url)
    await db_manager.init_db()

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

    set_orchestrator(None)
    await db_manager.dispose()
