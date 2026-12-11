"""FastAPI application entrypoint for Universal AI Agent Engine."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api import crm, rag, routing, tasks
from app.config import get_settings
from app.db.session import get_db_manager

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    db_manager = get_db_manager()
    if settings.auto_create_tables:
        logger.info("Initializing database schema (%s)...", db_manager.engine.dialect.name)
        await db_manager.init_db()
    if settings.auto_seed_on_startup:
        from scripts.seed import seed_database

        async with db_manager.session_factory() as session:
            await seed_database(session)
    yield
    await db_manager.dispose()


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        description=(
            "Multi-tenant Universal AI Agent Engine MVP: Config-driven LLM Router (Ollama + Cloud fallback), "
            "DAG Orchestrator (parallel execution, resume, HITL confirmation), pgvector RAG + Memory, "
            "and CRM automation agents."
        ),
        lifespan=lifespan,
    )

    @app.get("/health", tags=["System"])
    async def health() -> dict[str, str]:
        return {
            "status": "ok",
            "service": settings.app_name,
            "default_ollama_model": settings.ollama_default_model,
        }

    app.include_router(tasks.router)
    app.include_router(routing.router)
    app.include_router(rag.router)
    app.include_router(crm.router)
    return app


app = create_app()
