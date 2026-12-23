"""FastAPI application entrypoint for Universal AI Agent Engine."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import FileResponse, HTMLResponse

from app.api import crm, rag, routing, tasks, tenants
from app.api.dag_widget import DAG_WIDGET_SNIPPET
from app.api.tenant_widget import TENANT_WIDGET_SNIPPET
from app.api.deps import get_orchestrator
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
    # Recover any tasks left stuck in `running` due to a prior server restart/crash
    await get_orchestrator().recover_interrupted_tasks()
    yield
    await get_orchestrator().shutdown_background_tasks()
    await db_manager.dispose()


SWAGGER_DARK_CSS = """
<style>
  html, body, .swagger-ui {
    background-color: #0b0d12 !important;
    color: #e6edf3 !important;
  }
  .swagger-ui .topbar {
    background-color: #050608 !important;
    border-bottom: 1px solid #222733;
  }
  .swagger-ui .info .title,
  .swagger-ui .info p,
  .swagger-ui .info li,
  .swagger-ui .opblock-tag,
  .swagger-ui .opblock-summary-description,
  .swagger-ui .opblock-summary-path,
  .swagger-ui .parameter__name,
  .swagger-ui .parameter__type,
  .swagger-ui .response-col_status,
  .swagger-ui .response-col_description,
  .swagger-ui .tab li,
  .swagger-ui label,
  .swagger-ui h4,
  .swagger-ui h5,
  .swagger-ui table thead tr th,
  .swagger-ui table thead tr td,
  .swagger-ui .model-title,
  .swagger-ui .model,
  .swagger-ui .prop-type {
    color: #e6edf3 !important;
  }
  .swagger-ui .scheme-container,
  .swagger-ui .opblock-section-header,
  .swagger-ui section.models,
  .swagger-ui section.models .model-container,
  .swagger-ui .dialog-ux .modal-ux {
    background-color: #12161f !important;
    border-color: #262c3a !important;
    box-shadow: none !important;
  }
  .swagger-ui .opblock {
    background-color: #12161f !important;
    border-color: #262c3a !important;
  }
  .swagger-ui .opblock .opblock-summary {
    border-color: #262c3a !important;
  }
  .swagger-ui .opblock-description-wrapper p,
  .swagger-ui .renderedMarkdown p,
  .swagger-ui .parameter__in {
    color: #9aa7b8 !important;
  }
  .swagger-ui input[type=text],
  .swagger-ui input[type=password],
  .swagger-ui input[type=search],
  .swagger-ui input[type=email],
  .swagger-ui textarea,
  .swagger-ui select {
    background-color: #0d1117 !important;
    color: #f0f6fc !important;
    border: 1px solid #30363d !important;
  }
  .swagger-ui .highlight-code pre,
  .swagger-ui pre.microlight,
  .swagger-ui .responses-inner pre {
    background-color: #0d1117 !important;
    color: #e6edf3 !important;
    border: 1px solid #262c3a !important;
  }
  .swagger-ui .btn {
    color: #e6edf3 !important;
    border-color: #3b4458 !important;
    background-color: #181e2a !important;
  }
  .swagger-ui .btn.execute {
    background-color: #1f6feb !important;
    border-color: #1f6feb !important;
    color: #ffffff !important;
  }
  .swagger-ui .btn.cancel {
    border-color: #f85149 !important;
    color: #ff7b72 !important;
  }
  .swagger-ui svg.arrow,
  .swagger-ui .expand-operation svg,
  .swagger-ui .model-toggle::after {
    fill: #e6edf3 !important;
    filter: invert(0.9);
  }
  .swagger-ui .opblock-tag {
    border-bottom: 1px solid #222733 !important;
  }
</style>
"""


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        description=(
            "Multi-tenant Universal AI Agent Engine MVP: Config-driven LLM Router (Cloud-First + Backup APIs + Local Ollama fallback), "
            "DAG Orchestrator (parallel execution, resume, HITL confirmation), pgvector RAG + Memory, "
            "and CRM automation agents."
        ),
        lifespan=lifespan,
        docs_url=None,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    frontend_index = Path(__file__).resolve().parent / "frontend" / "index.html"

    @app.get("/", include_in_schema=False)
    @app.get("/ui", include_in_schema=False)
    async def serve_frontend_ui() -> FileResponse:
        return FileResponse(frontend_index, media_type="text/html; charset=utf-8")

    @app.get("/docs", include_in_schema=False)
    async def custom_dark_swagger_ui() -> HTMLResponse:
        html = get_swagger_ui_html(
            openapi_url=app.openapi_url or "/openapi.json",
            title=f"{settings.app_name} — Swagger UI",
            swagger_ui_parameters={"persistAuthorization": True},
        )
        body = (
            html.body.decode("utf-8")
            .replace("const ui = SwaggerUIBundle(", "window.ui = SwaggerUIBundle(")
            .replace("</head>", f"{SWAGGER_DARK_CSS}\n</head>")
            .replace("</body>", f"{TENANT_WIDGET_SNIPPET}\n{DAG_WIDGET_SNIPPET}\n</body>")
        )
        return HTMLResponse(content=body)

    @app.get("/health", tags=["System"])
    async def health() -> dict[str, str]:
        return {
            "status": "ok",
            "service": settings.app_name,
            "default_ollama_model": settings.ollama_default_model,
        }

    app.include_router(tenants.router)
    app.include_router(tasks.router)
    app.include_router(routing.router)
    app.include_router(rag.router)
    app.include_router(crm.router)
    return app


app = create_app()
