"""RAG Knowledge Base (pgvector) & Conversation Memory endpoints."""

from __future__ import annotations

import io

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from pypdf import PdfReader
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Document
from app.db.session import get_db_session
from app.llm.providers import LLMAllProvidersExhaustedError
from app.llm.router import get_llm_router
from app.rag.service import get_rag_service
from app.schemas.schemas import (
    ConversationMessageResponse,
    DocumentIngestRequest,
    DocumentResponse,
    RAGQueryRequest,
    RAGQueryResponse,
)
from app.security.audit import record_audit_log
from app.security.auth import AuthContext, require_permission
from app.security.guard import (
    CrossTenantAccessError,
    PromptInjectionError,
    assert_no_cross_tenant_payload,
    assert_safe_text,
)
from app.security.rbac import has_user_permission

router = APIRouter(prefix="/rag", tags=["RAG & Memory"])


@router.post("/documents", response_model=DocumentResponse, status_code=status.HTTP_201_CREATED)
async def ingest_document(
    payload: DocumentIngestRequest,
    auth: AuthContext = Depends(require_permission("rag:write")),
    session: AsyncSession = Depends(get_db_session),
) -> DocumentResponse:
    rag = get_rag_service()
    doc, chunks_count = await rag.ingest_document(
        session,
        tenant_id=auth.tenant_id,
        title=payload.title,
        content=payload.content,
        source=payload.source,
        doc_type=payload.doc_type,
        metadata=payload.metadata,
    )
    await record_audit_log(
        session,
        tenant_id=auth.tenant_id,
        user_id=auth.user_id,
        actor_type="user",
        action="rag.document_ingested",
        resource_type="document",
        resource_id=doc.id,
        details={"title": doc.title, "chunks": chunks_count},
        ip_address=auth.ip_address,
    )
    await session.commit()
    resp = DocumentResponse.model_validate(doc)
    resp.chunks_created = chunks_count
    return resp


@router.post("/documents/upload", response_model=DocumentResponse, status_code=status.HTTP_201_CREATED)
async def upload_document_file(
    file: UploadFile = File(...),
    title: str | None = Form(default=None),
    source: str | None = Form(default=None),
    auth: AuthContext = Depends(require_permission("rag:write")),
    session: AsyncSession = Depends(get_db_session),
) -> DocumentResponse:
    raw_bytes = await file.read()
    filename = (file.filename or "").strip()
    is_pdf = (
        filename.lower().endswith(".pdf")
        or (file.content_type or "").lower() == "application/pdf"
        or raw_bytes.startswith(b"%PDF-")
    )

    extra_metadata: dict[str, int | str] = {}
    if is_pdf:
        try:
            reader = PdfReader(io.BytesIO(raw_bytes))
            page_blocks: list[str] = []
            for idx, page in enumerate(reader.pages, start=1):
                page_text = (page.extract_text() or "").strip()
                if page_text:
                    page_blocks.append(f"[Page {idx}]\n{page_text}")
            content = "\n\n".join(page_blocks).strip()
            extra_metadata["pdf_pages"] = len(reader.pages)
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Failed to parse PDF file: {exc}",
            ) from exc
        if not content:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    "No extractable text found in this PDF (it may be a scanned image without a text layer). "
                    "Please upload a text-based PDF or convert it via OCR."
                ),
            )
        doc_type = "application/pdf"
    else:
        try:
            content = raw_bytes.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Supported formats: PDF (.pdf) and UTF-8 text/markdown/json/csv documents.",
            ) from exc
        doc_type = file.content_type or "text/plain"

    rag = get_rag_service()
    doc, chunks_count = await rag.ingest_document(
        session,
        tenant_id=auth.tenant_id,
        title=title or (filename or "Uploaded Document"),
        content=content,
        source=source or (filename or "upload"),
        doc_type=doc_type,
        metadata=extra_metadata,
    )
    await record_audit_log(
        session,
        tenant_id=auth.tenant_id,
        user_id=auth.user_id,
        actor_type="user",
        action="rag.document_uploaded",
        resource_type="document",
        resource_id=doc.id,
        details={"title": doc.title, "doc_type": doc_type, "chunks": chunks_count, **extra_metadata},
        ip_address=auth.ip_address,
    )
    await session.commit()
    resp = DocumentResponse.model_validate(doc)
    resp.chunks_created = chunks_count
    return resp


@router.get("/documents", response_model=list[DocumentResponse])
async def list_documents(
    auth: AuthContext = Depends(require_permission("rag:read")),
    session: AsyncSession = Depends(get_db_session),
) -> list[DocumentResponse]:
    stmt = (
        select(Document)
        .where(Document.tenant_id == auth.tenant_id)
        .order_by(Document.created_at.desc())
    )
    rows = (await session.execute(stmt)).scalars().all()
    return [DocumentResponse.model_validate(r) for r in rows]


@router.post("/query", response_model=RAGQueryResponse)
async def query_rag(
    payload: RAGQueryRequest,
    auth: AuthContext = Depends(require_permission("rag:read")),
    session: AsyncSession = Depends(get_db_session),
) -> RAGQueryResponse:
    try:
        assert_safe_text(payload.question, field_name="question")
    except PromptInjectionError as exc:
        await record_audit_log(
            session,
            tenant_id=auth.tenant_id,
            user_id=auth.user_id,
            actor_type="user",
            action="security.prompt_injection_blocked",
            resource_type="rag_query",
            details={"rule": exc.matched_pattern},
            ip_address=auth.ip_address,
        )
        await session.commit()
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    try:
        assert_no_cross_tenant_payload(payload.question, auth.tenant_slug, auth.tenant_id)
    except CrossTenantAccessError as exc:
        await record_audit_log(
            session,
            tenant_id=auth.tenant_id,
            user_id=auth.user_id,
            actor_type="user",
            action="security.cross_tenant_request_blocked",
            resource_type="rag_query",
            details={"requested_tenant": exc.target_tenant, "caller_tenant": auth.tenant_slug},
            ip_address=auth.ip_address,
        )
        await session.commit()
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

    if payload.force_local_model and not has_user_permission(auth.role, "routing:force_local"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only admin users can force queries onto the local Ollama model.",
        )

    rag = get_rag_service()
    try:
        result = await rag.query_with_memory(
            session,
            llm_router=get_llm_router(),
            tenant_id=auth.tenant_id,
            question=payload.question,
            session_id=payload.session_id,
            agent_name=payload.agent_name,
            top_k=payload.top_k,
            force_local=payload.force_local_model,
            local_model_override=payload.local_model,
            tenant_slug=auth.tenant_slug,
        )
    except LLMAllProvidersExhaustedError as exc:
        await session.commit()  # persist failed llm_usage_logs telemetry
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    await session.commit()
    return RAGQueryResponse(**result)


@router.get("/sessions/{session_id}/messages", response_model=list[ConversationMessageResponse])
async def get_session_messages(
    session_id: str,
    auth: AuthContext = Depends(require_permission("rag:read")),
    session: AsyncSession = Depends(get_db_session),
) -> list[ConversationMessageResponse]:
    rag = get_rag_service()
    rows = await rag.get_history(session, tenant_id=auth.tenant_id, session_id=session_id, limit=100)
    return [ConversationMessageResponse.model_validate(r) for r in rows]
