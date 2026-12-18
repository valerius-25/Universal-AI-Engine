"""Tenant-isolated RAG ingestion, pgvector/SQLite similarity search, citations, and memory."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings, get_settings
from app.db.models import ConversationMessage, Document, DocumentChunk
from app.llm.router import LLMRouter
from app.rag.embeddings import EmbeddingService, TOKEN_RE, cosine_similarity


@dataclass
class RetrievedChunk:
    chunk_id: str
    document_id: str
    title: str
    source: str
    chunk_index: int
    content: str
    score: float

    def to_citation(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "title": self.title,
            "source": self.source,
            "chunk_index": self.chunk_index,
            "score": round(self.score, 4),
            "snippet": self.content[:280],
        }


def chunk_text(text: str, chunk_size: int = 600, overlap: int = 100) -> list[str]:
    clean = (text or "").strip()
    if not clean:
        return []
    if len(clean) <= chunk_size:
        return [clean]

    chunks: list[str] = []
    start = 0
    step_back = min(overlap, chunk_size // 2)
    while start < len(clean):
        end = min(len(clean), start + chunk_size)
        if end < len(clean):
            # Prefer breaking on paragraph or sentence boundary
            boundary = max(
                clean.rfind("\n\n", start + chunk_size // 3, end),
                clean.rfind(". ", start + chunk_size // 3, end),
                clean.rfind("\n", start + chunk_size // 3, end),
            )
            if boundary > start:
                end = boundary + 1
        chunk = clean[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(clean):
            break
        start = max(start + 1, end - step_back)
    return chunks


def _hybrid_rerank(query: str, candidates: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
    """Hybrid reranking: combines vector cosine similarity with IDF-weighted rare-term overlap.

    Crucial for cross-language queries (e.g. Russian inquiry -> Armenian KB sharing technical terms
    like 'Google Sheets', 'WhatsApp', 'SIP', 'mapping', 'webhook', 'sandbox').
    """
    if not candidates:
        return []
    q_tokens = {t.lower() for t in TOKEN_RE.findall(query or "") if len(t) >= 2}
    if not q_tokens:
        candidates.sort(key=lambda r: r.score, reverse=True)
        return candidates[:top_k]

    doc_token_sets = [
        {t.lower() for t in TOKEN_RE.findall(f"{c.title} {c.content}") if len(t) >= 2}
        for c in candidates
    ]
    n_docs = len(candidates)

    # Inverse Document Frequency (rare specific terms like 'google', 'sheets' outweigh generic 'crm')
    idf: dict[str, float] = {}
    for tok in q_tokens:
        df = sum(1 for dset in doc_token_sets if tok in dset)
        if df > 0:
            idf[tok] = 1.0 + (n_docs / df)

    total_idf = sum(idf.values()) or 1.0
    reranked: list[RetrievedChunk] = []
    for chunk, dset in zip(candidates, doc_token_sets):
        matched_idf = sum(weight for tok, weight in idf.items() if tok in dset)
        lexical_score = matched_idf / total_idf
        # Combine semantic/vector similarity with rare-term lexical precision
        combined = round(0.55 * max(0.0, chunk.score) + 0.45 * lexical_score, 4)
        reranked.append(
            RetrievedChunk(
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                title=chunk.title,
                source=chunk.source,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                score=combined,
            )
        )
    reranked.sort(key=lambda r: r.score, reverse=True)
    return reranked[:top_k]


class RAGService:
    def __init__(
        self,
        settings: Settings | None = None,
        embedder: EmbeddingService | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.embedder = embedder or EmbeddingService(self.settings)

    async def ingest_document(
        self,
        session: AsyncSession,
        *,
        tenant_id: str,
        title: str,
        content: str,
        source: str = "manual",
        doc_type: str = "text",
        metadata: dict[str, Any] | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> tuple[Document, int]:
        doc = Document(
            tenant_id=tenant_id,
            title=title,
            source=source,
            doc_type=doc_type,
            content=content,
            metadata_json=metadata or {},
        )
        session.add(doc)
        await session.flush()

        pieces = chunk_text(
            content,
            chunk_size=chunk_size or self.settings.rag_chunk_size,
            overlap=chunk_overlap or self.settings.rag_chunk_overlap,
        )
        for idx, piece in enumerate(pieces):
            vector = await self.embedder.embed(f"{title}\n{piece}")
            chunk = DocumentChunk(
                tenant_id=tenant_id,
                document_id=doc.id,
                chunk_index=idx,
                content=piece,
                embedding=vector,
                metadata_json={"title": title, "source": source},
            )
            session.add(chunk)

        await session.flush()
        return doc, len(pieces)

    async def search_chunks(
        self,
        session: AsyncSession,
        *,
        tenant_id: str,
        query: str,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        limit = top_k or self.settings.rag_top_k
        query_vec = await self.embedder.embed(query)
        dialect_name = session.bind.dialect.name if session.bind is not None else "sqlite"

        if dialect_name == "postgresql":
            distance_expr = DocumentChunk.embedding.cosine_distance(query_vec).label("distance")
            stmt = (
                select(DocumentChunk, Document.title, Document.source, distance_expr)
                .join(Document, DocumentChunk.document_id == Document.id)
                .where(
                    DocumentChunk.tenant_id == tenant_id,
                    Document.tenant_id == tenant_id,
                )
                .order_by(distance_expr.asc())
                .limit(max(limit * 3, 12))
            )
            rows = (await session.execute(stmt)).all()
            candidates = [
                RetrievedChunk(
                    chunk_id=chunk.id,
                    document_id=chunk.document_id,
                    title=title,
                    source=source,
                    chunk_index=chunk.chunk_index,
                    content=chunk.content,
                    score=(
                        0.0
                        if distance is None or math.isnan(float(distance))
                        else max(0.0, 1.0 - float(distance))
                    ),
                )
                for chunk, title, source, distance in rows
            ]
            return _hybrid_rerank(query, candidates, top_k=limit)

        # SQLite fallback: strict SQL filter by tenant_id + cosine similarity + hybrid IDF reranking
        stmt = (
            select(DocumentChunk, Document.title, Document.source)
            .join(Document, DocumentChunk.document_id == Document.id)
            .where(
                DocumentChunk.tenant_id == tenant_id,
                Document.tenant_id == tenant_id,
            )
        )
        rows = (await session.execute(stmt)).all()
        scored: list[RetrievedChunk] = []
        for chunk, title, source in rows:
            sim = cosine_similarity(query_vec, chunk.embedding or [])
            scored.append(
                RetrievedChunk(
                    chunk_id=chunk.id,
                    document_id=chunk.document_id,
                    title=title,
                    source=source,
                    chunk_index=chunk.chunk_index,
                    content=chunk.content,
                    score=sim,
                )
            )
        return _hybrid_rerank(query, scored, top_k=limit)

    async def save_message(
        self,
        session: AsyncSession,
        *,
        tenant_id: str,
        session_id: str,
        role: str,
        content: str,
        task_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ConversationMessage:
        msg = ConversationMessage(
            tenant_id=tenant_id,
            session_id=session_id,
            task_id=task_id,
            role=role,
            content=content,
            metadata_json=metadata or {},
        )
        session.add(msg)
        await session.flush()
        return msg

    async def get_history(
        self,
        session: AsyncSession,
        *,
        tenant_id: str,
        session_id: str,
        limit: int = 20,
    ) -> list[ConversationMessage]:
        stmt = (
            select(ConversationMessage)
            .where(
                ConversationMessage.tenant_id == tenant_id,
                ConversationMessage.session_id == session_id,
            )
            .order_by(ConversationMessage.created_at.asc())
            .limit(limit)
        )
        return list((await session.execute(stmt)).scalars().all())

    async def query_with_memory(
        self,
        session: AsyncSession,
        *,
        llm_router: LLMRouter,
        tenant_id: str,
        question: str,
        session_id: str = "default",
        agent_name: str = "support",
        task_id: str | None = None,
        step_id: str | None = None,
        top_k: int | None = None,
        force_local: bool = False,
        local_model_override: str | None = None,
    ) -> dict[str, Any]:
        chunks = await self.search_chunks(
            session, tenant_id=tenant_id, query=question, top_k=top_k
        )
        history = await self.get_history(session, tenant_id=tenant_id, session_id=session_id, limit=8)

        context_block = "\n\n".join(
            f"[Source {i + 1}: {c.title} ({c.source}) chunk #{c.chunk_index}]\n{c.content}"
            for i, c in enumerate(chunks)
        ) or "No matching documents found in tenant knowledge base."

        messages: list[dict[str, str]] = [
            {
                "role": "system",
                "content": (
                    "You are a tenant-isolated enterprise assistant fluent in Armenian (հայերեն), Russian, and English. "
                    "Always reply in the exact same language as the user's question (use accurate, natural Armenian "
                    "when asked in Armenian). Answer strictly using the retrieved knowledge base sources below and "
                    "cite source titles when applicable.\n\n"
                    f"KNOWLEDGE BASE:\n{context_block}"
                ),
            }
        ]
        for msg in history[-6:]:
            messages.append({"role": msg.role, "content": msg.content})
        messages.append({"role": "user", "content": question})

        resp = await llm_router.complete(
            session,
            tenant_id=tenant_id,
            agent_name=agent_name,
            messages=messages,
            task_id=task_id,
            step_id=step_id,
            task_type="rag_query",
            force_local=force_local,
            local_model_override=local_model_override,
        )

        citations = [c.to_citation() for c in chunks]
        await self.save_message(
            session,
            tenant_id=tenant_id,
            session_id=session_id,
            role="user",
            content=question,
            task_id=task_id,
        )
        await self.save_message(
            session,
            tenant_id=tenant_id,
            session_id=session_id,
            role="assistant",
            content=resp.content,
            task_id=task_id,
            metadata={"citations": citations, "provider": resp.provider, "model": resp.model_name},
        )
        return {
            "session_id": session_id,
            "question": question,
            "answer": resp.content,
            "citations": citations,
            "provider": resp.provider,
            "model_name": resp.model_name,
        }


_rag_service: RAGService | None = None


def get_rag_service() -> RAGService:
    global _rag_service
    if _rag_service is None:
        _rag_service = RAGService()
    return _rag_service
