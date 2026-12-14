"""Support Agent: analyzes inquiries, queries tenant RAG with citations, saves memory, creates CRM task/ТЗ."""

from __future__ import annotations

import json
import re
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.base import AgentExecutionContext, AgentStepResult, BaseAgent
from app.db.models import CRMTask, Message
from app.rag.service import RAGService, get_rag_service
from app.security.audit import record_audit_log
from app.security.rbac import assert_agent_permission


def _parse_json_safely(raw: str) -> dict[str, Any]:
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL)
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {"answer": text}
    except Exception:
        return {"answer": text}


class SupportAgent(BaseAgent):
    name = "support"

    def __init__(self, rag_service: RAGService | None = None) -> None:
        self.rag = rag_service or get_rag_service()

    async def execute(
        self,
        session: AsyncSession,
        ctx: AgentExecutionContext,
    ) -> AgentStepResult:
        assert_agent_permission(self.name, "rag:read")
        assert_agent_permission(self.name, "memory:write")

        inquiry = str(
            ctx.input_data.get("message")
            or ctx.task_input.get("message")
            or ctx.goal
        )
        session_id = str(
            ctx.input_data.get("session_id")
            or ctx.task_input.get("session_id")
            or f"support-{ctx.task_id}"
        )
        customer_id = ctx.input_data.get("customer_id") or ctx.task_input.get("customer_id")
        top_k = int(ctx.input_data.get("top_k", 4))

        # Optionally pull latest inbound customer message if inquiry is generic
        if ctx.input_data.get("message_id"):
            msg_row = (
                await session.execute(
                    select(Message).where(
                        Message.id == ctx.input_data["message_id"],
                        Message.tenant_id == ctx.tenant_id,
                    )
                )
            ).scalar_one_or_none()
            if msg_row:
                inquiry = f"{msg_row.subject or ''}\n{msg_row.body}".strip()
                customer_id = customer_id or msg_row.customer_id

        chunks = await self.rag.search_chunks(
            session,
            tenant_id=ctx.tenant_id,
            query=inquiry,
            top_k=top_k,
        )
        history = await self.rag.get_history(
            session,
            tenant_id=ctx.tenant_id,
            session_id=session_id,
            limit=6,
        )

        kb_context = "\n\n".join(
            f"[Doc {i + 1}: {c.title} | source={c.source} | score={c.score:.2f}]\n{c.content}"
            for i, c in enumerate(chunks)
        ) or "No knowledge base documents matched."

        messages: list[dict[str, str]] = [
            {
                "role": "system",
                "content": (
                    "You are a Technical Support Agent fluent in Armenian (հայերեն), Russian, and English. "
                    "Always write answer, task_title, and technical_spec in the same language as the customer inquiry "
                    "(use accurate, polite business Armenian when the inquiry is in Armenian), keeping JSON keys in English. "
                    "Use ONLY the tenant Knowledge Base below to answer the inquiry and prepare a structured technical spec "
                    "if follow-up engineering work is needed. "
                    "Return JSON with keys: category, urgency (low|medium|high|urgent), answer, "
                    "needs_engineering_task (bool), task_title, technical_spec.\n\n"
                    f"TENANT KNOWLEDGE BASE:\n{kb_context}"
                ),
            }
        ]
        for h in history[-4:]:
            messages.append({"role": h.role, "content": h.content})
        messages.append({"role": "user", "content": inquiry})

        llm_resp = await ctx.llm_router.complete(
            session,
            tenant_id=ctx.tenant_id,
            agent_name=self.name,
            task_id=ctx.task_id,
            step_id=ctx.step_id,
            task_type=ctx.task_type,
            json_mode=True,
            force_local=ctx.force_local,
            local_model_override=ctx.local_model_override,
            parallel_slot=ctx.parallel_slot,
            messages=messages,
        )
        parsed = _parse_json_safely(llm_resp.content)
        citations = [c.to_citation() for c in chunks]

        answer_text = str(parsed.get("answer") or llm_resp.content)
        urgency = str(parsed.get("urgency") or "medium")
        category = str(parsed.get("category") or "general_support")
        technical_spec = str(parsed.get("technical_spec") or "")
        needs_task = bool(parsed.get("needs_engineering_task", True))

        # Store conversation turn in memory
        await self.rag.save_message(
            session,
            tenant_id=ctx.tenant_id,
            session_id=session_id,
            role="user",
            content=inquiry,
            task_id=ctx.task_id,
        )
        await self.rag.save_message(
            session,
            tenant_id=ctx.tenant_id,
            session_id=session_id,
            role="assistant",
            content=answer_text,
            task_id=ctx.task_id,
            metadata={"citations": citations, "urgency": urgency},
        )

        # Create CRM task / technical spec (ТЗ) when requested or escalated
        created_crm_task_id: str | None = None
        if bool(ctx.input_data.get("create_crm_task", True)) and needs_task:
            assert_agent_permission(self.name, "crm_tasks:write")
            task_title = str(parsed.get("task_title") or f"Support escalation: {inquiry[:70]}")
            crm_task = CRMTask(
                tenant_id=ctx.tenant_id,
                customer_id=customer_id,
                title=task_title,
                description=technical_spec or f"Customer inquiry: {inquiry}\n\nProposed response: {answer_text}",
                priority=urgency if urgency in ("low", "medium", "high", "urgent") else "medium",
                status="open",
                created_by_agent=self.name,
            )
            session.add(crm_task)
            await session.flush()
            created_crm_task_id = crm_task.id
            await record_audit_log(
                session,
                tenant_id=ctx.tenant_id,
                user_id=ctx.user_id,
                actor_type="agent",
                action="crm.support_task_created",
                resource_type="crm_task",
                resource_id=crm_task.id,
                details={"urgency": urgency, "category": category, "citations_count": len(citations)},
            )

        return AgentStepResult(
            output={
                "session_id": session_id,
                "category": category,
                "urgency": urgency,
                "answer": answer_text,
                "citations": citations,
                "technical_spec": technical_spec,
                "created_crm_task_id": created_crm_task_id,
                "provider": llm_resp.provider,
                "model_name": llm_resp.model_name,
            }
        )
