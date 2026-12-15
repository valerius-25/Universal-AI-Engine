"""Support Agent: analyzes inquiries, queries tenant RAG with citations, saves memory, creates CRM task/ТЗ."""

from __future__ import annotations

import json
import re
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.base import (
    AgentExecutionContext,
    AgentStepResult,
    BaseAgent,
    PendingActionProposal,
)
from app.agents.tools import AgentTool, run_tool_calling_loop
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

        if ctx.action == "tool_agent" or bool(ctx.input_data.get("use_tool_calling", False)):
            return await self._execute_with_tool_calling(session, ctx)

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
                    "(use accurate, polite business Armenian when asked in Armenian, or Russian when asked in Russian), keeping JSON keys in English. "
                    "Use ONLY the tenant Knowledge Base below to answer the inquiry. Explicitly reference the KB code/title "
                    "(e.g. KB-01, KB-02, KB-03) and key technical steps/constraints from the retrieved documents "
                    "(such as mapping, webhook logs, sandbox testing, and never making unapproved production changes). "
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

        # Propose or create CRM technical task (idempotent + optional HITL confirmation)
        created_crm_task_id: str | None = None
        require_confirmation = (
            ctx.action == "propose_support_task"
            or bool(ctx.input_data.get("require_task_confirmation", False))
        )
        task_title = str(parsed.get("task_title") or f"Support escalation: {inquiry[:70]}")
        task_desc = technical_spec or f"Customer inquiry: {inquiry}\n\nProposed response: {answer_text}"
        task_priority = urgency if urgency in ("low", "medium", "high", "urgent") else "medium"
        idem_key = str(
            ctx.input_data.get("task_idempotency_key")
            or f"support-task:{ctx.task_id}:{ctx.step_key}"
        )

        if bool(ctx.input_data.get("create_crm_task", True)) and (needs_task or require_confirmation):
            assert_agent_permission(self.name, "crm_tasks:write")
            if require_confirmation:
                proposed_payload = {
                    "customer_id": customer_id,
                    "title": task_title,
                    "description": task_desc,
                    "priority": task_priority,
                    "idempotency_key": idem_key,
                    "citations": [c.get("title") for c in citations],
                }
                return AgentStepResult(
                    output={
                        "session_id": session_id,
                        "category": category,
                        "urgency": urgency,
                        "answer": answer_text,
                        "citations": citations,
                        "technical_spec": technical_spec,
                        "proposed_crm_task": proposed_payload,
                        "created_crm_task_id": None,
                        "provider": llm_resp.provider,
                        "model_name": llm_resp.model_name,
                    },
                    pending_action=PendingActionProposal(
                        action_type="create_support_task",
                        summary=f"Approve creating technical support task: '{task_title}' (no production changes applied yet).",
                        payload=proposed_payload,
                    ),
                )

            existing_task = (
                await session.execute(
                    select(CRMTask).where(
                        CRMTask.tenant_id == ctx.tenant_id,
                        CRMTask.idempotency_key == idem_key,
                    )
                )
            ).scalar_one_or_none()
            if existing_task is not None:
                created_crm_task_id = existing_task.id
            else:
                crm_task = CRMTask(
                    tenant_id=ctx.tenant_id,
                    customer_id=customer_id,
                    title=task_title,
                    description=task_desc,
                    priority=task_priority,
                    status="open",
                    created_by_agent=self.name,
                    idempotency_key=idem_key,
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

    async def _execute_with_tool_calling(
        self,
        session: AsyncSession,
        ctx: AgentExecutionContext,
    ) -> AgentStepResult:
        """Agentic Function Calling loop: LLM dynamically invokes `search_knowledge_base` and `propose_technical_task`."""
        inquiry = str(ctx.input_data.get("message") or ctx.task_input.get("message") or ctx.goal)
        session_id = str(ctx.input_data.get("session_id") or ctx.task_input.get("session_id") or f"support-{ctx.task_id}")
        customer_id = ctx.input_data.get("customer_id") or ctx.task_input.get("customer_id")
        idem_key = str(ctx.input_data.get("task_idempotency_key") or f"support-tool:{ctx.task_id}:{ctx.step_key}")

        collected_citations: list[dict[str, Any]] = []
        proposed_task_holder: dict[str, Any] = {}

        async def _tool_search_kb(args: dict[str, Any]) -> dict[str, Any]:
            q = str(args.get("query") or inquiry)
            k = max(1, min(int(args.get("top_k", 3)), 6))
            chunks = await self.rag.search_chunks(session, tenant_id=ctx.tenant_id, query=q, top_k=k)
            cites = [c.to_citation() for c in chunks]
            collected_citations.clear()
            collected_citations.extend(cites)
            return {
                "matches": [
                    {"title": c.title, "source": c.source, "score": round(c.score, 4), "content": c.content}
                    for c in chunks
                ]
            }

        async def _tool_propose_task(args: dict[str, Any]) -> dict[str, Any]:
            proposed_task_holder["task"] = {
                "customer_id": customer_id,
                "title": str(args.get("title") or f"Support task: {inquiry[:60]}"),
                "description": str(args.get("description") or inquiry),
                "priority": str(args.get("priority") or "high"),
                "idempotency_key": idem_key,
            }
            return {"status": "queued_for_human_approval", "message": "Technical task staged for HITL confirmation."}

        tools = [
            AgentTool(
                name="search_knowledge_base",
                description="Search the tenant-isolated RAG knowledge base for troubleshooting articles and policies.",
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Search query with key technical terms"},
                        "top_k": {"type": "integer", "description": "Number of top documents to retrieve (1-5)"},
                    },
                    "required": ["query"],
                },
                required_permission="rag:read",
                handler=_tool_search_kb,
            ),
            AgentTool(
                name="propose_technical_task",
                description="Propose a technical CRM task for human approval (HITL) without modifying production yet.",
                parameters={
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "description": {"type": "string"},
                        "priority": {"type": "string", "enum": ["low", "medium", "high", "urgent"]},
                    },
                    "required": ["title", "description", "priority"],
                },
                required_permission="crm_tasks:write",
                handler=_tool_propose_task,
            ),
        ]

        loop_res = await run_tool_calling_loop(
            session,
            ctx,
            agent_name=self.name,
            max_rounds=3,
            final_json_mode=True,
            tools=tools,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a Technical Support AI Agent fluent in Armenian (հայերեն), Russian, and English. "
                        "FIRST call `search_knowledge_base` to find the exact KB article, THEN call `propose_technical_task` "
                        "if engineering follow-up is needed, and FINALLY return JSON with keys: answer, urgency, technical_spec "
                        "in the same language as the customer's inquiry, citing the exact KB source."
                    ),
                },
                {"role": "user", "content": inquiry},
            ],
        )
        parsed = _parse_json_safely(loop_res.final_response.content)
        answer_text = str(parsed.get("answer") or loop_res.final_response.content)
        tech_spec = str(parsed.get("technical_spec") or (proposed_task_holder.get("task") or {}).get("description") or "")

        await self.rag.save_message(session, tenant_id=ctx.tenant_id, session_id=session_id, role="user", content=inquiry, task_id=ctx.task_id)
        await self.rag.save_message(
            session,
            tenant_id=ctx.tenant_id,
            session_id=session_id,
            role="assistant",
            content=answer_text,
            task_id=ctx.task_id,
            metadata={"citations": collected_citations, "tool_trace": loop_res.tool_trace},
        )

        output = {
            "session_id": session_id,
            "answer": answer_text,
            "citations": collected_citations,
            "technical_spec": tech_spec,
            "tool_calling_enabled": True,
            "tool_rounds": loop_res.rounds,
            "tool_trace": loop_res.tool_trace,
            "provider": loop_res.final_response.provider,
            "model_name": loop_res.final_response.model_name,
        }

        staged = proposed_task_holder.get("task")
        if staged or bool(ctx.input_data.get("require_task_confirmation", True)):
            payload = staged or {
                "customer_id": customer_id,
                "title": f"Support technical task: {inquiry[:65]}",
                "description": tech_spec or answer_text,
                "priority": str(parsed.get("urgency") or "high"),
                "idempotency_key": idem_key,
            }
            output["proposed_crm_task"] = payload
            return AgentStepResult(
                output=output,
                pending_action=PendingActionProposal(
                    action_type="create_support_task",
                    summary=f"Approve technical support task '{payload['title']}' proposed via Function Calling.",
                    payload=payload,
                ),
            )
        return AgentStepResult(output=output)

    async def execute_approved_action(
        self,
        session: AsyncSession,
        *,
        tenant_id: str,
        user_id: str | None,
        action_type: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        assert_agent_permission(self.name, "crm_tasks:write")
        if action_type == "create_support_task":
            idem_key = payload.get("idempotency_key")
            if idem_key:
                existing = (
                    await session.execute(
                        select(CRMTask).where(
                            CRMTask.tenant_id == tenant_id,
                            CRMTask.idempotency_key == idem_key,
                        )
                    )
                ).scalar_one_or_none()
                if existing is not None:
                    return {
                        "crm_task_id": existing.id,
                        "title": existing.title,
                        "deduplicated": True,
                    }
            row = CRMTask(
                tenant_id=tenant_id,
                customer_id=payload.get("customer_id"),
                title=str(payload.get("title") or "Technical Support Task"),
                description=payload.get("description"),
                priority=str(payload.get("priority") or "medium"),
                status="open",
                created_by_agent=self.name,
                idempotency_key=idem_key,
            )
            session.add(row)
            await session.flush()
            await record_audit_log(
                session,
                tenant_id=tenant_id,
                user_id=user_id,
                actor_type="agent",
                action="crm.support_task_created_via_hitl",
                resource_type="crm_task",
                resource_id=row.id,
                details={"title": row.title, "priority": row.priority},
            )
            return {"crm_task_id": row.id, "title": row.title, "deduplicated": False}

        return await super().execute_approved_action(
            session, tenant_id=tenant_id, user_id=user_id, action_type=action_type, payload=payload
        )
