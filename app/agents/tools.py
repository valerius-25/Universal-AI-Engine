"""Reusable bounded Function Calling (Tool Loop) runner with RBAC and tenant isolation.

Lets LLMs (Gemini, Groq, OpenAI, OpenRouter, Local Ollama qwen3.5) dynamically invoke
registered Python/DB/RAG tools via native OpenAI-compatible `tools` / `tool_calls`.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.base import AgentExecutionContext
from app.llm.providers import LLMResponse
from app.security.rbac import assert_agent_permission

logger = logging.getLogger(__name__)

ToolHandler = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]


@dataclass
class AgentTool:
    name: str
    description: str
    parameters: dict[str, Any]
    required_permission: str | None
    handler: ToolHandler

    def to_openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass
class ToolLoopResult:
    final_response: LLMResponse
    tool_trace: list[dict[str, Any]] = field(default_factory=list)
    rounds: int = 0


async def run_tool_calling_loop(
    session: AsyncSession,
    ctx: AgentExecutionContext,
    *,
    agent_name: str,
    messages: list[dict[str, Any]],
    tools: list[AgentTool],
    max_rounds: int = 3,
    final_json_mode: bool = True,
) -> ToolLoopResult:
    """Execute a bounded LLM tool-calling loop with per-tool RBAC enforcement.

    Round 1..max_rounds: LLM may call one or more tools; results are fed back as `role="tool"`.
    If the model stops calling tools (or hits max_rounds), returns the final LLMResponse + full trace.
    """
    tools_by_name = {t.name: t for t in tools}
    tool_schemas = [t.to_openai_schema() for t in tools]
    convo: list[dict[str, Any]] = list(messages)
    trace: list[dict[str, Any]] = []
    last_resp: LLMResponse | None = None

    for round_idx in range(1, max_rounds + 1):
        is_last = round_idx == max_rounds
        resp = await ctx.llm_router.complete(
            session,
            tenant_id=ctx.tenant_id,
            agent_name=agent_name,
            task_id=ctx.task_id,
            step_id=ctx.step_id,
            task_type=ctx.task_type,
            messages=convo,
            tools=None if is_last else tool_schemas,
            tool_choice=None if is_last else "auto",
            json_mode=final_json_mode if is_last else False,
            force_local=ctx.force_local,
            local_model_override=ctx.local_model_override,
            parallel_slot=ctx.parallel_slot,
        )
        last_resp = resp

        if not resp.tool_calls or is_last:
            return ToolLoopResult(final_response=resp, tool_trace=trace, rounds=round_idx)

        # Record assistant message containing tool_calls in standard OpenAI format
        # Preserve provider-specific `extra_content` (e.g. Gemini 3.5 thought_signature) when present.
        tc_payloads: list[dict[str, Any]] = []
        for i, tc in enumerate(resp.tool_calls):
            item: dict[str, Any] = {
                "id": tc.get("id") or f"call-{round_idx}-{i}",
                "type": "function",
                "function": {
                    "name": tc.get("name"),
                    "arguments": json.dumps(tc.get("arguments") or {}, ensure_ascii=False),
                },
            }
            if tc.get("extra_content") is not None:
                item["extra_content"] = tc["extra_content"]
            tc_payloads.append(item)
        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": resp.content or None,
            "tool_calls": tc_payloads,
        }
        convo.append(assistant_msg)

        for i, tc in enumerate(resp.tool_calls):
            tc_id = tc.get("id") or f"call-{round_idx}-{i}"
            fn_name = str(tc.get("name") or "")
            args = tc.get("arguments") if isinstance(tc.get("arguments"), dict) else {}
            tool = tools_by_name.get(fn_name)

            if tool is None:
                tool_result: dict[str, Any] = {"error": f"Unknown tool '{fn_name}'"}
                status = "unknown_tool"
            else:
                try:
                    if tool.required_permission:
                        assert_agent_permission(agent_name, tool.required_permission)
                    tool_result = await tool.handler(args)
                    status = "ok"
                except Exception as exc:
                    logger.warning("Tool '%s' failed for agent '%s': %s", fn_name, agent_name, exc)
                    tool_result = {"error": str(exc)}
                    status = "error"

            trace.append(
                {
                    "round": round_idx,
                    "tool_name": fn_name,
                    "arguments": args,
                    "status": status,
                    "result_preview": json.dumps(tool_result, ensure_ascii=False)[:300],
                }
            )
            convo.append(
                {
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "name": fn_name,
                    "content": json.dumps(tool_result, ensure_ascii=False),
                }
            )

    assert last_resp is not None
    return ToolLoopResult(final_response=last_resp, tool_trace=trace, rounds=max_rounds)
