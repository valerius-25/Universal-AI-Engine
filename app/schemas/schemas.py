"""Pydantic v2 request and response schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field


# ---------------------------------------------------------------------------
# Tasks & DAG Orchestrator
# ---------------------------------------------------------------------------


class TaskStepSpecIn(BaseModel):
    step_key: str = Field(..., min_length=1, max_length=64)
    agent_name: str = Field(..., min_length=1, max_length=64)
    action: str = Field(default="execute", max_length=128)
    depends_on: list[str] = Field(default_factory=list)
    input_data: dict[str, Any] = Field(default_factory=dict)
    max_retries: int = Field(default=1, ge=0, le=5)
    timeout_seconds: float = Field(default=45.0, gt=0.1, le=300.0)
    requires_confirmation: bool = False


class TaskCreateRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=255)
    goal: str = Field(..., min_length=1)
    task_type: str = Field(default="custom_dag", max_length=64)
    input_payload: dict[str, Any] = Field(default_factory=dict)
    steps: list[TaskStepSpecIn] | None = None
    max_steps: int | None = Field(default=None, ge=1, le=50)
    execute_immediately: bool = True
    run_in_background: bool = Field(
        default=False,
        description="If true, schedules DAG asynchronously and immediately returns HTTP 202 Accepted. Poll GET /tasks/{id} for progress.",
    )
    force_local_model: bool = Field(
        default=False,
        description="Admin-only flag: route this task directly to the local Ollama model (e.g. qwen3.5:4b).",
    )
    local_model: str | None = Field(
        default=None,
        description="Optional specific local Ollama model name when force_local_model=true.",
    )


class TaskResumeRequest(BaseModel):
    override_step_inputs: dict[str, dict[str, Any]] | None = None
    run_in_background: bool = False


class TaskStepResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    order_index: int
    step_key: str
    agent_name: str
    action: str
    depends_on: list[str]
    input_data: dict[str, Any]
    output_data: dict[str, Any] | None
    status: str
    retry_count: int
    max_retries: int
    timeout_seconds: float
    requires_confirmation: bool
    error_message: str | None
    started_at: datetime | None
    completed_at: datetime | None


class TaskResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    tenant_id: str
    title: str
    goal: str
    task_type: str
    status: str
    input_payload: dict[str, Any]
    result_payload: dict[str, Any] | None
    error_message: str | None
    max_steps: int
    idempotency_key: str | None
    created_at: datetime
    updated_at: datetime
    completed_at: datetime | None
    steps: list[TaskStepResponse] = Field(default_factory=list)

    @computed_field
    @property
    def total_steps(self) -> int:
        return len(self.steps)

    @computed_field
    @property
    def completed_steps(self) -> int:
        return sum(1 for s in self.steps if s.status == "completed")

    @computed_field
    @property
    def progress_pct(self) -> float:
        if not self.steps:
            return 0.0
        return round((self.completed_steps / len(self.steps)) * 100.0, 1)


# ---------------------------------------------------------------------------
# HITL Pending Actions
# ---------------------------------------------------------------------------


class ActionDecisionRequest(BaseModel):
    decision: Literal["approve", "reject"]
    comment: str | None = None


class PendingActionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    tenant_id: str
    task_id: str
    step_id: str
    action_type: str
    agent_name: str
    summary: str
    payload: dict[str, Any]
    status: str
    decided_by_user_id: str | None
    decision_comment: str | None
    created_at: datetime
    decided_at: datetime | None


class ActionDecisionResponse(BaseModel):
    action: PendingActionResponse
    task: TaskResponse


# ---------------------------------------------------------------------------
# Model Routing Configs
# ---------------------------------------------------------------------------


class RoutingConfigUpsertRequest(BaseModel):
    agent_name: str = Field(..., min_length=1, max_length=64)
    task_type: str | None = Field(default=None, max_length=64)
    primary_provider: str = Field(default="openai_compatible", max_length=64)
    primary_model: str = Field(default="gemini-3.5-flash-lite", max_length=128)
    fallback_provider: str | None = Field(default="ollama", max_length=64)
    fallback_model: str | None = Field(default="qwen3.5:4b", max_length=128)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1200, ge=64, le=16000)
    timeout_seconds: float = Field(default=30.0, gt=0.5, le=300.0)
    max_retries: int = Field(default=1, ge=0, le=5)
    is_active: bool = True


class RoutingModeSwitchRequest(BaseModel):
    mode: Literal["cloud_first", "force_local"] = Field(
        ...,
        description="Admin switch: 'cloud_first' (Global -> Backups -> Local emergency) or 'force_local' (Ollama directly).",
    )
    local_model: str | None = Field(default=None, max_length=128)
    cloud_model: str | None = Field(default=None, max_length=128)


class RoutingConfigResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    tenant_id: str
    agent_name: str
    task_type: str | None
    primary_provider: str
    primary_model: str
    fallback_provider: str | None
    fallback_model: str | None
    temperature: float
    max_tokens: int
    timeout_seconds: float
    max_retries: int
    is_active: bool
    updated_at: datetime


# ---------------------------------------------------------------------------
# RAG & Conversation Memory
# ---------------------------------------------------------------------------


class DocumentIngestRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=255)
    content: str = Field(..., min_length=1)
    source: str = Field(default="manual", max_length=255)
    doc_type: str = Field(default="text", max_length=64)
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    tenant_id: str
    title: str
    source: str
    doc_type: str
    metadata_json: dict[str, Any]
    created_at: datetime
    chunks_created: int | None = None


class RAGQueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    session_id: str = Field(default="default", max_length=128)
    top_k: int = Field(default=4, ge=1, le=20)
    agent_name: str = Field(default="support", max_length=64)
    force_local_model: bool = False
    local_model: str | None = None


class RAGQueryResponse(BaseModel):
    session_id: str
    question: str
    answer: str
    citations: list[dict[str, Any]]
    provider: str
    model_name: str
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    execution_time_ms: int = 0
    estimated_cost: float = 0.0


class ConversationMessageResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    tenant_id: str
    session_id: str
    task_id: str | None
    role: str
    content: str
    metadata_json: dict[str, Any]
    created_at: datetime


# ---------------------------------------------------------------------------
# CRM Entities
# ---------------------------------------------------------------------------


class CustomerCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    industry: str | None = None
    email: str | None = None
    phone: str | None = None
    website: str | None = None
    country: str | None = None
    city: str | None = None
    status: str = "active"
    notes: str | None = None


class CustomerUpdate(BaseModel):
    name: str | None = None
    industry: str | None = None
    email: str | None = None
    phone: str | None = None
    website: str | None = None
    country: str | None = None
    city: str | None = None
    status: str | None = None
    notes: str | None = None


class CustomerResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    tenant_id: str
    name: str
    industry: str | None
    email: str | None
    phone: str | None
    website: str | None
    country: str | None
    city: str | None
    status: str
    notes: str | None
    created_at: datetime


class LeadCreate(BaseModel):
    company_name: str = Field(..., min_length=1, max_length=255)
    external_id: str | None = None
    customer_id: str | None = None
    contact_name: str | None = None
    industry: str | None = None
    service: str | None = None
    email: str | None = None
    phone: str | None = None
    website: str | None = None
    city: str | None = None
    source: str = "manual"
    status: str = "new"
    score: int = Field(default=0, ge=0, le=100)
    estimated_amount: float = Field(default=0.0, ge=0.0)
    last_contacted_at: datetime | None = None
    notes: str | None = None


class LeadUpdate(BaseModel):
    status: str | None = None
    score: int | None = Field(default=None, ge=0, le=100)
    estimated_amount: float | None = Field(default=None, ge=0.0)
    last_contacted_at: datetime | None = None
    notes: str | None = None
    contact_name: str | None = None


class LeadResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    tenant_id: str
    external_id: str | None
    customer_id: str | None
    company_name: str
    contact_name: str | None
    industry: str | None
    service: str | None
    email: str | None
    phone: str | None
    website: str | None
    city: str | None
    source: str
    status: str
    score: int
    estimated_amount: float
    last_contacted_at: datetime | None
    notes: str | None
    idempotency_key: str | None
    created_at: datetime


class DealCreate(BaseModel):
    title: str = Field(..., min_length=1, max_length=255)
    customer_id: str | None = None
    lead_id: str | None = None
    stage: str = "discovery"
    amount: float = Field(default=0.0, ge=0.0)
    currency: str = "USD"
    probability: int = Field(default=20, ge=0, le=100)
    notes: str | None = None


class DealUpdate(BaseModel):
    title: str | None = None
    stage: str | None = None
    amount: float | None = Field(default=None, ge=0.0)
    probability: int | None = Field(default=None, ge=0, le=100)
    notes: str | None = None


class DealResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    tenant_id: str
    customer_id: str | None
    lead_id: str | None
    title: str
    stage: str
    amount: float
    currency: str
    probability: int
    owner_user_id: str | None
    notes: str | None
    idempotency_key: str | None
    created_at: datetime


class CRMTaskCreate(BaseModel):
    title: str = Field(..., min_length=1, max_length=255)
    description: str | None = None
    customer_id: str | None = None
    lead_id: str | None = None
    deal_id: str | None = None
    priority: str = "medium"
    status: str = "open"
    due_date: datetime | None = None


class CRMTaskUpdate(BaseModel):
    status: str | None = None
    priority: str | None = None
    description: str | None = None


class CRMTaskResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    tenant_id: str
    customer_id: str | None
    lead_id: str | None
    deal_id: str | None
    title: str
    description: str | None
    priority: str
    status: str
    due_date: datetime | None
    created_by_agent: str | None
    idempotency_key: str | None = None
    created_at: datetime


class MessageCreate(BaseModel):
    customer_id: str | None = None
    lead_id: str | None = None
    channel: str = "email"
    direction: str = "inbound"
    sender: str | None = None
    subject: str | None = None
    body: str = Field(..., min_length=1)
    sentiment: str | None = None


class MessageResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    tenant_id: str
    customer_id: str | None
    lead_id: str | None
    channel: str
    direction: str
    sender: str | None
    subject: str | None
    body: str
    sentiment: str | None
    created_at: datetime


class SalesHistoryCreate(BaseModel):
    external_id: str | None = None
    customer_id: str | None = None
    deal_id: str | None = None
    product_name: str = Field(..., min_length=1, max_length=255)
    category: str = "general"
    status: str = "won"
    quantity: int = Field(default=1, ge=1)
    unit_price: float = Field(..., ge=0.0)
    total_amount: float | None = Field(default=None, ge=0.0)
    currency: str = "USD"
    sale_date: datetime | None = None
    region: str | None = None


class SalesHistoryResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    tenant_id: str
    external_id: str | None
    customer_id: str | None
    deal_id: str | None
    product_name: str
    category: str
    status: str
    quantity: int
    unit_price: float
    total_amount: float
    currency: str
    sale_date: datetime
    region: str | None
    created_at: datetime


class AuditLogResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    tenant_id: str
    user_id: str | None
    actor_type: str
    action: str
    resource_type: str
    resource_id: str | None
    details: dict[str, Any]
    ip_address: str | None
    created_at: datetime
