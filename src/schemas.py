"""Shared Pydantic v2 contracts, enums, and validators for ITAssist.

All modules across Tasks 1–5 MUST adhere to these shared schemas so Members 1–5
integrate cleanly into ONE unified HybridAssistant engine with strict separation
between structured workflow state (SessionState) and conversational memory
(MemorySnapshot).
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# ---------------------------------------------------------------------------
# Deterministic Regex Constants & Validation Helpers
# ---------------------------------------------------------------------------

EMP_ID_REGEX = re.compile(r"^EMP\d{4}$")
ASSET_TAG_REGEX = re.compile(r"^AST-[A-Z]{2}-\d{4}$")
CITATION_TAG_REGEX = re.compile(r"\[DOC\d{2}#C\d{2}\]")

# Backward-compatible constant aliases
EMPLOYEE_ID_PATTERN = EMP_ID_REGEX
ASSET_TAG_PATTERN = ASSET_TAG_REGEX


def validate_employee_id(value: str) -> str:
    """Validate synthetic employee ID against ^EMP\\d{4}$."""
    cleaned = value.strip()
    if not EMP_ID_REGEX.match(cleaned):
        raise ValueError(
            f"Invalid employee_id '{value}': must match ^EMP\\d{{4}}$ (e.g., EMP1001)."
        )
    return cleaned


def validate_asset_tag(value: str) -> str:
    """Validate synthetic IT asset tag against ^AST-[A-Z]{2}-\\d{4}$."""
    cleaned = value.strip()
    if not ASSET_TAG_REGEX.match(cleaned):
        raise ValueError(
            f"Invalid asset_tag '{value}': must match ^AST-[A-Z]{{2}}-\\d{{4}}$ (e.g., AST-LT-1001)."
        )
    return cleaned


def validate_business_justification(value: str, min_length: int = 10) -> str:
    """Validate non-empty business justification with minimum length."""
    cleaned = value.strip()
    if len(cleaned) < min_length:
        raise ValueError(
            f"Invalid business_justification: must be at least {min_length} non-whitespace characters."
        )
    return cleaned


# ---------------------------------------------------------------------------
# Canonical Enums
# ---------------------------------------------------------------------------


class IntentType(str, Enum):
    """Supported domain intents and deterministic control intents."""

    IT_POLICY_QA = "it_policy_qa"
    HARDWARE_REPLACEMENT_REQUEST = "hardware_replacement_request"
    SOFTWARE_ACCESS_REQUEST = "software_access_request"
    CONFIRM = "confirm"
    DENY = "deny"
    CANCEL = "cancel"
    RESET = "reset"
    GENERAL_FALLBACK = "general_fallback"


class WorkflowState(str, Enum):
    """Unified FSM states across both IT service workflows."""

    IDLE = "IDLE"
    COLLECT_SLOTS = "COLLECT_SLOTS"
    VERIFY_ASSET_AND_ELIGIBILITY = "VERIFY_ASSET_AND_ELIGIBILITY"
    CHECK_ROLE_AND_LICENSE_ELIGIBILITY = "CHECK_ROLE_AND_LICENSE_ELIGIBILITY"
    AWAITING_CONFIRMATION = "AWAITING_CONFIRMATION"
    EXECUTING = "EXECUTING"
    COMPLETED = "COMPLETED"
    CANCELLED = "CANCELLED"
    ESCALATED = "ESCALATED"


class IssueCategory(str, Enum):
    SCREEN_DAMAGE = "screen_damage"
    BATTERY_FAILURE = "battery_failure"
    KEYBOARD_FAULT = "keyboard_fault"
    OS_BOOT_FAILURE = "os_boot_failure"
    THEFT_LOSS = "theft_loss"


class UrgencyLevel(str, Enum):
    STANDARD = "standard"
    URGENT = "urgent"


class AccessTier(str, Enum):
    STANDARD = "standard"
    ELEVATED = "elevated"


class AssistantMode(str, Enum):
    """Task 5 3-configuration ablation modes."""

    RULES_ONLY = "rules_only"
    LLM_CENTRIC = "llm_centric"
    HYBRID = "hybrid"


class RAGMode(str, Enum):
    """Task 3 3-configuration RAG & Memory ablation modes."""

    RAG_ONLY_NO_MEMORY = "rag_only_no_memory"
    MEMORY_ONLY_NO_RAG = "memory_only_no_rag"
    HYBRID_RAG_PLUS_BOUNDED_MEMORY = "hybrid_rag_plus_bounded_memory"
    HYBRID_RAG_MEMORY = "hybrid_rag_plus_bounded_memory"


class ValidationStatus(str, Enum):
    VALID = "valid"
    INVALID = "invalid"
    INCOMPLETE = "incomplete"
    NOT_APPLICABLE = "not_applicable"


# ---------------------------------------------------------------------------
# Slot Schemas (Deterministic Verifier Layer)
# ---------------------------------------------------------------------------


class HardwareReplacementSlots(BaseModel):
    """Deterministic slot schema for hardware_replacement_request."""

    model_config = ConfigDict(extra="forbid")

    employee_id: Optional[str] = None
    asset_tag: Optional[str] = None
    issue_category: Optional[IssueCategory] = None
    urgency: Optional[UrgencyLevel] = None

    @field_validator("employee_id")
    @classmethod
    def _check_employee_id(cls, value: Optional[str]) -> Optional[str]:
        return None if value is None else validate_employee_id(value)

    @field_validator("asset_tag")
    @classmethod
    def _check_asset_tag(cls, value: Optional[str]) -> Optional[str]:
        return None if value is None else validate_asset_tag(value)


class SoftwareAccessSlots(BaseModel):
    """Deterministic slot schema for software_access_request."""

    model_config = ConfigDict(extra="forbid")

    employee_id: Optional[str] = None
    software_name: Optional[str] = None
    access_tier: Optional[AccessTier] = None
    business_justification: Optional[str] = None

    @field_validator("employee_id")
    @classmethod
    def _check_employee_id(cls, value: Optional[str]) -> Optional[str]:
        return None if value is None else validate_employee_id(value)

    @field_validator("business_justification")
    @classmethod
    def _check_justification(cls, value: Optional[str]) -> Optional[str]:
        return None if value is None else validate_business_justification(value)


# ---------------------------------------------------------------------------
# Task 2 Contracts: NLUExtraction, SessionState, TurnLog
# ---------------------------------------------------------------------------


class NLUExtraction(BaseModel):
    """Structured intent and candidate slot extraction output (before validation)."""

    intent: IntentType
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    extracted_slots: Dict[str, Any] = Field(default_factory=dict)
    source: str = "deterministic"  # "deterministic" | "llm_fallback"
    raw_output: Optional[str] = None


class SessionState(BaseModel):
    """Structured workflow state strictly isolated from conversational memory.

    `extra="forbid"` enforces that conversational turns or rolling summaries
    cannot be attached to SessionState. Slots MUST only be mutated after
    deterministic validation succeeds.
    """

    model_config = ConfigDict(extra="forbid")

    session_id: str
    active_workflow: Optional[IntentType] = None
    workflow_state: WorkflowState = WorkflowState.IDLE
    slots: Dict[str, Any] = Field(default_factory=dict)
    verified_record: Optional[Dict[str, Any]] = None
    eligibility_result: Optional[Dict[str, Any]] = None
    pending_confirmation_token: Optional[str] = None
    pending_idempotency_key: Optional[str] = None
    retry_count: int = Field(default=0, ge=0)
    last_ticket_id: Optional[str] = None
    turn_count: int = Field(default=0, ge=0)

    # Convenience property aliases for scaffold/member ergonomics
    @property
    def dialogue_state(self) -> WorkflowState:
        return self.workflow_state

    @dialogue_state.setter
    def dialogue_state(self, value: WorkflowState) -> None:
        self.workflow_state = value

    @property
    def filled_slots(self) -> Dict[str, Any]:
        return self.slots

    @filled_slots.setter
    def filled_slots(self, value: Dict[str, Any]) -> None:
        self.slots = value


# ---------------------------------------------------------------------------
# Task 3 Contracts: DocChunk, RetrievedChunk, MemoryTurn, MemorySnapshot, RAGResponse
# ---------------------------------------------------------------------------


class DocChunk(BaseModel):
    """Immutable provenance unit produced by deterministic document chunking."""

    chunk_id: str  # e.g., "DOC04#C02"
    doc_id: str  # e.g., "DOC04"
    title: str
    section: str
    text: str
    word_count: int = Field(gt=0)
    char_start: int = Field(ge=0)
    char_end: int = Field(gt=0)

    @model_validator(mode="after")
    def _validate_offsets(self) -> "DocChunk":
        if self.char_end <= self.char_start:
            raise ValueError(
                f"char_end ({self.char_end}) must be greater than char_start ({self.char_start})."
            )
        return self

    @property
    def citation_tag(self) -> str:
        return f"[{self.chunk_id}]"


class RetrievedChunk(BaseModel):
    """Ranked hybrid retrieval result wrapping a DocChunk with fusion scores."""

    chunk: DocChunk
    bm25_score: float = 0.0
    dense_score: float = 0.0
    rrf_score: float = 0.0
    rank: int = Field(ge=1)

    @property
    def citation(self) -> str:
        return self.chunk.citation_tag


class MemoryTurn(BaseModel):
    """Single conversational turn stored inside BoundedMemoryManager."""

    turn_id: int = Field(ge=1)
    user_message: str
    assistant_message: str
    intent: str = IntentType.IT_POLICY_QA.value
    topic_keywords: List[str] = Field(default_factory=list)


class MemorySnapshot(BaseModel):
    """Serializable snapshot of bounded conversational memory (isolated from SessionState)."""

    model_config = ConfigDict(extra="forbid")

    window_turns: List[MemoryTurn] = Field(default_factory=list)
    rolling_summary: str = ""
    evicted_turn_ids: List[int] = Field(default_factory=list)
    total_turns_seen: int = Field(default=0, ge=0)


class RAGResponse(BaseModel):
    """Grounded RAG output with retrieval provenance, citation audit, and abstention."""

    raw_query: str
    rewritten_query: str
    was_rewritten: bool = False
    retrieved_chunks: List[RetrievedChunk] = Field(default_factory=list)
    max_dense_score: float = 0.0
    max_bm25_score: float = 0.0
    embedding_backend: str = "unspecified"
    prompt_template_id: str = "untrusted_kb_grounded_v1"
    prompt_used: str = ""
    answer: str
    citations: List[str] = Field(default_factory=list)
    invalid_citations: List[str] = Field(default_factory=list)
    citation_audit_note: Optional[str] = None
    abstained: bool = False
    abstention_reason: Optional[str] = None
    injection_detected: bool = False
    latency_ms: float = Field(default=0.0, ge=0.0)


# ---------------------------------------------------------------------------
# Task 4 Contracts: ToolCallResult, AuditEntry
# ---------------------------------------------------------------------------


class ToolCallResult(BaseModel):
    """Standardized return envelope for all 4 validated local tools."""

    tool_name: str
    success: bool
    data: Dict[str, Any] = Field(default_factory=dict)
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    retries_used: int = Field(default=0, ge=0, le=2)
    confirmation_verified: bool = False
    idempotency_key: Optional[str] = None
    trace_id: Optional[str] = None


class AuditEntry(BaseModel):
    """Immutable audit log row written to SQLite audit_log on every tool call."""

    trace_id: str
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    tool_name: str
    args_hash: str
    status: str
    confirmation_verified: bool = False
    idempotency_key: Optional[str] = None
    error_code: Optional[str] = None


# ---------------------------------------------------------------------------
# Per-Turn Trace & End-to-End Turn Response Contracts
# ---------------------------------------------------------------------------


class TurnLog(BaseModel):
    """Mandatory per-turn structured log emitted by HybridAssistant."""

    session_id: str
    turn_index: int = Field(ge=1)
    user_message: str
    intent: IntentType
    prior_state: WorkflowState
    updated_state: WorkflowState
    filled_slots: Dict[str, Any] = Field(default_factory=dict)
    dialogue_policy: str
    validation_status: ValidationStatus = ValidationStatus.NOT_APPLICABLE
    validation_errors: List[str] = Field(default_factory=list)
    rewritten_query: Optional[str] = None
    citations: List[str] = Field(default_factory=list)
    tool_calls: List[ToolCallResult] = Field(default_factory=list)
    assistant_response: str
    latency_ms: float = Field(default=0.0, ge=0.0)
    agent_steps: int = Field(default=1, ge=0)


class AssistantTurnResponse(BaseModel):
    """Unified end-to-end turn contract returned by HybridAssistant.handle_turn()."""

    session_id: str
    turn_index: int = Field(ge=1)
    assistant_response: str
    turn_log: TurnLog
    session_state: SessionState
    memory_snapshot: Optional[MemorySnapshot] = None
    rag_response: Optional[RAGResponse] = None
    tool_results: List[ToolCallResult] = Field(default_factory=list)
    latency_ms: float = Field(default=0.0, ge=0.0)


# ---------------------------------------------------------------------------
# Backward-Compatible Aliases (preserves scaffold & cross-branch imports)
# ---------------------------------------------------------------------------

Intent = IntentType
DialogueState = WorkflowState
TurnTrace = TurnLog
ToolResult = ToolCallResult
AuditLogEntry = AuditEntry
