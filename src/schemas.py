"""Shared Pydantic v2 contracts, enums, and validators for ITAssist.

All modules across Tasks 1–5 MUST adhere to these schemas to guarantee
a single unified HybridAssistant architecture with strict separation
between structured workflow state (SessionState) and conversational memory.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator

EMPLOYEE_ID_PATTERN = re.compile(r"^EMP\d{4}$")
ASSET_TAG_PATTERN = re.compile(r"^AST-[A-Z]{2}-\d{4}$")


class Intent(str, Enum):
    """Supported domain and deterministic control intents."""

    IT_POLICY_QA = "it_policy_qa"
    HARDWARE_REPLACEMENT_REQUEST = "hardware_replacement_request"
    SOFTWARE_ACCESS_REQUEST = "software_access_request"
    CONFIRM = "confirm"
    DENY = "deny"
    CANCEL = "cancel"
    RESET = "reset"
    GENERAL_FALLBACK = "general_fallback"


class DialogueState(str, Enum):
    """Unified FSM states across both service workflows."""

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


class ValidationStatus(str, Enum):
    VALID = "valid"
    INVALID = "invalid"
    INCOMPLETE = "incomplete"
    NOT_APPLICABLE = "not_applicable"


class HardwareReplacementSlots(BaseModel):
    """Deterministic slot schema for hardware_replacement_request."""

    employee_id: Optional[str] = None
    asset_tag: Optional[str] = None
    issue_category: Optional[IssueCategory] = None
    urgency: Optional[UrgencyLevel] = None

    @field_validator("employee_id")
    @classmethod
    def validate_employee_id(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return value
        if not EMPLOYEE_ID_PATTERN.match(value):
            raise ValueError(
                f"Invalid employee_id '{value}': must match ^EMP\\d{{4}}$ (e.g., EMP1001)."
            )
        return value

    @field_validator("asset_tag")
    @classmethod
    def validate_asset_tag(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return value
        if not ASSET_TAG_PATTERN.match(value):
            raise ValueError(
                f"Invalid asset_tag '{value}': must match ^AST-[A-Z]{{2}}-\\d{{4}}$ (e.g., AST-LT-1001)."
            )
        return value


class SoftwareAccessSlots(BaseModel):
    """Deterministic slot schema for software_access_request."""

    employee_id: Optional[str] = None
    software_name: Optional[str] = None
    access_tier: Optional[AccessTier] = None
    business_justification: Optional[str] = None

    @field_validator("employee_id")
    @classmethod
    def validate_employee_id(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return value
        if not EMPLOYEE_ID_PATTERN.match(value):
            raise ValueError(
                f"Invalid employee_id '{value}': must match ^EMP\\d{{4}}$ (e.g., EMP1001)."
            )
        return value

    @field_validator("business_justification")
    @classmethod
    def validate_justification(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return value
        cleaned = value.strip()
        if len(cleaned) < 10:
            raise ValueError(
                "Invalid business_justification: must be at least 10 non-whitespace characters."
            )
        return cleaned


class SessionState(BaseModel):
    """Structured workflow state isolated from conversational BoundedMemory.

    Slots MUST only be mutated after deterministic validation passes.
    """

    session_id: str
    active_workflow: Optional[Intent] = None
    dialogue_state: DialogueState = DialogueState.IDLE
    filled_slots: Dict[str, Any] = Field(default_factory=dict)
    verified_record: Optional[Dict[str, Any]] = None
    eligibility_result: Optional[Dict[str, Any]] = None
    pending_confirmation_token: Optional[str] = None
    pending_idempotency_key: Optional[str] = None
    retry_count: int = 0
    last_ticket_id: Optional[str] = None
    turn_count: int = 0


class RetrievedChunk(BaseModel):
    """Single retrieved policy/KB chunk with full provenance and scores."""

    doc_id: str
    chunk_id: str
    source_path: str
    text: str
    bm25_score: float = 0.0
    dense_score: float = 0.0
    rrf_score: float = 0.0

    @property
    def citation(self) -> str:
        return f"[{self.doc_id}#{self.chunk_id}]"


class RAGResponse(BaseModel):
    """Grounded RAG answer with inline citations and abstention flag."""

    original_query: str
    rewritten_query: str
    answer: str
    citations: List[str] = Field(default_factory=list)
    retrieved_chunks: List[RetrievedChunk] = Field(default_factory=list)
    abstained: bool = False
    injection_detected: bool = False


class ToolResult(BaseModel):
    """Standardized return envelope for all 4 local tools."""

    tool_name: str
    success: bool
    data: Dict[str, Any] = Field(default_factory=dict)
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    retries_used: int = 0
    confirmation_verified: bool = False
    idempotency_key: Optional[str] = None
    trace_id: Optional[str] = None


class AuditLogEntry(BaseModel):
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


class TurnTrace(BaseModel):
    """Mandatory per-turn structured trace logged by HybridAssistant."""

    session_id: str
    turn_index: int
    user_message: str
    intent: Intent
    prior_state: DialogueState
    updated_state: DialogueState
    filled_slots: Dict[str, Any] = Field(default_factory=dict)
    dialogue_policy: str
    validation_status: ValidationStatus = ValidationStatus.NOT_APPLICABLE
    validation_errors: List[str] = Field(default_factory=list)
    rewritten_query: Optional[str] = None
    citations: List[str] = Field(default_factory=list)
    tool_calls: List[ToolResult] = Field(default_factory=list)
    assistant_response: str
    latency_ms: float = 0.0
    agent_steps: int = 1
