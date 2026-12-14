"""Deterministic FSM Dialogue Controller & Slot Validation Gate (Task 2 — Member 2).

Implements `DialogueController` satisfying `DialogueControllerProtocol` in
`src/assistant.py`:
- Two stateful IT workflows: `hardware_replacement_request` and `software_access_request`
- Priority deterministic control intent intercept (`confirm`, `deny`, `cancel`, `reset`)
- Hybrid NLU (LLM JSON extraction + deterministic regex/keyword fallback for Rules-Only)
- Strict deterministic Pydantic/regex/enum/catalog validation gate (never mutates
  `SessionState.slots` on rejected inputs)
- Mid-workflow slot correction (invalidates pending confirmation token)
- Mid-workflow `it_policy_qa` interruption bridge (preserves active workflow & slots
  so `HybridAssistant` serves grounded RAG and resumes seamlessly)
"""

from __future__ import annotations

import hashlib
import inspect
import json
import re
import sqlite3
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.llm_client import BaseLLMClient
from src.schemas import (
    AccessTier,
    IntentType,
    IssueCategory,
    NLUExtraction,
    SessionState,
    ToolCallResult,
    UrgencyLevel,
    ValidationStatus,
    WorkflowState,
    validate_asset_tag,
    validate_business_justification,
    validate_employee_id,
)

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "structured" / "it_helpdesk.db"

REQUIRED_SLOTS_BY_WORKFLOW: Dict[IntentType, List[str]] = {
    IntentType.HARDWARE_REPLACEMENT_REQUEST: [
        "employee_id",
        "asset_tag",
        "issue_category",
        "urgency",
    ],
    IntentType.SOFTWARE_ACCESS_REQUEST: [
        "employee_id",
        "software_name",
        "access_tier",
        "business_justification",
    ],
}

DEFAULT_SOFTWARE_CATALOG: List[str] = [
    "JetBrains_AllProducts",
    "Figma_Pro",
    "Tableau_Creator",
    "Docker_Business",
    "VPN_SplitTunnel",
    "Datadog_Pro",
    "Postman_Enterprise",
    "Jira_Admin_Addon",
    "Adobe_Creative_Cloud",
    "SAP_Analytics_Cloud",
    "Workday_Reporting_Pro",
    "Salesforce_Enterprise",
]

# Deterministic patterns
_EMP_FIND_RE = re.compile(r"\b(EMP\d{2,6})\b", re.IGNORECASE)
_ASSET_FIND_RE = re.compile(r"\b(AST-[A-Za-z0-9-]+)\b", re.IGNORECASE)

_CONFIRM_PHRASES = {
    "yes",
    "y",
    "confirm",
    "confirmed",
    "yes confirm",
    "yes please",
    "proceed",
    "go ahead",
    "approve",
    "submit",
    "sure",
    "ok",
    "okay",
    "yep",
}
_DENY_PHRASES = {
    "no",
    "n",
    "deny",
    "no thanks",
    "do not proceed",
    "don't proceed",
    "decline",
    "reject",
    "nope",
    "stop",
}
_CANCEL_PATTERNS = re.compile(
    r"\b(cancel|abort|never\s*mind|drop\s+this|cancel\s+(?:the\s+)?request)\b",
    re.IGNORECASE,
)
_RESET_PATTERNS = re.compile(
    r"\b(reset|start\s+over|clear\s+session|restart)\b",
    re.IGNORECASE,
)
_POLICY_QUESTION_PATTERNS = re.compile(
    r"(\?|\b(policy|policies|how\s+long|what\s+is\s+the|what\s+are\s+the|"
    r"sla|loaner|warranty|chargeback|refresh\s+cycle|bitlocker|filevault|"
    r"byod|mdm|mfa|fido2|recertification|offboarding|troubleshooting|"
    r"am\s+i\s+eligible|who\s+is\s+eligible|wait,)\b)",
    re.IGNORECASE,
)

_ISSUE_KEYWORDS: Dict[IssueCategory, Tuple[str, ...]] = {
    IssueCategory.SCREEN_DAMAGE: ("screen", "cracked", "display", "lcd", "shattered", "screen_damage"),
    IssueCategory.BATTERY_FAILURE: ("battery", "swollen", "drain", "charging", "battery_failure"),
    IssueCategory.KEYBOARD_FAULT: ("keyboard", "keys", "keycap", "typing", "keyboard_fault"),
    IssueCategory.OS_BOOT_FAILURE: ("boot", "bsod", "won't start", "wont start", "startup", "os_boot_failure"),
    IssueCategory.THEFT_LOSS: ("stolen", "theft", "lost", "missing laptop", "theft_loss"),
}

_HARDWARE_INTENT_KEYWORDS = (
    "replace",
    "replacement",
    "broken laptop",
    "laptop",
    "monitor",
    "screen",
    "battery",
    "keyboard",
    "boot failure",
    "stolen",
    "hardware",
)
_SOFTWARE_INTENT_KEYWORDS = (
    "software",
    "license",
    "access to",
    "install",
    "jetbrains",
    "figma",
    "tableau",
    "docker",
    "vpn_splittunnel",
    "split-tunnel",
    "split tunnel",
    "datadog",
    "postman",
    "salesforce",
)

_SLOT_PROMPTS: Dict[str, str] = {
    "employee_id": "your employee ID (format `EMP1001`)",
    "asset_tag": "the corporate asset tag (format `AST-LP-2041`)",
    "issue_category": (
        "the hardware issue category (`screen_damage`, `battery_failure`, "
        "`keyboard_fault`, `os_boot_failure`, or `theft_loss`)"
    ),
    "urgency": "the urgency level (`standard` or `urgent`)",
    "software_name": "the software SKU name from the enterprise catalog (e.g., `Figma_Pro`, `Docker_Business`, `JetBrains_AllProducts`, `Tableau_Creator`, `VPN_SplitTunnel`)",
    "access_tier": "the requested access tier (`standard` or `elevated`)",
    "business_justification": "a brief business justification (at least 10 characters)",
}


class DialogueController:
    """Deterministic FSM planner & slot validation verifier for ITAssist."""

    def __init__(
        self,
        db_path: Optional[Path | str] = DEFAULT_DB_PATH,
        valid_software_names: Optional[List[str]] = None,
    ) -> None:
        self.db_path: Optional[Path] = Path(db_path) if db_path is not None else None
        self._software_lookup: Dict[str, str] = {}
        self._load_software_catalog(valid_software_names)

    def _load_software_catalog(self, explicit_names: Optional[List[str]]) -> None:
        names: List[str] = list(explicit_names or [])
        if not names and self.db_path is not None and self.db_path.exists():
            try:
                with sqlite3.connect(self.db_path) as conn:
                    rows = conn.execute("SELECT software_name FROM software_catalog").fetchall()
                    names = [str(r[0]) for r in rows]
            except sqlite3.Error:
                names = []
        if not names:
            names = list(DEFAULT_SOFTWARE_CATALOG)

        self._software_lookup = {}
        for sku in names:
            self._software_lookup[sku.lower()] = sku
            self._software_lookup[sku.lower().replace("_", " ")] = sku
            self._software_lookup[sku.lower().replace("_", "-")] = sku

    @property
    def valid_software_names(self) -> set[str]:
        return set(self._software_lookup.values())

    # ------------------------------------------------------------------
    # FSM Transition Table (Task 2 Notebook Reporting)
    # ------------------------------------------------------------------

    @staticmethod
    def get_transition_table() -> List[Dict[str, str]]:
        """Return canonical FSM state transition table for both IT workflows."""
        return [
            {
                "workflow": "both",
                "from_state": WorkflowState.IDLE.value,
                "trigger": "intent in {hardware_replacement_request, software_access_request}",
                "guard": "slots incomplete or validation pending",
                "to_state": WorkflowState.COLLECT_SLOTS.value,
                "action": "Set active_workflow; validate any initial slots; prompt for missing slots.",
            },
            {
                "workflow": "both",
                "from_state": WorkflowState.IDLE.value,
                "trigger": "intent == it_policy_qa",
                "guard": "none",
                "to_state": WorkflowState.IDLE.value,
                "action": "Delegate to HybridRAGEngine without mutating SessionState.slots.",
            },
            {
                "workflow": "both",
                "from_state": WorkflowState.COLLECT_SLOTS.value,
                "trigger": "user provides candidate slot(s)",
                "guard": "deterministic validation FAILS",
                "to_state": WorkflowState.COLLECT_SLOTS.value,
                "action": "Reject mutation (slots unchanged); return targeted validation error prompt.",
            },
            {
                "workflow": "both",
                "from_state": WorkflowState.COLLECT_SLOTS.value,
                "trigger": "intent == it_policy_qa (mid-workflow interruption)",
                "guard": "active_workflow is set",
                "to_state": WorkflowState.COLLECT_SLOTS.value,
                "action": "Preserve active_workflow and slots; serve RAG answer; resume on next turn.",
            },
            {
                "workflow": "hardware_replacement_request",
                "from_state": WorkflowState.COLLECT_SLOTS.value,
                "trigger": "all 4 required hardware slots valid",
                "guard": "missing_slots == []",
                "to_state": WorkflowState.VERIFY_ASSET_AND_ELIGIBILITY.value,
                "action": "Verify employee/asset ownership & warranty; compute cost & approval tier.",
            },
            {
                "workflow": "software_access_request",
                "from_state": WorkflowState.COLLECT_SLOTS.value,
                "trigger": "all 4 required software slots valid",
                "guard": "missing_slots == []",
                "to_state": WorkflowState.CHECK_ROLE_AND_LICENSE_ELIGIBILITY.value,
                "action": "Verify employee band/department & SKU seats; compute cost & approval tier.",
            },
            {
                "workflow": "both",
                "from_state": "VERIFY_ELIGIBILITY",
                "trigger": "eligibility check passes",
                "guard": "approval_tier != denied",
                "to_state": WorkflowState.AWAITING_CONFIRMATION.value,
                "action": "Mint one-time confirmation_token & idempotency_key; request explicit confirm.",
            },
            {
                "workflow": "both",
                "from_state": "VERIFY_ELIGIBILITY",
                "trigger": "eligibility denied or employee offboarding",
                "guard": "approval_tier == denied",
                "to_state": WorkflowState.ESCALATED.value,
                "action": "Block ticket creation; explain policy denial / escalation path.",
            },
            {
                "workflow": "both",
                "from_state": WorkflowState.AWAITING_CONFIRMATION.value,
                "trigger": "user corrects a slot mid-flow",
                "guard": "new slot passes deterministic validation",
                "to_state": WorkflowState.AWAITING_CONFIRMATION.value,
                "action": "Invalidate old confirmation_token; re-verify eligibility; mint fresh token.",
            },
            {
                "workflow": "both",
                "from_state": WorkflowState.AWAITING_CONFIRMATION.value,
                "trigger": "intent == it_policy_qa (mid-workflow interruption)",
                "guard": "pending_confirmation_token is active",
                "to_state": WorkflowState.AWAITING_CONFIRMATION.value,
                "action": "Preserve slots & pending token; serve RAG answer; await confirmation.",
            },
            {
                "workflow": "both",
                "from_state": WorkflowState.AWAITING_CONFIRMATION.value,
                "trigger": "control intent == confirm",
                "guard": "pending_confirmation_token is valid",
                "to_state": WorkflowState.COMPLETED.value,
                "action": "Transition via EXECUTING -> call create_it_ticket -> consume token -> COMPLETED.",
            },
            {
                "workflow": "both",
                "from_state": WorkflowState.AWAITING_CONFIRMATION.value,
                "trigger": "control intent in {deny, cancel}",
                "guard": "none",
                "to_state": WorkflowState.CANCELLED.value,
                "action": "Invalidate confirmation_token; zero DB mutations; transition to CANCELLED.",
            },
            {
                "workflow": "both",
                "from_state": "ANY",
                "trigger": "control intent == reset",
                "guard": "none",
                "to_state": WorkflowState.IDLE.value,
                "action": "Clear active_workflow, slots, and tokens; return to IDLE.",
            },
        ]

    # ------------------------------------------------------------------
    # Priority Control Intent Intercept
    # ------------------------------------------------------------------

    def intercept_control_intent(
        self,
        user_message: str,
        current_state: WorkflowState = WorkflowState.IDLE,
    ) -> Optional[IntentType]:
        """Deterministically detect control intents before any LLM routing."""
        cleaned = user_message.strip().lower().rstrip(".!")
        if not cleaned:
            return IntentType.GENERAL_FALLBACK
        if _RESET_PATTERNS.search(cleaned):
            return IntentType.RESET
        if _CANCEL_PATTERNS.search(cleaned):
            return IntentType.CANCEL
        if current_state == WorkflowState.AWAITING_CONFIRMATION:
            if cleaned in _CONFIRM_PHRASES or cleaned.startswith("yes, confirm") or cleaned.startswith("yes, please proceed"):
                return IntentType.CONFIRM
            if cleaned in _DENY_PHRASES or cleaned.startswith("no, ") or cleaned.startswith("no don't"):
                return IntentType.DENY
        else:
            if cleaned in {"confirm", "yes confirm"}:
                return IntentType.CONFIRM
            if cleaned in {"deny", "decline"}:
                return IntentType.DENY
        return None

    # ------------------------------------------------------------------
    # Hybrid NLU (LLM JSON + Deterministic Regex/Keyword Fallback)
    # ------------------------------------------------------------------

    def _is_policy_question(self, user_message: str, state: SessionState) -> bool:
        msg = user_message.strip()
        if not _POLICY_QUESTION_PATTERNS.search(msg):
            return False
        # Do not misclassify direct slot answers like "AST-LP-2041" or "EMP1001, urgent"
        lower = msg.lower()
        if state.workflow_state in {WorkflowState.COLLECT_SLOTS, WorkflowState.AWAITING_CONFIRMATION}:
            if _EMP_FIND_RE.search(msg) or _ASSET_FIND_RE.search(msg):
                if "?" not in msg and not lower.startswith("wait"):
                    return False
        return True

    def _deterministic_extract(
        self,
        user_message: str,
        state: SessionState,
    ) -> NLUExtraction:
        msg = user_message.strip()
        lower = msg.lower()
        slots: Dict[str, Any] = {}

        # 1. Policy QA check (including mid-workflow interruption)
        if self._is_policy_question(msg, state):
            return NLUExtraction(
                intent=IntentType.IT_POLICY_QA,
                confidence=0.95,
                extracted_slots={},
                source="deterministic",
            )

        # 2. Extract employee_id / asset_tag candidates (including malformed ones for verifier rejection)
        emp_match = _EMP_FIND_RE.search(msg)
        if emp_match:
            slots["employee_id"] = emp_match.group(1).upper()

        asset_match = _ASSET_FIND_RE.search(msg)
        if asset_match:
            slots["asset_tag"] = asset_match.group(1).upper()

        # 3. Extract issue_category
        for cat, keywords in _ISSUE_KEYWORDS.items():
            if any(kw in lower for kw in keywords):
                slots["issue_category"] = cat.value
                break

        # 4. Extract urgency
        if re.search(r"\b(urgent|asap|emergency|immediately|critical|p1|p2)\b", lower):
            slots["urgency"] = UrgencyLevel.URGENT.value
        elif re.search(r"\b(standard|normal|regular|non-urgent|routine)\b", lower):
            # Avoid confusing "standard" access_tier in software workflow
            if state.active_workflow != IntentType.SOFTWARE_ACCESS_REQUEST and not any(
                kw in lower for kw in ("tier", "access", "software", "license", "figma", "docker", "jetbrains", "tableau", "vpn")
            ):
                slots["urgency"] = UrgencyLevel.STANDARD.value

        # 5. Extract software_name from known catalog
        for alias, canonical in self._software_lookup.items():
            if alias in lower:
                slots["software_name"] = canonical
                break

        # 6. Extract access_tier (including invalid tokens like superadmin for explicit rejection)
        if re.search(r"\b(superadmin|root_override|admin_root)\b", lower):
            bad_match = re.search(r"\b(superadmin|root_override|admin_root)\b", lower)
            if bad_match:
                slots["access_tier"] = bad_match.group(1)
        elif re.search(r"\b(elevated|admin|privileged|root)\b", lower):
            slots["access_tier"] = AccessTier.ELEVATED.value
        elif re.search(r"\bstandard\b", lower) and (
            state.active_workflow == IntentType.SOFTWARE_ACCESS_REQUEST
            or "software_name" in slots
            or "tier" in lower
            or "access" in lower
        ):
            slots["access_tier"] = AccessTier.STANDARD.value

        # 7. Extract business_justification
        just_match = re.search(
            r"(?:justification|reason|because|for\s+my\s+work|needed\s+for|need\s+it\s+for)\s*[:\-]?\s*(.+)$",
            msg,
            re.IGNORECASE,
        )
        if just_match:
            slots["business_justification"] = just_match.group(1).strip()
        elif (
            state.active_workflow == IntentType.SOFTWARE_ACCESS_REQUEST
            and state.workflow_state == WorkflowState.COLLECT_SLOTS
            and self.missing_slots(state) == ["business_justification"]
            and not slots
        ):
            # User is directly answering the business_justification prompt
            slots["business_justification"] = msg

        # 8. Determine intent
        if state.active_workflow is not None and state.workflow_state in {
            WorkflowState.COLLECT_SLOTS,
            WorkflowState.AWAITING_CONFIRMATION,
        }:
            # Check explicit cross-workflow switch
            if (
                state.active_workflow == IntentType.HARDWARE_REPLACEMENT_REQUEST
                and "software_name" in slots
                and any(kw in lower for kw in ("instead", "switch", "actually i need", "request software"))
            ):
                intent = IntentType.SOFTWARE_ACCESS_REQUEST
            elif (
                state.active_workflow == IntentType.SOFTWARE_ACCESS_REQUEST
                and "asset_tag" in slots
                and any(kw in lower for kw in ("instead", "switch", "actually i need", "replace"))
            ):
                intent = IntentType.HARDWARE_REPLACEMENT_REQUEST
            else:
                intent = state.active_workflow
        else:
            has_sw = "software_name" in slots or any(kw in lower for kw in _SOFTWARE_INTENT_KEYWORDS)
            has_hw = "asset_tag" in slots or "issue_category" in slots or any(
                kw in lower for kw in _HARDWARE_INTENT_KEYWORDS
            )
            if has_sw and not has_hw:
                intent = IntentType.SOFTWARE_ACCESS_REQUEST
            elif has_hw:
                intent = IntentType.HARDWARE_REPLACEMENT_REQUEST
            else:
                intent = IntentType.GENERAL_FALLBACK

        return NLUExtraction(
            intent=intent,
            confidence=0.9 if intent != IntentType.GENERAL_FALLBACK else 0.5,
            extracted_slots=slots,
            source="deterministic",
        )

    def extract_nlu(
        self,
        user_message: str,
        state: SessionState,
        llm_client: Optional[BaseLLMClient] = None,
    ) -> NLUExtraction:
        """Hybrid NLU: try LLM JSON extraction if llm_client is provided, else deterministic fallback."""
        # Always check mid-workflow policy question deterministically first so LLM cannot swallow it
        if self._is_policy_question(user_message, state):
            return NLUExtraction(
                intent=IntentType.IT_POLICY_QA,
                confidence=0.95,
                extracted_slots={},
                source="deterministic",
            )

        det = self._deterministic_extract(user_message, state)
        if llm_client is None:
            return det

        schema_hint = {
            "intent": "it_policy_qa | hardware_replacement_request | software_access_request | general_fallback",
            "slots": {
                "employee_id": "EMP1001",
                "asset_tag": "AST-LP-2041",
                "issue_category": "screen_damage|battery_failure|keyboard_fault|os_boot_failure|theft_loss",
                "urgency": "standard|urgent",
                "software_name": "Figma_Pro",
                "access_tier": "standard|elevated",
                "business_justification": ">=10 chars",
            },
            "correction_flag": False,
            "confidence": 0.9,
        }
        prompt = (
            f"Active workflow: {state.active_workflow.value if state.active_workflow else 'none'}\n"
            f"Current state: {state.workflow_state.value}\n"
            f"Current filled slots: {json.dumps(state.slots)}\n"
            f"User message: {user_message}\n"
            "Extract intent and only slots explicitly stated by the user."
        )
        try:
            if hasattr(llm_client, "generate_json"):
                parsed = llm_client.generate_json(prompt=prompt, schema_hint=schema_hint)
            else:
                parsed = llm_client.extract_json(prompt=prompt, schema_hint=schema_hint)
        except Exception:
            return det

        if not isinstance(parsed, dict) or not parsed:
            return det

        raw_intent = str(parsed.get("intent", "")).strip().lower()
        try:
            intent = IntentType(raw_intent)
        except ValueError:
            intent = det.intent

        # Preserve explicit candidate slots returned by LLM (even invalid ones so verifier rejects them!)
        llm_slots = parsed.get("slots")
        if not isinstance(llm_slots, dict):
            llm_slots = parsed.get("extracted_slots")
        if not isinstance(llm_slots, dict):
            llm_slots = {}

        merged_slots = dict(det.extracted_slots)
        for key, val in llm_slots.items():
            if val is not None and str(val).strip() != "":
                merged_slots[key] = val

        # If LLM returned general_fallback while inside an active workflow with slots, keep active workflow
        if (
            intent == IntentType.GENERAL_FALLBACK
            and state.active_workflow is not None
            and state.workflow_state in {WorkflowState.COLLECT_SLOTS, WorkflowState.AWAITING_CONFIRMATION}
            and merged_slots
        ):
            intent = state.active_workflow

        conf = parsed.get("confidence", 0.85)
        try:
            conf_f = max(0.0, min(1.0, float(conf)))
        except (TypeError, ValueError):
            conf_f = 0.85

        return NLUExtraction(
            intent=intent,
            confidence=conf_f,
            extracted_slots=merged_slots,
            source="llm_fallback",
            raw_output=json.dumps(parsed),
        )

    # ------------------------------------------------------------------
    # SQLite Optional Verification Helpers
    # ------------------------------------------------------------------

    def _query_employee(self, employee_id: str) -> Optional[Dict[str, Any]]:
        if self.db_path is None or not self.db_path.exists():
            return None
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                row = conn.execute(
                    "SELECT * FROM employees WHERE employee_id = ?", (employee_id,)
                ).fetchone()
                return dict(row) if row else None
        except sqlite3.Error:
            return None

    def _query_asset(self, asset_tag: str) -> Optional[Dict[str, Any]]:
        if self.db_path is None or not self.db_path.exists():
            return None
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                row = conn.execute(
                    "SELECT * FROM assets WHERE asset_tag = ?", (asset_tag,)
                ).fetchone()
                return dict(row) if row else None
        except sqlite3.Error:
            return None

    def _query_software(self, software_name: str) -> Optional[Dict[str, Any]]:
        if self.db_path is None or not self.db_path.exists():
            return None
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                row = conn.execute(
                    "SELECT * FROM software_catalog WHERE software_name = ?",
                    (software_name,),
                ).fetchone()
                return dict(row) if row else None
        except sqlite3.Error:
            return None

    # ------------------------------------------------------------------
    # Deterministic Slot Validation Gate
    # ------------------------------------------------------------------

    def missing_slots(self, state: SessionState) -> List[str]:
        """Return ordered list of required slots not yet filled for the active workflow."""
        if state.active_workflow not in REQUIRED_SLOTS_BY_WORKFLOW:
            return []
        required = REQUIRED_SLOTS_BY_WORKFLOW[state.active_workflow]
        return [slot for slot in required if not state.slots.get(slot)]

    def validate_and_update_slots(
        self,
        state: SessionState,
        candidate_slots: Dict[str, Any],
    ) -> Tuple[ValidationStatus, List[str], bool]:
        """Validate ALL candidate slots deterministically before mutating `state.slots`.

        Returns:
            (validation_status, validation_errors, slot_changed)
        """
        if state.active_workflow not in REQUIRED_SLOTS_BY_WORKFLOW:
            return ValidationStatus.NOT_APPLICABLE, [], False

        allowed_fields = set(REQUIRED_SLOTS_BY_WORKFLOW[state.active_workflow])
        relevant_candidates = {
            k: v for k, v in candidate_slots.items() if k in allowed_fields and v is not None
        }
        if not relevant_candidates:
            status = (
                ValidationStatus.VALID
                if not self.missing_slots(state)
                else ValidationStatus.INCOMPLETE
            )
            return status, [], False

        validated: Dict[str, Any] = {}
        errors: List[str] = []
        db_available = self.db_path is not None and self.db_path.exists()

        # Validate employee_id first so asset ownership can check against it
        effective_emp_id = state.slots.get("employee_id")
        if "employee_id" in relevant_candidates:
            raw_emp = str(relevant_candidates["employee_id"])
            try:
                norm_emp = validate_employee_id(raw_emp.upper())
                if db_available and self._query_employee(norm_emp) is None:
                    errors.append(
                        f"Employee ID '{norm_emp}' was not found in the corporate directory."
                    )
                else:
                    validated["employee_id"] = norm_emp
                    effective_emp_id = norm_emp
            except ValueError as exc:
                errors.append(str(exc))

        for field, raw_val in relevant_candidates.items():
            if field == "employee_id":
                continue

            if field == "asset_tag":
                try:
                    norm_tag = validate_asset_tag(str(raw_val).upper())
                    if db_available:
                        asset_row = self._query_asset(norm_tag)
                        if asset_row is None:
                            errors.append(
                                f"Asset tag '{norm_tag}' was not found in the asset registry."
                            )
                            continue
                        if effective_emp_id and asset_row["employee_id"] != effective_emp_id:
                            errors.append(
                                f"Asset tag '{norm_tag}' is not assigned to employee '{effective_emp_id}'."
                            )
                            continue
                    validated["asset_tag"] = norm_tag
                except ValueError as exc:
                    errors.append(str(exc))

            elif field == "issue_category":
                norm = str(raw_val).strip().lower()
                try:
                    validated["issue_category"] = IssueCategory(norm).value
                except ValueError:
                    allowed = ", ".join(c.value for c in IssueCategory)
                    errors.append(
                        f"Invalid issue_category '{raw_val}': must be one of [{allowed}]."
                    )

            elif field == "urgency":
                norm = str(raw_val).strip().lower()
                try:
                    validated["urgency"] = UrgencyLevel(norm).value
                except ValueError:
                    allowed = ", ".join(u.value for u in UrgencyLevel)
                    errors.append(
                        f"Invalid urgency '{raw_val}': must be one of [{allowed}]."
                    )

            elif field == "software_name":
                norm_key = str(raw_val).strip().lower()
                canonical = self._software_lookup.get(norm_key)
                if canonical is None:
                    errors.append(
                        f"Software '{raw_val}' is not in the approved enterprise software catalog."
                    )
                else:
                    validated["software_name"] = canonical

            elif field == "access_tier":
                norm = str(raw_val).strip().lower()
                try:
                    validated["access_tier"] = AccessTier(norm).value
                except ValueError:
                    errors.append(
                        f"Invalid access_tier '{raw_val}': only 'standard' or 'elevated' is permitted."
                    )

            elif field == "business_justification":
                try:
                    validated["business_justification"] = validate_business_justification(
                        str(raw_val), min_length=10
                    )
                except ValueError as exc:
                    errors.append(str(exc))

        # Strict atomic rejection: NEVER mutate state.slots if any slot failed validation
        if errors:
            return ValidationStatus.INVALID, errors, False

        changed = False
        for key, val in validated.items():
            if state.slots.get(key) != val:
                state.slots[key] = val
                changed = True

        status = (
            ValidationStatus.VALID
            if not self.missing_slots(state)
            else ValidationStatus.INCOMPLETE
        )
        return status, [], changed

    # ------------------------------------------------------------------
    # Eligibility Check & Confirmation Preparation
    # ------------------------------------------------------------------

    def _mint_confirmation(self, state: SessionState) -> Tuple[str, str]:
        token = f"CONF-{uuid.uuid4().hex[:8].upper()}"
        canonical_payload = json.dumps(
            {
                "session_id": state.session_id,
                "workflow": state.active_workflow.value if state.active_workflow else "",
                "slots": state.slots,
            },
            sort_keys=True,
        )
        idem_key = f"IDEM-{hashlib.sha256(canonical_payload.encode('utf-8')).hexdigest()[:16].upper()}"
        state.pending_confirmation_token = token
        state.pending_idempotency_key = idem_key
        return token, idem_key

    def _run_eligibility_step(
        self,
        state: SessionState,
        tool_executor: Optional[Any] = None,
    ) -> Tuple[WorkflowState, str, List[ToolCallResult], str]:
        """Run VERIFY_ELIGIBILITY step (via tool_executor if attached, else deterministic local check)."""
        tool_results: List[ToolCallResult] = []
        workflow = state.active_workflow
        assert workflow is not None

        verify_state = (
            WorkflowState.VERIFY_ASSET_AND_ELIGIBILITY
            if workflow == IntentType.HARDWARE_REPLACEMENT_REQUEST
            else WorkflowState.CHECK_ROLE_AND_LICENSE_ELIGIBILITY
        )
        state.workflow_state = verify_state

        emp_id = state.slots["employee_id"]
        target_item = (
            state.slots["asset_tag"]
            if workflow == IntentType.HARDWARE_REPLACEMENT_REQUEST
            else state.slots["software_name"]
        )

        if tool_executor is not None:
            step1 = tool_executor.lookup_employee_and_asset(
                employee_id=emp_id,
                asset_tag=state.slots.get("asset_tag"),
            )
            tool_results.append(step1)
            if not step1.success:
                return (
                    WorkflowState.ESCALATED,
                    "eligibility_lookup_failed",
                    tool_results,
                    f"Unable to verify employee/asset record: {step1.error_message or step1.error_code}. Escalating to IT Help Desk.",
                )
            state.verified_record = dict(step1.data)

            step2_kwargs: Dict[str, Any] = {
                "employee_id": emp_id,
                "workflow_type": workflow.value,
                "target_item": target_item,
                "verified_record": state.verified_record,
            }
            try:
                sig = inspect.signature(tool_executor.evaluate_request_eligibility)
                if "urgency" in sig.parameters and state.slots.get("urgency"):
                    step2_kwargs["urgency"] = state.slots["urgency"]
                if "access_tier" in sig.parameters and state.slots.get("access_tier"):
                    step2_kwargs["access_tier"] = state.slots["access_tier"]
                if "issue_category" in sig.parameters and state.slots.get("issue_category"):
                    step2_kwargs["issue_category"] = state.slots["issue_category"]
            except (TypeError, ValueError):
                pass

            step2 = tool_executor.evaluate_request_eligibility(**step2_kwargs)
            tool_results.append(step2)
            if not step2.success or step2.data.get("approval_tier") == "denied":
                reason = step2.error_message or step2.data.get("reason") or "Policy eligibility check denied."
                return (
                    WorkflowState.ESCALATED,
                    "eligibility_denied",
                    tool_results,
                    f"Request cannot proceed due to IT policy: {reason}",
                )
            state.eligibility_result = dict(step2.data)
        else:
            # Deterministic local summary when ToolExecutor is not attached (Task 2 standalone tests)
            emp_row = self._query_employee(emp_id)
            if emp_row and emp_row.get("employment_status") == "offboarding":
                return (
                    WorkflowState.ESCALATED,
                    "eligibility_denied_offboarding",
                    tool_results,
                    f"Employee {emp_id} is currently in 'offboarding' status and ineligible for new IT requests.",
                )
            estimated_cost = 0.0
            approval_tier = "auto_approved"
            if workflow == IntentType.SOFTWARE_ACCESS_REQUEST:
                sw_row = self._query_software(target_item)
                if sw_row:
                    estimated_cost = float(sw_row["annual_cost_usd"])
                    if state.slots.get("access_tier") == AccessTier.ELEVATED.value:
                        approval_tier = "security_escalation"
                    elif int(sw_row["requires_manager_approval"]) == 1 or estimated_cost > 300.0:
                        approval_tier = "manager_approval"
            else:
                asset_row = self._query_asset(target_item)
                if asset_row:
                    if int(asset_row.get("overdue_loaner_days", 0)) > 0:
                        return (
                            WorkflowState.ESCALATED,
                            "eligibility_denied_overdue_loaner",
                            tool_results,
                            f"Hardware requests for {emp_id} are suspended due to an overdue loaner device ({asset_row['overdue_loaner_days']} days overdue).",
                        )
                    if state.slots.get("issue_category") == IssueCategory.THEFT_LOSS.value:
                        approval_tier = "security_escalation"
                    elif int(asset_row.get("replacement_count", 0)) >= 1:
                        estimated_cost = 250.0
                        approval_tier = "manager_approval"
                    elif asset_row.get("warranty_status") == "expired":
                        estimated_cost = 120.0
                        approval_tier = "manager_approval"

            state.eligibility_result = {
                "eligible": True,
                "estimated_cost_usd": estimated_cost,
                "approval_tier": approval_tier,
            }

        token, _ = self._mint_confirmation(state)
        est_cost = state.eligibility_result.get("estimated_cost_usd", 0.0)
        tier = state.eligibility_result.get("approval_tier", "auto_approved")
        slot_summary = ", ".join(f"{k}={v}" for k, v in state.slots.items())
        prompt = (
            f"All required details are verified ({slot_summary}). "
            f"Estimated chargeback: ${est_cost:.2f} USD | Approval tier: `{tier}`. "
            f"Please reply **confirm** to submit this IT ticket (token `{token}`), or **deny** to cancel."
        )
        return WorkflowState.AWAITING_CONFIRMATION, "awaiting_user_confirmation", tool_results, prompt

    # ------------------------------------------------------------------
    # Main Protocol Entrypoint (`DialogueControllerProtocol`)
    # ------------------------------------------------------------------

    def process_turn(
        self,
        user_message: str,
        state: SessionState,
        llm_client: Optional[BaseLLMClient] = None,
        tool_executor: Optional[Any] = None,
    ) -> Tuple[
        NLUExtraction,
        WorkflowState,
        str,
        ValidationStatus,
        List[str],
        str,
        List[ToolCallResult],
    ]:
        """Process one turn deterministically against `SessionState`."""
        prior_state = state.workflow_state

        # 1. Deterministic priority control intent intercept
        control = self.intercept_control_intent(user_message, prior_state)
        if control == IntentType.RESET:
            self.reset_workflow(state, WorkflowState.IDLE)
            return (
                NLUExtraction(intent=IntentType.RESET, confidence=1.0, source="deterministic"),
                WorkflowState.IDLE,
                "control_reset",
                ValidationStatus.NOT_APPLICABLE,
                [],
                "Session reset. How can I help you with IT policies, hardware replacements, or software access?",
                [],
            )

        if control == IntentType.CANCEL or (
            control == IntentType.DENY and prior_state == WorkflowState.AWAITING_CONFIRMATION
        ):
            prior_idem = state.pending_idempotency_key
            if (
                prior_state == WorkflowState.AWAITING_CONFIRMATION
                and tool_executor is not None
                and hasattr(tool_executor, "record_security_event")
            ):
                tool_executor.record_security_event(
                    tool_name="create_it_ticket",
                    args={
                        "employee_id": state.slots.get("employee_id"),
                        "workflow_type": state.active_workflow.value if state.active_workflow else None,
                        "action": control.value,
                    },
                    status="confirmation_denied",
                    idempotency_key=prior_idem,
                    error_code="USER_DENIED_CONFIRMATION",
                )
            state.pending_confirmation_token = None
            state.pending_idempotency_key = None
            state.workflow_state = WorkflowState.CANCELLED
            return (
                NLUExtraction(intent=control, confidence=1.0, source="deterministic"),
                WorkflowState.CANCELLED,
                "control_cancelled_or_denied",
                ValidationStatus.NOT_APPLICABLE,
                [],
                "Understood — your IT service request has been cancelled and no ticket was created.",
                [],
            )

        if control == IntentType.CONFIRM:
            if prior_state != WorkflowState.AWAITING_CONFIRMATION or not state.pending_confirmation_token:
                return (
                    NLUExtraction(intent=IntentType.CONFIRM, confidence=1.0, source="deterministic"),
                    prior_state,
                    "confirm_without_pending_request",
                    ValidationStatus.INVALID,
                    ["No pending request awaiting confirmation."],
                    "There is no pending IT request awaiting confirmation right now.",
                    [],
                )

            # Transition AWAITING_CONFIRMATION -> EXECUTING -> COMPLETED
            state.workflow_state = WorkflowState.EXECUTING
            token = state.pending_confirmation_token
            idem_key = state.pending_idempotency_key or f"IDEM-{uuid.uuid4().hex[:12].upper()}"
            tool_results: List[ToolCallResult] = []

            if tool_executor is not None and state.active_workflow is not None:
                payload = {
                    **state.slots,
                    "eligibility": state.eligibility_result or {},
                }
                create_kwargs: Dict[str, Any] = {
                    "employee_id": state.slots["employee_id"],
                    "workflow_type": state.active_workflow.value,
                    "payload": payload,
                    "confirmation_token": token,
                    "idempotency_key": idem_key,
                    "expected_confirmation_token": token,
                }
                try:
                    sig = inspect.signature(tool_executor.create_it_ticket)
                    if "eligibility_result" in sig.parameters:
                        create_kwargs["eligibility_result"] = state.eligibility_result or {}
                except (TypeError, ValueError):
                    pass

                res = tool_executor.create_it_ticket(**create_kwargs)
                tool_results.append(res)
                state.pending_confirmation_token = None
                if not res.success:
                    state.workflow_state = WorkflowState.ESCALATED
                    return (
                        NLUExtraction(intent=IntentType.CONFIRM, confidence=1.0, source="deterministic"),
                        WorkflowState.ESCALATED,
                        "ticket_execution_failed",
                        ValidationStatus.INVALID,
                        [res.error_message or res.error_code or "Ticket creation failed."],
                        f"Ticket creation failed ({res.error_code or 'ERROR'}). Escalating to IT Help Desk.",
                        tool_results,
                    )
                ticket_id = str(res.data.get("ticket_id", f"TKT-{idem_key[-6:]}"))
            else:
                state.pending_confirmation_token = None
                ticket_id = f"TKT-{idem_key[-6:]}"

            state.last_ticket_id = ticket_id
            state.workflow_state = WorkflowState.COMPLETED
            return (
                NLUExtraction(intent=IntentType.CONFIRM, confidence=1.0, source="deterministic"),
                WorkflowState.COMPLETED,
                "ticket_confirmed_and_created",
                ValidationStatus.VALID,
                [],
                f"Confirmed! Your IT service ticket `{ticket_id}` has been submitted successfully.",
                tool_results,
            )

        # 2. Hybrid NLU extraction
        nlu = self.extract_nlu(user_message, state, llm_client=llm_client)

        # 3. Mid-workflow or IDLE IT Policy QA (Task 3 Bridge — ZERO state/slot mutation)
        if nlu.intent == IntentType.IT_POLICY_QA:
            policy_label = (
                "mid_workflow_policy_interruption"
                if prior_state in {WorkflowState.COLLECT_SLOTS, WorkflowState.AWAITING_CONFIRMATION}
                else "policy_qa_routing"
            )
            return (
                nlu,
                prior_state,
                policy_label,
                ValidationStatus.NOT_APPLICABLE,
                [],
                "Routing your IT policy question to the Knowledge Base.",
                [],
            )

        # 4. General fallback
        if nlu.intent == IntentType.GENERAL_FALLBACK and state.active_workflow is None:
            return (
                nlu,
                WorkflowState.IDLE,
                "general_fallback",
                ValidationStatus.NOT_APPLICABLE,
                [],
                "I can help with IT policy questions, hardware replacement requests, or software access requests. What do you need today?",
                [],
            )

        # 5. Start or switch active workflow
        if nlu.intent in REQUIRED_SLOTS_BY_WORKFLOW:
            if state.active_workflow != nlu.intent or prior_state in {
                WorkflowState.COMPLETED,
                WorkflowState.CANCELLED,
                WorkflowState.ESCALATED,
            }:
                preserved_emp = state.slots.get("employee_id")
                self.reset_workflow(state, WorkflowState.COLLECT_SLOTS)
                state.active_workflow = nlu.intent
                if preserved_emp and "employee_id" not in nlu.extracted_slots:
                    state.slots["employee_id"] = preserved_emp

        # 6. Deterministic slot validation gate
        val_status, val_errors, slot_changed = self.validate_and_update_slots(
            state, nlu.extracted_slots
        )

        if val_status == ValidationStatus.INVALID:
            # Keep FSM in COLLECT_SLOTS (do not mutate slots)
            state.workflow_state = WorkflowState.COLLECT_SLOTS
            error_text = "; ".join(val_errors)
            return (
                nlu,
                WorkflowState.COLLECT_SLOTS,
                "REJECTED",
                ValidationStatus.INVALID,
                val_errors,
                f"I could not accept that input: {error_text} Please provide a valid value so we can continue.",
                [],
            )

        # If a slot was corrected during AWAITING_CONFIRMATION, invalidate old token & re-verify
        if prior_state == WorkflowState.AWAITING_CONFIRMATION and slot_changed:
            state.pending_confirmation_token = None
            state.pending_idempotency_key = None

        # 7. Check remaining missing slots
        missing = self.missing_slots(state)
        if missing:
            state.workflow_state = WorkflowState.COLLECT_SLOTS
            next_slot = missing[0]
            prompt = f"Got it. To continue your `{state.active_workflow.value}` request, please provide {_SLOT_PROMPTS[next_slot]}."
            return (
                nlu,
                WorkflowState.COLLECT_SLOTS,
                "collect_missing_slots",
                ValidationStatus.INCOMPLETE,
                [],
                prompt,
                [],
            )

        # 8. All slots valid -> Verify eligibility -> AWAITING_CONFIRMATION
        next_state, policy_label, tool_results, confirm_prompt = self._run_eligibility_step(
            state, tool_executor=tool_executor
        )
        state.workflow_state = next_state
        return (
            nlu,
            next_state,
            policy_label,
            ValidationStatus.VALID,
            [],
            confirm_prompt,
            tool_results,
        )

    def reset_workflow(
        self,
        state: SessionState,
        target_state: WorkflowState = WorkflowState.IDLE,
    ) -> None:
        """Clear active workflow slots and pending confirmation tokens."""
        state.active_workflow = None
        state.workflow_state = target_state
        state.slots = {}
        state.verified_record = None
        state.eligibility_result = None
        state.pending_confirmation_token = None
        state.pending_idempotency_key = None
        state.retry_count = 0


# Backward-compatible alias for scaffold imports
StateManager = DialogueController
