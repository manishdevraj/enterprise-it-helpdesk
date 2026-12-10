"""Deterministic FSM Dialogue Manager & Slot Validator (Planner + Verifier).

Owner: Task 2
Responsibilities:
- Priority deterministic intercept for control intents (confirm, deny, cancel, reset).
- Manage FSM transitions for hardware_replacement_request and software_access_request.
- Validate candidate slots via Pydantic/regex before mutating SessionState.filled_slots.
- Support mid-workflow slot correction and temporary interruption/resume for it_policy_qa.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from src.schemas import DialogueState, Intent, SessionState, ValidationStatus


REQUIRED_SLOTS_BY_WORKFLOW: Dict[Intent, List[str]] = {
    Intent.HARDWARE_REPLACEMENT_REQUEST: [
        "employee_id",
        "asset_tag",
        "issue_category",
        "urgency",
    ],
    Intent.SOFTWARE_ACCESS_REQUEST: [
        "employee_id",
        "software_name",
        "access_tier",
        "business_justification",
    ],
}


class StateManager:
    """Deterministic finite-state machine governing ITAssist dialogue workflows."""

    def __init__(self, valid_software_names: Optional[List[str]] = None) -> None:
        self.valid_software_names = set(valid_software_names or [])

    def intercept_control_intent(self, user_message: str) -> Optional[Intent]:
        """Deterministically detect confirm/deny/cancel/reset before LLM routing."""
        raise NotImplementedError("Task 2 owner: implement control intent intercept.")

    def validate_and_update_slots(
        self,
        state: SessionState,
        candidate_slots: Dict[str, Any],
    ) -> Tuple[ValidationStatus, List[str]]:
        """Validate candidate slots deterministically; mutate state ONLY if valid."""
        raise NotImplementedError("Task 2 owner: implement slot validation & state update.")

    def missing_slots(self, state: SessionState) -> List[str]:
        """Return ordered list of required slots not yet filled for the active workflow."""
        if state.active_workflow not in REQUIRED_SLOTS_BY_WORKFLOW:
            return []
        required = REQUIRED_SLOTS_BY_WORKFLOW[state.active_workflow]
        return [slot for slot in required if not state.filled_slots.get(slot)]

    def next_state(self, state: SessionState, intent: Intent) -> DialogueState:
        """Compute the next deterministic FSM state."""
        raise NotImplementedError("Task 2 owner: implement FSM state transitions.")

    def reset_workflow(self, state: SessionState, target_state: DialogueState = DialogueState.IDLE) -> None:
        """Clear active workflow slots and pending confirmation tokens."""
        state.active_workflow = None
        state.dialogue_state = target_state
        state.filled_slots = {}
        state.verified_record = None
        state.eligibility_result = None
        state.pending_confirmation_token = None
        state.pending_idempotency_key = None
        state.retry_count = 0
