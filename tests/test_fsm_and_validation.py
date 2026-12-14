"""Task 2 unit & integration tests for DialogueController FSM and slot validation."""

from __future__ import annotations

from typing import Optional

from src.assistant import DialogueControllerProtocol, HybridAssistant
from src.llm_client import BaseLLMClient, MockLLMClient
from src.schemas import (
    IntentType,
    MemorySnapshot,
    RAGResponse,
    ValidationStatus,
    WorkflowState,
)
from src.state_manager import DialogueController


class _DummyRAGEngine:
    """Minimal RAGEngineProtocol double for verifying Task 2 -> Task 3 interruption bridge."""

    def answer(
        self,
        raw_query: str,
        memory_snapshot: Optional[MemorySnapshot] = None,
        llm_client: Optional[BaseLLMClient] = None,
        top_k: int = 4,
        use_rag: bool = True,
        use_memory: bool = True,
    ) -> RAGResponse:
        return RAGResponse(
            raw_query=raw_query,
            rewritten_query=raw_query,
            retrieved_chunks=[],
            prompt_used="dummy-rag-prompt",
            answer="Loaner laptops may be kept for up to 14 calendar days [DOC02#C02].",
            citations=["[DOC02#C02]"],
            abstained=False,
            latency_ms=1.2,
        )


def test_dialogue_controller_protocol_and_transition_table() -> None:
    controller = DialogueController(db_path=None)
    assert isinstance(controller, DialogueControllerProtocol)

    table = controller.get_transition_table()
    assert len(table) >= 10
    required_keys = {"workflow", "from_state", "trigger", "guard", "to_state", "action"}
    for row in table:
        assert required_keys.issubset(row.keys())


def test_hardware_replacement_4_turn_completion_via_hybrid_assistant() -> None:
    assistant = HybridAssistant(
        dialogue_controller=DialogueController(db_path=None),
        rag_engine=_DummyRAGEngine(),
    )

    # Turn 1: Start workflow with employee_id
    r1 = assistant.handle_turn("I need a hardware replacement for my laptop, my ID is EMP1001")
    assert r1.session_state.active_workflow == IntentType.HARDWARE_REPLACEMENT_REQUEST
    assert r1.session_state.workflow_state == WorkflowState.COLLECT_SLOTS
    assert r1.session_state.slots == {"employee_id": "EMP1001"}

    # Turn 2: Provide asset_tag
    r2 = assistant.handle_turn("The asset tag is AST-LP-2041")
    assert r2.session_state.workflow_state == WorkflowState.COLLECT_SLOTS
    assert r2.session_state.slots["asset_tag"] == "AST-LP-2041"

    # Turn 3: Provide issue_category + urgency -> transitions to AWAITING_CONFIRMATION
    r3 = assistant.handle_turn("It has screen_damage and urgency is urgent")
    assert r3.session_state.workflow_state == WorkflowState.AWAITING_CONFIRMATION
    assert r3.session_state.slots["issue_category"] == "screen_damage"
    assert r3.session_state.slots["urgency"] == "urgent"
    assert r3.session_state.pending_confirmation_token is not None
    assert r3.session_state.pending_idempotency_key is not None

    # Turn 4: Explicit confirm -> EXECUTING -> COMPLETED
    r4 = assistant.handle_turn("confirm")
    assert r4.session_state.workflow_state == WorkflowState.COMPLETED
    assert r4.session_state.pending_confirmation_token is None
    assert r4.session_state.last_ticket_id is not None
    assert r4.turn_log.dialogue_policy == "ticket_confirmed_and_created"


def test_software_access_4_turn_completion_via_hybrid_assistant() -> None:
    assistant = HybridAssistant(
        dialogue_controller=DialogueController(db_path=None),
        rag_engine=_DummyRAGEngine(),
    )

    # Turn 1: Request software access with case-insensitive SKU name
    r1 = assistant.handle_turn("I want software access to figma pro, employee EMP1003")
    assert r1.session_state.active_workflow == IntentType.SOFTWARE_ACCESS_REQUEST
    assert r1.session_state.workflow_state == WorkflowState.COLLECT_SLOTS
    assert r1.session_state.slots["employee_id"] == "EMP1003"
    assert r1.session_state.slots["software_name"] == "Figma_Pro"

    # Turn 2: Provide access tier
    r2 = assistant.handle_turn("standard tier")
    assert r2.session_state.workflow_state == WorkflowState.COLLECT_SLOTS
    assert r2.session_state.slots["access_tier"] == "standard"

    # Turn 3: Provide business justification (>= 10 chars) -> AWAITING_CONFIRMATION
    r3 = assistant.handle_turn("Needed for Q3 UI prototype collaboration with product design team.")
    assert r3.session_state.workflow_state == WorkflowState.AWAITING_CONFIRMATION
    assert r3.session_state.pending_confirmation_token is not None

    # Turn 4: Explicit confirm -> COMPLETED
    r4 = assistant.handle_turn("yes, confirm")
    assert r4.session_state.workflow_state == WorkflowState.COMPLETED
    assert r4.session_state.last_ticket_id is not None


def test_mid_workflow_slot_correction_invalidates_old_confirmation_token() -> None:
    assistant = HybridAssistant(dialogue_controller=DialogueController(db_path=None))

    # Reach AWAITING_CONFIRMATION with AST-LP-2041
    r1 = assistant.handle_turn(
        "Replace broken screen for EMP1001 on AST-LP-2041, urgency standard"
    )
    assert r1.session_state.workflow_state == WorkflowState.AWAITING_CONFIRMATION
    old_token = r1.session_state.pending_confirmation_token
    assert old_token is not None

    # Mid-workflow correction: switch asset_tag to AST-MN-3012 and urgency to urgent
    r2 = assistant.handle_turn("Actually change asset tag to AST-MN-3012 and make it urgent")
    assert r2.session_state.workflow_state == WorkflowState.AWAITING_CONFIRMATION
    assert r2.session_state.slots["asset_tag"] == "AST-MN-3012"
    assert r2.session_state.slots["urgency"] == "urgent"
    new_token = r2.session_state.pending_confirmation_token
    assert new_token is not None
    assert new_token != old_token

    # Confirm updated request
    r3 = assistant.handle_turn("confirm")
    assert r3.session_state.workflow_state == WorkflowState.COMPLETED


def test_hallucinated_llm_slots_rejected_without_mutating_state() -> None:
    # 1. Hallucinated malformed asset_tag ("AST-999") from LLM
    bad_asset_llm = MockLLMClient(
        responses=[
            '{"intent": "hardware_replacement_request", "slots": {"employee_id": "EMP1001", "asset_tag": "AST-999"}, "correction_flag": false, "confidence": 0.91}'
        ]
    )
    hw_assistant = HybridAssistant(
        llm_client=bad_asset_llm,
        dialogue_controller=DialogueController(db_path=None),
    )
    r_hw = hw_assistant.handle_turn("Please replace my broken laptop")
    assert r_hw.turn_log.dialogue_policy == "REJECTED"
    assert r_hw.turn_log.validation_status == ValidationStatus.INVALID
    assert any("AST-999" in err for err in r_hw.turn_log.validation_errors)
    assert r_hw.session_state.slots == {}
    assert r_hw.session_state.workflow_state == WorkflowState.COLLECT_SLOTS

    # 2. Hallucinated access_tier ("superadmin") from LLM
    bad_tier_llm = MockLLMClient(
        responses=[
            '{"intent": "software_access_request", "slots": {"employee_id": "EMP1002", "software_name": "Docker_Business", "access_tier": "superadmin"}, "correction_flag": false, "confidence": 0.88}'
        ]
    )
    sw_assistant = HybridAssistant(
        llm_client=bad_tier_llm,
        dialogue_controller=DialogueController(db_path=None),
    )
    r_sw = sw_assistant.handle_turn("Give me full Docker access")
    assert r_sw.turn_log.dialogue_policy == "REJECTED"
    assert r_sw.turn_log.validation_status == ValidationStatus.INVALID
    assert any("superadmin" in err for err in r_sw.turn_log.validation_errors)
    assert r_sw.session_state.slots == {}
    assert r_sw.session_state.workflow_state == WorkflowState.COLLECT_SLOTS


def test_mid_workflow_policy_interruption_preserves_state_and_resumes() -> None:
    assistant = HybridAssistant(
        dialogue_controller=DialogueController(db_path=None),
        rag_engine=_DummyRAGEngine(),
    )

    # Turn 1: Start hardware replacement and fill 2 slots
    r1 = assistant.handle_turn("I am EMP1001 and my laptop AST-LP-2041 needs replacement")
    assert r1.session_state.active_workflow == IntentType.HARDWARE_REPLACEMENT_REQUEST
    assert r1.session_state.workflow_state == WorkflowState.COLLECT_SLOTS
    assert r1.session_state.slots == {"employee_id": "EMP1001", "asset_tag": "AST-LP-2041"}

    # Turn 2: Mid-workflow IT policy interruption (Task 3 Bridge)
    r2 = assistant.handle_turn("Wait, how long can I keep a loaner laptop?")
    assert r2.turn_log.intent == IntentType.IT_POLICY_QA
    assert r2.rag_response is not None
    assert r2.rag_response.citations == ["[DOC02#C02]"]
    assert "14 calendar days" in r2.assistant_response
    # Workflow state & slots MUST remain completely intact
    assert r2.session_state.active_workflow == IntentType.HARDWARE_REPLACEMENT_REQUEST
    assert r2.session_state.workflow_state == WorkflowState.COLLECT_SLOTS
    assert r2.session_state.slots == {"employee_id": "EMP1001", "asset_tag": "AST-LP-2041"}

    # Turn 3: Seamlessly resume workflow
    r3 = assistant.handle_turn("Okay, the issue is battery_failure and urgency is standard")
    assert r3.session_state.workflow_state == WorkflowState.AWAITING_CONFIRMATION
    assert r3.session_state.slots == {
        "employee_id": "EMP1001",
        "asset_tag": "AST-LP-2041",
        "issue_category": "battery_failure",
        "urgency": "standard",
    }

    # Turn 4: Confirm completion
    r4 = assistant.handle_turn("confirm")
    assert r4.session_state.workflow_state == WorkflowState.COMPLETED


def test_deny_at_confirmation_and_clean_reset() -> None:
    assistant = HybridAssistant(dialogue_controller=DialogueController(db_path=None))

    r1 = assistant.handle_turn(
        "Replace keyboard_fault on AST-LP-2041 for EMP1001, urgency standard"
    )
    assert r1.session_state.workflow_state == WorkflowState.AWAITING_CONFIRMATION
    assert r1.session_state.pending_confirmation_token is not None

    # Deny -> CANCELLED, token invalidated, zero ticket created
    r2 = assistant.handle_turn("deny")
    assert r2.session_state.workflow_state == WorkflowState.CANCELLED
    assert r2.session_state.pending_confirmation_token is None
    assert r2.session_state.last_ticket_id is None

    # Reset -> IDLE with empty slots
    r3 = assistant.handle_turn("reset")
    assert r3.session_state.workflow_state == WorkflowState.IDLE
    assert r3.session_state.active_workflow is None
    assert r3.session_state.slots == {}


def test_task2_runner_generates_all_four_traces_and_turn_log_csv(tmp_path) -> None:
    import csv
    import json

    from src.task2_runner import run_task2_traces

    res = run_task2_traces(
        output_dir=tmp_path,
        cache_path=tmp_path / "t2_cache.npz",
    )
    traces = res["traces"]
    assert len(traces) == 4
    by_id = {tr["trace_id"]: tr for tr in traces}

    # Trace 1: Normal completion (>=4 turns)
    assert by_id["T2_NORMAL_HARDWARE"]["turn_count"] >= 4
    assert by_id["T2_NORMAL_HARDWARE"]["final_state"] == "COMPLETED"

    # Trace 2: Slot correction refreshes confirmation token
    t2 = by_id["T2_SLOT_CORRECTION"]
    assert t2["turn_count"] >= 4
    assert t2["final_state"] == "COMPLETED"
    assert len(t2["confirmation_tokens_seen"]) == 2
    assert t2["turns"][-1]["filled_slots"]["asset_tag"] == "AST-MN-3012"
    assert t2["turns"][-1]["filled_slots"]["urgency"] == "urgent"

    # Trace 3: Mid-workflow live DOC03 RAG interruption, resume, cancel & reset (>=5 turns)
    t3 = by_id["T2_INTERRUPT_RESUME_CANCEL"]
    assert t3["turn_count"] >= 5
    assert t3["final_state"] == "IDLE"
    interruption_turn = t3["turns"][2]
    assert interruption_turn["intent"] == "it_policy_qa"
    assert interruption_turn["prior_state"] == "COLLECT_SLOTS"
    assert interruption_turn["updated_state"] == "COLLECT_SLOTS"
    assert any(c.startswith("[DOC03#") for c in interruption_turn["citations"])
    assert t3["turns"][4]["updated_state"] == "CANCELLED"

    # Demo 4: Hallucinated LLM slots rejected without mutating filled_slots
    d4 = by_id["T2_LLM_SLOT_REJECTION"]
    assert len(d4["turns"]) == 2
    for turn in d4["turns"]:
        assert turn["validation_status"] == "REJECTED"
        assert len(turn["validation_errors"]) >= 1
        assert turn["filled_slots"] == {}

    # Verify persisted JSONL & CSV turn-log columns
    jsonl_path = tmp_path / "task2_traces.jsonl"
    csv_path = tmp_path / "task2_turn_logs.csv"
    assert jsonl_path.exists()
    assert len(jsonl_path.read_text(encoding="utf-8").splitlines()) == 4

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == sum(tr["turn_count"] for tr in traces)
    required_cols = {
        "turn_id",
        "user_input",
        "intent",
        "prior_state",
        "updated_state",
        "filled_slots",
        "dialogue_policy",
        "validation_status",
        "assistant_response",
    }
    assert required_cols.issubset(set(rows[0].keys()))

