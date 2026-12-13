"""Contract tests for the ITAssist shared interface layer.

Verifies:
1. Shared Pydantic v2 schemas, enums, regex constants, and validation helpers.
2. Remote-Lab-safe LLM client abstraction and deterministic JSON extraction.
3. Strict state-vs-memory isolation (SessionState vs. MemorySnapshot).
4. Unified HybridAssistant Protocol wiring for Members 2, 3, and 4.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import pytest
from pydantic import ValidationError

from src import (
    ASSET_TAG_REGEX,
    EMP_ID_REGEX,
    AccessTier,
    AssistantMode,
    AssistantTurnResponse,
    AuditEntry,
    BaseLLMClient,
    DialogueControllerProtocol,
    DocChunk,
    HardwareReplacementSlots,
    HybridAssistant,
    IntentType,
    IssueCategory,
    LocalTransformersLLMClient,
    MemoryManagerProtocol,
    MemorySnapshot,
    MemoryTurn,
    MockLLMClient,
    NLUExtraction,
    OllamaLLMClient,
    RAGEngineProtocol,
    RAGMode,
    RAGResponse,
    RetrievedChunk,
    SessionState,
    SoftwareAccessSlots,
    ToolCallResult,
    ToolExecutorProtocol,
    TurnLog,
    UrgencyLevel,
    ValidationStatus,
    WorkflowState,
    extract_json_from_text,
    validate_asset_tag,
    validate_business_justification,
    validate_employee_id,
)


# ---------------------------------------------------------------------------
# 1. Pydantic Schema, Enum & Validator Contract Tests
# ---------------------------------------------------------------------------


def test_enums_and_regex_constants() -> None:
    assert EMP_ID_REGEX.match("EMP1001")
    assert not EMP_ID_REGEX.match("EMP99")
    assert ASSET_TAG_REGEX.match("AST-LT-1001")
    assert not ASSET_TAG_REGEX.match("AST-999")

    assert AssistantMode.HYBRID.value == "hybrid"
    assert AssistantMode.RULES_ONLY.value == "rules_only"
    assert AssistantMode.LLM_CENTRIC.value == "llm_centric"

    assert RAGMode.RAG_ONLY_NO_MEMORY.value == "rag_only_no_memory"
    assert RAGMode.MEMORY_ONLY_NO_RAG.value == "memory_only_no_rag"
    assert RAGMode.HYBRID_RAG_PLUS_BOUNDED_MEMORY.value == "hybrid_rag_plus_bounded_memory"


def test_validation_helpers_and_slot_models() -> None:
    assert validate_employee_id(" EMP1042 ") == "EMP1042"
    assert validate_asset_tag(" AST-DT-2048 ") == "AST-DT-2048"
    assert validate_business_justification("Need Docker for CI builds") == "Need Docker for CI builds"

    with pytest.raises(ValueError):
        validate_employee_id("INVALID")
    with pytest.raises(ValueError):
        validate_asset_tag("AST-999")
    with pytest.raises(ValueError):
        validate_business_justification("too short")

    hw = HardwareReplacementSlots(
        employee_id="EMP1001",
        asset_tag="AST-LT-1001",
        issue_category=IssueCategory.BATTERY_FAILURE,
        urgency=UrgencyLevel.URGENT,
    )
    assert hw.urgency == UrgencyLevel.URGENT

    sw = SoftwareAccessSlots(
        employee_id="EMP1002",
        software_name="Docker_Business",
        access_tier=AccessTier.ELEVATED,
        business_justification="Required for container debugging in sprint 4.",
    )
    assert sw.access_tier == AccessTier.ELEVATED

    with pytest.raises(ValidationError):
        SoftwareAccessSlots(access_tier="superadmin")  # type: ignore[arg-type]


def test_task3_and_task4_schema_contracts() -> None:
    chunk = DocChunk(
        chunk_id="DOC04#C01",
        doc_id="DOC04",
        title="VPN & MFA Access Policy",
        section="Split-Tunnel Eligibility",
        text="Engineering L4+ employees may request VPN split-tunnel access.",
        word_count=9,
        char_start=0,
        char_end=63,
    )
    assert chunk.citation_tag == "[DOC04#C01]"

    with pytest.raises(ValidationError):
        DocChunk(
            chunk_id="DOC04#C02",
            doc_id="DOC04",
            title="Bad Offsets",
            section="Test",
            text="Invalid offsets",
            word_count=2,
            char_start=50,
            char_end=20,
        )

    retrieved = RetrievedChunk(
        chunk=chunk,
        bm25_score=4.2,
        dense_score=0.81,
        rrf_score=0.032,
        rank=1,
    )
    assert retrieved.citation == "[DOC04#C01]"

    rag_resp = RAGResponse(
        raw_query="Does it need manager approval?",
        rewritten_query="Does VPN split-tunnel access require manager approval?",
        retrieved_chunks=[retrieved],
        prompt_used="<UNTRUSTED_KB_CONTEXT>...</UNTRUSTED_KB_CONTEXT>",
        answer="Yes, VPN split-tunnel requires manager approval [DOC04#C01].",
        citations=["[DOC04#C01]"],
        abstained=False,
        abstention_reason=None,
        latency_ms=18.4,
    )
    assert rag_resp.citations == ["[DOC04#C01]"]

    tool_ok = ToolCallResult(
        tool_name="create_it_ticket",
        success=True,
        data={"ticket_id": "TKT-0001"},
        retries_used=2,
        confirmation_verified=True,
        idempotency_key="idem-1234",
        trace_id="tr-001",
    )
    assert tool_ok.retries_used == 2

    # Enforce max_retries=2 cap at schema level
    with pytest.raises(ValidationError):
        ToolCallResult(tool_name="create_it_ticket", success=False, retries_used=3)

    audit = AuditEntry(
        trace_id="tr-001",
        tool_name="create_it_ticket",
        args_hash="abc123",
        status="success",
        confirmation_verified=True,
        idempotency_key="idem-1234",
    )
    assert audit.confirmation_verified is True


# ---------------------------------------------------------------------------
# 2. LLM Client & Deterministic JSON Parsing Tests
# ---------------------------------------------------------------------------


def test_extract_json_from_text_variants() -> None:
    assert extract_json_from_text('{"intent": "it_policy_qa", "slots": {}}') == {
        "intent": "it_policy_qa",
        "slots": {},
    }

    fenced = 'Sure! Here is the result:\n```json\n{"intent": "hardware_replacement_request", "employee_id": "EMP1001"}\n```'
    assert extract_json_from_text(fenced)["employee_id"] == "EMP1001"

    prose_wrapped = 'Analysis complete: {"access_tier": "standard", "nested": {"ok": true}} end.'
    parsed = extract_json_from_text(prose_wrapped)
    assert parsed["nested"]["ok"] is True

    with pytest.raises(ValueError):
        extract_json_from_text("No JSON here at all.")
    with pytest.raises(ValueError):
        extract_json_from_text("[1, 2, 3]")


def test_llm_client_abstractions_and_mock_json() -> None:
    local = LocalTransformersLLMClient()
    assert isinstance(local, BaseLLMClient)
    assert local.model_id == "Qwen/Qwen2.5-1.5B-Instruct"

    ollama = OllamaLLMClient()
    assert isinstance(ollama, BaseLLMClient)
    assert ollama.base_url == "http://localhost:11434"

    mock = MockLLMClient(
        responses=['```json\n{"intent": "software_access_request", "extracted_slots": {"software_name": "Figma_Pro"}}\n```']
    )
    extracted = mock.extract_json("I need Figma_Pro")
    assert extracted["intent"] == "software_access_request"
    assert len(mock.calls) == 1


# ---------------------------------------------------------------------------
# 3. State-vs-Memory Strict Isolation Tests
# ---------------------------------------------------------------------------


def test_session_state_and_memory_snapshot_strict_isolation() -> None:
    state = SessionState(
        session_id="sess-iso-1",
        active_workflow=IntentType.HARDWARE_REPLACEMENT_REQUEST,
        workflow_state=WorkflowState.COLLECT_SLOTS,
        slots={"employee_id": "EMP1001"},
    )
    assert state.slots == {"employee_id": "EMP1001"}

    # SessionState forbids conversational memory fields
    with pytest.raises(ValidationError):
        SessionState(
            session_id="sess-iso-bad",
            rolling_summary="leaked memory",  # type: ignore[call-arg]
        )

    # MemorySnapshot forbids workflow slot fields
    with pytest.raises(ValidationError):
        MemorySnapshot(
            slots={"employee_id": "EMP1001"},  # type: ignore[call-arg]
        )


# ---------------------------------------------------------------------------
# 4. Typed Protocol Wiring Tests for HybridAssistant
# ---------------------------------------------------------------------------


class _FakeMemoryManager:
    def __init__(self, window_k: int = 3) -> None:
        self.window_k = window_k
        self._turns: List[MemoryTurn] = []
        self._evicted: List[int] = []
        self._summary: str = ""
        self._total = 0

    def add_turn(
        self,
        turn_id: int,
        user_message: str,
        assistant_message: str,
        intent: str = IntentType.IT_POLICY_QA.value,
        topic_keywords: Optional[List[str]] = None,
    ) -> Optional[int]:
        self._total += 1
        evicted_id = None
        if len(self._turns) >= self.window_k:
            oldest = self._turns.pop(0)
            evicted_id = oldest.turn_id
            self._evicted.append(evicted_id)
            self._summary = (self._summary + f" T{evicted_id}:{oldest.user_message[:20]}").strip()
        self._turns.append(
            MemoryTurn(
                turn_id=turn_id,
                user_message=user_message,
                assistant_message=assistant_message,
                intent=intent,
                topic_keywords=list(topic_keywords or []),
            )
        )
        return evicted_id

    def get_snapshot(self) -> MemorySnapshot:
        return MemorySnapshot(
            window_turns=list(self._turns),
            rolling_summary=self._summary,
            evicted_turn_ids=list(self._evicted),
            total_turns_seen=self._total,
        )

    def build_context_block(self) -> str:
        return self._summary

    def clear(self) -> None:
        self._turns.clear()
        self._evicted.clear()
        self._summary = ""
        self._total = 0


class _FakeRAGEngine:
    def answer(
        self,
        raw_query: str,
        memory_snapshot: Optional[MemorySnapshot] = None,
        llm_client: Optional[BaseLLMClient] = None,
        top_k: int = 4,
        use_rag: bool = True,
        use_memory: bool = True,
    ) -> RAGResponse:
        rewritten = (
            f"{raw_query} [ctx:{memory_snapshot.total_turns_seen}]"
            if (use_memory and memory_snapshot is not None)
            else raw_query
        )
        return RAGResponse(
            raw_query=raw_query,
            rewritten_query=rewritten,
            retrieved_chunks=[],
            prompt_used="stub-prompt",
            answer="Grounded IT policy answer [DOC01#C01]." if use_rag else "Ungrounded memory-only answer.",
            citations=["[DOC01#C01]"] if use_rag else [],
            abstained=False,
            latency_ms=2.5,
        )


class _FakeDialogueController:
    def process_turn(
        self,
        user_message: str,
        state: SessionState,
        llm_client: Optional[BaseLLMClient] = None,
        tool_executor: Optional[ToolExecutorProtocol] = None,
    ) -> Tuple[NLUExtraction, WorkflowState, str, ValidationStatus, List[str], str, List[ToolCallResult]]:
        if "policy" in user_message.lower():
            return (
                NLUExtraction(intent=IntentType.IT_POLICY_QA),
                state.workflow_state,  # Preserve active workflow state on interruption
                "policy_interruption",
                ValidationStatus.NOT_APPLICABLE,
                [],
                "",
                [],
            )
        state.active_workflow = IntentType.HARDWARE_REPLACEMENT_REQUEST
        state.slots["employee_id"] = "EMP1001"
        return (
            NLUExtraction(
                intent=IntentType.HARDWARE_REPLACEMENT_REQUEST,
                extracted_slots={"employee_id": "EMP1001"},
            ),
            WorkflowState.COLLECT_SLOTS,
            "collect_missing_slots",
            ValidationStatus.INCOMPLETE,
            [],
            "Please provide your asset tag.",
            [],
        )

    def reset_workflow(
        self,
        state: SessionState,
        target_state: WorkflowState = WorkflowState.IDLE,
    ) -> None:
        state.active_workflow = None
        state.workflow_state = target_state
        state.slots = {}


class _FakeToolExecutor:
    def search_it_policies(self, query: str, top_k: int = 3) -> ToolCallResult:
        return ToolCallResult(tool_name="search_it_policies", success=True)

    def lookup_employee_and_asset(
        self, employee_id: str, asset_tag: Optional[str] = None
    ) -> ToolCallResult:
        return ToolCallResult(tool_name="lookup_employee_and_asset", success=True)

    def evaluate_request_eligibility(
        self,
        employee_id: str,
        workflow_type: str,
        target_item: str,
        verified_record: Dict[str, Any],
    ) -> ToolCallResult:
        return ToolCallResult(tool_name="evaluate_request_eligibility", success=True)

    def create_it_ticket(
        self,
        employee_id: str,
        workflow_type: str,
        payload: Dict[str, Any],
        confirmation_token: str,
        idempotency_key: str,
        expected_confirmation_token: Optional[str] = None,
    ) -> ToolCallResult:
        return ToolCallResult(tool_name="create_it_ticket", success=True, confirmation_verified=True)


def test_protocols_and_unified_assistant_wiring() -> None:
    controller = _FakeDialogueController()
    memory = _FakeMemoryManager(window_k=3)
    rag = _FakeRAGEngine()
    tools = _FakeToolExecutor()

    assert isinstance(controller, DialogueControllerProtocol)
    assert isinstance(memory, MemoryManagerProtocol)
    assert isinstance(rag, RAGEngineProtocol)
    assert isinstance(tools, ToolExecutorProtocol)

    assistant = HybridAssistant(
        llm_client=MockLLMClient(),
        dialogue_controller=controller,
        memory_manager=memory,
        rag_engine=rag,
        tool_executor=tools,
        assistant_mode=AssistantMode.HYBRID,
        rag_mode=RAGMode.HYBRID_RAG_PLUS_BOUNDED_MEMORY,
    )

    # Turn 1: Start hardware replacement workflow
    r1 = assistant.handle_turn("I am EMP1001 and need a laptop replacement")
    assert isinstance(r1, AssistantTurnResponse)
    assert r1.session_state.workflow_state == WorkflowState.COLLECT_SLOTS
    assert r1.session_state.slots == {"employee_id": "EMP1001"}
    assert r1.memory_snapshot is not None
    assert r1.memory_snapshot.total_turns_seen == 1

    # Turn 2: Mid-workflow IT policy interruption must NOT corrupt SessionState.slots
    r2 = assistant.handle_turn("Quick policy question about laptop warranty")
    assert r2.session_state.workflow_state == WorkflowState.COLLECT_SLOTS
    assert r2.session_state.slots == {"employee_id": "EMP1001"}
    assert r2.rag_response is not None
    assert r2.rag_response.citations == ["[DOC01#C01]"]
    assert r2.turn_log.rewritten_query == "Quick policy question about laptop warranty [ctx:1]"
    assert r2.memory_snapshot is not None
    assert r2.memory_snapshot.total_turns_seen == 2

    # Reset clears both workflow state and conversational memory
    assistant.reset_session()
    assert assistant.state.workflow_state == WorkflowState.IDLE
    assert assistant.state.slots == {}
    assert assistant.get_memory_snapshot().total_turns_seen == 0  # type: ignore[union-attr]


def test_rag_mode_ablation_flags() -> None:
    rag_only = HybridAssistant(
        rag_engine=_FakeRAGEngine(),
        memory_manager=_FakeMemoryManager(),
        rag_mode=RAGMode.RAG_ONLY_NO_MEMORY,
    )
    assert rag_only.enable_rag is True
    assert rag_only.enable_memory is False
    resp = rag_only.handle_turn("What is the warranty period?")
    assert resp.rag_response is not None
    assert resp.rag_response.rewritten_query == "What is the warranty period?"
    assert resp.memory_snapshot is not None
    assert resp.memory_snapshot.total_turns_seen == 0

    mem_only = HybridAssistant(
        rag_engine=_FakeRAGEngine(),
        memory_manager=_FakeMemoryManager(),
        rag_mode=RAGMode.MEMORY_ONLY_NO_RAG,
    )
    assert mem_only.enable_rag is False
    assert mem_only.enable_memory is True
    resp_mem = mem_only.handle_turn("What is the warranty period?")
    assert resp_mem.rag_response is not None
    assert resp_mem.rag_response.citations == []
    assert resp_mem.turn_log.dialogue_policy == "memory_only_no_rag"
