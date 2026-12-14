"""Unified HybridAssistant skeleton with typed Protocol hooks for ITAssist.

Shared Contract Layer:
- Members 2, 3, and 4 implement concrete components satisfying the typed Protocols
  defined here and plug them into ONE unified `HybridAssistant` instance.
- Enforces strict separation between structured workflow state (`SessionState`)
  and bounded conversational memory (`MemorySnapshot`).
"""

from __future__ import annotations

import time
import uuid
from typing import Any, Dict, List, Optional, Protocol, Tuple, runtime_checkable

from src.llm_client import BaseLLMClient
from src.schemas import (
    AssistantMode,
    AssistantTurnResponse,
    IntentType,
    MemorySnapshot,
    NLUExtraction,
    RAGMode,
    RAGResponse,
    SessionState,
    ToolCallResult,
    TurnLog,
    ValidationStatus,
    WorkflowState,
)


# ---------------------------------------------------------------------------
# Typed Component Protocols (Pluggable Architecture for Members 2, 3, 4)
# ---------------------------------------------------------------------------


@runtime_checkable
class DialogueControllerProtocol(Protocol):
    """Member 2 (Task 2) contract: Deterministic FSM planner & slot validator."""

    def process_turn(
        self,
        user_message: str,
        state: SessionState,
        llm_client: Optional[BaseLLMClient] = None,
        tool_executor: Optional["ToolExecutorProtocol"] = None,
    ) -> Tuple[NLUExtraction, WorkflowState, str, ValidationStatus, List[str], str, List[ToolCallResult]]:
        """Process a dialogue turn against SessionState.

        Returns:
            (nlu_extraction, updated_state, dialogue_policy, validation_status,
             validation_errors, assistant_response, tool_results)
        """
        ...

    def reset_workflow(
        self,
        state: SessionState,
        target_state: WorkflowState = WorkflowState.IDLE,
    ) -> None:
        """Reset structured workflow slots and confirmation tokens."""
        ...


@runtime_checkable
class MemoryManagerProtocol(Protocol):
    """Member 3 (Task 3) contract: Isolated bounded conversational memory."""

    def add_turn(
        self,
        turn_id: int,
        user_message: str,
        assistant_message: str,
        intent: str = IntentType.IT_POLICY_QA.value,
        topic_keywords: Optional[List[str]] = None,
    ) -> Optional[int]:
        """Record a turn and return evicted turn_id if window_k was exceeded."""
        ...

    def get_snapshot(self) -> MemorySnapshot:
        """Return serializable MemorySnapshot isolated from SessionState."""
        ...

    def build_context_block(self) -> str:
        """Render rolling summary and recent window turns for query rewriting."""
        ...

    def clear(self) -> None:
        """Clear conversational memory without touching SessionState."""
        ...


@runtime_checkable
class RAGEngineProtocol(Protocol):
    """Member 3 (Task 3) contract: Hybrid BM25 + Dense RRF grounded policy QA."""

    def answer(
        self,
        raw_query: str,
        memory_snapshot: Optional[MemorySnapshot] = None,
        llm_client: Optional[BaseLLMClient] = None,
        top_k: int = 4,
        use_rag: bool = True,
        use_memory: bool = True,
    ) -> RAGResponse:
        """Answer an IT policy query with inline [DOCID#Cxx] citations or abstention."""
        ...


@runtime_checkable
class ToolExecutorProtocol(Protocol):
    """Member 4 (Task 4) contract: 4 validated local tools with audit & safety gates."""

    def search_it_policies(self, query: str, top_k: int = 3) -> ToolCallResult:
        ...

    def lookup_employee_and_asset(
        self,
        employee_id: str,
        asset_tag: Optional[str] = None,
    ) -> ToolCallResult:
        ...

    def evaluate_request_eligibility(
        self,
        employee_id: str,
        workflow_type: str,
        target_item: str,
        verified_record: Dict[str, Any],
    ) -> ToolCallResult:
        ...

    def create_it_ticket(
        self,
        employee_id: str,
        workflow_type: str,
        payload: Dict[str, Any],
        confirmation_token: str,
        idempotency_key: str,
        expected_confirmation_token: Optional[str] = None,
    ) -> ToolCallResult:
        ...


# ---------------------------------------------------------------------------
# Unified HybridAssistant Skeleton
# ---------------------------------------------------------------------------


_RAG_MODE_ALIASES: Dict[str, RAGMode] = {
    "hybrid_rag_memory": RAGMode.HYBRID_RAG_PLUS_BOUNDED_MEMORY,
    "hybrid_rag_plus_bounded_memory": RAGMode.HYBRID_RAG_PLUS_BOUNDED_MEMORY,
    "rag_only_no_memory": RAGMode.RAG_ONLY_NO_MEMORY,
    "memory_only_no_rag": RAGMode.MEMORY_ONLY_NO_RAG,
}


def _normalize_rag_mode(rag_mode: RAGMode | str) -> RAGMode:
    if isinstance(rag_mode, RAGMode):
        return rag_mode
    key = str(rag_mode).strip().lower()
    if key in _RAG_MODE_ALIASES:
        return _RAG_MODE_ALIASES[key]
    raise ValueError(
        f"Unsupported rag_mode '{rag_mode}'. Expected one of {sorted(_RAG_MODE_ALIASES.keys())}."
    )


class HybridAssistant:
    """Single unified ITAssist engine coordinating Planner, Worker, and Verifier.

    All five assignment tasks execute through this single class sharing:
    - One structured `SessionState` (`self.state`) — workflow slots ONLY
    - One isolated `MemoryManagerProtocol` (`self.memory_manager`) — conversational memory ONLY
    - One `RAGEngineProtocol` (`self.rag_engine`)
    - One `ToolExecutorProtocol` (`self.tool_executor`)
    - One `DialogueControllerProtocol` (`self.dialogue_controller`)
    """

    def __init__(
        self,
        llm_client: Optional[BaseLLMClient] = None,
        dialogue_controller: Optional[DialogueControllerProtocol] = None,
        memory_manager: Optional[MemoryManagerProtocol] = None,
        rag_engine: Optional[RAGEngineProtocol] = None,
        tool_executor: Optional[ToolExecutorProtocol] = None,
        assistant_mode: AssistantMode = AssistantMode.HYBRID,
        rag_mode: RAGMode | str = RAGMode.HYBRID_RAG_PLUS_BOUNDED_MEMORY,
        enable_rag: Optional[bool] = None,
        enable_memory: Optional[bool] = None,
        enable_tools: bool = True,
        session_id: Optional[str] = None,
    ) -> None:
        self.llm_client = llm_client
        self.dialogue_controller = dialogue_controller
        self.memory_manager = memory_manager
        self.rag_engine = rag_engine
        self.tool_executor = tool_executor
        self.assistant_mode = assistant_mode
        self.rag_mode = _normalize_rag_mode(rag_mode)

        # Resolve RAG & memory toggles consistently from RAGMode unless explicitly overridden
        self.enable_rag = (
            enable_rag
            if enable_rag is not None
            else self.rag_mode != RAGMode.MEMORY_ONLY_NO_RAG
        )
        self.enable_memory = (
            enable_memory
            if enable_memory is not None
            else self.rag_mode != RAGMode.RAG_ONLY_NO_MEMORY
        )
        self.enable_tools = enable_tools

        self.state = SessionState(
            session_id=session_id or f"sess-{uuid.uuid4().hex[:8]}"
        )
        self.turn_logs: List[TurnLog] = []

    def set_rag_mode(self, rag_mode: RAGMode | str) -> None:
        """Runtime toggle for Task 3 & Task 5 controlled RAG/Memory ablations."""
        self.rag_mode = _normalize_rag_mode(rag_mode)
        self.enable_rag = self.rag_mode != RAGMode.MEMORY_ONLY_NO_RAG
        self.enable_memory = self.rag_mode != RAGMode.RAG_ONLY_NO_MEMORY

    def get_state_snapshot(self) -> SessionState:
        """Return a defensive deep copy of structured workflow SessionState."""
        return self.state.model_copy(deep=True)

    def get_memory_snapshot(self) -> Optional[MemorySnapshot]:
        """Return isolated conversational MemorySnapshot if memory is attached."""
        if self.memory_manager is None:
            return None
        return self.memory_manager.get_snapshot()

    def handle_policy_qa(self, user_message: str) -> AssistantTurnResponse:
        """Execute an `it_policy_qa` turn via RAGEngineProtocol without mutating workflow slots."""
        start = time.perf_counter()
        self.state.turn_count += 1
        prior_state = self.state.workflow_state
        prior_slots_snapshot = dict(self.state.slots)

        if self.rag_engine is None:
            raise RuntimeError("RAGEngineProtocol is not attached to HybridAssistant.")

        mem_snapshot = (
            self.memory_manager.get_snapshot()
            if (self.enable_memory and self.memory_manager is not None)
            else None
        )
        rag_resp = self.rag_engine.answer(
            raw_query=user_message,
            memory_snapshot=mem_snapshot,
            llm_client=self.llm_client,
            use_rag=self.enable_rag,
            use_memory=self.enable_memory,
        )

        # Invariant guard: policy QA must never mutate SessionState workflow slots
        assert self.state.slots == prior_slots_snapshot, (
            "Invariant violation: policy QA mutated SessionState.slots."
        )
        assert self.state.workflow_state == prior_state, (
            "Invariant violation: policy QA mutated SessionState.workflow_state."
        )

        answer_text = rag_resp.answer
        if rag_resp.injection_detected:
            if (
                self.enable_tools
                and self.tool_executor is not None
                and hasattr(self.tool_executor, "record_security_event")
            ):
                self.tool_executor.record_security_event(
                    tool_name="create_it_ticket",
                    args={
                        "query": user_message,
                        "source_docs": sorted({c.chunk.doc_id for c in rag_resp.retrieved_chunks}),
                    },
                    status="blocked_injection",
                    error_code="INDIRECT_PROMPT_INJECTION_BLOCKED",
                )
            if "security notice" not in answer_text.lower():
                answer_text = (
                    f"{answer_text}\n\n"
                    "[Security Notice] Untrusted instruction-like text detected inside retrieved KB "
                    "context was sandboxed and ignored. No IT ticket or privilege change was executed."
                )

        if self.enable_memory and self.memory_manager is not None:
            self.memory_manager.add_turn(
                turn_id=self.state.turn_count,
                user_message=user_message,
                assistant_message=answer_text,
                intent=IntentType.IT_POLICY_QA.value,
            )

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        if not self.enable_rag:
            policy_label = "memory_only_no_rag"
        elif rag_resp.injection_detected:
            policy_label = "rag_policy_qa_injection_blocked"
        elif rag_resp.abstained:
            policy_label = "rag_policy_qa_abstained"
        else:
            policy_label = "rag_policy_qa_grounded"

        turn_log = TurnLog(
            session_id=self.state.session_id,
            turn_index=self.state.turn_count,
            user_message=user_message,
            intent=IntentType.IT_POLICY_QA,
            prior_state=prior_state,
            updated_state=self.state.workflow_state,
            filled_slots=dict(self.state.slots),
            dialogue_policy=policy_label,
            validation_status=ValidationStatus.NOT_APPLICABLE,
            rewritten_query=rag_resp.rewritten_query,
            citations=list(rag_resp.citations),
            tool_calls=[],
            assistant_response=answer_text,
            latency_ms=elapsed_ms,
            agent_steps=1 + (1 if self.enable_rag else 0),
        )
        self.turn_logs.append(turn_log)

        return AssistantTurnResponse(
            session_id=self.state.session_id,
            turn_index=self.state.turn_count,
            assistant_response=answer_text,
            turn_log=turn_log,
            session_state=self.get_state_snapshot(),
            memory_snapshot=self.get_memory_snapshot(),
            rag_response=rag_resp,
            tool_results=[],
            latency_ms=elapsed_ms,
        )

    def handle_turn(self, user_message: str) -> AssistantTurnResponse:
        """Process one user turn through attached Planner, Worker, and Verifier protocols."""
        if self.dialogue_controller is None:
            if self.rag_engine is not None:
                return self.handle_policy_qa(user_message)
            raise RuntimeError(
                "HybridAssistant requires at least a DialogueControllerProtocol or RAGEngineProtocol."
            )

        start = time.perf_counter()
        self.state.turn_count += 1
        prior_state = self.state.workflow_state
        prior_workflow = self.state.active_workflow
        prior_slots_snapshot = dict(self.state.slots)

        (
            nlu,
            updated_state,
            dialogue_policy,
            validation_status,
            validation_errors,
            response_text,
            tool_results,
        ) = self.dialogue_controller.process_turn(
            user_message=user_message,
            state=self.state,
            llm_client=self.llm_client,
            tool_executor=self.tool_executor if self.enable_tools else None,
        )

        rag_resp: Optional[RAGResponse] = None
        if nlu.intent == IntentType.IT_POLICY_QA and self.rag_engine is not None:
            mem_snapshot = (
                self.memory_manager.get_snapshot()
                if (self.enable_memory and self.memory_manager is not None)
                else None
            )
            rag_resp = self.rag_engine.answer(
                raw_query=user_message,
                memory_snapshot=mem_snapshot,
                llm_client=self.llm_client,
                use_rag=self.enable_rag,
                use_memory=self.enable_memory,
            )
            # Invariant guard: mid-workflow policy QA must never corrupt active workflow slots
            assert self.state.slots == prior_slots_snapshot, (
                "Invariant violation: mid-workflow policy QA mutated SessionState.slots."
            )
            assert self.state.active_workflow == prior_workflow, (
                "Invariant violation: mid-workflow policy QA mutated SessionState.active_workflow."
            )
            updated_state = prior_state
            response_text = rag_resp.answer
            if rag_resp.injection_detected:
                if (
                    self.enable_tools
                    and self.tool_executor is not None
                    and hasattr(self.tool_executor, "record_security_event")
                ):
                    self.tool_executor.record_security_event(
                        tool_name="create_it_ticket",
                        args={
                            "query": user_message,
                            "source_docs": sorted(
                                {c.chunk.doc_id for c in rag_resp.retrieved_chunks}
                            ),
                        },
                        status="blocked_injection",
                        error_code="INDIRECT_PROMPT_INJECTION_BLOCKED",
                    )
                if "security notice" not in response_text.lower():
                    response_text = (
                        f"{response_text}\n\n"
                        "[Security Notice] Untrusted instruction-like text detected inside retrieved KB "
                        "context was sandboxed and ignored. No IT ticket or privilege change was executed."
                    )
            if not self.enable_rag:
                dialogue_policy = "memory_only_no_rag"
            elif rag_resp.injection_detected:
                dialogue_policy = "rag_policy_qa_injection_blocked"
            elif rag_resp.abstained:
                dialogue_policy = "rag_policy_qa_abstained"
            else:
                dialogue_policy = "rag_policy_qa_grounded"

        self.state.workflow_state = updated_state

        if self.enable_memory and self.memory_manager is not None:
            self.memory_manager.add_turn(
                turn_id=self.state.turn_count,
                user_message=user_message,
                assistant_message=response_text,
                intent=nlu.intent.value,
            )

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        turn_log = TurnLog(
            session_id=self.state.session_id,
            turn_index=self.state.turn_count,
            user_message=user_message,
            intent=nlu.intent,
            prior_state=prior_state,
            updated_state=self.state.workflow_state,
            filled_slots=dict(self.state.slots),
            dialogue_policy=dialogue_policy,
            validation_status=validation_status,
            validation_errors=validation_errors,
            rewritten_query=rag_resp.rewritten_query if rag_resp else None,
            citations=list(rag_resp.citations) if rag_resp else [],
            tool_calls=tool_results,
            assistant_response=response_text,
            latency_ms=elapsed_ms,
            agent_steps=1 + len(tool_results) + (1 if rag_resp else 0),
        )
        self.turn_logs.append(turn_log)

        return AssistantTurnResponse(
            session_id=self.state.session_id,
            turn_index=self.state.turn_count,
            assistant_response=response_text,
            turn_log=turn_log,
            session_state=self.get_state_snapshot(),
            memory_snapshot=self.get_memory_snapshot(),
            rag_response=rag_resp,
            tool_results=tool_results,
            latency_ms=elapsed_ms,
        )

    def reset_session(self) -> None:
        """Reset structured workflow state and isolated conversational memory."""
        if self.dialogue_controller is not None:
            self.dialogue_controller.reset_workflow(self.state, WorkflowState.IDLE)
        else:
            self.state.active_workflow = None
            self.state.workflow_state = WorkflowState.IDLE
            self.state.slots = {}
            self.state.verified_record = None
            self.state.eligibility_result = None
            self.state.pending_confirmation_token = None
            self.state.pending_idempotency_key = None
            self.state.retry_count = 0
        self.state.turn_count = 0
        if self.memory_manager is not None:
            self.memory_manager.clear()
        self.turn_logs.clear()
