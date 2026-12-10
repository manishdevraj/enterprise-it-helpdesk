"""Unified HybridAssistant Engine ("ITAssist").

Shared Ownership: Tasks 2, 3, and 4 integrate here.
Rule: All 5 assignment tasks MUST execute against this single unified engine
sharing one SessionState, one BoundedMemory, one HybridRAGEngine, and one ToolExecutor.
"""

from __future__ import annotations

import uuid
from typing import List, Optional

from src.llm_client import LLMClient
from src.memory_manager import BoundedMemory
from src.rag_engine import HybridRAGEngine
from src.schemas import SessionState, TurnTrace
from src.state_manager import StateManager
from src.tools import ToolExecutor


class HybridAssistant:
    """Single unified ITAssist conversational engine (Planner + Worker + Verifier)."""

    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        state_manager: Optional[StateManager] = None,
        memory: Optional[BoundedMemory] = None,
        rag_engine: Optional[HybridRAGEngine] = None,
        tool_executor: Optional[ToolExecutor] = None,
        enable_rag: bool = True,
        enable_memory: bool = True,
        enable_tools: bool = True,
        mode: str = "hybrid",
        session_id: Optional[str] = None,
    ) -> None:
        self.llm_client = llm_client
        self.state_manager = state_manager or StateManager()
        self.memory = memory or BoundedMemory()
        self.rag_engine = rag_engine
        self.tool_executor = tool_executor
        self.enable_rag = enable_rag
        self.enable_memory = enable_memory
        self.enable_tools = enable_tools
        self.mode = mode  # "hybrid" | "rules_only" | "llm_centric"
        self.state = SessionState(session_id=session_id or f"sess-{uuid.uuid4().hex[:8]}")
        self.traces: List[TurnTrace] = []

    def handle_turn(self, user_message: str) -> TurnTrace:
        """Process one user turn through the unified Planner-Worker-Verifier pipeline."""
        raise NotImplementedError(
            "Tasks 2–4 owners: implement unified HybridAssistant.handle_turn()."
        )

    def reset_session(self) -> None:
        """Reset both structured workflow state and isolated conversational memory."""
        self.state_manager.reset_workflow(self.state)
        self.state.turn_count = 0
        self.memory.clear()
        self.traces.clear()
