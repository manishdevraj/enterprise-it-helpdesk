"""Isolated Bounded Conversational Memory (last-K turns + rolling summary).

Owner: Task 3
Rules:
- Strictly isolated from SessionState structured workflow slots.
- Supports contextual query rewriting for pronouns/ellipsis/earlier-turn references.
- Configurable on/off for Task 3 controlled ablation studies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional


@dataclass
class MemoryTurn:
    """Single user/assistant exchange stored in BoundedMemory."""

    turn_index: int
    user_message: str
    assistant_message: str
    topic_hint: Optional[str] = None


class BoundedMemory:
    """Last-K turn window + bounded rolling summary for conversational context."""

    def __init__(self, max_recent_turns: int = 4, max_summary_chars: int = 600) -> None:
        self.max_recent_turns = max_recent_turns
        self.max_summary_chars = max_summary_chars
        self.recent_turns: List[MemoryTurn] = []
        self.rolling_summary: str = ""

    def add_turn(
        self,
        turn_index: int,
        user_message: str,
        assistant_message: str,
        topic_hint: Optional[str] = None,
    ) -> None:
        """Append a turn and fold evicted turns into the bounded rolling summary."""
        raise NotImplementedError("Task 3 owner: implement BoundedMemory.add_turn().")

    def rewrite_query(self, user_query: str) -> str:
        """Resolve pronouns/ellipsis using recent turns + rolling summary."""
        raise NotImplementedError("Task 3 owner: implement contextual query rewriting.")

    def get_context_text(self) -> str:
        """Render bounded rolling summary + recent K turns for prompt context."""
        raise NotImplementedError("Task 3 owner: implement BoundedMemory.get_context_text().")

    def clear(self) -> None:
        """Reset conversational memory without touching SessionState."""
        self.recent_turns.clear()
        self.rolling_summary = ""
