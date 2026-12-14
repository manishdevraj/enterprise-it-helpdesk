"""Isolated Bounded Conversational Memory Manager (Task 3 — Step 2).

Implements `BoundedMemoryManager` satisfying `MemoryManagerProtocol` in
`src/assistant.py`:
- Sliding window of the most recent `window_k=3` turns
- Explicit FIFO eviction of oldest turns into a bounded `rolling_summary`
  (capped at <= 120 words) with evicted turn IDs tracked in `evicted_turn_ids`
- Provides `get_context_for_rewriter()` and `get_snapshot() -> MemorySnapshot`
- Strict state isolation: NEVER imports, reads, or mutates `SessionState.slots`
  or workflow FSM transitions.
"""

from __future__ import annotations

import re
from typing import List, Optional

from src.llm_client import BaseLLMClient
from src.schemas import IntentType, MemorySnapshot, MemoryTurn

_TOPIC_PATTERNS: List[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bvpn[\s_-]*split[\s_-]*tunnel\b", re.IGNORECASE), "VPN split-tunnel"),
    (re.compile(r"\b(vpn|mfa|fido2|yubikey|authenticator)\b", re.IGNORECASE), "VPN and MFA"),
    (re.compile(r"\bloaner\b", re.IGNORECASE), "loaner device"),
    (re.compile(r"\b(hardware\s+refresh|laptop\s+refresh|replacement|warranty|chargeback)\b", re.IGNORECASE), "hardware replacement and warranty"),
    (re.compile(r"\b(docker_business|docker\s+business|docker)\b", re.IGNORECASE), "Docker_Business"),
    (re.compile(r"\b(jetbrains_allproducts|jetbrains)\b", re.IGNORECASE), "JetBrains_AllProducts"),
    (re.compile(r"\b(figma_pro|figma)\b", re.IGNORECASE), "Figma_Pro"),
    (re.compile(r"\b(tableau_creator|tableau)\b", re.IGNORECASE), "Tableau_Creator"),
    (re.compile(r"\b(elevated\s+tier|elevated\s+access|least\s+privilege|recertification)\b", re.IGNORECASE), "elevated access and recertification"),
    (re.compile(r"\b(byod|mdm|selective\s+container\s+wipe|personal\s+phone)\b", re.IGNORECASE), "BYOD and MDM"),
    (re.compile(r"\b(bitlocker|filevault|full-disk\s+encryption|cloud\s+backup)\b", re.IGNORECASE), "backup and encryption"),
    (re.compile(r"\b(offboarding|onboarding|asset\s+return)\b", re.IGNORECASE), "asset onboarding and offboarding"),
    (re.compile(r"\b(sla|escalation|urgent\s+sla)\b", re.IGNORECASE), "IT Help Desk SLA"),
    (re.compile(r"\b(os_boot_failure|boot\s+failure|battery_failure|swollen\s+battery)\b", re.IGNORECASE), "hardware troubleshooting"),
]


def extract_topic_keywords(text: str, topic_hint: Optional[str] = None) -> List[str]:
    """Deterministically extract salient Enterprise IT policy topic phrases from text."""
    found: List[str] = []
    if topic_hint and topic_hint.strip():
        found.append(topic_hint.strip())
    for pattern, label in _TOPIC_PATTERNS:
        if pattern.search(text) and label not in found:
            found.append(label)
    return found


def _cap_words(text: str, max_words: int) -> str:
    """Truncate oldest leading words so rolling_summary stays strictly <= max_words."""
    words = text.split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[-max_words:])


class BoundedMemoryManager:
    """Sliding-window (window_k=3) + bounded rolling summary (<=120 words) memory.

    Strictly decoupled from `SessionState` and workflow FSM slots.
    """

    def __init__(
        self,
        window_k: int = 3,
        max_summary_words: int = 120,
        llm_client: Optional[BaseLLMClient] = None,
    ) -> None:
        if window_k < 1:
            raise ValueError(f"window_k must be >= 1, got {window_k}.")
        if max_summary_words < 20:
            raise ValueError(f"max_summary_words must be >= 20, got {max_summary_words}.")

        self.window_k = window_k
        self.max_summary_words = max_summary_words
        self._llm_client = llm_client
        self._window_turns: List[MemoryTurn] = []
        self._rolling_summary: str = ""
        self._evicted_turn_ids: List[int] = []
        self._total_turns_seen: int = 0

    def add_turn(
        self,
        turn_id: int,
        user_message: str,
        assistant_message: str,
        intent: str = IntentType.IT_POLICY_QA.value,
        topic_keywords: Optional[List[str]] = None,
        topic_hint: Optional[str] = None,
    ) -> Optional[int]:
        """Append a turn; if window_k is exceeded, evict oldest turn into rolling_summary.

        Returns:
            The evicted `turn_id` if an eviction occurred, otherwise `None`.
        """
        self._total_turns_seen += 1
        evicted_id: Optional[int] = None
        if len(self._window_turns) >= self.window_k:
            evicted_id = self.evict_oldest_to_summary()

        keywords = list(topic_keywords or [])
        for kw in extract_topic_keywords(f"{user_message} {assistant_message}", topic_hint=topic_hint):
            if kw not in keywords:
                keywords.append(kw)

        self._window_turns.append(
            MemoryTurn(
                turn_id=turn_id,
                user_message=user_message.strip(),
                assistant_message=assistant_message.strip(),
                intent=intent,
                topic_keywords=keywords,
            )
        )
        return evicted_id

    def evict_oldest_to_summary(self) -> int:
        """Evict window_turns[0], record its ID, and compress into rolling_summary (<=120 words)."""
        oldest = self._window_turns.pop(0)
        self._evicted_turn_ids.append(oldest.turn_id)

        topic_tag = f" ({', '.join(oldest.topic_keywords[:2])})" if oldest.topic_keywords else ""
        u_brief = " ".join(oldest.user_message.split()[:14])
        a_brief = " ".join(oldest.assistant_message.split()[:16])
        evicted_line = f"[T{oldest.turn_id}{topic_tag}] User asked: {u_brief}; Assistant answered: {a_brief}."

        if self._llm_client is not None:
            try:
                prompt = (
                    f"Existing summary:\n{self._rolling_summary or 'None'}\n\n"
                    f"Newly evicted turn:\n{evicted_line}\n\n"
                    f"Produce an updated concise factual summary in <= {self.max_summary_words} words "
                    "preserving key IT policy topics and entities."
                )
                compressed = self._llm_client.generate(
                    prompt=prompt,
                    max_new_tokens=160,
                    temperature=0.0,
                ).strip()
                if compressed:
                    self._rolling_summary = _cap_words(compressed, self.max_summary_words)
                    return oldest.turn_id
            except Exception:
                pass

        combined = f"{self._rolling_summary} {evicted_line}".strip()
        self._rolling_summary = _cap_words(combined, self.max_summary_words)
        return oldest.turn_id

    def get_snapshot(self) -> MemorySnapshot:
        """Return an immutable serializable MemorySnapshot isolated from SessionState."""
        return MemorySnapshot(
            window_turns=[t.model_copy(deep=True) for t in self._window_turns],
            rolling_summary=self._rolling_summary,
            evicted_turn_ids=list(self._evicted_turn_ids),
            total_turns_seen=self._total_turns_seen,
        )

    def get_context_for_rewriter(self) -> str:
        """Render rolling summary + recent window_k turns for contextual query rewriting."""
        parts: List[str] = []
        if self._rolling_summary:
            parts.append(f"Rolling Summary (evicted turns {self._evicted_turn_ids}): {self._rolling_summary}")
        if self._window_turns:
            turn_lines = [
                f"Turn {t.turn_id} | User: {t.user_message} | Assistant: {t.assistant_message}"
                for t in self._window_turns
            ]
            parts.append("Recent Turns:\n" + "\n".join(turn_lines))
        return "\n\n".join(parts)

    def build_context_block(self) -> str:
        """Protocol alias for `get_context_for_rewriter()` (`MemoryManagerProtocol`)."""
        return self.get_context_for_rewriter()

    def clear(self) -> None:
        """Clear conversational memory only; never touches SessionState."""
        self._window_turns.clear()
        self._rolling_summary = ""
        self._evicted_turn_ids.clear()
        self._total_turns_seen = 0


# Backward-compatible alias for scaffold imports
BoundedMemory = BoundedMemoryManager
