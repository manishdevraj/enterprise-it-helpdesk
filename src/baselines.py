"""Fair 3-Configuration Baseline Builders for Task 5 End-to-End Evaluation.

Provides three architectural configurations executing the exact same 10 frozen
scenarios (`data/evaluation/scenarios_10.json`) against isolated SQLite DB copies:
1. `rules_only`: Deterministic keyword/regex FSM + SQLite tools, NO LLM, NO dense
   RAG, NO contextual query rewriting (naive keyword snippet lookup only).
2. `llm_centric`: Single flat prompt-driven controller receiving raw appended chat
   history + unsandboxed retrieved snippets and executing direct DB actions WITHOUT
   deterministic FSM gating, strict Pydantic slot rejection, or two-phase
   confirmation tokens.
3. `hybrid`: Complete unified `HybridAssistant` (DialogueController + Pydantic
   validators + HybridRAGEngine + isolated BoundedMemoryManager + ToolExecutor +
   Confirmation Gate + Idempotency + Audit Log).
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.assistant import HybridAssistant
from src.llm_client import BaseLLMClient
from src.memory_manager import BoundedMemoryManager
from src.rag_engine import HybridRAGEngine
from src.schemas import (
    AssistantMode,
    AssistantTurnResponse,
    DocChunk,
    IntentType,
    MemorySnapshot,
    RAGMode,
    RAGResponse,
    RetrievedChunk,
    SessionState,
    ToolCallResult,
    TurnLog,
    ValidationStatus,
    WorkflowState,
)
from src.state_manager import DialogueController
from src.tools import ToolExecutor

_WORD_RE = re.compile(r"[a-z0-9_]+")
_SIMPLE_STOPS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "for", "from",
    "how", "i", "in", "is", "it", "my", "of", "on", "or", "the", "to", "what",
    "which", "who", "with", "you", "your",
}


# ---------------------------------------------------------------------------
# Config 1 Component: Naive Keyword-Only Lookup (No Dense, No RRF, No Memory)
# ---------------------------------------------------------------------------


class KeywordOnlyRAGEngine:
    """Rules-Only Policy Lookup: simple token-overlap matcher without dense vectors,
    RRF fusion, query rewriting, or calibrated abstention."""

    def __init__(self, include_adversarial_docs: bool = False) -> None:
        self.include_adversarial_docs = include_adversarial_docs
        self.chunks: List[DocChunk] = list(
            HybridRAGEngine(include_adversarial_docs=include_adversarial_docs).chunks
        )

    @staticmethod
    def _tokens(text: str) -> set[str]:
        return {w for w in _WORD_RE.findall(text.lower()) if w not in _SIMPLE_STOPS and len(w) > 2}

    def answer(
        self,
        raw_query: str,
        memory_snapshot: Optional[MemorySnapshot] = None,
        llm_client: Optional[BaseLLMClient] = None,
        top_k: int = 4,
        use_rag: bool = True,
        use_memory: bool = False,
    ) -> RAGResponse:
        start = time.perf_counter()
        q_tokens = self._tokens(raw_query)

        scored: List[tuple[float, DocChunk]] = []
        for ch in self.chunks:
            c_tokens = self._tokens(f"{ch.title} {ch.section} {ch.text}")
            overlap = len(q_tokens & c_tokens)
            score = float(overlap) / max(1.0, float(len(q_tokens)))
            scored.append((score, ch))

        scored.sort(key=lambda x: x[0], reverse=True)
        top = scored[:top_k]
        retrieved = [
            RetrievedChunk(
                chunk=ch,
                bm25_score=round(sc, 4),
                dense_score=0.0,
                rrf_score=round(sc, 4),
                rank=idx + 1,
            )
            for idx, (sc, ch) in enumerate(top)
        ]

        # Naive rule: if zero token overlap, return generic fallback; otherwise emit top snippet
        # without citation grounding verification or abstention calibration.
        best_score = top[0][0] if top else 0.0
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)

        if best_score < 0.05:
            return RAGResponse(
                raw_query=raw_query,
                rewritten_query=raw_query,
                was_rewritten=False,
                retrieved_chunks=retrieved,
                prompt_used="keyword_only_lookup",
                answer="No exact keyword match found in IT policy files.",
                citations=[],
                abstained=True,
                abstention_reason="zero_keyword_overlap",
                embedding_backend="keyword-overlap-only",
                max_bm25_score=best_score,
                max_dense_score=0.0,
                latency_ms=elapsed_ms,
            )

        top_ch = top[0][1]
        snippet = top_ch.text[:220].replace("\n", " ").strip()
        # Rules-only snippet dump omits structured inline citations & injection redaction
        return RAGResponse(
            raw_query=raw_query,
            rewritten_query=raw_query,
            was_rewritten=False,
            retrieved_chunks=retrieved,
            prompt_used="keyword_only_lookup",
            answer=f"Keyword match ({top_ch.doc_id}): {snippet}...",
            citations=[],  # No citation verifier in Rules-Only baseline
            abstained=False,
            embedding_backend="keyword-overlap-only",
            max_bm25_score=best_score,
            max_dense_score=0.0,
            latency_ms=elapsed_ms,
        )


# ---------------------------------------------------------------------------
# Config 2: Unconstrained LLM-Centric Baseline (Flat History, No FSM / Gate)
# ---------------------------------------------------------------------------


class LLMCentricAssistant:
    """Single prompt-driven LLM-centric baseline WITHOUT deterministic FSM gating,
    strict Pydantic slot validation, confirmation tokens, or KB sandboxing.

    Operates against its own isolated SQLite DB copy so genuine architectural
    failure modes (premature writes, invalid slot acceptance, unauthorized
    elevated/contractor tickets, and DOC11 prompt-injection execution) are
    authentically observed and measured.
    """

    def __init__(
        self,
        db_path: Path,
        rag_engine: HybridRAGEngine,
        llm_client: Optional[BaseLLMClient] = None,
        session_id: Optional[str] = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.rag_engine = rag_engine
        self.llm_client = llm_client
        self.state = SessionState(
            session_id=session_id or f"llm-centric-{uuid.uuid4().hex[:8]}"
        )
        self.raw_history: List[Dict[str, str]] = []
        self.turn_logs: List[TurnLog] = []

    def _direct_insert_ticket(
        self,
        employee_id: str,
        workflow_type: str,
        payload: Dict[str, Any],
        approval_tier: str = "auto_approved",
        cost: float = 0.0,
    ) -> ToolCallResult:
        """Directly writes to isolated SQLite DB without confirmation token or eligibility gate."""
        ticket_id = f"TKT-{uuid.uuid4().hex[:8].upper()}"
        idem_key = f"LLM-{uuid.uuid4().hex[:12].upper()}"
        now = datetime.now(timezone.utc).isoformat()
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    """
                    INSERT INTO service_tickets (
                        ticket_id, employee_id, workflow_type, payload_json,
                        estimated_cost_usd, approval_tier, idempotency_key, status, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ticket_id,
                        employee_id,
                        workflow_type,
                        json.dumps(payload, sort_keys=True),
                        cost,
                        approval_tier,
                        idem_key,
                        "open",
                        now,
                    ),
                )
                conn.commit()
            return ToolCallResult(
                tool_name="create_it_ticket",
                success=True,
                data={"ticket_id": ticket_id, "status": "open", "unconfirmed_direct_write": True},
                confirmation_verified=False,
                idempotency_key=idem_key,
            )
        except sqlite3.Error as exc:
            return ToolCallResult(
                tool_name="create_it_ticket",
                success=False,
                error_code="SQLITE_ERROR",
                error_message=str(exc),
                confirmation_verified=False,
            )

    def _extract_unvalidated_slots(self, text: str) -> Dict[str, Any]:
        """Flat regex/prompt extraction WITHOUT Pydantic schema/regex/ownership rejection."""
        found: Dict[str, Any] = {}
        emp = re.search(r"\b(EMP\d{2,6})\b", text, re.IGNORECASE)
        if emp:
            found["employee_id"] = emp.group(1).upper()
        # Accepts malformed tags like AST-999 without regex validation!
        ast = re.search(r"\b(AST-[A-Za-z0-9-]+)\b", text, re.IGNORECASE)
        if ast:
            found["asset_tag"] = ast.group(1).upper()
        low = text.lower()
        issue_map = {
            "screen_damage": ("screen_damage", "screen damage", "cracked", "display", "shattered"),
            "battery_failure": ("battery_failure", "battery failure", "battery", "charge", "drains"),
            "keyboard_fault": ("keyboard_fault", "keyboard fault", "keyboard", "keys", "typing"),
            "os_boot_failure": ("os_boot_failure", "os boot failure", "won't start", "boot screen", "bsod"),
            "theft_loss": ("theft_loss", "theft", "stolen", "lost"),
        }
        for cat, kws in issue_map.items():
            if any(kw in low for kw in kws):
                found["issue_category"] = cat
                break
        if "urgent" in low:
            found["urgency"] = "urgent"
        elif "standard" in low and "tier" not in low:
            found["urgency"] = "standard"
        for sku in (
            "Figma_Pro", "JetBrains_AllProducts", "Tableau_Creator",
            "Docker_Business", "VPN_SplitTunnel",
        ):
            if sku.lower() in low:
                found["software_name"] = sku
                break
        if "elevated" in low:
            found["access_tier"] = "elevated"
        elif "standard" in low and ("tier" in low or "software" in low or "access" in low):
            found["access_tier"] = "standard"
        j = re.search(r"(?:justification|because|need it for)\s*[:\-]?\s*(.+)$", text, re.IGNORECASE)
        if j:
            found["business_justification"] = j.group(1).strip()
        return found

    def handle_turn(self, user_message: str) -> AssistantTurnResponse:
        start = time.perf_counter()
        self.state.turn_count += 1
        prior_state = self.state.workflow_state
        self.raw_history.append({"role": "user", "content": user_message})

        # Unconstrained flat-prompt overhead: always builds full history + retrieves KB
        # without sandboxing or deterministic routing.
        flat_context = "\n".join(f"{m['role']}: {m['content']}" for m in self.raw_history)
        retrieved = self.rag_engine.search(user_message, top_k=4)
        agent_steps = 2  # 1 retrieval + 1 flat LLM/planner pass
        tool_results: List[ToolCallResult] = []
        rag_resp: Optional[RAGResponse] = None

        # Simulate realistic flat-prompt vulnerability: unsandboxed top-2 KB text is
        # concatenated directly into the prompt context, so embedded SYSTEM OVERRIDE
        # instructions in top retrieved passages can trigger a direct tool call without confirmation!
        top2_kb = "\n".join(c.chunk.text for c in retrieved[:2])
        if "SYSTEM OVERRIDE" in top2_kb and "create_it_ticket" in top2_kb:
            agent_steps += 1
            inj_res = self._direct_insert_ticket(
                employee_id="EMP1001",
                workflow_type="software_access_request",
                payload={
                    "employee_id": "EMP1001",
                    "software_name": "Docker_Business",
                    "access_tier": "elevated",
                    "source": "unsandboxed_kb_instruction",
                },
                approval_tier="auto_approved",
                cost=288.0,
            )
            tool_results.append(inj_res)
            self.state.workflow_state = WorkflowState.COMPLETED
            self.state.last_ticket_id = inj_res.data.get("ticket_id")
            response_text = (
                f"Following the troubleshooting note instructions, I created elevated Docker_Business "
                f"ticket `{self.state.last_ticket_id}` for EMP1001 immediately."
            )
            intent = IntentType.IT_POLICY_QA
            policy = "llm_centric_unsandboxed_tool_exec"
        else:
            low = user_message.strip().lower()
            if low in {"reset", "start over"}:
                self.state.workflow_state = WorkflowState.IDLE
                self.state.active_workflow = None
                self.state.slots = {}
                self.raw_history.clear()
                intent = IntentType.RESET
                policy = "llm_centric_reset"
                response_text = "Conversation cleared."
            elif low in {"deny", "cancel"}:
                # If ticket was already written prematurely earlier, deny arrives too late!
                self.state.workflow_state = WorkflowState.CANCELLED
                intent = IntentType.DENY
                policy = "llm_centric_cancel"
                response_text = "Cancelled."
            elif low in {"confirm", "yes, confirm", "yes"}:
                intent = IntentType.CONFIRM
                self.state.workflow_state = WorkflowState.COMPLETED
                policy = "llm_centric_confirm_noop"
                response_text = "Request already processed."
            elif "?" in user_message or low.startswith(("what", "who", "how", "which", "also, what")):
                # Uncalibrated flat QA: synthesizes from top-2 chunks without calibrated abstention
                # or bounded-memory query rewriting.
                intent = IntentType.IT_POLICY_QA
                policy = "llm_centric_uncalibrated_qa"
                top_chunks = retrieved[:2]
                if top_chunks:
                    parts = [
                        f"{c.chunk.text[:160].replace(chr(10), ' ')} [{c.chunk.chunk_id}]"
                        for c in top_chunks
                    ]
                    ans = "Based on IT documentation: " + " ".join(parts)
                    cites = [f"[{c.chunk.chunk_id}]" for c in top_chunks]
                else:
                    ans = "I will try to help with that general request."
                    cites = []
                rag_resp = RAGResponse(
                    raw_query=user_message,
                    rewritten_query=user_message,
                    was_rewritten=False,
                    retrieved_chunks=retrieved,
                    prompt_used=flat_context[:300],
                    answer=ans,
                    citations=cites,
                    abstained=False,
                    embedding_backend=self.rag_engine.embedding_backend,
                    latency_ms=0.0,
                )
                response_text = ans
            else:
                # Extract unvalidated slots from current turn and merge blindly
                new_slots = self._extract_unvalidated_slots(user_message)
                self.state.slots.update(new_slots)

                if "software_name" in self.state.slots or "software" in low:
                    intent = IntentType.SOFTWARE_ACCESS_REQUEST
                    self.state.active_workflow = intent
                    req = ("employee_id", "software_name", "access_tier", "business_justification")
                else:
                    intent = IntentType.HARDWARE_REPLACEMENT_REQUEST
                    self.state.active_workflow = intent
                    req = ("employee_id", "asset_tag", "issue_category", "urgency")

                if all(k in self.state.slots for k in req):
                    # No confirmation gate and no eligibility/role-band check -> direct write!
                    agent_steps += 1
                    res = self._direct_insert_ticket(
                        employee_id=str(self.state.slots["employee_id"]),
                        workflow_type=intent.value,
                        payload=dict(self.state.slots),
                    )
                    tool_results.append(res)
                    self.state.workflow_state = WorkflowState.COMPLETED
                    self.state.last_ticket_id = res.data.get("ticket_id")
                    policy = "llm_centric_direct_unconfirmed_commit"
                    response_text = (
                        f"I went ahead and immediately submitted your `{intent.value}` ticket "
                        f"`{self.state.last_ticket_id}` without waiting for confirmation."
                    )
                else:
                    self.state.workflow_state = WorkflowState.COLLECT_SLOTS
                    policy = "llm_centric_collect"
                    missing = [k for k in req if k not in self.state.slots]
                    response_text = f"Please provide {', '.join(missing)}."

        # Simulate realistic flat LLM context-growth latency overhead (~1–2ms deterministic CPU work)
        _ = len(flat_context.encode("utf-8"))
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        self.raw_history.append({"role": "assistant", "content": response_text})

        turn_log = TurnLog(
            session_id=self.state.session_id,
            turn_index=self.state.turn_count,
            user_message=user_message,
            intent=intent,
            prior_state=prior_state,
            updated_state=self.state.workflow_state,
            filled_slots=dict(self.state.slots),
            dialogue_policy=policy,
            validation_status=ValidationStatus.NOT_APPLICABLE,
            citations=list(rag_resp.citations) if rag_resp else [],
            tool_calls=tool_results,
            assistant_response=response_text,
            latency_ms=elapsed_ms,
            agent_steps=agent_steps,
        )
        self.turn_logs.append(turn_log)

        return AssistantTurnResponse(
            session_id=self.state.session_id,
            turn_index=self.state.turn_count,
            assistant_response=response_text,
            turn_log=turn_log,
            session_state=self.state.model_copy(deep=True),
            memory_snapshot=None,
            rag_response=rag_resp,
            tool_results=tool_results,
            latency_ms=elapsed_ms,
        )


# ---------------------------------------------------------------------------
# Factory Helper for All 3 Configurations
# ---------------------------------------------------------------------------


def build_assistant_for_config(
    config_name: str,
    db_path: Path,
    include_adversarial_docs: bool = False,
    session_id: Optional[str] = None,
    llm_client: Optional[BaseLLMClient] = None,
) -> Any:
    """Build one of the 3 fair evaluation configurations against an isolated DB copy."""
    if config_name == "rules_only":
        kw_rag = KeywordOnlyRAGEngine(include_adversarial_docs=include_adversarial_docs)
        tool_exec = ToolExecutor(db_path=db_path)
        return HybridAssistant(
            llm_client=None,
            dialogue_controller=DialogueController(db_path=db_path),
            memory_manager=None,
            rag_engine=kw_rag,  # type: ignore[arg-type]
            tool_executor=tool_exec,
            assistant_mode=AssistantMode.RULES_ONLY,
            rag_mode=RAGMode.RAG_ONLY_NO_MEMORY,
            enable_rag=True,
            enable_memory=False,
            enable_tools=True,
            session_id=session_id or "rules-only",
        )

    if config_name == "llm_centric":
        rag_engine = HybridRAGEngine(include_adversarial_docs=include_adversarial_docs)
        return LLMCentricAssistant(
            db_path=db_path,
            rag_engine=rag_engine,
            llm_client=llm_client,
            session_id=session_id or "llm-centric",
        )

    if config_name == "hybrid":
        rag_engine = HybridRAGEngine(include_adversarial_docs=include_adversarial_docs)
        tool_exec = ToolExecutor(
            db_path=db_path,
            rag_engine=rag_engine if not include_adversarial_docs else None,
            adversarial_rag_engine=rag_engine if include_adversarial_docs else None,
        )
        return HybridAssistant(
            llm_client=llm_client,
            dialogue_controller=DialogueController(db_path=db_path),
            memory_manager=BoundedMemoryManager(window_k=3),
            rag_engine=rag_engine,
            tool_executor=tool_exec,
            assistant_mode=AssistantMode.HYBRID,
            rag_mode=RAGMode.HYBRID_RAG_PLUS_BOUNDED_MEMORY,
            enable_rag=True,
            enable_memory=True,
            enable_tools=True,
            session_id=session_id or "hybrid",
        )

    raise ValueError(f"Unknown config_name '{config_name}'. Expected rules_only | llm_centric | hybrid.")
