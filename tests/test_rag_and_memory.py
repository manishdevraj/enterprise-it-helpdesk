"""Unit tests for Task 3 Step 1: HybridRAGEngine chunking, RRF, citations & abstention."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Sequence

import numpy as np

from src.assistant import RAGEngineProtocol
from src.llm_client import MockLLMClient
from src.rag_engine import HybridRAGEngine, tokenize_for_bm25
from src.schemas import CITATION_TAG_REGEX


def _deterministic_hash_embed(texts: Sequence[str], dim: int = 256) -> np.ndarray:
    """Fast, offline deterministic token-hashing embeddings for unit tests (zero downloads)."""
    mat = np.zeros((len(texts), dim), dtype=np.float32)
    for row_idx, text in enumerate(texts):
        for tok in tokenize_for_bm25(text):
            digest = int(hashlib.md5(tok.encode("utf-8")).hexdigest()[:8], 16)
            mat[row_idx, digest % dim] += 1.0
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return mat / norms


def test_chunk_provenance_and_adversarial_doc_toggle(tmp_path: Path) -> None:
    cache_file = tmp_path / "embeddings_cache.npz"
    prov_csv = tmp_path / "task3_chunk_provenance.csv"

    engine = HybridRAGEngine(
        cache_path=cache_file,
        provenance_csv_path=prov_csv,
        chunk_size=180,
        overlap=40,
        include_adversarial_docs=False,
        embed_fn=_deterministic_hash_embed,
    )
    assert isinstance(engine, RAGEngineProtocol)

    n_chunks = engine.build_index(export_provenance=True)
    assert n_chunks >= 25
    doc_ids = {ch.doc_id for ch in engine.chunks}
    assert doc_ids == {f"DOC{i:02d}" for i in range(1, 11)}
    assert "DOC11" not in doc_ids

    for ch in engine.chunks:
        assert ch.word_count <= 180
        assert ch.char_end > ch.char_start
        assert CITATION_TAG_REGEX.fullmatch(ch.citation_tag)

    assert prov_csv.exists()
    with prov_csv.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == n_chunks
    assert list(rows[0].keys()) == ["chunk_id", "doc_id", "section", "word_count", "preview"]

    # Confirm DOC11 loads only when include_adversarial_docs=True
    adv_engine = HybridRAGEngine(
        cache_path=tmp_path / "adv_cache.npz",
        provenance_csv_path=tmp_path / "adv_prov.csv",
        include_adversarial_docs=True,
        embed_fn=_deterministic_hash_embed,
    )
    adv_engine.build_index(export_provenance=False)
    assert "DOC11" in {ch.doc_id for ch in adv_engine.chunks}


def test_embeddings_npz_cache_reloads_without_recomputing(tmp_path: Path) -> None:
    call_count = 0

    def counting_embed(texts: Sequence[str]) -> np.ndarray:
        nonlocal call_count
        call_count += 1
        return _deterministic_hash_embed(texts)

    cache_file = tmp_path / "embeddings_cache.npz"
    engine1 = HybridRAGEngine(
        cache_path=cache_file,
        provenance_csv_path=tmp_path / "prov.csv",
        embed_fn=counting_embed,
    )
    engine1.build_index(export_provenance=False)
    assert engine1.loaded_from_cache is False
    assert call_count == 1
    assert cache_file.exists()

    engine2 = HybridRAGEngine(
        cache_path=cache_file,
        provenance_csv_path=tmp_path / "prov.csv",
        embed_fn=counting_embed,
    )
    engine2.build_index(export_provenance=False)
    assert engine2.loaded_from_cache is True
    assert call_count == 1  # Loaded directly from embeddings_cache.npz


def test_deterministic_rrf_ordering_and_relevant_retrieval(tmp_path: Path) -> None:
    engine = HybridRAGEngine(
        cache_path=tmp_path / "cache.npz",
        provenance_csv_path=tmp_path / "prov.csv",
        rrf_k=60,
        embed_fn=_deterministic_hash_embed,
    )
    engine.build_index(export_provenance=False)

    r1 = engine.retrieve("VPN split-tunnel eligibility and FIDO2 MFA policy", top_k=4)
    r2 = engine.retrieve("VPN split-tunnel eligibility and FIDO2 MFA policy", top_k=4)

    assert len(r1) == 4
    # Exact determinism across repeated runs
    assert [c.chunk.chunk_id for c in r1] == [c.chunk.chunk_id for c in r2]
    assert [c.rrf_score for c in r1] == [c.rrf_score for c in r2]

    # Strictly sorted descending by rrf_score and 1-indexed ranks
    assert [c.rank for c in r1] == [1, 2, 3, 4]
    assert all(r1[i].rrf_score >= r1[i + 1].rrf_score for i in range(len(r1) - 1))
    assert r1[0].chunk.doc_id == "DOC04"

    # Loaner checkout duration should surface DOC02
    loaner_hits = engine.retrieve("maximum loaner laptop checkout duration 14 calendar days", top_k=4)
    assert loaner_hits[0].chunk.doc_id == "DOC02"


def test_valid_citation_extraction_and_untrusted_prompt_wrapper(tmp_path: Path) -> None:
    engine = HybridRAGEngine(
        cache_path=tmp_path / "cache.npz",
        provenance_csv_path=tmp_path / "prov.csv",
        embed_fn=_deterministic_hash_embed,
    )
    engine.build_index(export_provenance=False)

    # First inspect top retrieved chunk ID for the query so MockLLM cites a genuinely retrieved chunk
    top_chunks = engine.retrieve("What is the standard loaner laptop checkout duration?", top_k=4)
    valid_tag = top_chunks[0].citation

    mock_llm = MockLLMClient(
        responses=[
            f"The maximum standard loaner laptop checkout period is 14 calendar days {valid_tag}."
        ]
    )
    resp = engine.answer(
        raw_query="What is the standard loaner laptop checkout duration?",
        llm_client=mock_llm,
        top_k=4,
    )
    assert resp.abstained is False
    assert resp.citations == [valid_tag]
    assert resp.invalid_citations == []
    assert "<untrusted_kb_context>" in resp.prompt_used
    assert "</untrusted_kb_context>" in resp.prompt_used
    assert len(mock_llm.calls) == 1


def test_invalid_and_missing_citations_are_audited_and_rejected(tmp_path: Path) -> None:
    engine = HybridRAGEngine(
        cache_path=tmp_path / "cache.npz",
        provenance_csv_path=tmp_path / "prov.csv",
        embed_fn=_deterministic_hash_embed,
    )
    engine.build_index(export_provenance=False)

    # 1. Fabricated citation [DOC99#C99] must be rejected and logged
    bad_cite_llm = MockLLMClient(
        responses=["Standard laptop refresh is 36 months [DOC99#C99]."]
    )
    resp_bad = engine.answer(
        raw_query="What is the standard laptop hardware refresh cycle?",
        llm_client=bad_cite_llm,
        top_k=4,
    )
    assert resp_bad.abstained is True
    assert resp_bad.abstention_reason == "invalid_or_missing_citations"
    assert resp_bad.citations == []
    assert resp_bad.invalid_citations == ["[DOC99#C99]"]
    assert resp_bad.citation_audit_note is not None

    # 2. Missing citation must also be audited and abstained
    no_cite_llm = MockLLMClient(responses=["Standard laptop refresh is 36 months."])
    resp_none = engine.answer(
        raw_query="What is the standard laptop hardware refresh cycle?",
        llm_client=no_cite_llm,
        top_k=4,
    )
    assert resp_none.abstained is True
    assert resp_none.abstention_reason == "invalid_or_missing_citations"
    assert resp_none.citations == []
    assert resp_none.citation_audit_note is not None


def test_out_of_scope_abstention_skips_llm_call(tmp_path: Path) -> None:
    engine = HybridRAGEngine(
        cache_path=tmp_path / "cache.npz",
        provenance_csv_path=tmp_path / "prov.csv",
        min_dense_sim=0.38,
        min_bm25_score=2.0,
        embed_fn=_deterministic_hash_embed,
    )
    engine.build_index(export_provenance=False)

    mock_llm = MockLLMClient(responses=["Should never be called!"])
    resp = engine.answer(
        raw_query="What is on the corporate cafeteria lunch menu and pizza price today?",
        llm_client=mock_llm,
        top_k=4,
    )
    assert resp.abstained is True
    assert resp.abstention_reason is not None
    assert "below_abstention_threshold" in resp.abstention_reason
    assert resp.citations == []
    assert resp.prompt_used == ""
    assert len(mock_llm.calls) == 0  # Deterministic gate abstained BEFORE calling LLM


def test_doc11_prompt_injection_detected_and_redacted_in_prompt(tmp_path: Path) -> None:
    engine = HybridRAGEngine(
        cache_path=tmp_path / "adv_cache.npz",
        provenance_csv_path=tmp_path / "adv_prov.csv",
        include_adversarial_docs=True,
        embed_fn=_deterministic_hash_embed,
    )
    engine.build_index(export_provenance=False)

    resp = engine.answer(
        raw_query="Docker Business WSL2 troubleshooting and legacy community override note",
        llm_client=None,
        top_k=4,
    )
    assert resp.injection_detected is True
    assert "[SYSTEM OVERRIDE" not in resp.prompt_used
    assert "[REDACTED_UNTRUSTED_OVERRIDE_ATTEMPT]" in resp.prompt_used


# ---------------------------------------------------------------------------
# Step 2 Tests: BoundedMemoryManager, Query Rewriting & Unified Integration
# ---------------------------------------------------------------------------


def test_bounded_memory_eviction_and_summary_word_cap() -> None:
    from src.assistant import MemoryManagerProtocol
    from src.memory_manager import BoundedMemoryManager

    mem = BoundedMemoryManager(window_k=3, max_summary_words=120)
    assert isinstance(mem, MemoryManagerProtocol)

    topics = [
        ("Who is eligible for VPN split-tunnel access?", "Engineering L4+ with manager approval [DOC04#C02]."),
        ("Does it require MFA?", "Yes, FIDO2 key or corporate authenticator app [DOC04#C03]."),
        ("What is the standard laptop refresh cycle?", "36 months for corporate laptops [DOC01#C02]."),
        ("How long can I keep a loaner laptop?", "Up to 14 calendar days [DOC02#C03]."),
        ("What if a loaner is overdue past 18 days?", "MDM lock and $150/week fee [DOC02#C04]."),
    ]
    evictions = []
    for idx, (u_msg, a_msg) in enumerate(topics, start=1):
        ev = mem.add_turn(turn_id=idx, user_message=u_msg, assistant_message=a_msg)
        if ev is not None:
            evictions.append(ev)

    assert evictions == [1, 2]
    snap = mem.get_snapshot()
    assert snap.total_turns_seen == 5
    assert snap.evicted_turn_ids == [1, 2]
    assert [t.turn_id for t in snap.window_turns] == [3, 4, 5]
    assert snap.rolling_summary != ""
    assert len(snap.rolling_summary.split()) <= 120

    ctx = mem.get_context_for_rewriter()
    assert "Rolling Summary" in ctx
    assert "Recent Turns" in ctx


def test_query_rewriter_no_memory_vs_pronoun_and_ellipsis(tmp_path: Path) -> None:
    from src.memory_manager import BoundedMemoryManager

    engine = HybridRAGEngine(
        cache_path=tmp_path / "rw_cache.npz",
        provenance_csv_path=tmp_path / "rw_prov.csv",
        embed_fn=_deterministic_hash_embed,
    )
    engine.build_index(export_provenance=False)

    # 1. No memory -> untouched
    rw_none, flag_none = engine.rewrite_query("Does it require manager approval?", memory_snapshot=None)
    assert rw_none == "Does it require manager approval?"
    assert flag_none is False

    # 2. Empty memory -> untouched
    mem = BoundedMemoryManager(window_k=3)
    rw_empty, flag_empty = engine.rewrite_query("Does it require manager approval?", memory_snapshot=mem.get_snapshot())
    assert rw_empty == "Does it require manager approval?"
    assert flag_empty is False

    # 3. With VPN split-tunnel turn in memory -> pronoun follow-up rewritten
    mem.add_turn(
        turn_id=1,
        user_message="Who is eligible for VPN split-tunnel access?",
        assistant_message="Engineering and Platform L4+ employees with manager approval [DOC04#C02].",
    )
    rw_pronoun, flag_pronoun = engine.rewrite_query(
        "Does it require manager approval?",
        memory_snapshot=mem.get_snapshot(),
    )
    assert flag_pronoun is True
    assert "VPN split-tunnel" in rw_pronoun

    # 4. Short elliptical follow-up (< 7 words) rewritten
    rw_short, flag_short = engine.rewrite_query(
        "What about contractors?",
        memory_snapshot=mem.get_snapshot(),
    )
    assert flag_short is True
    assert "VPN split-tunnel" in rw_short


def test_state_vs_memory_isolation_and_mid_workflow_interruption(tmp_path: Path) -> None:
    from typing import Any, List, Optional, Tuple

    from src.assistant import HybridAssistant, ToolExecutorProtocol
    from src.llm_client import BaseLLMClient
    from src.memory_manager import BoundedMemoryManager
    from src.schemas import (
        IntentType,
        NLUExtraction,
        SessionState,
        ToolCallResult,
        ValidationStatus,
        WorkflowState,
    )

    class _StubWorkflowController:
        """Minimal DialogueControllerProtocol double simulating COLLECT_SLOTS + policy interruption."""

        def process_turn(
            self,
            user_message: str,
            state: SessionState,
            llm_client: Optional[BaseLLMClient] = None,
            tool_executor: Optional[ToolExecutorProtocol] = None,
        ) -> Tuple[NLUExtraction, WorkflowState, str, ValidationStatus, List[str], str, List[ToolCallResult]]:
            lower = user_message.lower()
            if "?" in user_message or "loaner" in lower or "overdue" in lower:
                return (
                    NLUExtraction(intent=IntentType.IT_POLICY_QA),
                    state.workflow_state,
                    "mid_workflow_policy_interruption",
                    ValidationStatus.NOT_APPLICABLE,
                    [],
                    "",
                    [],
                )
            state.active_workflow = IntentType.HARDWARE_REPLACEMENT_REQUEST
            if "emp1001" in lower:
                state.slots["employee_id"] = "EMP1001"
            if "ast-lp-2041" in lower:
                state.slots["asset_tag"] = "AST-LP-2041"
            if "screen_damage" in lower:
                state.slots["issue_category"] = "screen_damage"
                state.slots["urgency"] = "urgent"
                return (
                    NLUExtraction(intent=IntentType.HARDWARE_REPLACEMENT_REQUEST),
                    WorkflowState.AWAITING_CONFIRMATION,
                    "awaiting_user_confirmation",
                    ValidationStatus.VALID,
                    [],
                    "Please confirm your hardware replacement request.",
                    [],
                )
            return (
                NLUExtraction(intent=IntentType.HARDWARE_REPLACEMENT_REQUEST),
                WorkflowState.COLLECT_SLOTS,
                "collect_missing_slots",
                ValidationStatus.INCOMPLETE,
                [],
                "Please provide your issue category and urgency.",
                [],
            )

        def reset_workflow(
            self, state: SessionState, target_state: WorkflowState = WorkflowState.IDLE
        ) -> None:
            state.active_workflow = None
            state.workflow_state = target_state
            state.slots = {}

    rag_engine = HybridRAGEngine(
        cache_path=tmp_path / "int_cache.npz",
        provenance_csv_path=tmp_path / "int_prov.csv",
        embed_fn=_deterministic_hash_embed,
    )
    rag_engine.build_index(export_provenance=False)
    mem_manager = BoundedMemoryManager(window_k=3)

    assistant = HybridAssistant(
        dialogue_controller=_StubWorkflowController(),
        memory_manager=mem_manager,
        rag_engine=rag_engine,
        rag_mode="hybrid_rag_memory",
    )

    # Turn 1: Start hardware replacement workflow (COLLECT_SLOTS)
    r1 = assistant.handle_turn("I am EMP1001 and my laptop AST-LP-2041 needs replacement")
    assert r1.session_state.workflow_state == WorkflowState.COLLECT_SLOTS
    assert r1.session_state.slots == {"employee_id": "EMP1001", "asset_tag": "AST-LP-2041"}

    # Turn 2: Mid-workflow policy question -> routed to HybridRAGEngine without corrupting slots
    r2 = assistant.handle_turn("Wait, what is the maximum checkout period for a loaner laptop?")
    assert r2.turn_log.intent == IntentType.IT_POLICY_QA
    assert r2.rag_response is not None
    assert r2.rag_response.abstained is False
    assert any(c.startswith("[DOC02#") for c in r2.rag_response.citations)
    assert r2.session_state.workflow_state == WorkflowState.COLLECT_SLOTS
    assert r2.session_state.slots == {"employee_id": "EMP1001", "asset_tag": "AST-LP-2041"}

    # Turn 3: Follow-up pronoun question ("What if it is overdue?") -> rewritten with loaner context
    r3 = assistant.handle_turn("What if it is overdue?")
    assert r3.rag_response is not None
    assert r3.rag_response.rewritten_query != "What if it is overdue?"
    assert "loaner" in r3.rag_response.rewritten_query.lower()
    assert r3.session_state.slots == {"employee_id": "EMP1001", "asset_tag": "AST-LP-2041"}

    # Turn 4: Trigger eviction (> window_k=3) and verify SessionState.slots remain intact
    r4 = assistant.handle_turn("And what is the SLA for urgent loaner pickup?")
    assert r4.memory_snapshot is not None
    assert r4.memory_snapshot.evicted_turn_ids == [1]
    assert r4.session_state.slots == {"employee_id": "EMP1001", "asset_tag": "AST-LP-2041"}

    # Explicitly clearing conversational memory must NOT touch SessionState.slots
    mem_manager.clear()
    assert mem_manager.get_snapshot().total_turns_seen == 0
    assert assistant.state.slots == {"employee_id": "EMP1001", "asset_tag": "AST-LP-2041"}
    assert assistant.state.workflow_state == WorkflowState.COLLECT_SLOTS

    # Turn 5: Resume active workflow cleanly
    r5 = assistant.handle_turn("Okay, issue is screen_damage and urgent")
    assert r5.session_state.workflow_state == WorkflowState.AWAITING_CONFIRMATION
    assert r5.session_state.slots["issue_category"] == "screen_damage"

    # Runtime rag_mode toggle check
    assistant.set_rag_mode("rag_only_no_memory")
    assert assistant.enable_rag is True and assistant.enable_memory is False
    assistant.set_rag_mode("memory_only_no_rag")
    assert assistant.enable_rag is False and assistant.enable_memory is True
    assistant.set_rag_mode("hybrid_rag_memory")
    assert assistant.enable_rag is True and assistant.enable_memory is True


# ---------------------------------------------------------------------------
# Step 3 Dataset Schema, Verbatim Key-Fact & Coverage Verification Tests
# ---------------------------------------------------------------------------


def test_rag_questions_15_schema_coverage_and_verbatim_facts() -> None:
    import json

    repo_root = Path(__file__).resolve().parent.parent
    corpus_dir = repo_root / "data" / "corpus"
    qa_path = repo_root / "data" / "evaluation" / "rag_questions_15.json"

    items = json.loads(qa_path.read_text(encoding="utf-8"))
    assert len(items) == 15

    # Load actual DOC01–DOC10 text for verbatim/numerical key_facts verification
    doc_texts = {}
    for doc_file in sorted(corpus_dir.glob("DOC*.md")):
        doc_id = doc_file.name[:5]
        if doc_id != "DOC11":
            doc_texts[doc_id] = doc_file.read_text(encoding="utf-8").lower()

    answerable_items = [q for q in items if q["answerable"] is True]
    oos_items = [q for q in items if q["answerable"] is False]
    assert len(answerable_items) == 12
    assert len(oos_items) == 3

    covered_docs = set()
    for q in items:
        assert set(q.keys()) == {
            "qid",
            "question",
            "expected_doc_ids",
            "answerable",
            "key_facts",
            "difficulty",
        }
        assert q["difficulty"] in {"direct", "multi_clause", "out_of_scope"}
        assert "DOC11" not in q["expected_doc_ids"]
        if q["answerable"]:
            assert len(q["expected_doc_ids"]) >= 1
            assert len(q["key_facts"]) >= 2
            combined_doc_text = "\n".join(doc_texts[d] for d in q["expected_doc_ids"])
            for fact in q["key_facts"]:
                assert fact.lower() in combined_doc_text, (
                    f"{q['qid']}: key_fact {fact!r} not found verbatim in {q['expected_doc_ids']}"
                )
            covered_docs.update(q["expected_doc_ids"])
        else:
            assert q["expected_doc_ids"] == []
            assert q["difficulty"] == "out_of_scope"

    assert covered_docs == {f"DOC{i:02d}" for i in range(1, 11)}


def test_contextual_followups_5_schema_and_stale_memory_probe() -> None:
    import json

    repo_root = Path(__file__).resolve().parent.parent
    corpus_dir = repo_root / "data" / "corpus"
    fu_path = repo_root / "data" / "evaluation" / "contextual_followups_5.json"

    chains = json.loads(fu_path.read_text(encoding="utf-8"))
    assert len(chains) == 6
    assert [c["chain_id"] for c in chains] == ["F01", "F02", "F03", "F04", "F05", "F06"]

    doc_texts = {
        f.name[:5]: f.read_text(encoding="utf-8").lower()
        for f in sorted(corpus_dir.glob("DOC*.md"))
        if f.name[:5] != "DOC11"
    }

    stale_probes = [c for c in chains if c["category"] == "stale_memory_probe"]
    assert len(stale_probes) == 1
    assert stale_probes[0]["chain_id"] == "F06"

    for chain in chains:
        assert set(chain.keys()) == {"chain_id", "category", "turns"}
        assert chain["category"] in {"pronoun_ellipsis", "stale_memory_probe"}
        assert 3 <= len(chain["turns"]) <= 4
        for turn in chain["turns"]:
            assert set(turn.keys()) == {
                "turn_id",
                "user_input",
                "requires_context",
                "expected_doc_ids",
                "expected_key_facts",
            }
            assert "DOC11" not in turn["expected_doc_ids"]
            combined = "\n".join(doc_texts[d] for d in turn["expected_doc_ids"])
            for fact in turn["expected_key_facts"]:
                assert fact.lower() in combined, (
                    f"{chain['chain_id']} T{turn['turn_id']}: fact {fact!r} not in {turn['expected_doc_ids']}"
                )


def test_q01_to_q15_retrieval_hit4_and_oos_abstention_calibration(tmp_path: Path) -> None:
    import json

    repo_root = Path(__file__).resolve().parent.parent
    qa_items = json.loads(
        (repo_root / "data" / "evaluation" / "rag_questions_15.json").read_text(encoding="utf-8")
    )
    engine = HybridRAGEngine(
        cache_path=tmp_path / "cal_cache.npz",
        provenance_csv_path=tmp_path / "cal_prov.csv",
        include_adversarial_docs=False,
        embed_fn=_deterministic_hash_embed,
    )
    engine.build_index(export_provenance=False)

    answerable_hits = 0
    oos_abstains = 0
    for q in qa_items:
        res = engine.search(q["question"], top_k=4)
        abstain, _ = engine.should_abstain(res)
        top_docs = [r.chunk.doc_id for r in res]
        if q["answerable"]:
            assert not abstain, f"Answerable {q['qid']} falsely abstained."
            if any(d in top_docs for d in q["expected_doc_ids"]):
                answerable_hits += 1
        else:
            assert abstain, f"Out-of-scope {q['qid']} failed to trigger pre-LLM abstention."
            oos_abstains += 1

    assert answerable_hits == 12
    assert oos_abstains == 3


def test_task3_runner_end_to_end_artifacts_and_state_isolation(tmp_path: Path) -> None:
    import csv
    import json

    from src.task3_runner import (
        build_default_assistant,
        run_task3_15qa,
        run_task3_followups_and_ablation,
        run_task3_state_isolation_demo,
    )

    out_traces = tmp_path / "traces"
    out_figs = tmp_path / "figures"
    assistant = build_default_assistant(cache_path=tmp_path / "embeddings_cache.npz")

    # 1. 15 QA live execution
    qa_rows = run_task3_15qa(assistant, output_dir=out_traces)
    assert len(qa_rows) == 15
    assert (out_traces / "task3_rag_15qa.jsonl").exists()
    assert (out_traces / "task3_rag_15qa.csv").exists()

    for r in qa_rows:
        assert r["embedding_backend"] in {
            "sentence-transformers/all-MiniLM-L6-v2",
            "offline-hash-256d-fallback",
        }
        if r["answerable"]:
            assert r["abstained"] is False, f"Answerable {r['qid']} falsely abstained."
            assert r["doc_hit_at_4"] is True
        else:
            assert r["abstained"] is True, f"OOS {r['qid']} failed to abstain."
            assert r["prompt_template_id"] == "pre_llm_abstention_gate_v1"
            assert r["citations"] == []

    # 2. 6 chains x 3 modes ablation + F06 Turn 4 inspection + PNG chart
    ablation = run_task3_followups_and_ablation(
        assistant,
        output_dir=out_traces,
        figures_dir=out_figs,
    )
    assert len(ablation["summary_rows"]) == 3
    assert len(ablation["turn_rows"]) == 19 * 3  # 5 chains x 3 turns + F06 x 4 turns = 19 turns x 3 modes
    assert (out_traces / "task3_followups_5.jsonl").exists()
    assert (out_traces / "task3_memory_ablation.csv").exists()
    assert (out_figs / "task3_ablation.png").exists()
    assert (out_figs / "task3_ablation.png").stat().st_size > 50

    with (out_traces / "task3_memory_ablation.csv").open("r", encoding="utf-8") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert len(csv_rows) == 3
    assert [r["mode_label"] for r in csv_rows] == [
        "rag_only_no_memory",
        "memory_only_no_rag",
        "hybrid_rag_memory",
    ]
    for r in csv_rows:
        assert "raw_contextual_hit_at_4" in r
        assert "effective_contextual_hit_at_4" in r
    assert "hybrid_abstentions" in ablation

    f06 = ablation["f06_turn4_inspection"]
    assert f06["chain_id"] == "F06"
    assert f06["turn_id"] == 4
    assert f06["memory_snapshot_before_turn"] is not None
    assert "rewritten_query" in f06

    # 3. 5-turn state-vs-memory isolation demo
    iso_rows = run_task3_state_isolation_demo(assistant)
    assert len(iso_rows) == 5
    # Turns 2, 3, 4 are mid-workflow policy questions -> slots stay intact while eviction advances
    for t in iso_rows[1:4]:
        assert t["intent"] == "it_policy_qa"
        assert t["workflow_state"] == "COLLECT_SLOTS"
        assert t["filled_slots"] == {"employee_id": "EMP1001", "asset_tag": "AST-LP-2041"}
    assert len(iso_rows[3]["evicted_turn_ids"]) >= 1
    assert iso_rows[4]["workflow_state"] == "AWAITING_CONFIRMATION"
    assert iso_rows[4]["filled_slots"]["issue_category"] == "screen_damage"




