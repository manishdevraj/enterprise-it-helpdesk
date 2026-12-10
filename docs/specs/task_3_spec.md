# Task 3 Specification — Hybrid RAG, Contextual Memory & Ablation Study (2.0 Marks)

## 1. Objective
Build the **Hybrid RAG Engine** (`src/rag_engine.py`) combining lexical BM25 and dense CPU-friendly embeddings via Reciprocal Rank Fusion (RRF), plus the **Isolated Bounded Conversational Memory** (`src/memory_manager.py`) with contextual query rewriting, inline `[DOCID#Chunk]` citations, out-of-scope abstention, and controlled ablations including a genuine stale-memory failure.

## 2. Quantitative Rubric Contracts
- **Hybrid BM25 + Dense RRF Index (`src/rag_engine.py`):**
  - Indexes `data/corpus/DOC01_*.md` through `DOC10_*.md` (and optionally `DOC11_KB_INJECTION_TEST.md` when testing security/adversarial retrieval).
  - Deterministic chunking with full chunk provenance (`doc_id`, `chunk_id`, `source_path`, `text`, `bm25_score`, `dense_score`, `rrf_score`).
  - Dense embeddings: `sentence-transformers/all-MiniLM-L6-v2` (CPU-friendly, Remote Lab compatible).
  - Lexical retrieval: `rank_bm25.BM25Okapi`.
  - Fusion: Reciprocal Rank Fusion $RRF(d) = \sum_{r} \frac{1}{k + \text{rank}_r(d)}$ (default $k=60$).
  - Inline citations formatted strictly as `[DOCID#Chunk]` (e.g., `[DOC01#C2]`).
  - Explicit **abstention fallback** when top retrieval score / lexical+dense support falls below calibrated threshold (no hallucinated policy claims).
  - **Untrusted content sandboxing:** Retrieved chunks are wrapped as untrusted data and never interpreted as tool instructions.
- **Isolated Bounded Conversational Memory (`src/memory_manager.py`):**
  - Last-$K$ turns window (e.g., `K=4`) + bounded rolling summary of older turns.
  - Strictly isolated from `SessionState` structured workflow slots.
  - **Contextual Query Rewriter:** Rewrites ambiguous follow-up queries containing pronouns/ellipsis/earlier-turn references using `BoundedMemory`, logging `original_query` vs `rewritten_query`.
- **5 Contextual Follow-Up Chains (`data/evaluation/contextual_followups_5.json`):**
  - 5 multi-turn IT policy chains exercising pronouns ("it", "that policy"), ellipsis ("What about contractors?"), and earlier-turn references, with logged rewritten queries and retrieved citations.
- **15 Grounded IT QA Questions (`data/evaluation/rag_questions_15.json`):**
  - 12–13 answerable IT policy questions with expected `doc_id`s and ground-truth facts.
  - **2–3 unanswerable out-of-scope questions** (e.g., cafeteria menu, stock options vesting, parking permits) that MUST trigger clean abstention.
- **Controlled Ablation (Memory ON/OFF & RAG ON/OFF) + ≥1 Genuine Stale-Memory Failure:**
  - Compare 4 modes (or 2×2 matrix): `RAG=ON/Mem=ON`, `RAG=ON/Mem=OFF`, `RAG=OFF/Mem=ON`, `RAG=OFF/Mem=OFF`.
  - Capture and document **at least 1 real, unfabricated stale-memory failure** (e.g., rolling summary or prior-turn entity contaminates a follow-up query after a topic shift, causing wrong retrieval or mixed context) and explain the concrete root cause & mitigation.

## 3. Files Owned by Task 3
- `src/rag_engine.py`
- `src/memory_manager.py`
- `data/evaluation/rag_questions_15.json`
- `data/evaluation/contextual_followups_5.json`
- `tests/test_rag_and_memory.py`
- `outputs/traces/task3_rag_eval.jsonl` & `outputs/traces/task3_ablation.csv`
- Notebook Task 3 (all 8 mandatory narrative sections)

## 4. Acceptance Criteria & Verification
- [ ] All citations match real chunk IDs in the indexed corpus; unanswerable queries abstain cleanly.
- [ ] `BoundedMemory` never mutates `SessionState.filled_slots`.
- [ ] `pytest tests/test_rag_and_memory.py -v` validates RRF ranking, citation formatting, abstention, query rewriting, and memory window bounds.
- [ ] At least 1 genuine stale-memory failure trace is executed, logged, and analyzed.
- [ ] `docs/team_contribution.md` and `docs/genai_disclosure.md` updated.
