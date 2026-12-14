# GenAI Assistance Disclosure Log (Antigravity Planner–Worker–Verifier Workflow)

> **Academic Integrity & Governance:** In accordance with BITS Pilani MTech NLP Applications assignment guidelines, all meaningful assistance from generative AI tools across planning, architecture, implementation, testing, and rubric auditing is transparently recorded below. Every team member reviews, understands, executes, commits, and defends their assigned work.

## 1. Workflow Governance
We follow a human-in-the-loop **Planner–Worker–Verifier** workflow defined in `.antigravity/`:
- **Planner Agent** (`.antigravity/planner_prompt.md`): Maps 0.5-mark rubric criteria to specs in `docs/specs/task_<N>_spec.md`.
- **Worker Agent** (`.antigravity/worker_prompt.md`): Implements scoped modules, synthetic datasets, unit tests, and thin notebook calls.
- **Verifier Agent** (`.antigravity/verifier_prompt.md`): Audits tests, anti-faking rules, security guardrails, and exact rubric counts before merge.

## 2. Disclosure Table

| Date (UTC) | Member / Owner | Task / Branch | AI Role & Tool | Scope of Assistance | Human Verification & Review Evidence |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 2026-12-09 | Repo Lead | Initial Scaffold (`main`) | Antigravity (Planner/Worker) | Created initial repository layout, `.antigravity/` role prompts, and task spec outlines. | Reviewed against PS2 rubric quantitative contracts; verified `pytest -v` (12/12 passing). |
| 2026-12-13 | Member 3 | Task 3 Spec & Shared Contracts (`feat/shared-contracts`, PR #1) | Antigravity (Planner + Worker) | Authored `docs/specs/task_3_spec.md`; implemented `src/schemas.py`, `src/llm_client.py`, `src/assistant.py` Protocols, and `tests/test_shared_contracts.py`. | Audited spec vs. schemas for zero naming drift; verified `pytest -v` (20/20 passing); merged PR #1. |
| 2026-12-13 | Member 1 | Task 1 Corpus (`feat/task1-corpus`, PR #2) | Antigravity (Worker) | Authored 10 synthetic IT policy markdown docs (`DOC01`–`DOC10`), 1 adversarial injection doc (`DOC11`), and `tests/test_corpus.py`. | Verified header/metadata format, word counts (300–405w/doc), zero PII/secrets, and `pytest -v` (37/37 passing); merged PR #2. |
| 2026-12-13 | Repo Lead | PR CI & Repo Bootstrap (`main`, `feat/repo-bootstrap`) | Antigravity (Worker) | Added `.github/workflows/pr-ci-review.yml`, pinned CPU-safe `requirements.txt`, updated `.gitignore`, `README.md`, governance tables, and master notebook skeleton. | Verified GitHub Actions CI green on `main`, valid notebook JSON, and `pytest -v` passing. |
| 2026-12-14 | Member 3 | Task 3 Hybrid RAG, Bounded Memory, Ablations & Notebook (`feat/task3-eval-ablation-notebook`) | Antigravity (Worker) | Implemented `HybridRAGEngine` (`src/rag_engine.py`), `BoundedMemoryManager` (`src/memory_manager.py`), `src/task3_runner.py`, `rag_questions_15.json`, `contextual_followups_5.json`, `tests/test_rag_and_memory.py`, and Task 3 cells in `notebooks/Assignment1_PS2_Hybrid_Assistant.ipynb`. | Performed manual stopword-filtered BM25 + backend-aware abstention calibration (`bm25_min_score=6.5`, `dense_min_score=0.38/0.28`), audited verbatim `key_facts` against `DOC01`–`DOC10`, verified live `F03` T3 context recovery & `F06` T4 genuine stale-memory failure, validated notebook JSON, and confirmed `pytest -v` (64/64 passing). |
| 2026-12-14 | Member 1 | Task 1 Frozen Scenarios, 8-Component Architecture & Notebook (`feat/task1-scenarios-arch-notebook`) | Antigravity (Worker) | Created `data/evaluation/scenarios_10.json` (10 multi-turn scenarios `S01`–`S10`), `src/diagrams.py` (`outputs/figures/architecture.png`), `tests/test_scenarios_schema.py`, and populated Task 1 (all 8 mandatory narrative sections) in `notebooks/Assignment1_PS2_Hybrid_Assistant.ipynb`. | Verified referential integrity of all employee IDs, asset tags/owners, and software SKUs against CSVs, validated diagram PNG & notebook JSON, and confirmed full `pytest -v` (74/74 passing). |
| _YYYY-MM-DD_ | _Member N_ | _Task N (`feat/taskN-...`)_ | _Antigravity (Planner/Worker/Verifier)_ | _[Describe exact modules, tests, or debugging assisted]_ | _[Describe human inspection, pytest count, and Remote Lab execution]_ |
