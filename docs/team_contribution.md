# Team Contribution & Ownership Matrix (Total = 100%)

> **BITS Pilani Assignment Integrity Rule:** Every team member owns 25% of the deliverables, commits directly under their own GitHub account on feature branches, reviews peer PRs, and is prepared to defend their modules, design choices, and executed traces.

## 1. Four-Member Contribution Split (25% × 4 = 100%)

| Member | Name & BITS ID | Primary Assigned Scope | Owned Modules / Artifacts | Feature Branch(es) | Key Commit SHA(s) | Contribution % |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: |
| **Member 1** | _[Full Name — BITS ID]_ | **Task 1 (2.0m):** Domain Design, `DOC01`–`DOC11` Corpus, Synthetic CSVs + SQLite `init_db.py`, Architecture Diagram, 10 Frozen Scenarios, Notebook Task 1 | `data/corpus/DOC01`–`DOC11`, `data/structured/`, `data/evaluation/scenarios_10.json`, `outputs/figures/architecture_diagram.png`, `tests/test_corpus.py`, `tests/test_data_and_db.py` | `feat/task1-corpus`, `feat/task1-db-scenarios` | `ef20204` | **25%** |
| **Member 2** | _[Full Name — BITS ID]_ | **Task 2 (2.0m):** Deterministic FSM Workflows, NLU/Slot Validation, Control Intents, 3 Multi-Turn Traces, Notebook Task 2 | `src/state_manager.py`, `src/assistant.py` (FSM wiring), `tests/test_state_manager.py`, `outputs/traces/task2_traces.jsonl` | `feat/task2-fsm-dialogue` | _[TBD]_ | **25%** |
| **Member 3** | _[Full Name — BITS ID]_ | **Task 3 (2.0m):** Shared Contracts, `BoundedMemoryManager`, `HybridRAGEngine` (BM25 + Dense RRF), 15 QA + 5 Follow-ups + Stale-Memory Probe, 3-Config Ablation, Notebook Task 3 | `src/schemas.py`, `src/llm_client.py`, `src/memory_manager.py`, `src/rag_engine.py`, `data/evaluation/rag_questions_15.json`, `contextual_followups_5.json`, `tests/test_shared_contracts.py`, `tests/test_rag_*.py` | `feat/shared-contracts`, `feat/task3-rag-memory` | `760a6c8`, `4559453` | **25%** |
| **Member 4** | _[Full Name — BITS ID]_ | **Task 4 & Task 5 (4.0m):** 4 Validated Local Tools, 2-Step Chain, Confirmation/Idempotency/Audit Gates, 6 Security Tests, End-to-End 10-Scenario Eval, 3-Config Ablation, 7 Metrics, ≥5 Error Analyses, v2 Design, Notebook Tasks 4–5 | `src/tools.py`, `src/evaluator.py`, `tests/test_tools_and_security.py`, `tests/test_evaluator.py`, `outputs/traces/task4_*.jsonl`, `outputs/traces/task5_*.jsonl`, `outputs/figures/task5_*.png` | `feat/task4-tools-security`, `feat/task5-eval-ablation` | _[TBD]_ | **25%** |
| **Total** | **4 Members** | **Full Unified ITAssist System + BITS Remote Lab Final Run & PDF Export** | **All Tasks 1–5 + Unified `HybridAssistant` + Final Screenshots** | `main` | — | **100%** |

---

## 2. Per-Member PR & Evidence Checklist

Before merging any task PR into `main`, confirm:
- [ ] Automated GitHub Actions CI (`ITAssist PR CI & Automated Review`) passes 100%.
- [ ] All modules conform strictly to shared contracts in `src/schemas.py` and `src/assistant.py`.
- [ ] Zero hardcoded outputs, zero fabricated metrics, zero `.env`/API keys, zero `google.colab` imports.
- [ ] All 8 mandatory narrative subsections are completed for the task in `notebooks/Assignment1_PS2_Hybrid_Assistant.ipynb`.
- [ ] Executed JSONL/CSV traces are saved under `outputs/traces/` and figures under `outputs/figures/`.
- [ ] Meaningful AI assistance is logged in `docs/genai_disclosure.md`.
