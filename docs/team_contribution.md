# Team Contribution & Ownership Matrix (Total = 100%)

> **BITS Pilani Assignment Integrity Rule:** Every team member owns 25% of the deliverables, commits directly under their own GitHub account on feature branches, reviews peer PRs, and is prepared to defend their modules, design choices, and executed traces. Replace `[FILL_NAME]` and `[FILL_REGNO]` before final Remote Lab PDF export and submission zipping.

## 1. Four-Member Contribution Table (BITS Required 6-Column Format)

| S. No. | Team Member Name | Registration Number | Assigned Tasks | Specific Contributions | Contribution (%) |
| :---: | :--- | :--- | :--- | :--- | :---: |
| 1 | `[FILL_NAME_1]` | `[FILL_REGNO_1]` | Task 1 (2.0m) | Domain specification (`ITAssist`), 10+1 IT policy markdown corpus (`DOC01`–`DOC11`), synthetic CSVs + SQLite `init_db.py`, 8-component `architecture.png` (`src/diagrams.py`), 10 frozen multi-turn scenarios (`scenarios_10.json`), Notebook Task 1 | **25%** |
| 2 | `[FILL_NAME_2]` | `[FILL_REGNO_2]` | Task 2 (2.0m) | Deterministic FSM `DialogueController` (`src/state_manager.py`), hybrid NLU + Pydantic/regex/SQLite slot validation gate, mid-workflow correction & policy interruption bridge, `src/task2_runner.py` (4 live traces + turn-log CSV), Notebook Task 2 | **25%** |
| 3 | `[FILL_NAME_3]` | `[FILL_REGNO_3]` | Task 3 (2.0m) + Shared Contracts | Shared Pydantic contracts & `HybridAssistant` Protocols (`src/schemas.py`, `src/llm_client.py`, `src/assistant.py`), `HybridRAGEngine` (`src/rag_engine.py`, BM25+Dense RRF, stopword-calibrated dual-gate abstention), `BoundedMemoryManager` (`src/memory_manager.py`), 15 QA + 5+1 follow-up datasets, 3-mode ablation & `F06` T4 stale-memory analysis, Notebook Task 3 | **25%** |
| 4 | `[FILL_NAME_4]` | `[FILL_REGNO_4]` | Task 4 (2.0m) & Task 5 (2.0m) | 4 Pydantic-validated local tools (`src/tools.py`), 3-step dependent chain, confirmation/idempotency/audit gates, 6 adverse security tests (`ADV01`–`ADV06`), 3-config evaluator (`src/baselines.py`, `src/evaluator.py`), 7 metrics + charts + ≥5 error analyses + v2 architecture, `scripts/package_submission.py`, Notebook Tasks 4–5 & Closing Sections | **25%** |
| — | **Total** | **4 Members** | **All Tasks 1–5 (10.0m)** | **Unified `HybridAssistant` Engine, Full Pytest Suite, BITS Remote Lab Execution, Screenshots & PDF Export** | **100%** |

---

## 2. Pre-Submission Verification Checklist

- [ ] Replace all `[FILL_NAME_*]` and `[FILL_REGNO_*]` placeholders in this file and in Cell 00 of `notebooks/Assignment1_PS2_Hybrid_Assistant.ipynb`.
- [ ] Execute `bash scripts/remote_lab_setup.sh` inside the BITS Remote Lab.
- [ ] Run `notebooks/Assignment1_PS2_Hybrid_Assistant.ipynb` top-to-bottom with `EXECUTION_PROFILE="remote_lab"`.
- [ ] Capture all 5 full-screen Remote Lab screenshots under `screenshots/task1_remotelab_execution.png` through `screenshots/task5_remotelab_execution.png`.
- [ ] Export the executed notebook to `notebooks/Assignment1_PS2_Hybrid_Assistant.pdf` and verify zero truncated tables/code.
- [ ] Run `python3 scripts/verify_notebook_numbers.py` and `python3 scripts/package_submission.py --group <Group> --regno <RegNo> --firstname <Firstname> --ps PS2`.
