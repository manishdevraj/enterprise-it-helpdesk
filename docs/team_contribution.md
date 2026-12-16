# Team Contribution & Ownership Matrix (Total = 100%)

> **BITS Pilani Assignment Integrity Rule:** Every team member owns 25% of the deliverables, commits directly under their own GitHub account on feature branches, reviews peer PRs, and is prepared to defend their modules, design choices, and executed traces.

## 1. Four-Member Contribution Table (BITS Required 6-Column Format)

| S. No. | Team Member Name | Registration Number | Assigned Tasks | Specific Contributions | Contribution (%) |
| :---: | :--- | :--- | :--- | :--- | :---: |
| 1 | **DEVRAJ MANISH CHHAGAN** | `2025AB05241` (`2025ab05241@wilp.bits-pilani.ac.in`) | **Task 3** (Hybrid RAG & Memory) + Task 1 Foundation | Shared Pydantic v2 contracts & `HybridAssistant` Protocols (`src/schemas.py`, `src/llm_client.py`, `src/assistant.py`), `HybridRAGEngine` (`src/rag_engine.py`, BM25 + `all-MiniLM-L6-v2` RRF, dual-gate abstention), `BoundedMemoryManager` (`src/memory_manager.py`), 15 QA + 5+1 follow-ups, 3-mode ablation & `F06` T4 stale-memory analysis; shared Task 1 corpus & repo integration | **25%** |
| 2 | **VIDHYA S** | `2025AB05056` (`2025ab05056@wilp.bits-pilani.ac.in`) | **Task 2** (Deterministic FSM & Slot Validation) + Task 1 Foundation | Deterministic FSM `DialogueController` / `NotebookDialogueFSM` (`src/state_manager.py`), hybrid NLU + Pydantic/regex/SQLite slot validation gate, live local LLM interpretation, invalid-slot rejection, mid-workflow correction & policy interruption bridge, `src/task2_runner.py` & multi-turn traces; shared Task 1 domain design | **25%** |
| 3 | **VIKAS VIPUL** | `2025AA05333` (`2025aa05333@wilp.bits-pilani.ac.in`) | **Task 4** (Validated Tools, Chain & Security) + Task 1 Foundation | 4 Pydantic-validated local tools (`src/tools.py`), 3-step dependent tool chain against SQLite, one-time confirmation token gate, idempotency duplicate blocking, immutable `audit_log`, and all 6 adverse/security tests (`ADV01`–`ADV06`, `6/6` PASS); shared Task 1 SQLite schema | **25%** |
| 4 | **CHANDRA MOHAN G** | `2025AB05072` (`2025ab05072@wilp.bits-pilani.ac.in`) | **Task 5** (End-to-End Evaluation & Ablation) + Task 1 Foundation | Unified 3-configuration evaluation (`Rules-only`, live `LLM-centric`, `Integrated hybrid`), 7-metric comparison & charts (`src/baselines.py`, `src/evaluator.py`), genuine pre-fix error analyses with regression checks, v2 privacy/security/cost deployment boundaries & `scripts/package_submission.py`; shared Task 1 frozen scenarios | **25%** |
| — | **Total** | **4 Members** | **All Tasks 1–5 (10.0m)** | **Unified Hybrid Assistant Engine, Full Pytest Suite, BITS Remote Lab Execution, Screenshots & PDF Export** | **100%** |

---

## 2. Pre-Submission Verification Checklist

- [x] Replace all `[FILL_NAME_*]` and `[FILL_REGNO_*]` placeholders in `docs/team_contribution.md` and Cell 00 of `notebooks/Assignment1_PS2_Hybrid_Assistant_v2.ipynb`.
- [ ] Execute `bash scripts/remote_lab_setup.sh` inside the BITS Remote Lab.
- [ ] Run the final notebook top-to-bottom (`Kernel -> Restart & Run All`) inside the BITS Remote Lab.
- [ ] Capture all 5 full-screen Remote Lab screenshots under `screenshots/task1_remotelab_execution.png` through `screenshots/task5_remotelab_execution.png`.
- [ ] Export the executed notebook to PDF and verify zero truncated tables/code.
- [ ] Run `python3 scripts/verify_notebook_numbers.py` and `python3 scripts/package_submission.py --group <Group> --regno <RegNo> --firstname <Firstname> --ps PS2`.
