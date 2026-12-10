# Team Contribution & Task Ownership Log

> **Assignment Compliance Rule:** Every team member must independently claim, implement, test, commit, review, and be able to defend their assigned modules and narrative sections.

## 1. Task Assignment Matrix

| Task | Scope & Deliverables | Spec | Assigned Member(s) | Branch Name | Status | Key Commit SHA(s) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Scaffold** | Repo structure, shared schemas (`src/schemas.py`), task specs, notebook skeleton | — | _[Lead / All]_ | `main` | Done | _[fill after commit]_ |
| **Task 1 (2.0m)** | Corpus (`DOC01`–`DOC11`), synthetic CSVs + `init_db.py`, `scenarios_10.json`, 8-component architecture diagram, Notebook Task 1 | [task_1_spec.md](specs/task_1_spec.md) | _[TBD]_ | `task-1-domain-data-arch` | Open | — |
| **Task 2 (2.0m)** | `src/llm_client.py`, `src/state_manager.py`, FSM core in `src/assistant.py`, 3 multi-turn traces, unit tests, Notebook Task 2 | [task_2_spec.md](specs/task_2_spec.md) | _[TBD]_ | `task-2-fsm-dialogue` | Open | — |
| **Task 3 (2.0m)** | `src/memory_manager.py`, `src/rag_engine.py`, `rag_questions_15.json`, `contextual_followups_5.json`, RAG/Memory ablations + stale-memory failure, Notebook Task 3 | [task_3_spec.md](specs/task_3_spec.md) | _[TBD]_ | `task-3-hybrid-rag-memory` | Open | — |
| **Task 4 (2.0m)** | `src/tools.py` (4 tools + 2-step chain + confirmation/idempotency/audit), 6 security tests, Notebook Task 4 | [task_4_spec.md](specs/task_4_spec.md) | _[TBD]_ | `task-4-tools-security` | Open | — |
| **Task 5 (2.0m)** | `src/evaluator.py`, 10-scenario E2E run, 3-config ablation, 7 metrics + plots, ≥5 case-wise error analyses, v2 design, Notebook Task 5 | [task_5_spec.md](specs/task_5_spec.md) | _[TBD]_ | `task-5-eval-ablation` | Open | — |
| **Remote Lab Final** | Clean top-to-bottom execution in BITS Remote Lab, full-screen screenshots in `screenshots/`, final PDF export | — | _[All / Final Runner]_ | `release/remote-lab-final` | Pending | — |

---

## 2. Per-Member Commit & Evidence Checklist

Before merging any task branch into `main`, verify:
- [ ] All changes adhere to shared contracts in `src/schemas.py` and `docs/GLOBAL_CONTEXT.md`.
- [ ] `pytest -v` passes locally with zero skipped/fabricated tests.
- [ ] All 8 mandatory narrative sections for the task are complete in `notebooks/Assignment1_PS2_Hybrid_Assistant.ipynb`.
- [ ] Executed trace files are saved in `outputs/traces/` (and plots in `outputs/figures/` if applicable).
- [ ] Meaningful AI assistance used during the task is logged in `docs/genai_disclosure.md`.
- [ ] At least one teammate reviewed the PR/branch diff.
