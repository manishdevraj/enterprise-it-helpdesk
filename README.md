# ITAssist — Enterprise IT Help Desk & Asset Support

**BITS Pilani MTech — NLP Applications | Assignment 1 (Problem Statement 2, 10 Marks)**  
*Hybrid Conversational AI Assistant with State-Aware Dialogue, RAG, and Agentic Tool Use*

---

## Overview

`ITAssist` is a unified, production-style hybrid conversational AI assistant for an Enterprise IT Help Desk & Asset Support domain (100% synthetic records, zero real PII). All five assignment tasks execute against a single unified `HybridAssistant` engine (`src/assistant.py`) integrating:

- **Deterministic FSM Dialogue Manager** (`src/state_manager.py`) — Planner
- **Isolated Bounded Conversational Memory** (`src/memory_manager.py`) — last-K turns + rolling summary
- **Hybrid RAG Engine** (`src/rag_engine.py`) — BM25 + Dense RRF with `[DOCID#Chunk]` inline citations and abstention
- **Validated Local Tool Layer** (`src/tools.py`) — 4 tools with two-phase confirmation, idempotency keys, capped retries (`max_retries=2`), and immutable SQLite `audit_log`
- **Unified Evaluation Harness** (`src/evaluator.py`) — 10 frozen scenarios, 3-configuration ablation, and 7 rubric metrics

See [docs/GLOBAL_CONTEXT.md](docs/GLOBAL_CONTEXT.md) for the complete specification and rubric contracts.

---

## Repository Structure

```text
enterprise-it-helpdesk/
├── AGENTS.md                         # Global rules for contributors & AI assistants
├── README.md                         # Project overview, setup, and team workflow
├── requirements.txt                  # Remote Lab CPU-friendly Python dependencies
├── src/                              # Unified ITAssist engine modules
│   ├── schemas.py                    # Shared Pydantic contracts, enums, and trace models
│   ├── llm_client.py                 # Abstract LLMClient (local HF/llama.cpp/Ollama + test mock)
│   ├── state_manager.py              # Deterministic FSM workflows & slot validators
│   ├── memory_manager.py             # BoundedMemory (last-K + rolling summary)
│   ├── rag_engine.py                 # Hybrid BM25 + Dense RRF retriever & citation formatter
│   ├── tools.py                      # 4 validated local tools, confirmation gate, audit log
│   ├── assistant.py                  # Unified HybridAssistant orchestrator
│   └── evaluator.py                  # Benchmark runner, ablations, and 7 rubric metrics
├── data/
│   ├── corpus/                       # DOC01–DOC10 curated IT policies + DOC11 injection test
│   ├── structured/                   # init_db.py, synthetic CSVs, and SQLite it_helpdesk.db
│   └── evaluation/                   # scenarios_10.json, rag_questions_15.json, contextual_followups_5.json
├── tests/                            # Pytest unit, integration, and adversarial security tests
├── notebooks/
│   └── Assignment1_PS2_Hybrid_Assistant.ipynb  # Thin orchestration + full 8-part rubric narrative
├── outputs/
│   ├── traces/                       # Executed JSONL & CSV turn/eval traces
│   └── figures/                      # Architecture diagram & evaluation plots (PNG)
├── screenshots/                      # Full-screen BITS Remote Lab execution proofs
└── docs/
    ├── GLOBAL_CONTEXT.md             # Canonical assignment context & quantitative contracts
    ├── specs/                        # Task-by-task specs (task_1_spec.md .. task_5_spec.md)
    ├── team_contribution.md          # Task ownership, git workflow, and evidence tracker
    └── genai_disclosure.md           # Mandatory GenAI assistance disclosure log
```

---

## Quickstart (BITS Remote Lab & Local Dev)

```bash
# 1. Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 3. Initialize synthetic SQLite database (once Task 1 implements init_db.py)
python data/structured/init_db.py

# 4. Run test suite
pytest -v
```

---

## Team Workflow & Commit Guidelines

Each team member picks one or more tasks from `docs/specs/task_1_spec.md` – `task_5_spec.md`:

1. **Claim your task** in [docs/team_contribution.md](docs/team_contribution.md).
2. **Create a feature branch** from `main`:
   ```bash
   git checkout -b task-<N>-<short-slug>
   ```
3. **Implement against the shared contracts** in `src/schemas.py` and the task spec in `docs/specs/task_<N>_spec.md`.
4. **Add tests** under `tests/` and verify `pytest -v` passes with real execution (no fabricated outputs).
5. **Update the notebook** (`notebooks/Assignment1_PS2_Hybrid_Assistant.ipynb`) with thin calls into `src/` and complete all 8 mandatory narrative sections for your task.
6. **Log AI assistance** in [docs/genai_disclosure.md](docs/genai_disclosure.md) and **commit with clear messages** (e.g., `feat(task1): add DOC01-DOC11 IT policy corpus and synthetic DB seed`).
7. **Open a PR / merge to `main`** after peer review so the commit history cleanly reflects each member's ownership.
8. **Final Remote Lab Run:** Execute the complete notebook top-to-bottom in the **BITS Remote Lab**, capture full-screen screenshots in `screenshots/`, and export the final PDF.

---

## Rubric Traceability Matrix (10 Marks)

| Task | Marks | Spec Document | Primary Modules & Artifacts |
| :--- | :---: | :--- | :--- |
| **Task 1** | 2.0 | [task_1_spec.md](docs/specs/task_1_spec.md) | `data/corpus/DOC01–DOC11`, `data/structured/`, `data/evaluation/scenarios_10.json`, `outputs/figures/architecture.png` |
| **Task 2** | 2.0 | [task_2_spec.md](docs/specs/task_2_spec.md) | `src/schemas.py`, `src/llm_client.py`, `src/state_manager.py`, `src/assistant.py`, `tests/test_state_manager.py` |
| **Task 3** | 2.0 | [task_3_spec.md](docs/specs/task_3_spec.md) | `src/memory_manager.py`, `src/rag_engine.py`, `data/evaluation/rag_questions_15.json`, `contextual_followups_5.json` |
| **Task 4** | 2.0 | [task_4_spec.md](docs/specs/task_4_spec.md) | `src/tools.py`, `src/assistant.py`, `tests/test_tools_and_security.py` |
| **Task 5** | 2.0 | [task_5_spec.md](docs/specs/task_5_spec.md) | `src/evaluator.py`, `outputs/traces/`, `outputs/figures/`, Notebook Task 5 analysis |
