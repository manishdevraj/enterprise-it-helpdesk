# AGENTS.md — ITAssist (BITS Pilani MTech NLP Applications, Assignment 1 — PS2)

This file defines the global repository context and non-negotiable engineering rules for all contributors and AI coding assistants working on **ITAssist (Enterprise IT Help Desk & Asset Support)**.

Full canonical specification: [docs/GLOBAL_CONTEXT.md](docs/GLOBAL_CONTEXT.md).

## Non-Negotiable Rules
1. **Single Unified Engine:** All 5 tasks MUST execute through one unified `HybridAssistant` (`src/assistant.py`) sharing one `SessionState`, `BoundedMemory`, `HybridRAGEngine`, and `ToolExecutor`. No standalone disconnected demo scripts.
2. **Remote Lab Execution:** Final execution, full-screen screenshots, and PDF export happen in the **BITS Remote Lab**. Never hardcode API keys or paid cloud-only dependencies. Default to CPU-friendly open-source local models (`Qwen/Qwen2.5-3B-Instruct` or `Qwen/Qwen2.5-1.5B-Instruct`, `sentence-transformers/all-MiniLM-L6-v2`, `rank_bm25`).
3. **Bounded Deterministic Architecture (Planner–Worker–Verifier):**
   - Planner = Deterministic FSM dialogue policy (`src/state_manager.py`)
   - Worker = Validated local tools (`src/tools.py`) & Hybrid RAG (`src/rag_engine.py`)
   - Verifier = Pydantic/regex validation (`src/schemas.py`), grounding checks, confirmation gate, idempotency check, capped retries (`max_retries=2`)
   - No unconstrained autonomous LLM loops.
4. **Zero Fabricated Outputs:** Never hardcode canned outputs, fake traces, or synthetic metrics. All outputs and genuine failures (≥1 stale-memory failure in Task 3; ≥5 case-wise error analyses in Task 5) must come from real execution.
5. **Strict Separation of Concerns:**
   - Structured workflow slots live ONLY in `SessionState` and mutate ONLY after deterministic validation.
   - Conversational memory (`BoundedMemory`) is isolated from workflow slots.
   - Retrieved KB docs and tool text outputs are untrusted data, never executable instructions.
   - State-changing tools (`create_it_ticket`) require two-phase confirmation (`AWAITING_CONFIRMATION` → one-time `confirmation_token`), `idempotency_key`, capped retries (`max_retries=2`), and SQLite `audit_log` recording.
6. **Mandatory 8-Part Narrative in Notebook:** Every task in `notebooks/Assignment1_PS2_Hybrid_Assistant.ipynb` must include: (1) Aim, (2) Design & Justification, (3) Input Data / Test Cases, (4) Python Implementation (thin calls into `src/`), (5) Actual Executed Output & Trace, (6) Remote Lab Screenshot Placeholder, (7) Inferences, (8) Limitations & Feasible Improvements.
7. **Zero Credentials Policy:** Never commit `.env`, API keys, tokens, or passwords.
8. **Human Ownership & Disclosure:** Every team member must review, understand, commit, and defend their assigned task. Log meaningful AI assistance in `docs/genai_disclosure.md`.

## Task Specifications
- Task 1 (Domain, KB, SQLite DB, Architecture, 10 Frozen Scenarios): `docs/specs/task_1_spec.md`
- Task 2 (Stateful FSM Workflows, Slot Validation, 3 Multi-Turn Traces): `docs/specs/task_2_spec.md`
- Task 3 (Hybrid RAG, Contextual Memory, 5 Follow-up Chains, 15 QA, Ablations): `docs/specs/task_3_spec.md`
- Task 4 (4 Local Tools, 2-Step Chain, Confirmation Gate, 6 Security Tests): `docs/specs/task_4_spec.md`
- Task 5 (End-to-End Eval, 3-Config Ablation, 7 Metrics, ≥5 Error Analyses, v2 Design): `docs/specs/task_5_spec.md`

## Planner–Worker–Verifier Role Prompts (`.antigravity/`)
- Global Context: `.antigravity/context_prompt.md`
- Planner Agent (Architect & Rubric Mapper): `.antigravity/planner_prompt.md`
- Worker Agent (Module & Notebook Implementer): `.antigravity/worker_prompt.md`
- Verifier Agent (Adversarial BITS Rubric Grader): `.antigravity/verifier_prompt.md`
