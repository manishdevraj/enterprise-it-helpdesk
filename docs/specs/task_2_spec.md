# Task 2 Specification — State-Aware Dialogue Management, FSM Workflows & Slot Validation (2.0 Marks)

## 1. Objective
Implement the deterministic **Finite-State Machine (FSM)** dialogue planner (`src/state_manager.py`), the abstract **LLMClient** (`src/llm_client.py`), and the core turn-processing loop inside `HybridAssistant` (`src/assistant.py`) supporting both IT service workflows with strict Pydantic/regex slot validation and per-turn structured tracing.

## 2. Quantitative Rubric Contracts
- **2 Stateful FSM Workflows:**
  1. `hardware_replacement_request`:
     - Required slots: `employee_id` (`^EMP\d{4}$`), `asset_tag` (`^AST-[A-Z]{2}-\d{4}$`), `issue_category` (`screen_damage | battery_failure | keyboard_fault | os_boot_failure | theft_loss`), `urgency` (`standard | urgent`).
     - FSM states: `IDLE` → `COLLECT_SLOTS` → `VERIFY_ASSET_AND_ELIGIBILITY` → `AWAITING_CONFIRMATION` → `EXECUTING` → `COMPLETED` / `CANCELLED` / `ESCALATED`.
  2. `software_access_request`:
     - Required slots: `employee_id` (`^EMP\d{4}$`), `software_name` (must exist in `software_catalog`), `access_tier` (`standard | elevated`), `business_justification` (non-empty, ≥10 chars).
     - FSM states: `IDLE` → `COLLECT_SLOTS` → `CHECK_ROLE_AND_LICENSE_ELIGIBILITY` → `AWAITING_CONFIRMATION` → `EXECUTING` → `COMPLETED` / `CANCELLED` / `ESCALATED`.
- **Deterministic Control Intent Intercept (Priority before LLM):**
  - `confirm`, `deny`, `cancel`, `reset`, `general_fallback` handled deterministically before calling LLM intent classification.
- **LLM Fallback + Deterministic Slot Validation:**
  - `src/llm_client.py` provides abstract `LLMClient` with:
    - Local open-source HF backend (`Qwen/Qwen2.5-3B-Instruct` or `Qwen/Qwen2.5-1.5B-Instruct`) with deterministic seeds (`seed=42`).
    - Optional Ollama / llama.cpp adapter.
    - Deterministic rule/mock backend for fast CI/unit tests (`pytest`).
  - **Live malformed/hallucinated slot rejection:** Demonstrate rejecting invalid values (e.g., `AST-999`, `EMP99`, `access_tier="superadmin"`, short justification `"need it"`) without mutating `SessionState.filled_slots`.
- **3 Full Multi-Turn Traces (≥4 turns each):**
  1. Trace 1: Normal workflow completion (e.g., `hardware_replacement_request` or `software_access_request` from `IDLE` → `COMPLETED`).
  2. Trace 2: Mid-workflow slot correction + malformed slot rejection (user provides invalid `AST-999` or changes `urgency`, then completes).
  3. Trace 3: Interrupted/resumed flow (side-question `it_policy_qa` mid-workflow without losing slots) OR cancelled flow (`AWAITING_CONFIRMATION` → `deny`/`cancel` → `CANCELLED`).
- **Mandatory Per-Turn Structured Logging (`TurnTrace` in `src/schemas.py`):**
  - Every turn logs: `turn_index`, `user_message`, `intent`, `prior_state`, `updated_state`, `filled_slots`, `dialogue_policy`, `validation_status`, `assistant_response`, `latency_ms`.
  - Saved as JSONL in `outputs/traces/task2_traces.jsonl`.

## 3. Files Owned by Task 2
- `src/llm_client.py`
- `src/state_manager.py`
- `src/assistant.py` (FSM orchestration, control intent intercept, turn tracing; coordinates with Task 3 RAG/Memory and Task 4 Tools)
- `tests/test_state_manager.py`
- `outputs/traces/task2_traces.jsonl`
- Notebook Task 2 (all 8 mandatory narrative sections)

## 4. Acceptance Criteria & Verification
- [ ] Structured workflow slots live ONLY in `SessionState` and are NEVER mutated unless Pydantic/regex validation succeeds.
- [ ] Switching temporarily to `it_policy_qa` preserves active workflow state/slots and allows clean resume.
- [ ] `pytest tests/test_state_manager.py -v` covers valid/invalid regexes, enum rejections, state transitions, interruption/resume, and cancel/reset.
- [ ] All 3 executed traces are real runs through `HybridAssistant.handle_turn()` (no hardcoded outputs).
- [ ] `docs/team_contribution.md` and `docs/genai_disclosure.md` updated.
