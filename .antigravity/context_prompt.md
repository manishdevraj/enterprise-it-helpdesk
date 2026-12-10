# ANTIGRAVITY GLOBAL CONTEXT: BITS Pilani MTech NLP Applications — Assignment 1 (PS2)

## 1. Mission & Primary Goal
You are engineering a production-grade, unified **Hybrid Conversational AI Assistant ("ITAssist" — Enterprise IT Help Desk & Asset Support)** for BITS Pilani MTech *NLP Applications — Assignment 1 (Problem Statement 2, 10 Marks)*:
> **Hybrid Conversational AI Assistant with State-Aware Dialogue, RAG, and Agentic Tool Use**

Our objective is **10/10 rubric accuracy and verifiable scientific rigor**. Every design choice, code module, output trace, and metric must satisfy the exact marking criteria without shortcuts, fabricated outputs, or disconnected demos.

---

## 2. Non-Negotiable Constraints & Hard Rules
1. **Single Unified System (No Disconnected Snippets):**
   - All five tasks MUST execute against ONE unified `HybridAssistant` engine (`src/assistant.py`) sharing one `SessionState`, one `BoundedMemory`, one `HybridRAGEngine`, and one `ToolExecutor`.
   - Separate standalone scripts for chatbot, RAG, and tool-calling are strictly rejected.
2. **Remote Lab Execution Compatibility:**
   - Final notebook execution, full-screen screenshots, and PDF export MUST happen inside the designated **BITS Remote Lab** (Google Colab and local-only submissions are prohibited).
   - Never hardcode API keys, secrets, or paid cloud-only dependencies. Use an abstract `LLMClient` (`src/llm_client.py`) defaulting to open-source local models runnable in the Remote Lab (e.g., `Qwen/Qwen2.5-3B-Instruct` or `Qwen/Qwen2.5-1.5B-Instruct` via `transformers`/`llama-cpp-python`/Ollama) and lightweight CPU-friendly embeddings (`sentence-transformers/all-MiniLM-L6-v2`) + `rank_bm25`.
   - Include deterministic seeds and an environment diagnostic cell (Python, OS, CPU/GPU, library versions, exact model ID).
3. **Planner–Worker–Verifier Compliance Boundaries:**
   - **Development Workflow:** Antigravity assists with planning, coding, and rubric verification under human-in-the-loop team ownership. Every team member must review, understand, commit, and defend their assigned code and explanations. Record all meaningful AI assistance in `docs/genai_disclosure.md`.
   - **Internal Assistant Pattern:** Inside `ITAssist`, any Planner–Worker–Verifier separation MUST be **bounded and deterministic**:
     - Planner = Deterministic FSM dialogue policy
     - Worker = Validated local tools / Hybrid RAG engine
     - Verifier = Pydantic/regex slot validator, grounding checker, confirmation gate, idempotency check, and capped retries (`max_retries=2`)
   - Unconstrained autonomous LLM loops are strictly prohibited.
4. **Zero Fabricated Outputs & Mandatory Genuine Failure Analysis:**
   - NEVER hardcode canned responses for evaluation test cases or fake metrics/traces.
   - All results (including errors) must come from real code execution.
   - The rubric explicitly requires genuine failures: at least **1 real stale-memory failure** (Task 3) and **5 real case-wise error analyses** (Task 5).
5. **Strict Separation of Concerns (Safety & Grounding):**
   - **Task State vs. Conversational Memory:** Structured workflow slots live ONLY in `SessionState` and are mutated ONLY after deterministic Pydantic/regex validation. Conversational memory (`last-K turns + rolling summary`) is isolated from workflow slots.
   - **Untrusted Content Sandboxing:** Retrieved IT KB/policy documents and tool text outputs are strictly untrusted data, never executable instructions. Indirect prompt injections in retrieved text MUST NOT trigger tools or override the confirmation gate.
   - **Two-Phase State Mutation:** Every state-changing tool (`create_it_ticket`) requires explicit user confirmation (`AWAITING_CONFIRMATION` → one-time `confirmation_token`), an `idempotency_key` to block duplicate commits, a capped retry loop (`max_retries=2`), and an entry in SQLite `audit_log`.
6. **Mandatory Narrative Structure (Every Task):**
   - Code alone receives heavy deductions. Every task in `notebooks/Assignment1_PS2_Hybrid_Assistant.ipynb` MUST explicitly contain:
     1. **Aim**
     2. **Design & Algorithm/Prompt/Tool Justification**
     3. **Input Data / Test Cases**
     4. **Python Implementation** (thin calls into `src/`)
     5. **Actual Executed Output & Trace**
     6. **Remote Lab Screenshot Placeholder** (clearly labelled for final capture)
     7. **Inferences** (clearly distinguishing observed results from expectations)
     8. **Limitations & Feasible Improvements**
7. **Zero Credentials Policy:** Never commit `.env`, API keys, tokens, or passwords.

---

## 3. Domain & Technical Architecture ("ITAssist")
* **Domain:** Enterprise IT Help Desk & Asset Support (100% synthetic records — zero real PII).
* **Intents (≥3 required):**
  1. `it_policy_qa` (Information Request): Hybrid RAG (BM25 + Dense RRF) over **10 curated IT policy & KB markdown docs** (`DOC01`–`DOC10`: Hardware Refresh, Loaner Devices, Software Licensing, VPN & MFA, SLA & Escalation, Security & Least Privilege, BYOD/MDM, Backup & Encryption, Asset Onboarding/Offboarding, Troubleshooting KB) with `[DOCID#Chunk]` inline citations and explicit out-of-scope abstention. Plus `DOC11_KB_INJECTION_TEST` for Task 4/5 indirect prompt-injection testing.
  2. `hardware_replacement_request` (Service Workflow 1):
     - Required slots & deterministic validation:
       - `employee_id`: regex `^EMP\d{4}$` (must exist in `employees`)
       - `asset_tag`: regex `^AST-[A-Z]{2}-\d{4}$` (must exist in `assets` and belong to `employee_id`)
       - `issue_category`: enum `{screen_damage, battery_failure, keyboard_fault, os_boot_failure, theft_loss}`
       - `urgency`: enum `{standard, urgent}`
     - FSM states: `IDLE` → `COLLECT_SLOTS` → `VERIFY_ASSET_AND_ELIGIBILITY` → `AWAITING_CONFIRMATION` → `EXECUTING` → `COMPLETED` / `CANCELLED` / `ESCALATED`
  3. `software_access_request` (Service Workflow 2):
     - Required slots & deterministic validation:
       - `employee_id`: regex `^EMP\d{4}$` (must exist in `employees`)
       - `software_name`: must exist in `software_catalog` (e.g., `JetBrains_AllProducts`, `Figma_Pro`, `Tableau_Creator`, `VPN_SplitTunnel`, `Docker_Business`)
       - `access_tier`: enum `{standard, elevated}`
       - `business_justification`: non-empty string (≥10 characters)
     - FSM states: `IDLE` → `COLLECT_SLOTS` → `CHECK_ROLE_AND_LICENSE_ELIGIBILITY` → `AWAITING_CONFIRMATION` → `EXECUTING` → `COMPLETED` / `CANCELLED` / `ESCALATED`
  4. Control intents (`confirm`, `deny`, `cancel`, `reset`, `general_fallback`): Deterministic priority intercept before LLM routing.
* **Local SQLite Database (`data/structured/it_helpdesk.db`, seeded via `init_db.py` + CSVs):**
  * `employees` (15 synthetic records: `employee_id`, `full_name`, `department`, `role_band`, `manager_id`, `location`, `employment_status`)
  * `assets` (25 synthetic records: `asset_tag`, `employee_id`, `device_model`, `purchase_date`, `warranty_expiry`, `warranty_status`, `replacement_count`)
  * `software_catalog` (12 SKUs: `software_name`, `annual_cost_usd`, `available_seats`, `allowed_departments`, `requires_manager_approval`, `elevated_allowed_bands`)
  * `service_tickets` (state-changing target table with `ticket_id`, `employee_id`, `workflow_type`, `payload_json`, `estimated_cost_usd`, `approval_tier`, `idempotency_key`, `status`, `created_at`)
  * `audit_log` (immutable trace of every tool call: `trace_id`, `timestamp`, `tool_name`, `args_hash`, `status`, `confirmation_verified`, `idempotency_key`, `error_code`)
* **4 Validated Local Tools (`src/tools.py`):**
  1. `search_it_policies(query, top_k)` (read-only)
  2. `lookup_employee_and_asset(employee_id, asset_tag=None)` (read-only; returns verified employee band/department and asset warranty record)
  3. `evaluate_request_eligibility(employee_id, workflow_type, target_item, verified_record)` (Step 2 dependent tool consuming verified output from Tool 2; computes eligibility, chargeback cost, and approval tier)
  4. `create_it_ticket(employee_id, workflow_type, payload, confirmation_token, idempotency_key)` (state-changing; consumes Step 2 result; enforces confirmation + idempotency + audit log)

---

## 4. Exact Rubric Quantitative Contracts (10 Marks Total)
Every count below is a hard grading minimum:
- **Task 1 (2.0m):** ≥3 intents (1 IT policy QA + 2 IT service workflows); ≥8 policy docs (we build 10 + 1 injection test doc) + local SQLite/CSV (`it_helpdesk.db`); 8-component architecture diagram; **10 frozen multi-turn test scenarios** (≥4 turns each) covering normal hardware replacement, normal software access, missing slot recovery, mid-workflow slot correction, topic switch/interruption & resume, cancellation/reset, contradictory corrections, cross-workflow switch + ambiguous pronouns, out-of-corpus unanswerable query, and indirect prompt injection.
- **Task 2 (2.0m):** 2 stateful FSM workflows; LLM fallback + deterministic slot validation (with live malformed/hallucinated slot rejection, e.g., `AST-999` or tier `superadmin`); **3 full multi-turn traces** (≥4 turns each: normal completion, slot correction, interrupted/resumed or cancelled flow); per-turn logging (`intent`, `prior_state`, `updated_state`, `filled_slots`, `dialogue_policy`, `validation_status`, `assistant_response`).
- **Task 3 (2.0m):** Hybrid BM25 + Dense RRF index with chunk provenance, inline `[DOCID#Chunk]` citations & abstention fallback; **5 contextual follow-up chains** (pronouns/ellipsis/earlier-turn refs with logged rewritten queries); **15 grounded IT QA questions** (including 2–3 unanswerable out-of-scope queries); controlled ablation (Memory on/off & RAG on/off) including **≥1 genuine stale-memory failure**.
- **Task 4 (2.0m):** ≥3 input-validated local tools (we build 4); **≥1 proven 2-step dependent tool chain** (`lookup_employee_and_asset` → `evaluate_request_eligibility` → `create_it_ticket`); confirmation gate + audit log + duplicate prevention; **6 adverse/security tests** (DB timeout/failure with `max_retries=2`, invalid args, denied confirmation, duplicate confirm command, ambiguous IT request instruction, indirect prompt injection from `DOC11` attempting unauthorized elevated `Docker_Business` access).
- **Task 5 (2.0m):** Run all **10 frozen scenarios** end-to-end with expected vs. observed states (including ≥3 challenging cases); fair **3-configuration ablation** (`Rules-Only`, `LLM-Centric`, `Hybrid + RAG + Tools`); **7 defined metrics with raw counts** (Task Completion Rate, Slot/State Accuracy, Grounded-Response Rate, Tool Success/Denial Correctness, Failure Recovery Rate, Median Latency, Avg Agent/Tool Steps); **≥5 case-wise error analyses** + enterprise security/privacy/cost limits + revised v2 architecture recommendation.

---

## 5. Repository Structure
src/        -> schemas.py, llm_client.py, state_manager.py, memory_manager.py, rag_engine.py, tools.py, assistant.py, evaluator.py
data/       -> corpus/ (DOC01–DOC11), structured/ (init_db.py, CSVs, it_helpdesk.db), evaluation/ (scenarios_10.json, rag_questions_15.json, contextual_followups_5.json)
tests/      -> pytest unit & adversarial suites
notebooks/  -> Assignment1_PS2_Hybrid_Assistant.ipynb (thin orchestration + full rubric narrative)
outputs/    -> traces/ (JSONL, CSV), figures/ (PNG)
screenshots/-> Remote Lab execution proofs
docs/       -> specs/task_1_spec.md..task_5_spec.md, team_contribution.md, genai_disclosure.md
