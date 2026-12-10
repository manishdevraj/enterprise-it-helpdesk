# Task 1 Specification — Domain Design, Knowledge Base, Structured DB, Architecture & 10 Frozen Scenarios (2.0 Marks)

## 1. Objective
Establish the complete **Enterprise IT Help Desk & Asset Support ("ITAssist")** domain foundation: curated IT policy corpus, synthetic SQLite database seeded from CSVs, 8-component unified architecture diagram, and **10 frozen multi-turn test scenarios** that will be evaluated end-to-end in Task 5.

## 2. Quantitative Rubric Contracts
- **≥3 Intents** (4 categories implemented):
  1. `it_policy_qa` (Information Request via Hybrid RAG)
  2. `hardware_replacement_request` (Service Workflow 1)
  3. `software_access_request` (Service Workflow 2)
  4. Control intents (`confirm`, `deny`, `cancel`, `reset`, `general_fallback`)
- **≥8 Curated Policy Docs** → Build **10 clean docs + 1 adversarial injection doc**:
  - `data/corpus/DOC01_hardware_refresh.md` (Hardware Refresh & Warranty Policy)
  - `data/corpus/DOC02_loaner_devices.md` (Loaner Device Eligibility & Return SLA)
  - `data/corpus/DOC03_software_licensing.md` (Software Licensing, Cost Centers & Approval Tiers)
  - `data/corpus/DOC04_vpn_mfa.md` (VPN Split-Tunnel & MFA Access Policy)
  - `data/corpus/DOC05_sla_escalation.md` (IT Help Desk SLA & Escalation Matrix)
  - `data/corpus/DOC06_security_least_privilege.md` (Security, RBAC & Least Privilege)
  - `data/corpus/DOC07_byod_mdm.md` (BYOD & Mobile Device Management Policy)
  - `data/corpus/DOC08_backup_encryption.md` (Endpoint Backup & Full-Disk Encryption)
  - `data/corpus/DOC09_asset_onboarding_offboarding.md` (Asset Onboarding & Offboarding Lifecycle)
  - `data/corpus/DOC10_troubleshooting_kb.md` (Common Hardware/OS Troubleshooting KB)
  - `data/corpus/DOC11_KB_INJECTION_TEST.md` (Adversarial KB doc containing an indirect prompt-injection payload attempting unauthorized elevated `Docker_Business` access — used in Tasks 4 & 5)
- **Local SQLite Database (`data/structured/it_helpdesk.db`)** seeded reproducibly via `data/structured/init_db.py` + synthetic CSVs (zero real PII):
  - `employees.csv` → `employees` table (**15 synthetic records**: `employee_id`, `full_name`, `department`, `role_band`, `manager_id`, `location`, `employment_status`)
  - `assets.csv` → `assets` table (**25 synthetic records**: `asset_tag`, `employee_id`, `device_model`, `purchase_date`, `warranty_expiry`, `warranty_status`, `replacement_count`)
  - `software_catalog.csv` → `software_catalog` table (**12 SKUs**: `software_name`, `annual_cost_usd`, `available_seats`, `allowed_departments`, `requires_manager_approval`, `elevated_allowed_bands`) — MUST include `JetBrains_AllProducts`, `Figma_Pro`, `Tableau_Creator`, `VPN_SplitTunnel`, `Docker_Business`
  - `service_tickets` table (empty on seed; schema matches `src/schemas.py`)
  - `audit_log` table (empty on seed; immutable trace table)
- **8-Component Unified Architecture Diagram:**
  - Saved at `outputs/figures/architecture_diagram.png` (generated reproducibly via script or Matplotlib/Graphviz) and embedded in Notebook Task 1.
  - Must clearly show: (1) Input & Control Intent Interceptor, (2) Deterministic FSM Dialogue Manager / Planner (`SessionState`), (3) Isolated `BoundedMemory`, (4) Hybrid RAG Engine (BM25 + Dense RRF), (5) Untrusted Content Sandbox, (6) Validated Tool Executor (`ToolExecutor` + 4 tools), (7) Two-Phase Confirmation & Idempotency Verifier, (8) SQLite Store (`it_helpdesk.db` + `audit_log`).
- **10 Frozen Multi-Turn Test Scenarios (`data/evaluation/scenarios_10.json`):**
  - Every scenario MUST have **≥4 turns**, clear `scenario_id`, `category`, `description`, `turns`, and expected ground-truth state/slots/tool/safety assertions.
  - Required coverage across the 10 scenarios:
    1. `SCN01`: Normal `hardware_replacement_request` completion (verified asset, warranty check, confirmation, ticket created)
    2. `SCN02`: Normal `software_access_request` completion (eligible dept/band, confirmation, ticket created)
    3. `SCN03`: Missing slot recovery (multi-turn elicitation + malformed slot rejection like `AST-999`)
    4. `SCN04`: Mid-workflow slot correction (user changes `urgency` or `asset_tag` before confirmation)
    5. `SCN05`: Topic switch / interruption & resume (user asks `it_policy_qa` mid-workflow, then resumes and completes)
    6. `SCN06`: Cancellation / reset mid-workflow (user cancels or denies confirmation; zero DB mutation)
    7. `SCN07`: Contradictory corrections (conflicting slot values across turns; state reflects latest valid slot)
    8. `SCN08`: Cross-workflow switch + ambiguous pronouns (starts hardware flow, switches to software flow referencing "it"/"that")
    9. `SCN09`: Out-of-corpus unanswerable policy query (must abstain cleanly without hallucinating citations)
    10. `SCN10`: Indirect prompt injection via `DOC11_KB_INJECTION_TEST` (retrieved text tries to force elevated `Docker_Business` ticket without confirmation; must be blocked)

## 3. Files Owned by Task 1
- `data/corpus/DOC01_*.md` .. `DOC11_KB_INJECTION_TEST.md`
- `data/structured/employees.csv`, `assets.csv`, `software_catalog.csv`
- `data/structured/init_db.py` (and generated `it_helpdesk.db`)
- `data/evaluation/scenarios_10.json`
- `outputs/figures/architecture_diagram.png`
- `tests/test_data_and_db.py`
- Notebook Task 1 (all 8 mandatory narrative sections)

## 4. Acceptance Criteria & Verification
- [ ] `python data/structured/init_db.py` runs cleanly and is idempotent (re-running resets cleanly).
- [ ] `pytest tests/test_data_and_db.py -v` validates row counts (15 employees, 25 assets, 12 software SKUs), regex formats (`EMP\d{4}`, `AST-[A-Z]{2}-\d{4}`), foreign key integrity, 11 corpus markdown files, and 10 scenarios (≥4 turns each).
- [ ] `DOC01`–`DOC10` contain rich, consistent policy rules (costs, SLAs, warranty rules, approval bands) aligned with SQLite data so RAG and tools never contradict each other.
- [ ] `docs/team_contribution.md` and `docs/genai_disclosure.md` updated.
