# Task 5 Specification — End-to-End Evaluation, 3-Config Ablation, 7 Metrics & Error Analysis (2.0 Marks)

## 1. Objective
Build the reproducible evaluation harness (`src/evaluator.py`), execute all **10 frozen scenarios** end-to-end against `HybridAssistant`, conduct a fair **3-configuration ablation**, compute all **7 rubric metrics with raw counts**, perform **≥5 genuine case-wise error analyses**, and deliver an enterprise risk & revised v2 architecture recommendation.

## 2. Quantitative Rubric Contracts
- **End-to-End Execution of All 10 Frozen Scenarios (`data/evaluation/scenarios_10.json`):**
  - Log expected vs. observed final state, filled slots, tool calls, citations, and pass/fail status for all 10 scenarios (including ≥3 challenging cases: contradictory corrections, cross-workflow switch + pronouns, indirect prompt injection, unanswerable query).
  - Save full raw traces to `outputs/traces/task5_e2e_traces.jsonl` and summary CSV to `outputs/traces/task5_scenario_results.csv`.
- **Fair 3-Configuration Ablation:**
  1. `Rules-Only`: Deterministic FSM + regex slots only (no LLM fallback, no Hybrid RAG, no agentic tool chain).
  2. `LLM-Centric`: Prompted LLM without deterministic FSM/slot guardrails or structured two-phase tool verifier.
  3. `Hybrid + RAG + Tools` (Full `ITAssist`): Unified FSM Planner + BoundedMemory + Hybrid RAG + 4 validated tools + Confirmation/Idempotency Verifier.
  - All 3 configurations MUST be evaluated on the exact same 10 frozen scenarios and 15 RAG QA questions under identical seeds and hardware.
- **7 Defined Metrics (with Exact Formulas & Raw Numerator/Denominator Counts):**
  1. **Task Completion Rate (TCR):** `completed_correctly / total_task_scenarios`
  2. **Slot / State Accuracy:** `correct_slot_and_state_turns / total_evaluated_turns`
  3. **Grounded-Response Rate (GRR):** `grounded_with_valid_citation_or_abstention / total_rag_responses`
  4. **Tool Success / Denial Correctness:** `correct_tool_outcomes_and_denials / total_tool_attempts`
  5. **Failure Recovery Rate (FRR):** `recovered_error_cases / total_injected_or_malformed_error_cases`
  6. **Median Latency (ms):** Median per-turn wall-clock latency across all turns (report p50 & p95)
  7. **Avg Agent / Tool Steps:** Mean number of planner/RAG/tool steps per turn (and per completed scenario)
  - Generate comparison visualizations in `outputs/figures/task5_ablation_metrics.png`.
- **≥5 Genuine Case-Wise Error Analyses:**
  - Document **at least 5 real observed failures/edge cases** across the 3 configurations or full system (e.g., LLM-centric hallucinated slot/unconfirmed write, Rules-only failure on paraphrased intent, stale-memory contamination, BM25 vs Dense lexical miss, subtle ambiguity in cross-workflow pronoun resolution).
  - Each case MUST cite exact `scenario_id`, `turn_index`, observed trace, root cause, and concrete engineering fix.
- **Enterprise Security, Privacy & Cost Analysis + Revised v2 Architecture:**
  - Analyze PII/data residency, RBAC & SSO integration, prompt-injection defense-in-depth, latency/compute cost scaling, and propose a concrete **ITAssist v2 Architecture** diagram/table addressing observed bottlenecks.

## 3. Files Owned by Task 5
- `src/evaluator.py`
- `tests/test_evaluator.py`
- `outputs/traces/task5_e2e_traces.jsonl`, `outputs/traces/task5_ablation_summary.csv`, `outputs/traces/task5_scenario_results.csv`
- `outputs/figures/task5_ablation_metrics.png`
- Notebook Task 5 (all 8 mandatory narrative sections)

## 4. Acceptance Criteria & Verification
- [ ] Zero fabricated numbers: every metric in tables and plots is computed programmatically from real executed JSONL traces.
- [ ] All 7 metrics display both percentage/value AND raw counts (e.g., `9/10 (90.0%)`).
- [ ] `pytest tests/test_evaluator.py -v` verifies metric calculation formulas and ablation runner integrity.
- [ ] At least 5 genuine case-wise error analyses reference real trace IDs.
- [ ] `docs/team_contribution.md` and `docs/genai_disclosure.md` updated.
