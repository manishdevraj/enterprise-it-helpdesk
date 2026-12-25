# Assignment 1 (PS2) — Grading Post-Mortem & Lessons Learned

**Course:** BITS Pilani WILP M.Tech (AI & ML) — NLP Applications  
**Project:** ITAssist — Enterprise IT Help Desk & Asset Support (Group 20)  
**Final Score:** **8.5 / 10.0**

---

## 1. Task-Wise Score Breakdown & Grader Feedback

| Task | Score | Deduction | Grader Highlights & Deduction Root Cause |
| :--- | :---: | :---: | :--- |
| **Task 1 — Domain, Corpus, DB, Arch & Scenarios** | **2.00 / 2.00** | `0.00` | Comprehensive domain selection, workflows, 11-doc corpus, SQLite DB, 8-component architecture, and 10 frozen scenarios. |
| **Task 2 — Stateful FSM & Slot Validation** | **1.75 / 2.00** | `-0.25` | FSM integrated live `Qwen2.5-1.5B-Instruct` with slot validation, correction, cancellation, and reset. **Gap:** Live LLM misclassified an asset-identification turn (`"The asset tag is AST-LP-2041."`) as `software_access_request` mid-hardware-workflow; deterministic FSM protected the workflow, but semantic validation of LLM intent/slot proposals needs improvement. |
| **Task 3 — Hybrid RAG & Bounded Memory** | **1.50 / 2.00** | `-0.50` | Hybrid BM25 + MiniLM + RRF (39 chunks), contextual memory, citation validation, abstention, and stale-memory analysis worked well. **Gaps:** (1) RAG evaluation used a deterministic extractive fallback (`llm_client=None`) instead of live LLM-generated grounded answers, and `15/15` measured retrieval + citation validity rather than semantic answer correctness; (2) **Artifact mismatch:** notebook reported `19/19` grounded citations while `outputs/traces/task3_memory_ablation.csv` in the ZIP reported `17/19` (from an earlier offline-hash GitHub run). |
| **Task 4 — Validated Tools, Chain & Security** | **2.00 / 2.00** | `0.00` | All 4 validated local tools, dependent execution, SQLite `audit_log`, one-time confirmation tokens, idempotency safeguards, and `6/6` adverse-case tests passed cleanly. |
| **Task 5 — End-to-End Eval & 3-Config Ablation** | **1.25 / 2.00** | `-0.75` | `10/10` hybrid scenario completion, regression checks, and detailed failure analysis. **Gaps:** (1) **Artifact mismatch:** notebook reported `rules_only` `8/10`, `hybrid` `41/41` state accuracy, and `30.22 ms` latency, while `outputs/traces/task5_metrics_comparison.csv` in the ZIP (pulled from GitHub `src/evaluator.py`) reported `rules_only` `10/10`, `hybrid` `40/41`, and `12.33 ms`; (2) **Baseline parity:** baseline configurations lacked equivalent tool-execution capabilities and several detailed metrics were reported only for `hybrid`. |
| **Total** | **8.50 / 10.00** | **`-1.50`** | Strong technical execution; `~1.0` of the `-1.5` deduction came from avoidable packaging/artifact sync and baseline-symmetry gaps. |

---

## 2. Reusable Engineering Guardrails for Assignment 2 & Future Projects

### 1. Single Source of Truth for Notebook & Exported Artifacts
- **Rule:** Never mix git-tracked `outputs/traces/*.csv` from a separate codebase (`src/`) with a standalone notebook's executed outputs when building the submission ZIP.
- **Guardrail:** Always export every CSV, JSONL, and PNG directly from the **exact submitted notebook execution**, and add a final assertion cell verifying that every number printed in the notebook matches the corresponding CSV on disk before zipping.

### 2. Live LLM Generation + Semantic Faithfulness in RAG
- **Rule:** Wire the live open-source local LLM (`LocalTransformersLLMClient` / Ollama) into the RAG answer generation path (not just NLU) — avoid defaulting to extractive snippet fallback in the graded evaluation run.
- **Guardrail:** Report **answerable semantic accuracy** (key-fact coverage / NLI faithfulness) separately from **out-of-scope abstention accuracy**, so retrieval/citation checks and semantic answer quality are both transparently measured.

### 3. Symmetric Baseline Design & Complete Metric Matrix
- **Rule:** When comparing configurations (e.g., `rules_only` vs. `llm_centric` vs. `hybrid`), give **all configurations equivalent access to tools and knowledge sources**, varying only the *control and safety architecture* (deterministic FSM, schema validation, confirmation gate, sandboxing).
- **Guardrail:** Compute and display **every evaluation metric across all configurations** in one unified comparison table — never report metrics for the proposed hybrid system alone.

### 4. State-Conditioned NLU Prompting & Semantic Intent Validation
- **Rule:** Pass the active FSM state (`workflow_state`, `active_workflow`, and already-filled `slots`) into the LLM NLU prompt so short slot-filling replies (e.g., `"The asset tag is AST-LP-2041."`) are interpreted in workflow context rather than misclassified into an unrelated intent.
- **Guardrail:** Add a semantic consistency check between the LLM's proposed intent and extracted entities (e.g., an `asset_tag` during an active hardware workflow cannot flip intent to `software_access_request` without an explicit user topic-switch cue).

### 5. Clean Pre-Submission Verification Pass
- Run the final notebook end-to-end inside the designated **BITS Remote Lab** (verify OS/Python/model printout matches Remote Lab screenshots).
- Remove any redundant or warning-printing cells before PDF export.
- Verify the final ZIP is strictly under the LMS size limit (`< 10 MB`), contains zero `.DS_Store`/junk files, and has 100% consistent filenames, team contribution tables, and CSV artifacts.
