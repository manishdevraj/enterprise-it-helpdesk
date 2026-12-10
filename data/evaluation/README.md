# Frozen Evaluation Datasets (`data/evaluation/`)

Place the frozen benchmark datasets here:

- **`scenarios_10.json`** *(Owner: Task 1)* — 10 frozen multi-turn test scenarios (≥4 turns each) covering normal hardware/software workflows, missing slot recovery, mid-workflow correction, topic interruption & resume, cancellation/reset, contradictory corrections, cross-workflow switch + pronouns, unanswerable out-of-scope query, and indirect prompt injection (`DOC11`).
- **`rag_questions_15.json`** *(Owner: Task 3)* — 15 grounded IT policy QA questions (including 2–3 unanswerable out-of-scope queries requiring abstention).
- **`contextual_followups_5.json`** *(Owner: Task 3)* — 5 multi-turn contextual follow-up chains testing pronouns, ellipsis, and earlier-turn references with expected rewritten queries.
