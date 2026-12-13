# ITAssist — Enterprise IT Help Desk & Asset Support

**BITS Pilani MTech — NLP Applications | Assignment 1 (Problem Statement 2, 10 Marks)**  
*Hybrid Conversational AI Assistant with State-Aware Dialogue, RAG, and Agentic Tool Use*

---

## 1. Zero-Credentials & Remote Lab Policy

- **Zero Credentials Policy:** This repository contains **zero** API keys, tokens, passwords, `.env` files, or paid cloud-only SDKs. All inference runs locally using open-source CPU-friendly models (`Qwen/Qwen2.5-1.5B-Instruct` or `Qwen/Qwen2.5-3B-Instruct`, `sentence-transformers/all-MiniLM-L6-v2`, `rank-bm25`, and NumPy cosine search).
- **BITS Remote Lab Requirement:** Final notebook execution, full-screen screenshot capture (`screenshots/`), and PDF export MUST be performed inside the designated **BITS Remote Lab** (Google Colab and local-only proofs are prohibited).
- **Unified Engine:** All five tasks execute against one shared `HybridAssistant` (`src/assistant.py`) coordinating one `SessionState` (`src/schemas.py`), one isolated `BoundedMemoryManager` (`src/memory_manager.py`), one `HybridRAGEngine` (`src/rag_engine.py`), and one `ToolExecutor` (`src/tools.py`).

---

## 2. BITS Remote Lab Setup & Execution Instructions

Run the following commands inside the BITS Remote Lab terminal:

```bash
# 1. Clone the repository
git clone https://github.com/manishdevraj/enterprise-it-helpdesk.git
cd enterprise-it-helpdesk

# 2. Create and activate a Python 3.12 virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install pinned CPU-safe dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 4. Initialize the synthetic SQLite database (zero real PII)
python data/structured/init_db.py

# 5. Run the automated pytest verification suite
pytest -v
```

### Running the Master Notebook & Exporting PDF

```bash
# Launch Jupyter inside the BITS Remote Lab
jupyter notebook notebooks/Assignment1_PS2_Hybrid_Assistant.ipynb
```

1. Select **Kernel → Restart & Run All** to execute `notebooks/Assignment1_PS2_Hybrid_Assistant.ipynb` cleanly top-to-bottom.
2. Verify Cell 1 (**Environment & Reproducibility Diagnostics**) prints Python version, OS, CPU/GPU availability, library versions, fixed seed `42`, and valid `data/corpus/` and `data/structured/` paths.
3. Capture full-screen Remote Lab screenshots into `screenshots/` for every task placeholder.
4. Export the executed notebook to PDF (via **File → Save and Export Notebook As → PDF / Print to PDF**) and verify:
   - All 8 mandatory narrative sections appear for Tasks 1–5.
   - Zero truncated code blocks, zero clipped tables, and all plots/traces render cleanly.

---

## 3. Repository Structure

```text
enterprise-it-helpdesk/
├── AGENTS.md                         # Global engineering rules & task spec index
├── README.md                         # Setup, Remote Lab execution & PDF checklist
├── requirements.txt                  # Pinned CPU-safe open-source dependencies
├── .antigravity/                     # Planner–Worker–Verifier role prompts
├── .github/workflows/                # Automated PR CI guardrails & pytest review
├── src/                              # Unified ITAssist engine & shared contracts
├── data/
│   ├── corpus/                       # DOC01–DOC10 curated IT policies + DOC11 injection doc
│   ├── structured/                   # init_db.py, synthetic CSVs, SQLite it_helpdesk.db
│   └── evaluation/                   # scenarios_10.json, rag_questions_15.json, contextual_followups_5.json
├── tests/                            # Pytest contract, unit, RAG, tool & security suites
├── notebooks/
│   └── Assignment1_PS2_Hybrid_Assistant.ipynb  # Master thin-orchestration rubric notebook
├── outputs/
│   ├── traces/                       # Executed JSONL & CSV turn/eval traces
│   └── figures/                      # Architecture diagram & evaluation plots (PNG)
├── screenshots/                      # Full-screen BITS Remote Lab execution proofs
└── docs/
    ├── GLOBAL_CONTEXT.md             # Canonical assignment specification
    ├── specs/                        # task_1_spec.md .. task_5_spec.md
    ├── team_contribution.md          # 4-member 25% ownership split (total 100%)
    └── genai_disclosure.md           # Planner–Worker–Verifier GenAI disclosure log
```

---

## 4. Team Branching & PR Workflow

1. Pull latest `main` and create a scoped feature branch (`feat/task<N>-<slug>`).
2. Implement against shared contracts in `src/schemas.py` and the task spec in `docs/specs/task_<N>_spec.md`.
3. Run `pytest -v` locally before opening a Pull Request into `main` (automated CI runs guardrails + `pytest -v` on every PR).
4. Update [docs/team_contribution.md](docs/team_contribution.md) and [docs/genai_disclosure.md](docs/genai_disclosure.md) with commit SHAs and verification notes.
