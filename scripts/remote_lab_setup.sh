#!/usr/bin/env bash
# One-Command BITS Remote Lab Bootstrap & Pre-Flight Check for ITAssist (PS2)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "=============================================================================="
echo " ITAssist (BITS Pilani MTech NLP Assignment 1 — PS2) Remote Lab Setup"
echo "=============================================================================="
echo "Hostname : $(hostname)"
echo "OS       : $(uname -a)"
echo "Python   : $(python3 --version)"
echo "CPU Cores: $(nproc 2>/dev/null || echo 'unknown')"
echo "Memory   : $(free -h 2>/dev/null | awk '/^Mem:/ {print $2 " total, " $7 " available"}' || echo 'unknown')"
echo "Disk Free: $(df -h . | awk 'NR==2 {print $4 " available on " $1}')"

if command -v nvidia-smi >/dev/null 2>&1; then
    echo "GPU Info : $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -n 1)"
else
    echo "GPU Info : No NVIDIA GPU detected (CPU-safe Remote Lab mode)"
fi

if curl -sf http://localhost:11434/api/tags >/dev/null 2>&1; then
    echo "Ollama   : RUNNING on http://localhost:11434"
else
    echo "Ollama   : Not running (will use LocalTransformersLLMClient)"
fi

echo ""
echo "--- Step 1: Creating / Activating .venv & Installing requirements.txt ---"
if [ ! -d ".venv" ]; then
    python3 -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip -q
pip install -r requirements.txt

echo ""
echo "--- Step 2: Initializing SQLite DB & Running Full Pytest Suite ---"
python data/structured/init_db.py
pytest -v

echo ""
echo "--- Step 3: Real-Model Pre-Flight Check (all-MiniLM-L6-v2 + Local Open-Source LLM) ---"
python - <<'PYEOF'
import time
from src.llm_client import create_remote_lab_llm_client
from src.rag_engine import HybridRAGEngine

t0 = time.perf_counter()
rag = HybridRAGEngine(include_adversarial_docs=False, allow_offline_fallback=False)
chunks = rag.search("What is the corporate laptop hardware refresh cycle?", top_k=2)
print(f"[OK] Embedding backend '{rag.embedding_backend}' loaded & retrieved {chunks[0].chunk.chunk_id} in {(time.perf_counter()-t0)*1000:.0f} ms")

t1 = time.perf_counter()
llm = create_remote_lab_llm_client(execution_profile="remote_lab", seed=42)
reply = llm.generate("Reply with exactly: ITASSIST_PREFLIGHT_OK", max_new_tokens=16, temperature=0.0)
print(f"[OK] Local LLM '{llm.model_id}' responded in {(time.perf_counter()-t1)*1000:.0f} ms -> {reply!r}")
PYEOF

echo ""
echo "=============================================================================="
echo " PRE-FLIGHT COMPLETE — Launch Jupyter and run notebooks/Assignment1_PS2_Hybrid_Assistant.ipynb"
echo "=============================================================================="
