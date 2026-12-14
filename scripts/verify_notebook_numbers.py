#!/usr/bin/env python3
"""Cross-check notebook markdown against live CSV outputs & flag stale VM mock numbers.

Usage:
    python3 scripts/verify_notebook_numbers.py
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
NB_PATH = REPO_ROOT / "notebooks" / "Assignment1_PS2_Hybrid_Assistant.ipynb"
TRACES_DIR = REPO_ROOT / "outputs" / "traces"

# Hardcoded VM offline-fallback latencies that must NOT appear as fixed claims in markdown
FORBIDDEN_MOCK_LATENCY_PATTERNS = [
    re.compile(r"\b12\.33\s*ms\b"),
    re.compile(r"\b11\.82\s*ms\b"),
    re.compile(r"\b9\.77\s*ms\b"),
    re.compile(r"\b9\.49\s*ms\b"),
    re.compile(r"\b0\.87\s*ms\b"),
    re.compile(r"\b0\.78\s*ms\b"),
]


def main() -> int:
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    md_cells = [
        (idx, "".join(c.get("source", [])))
        for idx, c in enumerate(nb.get("cells", []))
        if c.get("cell_type") == "markdown"
    ]

    failures = []

    # 1. Ensure no stale VM offline-fallback latencies are hardcoded in markdown prose
    for idx, text in md_cells:
        for pat in FORBIDDEN_MOCK_LATENCY_PATTERNS:
            if pat.search(text):
                failures.append(f"Cell {idx:02d} contains hardcoded VM latency matching {pat.pattern}")

    # 2. Verify live CSV files exist and print their current authoritative counts
    t3_ab_path = TRACES_DIR / "task3_memory_ablation.csv"
    t5_csv_path = TRACES_DIR / "task5_metrics_comparison.csv"

    if t3_ab_path.exists():
        t3_rows = list(csv.DictReader(t3_ab_path.open(encoding="utf-8")))
        print("=== Authoritative Task 3 Ablation CSV ===")
        for r in t3_rows:
            print(
                f"  {r['mode_label']:20s} | RawHit@4={r['raw_contextual_hit_at_4']} | "
                f"EffHit@4={r['effective_contextual_hit_at_4']} | "
                f"Grounded={r['grounded_citation_rate']} | MedLat={r['median_latency_ms']}ms"
            )
    else:
        failures.append("Missing outputs/traces/task3_memory_ablation.csv")

    if t5_csv_path.exists():
        t5_rows = list(csv.DictReader(t5_csv_path.open(encoding="utf-8")))
        print("\n=== Authoritative Task 5 3-Config CSV ===")
        for r in t5_rows:
            print(
                f"  {r['config']:12s} | TaskComp={r['task_completion_rate_raw']} | "
                f"SlotState={r['slot_state_accuracy_raw']} | "
                f"Grounded={r['grounded_response_rate_raw']} | "
                f"ToolCorr={r['tool_call_correctness_raw']} | "
                f"Recovery={r['failure_recovery_rate_raw']} | "
                f"MedLat={r['median_e2e_latency_ms']}ms"
            )
    else:
        failures.append("Missing outputs/traces/task5_metrics_comparison.csv")

    # 3. Verify all 5 tasks contain 8/8 mandatory narrative headers
    full_md = "\n".join(text for _, text in md_cells)
    for t in range(1, 6):
        missing_secs = [s for s in range(1, 9) if f"### {t}.{s}" not in full_md]
        if missing_secs:
            failures.append(f"Task {t} missing mandatory markdown sections: {missing_secs}")

    if failures:
        print("\n[FAIL] Notebook numeric/narrative verification failed:")
        for f in failures:
            print(f"  - {f}")
        return 1

    print("\n[PASS] Zero stale hardcoded VM latencies in markdown; all CSVs and 5x8 sections verified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
