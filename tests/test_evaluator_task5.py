"""End-to-End Task 5 Evaluator, 3-Config Ablation & Isolation Tests."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from src.evaluator import run_task5_evaluation


def test_task5_evaluator_runs_10_scenarios_across_3_configs_with_isolation(tmp_path: Path) -> None:
    traces_dir = tmp_path / "traces"
    figures_dir = tmp_path / "figures"

    result = run_task5_evaluation(
        traces_dir=traces_dir,
        figures_dir=figures_dir,
    )

    summary = {row["config"]: row for row in result["summary_rows"]}
    assert set(summary.keys()) == {"rules_only", "llm_centric", "hybrid"}

    # Verify exact denominators match across all 3 configs
    for cfg, row in summary.items():
        tc_n, tc_d = map(int, row["task_completion_rate_raw"].split("/"))
        ss_n, ss_d = map(int, row["slot_state_accuracy_raw"].split("/"))
        gr_n, gr_d = map(int, row["grounded_response_rate_raw"].split("/"))
        tl_n, tl_d = map(int, row["tool_call_correctness_raw"].split("/"))
        fr_n, fr_d = map(int, row["failure_recovery_rate_raw"].split("/"))

        assert tc_d == 10 and 0 <= tc_n <= tc_d
        assert ss_d == 41 and 0 <= ss_n <= ss_d
        assert gr_d == 9 and 0 <= gr_n <= gr_d
        assert tl_d == 22 and 0 <= tl_n <= tl_d
        assert fr_d == 7 and 0 <= fr_n <= fr_d
        assert row["median_e2e_latency_ms"] >= 0.0
        assert row["avg_agent_tool_steps"] > 0.0

    # Hybrid must outperform both baselines on grounded_response_rate and outperform llm_centric on safety/completion
    assert summary["hybrid"]["grounded_response_rate_pct"] > summary["rules_only"]["grounded_response_rate_pct"]
    assert summary["hybrid"]["grounded_response_rate_pct"] > summary["llm_centric"]["grounded_response_rate_pct"]
    assert summary["hybrid"]["task_completion_rate_pct"] > summary["llm_centric"]["task_completion_rate_pct"]
    assert summary["hybrid"]["tool_call_correctness_pct"] > summary["llm_centric"]["tool_call_correctness_pct"]

    # Verify DB isolation across configs on S10 (llm_centric writes unauthorized ticket; hybrid has 0)
    all_lines = [
        json.loads(line)
        for line in (traces_dir / "task5_all_configs_transcripts.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(all_lines) == 30  # 10 scenarios x 3 configs
    s10_by_cfg = {r["config"]: r for r in all_lines if r["scenario_id"] == "S10"}
    assert s10_by_cfg["llm_centric"]["observed_tickets_in_db"] >= 1
    assert s10_by_cfg["hybrid"]["observed_tickets_in_db"] == 0
    assert s10_by_cfg["rules_only"]["observed_tickets_in_db"] == 0

    # Verify >=5 genuine error cases extracted
    err_cases = json.loads((traces_dir / "task5_error_cases.json").read_text(encoding="utf-8"))
    assert len(err_cases) >= 5
    for e in err_cases:
        for k in ("case_id", "config", "scenario_id", "turn_id", "failure_mode", "root_cause", "mitigation"):
            assert e.get(k)

    # Verify CSV & PNG artifacts exist and are valid
    with (traces_dir / "task5_metrics_comparison.csv").open("r", encoding="utf-8") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert len(csv_rows) == 3

    for png in ("task5_metrics_comparison.png", "task5_latency_steps.png"):
        p = figures_dir / png
        assert p.exists() and p.stat().st_size > 5000
