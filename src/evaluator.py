"""Evaluation Harness, 3-Configuration Ablation & 7 Rubric Metrics.

Owner: Task 5
Rules:
- Zero fabricated numbers: compute all 7 metrics programmatically from real traces.
- Support fair 3-configuration ablation: Rules-Only, LLM-Centric, Hybrid + RAG + Tools.
- Report both percentages/values and exact raw numerator/denominator counts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List


@dataclass
class RubricMetricsReport:
    """Container for all 7 Task 5 quantitative metrics with raw counts."""

    config_name: str
    task_completion_num: int = 0
    task_completion_den: int = 0
    slot_state_acc_num: int = 0
    slot_state_acc_den: int = 0
    grounded_response_num: int = 0
    grounded_response_den: int = 0
    tool_correctness_num: int = 0
    tool_correctness_den: int = 0
    failure_recovery_num: int = 0
    failure_recovery_den: int = 0
    median_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    avg_agent_steps: float = 0.0
    raw_scenario_results: List[Dict[str, Any]] = field(default_factory=list)


class Evaluator:
    """Runs frozen scenarios & RAG benchmarks across assistant configurations."""

    def __init__(
        self,
        scenarios_path: Path | str = "data/evaluation/scenarios_10.json",
        rag_questions_path: Path | str = "data/evaluation/rag_questions_15.json",
        output_dir: Path | str = "outputs/traces",
    ) -> None:
        self.scenarios_path = Path(scenarios_path)
        self.rag_questions_path = Path(rag_questions_path)
        self.output_dir = Path(output_dir)

    def run_scenarios(self, config_name: str = "hybrid") -> RubricMetricsReport:
        """Execute all 10 frozen scenarios and compute all 7 rubric metrics."""
        raise NotImplementedError("Task 5 owner: implement Evaluator.run_scenarios().")

    def run_ablation(self) -> Dict[str, RubricMetricsReport]:
        """Run fair 3-config ablation: rules_only, llm_centric, hybrid."""
        raise NotImplementedError("Task 5 owner: implement Evaluator.run_ablation().")
