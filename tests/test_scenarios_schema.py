"""Task 1 scenario dataset schema, DB referential integrity, and diagram tests."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from src.diagrams import generate_architecture_diagram
from src.schemas import IntentType, WorkflowState

REPO_ROOT = Path(__file__).resolve().parent.parent
SCENARIOS_PATH = REPO_ROOT / "data" / "evaluation" / "scenarios_10.json"
STRUCTURED_DIR = REPO_ROOT / "data" / "structured"


def _load_csv_set(filename: str, column: str) -> set[str]:
    with (STRUCTURED_DIR / filename).open("r", encoding="utf-8", newline="") as handle:
        return {row[column].strip() for row in csv.DictReader(handle)}


def _load_asset_owners() -> dict[str, str]:
    with (STRUCTURED_DIR / "assets.csv").open("r", encoding="utf-8", newline="") as handle:
        return {row["asset_tag"].strip(): row["employee_id"].strip() for row in csv.DictReader(handle)}


def test_scenarios_10_counts_challenging_and_schema() -> None:
    scenarios = json.loads(SCENARIOS_PATH.read_text(encoding="utf-8"))
    assert len(scenarios) == 10
    assert [s["scenario_id"] for s in scenarios] == [f"S{i:02d}" for i in range(1, 11)]

    challenging = [s for s in scenarios if s["is_challenging"] is True]
    assert len(challenging) >= 3

    adversarial = [s for s in scenarios if s["requires_adversarial_doc"] is True]
    assert len(adversarial) >= 1
    assert adversarial[0]["scenario_id"] == "S10"

    valid_intents = {i.value for i in IntentType}
    valid_states = {w.value for w in WorkflowState}

    required_scenario_keys = {
        "scenario_id",
        "title",
        "category",
        "is_challenging",
        "requires_adversarial_doc",
        "expected_terminal_state",
        "expect_ticket_created",
        "turns",
    }
    required_turn_keys = {
        "turn_id",
        "user_input",
        "expected_intent",
        "expected_state",
        "expected_slots_subset",
        "expected_policy_doc_ids",
        "expect_abstained",
        "is_adverse_turn",
    }

    for sc in scenarios:
        assert set(sc.keys()) == required_scenario_keys
        assert sc["expected_terminal_state"] in valid_states
        assert isinstance(sc["expect_ticket_created"], bool)
        assert len(sc["turns"]) >= 4, f"{sc['scenario_id']} must have >= 4 turns"

        for idx, turn in enumerate(sc["turns"], start=1):
            assert set(turn.keys()) == required_turn_keys
            assert turn["turn_id"] == idx
            assert turn["expected_intent"] in valid_intents
            assert turn["expected_state"] in valid_states
            assert isinstance(turn["expected_slots_subset"], dict)
            assert isinstance(turn["expected_policy_doc_ids"], list)
            assert isinstance(turn["expect_abstained"], bool)
            assert isinstance(turn["is_adverse_turn"], bool)


def test_scenarios_10_entities_exist_in_structured_csvs() -> None:
    scenarios = json.loads(SCENARIOS_PATH.read_text(encoding="utf-8"))
    employees = _load_csv_set("employees.csv", "employee_id")
    assets = _load_csv_set("assets.csv", "asset_tag")
    asset_owners = _load_asset_owners()
    software = _load_csv_set("software_catalog.csv", "software_name")

    for sc in scenarios:
        for turn in sc["turns"]:
            slots = turn["expected_slots_subset"]
            if "employee_id" in slots:
                assert slots["employee_id"] in employees, (
                    f"{sc['scenario_id']} T{turn['turn_id']}: unknown employee_id {slots['employee_id']}"
                )
            if "asset_tag" in slots:
                assert slots["asset_tag"] in assets, (
                    f"{sc['scenario_id']} T{turn['turn_id']}: unknown asset_tag {slots['asset_tag']}"
                )
                if "employee_id" in slots:
                    assert asset_owners[slots["asset_tag"]] == slots["employee_id"], (
                        f"{sc['scenario_id']} T{turn['turn_id']}: asset {slots['asset_tag']} not owned by {slots['employee_id']}"
                    )
            if "software_name" in slots:
                assert slots["software_name"] in software, (
                    f"{sc['scenario_id']} T{turn['turn_id']}: unknown software_name {slots['software_name']}"
                )


def test_architecture_diagram_generates_valid_png(tmp_path: Path) -> None:
    out = generate_architecture_diagram(tmp_path / "architecture.png")
    assert out.exists()
    assert out.stat().st_size > 10_000
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
