"""Scaffold smoke tests verifying shared Pydantic contracts, DB DDL, and package imports."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from pydantic import ValidationError

from data.structured.init_db import init_database
from src.assistant import HybridAssistant
from src.schemas import (
    AccessTier,
    DialogueState,
    HardwareReplacementSlots,
    Intent,
    IssueCategory,
    SoftwareAccessSlots,
    UrgencyLevel,
)


def test_hardware_slots_valid() -> None:
    slots = HardwareReplacementSlots(
        employee_id="EMP1001",
        asset_tag="AST-LT-1001",
        issue_category=IssueCategory.SCREEN_DAMAGE,
        urgency=UrgencyLevel.URGENT,
    )
    assert slots.employee_id == "EMP1001"
    assert slots.asset_tag == "AST-LT-1001"


@pytest.mark.parametrize("bad_emp", ["EMP12", "E1001", "emp1001", "1001"])
def test_hardware_slots_rejects_bad_employee_id(bad_emp: str) -> None:
    with pytest.raises(ValidationError):
        HardwareReplacementSlots(employee_id=bad_emp)


@pytest.mark.parametrize("bad_asset", ["AST-999", "AST-LT-99", "LT-1001", "ast-lt-1001"])
def test_hardware_slots_rejects_bad_asset_tag(bad_asset: str) -> None:
    with pytest.raises(ValidationError):
        HardwareReplacementSlots(asset_tag=bad_asset)


def test_software_slots_validation() -> None:
    slots = SoftwareAccessSlots(
        employee_id="EMP1002",
        software_name="Docker_Business",
        access_tier=AccessTier.STANDARD,
        business_justification="Needed for local container builds on sprint service.",
    )
    assert slots.access_tier == AccessTier.STANDARD

    with pytest.raises(ValidationError):
        SoftwareAccessSlots(business_justification="short")

    with pytest.raises(ValidationError):
        SoftwareAccessSlots(access_tier="superadmin")  # type: ignore[arg-type]


def test_unified_assistant_initializes_cleanly() -> None:
    assistant = HybridAssistant()
    assert assistant.state.dialogue_state == DialogueState.IDLE
    assert assistant.state.active_workflow is None
    assert assistant.state.filled_slots == {}


def test_sqlite_schema_creates_all_five_tables(tmp_path: Path) -> None:
    db_file = init_database(tmp_path / "test_it_helpdesk.db")
    with sqlite3.connect(db_file) as conn:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
    expected = {
        "employees",
        "assets",
        "software_catalog",
        "service_tickets",
        "audit_log",
    }
    assert expected.issubset(tables)
