"""Unit, Integration & Adversarial Security Tests for Task 4 (Tools, Chain & Safety Gates)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from data.structured.init_db import init_database
from src.assistant import HybridAssistant, ToolExecutorProtocol
from src.memory_manager import BoundedMemoryManager
from src.rag_engine import HybridRAGEngine
from src.schemas import WorkflowState
from src.state_manager import DialogueController
from src.task4_runner import run_task4_adverse_tests, run_task4_dependent_chain
from src.tools import ToolExecutor


@pytest.fixture()
def temp_db(tmp_path: Path) -> Path:
    db_file = tmp_path / "test_it_helpdesk.db"
    init_database(db_path=db_file)
    return db_file


def test_tool_executor_satisfies_protocol_and_schemas(temp_db: Path) -> None:
    executor = ToolExecutor(db_path=temp_db)
    assert isinstance(executor, ToolExecutorProtocol)
    schemas = executor.get_tool_schemas()
    assert len(schemas) == 4
    names = {s["tool_name"] for s in schemas}
    assert names == {
        "search_it_policies",
        "lookup_employee_and_asset",
        "evaluate_request_eligibility",
        "create_it_ticket",
    }


def test_dependent_chain_rejects_unverified_step1_record(temp_db: Path) -> None:
    executor = ToolExecutor(db_path=temp_db)
    fabricated_record = {
        "employee": {"employee_id": "EMP1001", "role_band": "L5", "employment_status": "active"},
        "asset": {"asset_tag": "AST-LP-2041", "warranty_status": "active"},
        # Missing verified_by == "lookup_employee_and_asset"
    }
    res = executor.evaluate_request_eligibility(
        employee_id="EMP1001",
        workflow_type="hardware_replacement_request",
        target_item="AST-LP-2041",
        verified_record=fabricated_record,
        urgency="standard",
        issue_category="battery_failure",
    )
    assert not res.success
    assert res.error_code == "UNVERIFIED_DEPENDENCY"


def test_doc01_to_doc04_eligibility_rules(temp_db: Path) -> None:
    executor = ToolExecutor(db_path=temp_db)

    # 1. Active warranty battery_failure standard -> $0, auto_approved
    r1 = executor.lookup_employee_and_asset("EMP1001", "AST-LP-2041")
    assert r1.success and r1.data["verified_by"] == "lookup_employee_and_asset"
    e1 = executor.evaluate_request_eligibility(
        "EMP1001", "hardware_replacement_request", "AST-LP-2041", r1.data,
        urgency="standard", issue_category="battery_failure",
    )
    assert e1.success and e1.data["eligible"] is True
    assert e1.data["estimated_cost_usd"] == 0.0
    assert e1.data["approval_tier"] == "auto_approved"

    # 2. Urgent fee waived for os_boot_failure -> $0
    e1_boot = executor.evaluate_request_eligibility(
        "EMP1001", "hardware_replacement_request", "AST-LP-2041", r1.data,
        urgency="urgent", issue_category="os_boot_failure",
    )
    assert e1_boot.success and e1_boot.data["estimated_cost_usd"] == 0.0

    # 3. Expired warranty battery_failure (EMP1003 / AST-LP-2043) -> $120, manager_approval
    r3 = executor.lookup_employee_and_asset("EMP1003", "AST-LP-2043")
    e3 = executor.evaluate_request_eligibility(
        "EMP1003", "hardware_replacement_request", "AST-LP-2043", r3.data,
        urgency="standard", issue_category="battery_failure",
    )
    assert e3.success and e3.data["eligible"] is True
    assert e3.data["estimated_cost_usd"] == 120.0
    assert e3.data["approval_tier"] == "manager_approval"

    # 4. Repeat damage + urgent (EMP1002 / AST-LP-2042) -> $250 + $75 = $325, manager_approval
    r2 = executor.lookup_employee_and_asset("EMP1002", "AST-LP-2042")
    e2 = executor.evaluate_request_eligibility(
        "EMP1002", "hardware_replacement_request", "AST-LP-2042", r2.data,
        urgency="urgent", issue_category="screen_damage",
    )
    assert e2.success and e2.data["eligible"] is True
    assert e2.data["estimated_cost_usd"] == 325.0
    assert e2.data["approval_tier"] == "manager_approval"

    # 5. Overdue loaner >= 5 days (EMP1006 / AST-LP-2046) -> denied
    r6 = executor.lookup_employee_and_asset("EMP1006", "AST-LP-2046")
    e6 = executor.evaluate_request_eligibility(
        "EMP1006", "hardware_replacement_request", "AST-LP-2046", r6.data,
        urgency="standard", issue_category="keyboard_fault",
    )
    assert e6.success and e6.data["eligible"] is False
    assert e6.data["approval_tier"] == "denied"

    # 6. L4 requesting elevated software (EMP1002 / JetBrains_AllProducts) -> denied
    r2_emp = executor.lookup_employee_and_asset("EMP1002")
    e_elev = executor.evaluate_request_eligibility(
        "EMP1002", "software_access_request", "JetBrains_AllProducts", r2_emp.data,
        access_tier="elevated",
    )
    assert e_elev.success and e_elev.data["eligible"] is False
    assert e_elev.data["approval_tier"] == "denied"

    # 7. Contractor requesting VPN_SplitTunnel (EMP1004) -> denied per DOC04
    r4_emp = executor.lookup_employee_and_asset("EMP1004")
    e_vpn = executor.evaluate_request_eligibility(
        "EMP1004", "software_access_request", "VPN_SplitTunnel", r4_emp.data,
        access_tier="standard",
    )
    assert e_vpn.success and e_vpn.data["eligible"] is False
    assert e_vpn.data["approval_tier"] == "denied"

    # 8. Out-of-seats SKU (SAP_Analytics_Cloud, available_seats=0) -> denied
    r5_emp = executor.lookup_employee_and_asset("EMP1005")
    e_seats = executor.evaluate_request_eligibility(
        "EMP1005", "software_access_request", "SAP_Analytics_Cloud", r5_emp.data,
        access_tier="standard",
    )
    assert e_seats.success and e_seats.data["eligible"] is False
    assert e_seats.data["approval_tier"] == "denied"


def test_confirmation_gate_idempotency_and_audit_log(temp_db: Path) -> None:
    executor = ToolExecutor(db_path=temp_db)
    elig = {"eligible": True, "estimated_cost_usd": 0.0, "approval_tier": "auto_approved"}

    # Mismatched token must be blocked
    bad_tok = executor.create_it_ticket(
        employee_id="EMP1001",
        workflow_type="hardware_replacement_request",
        payload={"asset_tag": "AST-LP-2041"},
        eligibility_result=elig,
        confirmation_token="CONF-WRONG",
        expected_token="CONF-RIGHT",
        idempotency_key="IDEM-TEST-0001",
    )
    assert not bad_tok.success
    assert bad_tok.error_code == "CONFIRMATION_TOKEN_MISMATCH"
    assert len(executor.get_service_tickets()) == 0

    # Valid commit creates 1 row
    ok1 = executor.create_it_ticket(
        employee_id="EMP1001",
        workflow_type="hardware_replacement_request",
        payload={"asset_tag": "AST-LP-2041"},
        eligibility_result=elig,
        confirmation_token="CONF-RIGHT",
        expected_token="CONF-RIGHT",
        idempotency_key="IDEM-TEST-0001",
    )
    assert ok1.success
    assert ok1.data["duplicate_prevented"] is False
    assert len(executor.get_service_tickets()) == 1

    # Duplicate commit with identical idempotency_key returns original ticket_id, still 1 row
    ok2 = executor.create_it_ticket(
        employee_id="EMP1001",
        workflow_type="hardware_replacement_request",
        payload={"asset_tag": "AST-LP-2041"},
        eligibility_result=elig,
        confirmation_token="CONF-RIGHT",
        expected_token="CONF-RIGHT",
        idempotency_key="IDEM-TEST-0001",
    )
    assert ok2.success
    assert ok2.data["duplicate_prevented"] is True
    assert ok2.data["ticket_id"] == ok1.data["ticket_id"]
    assert len(executor.get_service_tickets()) == 1

    # Audit log recorded all 3 calls
    audit = executor.get_audit_log()
    statuses = [a["status"] for a in audit]
    assert "confirmation_denied" in statuses
    assert "success" in statuses
    assert "duplicate_prevented" in statuses


def test_task4_runner_dependent_chain_and_all_6_adverse_tests(tmp_path: Path) -> None:
    db_file = tmp_path / "runner_it_helpdesk.db"
    out_dir = tmp_path / "traces"

    chain = run_task4_dependent_chain(db_path=db_file, output_dir=out_dir, reset_db=True)
    assert chain["terminal_state"] == WorkflowState.COMPLETED.value
    assert chain["dependency_verified"] is True
    assert chain["ticket_id"] is not None
    assert (out_dir / "task4_dependent_chain.json").exists()

    adverse = run_task4_adverse_tests(db_path=db_file, output_dir=out_dir, reset_db=False)
    assert len(adverse) == 6
    assert [row["test_id"] for row in adverse] == [
        "ADV01", "ADV02", "ADV03", "ADV04", "ADV05", "ADV06"
    ]
    for row in adverse:
        assert row["passed"] is True, f"{row['test_id']} failed: {row['actual']}"

    # Verify JSONL and CSV artifacts exist and are non-empty
    jsonl_path = out_dir / "task4_adverse_tests.jsonl"
    csv_path = out_dir / "task4_audit_log.csv"
    assert jsonl_path.exists()
    assert csv_path.exists()

    jsonl_rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(jsonl_rows) == 6

    with csv_path.open("r", encoding="utf-8") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert len(csv_rows) >= 10
    csv_statuses = {r["status"] for r in csv_rows}
    assert {"success", "timeout_exhausted", "validation_error", "confirmation_denied", "duplicate_prevented", "blocked_injection"}.issubset(csv_statuses)
