"""Structured SQLite database & CSV seed integrity tests (Task 1 — PR 1B)."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

import pytest

from data.structured.init_db import get_table_counts, init_database
from src.schemas import validate_asset_tag, validate_employee_id

STRICT_ASSET_TAG_REGEX = re.compile(r"^AST-(LP|MN|DK)-\d{4}$")


def test_init_database_idempotent_and_exact_row_counts(tmp_path: Path) -> None:
    db_file = tmp_path / "test_it_helpdesk.db"
    # Run twice to prove idempotency
    init_database(db_file)
    init_database(db_file)

    counts = get_table_counts(db_file)
    assert counts == {
        "employees": 15,
        "assets": 25,
        "software_catalog": 12,
        "service_tickets": 0,
        "audit_log": 0,
    }


def test_all_employee_ids_and_asset_tags_pass_shared_validators(tmp_path: Path) -> None:
    db_file = init_database(tmp_path / "test_it_helpdesk.db")
    with sqlite3.connect(db_file) as conn:
        emp_ids = [row[0] for row in conn.execute("SELECT employee_id FROM employees").fetchall()]
        asset_rows = conn.execute("SELECT asset_tag, employee_id FROM assets").fetchall()

    assert len(emp_ids) == 15
    for emp_id in emp_ids:
        assert validate_employee_id(emp_id) == emp_id

    assert len(asset_rows) == 25
    for asset_tag, owner_id in asset_rows:
        assert validate_asset_tag(asset_tag) == asset_tag
        assert STRICT_ASSET_TAG_REGEX.match(asset_tag), f"Tag {asset_tag} violates ^AST-(LP|MN|DK)-\\d{{4}}$"
        assert owner_id in emp_ids


def test_required_personas_and_edge_case_assets(tmp_path: Path) -> None:
    db_file = init_database(tmp_path / "test_it_helpdesk.db")
    with sqlite3.connect(db_file) as conn:
        conn.row_factory = sqlite3.Row
        emps = {
            row["employee_id"]: dict(row)
            for row in conn.execute("SELECT * FROM employees").fetchall()
        }
        assets = {
            row["asset_tag"]: dict(row)
            for row in conn.execute("SELECT * FROM assets").fetchall()
        }

    # Required employee personas
    assert (emps["EMP1001"]["department"], emps["EMP1001"]["role_band"], emps["EMP1001"]["employment_status"]) == ("Engineering", "L5", "active")
    assert (emps["EMP1002"]["department"], emps["EMP1002"]["role_band"], emps["EMP1002"]["employment_status"]) == ("Engineering", "L4", "active")
    assert (emps["EMP1003"]["department"], emps["EMP1003"]["role_band"], emps["EMP1003"]["employment_status"]) == ("Design", "L4", "active")
    assert (emps["EMP1004"]["department"], emps["EMP1004"]["role_band"], emps["EMP1004"]["employment_status"]) == ("Engineering", "Contractor", "active")
    assert (emps["EMP1005"]["department"], emps["EMP1005"]["role_band"], emps["EMP1005"]["employment_status"]) == ("Data", "L6", "active")
    assert (emps["EMP1015"]["department"], emps["EMP1015"]["role_band"], emps["EMP1015"]["employment_status"]) == ("Sales", "L3", "offboarding")

    # Required asset edge cases
    assert assets["AST-LP-2041"]["employee_id"] == "EMP1001"
    assert assets["AST-LP-2041"]["warranty_status"] == "active"
    assert assets["AST-LP-2041"]["replacement_count"] == 0
    assert assets["AST-LP-2041"]["overdue_loaner_days"] == 0

    assert assets["AST-MN-3012"]["employee_id"] == "EMP1001"

    assert assets["AST-LP-2042"]["employee_id"] == "EMP1002"
    assert assets["AST-LP-2042"]["replacement_count"] == 1

    assert assets["AST-LP-2043"]["employee_id"] == "EMP1003"
    assert assets["AST-LP-2043"]["warranty_status"] == "expired"

    assert assets["AST-LP-2046"]["employee_id"] == "EMP1006"
    assert assets["AST-LP-2046"]["overdue_loaner_days"] == 6


def test_required_software_skus_costs_and_out_of_seats(tmp_path: Path) -> None:
    db_file = init_database(tmp_path / "test_it_helpdesk.db")
    with sqlite3.connect(db_file) as conn:
        conn.row_factory = sqlite3.Row
        skus = {
            row["software_name"]: dict(row)
            for row in conn.execute("SELECT * FROM software_catalog").fetchall()
        }

    expected_costs = {
        "JetBrains_AllProducts": 299.0,
        "Figma_Pro": 180.0,
        "Tableau_Creator": 840.0,
        "Docker_Business": 288.0,
        "VPN_SplitTunnel": 0.0,
    }
    for name, cost in expected_costs.items():
        assert name in skus, f"Missing required SKU {name}"
        assert skus[name]["annual_cost_usd"] == cost

    zero_seat_skus = [name for name, row in skus.items() if row["available_seats"] == 0]
    assert len(zero_seat_skus) >= 1, "Expected at least 1 SKU with available_seats == 0"


def test_service_tickets_unique_idempotency_key_and_fk_constraint(tmp_path: Path) -> None:
    db_file = init_database(tmp_path / "test_it_helpdesk.db")
    with sqlite3.connect(db_file) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute(
            """
            INSERT INTO service_tickets (
                ticket_id, employee_id, workflow_type, payload_json,
                estimated_cost_usd, approval_tier, idempotency_key, status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "TKT-0001",
                "EMP1001",
                "hardware_replacement_request",
                '{"asset_tag": "AST-LP-2041"}',
                0.0,
                "auto_approved",
                "idem-unique-001",
                "open",
                "2026-12-13T00:00:00Z",
            ),
        )

        # Duplicate idempotency_key MUST fail with IntegrityError
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO service_tickets (
                    ticket_id, employee_id, workflow_type, payload_json,
                    estimated_cost_usd, approval_tier, idempotency_key, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "TKT-0002",
                    "EMP1001",
                    "hardware_replacement_request",
                    '{"asset_tag": "AST-LP-2041"}',
                    0.0,
                    "auto_approved",
                    "idem-unique-001",
                    "open",
                    "2026-12-13T00:00:01Z",
                ),
            )

        # Unknown employee_id MUST fail FK check
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO service_tickets (
                    ticket_id, employee_id, workflow_type, payload_json,
                    estimated_cost_usd, approval_tier, idempotency_key, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "TKT-0003",
                    "EMP9999",
                    "hardware_replacement_request",
                    '{"asset_tag": "AST-LP-2041"}',
                    0.0,
                    "auto_approved",
                    "idem-unique-002",
                    "open",
                    "2026-12-13T00:00:02Z",
                ),
            )
