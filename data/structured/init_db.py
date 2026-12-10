"""Initialize synthetic SQLite database `data/structured/it_helpdesk.db`.

Owner: Task 1
Creates the 5 required tables:
- employees (15 synthetic rows from employees.csv)
- assets (25 synthetic rows from assets.csv)
- software_catalog (12 synthetic SKUs from software_catalog.csv)
- service_tickets (state-changing target table, empty on seed)
- audit_log (immutable tool audit trail, empty on seed)
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = BASE_DIR / "it_helpdesk.db"

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

DROP TABLE IF EXISTS audit_log;
DROP TABLE IF EXISTS service_tickets;
DROP TABLE IF EXISTS assets;
DROP TABLE IF EXISTS software_catalog;
DROP TABLE IF EXISTS employees;

CREATE TABLE employees (
    employee_id TEXT PRIMARY KEY,
    full_name TEXT NOT NULL,
    department TEXT NOT NULL,
    role_band TEXT NOT NULL,
    manager_id TEXT,
    location TEXT NOT NULL,
    employment_status TEXT NOT NULL
);

CREATE TABLE assets (
    asset_tag TEXT PRIMARY KEY,
    employee_id TEXT NOT NULL,
    device_model TEXT NOT NULL,
    purchase_date TEXT NOT NULL,
    warranty_expiry TEXT NOT NULL,
    warranty_status TEXT NOT NULL,
    replacement_count INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY (employee_id) REFERENCES employees(employee_id)
);

CREATE TABLE software_catalog (
    software_name TEXT PRIMARY KEY,
    annual_cost_usd REAL NOT NULL,
    available_seats INTEGER NOT NULL,
    allowed_departments TEXT NOT NULL,
    requires_manager_approval INTEGER NOT NULL,
    elevated_allowed_bands TEXT NOT NULL
);

CREATE TABLE service_tickets (
    ticket_id TEXT PRIMARY KEY,
    employee_id TEXT NOT NULL,
    workflow_type TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    estimated_cost_usd REAL NOT NULL,
    approval_tier TEXT NOT NULL,
    idempotency_key TEXT NOT NULL UNIQUE,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (employee_id) REFERENCES employees(employee_id)
);

CREATE TABLE audit_log (
    trace_id TEXT PRIMARY KEY,
    timestamp TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    args_hash TEXT NOT NULL,
    status TEXT NOT NULL,
    confirmation_verified INTEGER NOT NULL DEFAULT 0,
    idempotency_key TEXT,
    error_code TEXT
);
"""


def init_database(db_path: Path | str = DEFAULT_DB_PATH) -> Path:
    """Create schema and seed synthetic CSV records (Task 1 owner to wire CSV loading)."""
    target = Path(db_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(target) as conn:
        conn.executescript(SCHEMA_SQL)
        # Task 1 owner: load employees.csv (15), assets.csv (25), software_catalog.csv (12)
    return target


if __name__ == "__main__":
    path = init_database()
    print(f"Initialized SQLite schema at {path}. (Task 1 owner: add CSV seeding)")
