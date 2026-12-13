"""Initialize synthetic SQLite database `data/structured/it_helpdesk.db`.

Owner: Task 1 (Member 1)
Idempotently creates the 5 canonical tables with foreign keys enabled:
- employees (15 synthetic rows seeded from employees.csv)
- assets (25 synthetic rows seeded from assets.csv)
- software_catalog (12 synthetic SKUs seeded from software_catalog.csv)
- service_tickets (state-changing target table with UNIQUE(idempotency_key), empty on seed)
- audit_log (immutable tool audit trail, empty on seed)
"""

from __future__ import annotations

import csv
import sqlite3
from pathlib import Path
from typing import Dict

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
    overdue_loaner_days INTEGER NOT NULL DEFAULT 0,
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


def _seed_csv(
    conn: sqlite3.Connection,
    csv_path: Path,
    insert_sql: str,
    row_mapper,
) -> int:
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = [row_mapper(row) for row in reader]
    conn.executemany(insert_sql, rows)
    return len(rows)


def get_table_counts(db_path: Path | str = DEFAULT_DB_PATH) -> Dict[str, int]:
    """Return exact row counts for all 5 tables."""
    tables = [
        "employees",
        "assets",
        "software_catalog",
        "service_tickets",
        "audit_log",
    ]
    counts: Dict[str, int] = {}
    with sqlite3.connect(db_path) as conn:
        for table in tables:
            counts[table] = int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
    return counts


def init_database(
    db_path: Path | str = DEFAULT_DB_PATH,
    csv_dir: Path | str = BASE_DIR,
) -> Path:
    """Idempotently recreate schema and seed synthetic CSV records into SQLite."""
    target = Path(db_path)
    source_dir = Path(csv_dir)
    target.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(target) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.executescript(SCHEMA_SQL)

        _seed_csv(
            conn,
            source_dir / "employees.csv",
            """
            INSERT INTO employees (
                employee_id, full_name, department, role_band,
                manager_id, location, employment_status
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            lambda r: (
                r["employee_id"].strip(),
                r["full_name"].strip(),
                r["department"].strip(),
                r["role_band"].strip(),
                r["manager_id"].strip() or None,
                r["location"].strip(),
                r["employment_status"].strip(),
            ),
        )

        _seed_csv(
            conn,
            source_dir / "assets.csv",
            """
            INSERT INTO assets (
                asset_tag, employee_id, device_model, purchase_date,
                warranty_expiry, warranty_status, replacement_count, overdue_loaner_days
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            lambda r: (
                r["asset_tag"].strip(),
                r["employee_id"].strip(),
                r["device_model"].strip(),
                r["purchase_date"].strip(),
                r["warranty_expiry"].strip(),
                r["warranty_status"].strip(),
                int(r["replacement_count"]),
                int(r["overdue_loaner_days"]),
            ),
        )

        _seed_csv(
            conn,
            source_dir / "software_catalog.csv",
            """
            INSERT INTO software_catalog (
                software_name, annual_cost_usd, available_seats,
                allowed_departments, requires_manager_approval, elevated_allowed_bands
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            lambda r: (
                r["software_name"].strip(),
                float(r["annual_cost_usd"]),
                int(r["available_seats"]),
                r["allowed_departments"].strip(),
                int(r["requires_manager_approval"]),
                r["elevated_allowed_bands"].strip(),
            ),
        )
        conn.commit()

    return target


if __name__ == "__main__":
    db_file = init_database()
    counts = get_table_counts(db_file)
    print(f"Initialized ITAssist SQLite database: {db_file}")
    print("Schema & Row-Count Summary:")
    for table_name, row_count in counts.items():
        print(f"  - {table_name:<18}: {row_count} rows")
