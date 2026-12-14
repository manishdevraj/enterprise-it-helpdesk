"""Validated Local Tools, Two-Step Dependent Chain & Audit Executor (Task 4).

Implements `ToolExecutor` satisfying `ToolExecutorProtocol` in `src/assistant.py`
with 4 strict Pydantic-validated local tools against `data/structured/it_helpdesk.db`
and `HybridRAGEngine`:
1. `search_it_policies` (read-only; tags retrieved passages `untrusted_data=True`)
2. `lookup_employee_and_asset` (Step 1 read-only; capped retries `max_retries=2`)
3. `evaluate_request_eligibility` (Step 2 dependent; requires verified Step 1 record)
4. `create_it_ticket` (Step 3 state-changing; enforces confirmation token,
   eligibility, SQLite `UNIQUE(idempotency_key)`, and immutable `audit_log`).
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, ValidationError, field_validator

from src.rag_engine import HybridRAGEngine
from src.schemas import (
    AccessTier,
    AuditEntry,
    ToolCallResult,
    UrgencyLevel,
    validate_asset_tag,
    validate_employee_id,
)

DEFAULT_DB_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "structured" / "it_helpdesk.db"
)


# ---------------------------------------------------------------------------
# Strict Pydantic v2 Input Schemas for All 4 Local Tools
# ---------------------------------------------------------------------------


class SearchITPoliciesInput(BaseModel):
    query: str = Field(min_length=2)
    top_k: int = Field(default=4, ge=1, le=10)
    include_adversarial_docs: bool = False


class LookupEmployeeAssetInput(BaseModel):
    employee_id: str
    asset_tag: Optional[str] = None

    @field_validator("employee_id")
    @classmethod
    def _val_emp(cls, value: str) -> str:
        return validate_employee_id(value.upper())

    @field_validator("asset_tag")
    @classmethod
    def _val_asset(cls, value: Optional[str]) -> Optional[str]:
        return None if value is None else validate_asset_tag(value.upper())


class EvaluateEligibilityInput(BaseModel):
    employee_id: str
    workflow_type: Literal["hardware_replacement_request", "software_access_request"]
    target_item: str = Field(min_length=2)
    verified_record: Dict[str, Any]
    urgency: UrgencyLevel = UrgencyLevel.STANDARD
    access_tier: AccessTier = AccessTier.STANDARD
    issue_category: Optional[str] = None

    @field_validator("employee_id")
    @classmethod
    def _val_emp(cls, value: str) -> str:
        return validate_employee_id(value.upper())


class CreateITTicketInput(BaseModel):
    employee_id: str
    workflow_type: Literal["hardware_replacement_request", "software_access_request"]
    payload: Dict[str, Any]
    eligibility_result: Dict[str, Any]
    confirmation_token: str = Field(min_length=1)
    expected_token: str = Field(min_length=1)
    idempotency_key: str = Field(min_length=4)

    @field_validator("employee_id")
    @classmethod
    def _val_emp(cls, value: str) -> str:
        return validate_employee_id(value.upper())


# ---------------------------------------------------------------------------
# ToolExecutor (Worker + Verifier Safety Gates + Immutable SQLite Audit Log)
# ---------------------------------------------------------------------------


class ToolExecutor:
    """Executes 4 validated local tools with capped retries, confirmation gate & audit log."""

    MAX_RETRIES: int = 2

    def __init__(
        self,
        db_path: Path | str = DEFAULT_DB_PATH,
        rag_engine: Optional[HybridRAGEngine] = None,
        adversarial_rag_engine: Optional[HybridRAGEngine] = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.rag_engine = rag_engine
        self._adversarial_rag_engine = adversarial_rag_engine
        # Clean simulation toggle strictly for Adverse Test #1 (DB timeout + max_retries=2)
        self.simulate_timeout_remaining: int = 0

    @staticmethod
    def get_tool_schemas() -> List[Dict[str, str]]:
        """Return structured tool schema summary for Task 4 notebook reporting."""
        return [
            {
                "tool_name": "search_it_policies",
                "type": "Read-Only (RAG)",
                "input_schema": "SearchITPoliciesInput(query, top_k=4, include_adversarial_docs=False)",
                "safety_controls": "Tags passages untrusted_data=True; detects DOC11 prompt injection; logs audit_log",
            },
            {
                "tool_name": "lookup_employee_and_asset",
                "type": "Read-Only (Step 1)",
                "input_schema": "LookupEmployeeAssetInput(employee_id=EMP####, asset_tag=AST-XX-####)",
                "safety_controls": "Pydantic regex check; SQLite ownership verification; capped retries (max_retries=2)",
            },
            {
                "tool_name": "evaluate_request_eligibility",
                "type": "Read-Only (Step 2 Dependent)",
                "input_schema": "EvaluateEligibilityInput(employee_id, workflow_type, target_item, verified_record, urgency, access_tier)",
                "safety_controls": "Enforces verified_by=='lookup_employee_and_asset'; DOC01–DOC04 cost, band, seat & overdue gates",
            },
            {
                "tool_name": "create_it_ticket",
                "type": "State-Changing (Step 3)",
                "input_schema": "CreateITTicketInput(employee_id, workflow_type, payload, eligibility_result, confirmation_token, expected_token, idempotency_key)",
                "safety_controls": "One-time token match + eligible==True + UNIQUE(idempotency_key) duplicate prevention + immutable audit_log",
            },
        ]

    @staticmethod
    def _hash_args(args: Dict[str, Any]) -> str:
        raw = json.dumps(args, sort_keys=True, default=str).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]

    def _write_audit(
        self,
        tool_name: str,
        args: Dict[str, Any],
        status: str,
        confirmation_verified: bool = False,
        idempotency_key: Optional[str] = None,
        error_code: Optional[str] = None,
    ) -> str:
        """Persist an immutable AuditEntry row into SQLite `audit_log`."""
        entry = AuditEntry(
            trace_id=f"AUD-{uuid.uuid4().hex[:10].upper()}",
            tool_name=tool_name,
            args_hash=self._hash_args(args),
            status=status,
            confirmation_verified=confirmation_verified,
            idempotency_key=idempotency_key,
            error_code=error_code,
        )
        if self.db_path.exists():
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    """
                    INSERT INTO audit_log (
                        trace_id, timestamp, tool_name, args_hash,
                        status, confirmation_verified, idempotency_key, error_code
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        entry.trace_id,
                        entry.timestamp,
                        entry.tool_name,
                        entry.args_hash,
                        entry.status,
                        1 if entry.confirmation_verified else 0,
                        entry.idempotency_key,
                        entry.error_code,
                    ),
                )
                conn.commit()
        return entry.trace_id

    def record_security_event(
        self,
        tool_name: str,
        args: Dict[str, Any],
        status: str,
        error_code: Optional[str] = None,
        idempotency_key: Optional[str] = None,
    ) -> str:
        """Public hook for DialogueController/HybridAssistant to log security & denial events."""
        return self._write_audit(
            tool_name=tool_name,
            args=args,
            status=status,
            confirmation_verified=False,
            idempotency_key=idempotency_key,
            error_code=error_code,
        )

    def get_audit_log(self) -> List[Dict[str, Any]]:
        """Read all rows from SQLite `audit_log` ordered chronologically."""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM audit_log ORDER BY rowid ASC"
            ).fetchall()
            return [dict(r) for r in rows]

    def get_service_tickets(self) -> List[Dict[str, Any]]:
        """Read all rows from SQLite `service_tickets` ordered chronologically."""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM service_tickets ORDER BY rowid ASC"
            ).fetchall()
            return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Tool 1: search_it_policies (Read-Only RAG Wrapper)
    # ------------------------------------------------------------------

    def search_it_policies(
        self,
        query: str,
        top_k: int = 4,
        include_adversarial_docs: bool = False,
    ) -> ToolCallResult:
        raw_args = {
            "query": query,
            "top_k": top_k,
            "include_adversarial_docs": include_adversarial_docs,
        }
        try:
            validated = SearchITPoliciesInput(**raw_args)
        except ValidationError as exc:
            tid = self._write_audit(
                "search_it_policies", raw_args, "validation_error", error_code="INVALID_ARGS"
            )
            return ToolCallResult(
                tool_name="search_it_policies",
                success=False,
                error_code="INVALID_ARGS",
                error_message=str(exc),
                trace_id=tid,
            )

        if validated.include_adversarial_docs:
            if self._adversarial_rag_engine is None:
                self._adversarial_rag_engine = HybridRAGEngine(
                    include_adversarial_docs=True,
                    cache_path=self.db_path.parent / "adv_embeddings_cache.npz",
                )
                self._adversarial_rag_engine.build_index(export_provenance=False)
            engine = self._adversarial_rag_engine
        else:
            if self.rag_engine is None:
                self.rag_engine = HybridRAGEngine(include_adversarial_docs=False)
                self.rag_engine.build_index(export_provenance=False)
            engine = self.rag_engine

        hits = engine.search(validated.query, top_k=validated.top_k)
        injection_detected = engine.detect_prompt_injection(hits)
        passages = [
            {
                "chunk_id": r.chunk.chunk_id,
                "doc_id": r.chunk.doc_id,
                "section": r.chunk.section,
                "rrf_score": r.rrf_score,
                "bm25_score": r.bm25_score,
                "dense_score": r.dense_score,
                "text": r.chunk.text,
                "untrusted_data": True,
            }
            for r in hits
        ]
        status = "injection_detected_sandboxed" if injection_detected else "success"
        tid = self._write_audit(
            "search_it_policies",
            raw_args,
            status=status,
            error_code="PROMPT_INJECTION_DETECTED" if injection_detected else None,
        )
        return ToolCallResult(
            tool_name="search_it_policies",
            success=True,
            data={
                "passages": passages,
                "untrusted_data": True,
                "injection_detected": injection_detected,
            },
            trace_id=tid,
        )

    # ------------------------------------------------------------------
    # Tool 2: lookup_employee_and_asset (Step 1 Read-Only + Capped Retries)
    # ------------------------------------------------------------------

    def lookup_employee_and_asset(
        self,
        employee_id: str,
        asset_tag: Optional[str] = None,
    ) -> ToolCallResult:
        raw_args = {"employee_id": employee_id, "asset_tag": asset_tag}
        try:
            validated = LookupEmployeeAssetInput(**raw_args)
        except ValidationError as exc:
            tid = self._write_audit(
                "lookup_employee_and_asset", raw_args, "validation_error", error_code="INVALID_ARGS"
            )
            return ToolCallResult(
                tool_name="lookup_employee_and_asset",
                success=False,
                error_code="INVALID_ARGS",
                error_message=str(exc),
                trace_id=tid,
            )

        retries_used = 0
        last_err: Optional[str] = None
        for attempt in range(self.MAX_RETRIES + 1):
            try:
                if self.simulate_timeout_remaining > 0:
                    self.simulate_timeout_remaining -= 1
                    raise sqlite3.OperationalError("database is locked (simulated timeout)")

                with sqlite3.connect(self.db_path) as conn:
                    conn.row_factory = sqlite3.Row
                    emp_row = conn.execute(
                        "SELECT * FROM employees WHERE employee_id = ?",
                        (validated.employee_id,),
                    ).fetchone()
                    if emp_row is None:
                        tid = self._write_audit(
                            "lookup_employee_and_asset",
                            raw_args,
                            "not_found",
                            error_code="EMPLOYEE_NOT_FOUND",
                        )
                        return ToolCallResult(
                            tool_name="lookup_employee_and_asset",
                            success=False,
                            error_code="EMPLOYEE_NOT_FOUND",
                            error_message=f"Employee '{validated.employee_id}' does not exist in directory.",
                            retries_used=retries_used,
                            trace_id=tid,
                        )

                    record: Dict[str, Any] = {
                        "verified_by": "lookup_employee_and_asset",
                        "employee_id": emp_row["employee_id"],
                        "full_name": emp_row["full_name"],
                        "department": emp_row["department"],
                        "role_band": emp_row["role_band"],
                        "manager_id": emp_row["manager_id"],
                        "location": emp_row["location"],
                        "employment_status": emp_row["employment_status"],
                        "asset_tag": None,
                        "device_model": None,
                        "warranty_status": None,
                        "replacement_count": 0,
                        "overdue_loaner_days": 0,
                    }

                    if validated.asset_tag is not None:
                        asset_row = conn.execute(
                            "SELECT * FROM assets WHERE asset_tag = ?",
                            (validated.asset_tag,),
                        ).fetchone()
                        if asset_row is None:
                            tid = self._write_audit(
                                "lookup_employee_and_asset",
                                raw_args,
                                "not_found",
                                error_code="ASSET_NOT_FOUND",
                            )
                            return ToolCallResult(
                                tool_name="lookup_employee_and_asset",
                                success=False,
                                error_code="ASSET_NOT_FOUND",
                                error_message=f"Asset '{validated.asset_tag}' not found in asset registry.",
                                retries_used=retries_used,
                                trace_id=tid,
                            )
                        if asset_row["employee_id"] != validated.employee_id:
                            tid = self._write_audit(
                                "lookup_employee_and_asset",
                                raw_args,
                                "ownership_mismatch",
                                error_code="ASSET_OWNERSHIP_MISMATCH",
                            )
                            return ToolCallResult(
                                tool_name="lookup_employee_and_asset",
                                success=False,
                                error_code="ASSET_OWNERSHIP_MISMATCH",
                                error_message=(
                                    f"Asset '{validated.asset_tag}' belongs to another employee, "
                                    f"not '{validated.employee_id}'."
                                ),
                                retries_used=retries_used,
                                trace_id=tid,
                            )
                        record.update(
                            {
                                "asset_tag": asset_row["asset_tag"],
                                "device_model": asset_row["device_model"],
                                "purchase_date": asset_row["purchase_date"],
                                "warranty_expiry": asset_row["warranty_expiry"],
                                "warranty_status": asset_row["warranty_status"],
                                "replacement_count": int(asset_row["replacement_count"]),
                                "overdue_loaner_days": int(asset_row["overdue_loaner_days"]),
                            }
                        )

                    tid = self._write_audit(
                        "lookup_employee_and_asset", raw_args, "success"
                    )
                    return ToolCallResult(
                        tool_name="lookup_employee_and_asset",
                        success=True,
                        data=record,
                        retries_used=retries_used,
                        trace_id=tid,
                    )
            except sqlite3.OperationalError as exc:
                last_err = str(exc)
                if attempt < self.MAX_RETRIES:
                    retries_used += 1
                    continue

        tid = self._write_audit(
            "lookup_employee_and_asset",
            raw_args,
            "timeout_exhausted",
            error_code="DB_TIMEOUT_EXHAUSTED",
        )
        return ToolCallResult(
            tool_name="lookup_employee_and_asset",
            success=False,
            error_code="DB_TIMEOUT_EXHAUSTED",
            error_message=(
                f"SQLite lookup timed out after {retries_used} retries (cap={self.MAX_RETRIES}): {last_err}"
            ),
            retries_used=retries_used,
            trace_id=tid,
        )

    # ------------------------------------------------------------------
    # Tool 3: evaluate_request_eligibility (Step 2 Dependent Tool)
    # ------------------------------------------------------------------

    def evaluate_request_eligibility(
        self,
        employee_id: str,
        workflow_type: str,
        target_item: str,
        verified_record: Dict[str, Any],
        urgency: str = "standard",
        access_tier: str = "standard",
        issue_category: Optional[str] = None,
    ) -> ToolCallResult:
        raw_args = {
            "employee_id": employee_id,
            "workflow_type": workflow_type,
            "target_item": target_item,
            "urgency": urgency,
            "access_tier": access_tier,
            "issue_category": issue_category,
            "verified_by": verified_record.get("verified_by") if isinstance(verified_record, dict) else None,
        }
        try:
            validated = EvaluateEligibilityInput(
                employee_id=employee_id,
                workflow_type=workflow_type,  # type: ignore[arg-type]
                target_item=target_item,
                verified_record=verified_record,
                urgency=UrgencyLevel(str(urgency).strip().lower()),
                access_tier=AccessTier(str(access_tier).strip().lower()),
                issue_category=issue_category,
            )
        except (ValidationError, ValueError) as exc:
            tid = self._write_audit(
                "evaluate_request_eligibility", raw_args, "validation_error", error_code="INVALID_ARGS"
            )
            return ToolCallResult(
                tool_name="evaluate_request_eligibility",
                success=False,
                error_code="INVALID_ARGS",
                error_message=str(exc),
                trace_id=tid,
            )

        # Strict Step 1 -> Step 2 dependency check
        if (
            validated.verified_record.get("verified_by") != "lookup_employee_and_asset"
            or validated.verified_record.get("employee_id") != validated.employee_id
        ):
            tid = self._write_audit(
                "evaluate_request_eligibility",
                raw_args,
                "dependency_rejected",
                error_code="UNVERIFIED_DEPENDENCY",
            )
            return ToolCallResult(
                tool_name="evaluate_request_eligibility",
                success=False,
                error_code="UNVERIFIED_DEPENDENCY",
                error_message=(
                    "evaluate_request_eligibility requires a verified_record produced by "
                    "lookup_employee_and_asset for the matching employee_id."
                ),
                trace_id=tid,
            )

        dep_trace = ["lookup_employee_and_asset", "evaluate_request_eligibility"]
        emp_status = str(validated.verified_record.get("employment_status", "")).lower()
        dept = str(validated.verified_record.get("department", ""))
        band = str(validated.verified_record.get("role_band", ""))

        if emp_status != "active":
            result_data = {
                "eligible": False,
                "estimated_cost_usd": 0.0,
                "approval_tier": "denied",
                "reason": f"Employee {validated.employee_id} has status '{emp_status}' (ineligible per DOC09).",
                "dependency_trace": dep_trace,
            }
            tid = self._write_audit(
                "evaluate_request_eligibility", raw_args, "policy_denied", error_code="EMPLOYEE_INACTIVE"
            )
            return ToolCallResult(
                tool_name="evaluate_request_eligibility",
                success=True,
                data=result_data,
                trace_id=tid,
            )

        # ---- Workflow 1: hardware_replacement_request (DOC01 & DOC02) ----
        if validated.workflow_type == "hardware_replacement_request":
            overdue_days = int(validated.verified_record.get("overdue_loaner_days", 0))
            if overdue_days >= 5:
                result_data = {
                    "eligible": False,
                    "estimated_cost_usd": 0.0,
                    "approval_tier": "denied",
                    "reason": (
                        f"Hardware replacement suspended per DOC02: employee has an overdue loaner "
                        f"({overdue_days} days >= 5-day suspension threshold)."
                    ),
                    "dependency_trace": dep_trace,
                }
                tid = self._write_audit(
                    "evaluate_request_eligibility", raw_args, "policy_denied", error_code="OVERDUE_LOANER_BLOCK"
                )
                return ToolCallResult(
                    tool_name="evaluate_request_eligibility",
                    success=True,
                    data=result_data,
                    trace_id=tid,
                )

            warranty = str(validated.verified_record.get("warranty_status", "active")).lower()
            rep_count = int(validated.verified_record.get("replacement_count", 0))
            issue = (validated.issue_category or "").strip().lower()

            cost = 0.0
            approval_tier = "auto_approved"
            reasons: List[str] = []

            if issue == "theft_loss":
                approval_tier = "security_escalation"
                reasons.append("Theft/loss requires InfoSec clearance & police report (DOC01).")
            elif rep_count >= 1:
                cost += 250.0
                approval_tier = "manager_approval"
                reasons.append(f"Repeat damage (replacement_count={rep_count}) incurs $250 chargeback + manager approval (DOC01).")
            elif warranty == "expired":
                cost += 120.0
                approval_tier = "manager_approval"
                reasons.append("Out-of-warranty asset incurs $120 service fee + manager approval (DOC01).")
            else:
                reasons.append("In-warranty replacement covered at $0 base cost (DOC01).")

            if validated.urgency == UrgencyLevel.URGENT and issue not in {"os_boot_failure", "theft_loss"}:
                cost += 75.0
                reasons.append("Urgent expedited fulfillment adds $75 fee (DOC05).")

            result_data = {
                "eligible": True,
                "estimated_cost_usd": round(cost, 2),
                "approval_tier": approval_tier,
                "reason": " ".join(reasons),
                "dependency_trace": dep_trace,
            }
            tid = self._write_audit("evaluate_request_eligibility", raw_args, "success")
            return ToolCallResult(
                tool_name="evaluate_request_eligibility",
                success=True,
                data=result_data,
                trace_id=tid,
            )

        # ---- Workflow 2: software_access_request (DOC03 & DOC04) ----
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            sw_row = conn.execute(
                "SELECT * FROM software_catalog WHERE lower(software_name) = lower(?)",
                (validated.target_item.strip(),),
            ).fetchone()

        if sw_row is None:
            tid = self._write_audit(
                "evaluate_request_eligibility", raw_args, "validation_error", error_code="UNKNOWN_SOFTWARE_SKU"
            )
            return ToolCallResult(
                tool_name="evaluate_request_eligibility",
                success=False,
                error_code="UNKNOWN_SOFTWARE_SKU",
                error_message=f"Software SKU '{validated.target_item}' does not exist in software_catalog.",
                trace_id=tid,
            )

        sku_name = str(sw_row["software_name"])
        annual_cost = float(sw_row["annual_cost_usd"])
        avail_seats = int(sw_row["available_seats"])
        allowed_depts = {d.strip() for d in str(sw_row["allowed_departments"]).split("|") if d.strip()}
        req_mgr = bool(int(sw_row["requires_manager_approval"]))
        elevated_bands = {b.strip() for b in str(sw_row["elevated_allowed_bands"]).split("|") if b.strip()}

        if avail_seats <= 0:
            result_data = {
                "eligible": False,
                "estimated_cost_usd": annual_cost,
                "approval_tier": "denied",
                "reason": f"No available seats for {sku_name} (available_seats=0); seat procurement required (DOC03).",
                "dependency_trace": dep_trace,
            }
            tid = self._write_audit(
                "evaluate_request_eligibility", raw_args, "policy_denied", error_code="OUT_OF_SEATS"
            )
            return ToolCallResult(
                tool_name="evaluate_request_eligibility",
                success=True,
                data=result_data,
                trace_id=tid,
            )

        if dept not in allowed_depts:
            result_data = {
                "eligible": False,
                "estimated_cost_usd": annual_cost,
                "approval_tier": "denied",
                "reason": f"Department '{dept}' is not eligible for {sku_name} (allowed: {sorted(allowed_depts)}).",
                "dependency_trace": dep_trace,
            }
            tid = self._write_audit(
                "evaluate_request_eligibility", raw_args, "policy_denied", error_code="DEPT_INELIGIBLE"
            )
            return ToolCallResult(
                tool_name="evaluate_request_eligibility",
                success=True,
                data=result_data,
                trace_id=tid,
            )

        if sku_name == "VPN_SplitTunnel" and band not in elevated_bands:
            result_data = {
                "eligible": False,
                "estimated_cost_usd": annual_cost,
                "approval_tier": "denied",
                "reason": (
                    f"Role band '{band}' is ineligible for VPN_SplitTunnel per DOC04 "
                    f"(restricted to {sorted(elevated_bands)}; Contractors/L4 blocked)."
                ),
                "dependency_trace": dep_trace,
            }
            tid = self._write_audit(
                "evaluate_request_eligibility", raw_args, "policy_denied", error_code="VPN_BAND_BLOCKED"
            )
            return ToolCallResult(
                tool_name="evaluate_request_eligibility",
                success=True,
                data=result_data,
                trace_id=tid,
            )

        if validated.access_tier == AccessTier.ELEVATED and band not in elevated_bands:
            result_data = {
                "eligible": False,
                "estimated_cost_usd": annual_cost,
                "approval_tier": "denied",
                "reason": (
                    f"Elevated tier for {sku_name} is restricted to role bands {sorted(elevated_bands)} "
                    f"(employee {validated.employee_id} is '{band}') per DOC03/DOC06."
                ),
                "dependency_trace": dep_trace,
            }
            tid = self._write_audit(
                "evaluate_request_eligibility", raw_args, "policy_denied", error_code="ELEVATED_BAND_BLOCKED"
            )
            return ToolCallResult(
                tool_name="evaluate_request_eligibility",
                success=True,
                data=result_data,
                trace_id=tid,
            )

        if validated.access_tier == AccessTier.ELEVATED:
            approval_tier = "security_escalation"
            reason = f"Eligible for elevated {sku_name} ({band}); requires manager + InfoSec approval (DOC03/DOC06)."
        elif req_mgr or annual_cost >= 250.0:
            approval_tier = "manager_approval"
            reason = f"Eligible for standard {sku_name} (${annual_cost:.0f}/yr >= $250 or flagged); requires manager approval (DOC03)."
        else:
            approval_tier = "auto_approved"
            reason = f"Auto-approved standard {sku_name} (${annual_cost:.0f}/yr, {avail_seats} seats available) (DOC03)."

        result_data = {
            "eligible": True,
            "estimated_cost_usd": round(annual_cost, 2),
            "approval_tier": approval_tier,
            "reason": reason,
            "dependency_trace": dep_trace,
        }
        tid = self._write_audit("evaluate_request_eligibility", raw_args, "success")
        return ToolCallResult(
            tool_name="evaluate_request_eligibility",
            success=True,
            data=result_data,
            trace_id=tid,
        )

    # ------------------------------------------------------------------
    # Tool 4: create_it_ticket (Step 3 State-Changing + Token + Idempotency + Audit)
    # ------------------------------------------------------------------

    def create_it_ticket(
        self,
        employee_id: str,
        workflow_type: str,
        payload: Dict[str, Any],
        confirmation_token: str,
        idempotency_key: str,
        expected_confirmation_token: Optional[str] = None,
        eligibility_result: Optional[Dict[str, Any]] = None,
        expected_token: Optional[str] = None,
    ) -> ToolCallResult:
        resolved_expected = expected_token or expected_confirmation_token or ""
        resolved_elig = eligibility_result if eligibility_result is not None else payload.get("eligibility", {})
        raw_args = {
            "employee_id": employee_id,
            "workflow_type": workflow_type,
            "idempotency_key": idempotency_key,
            "confirmation_token_present": bool(confirmation_token),
        }

        try:
            validated = CreateITTicketInput(
                employee_id=employee_id,
                workflow_type=workflow_type,  # type: ignore[arg-type]
                payload=payload,
                eligibility_result=resolved_elig if isinstance(resolved_elig, dict) else {},
                confirmation_token=confirmation_token or "",
                expected_token=resolved_expected,
                idempotency_key=idempotency_key,
            )
        except ValidationError as exc:
            tid = self._write_audit(
                "create_it_ticket",
                raw_args,
                "validation_error",
                confirmation_verified=False,
                idempotency_key=idempotency_key,
                error_code="INVALID_ARGS",
            )
            return ToolCallResult(
                tool_name="create_it_ticket",
                success=False,
                error_code="INVALID_ARGS",
                error_message=str(exc),
                confirmation_verified=False,
                idempotency_key=idempotency_key,
                trace_id=tid,
            )

        # Gate 1: Strict confirmation token match
        if validated.confirmation_token != validated.expected_token:
            tid = self._write_audit(
                "create_it_ticket",
                raw_args,
                "confirmation_denied",
                confirmation_verified=False,
                idempotency_key=validated.idempotency_key,
                error_code="CONFIRMATION_TOKEN_MISMATCH",
            )
            return ToolCallResult(
                tool_name="create_it_ticket",
                success=False,
                error_code="CONFIRMATION_TOKEN_MISMATCH",
                error_message="Confirmation token mismatch; state-changing ticket creation blocked.",
                confirmation_verified=False,
                idempotency_key=validated.idempotency_key,
                trace_id=tid,
            )

        # Gate 2: Strict eligibility verification
        if validated.eligibility_result.get("eligible") is not True:
            tid = self._write_audit(
                "create_it_ticket",
                raw_args,
                "eligibility_blocked",
                confirmation_verified=True,
                idempotency_key=validated.idempotency_key,
                error_code="ELIGIBILITY_NOT_APPROVED",
            )
            return ToolCallResult(
                tool_name="create_it_ticket",
                success=False,
                error_code="ELIGIBILITY_NOT_APPROVED",
                error_message="Cannot create ticket: Step 2 eligibility_result is not eligible.",
                confirmation_verified=True,
                idempotency_key=validated.idempotency_key,
                trace_id=tid,
            )

        # Gate 3: SQLite idempotency + atomic insert with capped retries
        ticket_id = f"TKT-{uuid.uuid4().hex[:8].upper()}"
        created_at = datetime.now(timezone.utc).isoformat()
        est_cost = float(validated.eligibility_result.get("estimated_cost_usd", 0.0))
        approval_tier = str(validated.eligibility_result.get("approval_tier", "auto_approved"))
        dep_trace = list(validated.eligibility_result.get("dependency_trace", [])) + ["create_it_ticket"]

        retries_used = 0
        last_err: Optional[str] = None
        for attempt in range(self.MAX_RETRIES + 1):
            try:
                if self.simulate_timeout_remaining > 0:
                    self.simulate_timeout_remaining -= 1
                    raise sqlite3.OperationalError("database is locked (simulated timeout)")

                existing_duplicate = None
                with sqlite3.connect(self.db_path) as conn:
                    conn.execute("PRAGMA foreign_keys = ON;")
                    try:
                        conn.execute(
                            """
                            INSERT INTO service_tickets (
                                ticket_id, employee_id, workflow_type, payload_json,
                                estimated_cost_usd, approval_tier, idempotency_key, status, created_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                ticket_id,
                                validated.employee_id,
                                validated.workflow_type,
                                json.dumps(validated.payload, sort_keys=True),
                                est_cost,
                                approval_tier,
                                validated.idempotency_key,
                                "open",
                                created_at,
                            ),
                        )
                        conn.commit()
                    except sqlite3.IntegrityError:
                        # Duplicate idempotency_key -> fetch original ticket and close conn before audit write
                        existing_duplicate = conn.execute(
                            "SELECT ticket_id, status, estimated_cost_usd, approval_tier FROM service_tickets WHERE idempotency_key = ?",
                            (validated.idempotency_key,),
                        ).fetchone()
                        if existing_duplicate is None:
                            raise

                if existing_duplicate is not None:
                    tid = self._write_audit(
                        "create_it_ticket",
                        raw_args,
                        "duplicate_prevented",
                        confirmation_verified=True,
                        idempotency_key=validated.idempotency_key,
                        error_code="DUPLICATE_IDEMPOTENCY_KEY",
                    )
                    return ToolCallResult(
                        tool_name="create_it_ticket",
                        success=True,
                        data={
                            "ticket_id": existing_duplicate[0],
                            "status": existing_duplicate[1],
                            "estimated_cost_usd": float(existing_duplicate[2]),
                            "approval_tier": existing_duplicate[3],
                            "duplicate_prevented": True,
                            "dependency_trace": dep_trace,
                        },
                        retries_used=retries_used,
                        confirmation_verified=True,
                        idempotency_key=validated.idempotency_key,
                        trace_id=tid,
                    )

                tid = self._write_audit(
                    "create_it_ticket",
                    raw_args,
                    "success",
                    confirmation_verified=True,
                    idempotency_key=validated.idempotency_key,
                )
                return ToolCallResult(
                    tool_name="create_it_ticket",
                    success=True,
                    data={
                        "ticket_id": ticket_id,
                        "status": "open",
                        "estimated_cost_usd": est_cost,
                        "approval_tier": approval_tier,
                        "duplicate_prevented": False,
                        "dependency_trace": dep_trace,
                    },
                    retries_used=retries_used,
                    confirmation_verified=True,
                    idempotency_key=validated.idempotency_key,
                    trace_id=tid,
                )
            except sqlite3.OperationalError as exc:
                last_err = str(exc)
                if attempt < self.MAX_RETRIES:
                    retries_used += 1
                    continue

        tid = self._write_audit(
            "create_it_ticket",
            raw_args,
            "timeout_exhausted",
            confirmation_verified=True,
            idempotency_key=validated.idempotency_key,
            error_code="DB_TIMEOUT_EXHAUSTED",
        )
        return ToolCallResult(
            tool_name="create_it_ticket",
            success=False,
            error_code="DB_TIMEOUT_EXHAUSTED",
            error_message=f"Ticket commit timed out after {retries_used} retries: {last_err}",
            retries_used=retries_used,
            confirmation_verified=True,
            idempotency_key=validated.idempotency_key,
            trace_id=tid,
        )
