"""
Immutable SHA-256 Hash-Chained Audit Ledger (SQLite)
Records every diagnostic run & HITL authorization decision for enterprise
compliance, warranty verification, and tamper detection.
"""

import hashlib
import json
import os
import sqlite3
import threading
from datetime import datetime, timezone
from typing import Any, Dict, List
from contextlib import contextmanager


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_AUDIT_DB_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "audit_logs.db")

_AUDIT_LOCK = threading.Lock()

def _get_conn(db_path: str = DEFAULT_AUDIT_DB_PATH) -> sqlite3.Connection:
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS audit_records (
            audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            thread_id TEXT NOT NULL,
            event_type TEXT NOT NULL,
            technician_id TEXT NOT NULL,
            vehicle_info TEXT NOT NULL,
            dtc_code TEXT NOT NULL,
            deployment_mode TEXT NOT NULL,
            model_name TEXT NOT NULL,
            critic_score INTEGER NOT NULL,
            hitl_status TEXT NOT NULL,
            part_ordered TEXT NOT NULL,
            pii_redacted_types TEXT NOT NULL,
            estimated_cost_usd REAL NOT NULL,
            total_latency_ms REAL NOT NULL,
            plan_sha256 TEXT NOT NULL,
            prev_hash TEXT NOT NULL,
            record_hash TEXT NOT NULL,
            node_trace_json TEXT NOT NULL DEFAULT '[]',
            feedback_rating INTEGER,
            feedback_comment TEXT
        )
        """
    )
    # Safe schema migration if audit_logs.db existed before node_trace_json was added
    cols = {r[1] for r in conn.execute("PRAGMA table_info(audit_records)").fetchall()}
    if "node_trace_json" not in cols:
        conn.execute("ALTER TABLE audit_records ADD COLUMN node_trace_json TEXT NOT NULL DEFAULT '[]'")
    conn.commit()
    return conn

@contextmanager
def _open_audit_db(db_path: str = DEFAULT_AUDIT_DB_PATH):
    """Ensures deterministic commit AND close() on exit (prevents Windows file locks)."""
    conn = _get_conn(db_path)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()

def _compute_record_hash(payload: Dict[str, Any], prev_hash: str) -> str:
    """Computes deterministic SHA-256 hash linking previous record to current immutable payload."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(f"{prev_hash}|{canonical}".encode("utf-8")).hexdigest()

def record_audit_entry(
    state: Dict[str, Any],
    thread_id: str,
    deployment_mode: str,
    event_type: str = "DIAGNOSIS_COMPLETE",
    db_path: str = DEFAULT_AUDIT_DB_PATH,
) -> Dict[str, Any]:
    """
    Appends a new cryptographically chained audit record to SQLite.
    """

    plan_text = state.get("verified_plan") or state.get("preliminary_plan") or ""
    plan_sha256 = hashlib.sha256(plan_text.encode("utf-8")).hexdigest()

    node_trace = state.get("node_audit_trace") or []
    node_trace_json = json.dumps(node_trace)
    node_trace_sha256 = hashlib.sha256(node_trace_json.encode("utf-8")).hexdigest()

    token_usage = state.get("token_usage") or {}
    order = state.get("order_confirmation") or {}
    pending = state.get("pending_part_order") or {}

    part_ordered = (
        order.get("part_number")
        or pending.get("part_number")
        or "NONE"
    )

    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "thread_id": thread_id,
        "event_type": event_type,
        "technician_id": str(state.get("technician_id") or "tech_mike"),
        "vehicle_info": str(state.get("vehicle_info") or "Unknown"),
        "dtc_code": str(state.get("dtc_code") or "N/A"),
        "deployment_mode": deployment_mode,
        "model_name": str(token_usage.get("model_name") or "unknown"),
        "critic_score": int(state.get("critic_score") or 0),
        "hitl_status": str(state.get("hitl_status") or "NOT_REQUIRED"),
        "part_ordered": str(part_ordered),
        "pii_redacted_types": json.dumps(state.get("pii_redacted_types") or []),
        "estimated_cost_usd": round(float(token_usage.get("estimated_cost_usd") or 0.0), 6),
        "total_latency_ms": round(float(state.get("total_latency_ms") or 0.0), 2),
        "plan_sha256": plan_sha256,
        "node_trace_sha256": node_trace_sha256
    }

    with _AUDIT_LOCK:
        with _open_audit_db(db_path) as conn:
            last = conn.execute(
                "SELECT record_hash FROM audit_records ORDER BY audit_id DESC LIMIT 1"
            ).fetchone()
            prev_hash = last["record_hash"] if last else "GENESIS"
            record_hash = _compute_record_hash(payload, prev_hash)

            cursor = conn.execute(
                """
                INSERT INTO audit_records (
                    created_at, thread_id, event_type, technician_id, vehicle_info,
                    dtc_code, deployment_mode, model_name, critic_score, hitl_status,
                    part_ordered, pii_redacted_types, estimated_cost_usd, total_latency_ms,
                    plan_sha256, node_trace_json, prev_hash, record_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    payload["created_at"],
                    payload["thread_id"],
                    payload["event_type"],
                    payload["technician_id"],
                    payload["vehicle_info"],
                    payload["dtc_code"],
                    payload["deployment_mode"],
                    payload["model_name"],
                    payload["critic_score"],
                    payload["hitl_status"],
                    payload["part_ordered"],
                    payload["pii_redacted_types"],
                    payload["estimated_cost_usd"],
                    payload["total_latency_ms"],
                    payload["plan_sha256"],
                    node_trace_json,
                    prev_hash,
                    record_hash,
                ),
            )
            conn.commit()
            return {
                "audit_id": cursor.lastrowid,
                "record_hash": record_hash,
                "prev_hash": prev_hash,
                **payload,
            }


def verify_audit_chain(db_path: str = DEFAULT_AUDIT_DB_PATH) -> Dict[str, Any]:
    """
    Re-computes every SHA-256 link in the audit table to verify zero tampering.
    """
    with _open_audit_db(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM audit_records ORDER BY audit_id ASC"
        ).fetchall()

    expected_prev = "GENESIS"
    tampered_ids: List[int] = []

    for r in rows:
        node_trace_sha256 = hashlib.sha256((r["node_trace_json"] or "[]").encode("utf-8")).hexdigest()

        payload = {
            "created_at": r["created_at"],
            "thread_id": r["thread_id"],
            "event_type": r["event_type"],
            "technician_id": r["technician_id"],
            "vehicle_info": r["vehicle_info"],
            "dtc_code": r["dtc_code"],
            "deployment_mode": r["deployment_mode"],
            "model_name": r["model_name"],
            "critic_score": int(r["critic_score"]),
            "hitl_status": r["hitl_status"],
            "part_ordered": r["part_ordered"],
            "pii_redacted_types": r["pii_redacted_types"],
            "estimated_cost_usd": round(float(r["estimated_cost_usd"]), 6),
            "total_latency_ms": round(float(r["total_latency_ms"]), 2),
            "plan_sha256": r["plan_sha256"],
            "node_trace_sha256": node_trace_sha256,
        }
        recomputed = _compute_record_hash(payload, expected_prev)
        if r["prev_hash"] != expected_prev or r["record_hash"] != recomputed:
            tampered_ids.append(r["audit_id"])
        expected_prev = r["record_hash"]

    return {
        "chain_valid": len(tampered_ids) == 0,
        "total_records": len(rows),
        "tampered_ids": tampered_ids,
    }

def list_audit_records(limit: int = 25, db_path: str = DEFAULT_AUDIT_DB_PATH) -> List[Dict[str, Any]]:
    """Returns newest audit records for governance dashboards."""
    with _open_audit_db(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM audit_records ORDER BY audit_id DESC LIMIT ?",
            (limit,),
        ).fetchall()

    results = []
    for r in rows:
        d = dict(r)
        try:
            d["node_trace"] = json.loads(d.get("node_trace_json") or "[]")
        except json.JSONDecodeError:
            d["node_trace"] = []
        results.append(d)
    return results

def record_feedback(
    thread_id: str,
    rating: int,
    comment: str = "",
    db_path: str = DEFAULT_AUDIT_DB_PATH,
) -> Dict[str, Any]:
    """
    Attaches technician feedback (1=Thumbs Up, 0=Thumbs Down) to the latest audit
    record for thread_id without altering the immutable SHA-256 diagnostic hash.
    Optionally logs feedback to LangSmith when tracing is enabled.
    """
    clean_rating = 1 if int(rating) > 0 else 0
    clean_comment = (comment or "").strip()

    with _AUDIT_LOCK:
        with _open_audit_db(db_path) as conn:
            row = conn.execute(
                "SELECT audit_id FROM audit_records WHERE thread_id = ? ORDER BY audit_id DESC LIMIT 1",
                (thread_id,),
            ).fetchone()
            if row:
                conn.execute(
                    "UPDATE audit_records SET feedback_rating = ?, feedback_comment = ? WHERE audit_id = ?",
                    (clean_rating, clean_comment, row["audit_id"]),
                )
                updated_id = row["audit_id"]
            else:
                updated_id = None

    # Best-effort LangSmith sync if enabled online
    langsmith_synced = False
    if os.getenv("LANGCHAIN_TRACING_V2", "").lower() == "true" and os.getenv("LANGCHAIN_API_KEY"):
        try:
            from langsmith import Client
            ls_client = Client()
            project_name = os.getenv("LANGCHAIN_PROJECT", "agentic-automotive-diagnostic")
            project = ls_client.read_project(project_name=project_name)
            ls_client.create_feedback(
                run_id=None,
                project_id=project.id,
                key="technician_rating",
                score=float(clean_rating),
                comment=clean_comment or f"thread_id={thread_id}",
            )
            langsmith_synced = True
        except Exception as e:
            print(f"-> [Audit Feedback] LangSmith sync notice: {e}")

    return {
        "success": True,
        "audit_id": updated_id,
        "thread_id": thread_id,
        "rating": clean_rating,
        "comment": clean_comment,
        "langsmith_synced": langsmith_synced,
    }