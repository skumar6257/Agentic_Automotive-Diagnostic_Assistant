"""
Phase 8.3: Instant Self-Evolving Experiential Memory (Fast Loop)
Converts technician 👍/👎 verdicts into reusable Exemplars and Correction Rules
stored in SQLite, automatically steering future diagnostic runs in <5ms.
"""

from contextlib import contextmanager
from datetime import datetime, timezone
import os
import sqlite3
import threading
from typing import Any, Dict, List

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_EVO_DB_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "self_evolution.db")

_EVO_LOCK = threading.Lock()

@contextmanager
def _open_evo_db(db_path: str = DEFAULT_EVO_DB_PATH):
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS evolution_rules (
            rule_id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            thread_id TEXT NOT NULL,
            rule_type TEXT NOT NULL,
            vehicle_info TEXT NOT NULL,
            dtc_code TEXT NOT NULL,
            summary_lesson TEXT NOT NULL
        )
        """
    )
    conn.commit()
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()

def learn_from_feedback(
    thread_id: str,
    rating: int,
    comment: str = "",
    vehicle_info: str = "",
    dtc_code: str = "",
    verified_plan: str = "",
    db_path: str = DEFAULT_EVO_DB_PATH,
) -> Dict[str, Any]:
    """
    Turns a single technician 👍/👎 verdict into an immediate experiential rule:
    - 👍 (rating=1): Stores a Golden Exemplar snippet of the approved plan.
    - 👎 (rating=0): Stores a Correction Rule warning future runs what to fix/avoid.
    """
    clean_vehicle = (vehicle_info or "General Automotive").strip()
    clean_dtc = (dtc_code or "GENERAL").strip().upper()
    clean_comment = (comment or "").strip()

    if int(rating) > 0:
        rule_type = "EXEMPLAR"
        plan_preview = " ".join((verified_plan or "").split())[:280]
        note_part = f" Tech note: {clean_comment}." if clean_comment else ""
        lesson = (
            f"Proven repair strategy for {clean_vehicle} ({clean_dtc}): "
            f"{plan_preview}...{note_part}"
        ).strip()
    else:
        rule_type = "CORRECTION"
        reason = clean_comment or "Technician flagged plan as inaccurate or incomplete; verify OEM torque specs & root cause carefully."
        lesson = f"Avoid past mistake on {clean_vehicle} ({clean_dtc}): {reason}"

    now_iso = datetime.now(timezone.utc).isoformat()
    with _EVO_LOCK:
        with _open_evo_db(db_path) as conn:
            cursor = conn.execute(
                """
                INSERT INTO evolution_rules (created_at, thread_id, rule_type, vehicle_info, dtc_code, summary_lesson)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (now_iso, thread_id, rule_type, clean_vehicle, clean_dtc, lesson),
            )
            rule_id = cursor.lastrowid

    print(f"-> [Self-Evolution] Learned {rule_type} rule #{rule_id} for {clean_dtc}: {lesson[:90]}...")
    return {
        "rule_id": rule_id,
        "rule_type": rule_type,
        "dtc_code": clean_dtc,
        "summary_lesson": lesson,
    }

def retrieve_evolution_context(
    vehicle_info: str = "",
    dtc_code: str = "",
    limit: int = 3,
    db_path: str = DEFAULT_EVO_DB_PATH,
) -> List[str]:
    """
    Retrieves matching self-evolved Exemplars and Correction Rules for upcoming diagnostics.
    """
    clean_dtc = (dtc_code or "").strip().upper()
    if not os.path.exists(db_path):
        return []
    with _open_evo_db(db_path) as conn:
        if clean_dtc:
            rows = conn.execute(
                """
                SELECT rule_type, summary_lesson FROM evolution_rules
                WHERE UPPER(dtc_code) = ? OR UPPER(dtc_code) = 'GENERAL'
                ORDER BY rule_id DESC LIMIT ?
                """,
                (clean_dtc, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT rule_type, summary_lesson FROM evolution_rules ORDER BY rule_id DESC LIMIT ?",
                (limit,),
            ).fetchall()
    formatted: List[str] = []
    for r in rows:
        prefix = "⭐ [Self-Evolved Exemplar]" if r["rule_type"] == "EXEMPLAR" else "⚠️ [Self-Evolved Correction Rule]"
        formatted.append(f"{prefix} {r['summary_lesson']}")
    return formatted