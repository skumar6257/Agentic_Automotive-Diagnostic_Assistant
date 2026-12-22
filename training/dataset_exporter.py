"""
Phase 8.4: Automated SFT (ChatML) & DPO Preference Dataset Exporter
Mines Phase 5 SqliteSaver checkpoints and Phase 7 Audit Ledger records
to produce fine-tuning datasets without leaking PII/VINs.
"""

import json
import os
import sqlite3
import sys
from typing import Any, Dict, List

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from graph.workflow import build_workflow
from infra.audit import DEFAULT_AUDIT_DB_PATH, list_audit_records

DEFAULT_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data", "processed", "training")


def _format_user_prompt(vals: Dict[str, Any]) -> str:
    """Formats sanitized diagnostic inputs + retrieved context into a clean SFT/DPO prompt."""
    vehicle = vals.get("vehicle_info") or "Unknown Vehicle"
    dtc = vals.get("dtc_code") or "N/A"
    symptoms = vals.get("symptoms") or ""
    manuals = vals.get("retrieved_manuals") or []
    parts = vals.get("parts_inventory") or []
    weather = vals.get("ambient_weather") or {}

    return (
        f"Vehicle: {vehicle}\n"
        f"DTC Code: {dtc}\n"
        f"Symptoms: {symptoms}\n"
        f"OEM Manuals Context: {json.dumps(manuals[:3])}\n"
        f"Shop Parts Inventory: {json.dumps(parts[:3])}\n"
        f"Ambient Weather: {json.dumps(weather)}"
    )

def export_training_datasets(
    output_dir: str = DEFAULT_OUTPUT_DIR,
    audit_db_path: str = DEFAULT_AUDIT_DB_PATH,
    min_critic_score: int = 8,
) -> Dict[str, Any]:
    """
    Exports:
    1. sft_dataset.jsonl: ChatML records from 👍 feedback or Critic Score >= min_critic_score.
    2. dpo_dataset.jsonl: (prompt, chosen, rejected) pairs from reflection loops or 👍 vs 👎 ratings.
    """
    os.makedirs(output_dir, exist_ok=True)
    sft_path = os.path.join(output_dir, "sft_dataset.jsonl")
    dpo_path = os.path.join(output_dir, "dpo_dataset.jsonl")
    sft_records: List[Dict[str, Any]] = []
    dpo_records: List[Dict[str, Any]] = []
    if not os.path.exists(audit_db_path):
        with open(sft_path, "w", encoding="utf-8") as f:
            pass
        with open(dpo_path, "w", encoding="utf-8") as f:
            pass
        return {"sft_count": 0, "dpo_count": 0, "sft_path": sft_path, "dpo_path": dpo_path}
    audit_rows = list_audit_records(limit=500, db_path=audit_db_path)
    wf = build_workflow()
    seen_threads = set()
    positive_by_dtc: Dict[str, Dict[str, str]] = {}
    negative_by_dtc: Dict[str, Dict[str, str]] = {}
    for row in audit_rows:
        tid = row["thread_id"]
        if tid in seen_threads:
            continue
        seen_threads.add(tid)
        snap = wf.get_state({"configurable": {"thread_id": tid}})
        vals = dict(snap.values) if snap and snap.values else {}
        if not vals:
            continue
        prompt_text = _format_user_prompt(vals)
        final_plan = vals.get("verified_plan") or vals.get("preliminary_plan") or ""
        rating = row.get("feedback_rating")
        score = int(row.get("critic_score") or 0)
        dtc = str(row.get("dtc_code") or "GENERAL").upper()
        # 1. Qualify for SFT if Technician gave 👍 OR Critic approved (>= 8) unless Technician gave 👎
        if (rating == 1 or (score >= min_critic_score and rating != 0)) and final_plan:
            thought = (vals.get("reasoning_traces") or {}).get("synthesizer", "")
            assistant_msg = f"<thought>{thought}</thought>\n{final_plan}" if thought else final_plan
            sft_records.append({
                "messages": [
                    {"role": "system", "content": "You are a Lead Master Automotive Diagnostic Architect. Produce safe, OEM-grounded 3-phase diagnostic plans."},
                    {"role": "user", "content": prompt_text},
                    {"role": "assistant", "content": assistant_msg},
                ],
                "metadata": {"thread_id": tid, "dtc_code": dtc, "critic_score": score, "feedback_rating": rating},
            })
            positive_by_dtc.setdefault(dtc, {"prompt": prompt_text, "plan": final_plan})
        if rating == 0 and final_plan:
            negative_by_dtc.setdefault(dtc, {"prompt": prompt_text, "plan": final_plan})
        # 2. Extract DPO pair directly from reflection loop (Rejected draft vs Final approved plan)
        trace = row.get("node_trace") or []
        drafts = [
            step.get("outputs", {}).get("preliminary_plan")
            for step in trace
            if str(step.get("node", "")).startswith("master_synthesizer")
            and step.get("outputs", {}).get("preliminary_plan")
        ]
        if len(drafts) >= 2 and (score >= min_critic_score or rating == 1):
            dpo_records.append({
                "prompt": prompt_text,
                "chosen": drafts[-1],
                "rejected": drafts[0],
                "source": "critic_reflection_loop",
            })
    # Also build DPO pairs from 👍 vs 👎 feedback sharing the same DTC
    for dtc, pos in positive_by_dtc.items():
        if dtc in negative_by_dtc:
            dpo_records.append({
                "prompt": pos["prompt"],
                "chosen": pos["plan"],
                "rejected": negative_by_dtc[dtc]["plan"],
                "source": "technician_feedback_pair",
            })
    with open(sft_path, "w", encoding="utf-8") as f:
        for rec in sft_records:
            f.write(json.dumps(rec) + "\n")
    with open(dpo_path, "w", encoding="utf-8") as f:
        for rec in dpo_records:
            f.write(json.dumps(rec) + "\n")
    print(f"-> [Distillation Exporter] Exported {len(sft_records)} SFT & {len(dpo_records)} DPO samples.")
    return {
        "sft_count": len(sft_records),
        "dpo_count": len(dpo_records),
        "sft_path": sft_path,
        "dpo_path": dpo_path,
    }
if __name__ == "__main__":
    summary = export_training_datasets()
    print(json.dumps(summary, indent=2))