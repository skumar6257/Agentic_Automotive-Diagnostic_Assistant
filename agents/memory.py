"""
Long-Term Semantic Memory Engine (Mem0 + Local Qdrant + HuggingFace)
Recalls technician preferences & historical vehicle repairs before triage,
and persists verified repair outcomes after workflow completion.
"""

import os
import sys
from typing import List

# Disable outbound Mem0 PostHog telemetry before importing mem0
os.environ.setdefault("MEM0_TELEMETRY", "false")

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from mem0 import Memory
from agents.planner import get_llm
from agents.self_evolution import retrieve_evolution_context

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MEM0_QDRANT_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "mem0_qdrant")

# Module-level singleton to prevent local Qdrant file lock conflicts
_MEM0_INSTANCE = None

def get_memory_client() -> Memory:
    """Initializes or returns the singleton Mem0 semantic memory instance."""
    global _MEM0_INSTANCE
    if _MEM0_INSTANCE is None:
        os.makedirs(MEM0_QDRANT_PATH, exist_ok=True)
        config = {
            "vector_store": {
                "provider": "qdrant",
                "config": {
                    "collection_name": "automotive_semantic_memory",
                    "path": MEM0_QDRANT_PATH,
                    "embedding_model_dims": 384,  # Matches BAAI/bge-small-en-v1.5
                },
            },
            "llm": {
                "provider": "langchain",
                "config": {
                    "model": get_llm(tier="fast"),
                },
            },
            "embedder": {
                "provider": "huggingface",
                "config": {
                    "model": "BAAI/bge-small-en-v1.5",
                },
            },
        }
        _MEM0_INSTANCE = Memory.from_config(config)
    return _MEM0_INSTANCE

def memory_recall_agent(state: dict) -> dict:
    """
    LangGraph Node (Pre-Triage):
    Searches Mem0 for relevant past vehicle diagnostics and technician preferences.
    """
    print("--- [Memory Recall Agent] Querying Long-Term Semantic Memory (Mem0) ---")

    user_id = (state.get("technician_id") or "default_tech").strip()
    vehicle = (state.get("vehicle_info") or "").strip()
    dtc = (state.get("dtc_code") or "").strip()
    symptoms = (state.get("symptoms") or "").strip()

    query = f"{vehicle} {dtc} {symptoms}".strip() or "automotive diagnostic preferences"
    recalled: List[str] = []

    try:
        mem = get_memory_client()
        raw = mem.search(query=query, filters={"user_id": user_id}, top_k=5)
        items = raw.get("results", []) if isinstance(raw, dict) else (raw or [])
        for item in items:
            if isinstance(item, dict) and item.get("memory"):
                recalled.append(item["memory"])
        print(f"-> [Memory Recall] Retrieved {len(recalled)} memory fact(s) for '{user_id}'.")
    except Exception as e:
        print(f"-> [Memory Recall] Notice: {e}. Proceeding without prior semantic memories.")

    state["long_term_memories"] = recalled
    
    # Phase 8.3: Prepend instant self-evolved Exemplars & Correction Rules
    evo_rules = retrieve_evolution_context(vehicle_info=vehicle, dtc_code=dtc, limit=3)
    if evo_rules:
        print(f"-> [Self-Evolution] Injecting {len(evo_rules)} learned rule(s) into context.")
    state["long_term_memories"] = evo_rules + recalled
    
    return state

def memory_store_agent(state: dict) -> dict:
    """
    LangGraph Node (Post-HITL / End):
    Stores a concise summary of the diagnostic outcome, parts ordered, and vehicle/tech context.
    """
    print("--- [Memory Store Agent] Persisting Diagnostic Outcome to Mem0 ---")
    user_id = (state.get("technician_id") or "default_tech").strip()
    vehicle = (state.get("vehicle_info") or "Unknown Vehicle").strip()
    dtc = (state.get("dtc_code") or "N/A").strip()
    triage = state.get("supervisor_decision") or "GENERAL"
    hitl = state.get("hitl_status") or "NOT_REQUIRED"
    order = state.get("order_confirmation") or {}
    part_note = ""
    if order.get("success"):
        part_note = f" Reserved part {order.get('part_number')} ({order.get('part_name')}) [${order.get('total_cost_usd', 0):.2f}]."
    elif hitl == "REJECTED":
        part_note = " Technician declined suggested part reservation."
    # Optional explicit user preference/note if provided
    pref_note = (state.get("technician_note") or "").strip()
    pref_clause = f" Technician preference/note: {pref_note}." if pref_note else ""
    summary = (
        f"Vehicle '{vehicle}' diagnosed for DTC '{dtc}' (Triage: {triage}, "
        f"Score: {state.get('critic_score', 'N/A')}/10).{part_note}{pref_clause}"
    )
    try:
        mem = get_memory_client()
        mem.add(
            summary,
            user_id=user_id,
            metadata={"vehicle": vehicle, "dtc_code": dtc, "triage": triage},
            infer=False,
        )
        print(f"-> [Memory Store] Saved diagnostic fact for '{user_id}': {summary}")
    except Exception as e:
        print(f"-> [Memory Store] Notice: {e}. Continuing cleanly.")
    return state