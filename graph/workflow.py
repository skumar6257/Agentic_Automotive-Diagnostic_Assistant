'''
The LangGraph Orchestrator
'''

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from langgraph.graph import StateGraph, END
# from langgraph.checkpoint.memory import MemorySaver
import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver
from graph.state import DiagnosticState
from agents.retrievers import query_vector_agent, query_graph_agent
from agents.planner import diagnostic_planner_agent, critique_agent
from agents.search import web_search_agent
from agents.guardrail import safety_guardrail_agent
from agents.router import semantic_router_agent, fast_informational_agent
from agents.hyde import hyde_expansion_agent
from agents.reranker import cross_encoder_rerank_agent
from agents.specialists import electrical_specialist_agent,mechanical_specialist_agent
from agents.supervisor import supervisor_agent,master_synthesizer_agent
from agents.mcp_tools import mcp_tool_agent, hitl_authorization_node
from agents.memory import memory_recall_agent, memory_store_agent
import time
from datetime import datetime, timezone
from typing import Dict,Any

# Singleton checkpointer shared across /diagnose and /diagnose/resume requests
# CHECKPOINTER = MemorySaver()

# Persistent disk-backed checkpointer (survives server restarts & multi-day HITL pauses)
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
CHECKPOINT_DB_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "langgraph_checkpoints.db")
os.makedirs(os.path.dirname(CHECKPOINT_DB_PATH), exist_ok=True)
_sqlite_conn = sqlite3.connect(CHECKPOINT_DB_PATH, check_same_thread=False)
CHECKPOINTER = SqliteSaver(_sqlite_conn)
CHECKPOINTER.setup()

_SKIP_TRACE_KEYS = {
    "node_latencies",
    "total_latency_ms",
    "node_audit_trace",
    "raw_manual_candidates",
    "token_usage",
}

_NODE_INPUT_KEYS = {
    "safety_guardrail": ("vehicle_info", "symptoms", "technician_note"),
    "semantic_router": ("vehicle_info", "dtc_code", "symptoms"),
    "fast_informational": ("vehicle_info", "dtc_code", "symptoms"),
    "graph_retriever": ("dtc_code",),
    "hyde_expansion": ("vehicle_info", "dtc_code", "symptoms", "topology_nodes"),
    "vector_retriever": ("hyde_doc", "symptoms", "topology_nodes"),
    "reranker": ("hyde_doc", "raw_manual_candidates"),
    "mcp_tools": ("dtc_code", "location"),
    "memory_recall": ("technician_id", "vehicle_info", "dtc_code", "symptoms"),
    "supervisor": ("vehicle_info", "dtc_code", "symptoms", "topology_nodes", "long_term_memories"),
    "electrical_specialist": ("vehicle_info", "dtc_code", "symptoms", "topology_nodes", "retrieved_manuals", "critique_feedback"),
    "mechanical_specialist": ("vehicle_info", "dtc_code", "symptoms", "topology_nodes", "retrieved_manuals", "critique_feedback"),
    "master_synthesizer": ("vehicle_info", "dtc_code", "electrical_report", "mechanical_report", "parts_inventory", "ambient_weather", "web_search_results", "long_term_memories", "critique_feedback"),
    "critique": ("retrieved_manuals", "web_search_results", "parts_inventory", "preliminary_plan"),
    "web_search": ("vehicle_info", "dtc_code"),
    "hitl_gate": ("hitl_status", "pending_part_order"),
    "memory_store": ("technician_id", "vehicle_info", "dtc_code", "supervisor_decision", "critic_score", "hitl_status", "order_confirmation"),
}


def _compact_preview(val, max_len: int = 400):
    """Formats state values concisely for immutable audit storage without bloating SQLite."""
    if val is None or isinstance(val, (bool, int, float)):
        return val
    if isinstance(val, str):
        return val if len(val) <= max_len else val[:max_len] + "... [truncated]"
    if isinstance(val, list):
        return f"[{len(val)} items] " + _compact_preview(", ".join(str(x) for x in val[:3]), max_len)
    if isinstance(val, dict):
        return {k: _compact_preview(v, 180) for k, v in list(val.items())[:8]}
    return str(val)[:max_len]


def timed_node(node_name: str, node_func):
    """
    Decorator/Wrapper measuring per-node execution time, isolating delta telemetry
    for parallel fan-out reducers, and capturing forensic Input/Output audit traces.
    """
    def wrapper(state: DiagnosticState) -> Dict[str, Any]:
        existing_latencies = dict(state.get("node_latencies") or {})
        existing_traces = list(state.get("node_audit_trace") or [])

        before_previews = {
            k: _compact_preview(state.get(k))
            for k in state
            if k not in _SKIP_TRACE_KEYS
        }
        input_keys = _NODE_INPUT_KEYS.get(node_name, ("vehicle_info", "dtc_code", "symptoms"))
        node_inputs = {
            k: _compact_preview(state.get(k))
            for k in input_keys
            if state.get(k) not in (None, "", [], {})
        }

        # Pass an isolated shallow copy with cleared accumulator fields so parallel nodes return clean deltas
        working_state = dict(state)
        working_state["token_usage"] = None
        working_state["reasoning_traces"] = {}
        working_state["node_latencies"] = {}
        working_state["node_audit_trace"] = []

        start_time = time.perf_counter()
        updated_state = node_func(working_state)
        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)

        # Preserve multiple iterations in reflection loops
        key_name = node_name
        loop_idx = 2
        while key_name in existing_latencies:
            key_name = f"{node_name} (loop {loop_idx})"
            loop_idx += 1

        # Extract ONLY keys produced or changed by this node
        delta: Dict[str, Any] = {}
        for k, v in updated_state.items():
            if k in _SKIP_TRACE_KEYS:
                continue
            if k == "reasoning_traces":
                if v:
                    delta["reasoning_traces"] = v
            elif _compact_preview(v) != before_previews.get(k):
                delta[k] = v

        if updated_state.get("token_usage"):
            delta["token_usage"] = updated_state["token_usage"]

        node_outputs = {
            k: _compact_preview(v)
            for k, v in delta.items()
            if k not in _SKIP_TRACE_KEYS
        }

        delta["node_latencies"] = {key_name: elapsed_ms}
        delta["total_latency_ms"] = elapsed_ms
        delta["node_audit_trace"] = [{
            "step": len(existing_traces) + 1,
            "node": key_name,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "latency_ms": elapsed_ms,
            "inputs": node_inputs,
            "outputs": node_outputs,
        }]

        print(f"⏱️ [{node_name}] Execution time: {elapsed_ms} ms")
        return delta
    return wrapper


def build_workflow():
    print("--- Building LangGraph State Machine ---")
    
    # 1. Initialize the Graph with our State schema
    workflow = StateGraph(DiagnosticState)

    # 2. Add all our Agent Nodes wrapped with the timing instrumentation
    workflow.add_node("safety_guardrail", timed_node("safety_guardrail", safety_guardrail_agent))
    workflow.add_node("semantic_router", timed_node("semantic_router", semantic_router_agent))
    workflow.add_node("fast_informational", timed_node("fast_informational", fast_informational_agent))
    workflow.add_node("graph_retriever", timed_node("graph_retriever", query_graph_agent))
    workflow.add_node("hyde_expansion", timed_node("hyde_expansion", hyde_expansion_agent))
    workflow.add_node("vector_retriever", timed_node("vector_retriever", query_vector_agent))
    workflow.add_node("reranker", timed_node("reranker", cross_encoder_rerank_agent))

    # Phase 4 MCP Tool Node
    workflow.add_node("mcp_tools", timed_node("mcp_tools", mcp_tool_agent))
    workflow.add_node("hitl_gate", timed_node("hitl_gate", hitl_authorization_node))

    # Phase 5 Semantic Memory Nodes
    workflow.add_node("memory_recall", timed_node("memory_recall", memory_recall_agent))
    workflow.add_node("memory_store", timed_node("memory_store", memory_store_agent))
    
    # Phase 3 Multi-Agent Nodes
    workflow.add_node("supervisor", timed_node("supervisor", supervisor_agent))
    workflow.add_node("electrical_specialist", timed_node("electrical_specialist", electrical_specialist_agent))
    workflow.add_node("mechanical_specialist", timed_node("mechanical_specialist", mechanical_specialist_agent))
    workflow.add_node("master_synthesizer", timed_node("master_synthesizer", master_synthesizer_agent))
    workflow.add_node("critique", timed_node("critique", critique_agent))
    workflow.add_node("web_search", timed_node("web_search", web_search_agent))

    # 3. Define the Edges (The Flow)
    workflow.set_entry_point("safety_guardrail")

    def guardrail_router(state: DiagnosticState):
        if state.get("safety_cleared"):
            print("-> Guardrail: Input is safe. Proceeding to Semantic Router.")
            return "semantic_router"
        else:
            print("-> Guardrail: Unsafe input detected. Halting workflow.")
            return "end"
    
    workflow.add_conditional_edges(
        "safety_guardrail",
        guardrail_router,
        {
            "semantic_router": "semantic_router",
            "end": END
        }
    )

    # 4. Define Semantic Complexity Routing
    def complexity_router(state: DiagnosticState):
        if state.get("query_complexity") == "SIMPLE":
            return "fast_informational"
        else:
            return "graph_retriever"
    workflow.add_conditional_edges(
        "semantic_router",
        complexity_router,
        {
            "fast_informational": "fast_informational",
            "graph_retriever": "graph_retriever"
        }
    )
    # Simple path ends immediately
    workflow.add_edge("fast_informational", END)

    workflow.add_edge("graph_retriever", "hyde_expansion")
    workflow.add_edge("hyde_expansion", "vector_retriever")
    workflow.add_edge("vector_retriever", "reranker")
    workflow.add_edge("reranker", "mcp_tools")
    workflow.add_edge("mcp_tools", "memory_recall")
    workflow.add_edge("memory_recall", "supervisor")

    # 6. Supervisor Specialist Dispatch Routing (True Parallel Fan-Out when BOTH!)
    def supervisor_dispatch_router(state: DiagnosticState):
        decision = state.get("supervisor_decision", "BOTH")
        print(f"-> [Workflow Router] Supervisor dispatched triage to: {decision}")
        if decision == "MECHANICAL":
            return "mechanical_specialist"
        elif decision == "ELECTRICAL":
            return "electrical_specialist"
        else:
            return ["electrical_specialist", "mechanical_specialist"]

    workflow.add_conditional_edges(
        "supervisor",
        supervisor_dispatch_router,
        {
            "electrical_specialist": "electrical_specialist",
            "mechanical_specialist": "mechanical_specialist",
        },
    )

    # Both specialists converge directly into Master Synthesizer (Fan-In)
    workflow.add_edge("electrical_specialist", "master_synthesizer")
    workflow.add_edge("mechanical_specialist", "master_synthesizer")
    workflow.add_edge("master_synthesizer", "critique")

    # After a web search, feed excerpts straight into Master Synthesizer
    workflow.add_edge("web_search", "master_synthesizer")
    
    # 7. Quality Critique & Reflection Loop (Pure read-only router)
    def critique_routing_logic(state: DiagnosticState):
        if state.get("is_approved"):
            print("-> ROUTING: Plan finalized. Proceeding to HITL Gate.")
            return "end"
        elif state.get("requires_more_info") and not state.get("web_search_results"):
            print("-> ROUTING: Missing info in manuals. Routing to Web Search Fallback.")
            return "web_search"
        else:
            print("-> ROUTING: Plan Rejected. Looping back to Master Synthesizer with critique.")
            return "replan"

    # Hook the conditional logic to the output of the Critique node
    workflow.add_conditional_edges(
        "critique",
        critique_routing_logic,
        {
            "end": "hitl_gate",
            "web_search": "web_search",
            "replan": "master_synthesizer"
        }
    )
    
    workflow.add_edge("hitl_gate", "memory_store")
    workflow.add_edge("memory_store", END)

    # Compile the graph into a runnable application
    app = workflow.compile(checkpointer=CHECKPOINTER)
    return app

def list_saved_threads(limit: int = 20):
    """
    Lists recent diagnostic sessions persisted in SqliteSaver so technicians
    can resume paused HITL approvals or review completed plans across restarts.
    """
    rows = _sqlite_conn.execute(
        "SELECT DISTINCT thread_id FROM checkpoints"
    ).fetchall()

    wf = build_workflow()
    sessions = []
    for (tid,) in rows:
        snap = wf.get_state({"configurable": {"thread_id": tid}})
        if not snap or not snap.values:
            continue
        vals = snap.values
        pending = vals.get("pending_part_order") or {}
        sessions.append({
            "thread_id": tid,
            "vehicle_info": vals.get("vehicle_info") or "Unknown Vehicle",
            "dtc_code": vals.get("dtc_code") or "N/A",
            "created_at": getattr(snap, "created_at", "") or "",
            "is_paused": bool(snap.next),
            "hitl_status": vals.get("hitl_status", "NOT_REQUIRED"),
            "pending_part": pending.get("part_number"),
        })

    # Sort newest sessions first
    sessions.sort(key=lambda x: x["created_at"], reverse=True)
    return sessions[:limit]