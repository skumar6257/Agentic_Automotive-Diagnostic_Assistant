import operator
from typing import Annotated, Any, Dict, List, TypedDict


def _merge_dicts(a: Dict[str, Any] | None, b: Dict[str, Any] | None) -> Dict[str, Any]:
    merged = dict(a or {})
    merged.update(b or {})
    return merged


def _merge_token_usage(a: Dict[str, Any] | None, b: Dict[str, Any] | None) -> Dict[str, Any]:
    if not a:
        return dict(b or {})
    if not b:
        return dict(a or {})
    return {
        "prompt_tokens": a.get("prompt_tokens", 0) + b.get("prompt_tokens", 0),
        "completion_tokens": a.get("completion_tokens", 0) + b.get("completion_tokens", 0),
        "total_tokens": a.get("total_tokens", 0) + b.get("total_tokens", 0),
        "estimated_cost_usd": round(a.get("estimated_cost_usd", 0.0) + b.get("estimated_cost_usd", 0.0), 6),
        "model_name": b.get("model_name") or a.get("model_name", "unknown"),
    }

class DiagnosticState(TypedDict):
    """
    The shared state payload that passes through the LangGraph nodes.
    Every agent reads from and writes to this state.
    """

    # Inputs from the user
    vehicle_info: str
    dtc_code: str
    symptoms: str

    # RAG Context
    topology_nodes: List[Dict[str, Any]]    # From Neo4j
    raw_manual_candidates: List[str]        # 50 candidate chunks from Qdrant
    retrieved_manuals: List[str]            # Top 3 re-ranked chunks for LLM context
    rerank_scores: List[float]              # Relevance confidence scores of top chunks
    hyde_doc: str                           # Hypothetical technical excerpt generated for RAG
    
    # From Web Search Agent
    web_search_results: str

    # Phase 4: MCP Tool Context & HITL Authorization
    location: str                           # City/location for Weather MCP (default: "Detroit")
    ambient_weather: Dict[str, Any]         # Telemetry from Weather MCP Server
    parts_inventory: List[Dict[str, Any]]   # Matching parts from SQLite Parts MCP Server
    pending_part_order: Dict[str, Any]      # High-value/out-of-stock part requiring HITL approval
    hitl_status: str                        # "NOT_REQUIRED", "PENDING", "APPROVED", "REJECTED"
    order_confirmation: Dict[str, Any]      # Result from reserve_part_order MCP tool

    # Phase 5: Persistent Semantic Memory (Mem0)
    technician_id: str                      # Scopes Mem0 recall/store per technician profile
    technician_note: str                    # Optional preference/note to store in Mem0
    long_term_memories: List[str]           # Past repairs & preferences recalled from Mem0

    # Agent Reasoning (Phase 3 Multi-Agent)
    supervisor_decision: str                # "ELECTRICAL", "MECHANICAL", or "BOTH"
    electrical_report: str                  # Technical findings from Electrical Specialist
    mechanical_report: str                  # Technical findings from Mechanical Specialist
    preliminary_plan: str                   # Synthesized plan combining specialist reports
    critique_feedback: str                  # Actionable critique from Master Inspector
    critic_score: int                       # Quantitative score (1-10)
    verified_plan: str                      # Final approved plan
    reasoning_traces: Annotated[Dict[str, str], _merge_dicts]        # Private <thought> blocks extracted per agent
    
    # Routing Flags
    safety_cleared: bool      # True = Input passed NeMo safety guardrails
    is_approved: bool         # True = Critique agent verified the repair plan
    requires_more_info: bool  # True = Critique found missing manuals/specs
    query_complexity: str     # "SIMPLE" (direct flash response) or "COMPLEX" (full RAG workflow)
    replan_count: int         # Number of critique reflection attempts completed

    # Telemetry & Observability
    node_latencies: Annotated[Dict[str, float], _merge_dicts]  # Execution time per node in milliseconds, e.g. {"planner": 1240.5}
    total_latency_ms: Annotated[float, operator.add]           # Total graph execution latency in milliseconds
    token_usage: Annotated[Dict[str, Any], _merge_token_usage]       # {"prompt_tokens": int, "completion_tokens": int, "total_tokens": int, "estimated_cost_usd": float, "model_name": str}

    # Phase 7: Governance, Privacy & Audit
    pii_redacted_types: List[str]     # e.g. ["VIN", "EMAIL", "PHONE"]
    node_audit_trace: Annotated[List[Dict[str, Any]], operator.add]   # Forensic per-node inputs, outputs & latencies