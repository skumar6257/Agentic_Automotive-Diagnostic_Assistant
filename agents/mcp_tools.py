"""
Agent Node: MCP Tool Orchestrator
Calls external MCP servers (Parts Inventory SQLite & Ambient Weather)
over JSON-RPC stdio and attaches live operational context to DiagnosticState.
"""

import os
import sys
from typing import Any, Dict, List

from langgraph.types import interrupt

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from mcp_servers.client import call_mcp_tool

def mcp_tool_agent(state: dict) -> dict:
    """
    Executes read-only MCP tool calls before specialist reasoning:
    1. Queries Ambient Weather MCP Server for cold/heat/humidity correlations.
    2. Queries Parts Inventory MCP Server (SQLite) for DTC-matching parts & pricing.
    """
    print("--- [MCP Tool Agent] Querying External MCP Servers ---")

    dtc = (state.get("dtc_code") or "").strip()
    location = (state.get("location") or "Detroit").strip()

    # 1. Ambient Weather MCP Server
    wx_res = call_mcp_tool(
        server_script="weather_server.py",
        tool_name="get_ambient_conditions",
        arguments={"location": location},
    )
    weather_data: Dict[str, Any] = wx_res.get("data") if isinstance(wx_res.get("data"), dict) else {}
    state["ambient_weather"] = weather_data
    print(
        f"-> [Weather MCP] {weather_data.get('location', location)}: "
        f"{weather_data.get('temperature_c', '?')}°C / {weather_data.get('relative_humidity_pct', '?')}% RH "
        f"[{weather_data.get('source', 'unknown')}]"
    )

    # 2. Parts Inventory SQLite MCP Server
    parts_res = call_mcp_tool(
        server_script="parts_inventory_server.py",
        tool_name="check_parts_inventory",
        arguments={"query": dtc},
    )
    parts_payload = parts_res.get("data") if isinstance(parts_res.get("data"), dict) else {}
    matches: List[Dict[str, Any]] = parts_payload.get("matches", [])
    state["parts_inventory"] = matches
    print(f"-> [Parts MCP] Found {len(matches)} shop inventory item(s) matching '{dtc}'.")

     # 3. Flag the primary high-risk part (>= $100 or out-of-stock) for Step 4.4 HITL Gate
    hitl_candidates = [m for m in matches if m.get("requires_hitl_approval")]
    if hitl_candidates:
        state["pending_part_order"] = hitl_candidates[0]
        state["hitl_status"] = "PENDING"
        print(
            f"-> [MCP HITL Flag] High-value/backorder part detected: "
            f"{hitl_candidates[0]['part_number']} (${hitl_candidates[0]['unit_price_usd']:.2f})"
        )
    else:
        state["pending_part_order"] = {}
        state["hitl_status"] = "NOT_REQUIRED"

    return state

def hitl_authorization_node(state: dict) -> dict:
    """
    Phase 4 HITL Gate:
    Pauses execution via LangGraph interrupt() if a high-cost (>= $100) or
    out-of-stock OEM part was flagged. Resumes when technician Approves or Rejects.
    """
    pending = state.get("pending_part_order") or {}
    if state.get("hitl_status") != "PENDING" or not pending:
        print("-> [HITL Gate] No high-risk part order required. Auto-clearing.")
        state["hitl_status"] = "NOT_REQUIRED"
        return state

    print(
        f"--- [HITL Gate] Suspending workflow for Technician Approval: "
        f"{pending.get('part_number')} (${pending.get('unit_price_usd', 0):.2f}) ---"
    )

    # Pause graph execution and surface payload to FastAPI / Streamlit
    human_decision = interrupt(
        {
            "message": "Technician authorization required before reserving high-value or backordered OEM part.",
            "part_number": pending.get("part_number"),
            "part_name": pending.get("part_name"),
            "unit_price_usd": pending.get("unit_price_usd"),
            "stock_qty": pending.get("stock_qty"),
            "warehouse_bin": pending.get("warehouse_bin"),
        }
    )

    approved = bool(
        human_decision.get("approved")
        if isinstance(human_decision, dict)
        else human_decision
    )

    base_plan = state.get("verified_plan") or state.get("preliminary_plan") or ""

    if approved:
        print(f"-> [HITL Gate] APPROVED by technician. Executing MCP reserve_part_order...")
        order_res = call_mcp_tool(
            server_script="parts_inventory_server.py",
            tool_name="reserve_part_order",
            arguments={"part_number": pending.get("part_number"), "quantity": 1},
        )
        order_data = order_res.get("data") if isinstance(order_res.get("data"), dict) else {}
        state["hitl_status"] = "APPROVED"
        state["order_confirmation"] = order_data

        receipt = (
            f"\n\n---\n### ✅ Authorized Parts Reservation (MCP Purchase Order)\n"
            f"- **Order ID:** `#{order_data.get('order_id', 'N/A')}`\n"
            f"- **Part:** {order_data.get('part_name')} (`{order_data.get('part_number')}`)\n"
            f"- **Total Cost:** `${order_data.get('total_cost_usd', 0.0):.2f}`\n"
            f"- **Status:** `{order_data.get('status')}` | **Bin:** `{order_data.get('warehouse_bin')}` | "
            f"**Remaining Stock:** `{order_data.get('remaining_stock')}`"
        )
        state["verified_plan"] = base_plan + receipt
    else:
        print("-> [HITL Gate] REJECTED by technician. No SQLite inventory modified.")
        state["hitl_status"] = "REJECTED"
        state["order_confirmation"] = {
            "success": False,
            "status": "DECLINED_BY_TECHNICIAN",
            "part_number": pending.get("part_number"),
        }
        notice = (
            f"\n\n---\n### ❌ Parts Reservation Declined by Technician\n"
            f"- **Skipped Part:** {pending.get('part_name')} (`{pending.get('part_number')}` — "
            f"`${pending.get('unit_price_usd', 0):.2f}`). Diagnostic plan finalized without placing order."
        )
        state["verified_plan"] = base_plan + notice

    return state









