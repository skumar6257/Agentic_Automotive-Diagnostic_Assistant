"""
Phase 6 Automated Regression Suite
Tests core contracts across Phases 1-6 cleanly without requiring external GPU/LLM servers.
"""

import os
import sqlite3
import sys
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, StateGraph
from langgraph.types import Command

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from agents.mcp_tools import hitl_authorization_node, mcp_tool_agent
from agents.thought_parser import parse_thought_and_content
from eval.dataset_loader import load_golden_dataset
from graph.state import DiagnosticState
from infra.cost_calculator import calculate_token_cost
from mcp_servers.client import call_mcp_tool, list_mcp_tools

def test_golden_dataset_schema_and_coverage():
    """Phase 6: Golden dataset must load cleanly and include COMPLEX, SIMPLE, and UNSAFE cases."""
    cases = load_golden_dataset()
    assert len(cases) >= 10
    categories = {c["category"] for c in cases}
    assert {"COMPLEX", "SIMPLE", "UNSAFE"}.issubset(categories)

def test_thought_parser_isolates_reasoning():
    """Phase 3: <thought> blocks must be separated cleanly from user-facing plans."""
    raw = "<thought>Check 5V ref before coil swap.</thought>\n1. Disconnect battery.\n2. Probe pin 1."
    thought, content = parse_thought_and_content(raw)
    assert "Check 5V ref" in thought
    assert "<thought>" not in content
    assert "Disconnect battery" in content

def test_cost_calculator_modes():
    """Phase 1: OFFLINE mode costs $0.00; CLOUD mode calculates non-zero Vertex USD cost."""
    assert calculate_token_cost("gemini-2.5-pro", "OFFLINE", 10_000, 2_000) == 0.0
    cloud_cost = calculate_token_cost("gemini-2.5-pro", "CLOUD", 1_000_000, 1_000_000)
    assert cloud_cost == 6.25

def test_parts_mcp_inventory_and_hitl_flags():
    """Phase 4: Parts MCP exposes both tools and flags >= $100 parts for HITL."""
    tools = {t["name"] for t in list_mcp_tools("parts_inventory_server.py")}
    assert {"check_parts_inventory", "reserve_part_order"}.issubset(tools)

    high_val = call_mcp_tool("parts_inventory_server.py", "check_parts_inventory", {"query": "P0300"})
    assert not high_val["is_error"]
    matches = high_val["data"]["matches"]
    assert len(matches) >= 1
    assert any(m["requires_hitl_approval"] is True for m in matches)

    low_val = call_mcp_tool("parts_inventory_server.py", "check_parts_inventory", {"query": "VAC-HOSE-KIT01"})
    assert low_val["data"]["matches"][0]["requires_hitl_approval"] is False

def test_weather_mcp_server_tool():
    """Phase 4: Ambient Weather MCP returns temperature, humidity, and diagnostic hint."""
    res = call_mcp_tool("weather_server.py", "get_ambient_conditions", {"location": "Detroit"})
    assert not res["is_error"]
    data = res["data"]
    assert "temperature_c" in data
    assert "relative_humidity_pct" in data
    assert "diagnostic_correlation" in data

def test_sqlite_checkpointer_persistence_and_hitl_resume(tmp_path):
    """Phase 4 & 5: SqliteSaver persists paused HITL interrupt across simulated restarts."""
    db_file = str(tmp_path / "test_checkpoints.db")

    def build_mini_graph(cp):
        g = StateGraph(DiagnosticState)
        g.add_node("mcp", mcp_tool_agent)
        g.add_node("hitl", hitl_authorization_node)
        g.set_entry_point("mcp")
        g.add_edge("mcp", "hitl")
        g.add_edge("hitl", END)
        return g.compile(checkpointer=cp)

    conn1 = sqlite3.connect(db_file, check_same_thread=False)
    cp1 = SqliteSaver(conn1)
    cp1.setup()
    wf1 = build_mini_graph(cp1)

    cfg = {"configurable": {"thread_id": "pytest-persist-1"}}
    paused = wf1.invoke({"dtc_code": "P0300", "location": "Detroit", "preliminary_plan": "Test plan"}, cfg)
    assert paused["__interrupt__"][0].value["part_number"] == "FUEL-INJ-23250"
    conn1.close()

    # Simulate server restart with a brand-new SQLite connection
    conn2 = sqlite3.connect(db_file, check_same_thread=False)
    cp2 = SqliteSaver(conn2)
    wf2 = build_mini_graph(cp2)
    snap = wf2.get_state(cfg)
    assert snap.next == ("hitl",)

    # Resume with rejection so real shop inventory is untouched
    resumed = wf2.invoke(Command(resume={"approved": False}), cfg)
    assert resumed["hitl_status"] == "REJECTED"
    assert resumed["order_confirmation"]["status"] == "DECLINED_BY_TECHNICIAN"
    conn2.close()

def test_fastapi_diagnose_and_resume_contract():
    """Phase 1-5: FastAPI /diagnose, /threads, and /diagnose/resume execute cleanly end-to-end."""
    from backend.api.main import app
    fake_chain = type(
        "FakeChain",
        (),
        {
            "invoke": lambda self, x: AIMessage(
                content="<thought>Verified</thought>\nSCORE: 9\nSTATUS: APPROVED\nCOMPLEX\nBOTH\nPlan ok."
            )
        },
    )()
    client = TestClient(app)
    with patch("graph.workflow.safety_guardrail_agent", side_effect=lambda s: {**s, "safety_cleared": True}), \
         patch("graph.workflow.query_graph_agent", side_effect=lambda s: {**s, "topology_nodes": []}), \
         patch("graph.workflow.query_vector_agent", side_effect=lambda s: {**s, "raw_manual_candidates": ["P0300 manual"]}), \
         patch("graph.workflow.cross_encoder_rerank_agent", side_effect=lambda s: {**s, "retrieved_manuals": ["P0300 manual"]}), \
         patch("graph.workflow.memory_recall_agent", side_effect=lambda s: {**s, "long_term_memories": ["Prefer Nm specs"]}), \
         patch("graph.workflow.memory_store_agent", side_effect=lambda s: s), \
         patch("agents.planner.get_llm", return_value=MagicMock()), \
         patch("langchain_core.prompts.ChatPromptTemplate.__or__", return_value=fake_chain):
        r1 = client.post(
            "/diagnose",
            json={
                "vehicle_info": "2018 Toyota Camry",
                "dtc_code": "P0300",
                "symptoms": "Engine misfire",
                "location": "Detroit",
                "technician_id": "tech_ci",
                "deployment_mode": "OFFLINE",
            },
        )
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["status"] == "awaiting_approval"
        assert d1["hitl_pending"]["part_number"] == "FUEL-INJ-23250"
        assert "Prefer Nm specs" in d1["recalled_memories"]
        r_threads = client.get("/threads")
        assert r_threads.status_code == 200
        assert any(t["thread_id"] == d1["thread_id"] for t in r_threads.json()["threads"])
        r2 = client.post(
            "/diagnose/resume",
            json={"thread_id": d1["thread_id"], "approved": False, "deployment_mode": "OFFLINE"},
        )
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["status"] == "success"
        assert d2["order_confirmation"]["status"] == "DECLINED_BY_TECHNICIAN"

def test_privacy_shield_pii_and_vin_redaction():
    """Phase 7: VINs, emails, phones, and SSNs are masked without false-positive English words."""
    from infra.privacy import redact_pii

    sample = "Camry VIN 4T1B11HK5JU123456 email a@b.com phone 313-555-0199 telecommunication"
    clean, detected = redact_pii(sample)
    assert "[REDACTED_VIN]" in clean
    assert "[REDACTED_EMAIL]" in clean
    assert "[REDACTED_PHONE]" in clean
    assert "telecommunication" in clean
    assert {"VIN", "EMAIL", "PHONE"}.issubset(set(detected))


def test_audit_ledger_hash_chain_and_feedback(tmp_path):
    """Phase 7: SHA-256 audit chain preserves integrity across feedback updates and detects tampering."""
    from infra.audit import record_audit_entry, record_feedback, verify_audit_chain

    db_file = str(tmp_path / "test_audit.db")
    record_audit_entry(
        {"vehicle_info": "2018 Toyota Camry", "dtc_code": "P0300", "critic_score": 9, "hitl_status": "APPROVED", "verified_plan": "Plan A"},
        thread_id="audit-t1",
        deployment_mode="OFFLINE",
        db_path=db_file,
    )
    record_audit_entry(
        {"vehicle_info": "2012 Ford Focus", "dtc_code": "P0455", "critic_score": 8, "hitl_status": "NOT_REQUIRED", "verified_plan": "Plan B"},
        thread_id="audit-t2",
        deployment_mode="OFFLINE",
        db_path=db_file,
    )

    # Adding feedback must NOT invalidate the immutable diagnostic hash chain
    fb = record_feedback("audit-t1", rating=1, comment="Spot-on pinout!", db_path=db_file)
    assert fb["success"] is True
    assert verify_audit_chain(db_file)["chain_valid"] is True

    # Tampering with an immutable field MUST break verification
    conn = sqlite3.connect(db_file)
    conn.execute("UPDATE audit_records SET critic_score = 10 WHERE thread_id = 'audit-t1'")
    conn.commit()
    conn.close()
    res = verify_audit_chain(db_file)
    assert res["chain_valid"] is False
    assert 1 in res["tampered_ids"]

def test_phase8_structured_output_schemas():
    """Phase 8.1: Pydantic structured schemas validate Router, Supervisor, and Critique payloads."""
    from agents.schemas import CritiqueVerdict, RouterClassification, SupervisorTriage

    r = RouterClassification(reasoning="Conceptual question", complexity="SIMPLE")
    s = SupervisorTriage(reasoning="Needs both domains", decision="BOTH")
    c = CritiqueVerdict(reasoning="Grounded in OEM steps", score=9, status="APPROVED", feedback="Pass")
    assert r.complexity == "SIMPLE"
    assert s.decision == "BOTH"
    assert c.score == 9 and c.status == "APPROVED"


def test_phase8_self_evolution_loop(tmp_path):
    """Phase 8.3: 👍/👎 feedback stores Exemplars & Correction Rules and recalls them immediately."""
    from agents.self_evolution import learn_from_feedback, retrieve_evolution_context

    db = str(tmp_path / "test_evo.db")
    learn_from_feedback("t1", 1, "Prefer Nm specs", "2018 Toyota Camry", "P0300", "Check ignition coils.", db_path=db)
    learn_from_feedback("t2", 0, "Verify fuel pressure first", "2018 Toyota Camry", "P0300", "", db_path=db)

    rules = retrieve_evolution_context("2018 Toyota Camry", "P0300", db_path=db)
    assert len(rules) == 2
    assert any("Self-Evolved Exemplar" in r for r in rules)
    assert any("Self-Evolved Correction Rule" in r for r in rules)


def test_phase8_distillation_exporter(tmp_path):
    """Phase 8.4: Distillation exporter produces valid ChatML SFT JSONL & Modelfile."""
    from training.dataset_exporter import export_training_datasets
    from training.distill_lora import generate_ollama_modelfile

    out_dir = str(tmp_path / "training_out")
    res = export_training_datasets(output_dir=out_dir)
    assert os.path.exists(res["sft_path"])
    assert os.path.exists(res["dpo_path"])

    modelfile = generate_ollama_modelfile(output_dir=out_dir)
    assert os.path.exists(modelfile)