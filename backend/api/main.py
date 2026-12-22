import os
import sys
import uuid
# Ensure project root is always in sys.path regardless of execution directory
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any, List
from langgraph.types import Command
from graph.workflow import build_workflow, list_saved_threads
from infra.factory import factory
from infra.privacy import sanitize_diagnostic_inputs
from infra.audit import record_audit_entry, verify_audit_chain, list_audit_records, record_feedback
import json
from fastapi.responses import StreamingResponse
from agents.self_evolution import learn_from_feedback

app = FastAPI(
    title="Agentic Automotive Diagnostic API",
    description="Enterprise Multi-Agent Diagnostic Engine with Real-Time Observability & Token Economics"
)

class DiagnosticRequest(BaseModel):
    vehicle_info: str = Field(..., example="2018 Toyota Camry")
    dtc_code: str = Field(..., example="P0300")
    symptoms: str = Field(..., example="Engine misfire, rough idle, check engine light flashing.")
    location: Optional[str] = Field("Detroit", example="Detroit")
    technician_id: Optional[str] = Field("tech_mike", example="tech_mike")
    technician_note: Optional[str] = Field("", example="Prefer metric Nm torque specs")
    thread_id: Optional[str] = None
    deployment_mode: str = Field("CLOUD", example="CLOUD")
    model_name: Optional[str] = Field(None, example="gemini-2.5-pro")

class ResumeRequest(BaseModel):
    thread_id: str
    approved: bool
    deployment_mode: str = Field("OFFLINE", example="OFFLINE")
    model_name: Optional[str] = None

class FeedbackRequest(BaseModel):
    thread_id: str
    rating: int  # 1 = Thumbs Up, 0 = Thumbs Down
    comment: Optional[str] = ""

class TokenUsageSchema(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    model_name: str = "unknown"

class TelemetrySchema(BaseModel):
    node_latencies: Dict[str, float] = {}
    total_latency_ms: float = 0.0
    token_usage: TokenUsageSchema

class DiagnosticResponse(BaseModel):
    status: str
    thread_id: str
    deployment_mode: str
    diagnostic_plan: str
    telemetry: TelemetrySchema
    hitl_pending: Optional[Dict[str, Any]] = None
    order_confirmation: Optional[Dict[str, Any]] = None
    recalled_memories: List[str] = []
    pii_redacted_types: List[str] = []

def _build_response(final_state: Dict[str, Any], thread_id: str, deployment_mode: str, model_name: Optional[str], override_interrupt: Any = None,) -> DiagnosticResponse:
    """Shared response formatter for /diagnose, /diagnose/resume, and /threads/{thread_id}."""
    node_latencies = final_state.get("node_latencies") or {}
    total_latency_ms = final_state.get("total_latency_ms", 0.0)
    raw_token_usage = final_state.get("token_usage") or {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "estimated_cost_usd": 0.0,
        "model_name": model_name or "none",
    }

    telemetry = TelemetrySchema(
        node_latencies=node_latencies,
        total_latency_ms=total_latency_ms,
        token_usage=TokenUsageSchema(
            prompt_tokens=raw_token_usage.get("prompt_tokens", 0),
            completion_tokens=raw_token_usage.get("completion_tokens", 0),
            total_tokens=raw_token_usage.get("total_tokens", 0),
            estimated_cost_usd=raw_token_usage.get("estimated_cost_usd", 0.0),
            model_name=raw_token_usage.get("model_name", model_name or "unknown"),
        ),
    )

    interrupt_payload = override_interrupt
    if interrupt_payload is None:
        interrupts = final_state.get("__interrupt__") or []
        if interrupts:
            interrupt_payload = interrupts[0].value if hasattr(interrupts[0], "value") else interrupts[0]

    if interrupt_payload is not None:
        return DiagnosticResponse(
            status="awaiting_approval",
            thread_id=thread_id,
            deployment_mode=deployment_mode,
            diagnostic_plan=final_state.get("verified_plan") or final_state.get("preliminary_plan") or "Awaiting technician authorization...",
            telemetry=telemetry,
            hitl_pending=interrupt_payload,
            order_confirmation=None,
            recalled_memories=final_state.get("long_term_memories") or [],
            pii_redacted_types=final_state.get("pii_redacted_types") or []
        )

    return DiagnosticResponse(
        status="success",
        thread_id=thread_id,
        deployment_mode=deployment_mode,
        diagnostic_plan=final_state.get("verified_plan", "No plan generated."),
        telemetry=telemetry,
        hitl_pending=None,
        order_confirmation=final_state.get("order_confirmation"),
        recalled_memories=final_state.get("long_term_memories") or [],
        pii_redacted_types=final_state.get("pii_redacted_types") or []
    )

# ==========================================
# API ENDPOINTS
# ==========================================

@app.post("/diagnose", response_model=DiagnosticResponse)
def diagnose(req: DiagnosticRequest):
    """
    Executes the multi-agent diagnostic graph. May return status='awaiting_approval'
    if HITL authorization is required for a high-value or backordered OEM part.
    """
    try:
        factory.deployment_mode = req.deployment_mode
        factory.model_override = req.model_name
        os.environ["DEPLOYMENT_MODE"] = req.deployment_mode

        workflow = build_workflow()
        thread_id = req.thread_id or str(uuid.uuid4())
        sanitized = sanitize_diagnostic_inputs(
            vehicle_info=req.vehicle_info,
            symptoms=req.symptoms,
            technician_note=req.technician_note or "",
        )
        initial_state = {
            "vehicle_info": sanitized["vehicle_info"],
            "dtc_code": req.dtc_code,
            "symptoms": sanitized["symptoms"],
            "location": req.location or "Detroit",
            "technician_id": req.technician_id or "tech_mike",
            "technician_note": sanitized["technician_note"],
            "pii_redacted_types": sanitized["pii_redacted_types"],
        }
        config = {"recursion_limit": 40, "configurable": {"thread_id": thread_id}}

        final_state = workflow.invoke(initial_state, config)
        resp = _build_response(final_state, thread_id, req.deployment_mode, req.model_name)
        event = "HITL_PAUSED" if resp.status == "awaiting_approval" else "DIAGNOSIS_COMPLETE"
        record_audit_entry(final_state, thread_id, req.deployment_mode, event_type=event)
        return resp
        
    except Exception as e:
        import traceback
        error_details = traceback.format_exc()
        raise HTTPException(status_code=500, detail=f"{str(e)} || Traceback: {error_details}")

@app.post("/diagnose/stream")
def diagnose_stream(req: DiagnosticRequest):
    """
    Phase 8.2 SSE Endpoint: Streams live node completion events to Streamlit,
    then emits the final DiagnosticResponse (or awaiting_approval HITL pause).
    """
    def event_generator():
        try:
            factory.deployment_mode = req.deployment_mode
            factory.model_override = req.model_name
            os.environ["DEPLOYMENT_MODE"] = req.deployment_mode

            workflow = build_workflow()
            thread_id = req.thread_id or str(uuid.uuid4())
            sanitized = sanitize_diagnostic_inputs(
                vehicle_info=req.vehicle_info,
                symptoms=req.symptoms,
                technician_note=req.technician_note or "",
            )
            initial_state = {
                "vehicle_info": sanitized["vehicle_info"],
                "dtc_code": req.dtc_code,
                "symptoms": sanitized["symptoms"],
                "location": req.location or "Detroit",
                "technician_id": req.technician_id or "tech_mike",
                "technician_note": sanitized["technician_note"],
                "pii_redacted_types": sanitized["pii_redacted_types"],
            }
            config = {"recursion_limit": 40, "configurable": {"thread_id": thread_id}}

            for update in workflow.stream(initial_state, config, stream_mode="updates"):
                for node_name, node_data in update.items():
                    if node_name == "__interrupt__":
                        continue
                    lat_map = (node_data or {}).get("node_latencies") or {}
                    lat_val = next(iter(lat_map.values()), 0.0) if isinstance(lat_map, dict) else 0.0
                    evt = {"event": "node_complete", "node": node_name, "latency_ms": lat_val}
                    yield f"data: {json.dumps(evt)}\n\n"

            snap = workflow.get_state(config)
            final_state = dict(snap.values) if snap and snap.values else {}
            interrupt_payload = None
            if snap and snap.next and snap.tasks:
                for task in snap.tasks:
                    if getattr(task, "interrupts", None):
                        intr = task.interrupts[0]
                        interrupt_payload = intr.value if hasattr(intr, "value") else intr
                        break

            resp = _build_response(
                final_state,
                thread_id,
                req.deployment_mode,
                req.model_name,
                override_interrupt=interrupt_payload,
            )
            event_type = "HITL_PAUSED" if resp.status == "awaiting_approval" else "DIAGNOSIS_COMPLETE"
            record_audit_entry(final_state, thread_id, req.deployment_mode, event_type=event_type)

            yield f"data: {json.dumps({'event': 'final', 'payload': resp.model_dump()})}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'event': 'error', 'detail': str(e)})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.post("/diagnose/resume", response_model=DiagnosticResponse)
def resume_diagnosis(req: ResumeRequest):
    """
    Resumes a paused HITL LangGraph checkpoint after technician Approves or Rejects.
    """
    try:
        factory.deployment_mode = req.deployment_mode
        factory.model_override = req.model_name
        os.environ["DEPLOYMENT_MODE"] = req.deployment_mode

        workflow = build_workflow()
        config = {"recursion_limit": 40, "configurable": {"thread_id": req.thread_id}}

        final_state = workflow.invoke(Command(resume={"approved": req.approved}), config)
        resp = _build_response(final_state, req.thread_id, req.deployment_mode, req.model_name)
        event = "HITL_APPROVED" if req.approved else "HITL_REJECTED"
        record_audit_entry(final_state, req.thread_id, req.deployment_mode, event_type=event)
        return resp

    except Exception as e:
        import traceback
        error_details = traceback.format_exc()
        raise HTTPException(status_code=500, detail=f"{str(e)} || Traceback: {error_details}")

@app.get("/threads")
def get_saved_threads():
    """Returns all saved diagnostic session threads stored in SQLite."""
    try:
        return {"threads": list_saved_threads()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/threads/{thread_id}", response_model=DiagnosticResponse)
def get_thread_state(thread_id: str, deployment_mode: str = "OFFLINE"):
    """Reloads a saved diagnostic checkpoint (including any pending HITL approval)."""
    try:
        wf = build_workflow()
        snap = wf.get_state({"configurable": {"thread_id": thread_id}})
        if not snap or not snap.values:
            raise HTTPException(status_code=404, detail=f"Thread '{thread_id}' not found.")

        interrupt_payload = None
        if snap.next and snap.tasks:
            for task in snap.tasks:
                if getattr(task, "interrupts", None):
                    intr = task.interrupts[0]
                    interrupt_payload = intr.value if hasattr(intr, "value") else intr
                    break

        return _build_response(
            dict(snap.values),
            thread_id=thread_id,
            deployment_mode=deployment_mode,
            model_name=None,
            override_interrupt=interrupt_payload,
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/audit")
def get_audit_ledger(limit: int = 25):
    """Returns the immutable SHA-256 diagnostic audit trail + chain integrity check."""
    try:
        integrity = verify_audit_chain()
        records = list_audit_records(limit=limit)
        return {**integrity, "records": records}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/feedback")
def submit_feedback(req: FeedbackRequest):
    """Captures technician 👍/👎 verdict into Audit Ledger & triggers instant Self-Evolution."""
    try:
        audit_res = record_feedback(
            thread_id=req.thread_id,
            rating=req.rating,
            comment=req.comment or "",
        )

        # Extract saved vehicle/DTC/plan from SqliteSaver checkpoint for Self-Evolution
        wf = build_workflow()
        snap = wf.get_state({"configurable": {"thread_id": req.thread_id}})
        vals = dict(snap.values) if snap and snap.values else {}

        evo_rule = learn_from_feedback(
            thread_id=req.thread_id,
            rating=req.rating,
            comment=req.comment or "",
            vehicle_info=vals.get("vehicle_info", ""),
            dtc_code=vals.get("dtc_code", ""),
            verified_plan=vals.get("verified_plan") or vals.get("preliminary_plan") or "",
        )
        return {**audit_res, "evolution_rule": evo_rule}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
