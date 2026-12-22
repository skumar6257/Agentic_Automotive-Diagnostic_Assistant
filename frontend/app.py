import streamlit as st
import requests
import os
from dotenv import load_dotenv
import json
                
load_dotenv()

st.set_page_config(page_title="AI Diagnostic Assistant", page_icon="🚗", layout="wide")

st.title("🚗 Agentic Automotive Diagnostic Assistant")
st.markdown("Enter the vehicle information and OBD-II codes below to generate an enterprise-grade diagnostic plan.")

# Initialize session state for telemetry and plan persistence
if "last_telemetry" not in st.session_state:
    st.session_state["last_telemetry"] = None
if "last_plan" not in st.session_state:
    st.session_state["last_plan"] = None
if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = None
if "hitl_pending" not in st.session_state:
    st.session_state["hitl_pending"] = None
if "order_confirmation" not in st.session_state:
    st.session_state["order_confirmation"] = None
if "saved_threads" not in st.session_state:
    st.session_state["saved_threads"] = []
if "recalled_memories" not in st.session_state:
    st.session_state["recalled_memories"] = []
if "pii_redacted_types" not in st.session_state:
    st.session_state["pii_redacted_types"] = []
if "feedback_submitted" not in st.session_state:
    st.session_state["feedback_submitted"] = None
if "audit_payload" not in st.session_state: 
    st.session_state["audit_payload"] = None


# ==========================================
# SIDEBAR: Architecture & Observability
# ==========================================
with st.sidebar:
    st.header("⚙️ Architecture Settings")
    st.markdown("Switch between Cloud AI and Local Edge Computing.")

    deployment_mode = st.radio(
        "Deployment Mode:",
        ("OFFLINE", "CLOUD"),
        index=0,
        help="OFFLINE uses local Llama 3.1 & Neo4j. CLOUD uses Gemini 1.5 & Vertex AI."
    )

    if deployment_mode == "OFFLINE":
        st.success("🔒 Processing securely on local Edge device (vLLM/Ollama).")
        model_name = None
    else:
        st.info("☁️ Processing in Cloud (Google Vertex AI) with KV Caching.")
        model_name = st.selectbox(
            "Select Vertex AI Model:",
            ("gemini-2.5-pro", "gemini-1.5-flash-001", "gemini-1.0-pro"),
            index=0
        )

    # Multi-Day Persistent Session Resume Panel
    st.divider()
    st.header("🗂️ Saved Repair Sessions")
    base_api_url = os.getenv("CLOUD_API_URL") if deployment_mode == "CLOUD" else os.getenv("LOCAL_API_URL", "http://localhost:8000/diagnose")
    threads_url = (base_api_url or "http://localhost:8000/diagnose").replace("/diagnose", "/threads")

    if st.button("🔄 Refresh Sessions", use_container_width=True):
        try:
            r = requests.get(threads_url, timeout=5)
            if r.status_code == 200:
                st.session_state["saved_threads"] = r.json().get("threads", [])
        except Exception as ex:
            st.error(f"Could not fetch sessions: {ex}")

    threads = st.session_state.get("saved_threads", [])
    if threads:
        options = {
            f"{t['vehicle_info']} | {t['dtc_code']} "
            f"({'⏸️ Awaiting Approval' if t['is_paused'] else '✅ ' + t.get('hitl_status', 'Done')}) "
            f"[{t['thread_id'][:8]}]": t["thread_id"]
            for t in threads
        }
        selected_label = st.selectbox("Select saved session:", list(options.keys()))
        if st.button("📂 Load Selected Session", use_container_width=True):
            sel_tid = options[selected_label]
            r = requests.get(f"{threads_url}/{sel_tid}", params={"deployment_mode": deployment_mode}, timeout=5)
            if r.status_code == 200:
                sdata = r.json()
                st.session_state["last_telemetry"] = sdata.get("telemetry")
                st.session_state["last_plan"] = sdata.get("diagnostic_plan", "No plan returned.")
                st.session_state["thread_id"] = sdata.get("thread_id")
                st.session_state["hitl_pending"] = sdata.get("hitl_pending")
                st.session_state["order_confirmation"] = sdata.get("order_confirmation")
                st.session_state["last_api_url"] = base_api_url
                st.session_state["recalled_memories"] = sdata.get("recalled_memories", [])
                st.session_state["pii_redacted_types"] = sdata.get("pii_redacted_types", [])
                st.rerun()
    else:
        st.caption("Click 'Refresh Sessions' to view paused or past diagnostic threads.")

    # Observability & Token Economics Panel
    st.divider()
    st.header("📊 Token Economics & Telemetry")

    telemetry = st.session_state["last_telemetry"]
    if telemetry:
        token_usage = telemetry.get("token_usage", {})
        total_tokens = token_usage.get("total_tokens", 0)
        prompt_tokens = token_usage.get("prompt_tokens", 0)
        completion_tokens = token_usage.get("completion_tokens", 0)
        cost = token_usage.get("estimated_cost_usd", 0.0)
        total_latency_ms = telemetry.get("total_latency_ms", 0.0)
        # Metric Cards
        col_m1, col_m2 = st.columns(2)
        with col_m1:
            st.metric("Tokens Used", f"{total_tokens:,}")
        with col_m2:
            if deployment_mode == "OFFLINE":
                st.metric("Est. Cost", "$0.0000", help="Local hardware execution has zero API cost.")
            else:
                st.metric("Est. Cost", f"${cost:.5f}", help=f"Calculated using Google Vertex AI rates for {token_usage.get('model_name')}.")
        st.caption(f"Prompt Tokens: {prompt_tokens:,} | Output Tokens: {completion_tokens:,}")
        st.metric("Total Latency", f"{total_latency_ms / 1000:.2f} s", f"{total_latency_ms:.0f} ms")
        # Node-by-Node Latency Breakdown
        node_latencies = telemetry.get("node_latencies", {})
        if node_latencies:
            with st.expander("⏱️ Node Latency Breakdown", expanded=False):
                for node, latency in node_latencies.items():
                    st.write(f"**{node}**: `{latency:.1f} ms`")
    else:
        st.info("Submit a diagnostic query to view real-time token usage, cost, and node latencies.")

# Main Form
with st.form("diagnostic_form"):
    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        vehicle_info = st.text_input("Vehicle Info", value="2018 Toyota Camry", placeholder="e.g. 2018 Toyota Camry")
    with col2:
        dtc_code = st.text_input("DTC Code", value="P0300", placeholder="e.g. P0300")
    with col3:
        location = st.text_input("Shop City (Weather MCP)", value="Detroit", placeholder="e.g. Detroit")

    col_t1, col_t2 = st.columns([1, 2])
    with col_t1:
        technician_id = st.text_input("Technician ID (Mem0)", value="tech_mike", placeholder="e.g. tech_mike")
    with col_t2:
        technician_note = st.text_input("Preference / Shop Note (Optional)", value="", placeholder="e.g. Always show metric Nm torque specs first")
    
    symptoms = st.text_area(
        "Symptoms & Customer Notes", 
        value="Engine misfire, rough idle, check engine light flashing.",
        placeholder="e.g. Engine misfire, rough idle..."
    )    
    
    submit = st.form_submit_button("Generate Diagnostic Plan")

if submit:
    if not vehicle_info or not dtc_code or not symptoms:
        st.warning("Please fill out all fields.")
    else:
        with st.status("🚀 Launching Multi-Agent Diagnostic Pipeline...", expanded=True) as status_box:
            try:
                payload = {
                    "vehicle_info": vehicle_info,
                    "dtc_code": dtc_code,
                    "symptoms": symptoms,
                    "location": location or "Detroit",
                    "technician_id": technician_id or "tech_mike",
                    "technician_note": technician_note or "",
                    "deployment_mode": deployment_mode,
                    "model_name": model_name,
                }

                if deployment_mode == "CLOUD":
                    api_url = os.getenv("CLOUD_API_URL")
                else:
                    api_url = os.getenv("LOCAL_API_URL", "http://localhost:8000/diagnose")

                stream_url = api_url.rstrip("/") + "/stream"
                data = None

                with requests.post(stream_url, json=payload, stream=True) as response:
                    if response.status_code != 200:
                        st.error(f"Backend Error: {response.text}")
                    else:
                        for line in response.iter_lines(decode_unicode=True):
                            if not line or not line.startswith("data: "):
                                continue
                            msg = json.loads(line[6:])
                            if msg.get("event") == "node_complete":
                                status_box.write(f"✅ **{msg['node']}** finished (`{msg.get('latency_ms', 0):.0f} ms`)")
                            elif msg.get("event") == "final":
                                data = msg["payload"]
                            elif msg.get("event") == "error":
                                st.error(f"Stream Error: {msg.get('detail')}")

                if data:
                    status_box.update(label="✅ Diagnostic Pipeline Complete!", state="complete", expanded=False)
                    st.session_state["last_telemetry"] = data.get("telemetry")
                    st.session_state["last_plan"] = data.get("diagnostic_plan", "No plan returned.")
                    st.session_state["thread_id"] = data.get("thread_id")
                    st.session_state["hitl_pending"] = data.get("hitl_pending")
                    st.session_state["order_confirmation"] = data.get("order_confirmation")
                    st.session_state["last_api_url"] = api_url
                    st.session_state["recalled_memories"] = data.get("recalled_memories", [])
                    st.session_state["pii_redacted_types"] = data.get("pii_redacted_types", [])
                    st.session_state["feedback_submitted"] = None
                    st.rerun()

            except Exception as e:
                st.error(f"Failed to connect to backend. True Error: {str(e)}")

# HITL Authorization Gate (must stay OUTSIDE 'if submit:' so it renders after st.rerun())
pending = st.session_state.get("hitl_pending")
if pending and st.session_state.get("thread_id"):
    st.warning("### ⚠️ Human-in-the-Loop (HITL) Authorization Required")
    st.markdown(
        f"**{pending.get('message')}**\n\n"
        f"- **OEM Part:** {pending.get('part_name')} (`{pending.get('part_number')}`)\n"
        f"- **Unit Price:** `${pending.get('unit_price_usd', 0.0):.2f}` | "
        f"**In Stock:** `{pending.get('stock_qty', 0)}` | **Bin:** `{pending.get('warehouse_bin')}`"
    )
    col_app, col_rej = st.columns(2)
    resume_url = st.session_state.get("last_api_url", "http://localhost:8000/diagnose").replace("/diagnose", "/diagnose/resume")

    with col_app:
        if st.button("✅ Approve & Reserve Part", type="primary", use_container_width=True):
            res = requests.post(resume_url, json={
                "thread_id": st.session_state["thread_id"],
                "approved": True,
                "deployment_mode": deployment_mode,
                "model_name": model_name,
            })
            if res.status_code == 200:
                rdata = res.json()
                st.session_state["last_plan"] = rdata.get("diagnostic_plan")
                st.session_state["last_telemetry"] = rdata.get("telemetry")
                st.session_state["order_confirmation"] = rdata.get("order_confirmation")
                st.session_state["hitl_pending"] = None
                st.session_state["recalled_memories"] = rdata.get("recalled_memories", [])
                st.session_state["pii_redacted_types"] = rdata.get("pii_redacted_types", [])
                st.rerun()
            else:
                st.error(f"Resume Error: {res.text}")

    with col_rej:
        if st.button("❌ Reject Part Order", use_container_width=True):
            res = requests.post(resume_url, json={
                "thread_id": st.session_state["thread_id"],
                "approved": False,
                "deployment_mode": deployment_mode,
                "model_name": model_name,
            })
            if res.status_code == 200:
                rdata = res.json()
                st.session_state["last_plan"] = rdata.get("diagnostic_plan")
                st.session_state["last_telemetry"] = rdata.get("telemetry")
                st.session_state["order_confirmation"] = rdata.get("order_confirmation")
                st.session_state["hitl_pending"] = None
                st.session_state["recalled_memories"] = rdata.get("recalled_memories", [])
                st.session_state["pii_redacted_types"] = rdata.get("pii_redacted_types", [])
                st.rerun()
            else:
                st.error(f"Resume Error: {res.text}")

# Display Order Receipt if approved
order = st.session_state.get("order_confirmation")
if order and order.get("success"):
    st.success(
        f"📦 **Purchase Order #{order.get('order_id')} Confirmed:** "
        f"{order.get('part_name')} (`{order.get('part_number')}`) — "
        f"`{order.get('status')}` (${order.get('total_cost_usd', 0):.2f})"
    )

redacted = st.session_state.get("pii_redacted_types") or []
if redacted:
    st.info(f"🔒 **Privacy Shield Active:** Redacted sensitive customer data ({', '.join(redacted)}) before AI & cloud processing.")

memories = st.session_state.get("recalled_memories") or []
if memories:
    with st.expander(f"🧠 Long-Term Shop Memories Recalled ({len(memories)})", expanded=True):
        for m in memories:
            st.markdown(f"- {m}")

# Display Verified Plan and Telemetry Banner (persists across reruns)
if st.session_state.get("last_plan"):
    st.subheader("📋 Verified Diagnostic Plan")
    st.markdown(st.session_state["last_plan"])

    t = st.session_state.get("last_telemetry", {})
    u = t.get("token_usage", {})
    c1, c2, c3 = st.columns(3)
    c1.info(f"🪙 **Tokens**: {u.get('total_tokens', 0):,}")
    c2.info(f"💰 **Est. Cost**: ${u.get('estimated_cost_usd', 0.0):.5f}" if deployment_mode == "CLOUD" else "💰 **Est. Cost**: $0.0000 (Local)")
    c3.info(f"⚡ **Total Time**: {t.get('total_latency_ms', 0):.0f} ms")

    # Phase 7: Technician Feedback Loop (4-space indent: inside 'if st.session_state.get("last_plan"):')
    st.divider()
    st.markdown("#### 🧑‍🔧 Rate This Diagnostic Plan")
    feedback_url = st.session_state.get("last_api_url", "http://localhost:8000/diagnose").replace("/diagnose", "/feedback")
    fb_comment = st.text_input("Technician Notes (Optional)", placeholder="e.g. Torque spec matched OEM manual", key="fb_comment_input")
    col_up, col_down = st.columns(2)

    with col_up:
        if st.button("👍 Accurate & Helpful", use_container_width=True):
            if st.session_state.get("thread_id"):
                fr = requests.post(feedback_url, json={"thread_id": st.session_state["thread_id"], "rating": 1, "comment": fb_comment}, timeout=5)
                if fr.status_code == 200:
                    st.session_state["feedback_submitted"] = "👍 Saved to Audit Ledger!"
                    st.rerun()

    with col_down:
        if st.button("👎 Needs Correction", use_container_width=True):
            if st.session_state.get("thread_id"):
                fr = requests.post(feedback_url, json={"thread_id": st.session_state["thread_id"], "rating": 0, "comment": fb_comment}, timeout=5)
                if fr.status_code == 200:
                    st.session_state["feedback_submitted"] = "👎 Logged for Review!"
                    st.rerun()

    if st.session_state.get("feedback_submitted"):
        st.success(st.session_state["feedback_submitted"])

# Phase 7: Governance & Immutable SHA-256 Audit Ledger Viewer (0-space indent: always visible)
st.divider()
with st.expander("🛡️ Enterprise Governance & Immutable Audit Trail", expanded=False):
    audit_url = st.session_state.get("last_api_url", "http://localhost:8000/diagnose").replace("/diagnose", "/audit")
    if st.button("🔍 Verify SHA-256 Chain & Load Audit Logs"):
        try:
            ar = requests.get(audit_url, timeout=5)
            if ar.status_code == 200:
                adata = ar.json()
                if adata.get("chain_valid"):
                    st.success(f"🟢 SHA-256 Audit Chain Intact ({adata.get('total_records', 0)} records verified, 0 tampered)")
                else:
                    st.error(f"🔴 Tampering Detected on Audit IDs: {adata.get('tampered_ids')}")
                recs = adata.get("records", [])
                if recs:
                    st.dataframe(
                        [
                            {
                                "ID": r["audit_id"],
                                "Event": r["event_type"],
                                "Vehicle": r["vehicle_info"],
                                "DTC": r["dtc_code"],
                                "Score": f"{r['critic_score']}/10",
                                "HITL": r["hitl_status"],
                                "Part": r["part_ordered"],
                                "PII Masked": r["pii_redacted_types"],
                                "Feedback": "👍" if r["feedback_rating"] == 1 else ("👎" if r["feedback_rating"] == 0 else "—"),
                                "SHA-256": r["record_hash"][:12] + "...",
                            }
                            for r in recs
                        ],
                        use_container_width=True,
                    )
                    st.session_state["audit_payload"] = adata
            else:
                st.error(f"Audit API Error: {ar.text}")
        except Exception as ex:
            st.error(f"Could not connect to audit endpoint: {ex}")

        adata = st.session_state.get("audit_payload")
        if adata and adata.get("records"):
            recs = adata["records"]
            trace_options = {
                f"Audit #{r['audit_id']} | {r['event_type']} | {r['vehicle_info']} ({r['dtc_code']})": r
                for r in recs
            }
            selected_audit = st.selectbox("🔎 Inspect Node-by-Node Input & Output Trace:", list(trace_options.keys()))
            chosen = trace_options[selected_audit]
            node_trace = chosen.get("node_trace") or []
            if node_trace:
                for step in node_trace:
                    with st.expander(f"Step {step['step']}: {step['node']} ({step['latency_ms']} ms)", expanded=False):
                        st.markdown("**Inputs:**")
                        st.json(step.get("inputs", {}))
                        st.markdown("**Outputs:**")
                        st.json(step.get("outputs", {}))
            else:
                st.caption("No node-level trace stored for this entry.")