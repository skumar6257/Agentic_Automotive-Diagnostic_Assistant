# 🚗 Agentic Automotive Diagnostic Assistant

An enterprise-grade, dual-mode (**Cloud & 100% Offline Edge**) multi-agent AI platform for automotive diagnostics. Built with **LangGraph**, **LlamaIndex**, **Model Context Protocol (MCP)**, **Mem0**, **Ragas**, and **SHA-256 Tamper-Evident Governance**.

---

## ✨ Key Features

*   **Dual-Mode Architecture**: Run completely offline on local CPU/GPUs (using vLLM/Ollama), or seamlessly switch to Google Cloud Serverless (Vertex AI / Gemini).
*   **Agentic Workflow**: Powered by LangGraph to orchestrate Planning, Retrieval, and Diagnostic Formulation agents.
* **🔍 Advanced Hybrid RAG:**
  * **Semantic Complexity Router:** Dynamically routes conceptual queries (`SIMPLE`) to a fast-tier model (`Gemini 1.5 Flash` / `Llama 3.2`) and active faults (`COMPLEX`) to full Graph + Vector RAG.
  * **HyDE Query Expansion:** Synthesizes hypothetical OEM workshop excerpts before dense vector search.
  * **Two-Stage Retrieval & Re-Ranking:** Recalls Top 50 Qdrant chunks and re-ranks with Cross-Encoder (`ms-marco-MiniLM-L-6-v2`) to Top 3.
  * **Graph Topology (LlamaIndex):** Uses `Neo4jPropertyGraphStore` to traverse `DTC -> Part -> Subsystem` relationships.
* **🤝 Multi-Agent Supervisor Collaboration :** Shop Foreman `Supervisor` triages faults (`ELECTRICAL`, `MECHANICAL`, or `BOTH`) to specialized sub-agents, merged by a `Master Synthesizer`, graded on a 1–10 rubric by the `Critique Inspector` ($\ge 8$ to pass, with DuckDuckGo `ddgs` web search fallback), and audited via isolated `<thought>` ReAct blocks.
*   **Cost-Optimized Context**: Utilizes Google Vertex AI (Gemini 2.5 Pro) with Vertex AI Context (KV) Caching to load massive OEM workshop manuals into memory once, drastically reducing per-query token costs and latency.
*   **Dynamic LLM Selection**: Switch instantly between Vertex AI models (e.g. Gemini 2.5 Pro, Gemini 1.5 Flash) directly from the Streamlit UI with zero infrastructure redeployment.
*   **Enterprise Safety Guardrails**: Integrated NeMo Guardrails intercept and block unsafe DIY advice (e.g., high-voltage EV battery handling without proper PPE).
*   **Microservices & Managed Cloud**: A decoupled FastAPI backend, Streamlit frontend, and fully managed cloud databases (Neo4j AuraDB & Qdrant Cloud).
* **📊 Observability & Token Economics (Phase 1):** End-to-end LangSmith tracing, per-node millisecond latency profiling (`timed_node`), real-time token interception (`usage_metadata`), and dynamic USD/local cost calculation in FastAPI & Streamlit.
* **🔌 MCP Tool Calling & HITL Authorization:** Standardized `stdio` JSON-RPC MCP servers for **SQLite Parts Inventory** (`parts_inventory_server.py`) and **Live Ambient Weather** (`weather_server.py`). High-value (`>= $100`) or out-of-stock part orders trigger a **LangGraph `interrupt()`** pause for technician Approve/Reject authorization in Streamlit.
* **🧠 Persistent Agentic Memory:** Disk-backed `SqliteSaver` checkpointer (`/threads` multi-day session resume surviving server restarts) paired with **Mem0** long-term semantic memory (`memory_recall` & `memory_store`) for technician preferences and vehicle repair history.
* **🧪 Automated LLMOps Harness:** 12-case `.jsonl` Golden Dataset (`COMPLEX`, `SIMPLE`, `UNSAFE`), Ragas + behavioral evaluator (`eval/evaluate.py`), deterministic `pytest` regression suite (`tests/`), and GitHub Actions CI/CD quality gate (`.github/workflows/llmops_gate.yml`).
* **🛡️ Enterprise AI Governance & Audit Trails:** Perimeter PII & ISO-3779 VIN Privacy Shield (`infra/privacy.py`), tamper-evident **SHA-256 hash-chained SQLite Audit Ledger** capturing per-node Inputs/Outputs (`infra/audit.py`), and technician 👍/👎 feedback loop.
* **⚡ Production Reliability & Dual-Loop Self-Evolution (Phase 8):** Strict **Pydantic Structured Outputs** (`agents/schemas.py`), **parallel fan-out specialists** with live **SSE token/step streaming** (`/diagnose/stream`), instant zero-weight **Self-Evolution** (`agents/self_evolution.py`), and automated **ChatML SFT / DPO Dataset Distillation & LoRA Training** (`training/`).

---

## 🖥️ UI Showcase (Switchable Side-by-Side Galleries)

Expand either section below to switch between the **Latest Enterprise UI (Phases 1–7)** and the **Earlier UI**:

<details open>
<summary><strong>✨ Latest Enterprise UI — Phases 1–7 (Click to Collapse / Switch)</strong></summary>

<br/>

<table>
  <tr>
    <td width="50%" align="center">
      <img src="assets/Newer_UI_Page1.png" alt="Technician Input & Mem0 Profile"/><br/>
      <sub><b>1. Diagnostic Input Form & Mem0 Profile</b> — Vehicle, DTC, Shop City (Weather MCP), Technician ID & Preferences.</sub>
    </td>
    <td width="50%" align="center">
      <img src="assets/Newer_UI_Page2.png" alt="HITL Authorization & Privacy Shield"/><br/>
      <sub><b>2. HITL Gate & Privacy Shield</b> — Workflow pauses for technician sign-off on high-value parts (<code>FUEL-INJ-23250</code>) while masking PII.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="assets/Newer_UI_Page3.png" alt="Privacy Banner & Mem0 Memory Recall"/><br/>
      <sub><b>3. Privacy Banner & Mem0 Semantic Recall</b> — Displays masked PII types, recalled cross-visit memories, and Critique quality score (8/10).</sub>
    </td>
    <td width="50%" align="center">
      <img src="assets/Newer_UI_Page4.png" alt="Verified 3-Phase Diagnostic Plan"/><br/>
      <sub><b>4. Phase 1 Rapid Checks</b> — Synthesized Electrical + Mechanical steps grounded in OEM manuals and Neo4j topology.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="assets/Newer_UI_Page5.png" alt="Phase 2 Teardown & Torque Preference"/><br/>
      <sub><b>5. Phase 2 Teardown & Torque Specs</b> — Applies recalled technician metric preference (<code>24 Nm</code>) alongside OEM procedures.</sub>
    </td>
    <td width="50%" align="center">
      <img src="assets/Newer_UI_Page6.png" alt="Phase 3 Verification & HITL Receipt"/><br/>
      <sub><b>6. Phase 3 Verification & HITL Status</b> — Final drive-cycle validation and clean handling of declined part reservations.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="assets/Newer_UI_Page7.png" alt="Telemetry Summary & Rating Controls"/><br/>
      <sub><b>7. Telemetry Summary & Rating Bar</b> — Real-time token count, cost ($0.0000 offline), total latency, and 👍/👎 feedback controls.</sub>
    </td>
    <td width="50%" align="center">
      <img src="assets/Newer_UI_Page8.png" alt="Feedback Saved to Audit Ledger"/><br/>
      <sub><b>8. Technician Feedback Saved</b> — Logs technician comments and 👍/👎 ratings without breaking the SHA-256 chain.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="assets/Newer_UI_Page9.png" alt="SHA-256 Immutable Audit Ledger"/><br/>
      <sub><b>9. Immutable SHA-256 Audit Ledger</b> — Verifies hash-chain integrity (0 tampered) across HITL pauses, PII redactions, and ratings.</sub>
    </td>
    <td width="50%" align="center">
      <img src="assets/Newer_UI_Page10.png" alt="Node-by-Node Trace Overview"/><br/>
      <sub><b>10. Node-by-Node Trace Selector</b> — Step-by-step execution timeline with exact millisecond latency per agent.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="assets/Newer_UI_Page11.png" alt="Forensic Node Inputs and Outputs"/><br/>
      <sub><b>11. Forensic Node Inputs & Outputs</b> — Inspect masked inputs (<code>[REDACTED_EMAIL]</code>) and exact outputs for every node.</sub>
    </td>
    <td width="50%" align="center">
      <img src="assets/Newer_UI_Page12.png" alt="Sidebar Telemetry & Latency Breakdown"/><br/>
      <sub><b>12. Sidebar Token Economics & Latency Breakdown</b> — Prompt vs output token split, cost, and expandable node timings.</sub>
    </td>
  </tr>
</table>

</details>

<details>
<summary><strong>🕰️ Earlier UI — Phases 1–2 Baseline (Click to Expand / Switch)</strong></summary>

<br/>

<table>
  <tr>
    <td width="50%" align="center">
      <img src="assets/New_UI_Page1.png" alt="Earlier Technician Input"/><br/>
      <sub><b>1. Earlier Technician Input</b></sub>
    </td>
    <td width="50%" align="center">
      <img src="assets/New_UI_Page2.png" alt="Earlier Diagnostic Reasoning"/><br/>
      <sub><b>2. Earlier Diagnostic Reasoning</b></sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="assets/New_UI_Page3.png" alt="Earlier Retrieved Context"/><br/>
      <sub><b>3. Earlier Retrieved Context</b></sub>
    </td>
    <td width="50%" align="center">
      <img src="assets/New_UI_Page4.png" alt="Earlier LLM Observability"/><br/>
      <sub><b>4. Earlier LLM Observability</b></sub>
    </td>
  </tr>
</table>

</details>

---

## 🏗 Architecture (Dual-Mode)

This application uses `InfraFactory` (`infra/factory.py`) and dual-tier routing (`tier="reasoning"` vs `tier="fast"`) to switch cleanly between two deployment modes via a single environment variable (`DEPLOYMENT_MODE`):

1. **CLOUD Mode (Managed):** Uses Google Vertex AI (Gemini 2.5 Pro, 1.5 Flash), Neo4j AuraDB, and Qdrant Cloud. Designed for high scalability, speed, and serverless enterprise deployments.

2. **OFFLINE Mode (Edge / CPU-Friendly):** Uses local HuggingFace CPU embeddings, local Qdrant, Neo4j Docker, and Ollama (`llama3.1`). **The system automatically detects if a GPU is missing and falls back to CPU-compatible models, meaning this entire enterprise application can run 100% offline on a standard laptop CPU!**
---

## 🛠️ Setup & Installation
### Prerequisites
- Python 3.10+
- Docker & Docker Compose (for local database stacks)
- `gcloud` CLI & Terraform (for cloud deployment)

### 1. Project Initialization
Clone the repository:
```bash
git clone https://github.com/skumar6257/Agentic_Automotive-Diagnostic_Assistant
cd Agentic_Automotive-Diagnostic_Assistant
```
Set up a Python Virtual Environment:
```bash
python -m venv venv
# On Windows:
.\venv\Scripts\activate
# On Mac/Linux:
source venv/bin/activate
```
Install dependencies:
```bash
pip install -r requirements.txt
```
### 2. Environment Configuration
Copy the environment template and configure your deployment mode:
```bash
cp .env.example .env
```
*Open `.env` and fill in your API keys, local URLs, and Cloud Endpoints. Set `DEPLOYMENT_MODE=OFFLINE` for local runs, and `LANGCHAIN_TRACING_V2=false` if running completely offline without a LangSmith key.*

### 3. Start Local Databases (Offline Mode)
Spin up the local Neo4j graph database using Docker Compose:
```bash
docker-compose up -d
```

### 4. Data Ingestion Pipeline
Before the AI Agents can run, we must fetch real-world automotive data and ingest it into our databases.
**Step 4a: Fetch Raw Data**
Downloads real OBD-II DTC codes and TSBs from the NHTSA API.
```bash
python data/fetch_real_data.py
```
**Step 4b: Vector Database Ingestion (Unstructured Text)**
Chunks the repair manuals and TSBs, generates embeddings, and saves the Vector DB to disk.
```bash
python index/vector_ingest.py
```
**Step 4c: Graph Database Ingestion (Topological Data)**
Parses the structured DTC codes into Neo4j nodes (DTC -> Part -> Subsystem).
```bash
python index/graph_ingest.py
```

### 5. Enterprise Guardrails & Context Caching 
This application includes enterprise-grade guardrails and context caching to ensure safe and cheap inference.

**Safety Guardrails (NeMo):**
The system intercepts user queries using NVIDIA NeMo Guardrails. 
To modify safety rules (e.g., preventing high-voltage or emissions bypass advice), edit the Colang file:
`config/guardrails/safety.co`
*(Note: To run NeMo efficiently on CPUs without LLM latency, it is configured in `embeddings_only: True` mode in `config.yml`.)*

**KV Context Caching:**
- **CLOUD Mode:** If using Google Vertex AI (`DEPLOYMENT_MODE=CLOUD`), massive OEM manuals are cached using `infra/cache_manager.py` to drastically reduce token costs.
- **OFFLINE Mode (GPU):** If deploying locally with an NVIDIA GPU, install vLLM via pip (`pip install vllm`). Start your inference engine with Prompt Caching enabled:
  ```bash
  pip install vllm
  ```
  
  ```bash
  python -m vllm.entrypoints.openai.api_server --model meta-llama/Meta-Llama-3-8B-Instruct --enable-prefix-caching
  ```

**LLM Observability & LangSmith Tracing**
The application supports end-to-end tracing via **LangSmith** for both Cloud (Vertex AI) and Offline (Ollama/vLLM) modes:

1. Create a free account at [smith.langchain.com](https://smith.langchain.com). Create a project dashboard, and generate an API key.
2. In `.env`, enable tracing:
   ```dotenv
   LANGCHAIN_TRACING_V2=true
   LANGCHAIN_ENDPOINT=https://api.smith.langchain.com
   LANGCHAIN_API_KEY=lsv2_pt_your_actual_key_here
   LANGCHAIN_PROJECT=agentic-automotive-diagnostic
   ```
3. If running completely offline or without an API key, keep `LANGCHAIN_TRACING_V2=false`. The application automatically detects this and avoids making external network requests.

### 6. Running the Application (FastAPI & Streamlit UI)
If you are running in OFFLINE mode on a CPU, you must start your local LLM engine first:
1. Install [Ollama](https://ollama.com/) (If not available)
2. Open a terminal and run: `ollama run llama3.1` `ollama run llama3.2`

This application features a full microservices architecture (FastAPI backend + Streamlit frontend).
**Terminal 1 (Backend API):**
```bash
uvicorn backend.api.main:app --host 0.0.0.0 --port 8000 --reload
```

**Terminal 2 (Frontend UI):**
```bash
streamlit run frontend/app.py
```

### 7. ☁️ Running in the CLOUD (Google Cloud Platform)
*Leverages Google Cloud Run, Vertex AI, and managed cloud databases for infinite scalability.*

**1. Deploy the Backend Infrastructure:** For detailed instructions on how to build the Docker image, configure IAM permissions, and run Terraform, please read the [Cloud Deployment Guide](README_CLOUD.md).

**2. Start the Frontend UI (Local):**
```bash
streamlit run frontend/app.py
```

*Go to the UI and ensure the toggle is set to CLOUD. The frontend will automatically route requests to your live Serverless endpoint!*

### 8. LLMOps Evaluation & Regression Tests
To mathematically evaluate the quality of the LLM responses (Faithfulness, Context Precision, Answer Relevancy), we utilize the **Ragas** framework. 
Run the evaluation script:
```bash
# Validate 12-case Golden Dataset (.jsonl)
python -m eval.dataset_loader

# Run fast behavioral evaluation (Simple fast-path cases)
python -m eval.evaluate --category SIMPLE --limit 2 --skip-ragas

# Run full Ragas + Behavioral evaluation on Complex RAG cases
python -m eval.evaluate --category COMPLEX --limit 2

# Run fast deterministic CI/CD regression suite (12 tests across Phases 1-8)
pytest tests/ -v
```

### 9. 🎓 Dual-Loop Self-Evolution & Model Distillation (Phase 8)
Instead of risky live weight updates on every chat, the platform combines two complementary learning loops:

1. **Instant Experiential Loop (No Weight Changes):** Whenever a technician submits 👍/👎 via `POST /feedback`, `agents/self_evolution.py` writes `EXEMPLAR` (👍) or `CORRECTION` (👎) lessons into SQLite (`data/processed/self_evolution.db`). On the very next run, `memory_recall_agent` injects those rules ahead of Mem0 memories into the prompt context.
2. **Offline Batch Distillation Loop (SFT + DPO LoRA):** Mines sanitized Phase 5 `SqliteSaver` checkpoints and Phase 7 `audit_ledger.db` records (already redacted by the Privacy Shield) into ChatML `sft_dataset.jsonl`, DPO `dpo_dataset.jsonl` preference pairs, and a local Ollama `Modelfile`.

```bash
# 1. Export SFT (ChatML) & DPO preference datasets from verified checkpoints/audit ledger
python -m training.dataset_exporter

# 2. Verify dataset volume, schemas & Ollama Modelfile generation without training
python -m training.distill_lora --mode sft --dry-run

# 3. Optional GPU LoRA training (install training extras in a dedicated/GPU environment)
pip install -r requirements-train.txt
python -m training.distill_lora --mode sft --min-samples 25

# 4. Optional CPU proof-of-concept FP32 LoRA on a small model (slow; 4-bit QLoRA needs CUDA)
python -m training.distill_lora --mode sft --min-samples 1 --allow-cpu --base-model Qwen/Qwen2.5-0.5B-Instruct
```
*(Always re-run `python -m eval.evaluate` and `pytest tests/ -v` to verify no regressions before promoting any distilled adapter via the generated `Modelfile`.)*

---

## 📂 Project Structure

- `agents/` — LangGraph agent nodes (`guardrail.py`, `schemas.py`, `router.py`, `retrievers.py`, `hyde.py`, `reranker.py`, `mcp_tools.py`, `memory.py`, `self_evolution.py`, `supervisor.py`, `specialists.py`, `planner.py`, `search.py`, `thought_parser.py`).
- `mcp_servers/` — Standardized MCP `stdio` JSON-RPC bridge (`client.py`), SQLite Parts Inventory server (`parts_inventory_server.py`), and Ambient Weather server (`weather_server.py`).
- `graph/` — `DiagnosticState` schema with `Annotated` merge reducers (`state.py`) and LangGraph state machine + `SqliteSaver` checkpointer + per-node trace profiler (`workflow.py`).
- `backend/` — FastAPI gateway (`/diagnose`, `/diagnose/stream`, `/diagnose/resume`, `/threads`, `/threads/{thread_id}`, `/feedback`, `/audit`).
- `frontend/` — Streamlit UI with live SSE streaming progress, Telemetry sidebar, Saved Session Loader, HITL Approve/Reject controls, Mem0 memory view, and SHA-256 Audit Ledger inspector.
- `infra/` — `InfraFactory`, KV Cache manager, Token Cost calculator, PII/VIN Privacy Shield (`privacy.py`), and SHA-256 Audit Ledger (`audit.py`).
- `training/` — Offline distillation pipeline (`dataset_exporter.py` for ChatML SFT/DPO pairs & `distill_lora.py` for gated LoRA + Ollama `Modelfile` generation), paired with optional `requirements-train.txt`.
- `eval/` — 12-case Golden Dataset (`golden_dataset.jsonl`), validator (`dataset_loader.py`), and Ragas evaluation harness (`evaluate.py`).
- `tests/` — Automated `pytest` regression suite (`test_pipeline_regression.py`).
- `.github/workflows/` — GitHub Actions CI/CD LLMOps Quality Gate (`llmops_gate.yml`).
- `terraform/` — IaC for GCP Cloud Run deployment.

---

## 🔄 Workflow Architecture
```mermaid
flowchart TD
    Client["Technician / Streamlit UI"] --> Privacy["7.1 PII & VIN Privacy Shield (infra/privacy.py)"]
    Privacy --> API["FastAPI Gateway (/diagnose, /diagnose/stream, /diagnose/resume, /threads, /feedback, /audit)"]
    API --> Guard["NeMo Safety Guardrail"]
    Guard -->|Unsafe| Blocked["Safe Refusal Response"]
    Guard -->|Safe| Router{"Semantic Complexity Router"}
    
    Router -->|SIMPLE| Fast["Fast-Path LLM (Flash / Llama 3.2)"] --> Audit
    Router -->|COMPLEX| Graph["LlamaIndex Neo4j PropertyGraph"] --> HyDE["HyDE Expansion"]
    HyDE --> Vector["Qdrant Top-50 Recall"] --> Rerank["Cross-Encoder Top-3 Re-Ranker"]
    Rerank --> MCP["MCP Tool Bridge (Parts SQLite & Weather)"]
    MCP --> Recall["Mem0 + Self-Evolution Recall"] --> Sup{"Shop Foreman Supervisor"}
    
    Sup -->|ELECTRICAL / BOTH Parallel| Elec["Electrical Specialist"]
    Sup -->|MECHANICAL / BOTH Parallel| Mech["Mechanical Specialist"]
    Elec --> Synth["Master Synthesizer"]
    Mech --> Synth
    
    Synth --> Critic{"Quality Critic (1-10 Scale)"}
    Critic -->|Score < 8 & No Web| Web["Web Search Fallback (ddgs)"] --> Synth
    Critic -->|Score >= 8 or Pass 2/2| HITL{"HITL Authorization Gate<br/>(interrupt + SqliteSaver)"}
    
    HITL -->|Approve / Reject| MemStore["Mem0 Semantic Memory Store"] --> Audit["7.2-7.3 SHA-256 Audit Ledger + 👍/👎 Feedback"]
    Audit -->|Phase 8.3 Fast Loop| Recall
    Audit -->|Phase 8.4 Slow Loop| Distill["Offline SFT/DPO Distillation & LoRA (training/)"]
```
