# FORGEAI — Intelligent Agent Factory
**Explore. Engineer. Evaluate. Evolve.**

ForgeAI is an autonomous **AI Agent Factory** built with **Python, Streamlit, LangChain, and FastAPI**. Given a one-paragraph natural-language brief and a set of knowledge documents (`PDF`, `DOCX`, `TXT`, `CSV`), ForgeAI interviews the requester, verifies document groundability, generates a declarative agent configuration, auto-creates evaluation test cases, scores the agent with an anti-bias judge, runs a targeted Critic–Optimizer loop, and ships an honest, evidence-based quality report alongside a runnable agent console.

---

## Core Architecture & Pipeline

ForgeAI executes an **8-stage autonomous pipeline** ([orchestrator.py](backend/app/modules/orchestrator.py)):

1. **Intake Interviewer** (`backend/app/modules/intake_interviewer.py`) — Inspects the mission brief and uploaded documents, asks up to 5 dynamic clarifying questions, and synthesizes `requirements.json` (scope, audience, tone, must-answer topics, must-refuse topics, required tools, missing info).
2. **Document Intelligence** (`backend/app/modules/document_processor.py`, `backend/app/services/vector_store.py`) — Extracts and cleans text from PDF, DOCX, TXT, and CSV files, splits into metadata-preserving LangChain chunks, and builds a cached hybrid dense (SentenceTransformers / FAISS) + TF-IDF index.
3. **Groundability Guard** (`backend/app/modules/groundability_guard.py`) — Audits every requirement against retrieved document chunks (`supported`, `partially_supported`, `unsupported`) and flags unsupported gaps before generation.
4. **Agent Generator** (`backend/app/modules/agent_generator.py`) — Produces a declarative `agent_definition.json` with system prompt, chunking/retrieval parameters (`top_k` 3–5), output contract, refusal policy, and selective tool attachment.
5. **Evaluation Generator** (`backend/app/modules/eval_generator.py`) — Dynamically generates and caches **10 evaluation test cases** (`5 answerable`, `2 out_of_scope`, `2 multi_document`, `1 ambiguous`) saved as `eval_dataset.json`.
6. **Automated Judge** (`backend/app/modules/evaluator.py`) — Scores groundedness, factual correctness, citation accuracy, and refusal correctness using deterministic checks combined with an anti-bias LLM-as-judge (verbosity, position, and self-preference guards). Never fabricates scores if the judge is unavailable.
7. **Critic–Optimizer Loop** (`backend/app/modules/critic_optimizer.py`) — Classifies failures (`retrieval_miss`, `prompt_defect`, `hallucination`, `wrong_refusal`), applies targeted surgical modifications (max 3 iterations), re-tests failed cases first, and runs a final verification pass across all 10 cases (`iteration_logs.json`).
8. **Honest Quality Report & Runtime** (`backend/app/modules/report_generator.py`, `backend/app/agents/agent_runtime.py`) — Generates `report.json` and `scorecard.json` with telemetry (`api_calls`, `total_tokens`, `total_latency_ms`), remaining failures, and known limitations, and deploys the agent to the **Agent Console**.

---

## Tool Registry

Located in `backend/app/tools/tool_registry.py` — tools are attached **only** when required by the brief and documents:

| Tool | Purpose |
|---|---|
| `csv_lookup` | Searches structured rows in uploaded CSV catalogues/tables |
| `calculator` | Safe AST-based arithmetic evaluator |
| `public_http_api` | Keyless Open-Meteo HTTP API client for marine/weather data |
| `current_date` | Current UTC date, day of week, and ISO timestamp |

Supports native tool calling (`tool_choice="auto"`) with automatic JSON-router fallback.

---

## LLM Provider Configuration

Configured via `.env` ([.env.example](.env.example)) and `backend/app/services/llm_client.py`:
- **Primary LLM**: **Groq API** (`openai/gpt-oss-120b`)
- **Fallback LLM**: **Google Gemini API** (`gemini-3.8-flash`) with exponential backoff on transient `503` / `429` errors and automatic JSON retry/fallback.

---

## Streamlit Interface (`app.py` & `frontend/`)

Deep-ocean themed Streamlit command center with a permanent left sidebar and 9 integrated views:
- **Dashboard** — Hero sonar scope, live SQLite metrics, Plotly performance trajectory, and latest scorecard.
- **Agent Studio** — Mission brief, multi-format document upload, live Mission Preview, and dynamic Intake Interviewer.
- **Mission Control** — Real-time 8-stage pipeline status, execution logs, and error tracking.
- **DeepScan Lab** — Pass/fail donut, iteration line chart, failure category bar chart, and Case Inspector.
- **Agent Fleet** — Generated agent cards with configuration inspector and JSON download.
- **Agent Console** — Generic chat runtime with source citations, tool badges, and retrieved evidence panel.
- **Mission Debrief** — Honest quality assessment, Groundability Guard summary, optimization logs, and artifact downloads.
- **Run History** — Audit log of all factory executions.
- **Settings** — Primary/fallback model and retrieval configuration (API keys remain server-side in `.env`).

---

## Project Structure

```text
ForgeAi/
├── app.py                     # Streamlit entry point
├── .streamlit/config.toml     # Streamlit theme & server config
├── frontend/                  # Streamlit UI pages, components, styles & assets
├── backend/
│   ├── app/
│   │   ├── agents/            # Generic agent runtime
│   │   ├── api/               # FastAPI REST endpoints
│   │   ├── models/            # Pydantic schemas
│   │   ├── modules/           # 8-stage factory pipeline modules
│   │   ├── prompts/           # Committed factory & judge prompts
│   │   ├── services/          # SQLite DB, LangChain LLM client, hybrid vector store
│   │   └── tools/             # 4-tool registry
│   └── cli.py                 # Unattended & interactive CLI runner
├── data/demos/                # HR Policy & Ship-Spares demo document generators
├── artifacts/runs/            # Persisted run artifacts & demo outputs
├── tests/                     # Automated pytest suite
├── Dockerfile                 # Containerized Streamlit deployment
├── render.yaml                # Render deployment blueprint
└── requirements.txt
```

---

## Quickstart

### 1. Install Dependencies & Configure Environment
```powershell
pip install -r requirements.txt
Copy-Item .env.example .env
# Add your GROQ_API_KEY and GEMINI_API_KEY to .env
```

### 2. Run the Streamlit App
```powershell
streamlit run app.py
```
Open **http://localhost:8501**.

### 3. Optional CLI & FastAPI Server
```powershell
# Unattended / interactive CLI runner
python -m backend.cli --name "HR Policy Assistant" --brief "Answer employee questions about HR policies." --docs data/demos/hr_assistant --category "HR Policy" --interactive --chat

# Optional FastAPI server
python -m uvicorn backend.app.main:app --port 8000
```

### 4. Run Automated Tests
```powershell
python -m pytest tests/test_forgeai_backend.py -v
```

---

## Deployment

- **Docker**:
  ```bash
  docker build -t forgeai .
  docker run -p 8501:8501 -e GROQ_API_KEY=... -e GEMINI_API_KEY=... forgeai
  ```
- **Render**: Connect this repository and deploy via [render.yaml](render.yaml) (set `GROQ_API_KEY` and `GEMINI_API_KEY` in Render environment variables).
