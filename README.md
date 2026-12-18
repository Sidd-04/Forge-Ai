# FORGEAI — Intelligent Agent Factory
**Explore. Engineer. Evaluate. Evolve.**

ForgeAI is an autonomous AI Agent Factory built with **Python + Streamlit + LangChain + FastAPI**. It converts a natural-language mission brief and a collection of knowledge documents (PDF, DOCX, TXT, CSV) into a tested, evaluated, optimized, and runnable AI agent — complete with an honest, evidence-based quality report.

---

## Quickstart

### 1. Configure Environment
```powershell
pip install -r requirements.txt
Copy-Item .env.example .env
# Add GROQ_API_KEY (primary) and GEMINI_API_KEY (fallback) to .env
```

### 2. Launch ForgeAI (Streamlit UI)
```powershell
streamlit run app.py
```
Open **http://localhost:8501**.

### 3. Optional FastAPI Server / CLI
```powershell
# Optional REST API
python -m uvicorn backend.app.main:app --port 8000

# Unattended CLI runner
python -m backend.cli --name "HR Policy Assistant" --brief "Answer HR policy questions." --docs data/demos/hr_assistant --category "HR Policy" --interactive --chat
```

### 4. Run Automated Tests
```powershell
python -m pytest tests/test_forgeai_backend.py -v
```
