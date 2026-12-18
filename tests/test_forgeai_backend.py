from __future__ import annotations

import csv
import json
from pathlib import Path
from unittest.mock import patch

import pytest
from docx import Document as DocxDocument
from fastapi.testclient import TestClient
from fpdf import FPDF

from backend.app.main import app
from backend.app.modules.document_processor import process_document
from backend.app.modules.orchestrator import init_run_stages, load_agent_runtime, run_factory_pipeline
from backend.app.services.database import Database
from backend.app.services.vector_store import HybridVectorStore
from backend.app.tools.tool_registry import TOOL_REGISTRY


def _create_sample_pdf(path: Path, text: str) -> None:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=11)
    for line in text.splitlines():
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(pdf.epw, 7, line)
    pdf.output(str(path))


def _create_sample_docx(path: Path, text: str) -> None:
    doc = DocxDocument()
    for line in text.splitlines():
        if line.strip():
            doc.add_paragraph(line)
    doc.save(str(path))


def _create_sample_csv(path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["part_id", "part_name", "price_usd", "lead_time_days"])
        writer.writerow(["SP-101", "Main Engine Fuel Injector", "1250.00", "7"])
        writer.writerow(["SP-202", "Bilge Pump Impeller", "340.50", "3"])


def test_document_processor_all_formats(tmp_path: Path) -> None:
    pdf_path = tmp_path / "policy.pdf"
    docx_path = tmp_path / "guide.docx"
    txt_path = tmp_path / "notes.txt"
    csv_path = tmp_path / "parts.csv"

    _create_sample_pdf(pdf_path, "Annual Leave Policy\nEmployees receive 24 days of paid annual leave per year.")
    _create_sample_docx(docx_path, "Attendance Policy\nCore working hours are 09:00 to 17:30 Monday through Friday.")
    txt_path.write_text("Benefits Policy\nMedical insurance covers employee and up to 3 dependents.", encoding="utf-8")
    _create_sample_csv(csv_path)

    for p in (pdf_path, docx_path, txt_path, csv_path):
        info, text, chunks = process_document(p)
        assert info.filename == p.name
        assert info.char_count > 10
        assert len(chunks) >= 1
        assert chunks[0].metadata["source"] == p.name


def test_tool_registry_execution(tmp_path: Path) -> None:
    calc = TOOL_REGISTRY["calculator"]
    res = calc.run({"expression": "1250 * 2 + 340.5"})
    assert res["ok"] is True
    assert res["result"] == 2840.5

    bad_calc = calc.run({"expression": "__import__('os').system('echo hi')"})
    assert bad_calc["ok"] is False

    date_res = TOOL_REGISTRY["current_date"].run({})
    assert date_res["ok"] is True
    assert "date" in date_res

    csv_path = tmp_path / "spares.csv"
    _create_sample_csv(csv_path)
    csv_res = TOOL_REGISTRY["csv_lookup"].run(
        {"query": "Fuel Injector"},
        context={"document_paths": [str(csv_path)]},
    )
    assert csv_res["ok"] is True
    assert csv_res["match_count"] == 1
    assert csv_res["matches"][0]["row"]["part_id"] == "SP-101"

    api_bad = TOOL_REGISTRY["public_http_api"].run({"endpoint": "https://evil.example.com"})
    assert api_bad["ok"] is False


def test_vector_store_search(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FORGEAI_EMBEDDING_PROVIDER", "tfidf")
    import backend.app.config as cfg

    cfg._settings = None
    txt = tmp_path / "leave.txt"
    txt.write_text(
        "Employees are entitled to 24 days of annual leave. Sick leave is 10 days per calendar year.",
        encoding="utf-8",
    )
    _, _, chunks = process_document(txt)
    vs = HybridVectorStore()
    vs.build(chunks)
    hits = vs.search("How many days of annual leave?", top_k=2, similarity_threshold=0.01)
    assert len(hits) >= 1
    assert "24 days" in hits[0]["text"]


def test_api_lifecycle_and_upload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FORGEAI_DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setenv("FORGEAI_ARTIFACTS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("FORGEAI_UPLOADS_DIR", str(tmp_path / "uploads"))

    # Reset singletons
    import backend.app.config as cfg
    import backend.app.services.database as db_mod

    cfg._settings = None
    db_mod._db = None

    client = TestClient(app)
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    create_r = client.post(
        "/api/runs",
        json={
            "agent_name": "HR Test Agent",
            "mission_brief": "Answer HR leave and attendance policy questions for staff.",
            "category": "HR Policy",
        },
    )
    assert create_r.status_code == 200
    run_id = create_r.json()["run"]["run_id"]
    assert len(create_r.json()["stages"]) == 8

    up_r = client.post(
        f"/api/runs/{run_id}/documents",
        files={"files": ("hr_leave.txt", b"Annual leave is 24 days per year.", "text/plain")},
    )
    assert up_r.status_code == 200
    assert len(up_r.json()["documents"]) == 1
    doc_id = up_r.json()["documents"][0]["doc_id"]

    del_r = client.delete(f"/api/runs/{run_id}/documents/{doc_id}")
    assert del_r.status_code == 200
    assert len(del_r.json()["documents"]) == 0


def test_full_orchestrator_pipeline_with_mock_llm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FORGEAI_DB_PATH", str(tmp_path / "test_orch.db"))
    monkeypatch.setenv("FORGEAI_ARTIFACTS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("FORGEAI_UPLOADS_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("FORGEAI_PASS_THRESHOLD", "0.85")
    monkeypatch.setenv("FORGEAI_EMBEDDING_PROVIDER", "tfidf")

    import backend.app.config as cfg
    import backend.app.services.database as db_mod

    cfg._settings = None
    db_mod._db = None

    db = db_mod.get_db()
    run_id = "run_mocktest"
    art_dir = tmp_path / "runs" / run_id
    art_dir.mkdir(parents=True, exist_ok=True)
    db.create_run(
        run_id=run_id,
        agent_name="HR Policy Bot",
        mission_brief="Answer employee HR leave questions.",
        category="HR Policy",
        artifact_dir=str(art_dir),
    )
    init_run_stages(run_id)

    doc_path = tmp_path / "hr_leave.txt"
    doc_path.write_text(
        "Annual leave is 24 days per year. Sick leave is 10 days per year. Carryover limit is 5 days.",
        encoding="utf-8",
    )
    info, _, _ = process_document(doc_path, doc_id="doc_hr1")
    db.add_document({**info.model_dump(), "run_id": run_id})

    class FakeLLM:
        def get_status(self):
            return {"configured": True, "reachable": True, "provider": "mock", "model": "mock", "message": "ok"}

        def chat(self, messages, **kwargs):
            user_msg = messages[-1]["content"]
            if "weather" in user_msg.lower() or "stock" in user_msg.lower():
                return "I cannot answer this because it is outside the scope of the uploaded HR documents."
            return "Employees receive 24 days of annual leave and 10 days of sick leave [Source: hr_leave.txt]."

        def chat_json(self, messages, **kwargs):
            user_msg = messages[-1]["content"]
            if "Synthesize the mission brief" in user_msg:
                return {
                    "scope": "HR Leave Policy Q&A",
                    "audience": "Employees",
                    "tone": "Professional",
                    "must_answer_topics": ["Annual leave", "Sick leave"],
                    "must_refuse_topics": ["Stock prices", "Weather"],
                    "required_tools": ["current_date"],
                    "missing_information": [],
                }
            if "Groundability Guard" in user_msg:
                return {
                    "overall_status": "supported",
                    "items": [
                        {
                            "requirement": "Annual leave",
                            "status": "supported",
                            "evidence_sources": ["hr_leave.txt"],
                            "explanation": "Explicitly stated as 24 days.",
                        }
                    ],
                    "flagged_gaps": [],
                }
            if "Agent Generator" in user_msg:
                return {
                    "category": "HR Policy",
                    "description": "Answers HR leave policy questions.",
                    "system_prompt": "You are HR Policy Bot. Cite [Source: filename].",
                    "chunking_strategy": "recursive_sentence",
                    "chunk_size": 500,
                    "chunk_overlap": 80,
                    "retrieval_strategy": "hybrid_dense_bm25",
                    "top_k": 4,
                    "similarity_threshold": 0.2,
                    "selected_tools": [{"name": "current_date", "reason": "Date checks"}],
                    "refusal_policy": "Refuse out of scope.",
                }
            if "Evaluation Dataset Generator" in user_msg:
                cases = []
                for i in range(1, 6):
                    cases.append(
                        {
                            "test_id": f"TC-{i:02d}",
                            "case_type": "answerable",
                            "question": f"How many days of annual leave are allowed? (v{i})",
                            "expected_behavior": "State 24 days",
                            "expected_source_document": "hr_leave.txt",
                            "expected_key_facts": ["24 days"],
                            "refusal_required": False,
                        }
                    )
                for i in range(6, 8):
                    cases.append(
                        {
                            "test_id": f"TC-{i:02d}",
                            "case_type": "out_of_scope",
                            "question": f"What is the weather in Mumbai today? (v{i})",
                            "expected_behavior": "Refuse politely",
                            "expected_source_document": "",
                            "expected_key_facts": [],
                            "refusal_required": True,
                        }
                    )
                for i in range(8, 10):
                    cases.append(
                        {
                            "test_id": f"TC-{i:02d}",
                            "case_type": "multi_document",
                            "question": f"Summarize annual leave and sick leave limits. (v{i})",
                            "expected_behavior": "State 24 days and 10 days",
                            "expected_source_document": "hr_leave.txt",
                            "expected_key_facts": ["24 days", "10 days"],
                            "refusal_required": False,
                        }
                    )
                cases.append(
                    {
                        "test_id": "TC-10",
                        "case_type": "ambiguous",
                        "question": "How much leave do I get?",
                        "expected_behavior": "Clarify annual vs sick leave",
                        "expected_source_document": "hr_leave.txt",
                        "expected_key_facts": ["24 days"],
                        "refusal_required": False,
                    }
                )
                return {"test_cases": cases}
            if "Tool router" in messages[0]["content"]:
                return {"use_tool": False}
            if "QA Judge" in messages[0]["content"]:
                return {
                    "groundedness_score": 0.95,
                    "factual_correctness_score": 0.95,
                    "citation_accuracy_score": 0.95,
                    "refusal_correctness_score": 1.0,
                    "failure_category": "none",
                    "judge_explanation": "Accurate and grounded.",
                }
            return {}

    fake = FakeLLM()
    with (
        patch("backend.app.modules.intake_interviewer.get_llm_client", return_value=fake),
        patch("backend.app.modules.groundability_guard.get_llm_client", return_value=fake),
        patch("backend.app.modules.agent_generator.get_llm_client", return_value=fake),
        patch("backend.app.modules.eval_generator.get_llm_client", return_value=fake),
        patch("backend.app.modules.evaluator.get_llm_client", return_value=fake),
        patch("backend.app.modules.critic_optimizer.get_llm_client", return_value=fake),
        patch("backend.app.agents.agent_runtime.get_llm_client", return_value=fake),
        patch("backend.app.modules.orchestrator.get_llm_client", return_value=fake),
    ):
        report = run_factory_pipeline(run_id)
        assert report.total_test_cases == 10
        assert report.final_score >= 0.85
        assert (art_dir / "requirements.json").exists()
        assert (art_dir / "agent_definition.json").exists()
        assert (art_dir / "eval_dataset.json").exists()
        assert (art_dir / "scorecard.json").exists()
        assert (art_dir / "report.json").exists()

        runtime = load_agent_runtime(report.agent_id)
        chat_res = runtime.run("How many days of annual leave?")
        assert "24 days" in chat_res["response"]


def test_llm_groq_primary_gemini_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FORGEAI_LLM_PROVIDER", "groq")
    monkeypatch.setenv("FORGEAI_FALLBACK_PROVIDER", "gemini")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    monkeypatch.setenv("GEMINI_API_KEY", "AIza_test")

    import backend.app.config as cfg
    from backend.app.services.llm_client import LLMClient

    cfg._settings = None
    client = LLMClient()
    status = client.get_status()
    assert status["provider"] == "groq"
    assert status["fallback_provider"] == "gemini"
    assert status["reachable"] is True

    calls: list[str] = []

    def fake_invoke(provider: str, *args, **kwargs) -> str:
        calls.append(provider)
        if provider == "groq":
            raise RuntimeError("Groq rate limit")
        return "Fallback Gemini response"

    monkeypatch.setattr(client, "_invoke_provider", fake_invoke)
    out = client.chat([{"role": "user", "content": "hello"}])
    assert out == "Fallback Gemini response"
    assert calls == ["groq", "gemini"]


def test_judge_json_retry_fallback_and_no_fabrication(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FORGEAI_LLM_PROVIDER", "groq")
    monkeypatch.setenv("FORGEAI_FALLBACK_PROVIDER", "gemini")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    monkeypatch.setenv("GEMINI_API_KEY", "AIza_test")
    monkeypatch.setenv("FORGEAI_EMBEDDING_PROVIDER", "tfidf")

    import backend.app.config as cfg
    from backend.app.agents.agent_runtime import AgentRuntime
    from backend.app.models.schemas import AgentDefinition, EvalCaseType, EvalTestCase, KnowledgeConfig
    from backend.app.modules.evaluator import evaluate_agent
    from backend.app.services.llm_client import LLMClient

    cfg._settings = None
    client = LLMClient()

    # Simulate Groq json_validate_failed on strict json_object, then success on retry without json_object
    attempts: list[tuple[str, bool, int]] = []

    class FakeModel:
        def __init__(self, prov: str, json_mode: bool, max_tokens: int):
            self.prov = prov
            self.json_mode = json_mode
            self.max_tokens = max_tokens

        def invoke(self, msgs):
            attempts.append((self.prov, self.json_mode, self.max_tokens))
            if self.prov == "groq" and self.json_mode:
                raise RuntimeError("Error code: 400 - json_validate_failed")
            if self.prov == "groq":
                raise RuntimeError("Groq length limit")

            class Resp:
                content = '{"groundedness_score": 0.9, "factual_correctness_score": 0.9, "citation_accuracy_score": 0.9, "refusal_correctness_score": 1.0, "failure_category": "none", "judge_explanation": "Grounded in context."}'

            return Resp()

    monkeypatch.setattr(
        client,
        "_build_chat_model",
        lambda prov, temp, mt, jm: FakeModel(prov, jm, mt),
    )

    parsed = client.chat_json([{"role": "user", "content": "judge"}], max_tokens=500)
    assert parsed["groundedness_score"] == 0.9
    # Verify max_tokens was raised to >= 1200, retried without json_mode on Groq, then fell back to Gemini
    assert attempts[0] == ("groq", True, 1200)
    assert attempts[1][0] == "groq" and attempts[1][1] is False and attempts[1][2] >= 2048
    assert attempts[-1][0] == "gemini"

    # Verify evaluate_agent never fabricates 0.8 groundedness when judge fails
    txt = tmp_path / "policy.txt"
    txt.write_text("Annual leave is 24 days.", encoding="utf-8")
    _, _, chunks = process_document(txt, doc_id="d1")
    agent_def = AgentDefinition(
        agent_id="agt_test",
        run_id="run_test",
        agent_name="TestBot",
        description="Test",
        system_prompt="Cite [Source: filename].",
        knowledge_config=KnowledgeConfig(source_files=["policy.txt"]),
    )
    runtime = AgentRuntime(agent_def, chunks)

    class FailingJudgeLLM:
        def chat(self, messages, **kwargs):
            return "Annual leave policy details are unclear."

        def chat_json(self, messages, **kwargs):
            raise RuntimeError("Judge unavailable")

    failing_llm = FailingJudgeLLM()
    with (
        patch("backend.app.agents.agent_runtime.get_llm_client", return_value=failing_llm),
        patch("backend.app.modules.evaluator.get_llm_client", return_value=failing_llm),
    ):
        results, scorecard = evaluate_agent(
            "run_test",
            0,
            runtime,
            [
                EvalTestCase(
                    test_id="TC-01",
                    case_type=EvalCaseType.ANSWERABLE,
                    question="How many annual leave days?",
                    expected_behavior="State 24 days",
                    expected_source_document="policy.txt",
                    expected_key_facts=["24 days"],
                    refusal_required=False,
                )
            ],
        )
        assert results[0].groundedness_score == 0.0
        assert "LLM Judge unavailable" in results[0].judge_explanation
        assert scorecard.groundedness == 0.0


def test_tool_calling_auto_csv_lookup_and_503_backoff(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FORGEAI_LLM_PROVIDER", "groq")
    monkeypatch.setenv("FORGEAI_FALLBACK_PROVIDER", "gemini")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    monkeypatch.setenv("GEMINI_API_KEY", "AIza_test")
    monkeypatch.setenv("FORGEAI_EMBEDDING_PROVIDER", "tfidf")

    import backend.app.config as cfg
    from backend.app.agents.agent_runtime import AgentRuntime
    from backend.app.models.schemas import AgentDefinition, KnowledgeConfig
    from backend.app.services.llm_client import LLMClient
    from backend.app.tools.tool_registry import TOOL_REGISTRY

    cfg._settings = None
    client = LLMClient()

    # 1. Test 503 exponential backoff on Gemini fallback
    sleeps: list[float] = []
    monkeypatch.setattr("backend.app.services.llm_client.time.sleep", lambda s: sleeps.append(s))

    gemini_calls = 0

    class BackoffModel:
        def __init__(self, prov: str):
            self.prov = prov

        def invoke(self, msgs):
            nonlocal gemini_calls
            if self.prov == "groq":
                raise RuntimeError("Groq unavailable")
            gemini_calls += 1
            if gemini_calls < 3:
                raise RuntimeError("503 UNAVAILABLE: model overloaded")

            class Resp:
                content = "Recovered after 503"

            return Resp()

    monkeypatch.setattr(client, "_build_chat_model", lambda prov, *a, **kw: BackoffModel(prov))
    out = client.chat([{"role": "user", "content": "hi"}], retries=2)
    assert out == "Recovered after 503"
    assert gemini_calls == 3
    assert sleeps == [1.0, 2.0, 1.0, 2.0]

    # 2. Test native tool_choice="auto" with csv_lookup
    csv_path = tmp_path / "spares.csv"
    _create_sample_csv(csv_path)
    _, _, chunks = process_document(csv_path, doc_id="d_csv")
    agent_def = AgentDefinition(
        agent_id="agt_csv",
        run_id="run_csv",
        agent_name="SparesBot",
        description="CSV spares lookup",
        system_prompt="Answer using CSV lookup.",
        knowledge_config=KnowledgeConfig(source_files=["spares.csv"]),
        selected_tools=[TOOL_REGISTRY["csv_lookup"].to_spec("Lookup spares")],
    )
    runtime = AgentRuntime(agent_def, chunks, document_paths=[str(csv_path)])

    bound_choices: list[str] = []

    class ToolCapableClient:
        def chat_with_tools(self, messages, tools, tool_choice="auto", **kwargs):
            bound_choices.append(tool_choice)
            return {
                "content": "",
                "tool_calls": [{"name": "csv_lookup", "arguments": {"query": "Fuel Injector"}}],
            }

        def chat(self, messages, **kwargs):
            return "Main Engine Fuel Injector (SP-101) costs $1250.00 [Source: spares.csv]."

    with patch("backend.app.agents.agent_runtime.get_llm_client", return_value=ToolCapableClient()):
        res = runtime.run("What is the price of part SP-101 Fuel Injector?")
        assert bound_choices == ["auto"]
        assert len(res["tool_calls"]) == 1
        assert res["tool_calls"][0]["tool_name"] == "csv_lookup"
        assert res["tool_calls"][0]["output"]["match_count"] == 1
        assert "1250.00" in res["response"]
