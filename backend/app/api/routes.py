from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, BackgroundTasks, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from backend.app.config import ROOT_DIR, get_settings, reload_settings
from backend.app.models.schemas import (
    ChatMessageRequest,
    CreateRunRequest,
    RunStatus,
    SettingsUpdateRequest,
    SubmitInterviewRequest,
)
from backend.app.modules.document_processor import SUPPORTED_EXTENSIONS, process_document
from backend.app.modules.intake_interviewer import generate_clarifying_questions
from backend.app.modules.orchestrator import (
    init_run_stages,
    load_agent_runtime,
    run_factory_pipeline,
)
from backend.app.services.database import get_db
from backend.app.services.llm_client import LLMNotConfiguredError, get_llm_client
from backend.app.tools.tool_registry import list_all_tools

router = APIRouter(prefix="/api")

ALLOWED_ARTIFACTS = {
    "requirements.json",
    "agent_definition.json",
    "eval_dataset.json",
    "eval_results.json",
    "iteration_logs.json",
    "scorecard.json",
    "report.json",
}


def _read_json_if_exists(path: Path) -> Any:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


@router.get("/health")
def health() -> dict[str, Any]:
    llm_status = get_llm_client().get_status()
    return {"status": "ok", "service": "ForgeAI", "llm": llm_status}


@router.get("/dashboard")
def get_dashboard() -> dict[str, Any]:
    db = get_db()
    metrics = db.get_dashboard_metrics()
    runs = db.list_runs(limit=10)
    agents = db.list_agents()[:6]

    latest_scorecard = None
    for r in runs:
        if r["status"] == "completed":
            sc = _read_json_if_exists(Path(r["artifact_dir"]) / "scorecard.json")
            if sc:
                latest_scorecard = sc
                break

    return {
        "metrics": metrics,
        "recent_runs": runs,
        "recent_agents": agents,
        "latest_scorecard": latest_scorecard,
        "llm_status": get_llm_client().get_status(),
    }


@router.get("/tools")
def get_tools() -> dict[str, Any]:
    return {"tools": [t.model_dump() for t in list_all_tools()]}


@router.post("/runs")
def create_run(req: CreateRunRequest) -> dict[str, Any]:
    db = get_db()
    settings = get_settings()
    run_id = f"run_{uuid.uuid4().hex[:10]}"
    art_dir = settings.artifacts_dir / run_id
    art_dir.mkdir(parents=True, exist_ok=True)
    run = db.create_run(
        run_id=run_id,
        agent_name=req.agent_name.strip(),
        mission_brief=req.mission_brief.strip(),
        category=req.category.strip() or "General",
        artifact_dir=str(art_dir),
    )
    init_run_stages(run_id)
    return {"run": run, "stages": db.get_stages(run_id)}


@router.get("/runs")
def list_runs() -> dict[str, Any]:
    return {"runs": get_db().list_runs(limit=100)}


@router.get("/runs/{run_id}")
def get_run(run_id: str) -> dict[str, Any]:
    db = get_db()
    run = db.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    return {
        "run": run,
        "stages": db.get_stages(run_id),
        "documents": db.list_documents(run_id),
    }


@router.post("/runs/{run_id}/documents")
async def upload_documents(run_id: str, files: list[UploadFile] = File(...)) -> dict[str, Any]:
    db = get_db()
    settings = get_settings()
    run = db.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")

    upload_dir = settings.uploads_dir / run_id
    upload_dir.mkdir(parents=True, exist_ok=True)
    max_bytes = settings.forgeai_max_upload_mb * 1024 * 1024

    uploaded = []
    for f in files:
        if not f.filename:
            continue
        safe_name = Path(f.filename).name
        ext = Path(safe_name).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type '{ext}' for '{safe_name}'. Supported: PDF, DOCX, TXT, CSV.",
            )
        content = await f.read()
        if len(content) > max_bytes:
            raise HTTPException(
                status_code=400,
                detail=f"File '{safe_name}' exceeds {settings.forgeai_max_upload_mb} MB limit.",
            )
        dest = upload_dir / safe_name
        dest.write_bytes(content)
        try:
            info, _text, _chunks = process_document(dest)
        except Exception as exc:
            dest.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=f"Failed to parse '{safe_name}': {exc}")

        db.add_document({**info.model_dump(), "run_id": run_id})
        uploaded.append(info.model_dump())

    return {"uploaded": uploaded, "documents": db.list_documents(run_id)}


@router.delete("/runs/{run_id}/documents/{doc_id}")
def remove_document(run_id: str, doc_id: str) -> dict[str, Any]:
    db = get_db()
    deleted = db.delete_document(run_id, doc_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found")
    Path(deleted["path"]).unlink(missing_ok=True)
    return {"deleted": doc_id, "documents": db.list_documents(run_id)}


@router.post("/runs/{run_id}/interview/questions")
def generate_questions(run_id: str) -> dict[str, Any]:
    db = get_db()
    run = db.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    docs = db.list_documents(run_id)
    if not docs:
        raise HTTPException(status_code=400, detail="Upload at least one knowledge document first.")

    from backend.app.models.schemas import DocumentInfo

    doc_infos = [
        DocumentInfo(
            doc_id=d["doc_id"],
            filename=d["filename"],
            file_type=d["file_type"],
            size_bytes=d["size_bytes"],
            char_count=d["char_count"],
            chunk_count=d["chunk_count"],
            summary=d["summary"],
            path=d["path"],
        )
        for d in docs
    ]
    try:
        questions = generate_clarifying_questions(run["mission_brief"], doc_infos)
        db.update_run(run_id, status=RunStatus.INTERVIEWING.value)
        return {"questions": [q.model_dump() for q in questions]}
    except LLMNotConfiguredError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to generate clarifying questions: {exc}")


@router.post("/runs/{run_id}/factory/start")
def start_factory(
    run_id: str,
    req: SubmitInterviewRequest,
    background_tasks: BackgroundTasks,
) -> dict[str, Any]:
    db = get_db()
    run = db.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    if not db.list_documents(run_id):
        raise HTTPException(status_code=400, detail="Upload at least one knowledge document before starting.")

    llm_status = get_llm_client().get_status()
    if not llm_status["configured"] or not llm_status["reachable"]:
        raise HTTPException(status_code=503, detail=llm_status["message"])

    db.update_run(run_id, status=RunStatus.RUNNING.value)
    background_tasks.add_task(run_factory_pipeline, run_id, req.answers)
    return {"run_id": run_id, "status": "running", "message": "ForgeAI factory pipeline started."}


@router.get("/runs/{run_id}/stages")
def get_stages(run_id: str) -> dict[str, Any]:
    db = get_db()
    run = db.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    return {"run": run, "stages": db.get_stages(run_id)}


@router.get("/runs/{run_id}/evaluations")
def get_evaluations(run_id: str) -> dict[str, Any]:
    db = get_db()
    run = db.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    art_dir = Path(run["artifact_dir"])
    return {
        "run": run,
        "scorecard": _read_json_if_exists(art_dir / "scorecard.json"),
        "eval_results": _read_json_if_exists(art_dir / "eval_results.json") or [],
        "eval_dataset": _read_json_if_exists(art_dir / "eval_dataset.json") or [],
        "iteration_logs": _read_json_if_exists(art_dir / "iteration_logs.json") or [],
        "report": _read_json_if_exists(art_dir / "report.json"),
    }


@router.get("/runs/{run_id}/report")
def get_report(run_id: str) -> dict[str, Any]:
    db = get_db()
    run = db.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    art_dir = Path(run["artifact_dir"])
    return {
        "run": run,
        "report": _read_json_if_exists(art_dir / "report.json"),
        "requirements": _read_json_if_exists(art_dir / "requirements.json"),
        "agent_definition": _read_json_if_exists(art_dir / "agent_definition.json"),
    }


@router.get("/runs/{run_id}/artifacts/{filename}")
def download_artifact(run_id: str, filename: str) -> FileResponse:
    if filename not in ALLOWED_ARTIFACTS:
        raise HTTPException(status_code=400, detail="Invalid artifact filename")
    run = get_db().get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    fpath = Path(run["artifact_dir"]) / filename
    if not fpath.exists():
        raise HTTPException(status_code=404, detail=f"Artifact '{filename}' not yet generated")
    return FileResponse(path=str(fpath), filename=filename, media_type="application/json")


@router.get("/agents")
def list_agents() -> dict[str, Any]:
    return {"agents": get_db().list_agents()}


@router.get("/agents/{agent_id}")
def get_agent(agent_id: str) -> dict[str, Any]:
    agent = get_db().get_agent(agent_id)
    if not agent:
        raise HTTPException(status_code=404, detail="Agent not found")
    definition = _read_json_if_exists(Path(agent["definition_path"]))
    return {"agent": agent, "definition": definition}


@router.get("/agents/{agent_id}/chat/history")
def get_chat_history(agent_id: str) -> dict[str, Any]:
    if not get_db().get_agent(agent_id):
        raise HTTPException(status_code=404, detail="Agent not found")
    return {"messages": get_db().get_chat_history(agent_id)}


@router.post("/agents/{agent_id}/chat")
def chat_with_agent(agent_id: str, req: ChatMessageRequest) -> dict[str, Any]:
    db = get_db()
    if not db.get_agent(agent_id):
        raise HTTPException(status_code=404, detail="Agent not found")
    try:
        runtime = load_agent_runtime(agent_id)
        result = runtime.run(req.message, history=req.history)
        db.add_chat_message(agent_id, "user", req.message)
        db.add_chat_message(
            agent_id,
            "assistant",
            result["response"],
            citations=result["citations"],
            tool_calls=result["tool_calls"],
        )
        return result
    except LLMNotConfiguredError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Agent execution error: {exc}")


@router.get("/settings")
def get_app_settings() -> dict[str, Any]:
    s = get_settings()
    prov = s.forgeai_llm_provider.lower()
    fb = s.forgeai_fallback_provider.lower()
    model_map = {
        "groq": s.groq_model,
        "gemini": s.gemini_model,
        "ollama": s.ollama_model,
        "openai": s.forgeai_model,
    }
    return {
        "llm_provider": s.forgeai_llm_provider,
        "fallback_provider": s.forgeai_fallback_provider,
        "model": model_map.get(prov, s.groq_model),
        "fallback_model": model_map.get(fb, s.gemini_model),
        "groq_api_key_set": bool(s.groq_api_key.strip()),
        "gemini_api_key_set": bool(s.gemini_api_key.strip()),
        "openai_api_key_set": bool(s.openai_api_key.strip()),
        "ollama_base_url": s.ollama_base_url,
        "openai_base_url": s.openai_base_url,
        "embedding_model": s.forgeai_embedding_model,
        "default_top_k": s.forgeai_default_top_k,
        "default_similarity_threshold": s.forgeai_default_similarity_threshold,
        "max_optimization_iterations": s.forgeai_max_optimization_iterations,
        "pass_threshold": s.forgeai_pass_threshold,
        "llm_status": get_llm_client().get_status(),
    }


@router.post("/settings")
def update_app_settings(req: SettingsUpdateRequest) -> dict[str, Any]:
    env_path = ROOT_DIR / ".env"
    env_map: dict[str, str] = {}
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env_map[k.strip()] = v.strip()

    def _set(key: str, val: Any) -> None:
        if val is not None:
            env_map[key] = str(val)
            os.environ[key] = str(val)

    def _set_model_for(provider: str, model_name: str) -> None:
        p = provider.lower()
        if p == "groq":
            _set("GROQ_MODEL", model_name)
        elif p == "gemini":
            _set("GEMINI_MODEL", model_name)
        elif p == "ollama":
            _set("OLLAMA_MODEL", model_name)
        else:
            _set("FORGEAI_MODEL", model_name)

    if req.llm_provider is not None:
        _set("FORGEAI_LLM_PROVIDER", req.llm_provider)
    if req.fallback_provider is not None:
        _set("FORGEAI_FALLBACK_PROVIDER", req.fallback_provider)
    if req.model is not None:
        _set_model_for(req.llm_provider or get_settings().forgeai_llm_provider, req.model)
    if req.fallback_model is not None:
        _set_model_for(req.fallback_provider or get_settings().forgeai_fallback_provider, req.fallback_model)
    if req.groq_api_key is not None and req.groq_api_key.strip():
        _set("GROQ_API_KEY", req.groq_api_key.strip())
    if req.gemini_api_key is not None and req.gemini_api_key.strip():
        _set("GEMINI_API_KEY", req.gemini_api_key.strip())
    if req.ollama_base_url is not None:
        _set("OLLAMA_BASE_URL", req.ollama_base_url)
    if req.openai_base_url is not None:
        _set("OPENAI_BASE_URL", req.openai_base_url)
    if req.openai_api_key is not None and req.openai_api_key.strip():
        _set("OPENAI_API_KEY", req.openai_api_key.strip())
    if req.embedding_model is not None:
        _set("FORGEAI_EMBEDDING_MODEL", req.embedding_model)
    if req.default_top_k is not None:
        _set("FORGEAI_DEFAULT_TOP_K", req.default_top_k)
    if req.default_similarity_threshold is not None:
        _set("FORGEAI_DEFAULT_SIMILARITY_THRESHOLD", req.default_similarity_threshold)
    if req.max_optimization_iterations is not None:
        _set("FORGEAI_MAX_OPTIMIZATION_ITERATIONS", req.max_optimization_iterations)
    if req.pass_threshold is not None:
        _set("FORGEAI_PASS_THRESHOLD", req.pass_threshold)

    lines = [f"{k}={v}" for k, v in env_map.items()]
    env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    reload_settings()
    return get_app_settings()
