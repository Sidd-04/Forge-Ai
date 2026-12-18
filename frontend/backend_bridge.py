from __future__ import annotations

import json
import os
import threading
import uuid
from pathlib import Path
from typing import Any

from backend.app.config import ROOT_DIR, get_settings, reload_settings
from backend.app.models.schemas import DocumentInfo, InterviewAnswer, RunStatus
from backend.app.modules.document_processor import SUPPORTED_EXTENSIONS, process_document
from backend.app.modules.intake_interviewer import generate_clarifying_questions
from backend.app.modules.orchestrator import (
    init_run_stages,
    load_agent_runtime,
    run_factory_pipeline,
)
from backend.app.services.database import get_db
from backend.app.services.llm_client import get_llm_client


def read_json_if_exists(path: Path) -> Any:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def create_new_run(agent_name: str, mission_brief: str, category: str) -> dict[str, Any]:
    db = get_db()
    settings = get_settings()
    run_id = f"run_{uuid.uuid4().hex[:10]}"
    art_dir = settings.artifacts_dir / run_id
    art_dir.mkdir(parents=True, exist_ok=True)
    return db.create_run(
        run_id=run_id,
        agent_name=agent_name.strip(),
        mission_brief=mission_brief.strip(),
        category=category.strip() or "General",
        artifact_dir=str(art_dir),
    )


def save_and_process_uploads(run_id: str, uploaded_files: list[Any]) -> list[dict[str, Any]]:
    db = get_db()
    settings = get_settings()
    upload_dir = settings.uploads_dir / run_id
    upload_dir.mkdir(parents=True, exist_ok=True)
    max_bytes = settings.forgeai_max_upload_mb * 1024 * 1024

    for uf in uploaded_files:
        safe_name = Path(uf.name).name
        ext = Path(safe_name).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file '{safe_name}'. Allowed: PDF, DOCX, TXT, CSV.")
        data = uf.getvalue()
        if len(data) > max_bytes:
            raise ValueError(f"File '{safe_name}' exceeds {settings.forgeai_max_upload_mb} MB limit.")
        dest = upload_dir / safe_name
        dest.write_bytes(data)
        info, _text, _chunks = process_document(dest)
        db.add_document({**info.model_dump(), "run_id": run_id})

    return db.list_documents(run_id)


def generate_questions_for_run(run_id: str) -> list[dict[str, Any]]:
    db = get_db()
    run = db.get_run(run_id)
    if not run:
        raise ValueError("Run not found.")
    docs = db.list_documents(run_id)
    if not docs:
        raise ValueError("Upload at least one knowledge document first.")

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
    qs = generate_clarifying_questions(run["mission_brief"], doc_infos)
    db.update_run(run_id, status=RunStatus.INTERVIEWING.value)
    return [q.model_dump() for q in qs]


def launch_factory_async(run_id: str, answers: list[InterviewAnswer]) -> None:
    db = get_db()
    llm_status = get_llm_client().get_status()
    if not llm_status["configured"] or not llm_status["reachable"]:
        raise RuntimeError(llm_status["message"])

    init_run_stages(run_id)
    db.update_run(run_id, status=RunStatus.RUNNING.value)

    def _worker() -> None:
        try:
            run_factory_pipeline(run_id, interview_answers=answers)
        except Exception:
            pass  # Error is already persisted to DB by orchestrator

    t = threading.Thread(target=_worker, daemon=True)
    t.start()


def update_env_settings(updates: dict[str, Any]) -> dict[str, Any]:
    env_path = ROOT_DIR / ".env"
    env_map: dict[str, str] = {}
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env_map[k.strip()] = v.strip()

    for k, v in updates.items():
        if v is not None:
            env_map[k] = str(v)
            os.environ[k] = str(v)

    env_path.write_text("\n".join(f"{k}={v}" for k, v in env_map.items()) + "\n", encoding="utf-8")
    reload_settings()
    return get_llm_client().get_status()
