"""Unattended & interactive CLI runner for ForgeAI (handles unseen briefs + document folders)."""
from __future__ import annotations

import argparse
import sys
import uuid
from pathlib import Path

from backend.app.config import get_settings
from backend.app.models.schemas import InterviewAnswer
from backend.app.modules.document_processor import SUPPORTED_EXTENSIONS, process_document
from backend.app.modules.intake_interviewer import generate_clarifying_questions
from backend.app.modules.orchestrator import init_run_stages, load_agent_runtime, run_factory_pipeline
from backend.app.services.database import get_db


def main() -> int:
    parser = argparse.ArgumentParser(description="ForgeAI — Autonomous Agent Factory CLI")
    parser.add_argument("--name", required=True, help="Agent name")
    parser.add_argument("--brief", required=True, help="Natural-language mission brief")
    parser.add_argument("--docs", required=True, help="Path to folder of knowledge documents")
    parser.add_argument("--category", default="General", help="Domain category")
    parser.add_argument("--interactive", action="store_true", help="Prompt for clarifying answers in CLI")
    parser.add_argument("--chat", action="store_true", help="Launch interactive chat after building")
    args = parser.parse_args()

    docs_dir = Path(args.docs)
    if not docs_dir.exists() or not docs_dir.is_dir():
        print(f"Error: Document folder not found: {docs_dir}", file=sys.stderr)
        return 1

    files = [p for p in sorted(docs_dir.iterdir()) if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS]
    if not files:
        print(f"Error: No supported files (PDF, DOCX, TXT, CSV) in {docs_dir}", file=sys.stderr)
        return 1

    db = get_db()
    settings = get_settings()
    run_id = f"run_{uuid.uuid4().hex[:10]}"
    art_dir = settings.artifacts_dir / run_id
    art_dir.mkdir(parents=True, exist_ok=True)

    db.create_run(
        run_id=run_id,
        agent_name=args.name,
        mission_brief=args.brief,
        category=args.category,
        artifact_dir=str(art_dir),
    )
    init_run_stages(run_id)

    doc_infos = []
    for f in files:
        info, _text, _chunks = process_document(f)
        doc_infos.append(info)
        db.add_document({**info.model_dump(), "run_id": run_id})
        print(f"[Docs] Loaded {info.filename} ({info.chunk_count} chunks)")

    answers: list[InterviewAnswer] = []
    if args.interactive:
        print("\n[Intake Interviewer] Generating clarifying questions...")
        qs = generate_clarifying_questions(args.brief, doc_infos)
        for q in qs:
            print(f"\nQ ({q.question_id}): {q.question}")
            if q.suggested_options:
                print(f"   Options: {', '.join(q.suggested_options)}")
            ans = input("Your answer (Enter for default): ").strip()
            answers.append(
                InterviewAnswer(
                    question_id=q.question_id,
                    question=q.question,
                    answer=ans or (q.suggested_options[0] if q.suggested_options else "Standard defaults."),
                )
            )

    print(f"\n[Factory] Running 8-stage ForgeAI pipeline for run {run_id}...")
    report = run_factory_pipeline(run_id, interview_answers=answers)
    print("\n=== QUALITY REPORT ===")
    print(report.honest_assessment)
    print(f"Artifacts saved to: {art_dir}")

    if args.chat:
        runtime = load_agent_runtime(report.agent_id)
        print(f"\n[Agent Console] Chatting with {args.name} (type 'exit' to quit)")
        history: list[dict[str, str]] = []
        while True:
            q = input("\nYou: ").strip()
            if q.lower() in {"exit", "quit"}:
                break
            out = runtime.run(q, history=history)
            print(f"\nAgent: {out['response']}")
            history.extend([{"role": "user", "content": q}, {"role": "assistant", "content": out["response"]}])

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
