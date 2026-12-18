from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

from backend.app.agents.agent_runtime import AgentRuntime
from backend.app.config import get_settings
from backend.app.models.schemas import (
    AgentDefinition,
    DocumentChunk,
    DocumentInfo,
    EvalResult,
    EvalTestCase,
    InterviewAnswer,
    OptimizationLog,
    QualityReport,
    RequirementsDocument,
    RunStatus,
    Scorecard,
    StageStatus,
    utc_now_iso,
)
from backend.app.modules.agent_generator import generate_agent_definition
from backend.app.modules.critic_optimizer import apply_targeted_optimization
from backend.app.modules.document_processor import process_document
from backend.app.modules.eval_generator import generate_eval_dataset
from backend.app.modules.evaluator import evaluate_agent
from backend.app.modules.groundability_guard import check_groundability
from backend.app.modules.intake_interviewer import (
    generate_clarifying_questions,
    synthesize_requirements,
)
from backend.app.modules.report_generator import generate_quality_report
from backend.app.services.database import get_db
from backend.app.services.llm_client import get_llm_client
from backend.app.services.vector_store import HybridVectorStore

logger = logging.getLogger("forgeai.orchestrator")

PIPELINE_STAGE_DEFS = [
    ("intake_interviewer", "Intake Interviewer", 1, "Reads brief & documents, asks up to 5 clarifying questions, builds requirements.json"),
    ("document_intelligence", "Document Intelligence", 2, "Extracts, cleans, chunks, embeds, and indexes uploaded documents"),
    ("groundability_guard", "Groundability Guard", 3, "Verifies document support for every requirement and flags unsupported gaps"),
    ("agent_generator", "Agent Generator", 4, "Produces declarative agent_definition.json with prompt, RAG params & tools"),
    ("eval_generator", "Evaluation Generator", 5, "Auto-generates 10 cached test cases (5 answerable, 2 refusal, 2 multi-doc, 1 ambiguous)"),
    ("automated_judge", "Automated Judge", 6, "Executes agent against test suite with anti-bias LLM + deterministic scoring"),
    ("critic_optimizer", "Critic–Optimizer", 7, "Diagnoses failures and applies targeted fixes (max 3 iterations)"),
    ("quality_report", "Quality Report", 8, "Generates honest evidence-based report.json and persists all artifacts"),
]


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def init_run_stages(run_id: str) -> None:
    db = get_db()
    db.init_pipeline_stages(
        run_id,
        [
            {
                "stage_id": sid,
                "stage_name": sname,
                "order": order,
                "status": StageStatus.PENDING.value,
                "description": desc,
                "logs": [],
                "details": {},
            }
            for sid, sname, order, desc in PIPELINE_STAGE_DEFS
        ],
    )


def _artifact_dir(run_id: str) -> Path:
    run = get_db().get_run(run_id)
    if run and run.get("artifact_dir"):
        return Path(run["artifact_dir"])
    return get_settings().artifacts_dir / run_id


def run_factory_pipeline(
    run_id: str,
    interview_answers: list[InterviewAnswer] | None = None,
) -> QualityReport:
    """Execute the complete 8-stage ForgeAI factory pipeline for a run."""
    db = get_db()
    settings = get_settings()
    run = db.get_run(run_id)
    if not run:
        raise ValueError(f"Run '{run_id}' not found.")

    art_dir = _artifact_dir(run_id)
    art_dir.mkdir(parents=True, exist_ok=True)
    db.update_run(run_id, status=RunStatus.RUNNING.value, error=None)

    docs_rows = db.list_documents(run_id)
    if not docs_rows:
        err = "No documents uploaded for this run."
        db.update_run(run_id, status=RunStatus.FAILED.value, error=err)
        raise ValueError(err)

    current_stage = "document_intelligence"
    llm = get_llm_client()
    if hasattr(llm, "reset_telemetry"):
        llm.reset_telemetry()
    try:
        # ------------------------------------------------------------------
        # Stage 2 (early): Document Intelligence — process & chunk documents
        # ------------------------------------------------------------------
        current_stage = "document_intelligence"
        db.update_stage(
            run_id,
            current_stage,
            status=StageStatus.PROCESSING.value,
            started_at=utc_now_iso(),
            log_line=f"Processing {len(docs_rows)} uploaded document(s)...",
        )
        doc_infos: list[DocumentInfo] = []
        all_chunks: list[DocumentChunk] = []
        doc_paths: list[str] = []
        for row in docs_rows:
            fpath = Path(row["path"])
            info, _text, chunks = process_document(fpath, doc_id=row["doc_id"])
            doc_infos.append(info)
            all_chunks.extend(chunks)
            doc_paths.append(str(fpath))
            db.add_document({**info.model_dump(), "run_id": run_id})
            db.update_stage(
                run_id,
                current_stage,
                log_line=f"Extracted {info.filename}: {info.char_count} chars -> {info.chunk_count} chunks",
            )

        vector_store = HybridVectorStore(settings.forgeai_embedding_model)
        vector_store.build(all_chunks)
        _write_json(art_dir / "chunks.json", [c.model_dump() for c in all_chunks])
        db.update_stage(
            run_id,
            current_stage,
            status=StageStatus.COMPLETED.value,
            completed_at=utc_now_iso(),
            log_line=f"Vector index built ({len(all_chunks)} chunks, dense={vector_store.using_dense}).",
            details={"total_chunks": len(all_chunks), "dense_embeddings": vector_store.using_dense},
        )

        # ------------------------------------------------------------------
        # Stage 1: Intake Interviewer -> requirements.json
        # ------------------------------------------------------------------
        current_stage = "intake_interviewer"
        db.update_stage(
            run_id,
            current_stage,
            status=StageStatus.PROCESSING.value,
            started_at=utc_now_iso(),
            log_line="Synthesizing structured requirements from brief, docs, and Q&A...",
        )
        answers = interview_answers or []
        requirements: RequirementsDocument = synthesize_requirements(
            agent_name=run["agent_name"],
            mission_brief=run["mission_brief"],
            documents=doc_infos,
            answers=answers,
        )
        _write_json(art_dir / "requirements.json", requirements.model_dump())
        db.update_stage(
            run_id,
            current_stage,
            status=StageStatus.COMPLETED.value,
            completed_at=utc_now_iso(),
            log_line=f"Requirements synthesized. Tools needed: {requirements.required_tools or ['none']}.",
            details={"must_answer": len(requirements.must_answer_topics), "tools": requirements.required_tools},
        )

        # ------------------------------------------------------------------
        # Stage 3: Groundability Guard
        # ------------------------------------------------------------------
        current_stage = "groundability_guard"
        db.update_stage(
            run_id,
            current_stage,
            status=StageStatus.PROCESSING.value,
            started_at=utc_now_iso(),
            log_line="Auditing requirement groundability against document chunks...",
        )
        groundability = check_groundability(requirements, all_chunks, vector_store)
        requirements.groundability = groundability
        _write_json(art_dir / "requirements.json", requirements.model_dump())
        db.update_stage(
            run_id,
            current_stage,
            status=StageStatus.COMPLETED.value,
            completed_at=utc_now_iso(),
            log_line=(
                f"Groundability: {groundability.overall_status.value} "
                f"(supported={groundability.supported_count}, partial={groundability.partially_supported_count}, "
                f"unsupported={groundability.unsupported_count})."
            ),
            details=groundability.model_dump(),
        )

        # ------------------------------------------------------------------
        # Stage 4: Agent Generator -> agent_definition.json
        # ------------------------------------------------------------------
        current_stage = "agent_generator"
        db.update_stage(
            run_id,
            current_stage,
            status=StageStatus.PROCESSING.value,
            started_at=utc_now_iso(),
            log_line="Generating declarative AgentDefinition and selecting tools...",
        )
        agent_def: AgentDefinition = generate_agent_definition(
            run_id=run_id,
            requirements=requirements,
            groundability=groundability,
            documents=doc_infos,
        )
        _write_json(art_dir / "agent_definition.json", agent_def.model_dump())
        db.update_stage(
            run_id,
            current_stage,
            status=StageStatus.COMPLETED.value,
            completed_at=utc_now_iso(),
            log_line=(
                f"Generated agent '{agent_def.agent_name}' ({agent_def.agent_id}) "
                f"with tools={[t.name for t in agent_def.selected_tools]}."
            ),
            details={"agent_id": agent_def.agent_id, "tools": [t.name for t in agent_def.selected_tools]},
        )

        # ------------------------------------------------------------------
        # Stage 5: Evaluation Generator -> eval_dataset.json (10 cached cases)
        # ------------------------------------------------------------------
        current_stage = "eval_generator"
        db.update_stage(
            run_id,
            current_stage,
            status=StageStatus.PROCESSING.value,
            started_at=utc_now_iso(),
            log_line="Generating/loading 10 evaluation test cases from knowledge documents...",
        )
        eval_cases: list[EvalTestCase] = generate_eval_dataset(
            requirements=requirements,
            chunks=all_chunks,
            target_count=10,
            run_artifact_dir=art_dir,
        )
        _write_json(art_dir / "eval_dataset.json", [tc.model_dump() for tc in eval_cases])
        db.update_stage(
            run_id,
            current_stage,
            status=StageStatus.COMPLETED.value,
            completed_at=utc_now_iso(),
            log_line=f"Prepared {len(eval_cases)} test cases (5 answerable, 2 refusal, 2 multi-doc, 1 ambiguous).",
            details={"total_cases": len(eval_cases)},
        )

        # ------------------------------------------------------------------
        # Stage 6: Automated Judge (Iteration 0 baseline)
        # ------------------------------------------------------------------
        current_stage = "automated_judge"
        db.update_stage(
            run_id,
            current_stage,
            status=StageStatus.PROCESSING.value,
            started_at=utc_now_iso(),
            log_line=f"Evaluating baseline agent v{agent_def.version} on {len(eval_cases)} cases...",
        )
        runtime = AgentRuntime(agent_def, all_chunks, document_paths=doc_paths, vector_store=vector_store)
        eval_results, baseline_sc = evaluate_agent(run_id, iteration=0, runtime=runtime, test_cases=eval_cases)
        scorecards: list[Scorecard] = [baseline_sc]
        db.update_stage(
            run_id,
            current_stage,
            status=StageStatus.COMPLETED.value,
            completed_at=utc_now_iso(),
            log_line=(
                f"Baseline score: {baseline_sc.overall_score * 100:.1f}% "
                f"({baseline_sc.passed_cases}/{baseline_sc.total_cases} passed)."
            ),
            details=baseline_sc.model_dump(),
        )

        # ------------------------------------------------------------------
        # Stage 7: Critic–Optimizer Loop (max 3 iterations)
        # ------------------------------------------------------------------
        current_stage = "critic_optimizer"
        db.update_stage(
            run_id,
            current_stage,
            status=StageStatus.PROCESSING.value,
            started_at=utc_now_iso(),
            log_line="Starting Critic–Optimizer loop (max 3 iterations)...",
        )
        opt_logs: list[OptimizationLog] = []
        max_iters = min(3, settings.forgeai_max_optimization_iterations)
        pass_threshold = settings.forgeai_pass_threshold
        current_sc = baseline_sc
        current_results = eval_results
        tc_by_id = {tc.test_id: tc for tc in eval_cases}
        optimized_any = False

        for it in range(1, max_iters + 1):
            failed_ids = [r.test_id for r in current_results if not r.passed]
            if not failed_ids:
                db.update_stage(
                    run_id,
                    current_stage,
                    log_line="All 10 cases passed baseline. Skipping optimization.",
                )
                break
            if current_sc.overall_score >= pass_threshold and it > 1:
                db.update_stage(
                    run_id,
                    current_stage,
                    log_line=f"Pass threshold {pass_threshold * 100:.0f}% reached at iteration {it - 1}. Stopping.",
                )
                break

            db.update_stage(
                run_id,
                current_stage,
                log_line=f"Iteration {it}: targeting {len(failed_ids)} failed case(s) first...",
            )
            candidate_def, opt_log = apply_targeted_optimization(
                agent_def=agent_def,
                eval_results=current_results,
                prev_scorecard=current_sc,
                iteration=it,
            )
            candidate_runtime = AgentRuntime(
                candidate_def, all_chunks, document_paths=doc_paths, vector_store=vector_store
            )
            failed_tcs = [tc_by_id[tid] for tid in failed_ids if tid in tc_by_id]
            subset_results, subset_sc = evaluate_agent(
                run_id, iteration=it, runtime=candidate_runtime, test_cases=failed_tcs
            )

            # Merge updated failed-case results with previously passing cases to estimate full score
            subset_map = {r.test_id: r for r in subset_results}
            merged_results = [subset_map.get(r.test_id, r) for r in current_results]
            merged_overall = round(sum(r.overall_score for r in merged_results) / max(1, len(merged_results)), 4)
            opt_log.new_score = merged_overall
            opt_logs.append(opt_log)

            db.update_stage(
                run_id,
                current_stage,
                log_line=(
                    f"Iteration {it} ({len(failed_tcs)} failed cases re-tested): "
                    f"{opt_log.previous_score * 100:.1f}% -> {merged_overall * 100:.1f}% | "
                    f"Change: {opt_log.targeted_change}"
                ),
            )

            if merged_overall >= current_sc.overall_score:
                agent_def = candidate_def
                current_results = merged_results
                optimized_any = True
                # Update interim scorecard
                passed_cnt = sum(1 for r in merged_results if r.passed)
                current_sc = Scorecard(
                    run_id=run_id,
                    iteration=it,
                    total_cases=len(merged_results),
                    passed_cases=passed_cnt,
                    failed_cases=len(merged_results) - passed_cnt,
                    overall_score=merged_overall,
                    groundedness=round(sum(r.groundedness_score for r in merged_results) / len(merged_results), 4),
                    factual_correctness=round(sum(r.factual_correctness_score for r in merged_results) / len(merged_results), 4),
                    citation_accuracy=round(sum(r.citation_accuracy_score for r in merged_results) / len(merged_results), 4),
                    refusal_accuracy=round(sum(r.refusal_correctness_score for r in merged_results) / len(merged_results), 4),
                    failure_breakdown=subset_sc.failure_breakdown,
                )
                scorecards.append(current_sc)
            else:
                db.update_stage(
                    run_id,
                    current_stage,
                    log_line=f"Iteration {it} did not improve; keeping agent v{agent_def.version} and stopping.",
                )
                break

            if opt_log.new_score - opt_log.previous_score < 0.01 and current_sc.overall_score >= pass_threshold:
                break

        # Final verification pass across ALL 10 cases whenever optimization modified the agent
        if optimized_any:
            db.update_stage(
                run_id,
                current_stage,
                log_line=f"Running final full evaluation on all {len(eval_cases)} cases for agent v{agent_def.version}...",
            )
            final_runtime = AgentRuntime(
                agent_def, all_chunks, document_paths=doc_paths, vector_store=vector_store
            )
            current_results, current_sc = evaluate_agent(
                run_id, iteration=len(opt_logs), runtime=final_runtime, test_cases=eval_cases
            )
            scorecards[-1] = current_sc

        _write_json(art_dir / "agent_definition.json", agent_def.model_dump())
        _write_json(art_dir / "eval_results.json", [r.model_dump() for r in current_results])
        _write_json(art_dir / "iteration_logs.json", [l.model_dump() for l in opt_logs])
        _write_json(art_dir / "scorecard.json", current_sc.model_dump())

        db.update_stage(
            run_id,
            current_stage,
            status=StageStatus.COMPLETED.value,
            completed_at=utc_now_iso(),
            log_line=f"Optimization finished after {len(opt_logs)} iteration(s). Final score: {current_sc.overall_score * 100:.1f}%.",
            details={"iterations": len(opt_logs), "final_score": current_sc.overall_score},
        )

        # ------------------------------------------------------------------
        # Stage 8: Quality Report -> report.json & register Agent in Fleet
        # ------------------------------------------------------------------
        current_stage = "quality_report"
        db.update_stage(
            run_id,
            current_stage,
            status=StageStatus.PROCESSING.value,
            started_at=utc_now_iso(),
            log_line="Compiling honest evidence-based quality report...",
        )
        telemetry = llm.get_telemetry() if hasattr(llm, "get_telemetry") else {}
        telemetry["initial_score"] = baseline_sc.overall_score
        telemetry["final_score"] = current_sc.overall_score
        report = generate_quality_report(
            run_id=run_id,
            agent_def=agent_def,
            groundability=groundability,
            scorecards=scorecards,
            final_results=current_results,
            optimization_logs=opt_logs,
            telemetry=telemetry,
        )
        _write_json(art_dir / "report.json", report.model_dump())

        db.upsert_agent(
            {
                "agent_id": agent_def.agent_id,
                "run_id": run_id,
                "agent_name": agent_def.agent_name,
                "category": agent_def.category,
                "description": agent_def.description,
                "evaluation_score": current_sc.overall_score,
                "status": "ready",
                "knowledge_sources": agent_def.knowledge_config.source_files,
                "definition_path": str(art_dir / "agent_definition.json"),
                "created_at": agent_def.created_at,
            }
        )
        db.update_run(
            run_id,
            status=RunStatus.COMPLETED.value,
            initial_score=baseline_sc.overall_score,
            final_score=current_sc.overall_score,
            iterations=len(opt_logs),
        )
        db.update_stage(
            run_id,
            current_stage,
            status=StageStatus.COMPLETED.value,
            completed_at=utc_now_iso(),
            log_line=f"Quality report saved. {report.honest_assessment}",
            details={"final_score": current_sc.overall_score},
        )
        return report

    except Exception as exc:
        logger.exception("Factory pipeline failed at stage %s for run %s", current_stage, run_id)
        db.update_stage(
            run_id,
            current_stage,
            status=StageStatus.FAILED.value,
            completed_at=utc_now_iso(),
            error=str(exc),
            log_line=f"ERROR: {exc}",
        )
        db.update_run(run_id, status=RunStatus.FAILED.value, error=str(exc))
        raise


def load_agent_runtime(agent_id: str) -> AgentRuntime:
    """Dynamically load any generated AgentDefinition and its chunks for chat."""
    db = get_db()
    agent_row = db.get_agent(agent_id)
    if not agent_row:
        raise ValueError(f"Agent '{agent_id}' not found.")

    def_path = Path(agent_row["definition_path"])
    if not def_path.exists():
        raise FileNotFoundError(f"Agent definition missing at {def_path}")

    agent_def = AgentDefinition.model_validate_json(def_path.read_text(encoding="utf-8"))
    art_dir = def_path.parent
    chunks_path = art_dir / "chunks.json"
    chunks: list[DocumentChunk] = []
    if chunks_path.exists():
        raw_chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
        chunks = [DocumentChunk.model_validate(c) for c in raw_chunks]

    docs_rows = db.list_documents(agent_def.run_id)
    doc_paths = [r["path"] for r in docs_rows]
    return AgentRuntime(agent_def=agent_def, chunks=chunks, document_paths=doc_paths)
