from __future__ import annotations

from backend.app.models.schemas import (
    AgentDefinition,
    EvalResult,
    GroundabilityReport,
    OptimizationLog,
    QualityReport,
    Scorecard,
)


def generate_quality_report(
    run_id: str,
    agent_def: AgentDefinition,
    groundability: GroundabilityReport,
    scorecards: list[Scorecard],
    final_results: list[EvalResult],
    optimization_logs: list[OptimizationLog],
    telemetry: dict[str, object] | None = None,
) -> QualityReport:
    """Produce an honest, evidence-based quality report explaining passes, failures, and limitations."""
    initial_score = scorecards[0].overall_score if scorecards else 0.0
    final_sc = scorecards[-1]
    final_score = final_sc.overall_score
    delta = round(final_score - initial_score, 4)

    remaining_failures = [
        {
            "test_id": r.test_id,
            "case_type": r.case_type.value,
            "question": r.question,
            "failure_category": r.failure_category.value,
            "score": r.overall_score,
            "judge_explanation": r.judge_explanation,
        }
        for r in final_results
        if not r.passed
    ]

    known_limitations: list[str] = []
    if groundability.flagged_gaps:
        known_limitations.extend(groundability.flagged_gaps[:5])
    if remaining_failures:
        cats = sorted({f["failure_category"] for f in remaining_failures})
        known_limitations.append(
            f"{len(remaining_failures)} of {final_sc.total_cases} evaluation cases still fail "
            f"(categories: {', '.join(cats)})."
        )
    if not known_limitations:
        known_limitations.append(
            "Evaluation covers generated test cases from current documents; unseen phrasing or future document updates require re-evaluation."
        )

    pct = round(final_score * 100, 1)
    init_pct = round(initial_score * 100, 1)
    honest_assessment = (
        f"Agent '{agent_def.agent_name}' achieved an overall evaluation score of {pct}% "
        f"({final_sc.passed_cases}/{final_sc.total_cases} cases passed) after {len(optimization_logs)} "
        f"optimization iteration(s), starting from {init_pct}%. "
        f"Groundedness={round(final_sc.groundedness * 100, 1)}%, "
        f"Factual Correctness={round(final_sc.factual_correctness * 100, 1)}%, "
        f"Refusal Accuracy={round(final_sc.refusal_accuracy * 100, 1)}%."
    )
    if remaining_failures:
        honest_assessment += (
            f" {len(remaining_failures)} case(s) remain below threshold and are documented in remaining_failures."
        )

    return QualityReport(
        run_id=run_id,
        agent_id=agent_def.agent_id,
        agent_name=agent_def.agent_name,
        status="completed",
        initial_score=initial_score,
        final_score=final_score,
        improvement_delta=delta,
        iterations_completed=len(optimization_logs),
        total_test_cases=final_sc.total_cases,
        passed_cases=final_sc.passed_cases,
        failed_cases=final_sc.failed_cases,
        groundability_summary=groundability,
        scorecard=final_sc,
        iteration_scorecards=scorecards,
        optimization_logs=optimization_logs,
        remaining_failures=remaining_failures,
        known_limitations=known_limitations,
        honest_assessment=honest_assessment,
        telemetry=telemetry or {},
    )
