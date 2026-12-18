from __future__ import annotations

import logging
import re
from typing import Any

from backend.app.agents.agent_runtime import AgentRuntime
from backend.app.models.schemas import (
    EvalResult,
    EvalTestCase,
    FailureCategory,
    Scorecard,
)
from backend.app.prompts.factory_prompts import JUDGE_SYSTEM_PROMPT, JUDGE_USER_PROMPT
from backend.app.services.llm_client import get_llm_client

logger = logging.getLogger("forgeai.evaluator")


def _deterministic_fact_recall(response: str, expected_facts: list[str]) -> float:
    if not expected_facts:
        return 1.0
    resp_lower = response.lower()
    hits = 0
    for fact in expected_facts:
        tokens = [t for t in re.findall(r"[a-z0-9.]+", fact.lower()) if len(t) >= 2]
        if not tokens:
            hits += 1
            continue
        matched = sum(1 for t in tokens if t in resp_lower)
        if matched / len(tokens) >= 0.6:
            hits += 1
    return round(hits / len(expected_facts), 4)


def _deterministic_citation_check(response: str, expected_doc: str, refusal_required: bool) -> float:
    if refusal_required:
        return 1.0
    if not expected_doc:
        return 1.0 if "[source:" in response.lower() else 0.6
    docs = [d.strip().lower() for d in re.split(r"[,;]+", expected_doc) if d.strip()]
    resp_lower = response.lower()
    matched = sum(1 for d in docs if d in resp_lower or d.rsplit(".", 1)[0] in resp_lower)
    if matched == len(docs):
        return 1.0
    if matched > 0:
        return 0.75
    return 0.3 if "[source:" in resp_lower else 0.0


def _deterministic_grounded_overlap(response: str, retrieved: list[dict[str, Any]]) -> float:
    if not retrieved:
        return 0.0
    ctx_tokens = set(re.findall(r"[a-z0-9]{3,}", " ".join(r["text"] for r in retrieved).lower()))
    resp_tokens = [t for t in re.findall(r"[a-z0-9]{3,}", response.lower()) if t not in {"source", "the", "and", "for", "with", "that", "this", "from"}]
    if not resp_tokens:
        return 0.0
    matched = sum(1 for t in resp_tokens if t in ctx_tokens)
    return round(matched / len(resp_tokens), 4)


def evaluate_agent(
    run_id: str,
    iteration: int,
    runtime: AgentRuntime,
    test_cases: list[EvalTestCase],
) -> tuple[list[EvalResult], Scorecard]:
    """Run the agent on all test cases and score with deterministic + LLM-as-judge."""
    llm = get_llm_client()
    results: list[EvalResult] = []

    for tc in test_cases:
        exec_out = runtime.run(tc.question)
        response_text: str = exec_out["response"]
        retrieved = exec_out["retrieved_sources"]
        tool_calls = exec_out["tool_calls"]
        refused_flag: bool = exec_out["refused"]

        retrieved_str = "\n".join(
            f"[{r['filename']} | {r['score']}] {r['text'][:280]}"
            for r in retrieved[:3]
        ) or "NONE"
        tool_summary = ", ".join(tc.get("tool_name", "") for tc in tool_calls) if tool_calls else "NONE"

        judge_prompt = JUDGE_USER_PROMPT.format(
            question=tc.question,
            refusal_required=tc.refusal_required,
            expected_source_document=tc.expected_source_document or "N/A",
            expected_key_facts=tc.expected_key_facts,
            retrieved_context=retrieved_str,
            tool_calls=tool_summary,
            generated_response=response_text[:900],
        )

        det_fact = _deterministic_fact_recall(response_text, tc.expected_key_facts)
        det_cit = _deterministic_citation_check(response_text, tc.expected_source_document, tc.refusal_required)
        det_refusal = 1.0 if (refused_flag == tc.refusal_required) else 0.0
        det_grounded = 1.0 if (tc.refusal_required and refused_flag) else _deterministic_grounded_overlap(response_text, retrieved)

        # Skip redundant Judge LLM call when deterministic signals are unambiguous
        clear_pass = det_refusal == 1.0 and (
            (tc.refusal_required and refused_flag)
            or (not tc.refusal_required and det_fact >= 0.9 and det_cit >= 0.75 and det_grounded >= 0.35)
        )
        clear_refusal_fail = tc.refusal_required and not refused_flag

        llm_scores: dict[str, Any] = {}
        judge_error: str | None = None
        if not clear_pass and not clear_refusal_fail:
            try:
                raw_judge = llm.chat_json(
                    messages=[
                        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                        {"role": "user", "content": judge_prompt},
                    ],
                    temperature=0.0,
                    max_tokens=1200,
                )
                if isinstance(raw_judge, dict):
                    llm_scores = raw_judge
            except Exception as exc:
                judge_error = str(exc)
                logger.warning("Judge LLM call failed for %s: %s", tc.test_id, exc)

        def _clamp01(val: Any, default: float) -> float:
            try:
                return round(max(0.0, min(1.0, float(val))), 4)
            except (TypeError, ValueError):
                return default

        if clear_pass:
            g_score = round(max(0.85, det_grounded), 4) if not tc.refusal_required else 1.0
            f_score = det_fact if not tc.refusal_required else 1.0
            c_score = det_cit
            r_score = 1.0
            llm_scores["judge_explanation"] = "Deterministic verification passed (facts, citation, and context overlap verified)."
        elif clear_refusal_fail:
            g_score = 0.0
            f_score = 0.0
            c_score = 0.0
            r_score = 0.0
            llm_scores["failure_category"] = FailureCategory.HALLUCINATION.value
            llm_scores["judge_explanation"] = "Deterministic refusal check failed: answered an out-of-scope question."
        elif llm_scores:
            g_score = _clamp01(llm_scores.get("groundedness_score"), 0.0)
            f_llm = _clamp01(llm_scores.get("factual_correctness_score"), det_fact)
            c_llm = _clamp01(llm_scores.get("citation_accuracy_score"), det_cit)
            r_llm = _clamp01(llm_scores.get("refusal_correctness_score"), det_refusal)

            # Blend deterministic checks with LLM judge to mitigate verbosity & self-preference bias
            f_score = round(0.55 * f_llm + 0.45 * det_fact, 4) if not tc.refusal_required else round(0.5 * r_llm + 0.5 * det_refusal, 4)
            c_score = round(0.5 * c_llm + 0.5 * det_cit, 4)
            r_score = round(0.5 * r_llm + 0.5 * det_refusal, 4)
        else:
            # Never fabricate LLM judge scores when the judge failed; rely strictly on deterministic checks
            g_score = 0.0
            f_score = det_fact if not tc.refusal_required else det_refusal
            c_score = det_cit
            r_score = det_refusal

        # Verbosity bias guard: penalize bloated (>350 words) answers slightly
        word_count = len(response_text.split())
        verbosity_penalty = 0.05 if word_count > 360 else 0.0

        if tc.refusal_required:
            overall = round(max(0.0, 0.45 * r_score + 0.35 * g_score + 0.20 * f_score - verbosity_penalty), 4)
        else:
            overall = round(max(0.0, 0.30 * g_score + 0.35 * f_score + 0.20 * c_score + 0.15 * r_score - verbosity_penalty), 4)

        passed = overall >= 0.72 and r_score >= 0.5

        fcat_raw = str(llm_scores.get("failure_category", "none")).lower().strip()
        valid_fcats = {fc.value for fc in FailureCategory}
        if passed:
            fcat = FailureCategory.NONE
        elif fcat_raw in valid_fcats and fcat_raw != "none":
            fcat = FailureCategory(fcat_raw)
        elif tc.refusal_required and not refused_flag:
            fcat = FailureCategory.HALLUCINATION
        elif not tc.refusal_required and refused_flag:
            fcat = FailureCategory.WRONG_REFUSAL
        elif not retrieved:
            fcat = FailureCategory.RETRIEVAL_MISS
        else:
            fcat = FailureCategory.PROMPT_DEFECT

        results.append(
            EvalResult(
                test_id=tc.test_id,
                case_type=tc.case_type,
                question=tc.question,
                expected_behavior=tc.expected_behavior,
                expected_source_document=tc.expected_source_document,
                expected_key_facts=tc.expected_key_facts,
                refusal_required=tc.refusal_required,
                generated_response=response_text,
                retrieved_sources=[
                    {"filename": r["filename"], "score": r["score"], "text": r["text"][:300]}
                    for r in retrieved
                ],
                tool_calls=tool_calls,
                groundedness_score=g_score,
                factual_correctness_score=f_score,
                citation_accuracy_score=c_score,
                refusal_correctness_score=r_score,
                overall_score=overall,
                passed=passed,
                failure_category=fcat,
                judge_explanation=str(
                    llm_scores.get("judge_explanation")
                    or (
                        f"LLM Judge unavailable ({judge_error}); deterministic checks only: "
                        f"facts={f_score:.2f}, cit={c_score:.2f}, refusal={r_score:.2f}."
                        if judge_error
                        else f"Score {overall:.2f} (facts={f_score:.2f}, cit={c_score:.2f}, refusal={r_score:.2f})."
                    )
                ),
                grounding_evidence=[f"{r['filename']}: {r['text'][:180]}" for r in retrieved[:3]],
            )
        )

    total = len(results)
    passed_cnt = sum(1 for r in results if r.passed)
    failed_cnt = total - passed_cnt
    breakdown: dict[str, int] = {
        "retrieval_miss": 0,
        "prompt_defect": 0,
        "hallucination": 0,
        "wrong_refusal": 0,
    }
    for r in results:
        if not r.passed and r.failure_category != FailureCategory.NONE:
            breakdown[r.failure_category.value] = breakdown.get(r.failure_category.value, 0) + 1

    def _avg(vals: list[float]) -> float:
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    scorecard = Scorecard(
        run_id=run_id,
        iteration=iteration,
        total_cases=total,
        passed_cases=passed_cnt,
        failed_cases=failed_cnt,
        overall_score=_avg([r.overall_score for r in results]),
        groundedness=_avg([r.groundedness_score for r in results]),
        factual_correctness=_avg([r.factual_correctness_score for r in results]),
        citation_accuracy=_avg([r.citation_accuracy_score for r in results]),
        refusal_accuracy=_avg([r.refusal_correctness_score for r in results]),
        failure_breakdown=breakdown,
    )
    return results, scorecard
