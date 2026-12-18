from __future__ import annotations

import logging
from typing import Any

from backend.app.models.schemas import (
    AgentDefinition,
    EvalResult,
    FailureCategory,
    OptimizationLog,
    Scorecard,
)
from backend.app.prompts.factory_prompts import CRITIC_OPTIMIZER_PROMPT
from backend.app.services.llm_client import get_llm_client

logger = logging.getLogger("forgeai.critic")


def apply_targeted_optimization(
    agent_def: AgentDefinition,
    eval_results: list[EvalResult],
    prev_scorecard: Scorecard,
    iteration: int,
) -> tuple[AgentDefinition, OptimizationLog]:
    """Diagnose failures and apply ONE targeted surgical fix (never full regeneration)."""
    failed = [r for r in eval_results if not r.passed]
    if not failed:
        return agent_def, OptimizationLog(
            iteration=iteration,
            previous_score=prev_scorecard.overall_score,
            new_score=prev_scorecard.overall_score,
            failure_category=FailureCategory.NONE,
            problem_identified="No failed test cases remaining.",
            targeted_change="No modification needed.",
            reason="All evaluation cases passed.",
        )

    failed_summary_lines = []
    for r in failed[:8]:
        failed_summary_lines.append(
            f"- {r.test_id} [{r.failure_category.value}] (score={r.overall_score:.2f}): "
            f"Q='{r.question[:120]}' | Judge: {r.judge_explanation[:160]}"
        )

    llm = get_llm_client()
    prompt = CRITIC_OPTIMIZER_PROMPT.format(
        top_k=agent_def.knowledge_config.top_k,
        similarity_threshold=agent_def.knowledge_config.similarity_threshold,
        chunk_size=agent_def.knowledge_config.chunk_size,
        system_prompt=agent_def.system_prompt,
        failure_summary=prev_scorecard.failure_breakdown,
        failed_cases_text="\n".join(failed_summary_lines),
    )

    plan: dict[str, Any] = llm.chat_json(
        messages=[
            {"role": "system", "content": "You are a surgical AI agent critic-optimizer. Output valid JSON only."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.1,
        max_tokens=900,
    )

    updated = agent_def.model_copy(deep=True)
    updated.version += 1
    changes_applied: dict[str, Any] = {}

    new_top_k = plan.get("new_top_k")
    if isinstance(new_top_k, (int, float)) and 3 <= int(new_top_k) <= 10:
        if int(new_top_k) != updated.knowledge_config.top_k:
            changes_applied["top_k"] = {
                "from": updated.knowledge_config.top_k,
                "to": int(new_top_k),
            }
            updated.knowledge_config.top_k = int(new_top_k)

    new_thresh = plan.get("new_similarity_threshold")
    if isinstance(new_thresh, (int, float)) and 0.05 <= float(new_thresh) <= 0.45:
        if round(float(new_thresh), 3) != round(updated.knowledge_config.similarity_threshold, 3):
            changes_applied["similarity_threshold"] = {
                "from": updated.knowledge_config.similarity_threshold,
                "to": round(float(new_thresh), 3),
            }
            updated.knowledge_config.similarity_threshold = round(float(new_thresh), 3)

    patch = str(plan.get("prompt_patch_instruction", "")).strip()
    if patch:
        updated.system_prompt = (
            updated.system_prompt.rstrip()
            + f"\n\n[Optimization Patch v{updated.version}]: {patch}"
        )
        changes_applied["system_prompt_patch"] = patch

    # Fallback surgical nudge if LLM returned no concrete change
    if not changes_applied:
        dominant = max(
            prev_scorecard.failure_breakdown.items(),
            key=lambda kv: kv[1],
            default=("prompt_defect", 1),
        )[0]
        if dominant == "retrieval_miss":
            old_k = updated.knowledge_config.top_k
            updated.knowledge_config.top_k = min(9, old_k + 2)
            updated.knowledge_config.similarity_threshold = max(0.12, round(updated.knowledge_config.similarity_threshold - 0.05, 2))
            changes_applied["top_k"] = {"from": old_k, "to": updated.knowledge_config.top_k}
        else:
            patch = (
                "Ensure every factual claim cites [Source: filename], include exact numbers/codes from context, "
                "and only refuse when the context truly lacks the answer."
            )
            updated.system_prompt += f"\n\n[Optimization Patch v{updated.version}]: {patch}"
            changes_applied["system_prompt_patch"] = patch

    cat_raw = str(plan.get("primary_failure_category", "prompt_defect")).lower().strip()
    valid_cats = {c.value for c in FailureCategory}
    fcat = FailureCategory(cat_raw) if cat_raw in valid_cats else FailureCategory.PROMPT_DEFECT

    log = OptimizationLog(
        iteration=iteration,
        previous_score=prev_scorecard.overall_score,
        new_score=prev_scorecard.overall_score,  # Updated after re-evaluation
        failure_category=fcat,
        problem_identified=str(plan.get("problem_identified", "Targeted failures detected in evaluation.")),
        targeted_change=str(plan.get("targeted_change", f"Applied surgical changes: {list(changes_applied.keys())}")),
        reason=str(plan.get("reason", "Improve groundedness, retrieval coverage, and refusal precision.")),
        affected_test_cases=[r.test_id for r in failed],
        changes_applied=changes_applied,
    )
    return updated, log
