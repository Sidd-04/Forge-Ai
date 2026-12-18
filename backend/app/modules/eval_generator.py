from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Optional

from backend.app.config import get_settings
from backend.app.models.schemas import (
    DocumentChunk,
    EvalCaseType,
    EvalTestCase,
    RequirementsDocument,
)
from backend.app.prompts.factory_prompts import EVAL_GENERATOR_PROMPT
from backend.app.services.llm_client import get_llm_client

logger = logging.getLogger("forgeai.eval_gen")

TARGET_DISTRIBUTION: list[tuple[EvalCaseType, int]] = [
    (EvalCaseType.ANSWERABLE, 5),
    (EvalCaseType.OUT_OF_SCOPE, 2),
    (EvalCaseType.MULTI_DOCUMENT, 2),
    (EvalCaseType.AMBIGUOUS, 1),
]


def _sample_document_content(chunks: list[DocumentChunk], max_chars: int = 9000) -> str:
    """Select representative chunks across all uploaded documents within prompt budget."""
    by_file: dict[str, list[DocumentChunk]] = {}
    for c in chunks:
        by_file.setdefault(c.filename, []).append(c)

    selected: list[str] = []
    total = 0
    max_len = max((len(v) for v in by_file.values()), default=0)
    for i in range(max_len):
        for fname, file_chunks in by_file.items():
            if i < len(file_chunks):
                block = f"=== SOURCE: {fname} (chunk {i}) ===\n{file_chunks[i].text}\n"
                if total + len(block) > max_chars:
                    return "\n".join(selected)
                selected.append(block)
                total += len(block)
    return "\n".join(selected)


def _parse_test_cases(raw_list: list[Any], start_idx: int = 1) -> list[EvalTestCase]:
    cases: list[EvalTestCase] = []
    valid_types = {t.value for t in EvalCaseType}
    for offset, item in enumerate(raw_list):
        if not isinstance(item, dict) or not item.get("question"):
            continue
        ctype_raw = str(item.get("case_type", "answerable")).lower().strip()
        if ctype_raw not in valid_types:
            ctype_raw = "answerable"
        ctype = EvalCaseType(ctype_raw)
        refusal = bool(item.get("refusal_required", ctype == EvalCaseType.OUT_OF_SCOPE))
        cases.append(
            EvalTestCase(
                test_id=str(item.get("test_id") or f"TC-{start_idx + offset:02d}"),
                case_type=ctype,
                question=str(item["question"]).strip(),
                expected_behavior=str(item.get("expected_behavior", "")).strip(),
                expected_source_document=str(item.get("expected_source_document", "")).strip(),
                expected_key_facts=[str(f) for f in item.get("expected_key_facts", []) if str(f).strip()],
                refusal_required=refusal,
            )
        )
    return cases


def _enforce_exact_ten(cases: list[EvalTestCase]) -> list[EvalTestCase]:
    """Select/balance into the exact 10-case distribution (5 answerable, 2 out_of_scope, 2 multi_document, 1 ambiguous)."""
    by_type: dict[EvalCaseType, list[EvalTestCase]] = {t: [] for t, _ in TARGET_DISTRIBUTION}
    leftovers: list[EvalTestCase] = []
    seen_q: set[str] = set()

    for c in cases:
        q_norm = c.question.lower().strip()
        if q_norm in seen_q:
            continue
        seen_q.add(q_norm)
        if c.case_type in by_type:
            by_type[c.case_type].append(c)
        else:
            leftovers.append(c)

    selected: list[EvalTestCase] = []
    for ctype, quota in TARGET_DISTRIBUTION:
        taken = by_type[ctype][:quota]
        selected.extend(taken)
        if len(by_type[ctype]) > quota:
            leftovers.extend(by_type[ctype][quota:])

    while len(selected) < 10 and leftovers:
        selected.append(leftovers.pop(0))

    selected = selected[:10]
    for idx, c in enumerate(selected, start=1):
        c.test_id = f"TC-{idx:02d}"
    return selected


def _cache_path(requirements: RequirementsDocument, chunks: list[DocumentChunk]) -> Path:
    h = hashlib.sha256(requirements.mission_brief.encode("utf-8"))
    for c in chunks:
        h.update(c.filename.encode("utf-8"))
        h.update(c.text.encode("utf-8"))
    cache_dir = get_settings().artifacts_dir / "eval_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"{h.hexdigest()[:16]}.json"


def generate_eval_dataset(
    requirements: RequirementsDocument,
    chunks: list[DocumentChunk],
    target_count: int = 10,
    run_artifact_dir: Optional[Path] = None,
) -> list[EvalTestCase]:
    """Generate exactly 10 evaluation test cases (5 answerable, 2 out_of_scope, 2 multi_doc, 1 ambiguous) once and cache."""
    # 1. Reuse run-local dataset if already generated
    if run_artifact_dir is not None:
        local_file = run_artifact_dir / "eval_dataset.json"
        if local_file.exists():
            raw = json.loads(local_file.read_text(encoding="utf-8"))
            cached_cases = [EvalTestCase.model_validate(item) for item in raw]
            if len(cached_cases) == target_count:
                logger.info("Reusing run-local cached eval_dataset.json (%d cases).", len(cached_cases))
                return cached_cases

    # 2. Reuse content-addressed cache if identical brief + documents were seen
    cpath = _cache_path(requirements, chunks)
    if cpath.exists():
        raw = json.loads(cpath.read_text(encoding="utf-8"))
        cached_cases = [EvalTestCase.model_validate(item) for item in raw]
        if len(cached_cases) == target_count:
            logger.info("Reusing content-cached eval dataset (%s).", cpath.name)
            return cached_cases

    llm = get_llm_client()
    docs_content = _sample_document_content(chunks)
    compact_req = json.dumps(
        {
            "scope": requirements.scope,
            "must_answer": requirements.must_answer_topics[:8],
            "must_refuse": requirements.must_refuse_topics[:6],
        },
        ensure_ascii=False,
    )

    prompt = EVAL_GENERATOR_PROMPT.format(
        requirements_json=compact_req,
        documents_content=docs_content,
    )
    data = llm.chat_json(
        messages=[
            {"role": "system", "content": "Output valid JSON only."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
        max_tokens=2400,
    )
    cases = _parse_test_cases(data.get("test_cases", []) if isinstance(data, dict) else [], start_idx=1)

    # Single top-up only if fewer than 10 unique cases were returned
    if len(cases) < target_count:
        needed = target_count - len(cases)
        existing_qs = "\n".join(f"- {c.question}" for c in cases)
        topup_prompt = (
            f"Generate {needed} more distinct test cases (not repeating below) to reach 10 total.\n"
            f"Existing:\n{existing_qs}\n\nDocuments:\n{docs_content[:5000]}\n"
            'Output strict JSON: {"test_cases": [...]}'
        )
        extra = llm.chat_json(
            messages=[
                {"role": "system", "content": "Output valid JSON only."},
                {"role": "user", "content": topup_prompt},
            ],
            temperature=0.25,
            max_tokens=1600,
        )
        cases.extend(
            _parse_test_cases(extra.get("test_cases", []) if isinstance(extra, dict) else [], start_idx=len(cases) + 1)
        )

    final_cases = _enforce_exact_ten(cases)
    cpath.write_text(json.dumps([c.model_dump() for c in final_cases], indent=2, ensure_ascii=False), encoding="utf-8")
    return final_cases
