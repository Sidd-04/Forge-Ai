from __future__ import annotations

import logging
from typing import Any

from backend.app.models.schemas import (
    DocumentChunk,
    GroundabilityItem,
    GroundabilityReport,
    RequirementsDocument,
    SupportLevel,
)
from backend.app.prompts.factory_prompts import GROUNDABILITY_GUARD_PROMPT
from backend.app.services.llm_client import get_llm_client
from backend.app.services.vector_store import HybridVectorStore

logger = logging.getLogger("forgeai.groundability")


def check_groundability(
    requirements: RequirementsDocument,
    chunks: list[DocumentChunk],
    vector_store: HybridVectorStore,
) -> GroundabilityReport:
    """Verify whether uploaded documents support requested capabilities."""
    if not chunks:
        return GroundabilityReport(
            overall_status=SupportLevel.UNSUPPORTED,
            unsupported_count=max(1, len(requirements.must_answer_topics)),
            items=[
                GroundabilityItem(
                    requirement=t,
                    status=SupportLevel.UNSUPPORTED,
                    evidence_sources=[],
                    explanation="No document chunks were extracted.",
                )
                for t in (requirements.must_answer_topics or [requirements.scope])
            ],
            flagged_gaps=["No readable knowledge documents were provided."],
            safe_to_proceed=False,
        )

    # Gather targeted evidence from vector store for each must-answer topic
    topics = requirements.must_answer_topics or [requirements.scope]
    evidence_blocks: list[str] = []
    seen_chunks: set[str] = set()
    for topic in topics[:10]:
        hits = vector_store.search(topic, top_k=3, similarity_threshold=0.05)
        for h in hits:
            cid = h["chunk_id"]
            if cid not in seen_chunks:
                seen_chunks.add(cid)
                evidence_blocks.append(f"[{h['filename']} | score={h['score']}]\n{h['text'][:450]}")

    # Also include first chunk of each unique source file so nothing is missed
    seen_files: set[str] = set()
    for c in chunks:
        if c.filename not in seen_files:
            seen_files.add(c.filename)
            if c.chunk_id not in seen_chunks:
                evidence_blocks.append(f"[{c.filename} | intro]\n{c.text[:400]}")

    llm = get_llm_client()
    prompt = GROUNDABILITY_GUARD_PROMPT.format(
        scope=requirements.scope,
        must_answer_topics=topics,
        missing_information=requirements.missing_information,
        document_evidence="\n\n".join(evidence_blocks[:18]),
    )
    data: dict[str, Any] = llm.chat_json(
        messages=[
            {"role": "system", "content": "You are a strict groundability auditor. Output valid JSON only."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.1,
    )

    items: list[GroundabilityItem] = []
    sup = part = unsup = 0
    for raw in data.get("items", []):
        if not isinstance(raw, dict):
            continue
        status_str = str(raw.get("status", "partially_supported")).lower()
        if status_str not in {"supported", "partially_supported", "unsupported"}:
            status_str = "partially_supported"
        lvl = SupportLevel(status_str)
        if lvl == SupportLevel.SUPPORTED:
            sup += 1
        elif lvl == SupportLevel.PARTIALLY_SUPPORTED:
            part += 1
        else:
            unsup += 1
        items.append(
            GroundabilityItem(
                requirement=str(raw.get("requirement", "")),
                status=lvl,
                evidence_sources=[str(s) for s in raw.get("evidence_sources", [])],
                explanation=str(raw.get("explanation", "")),
            )
        )

    overall_str = str(data.get("overall_status", "supported")).lower()
    if overall_str not in {"supported", "partially_supported", "unsupported"}:
        overall_str = "unsupported" if sup == 0 and unsup > 0 else ("partially_supported" if unsup > 0 or part > 0 else "supported")
    overall = SupportLevel(overall_str)

    flagged_gaps = [str(g) for g in data.get("flagged_gaps", []) if str(g).strip()]
    for it in items:
        if it.status == SupportLevel.UNSUPPORTED and it.requirement not in flagged_gaps:
            flagged_gaps.append(f"Unsupported: {it.requirement} — {it.explanation}")

    return GroundabilityReport(
        overall_status=overall,
        supported_count=sup,
        partially_supported_count=part,
        unsupported_count=unsup,
        items=items,
        flagged_gaps=flagged_gaps,
        safe_to_proceed=(sup > 0 or part > 0),
    )
