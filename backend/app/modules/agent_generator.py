from __future__ import annotations

import json
import uuid
from typing import Any

from backend.app.config import get_settings
from backend.app.models.schemas import (
    AgentDefinition,
    DocumentInfo,
    GroundabilityReport,
    KnowledgeConfig,
    OutputContract,
    RequirementsDocument,
    ToolSpec,
)
from backend.app.prompts.factory_prompts import AGENT_GENERATOR_PROMPT
from backend.app.services.llm_client import get_llm_client
from backend.app.tools.tool_registry import TOOL_REGISTRY


def generate_agent_definition(
    run_id: str,
    requirements: RequirementsDocument,
    groundability: GroundabilityReport,
    documents: list[DocumentInfo],
) -> AgentDefinition:
    """Generate a complete declarative AgentDefinition from requirements & groundability."""
    settings = get_settings()
    llm = get_llm_client()

    tools_desc = "\n".join(
        f"- {name}: {tool.description}" for name, tool in TOOL_REGISTRY.items()
    )
    file_types = sorted({d.file_type for d in documents})

    prompt = AGENT_GENERATOR_PROMPT.format(
        agent_name=requirements.agent_name,
        available_tools=tools_desc,
        requirements_json=requirements.model_dump_json(indent=2),
        groundability_json=groundability.model_dump_json(indent=2),
        file_types=", ".join(file_types),
    )

    data: dict[str, Any] = llm.chat_json(
        messages=[
            {"role": "system", "content": "You are an expert AI agent architect. Output valid JSON only."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.15,
        max_tokens=2200,
    )

    # Validate & enforce tool selection discipline
    selected_tools: list[ToolSpec] = []
    has_csv = any(d.file_type.lower() == "csv" for d in documents)
    for item in data.get("selected_tools", []):
        if isinstance(item, str):
            tname, treason = item, "Selected by agent generator"
        elif isinstance(item, dict):
            tname = str(item.get("name", "")).strip()
            treason = str(item.get("reason", "Selected by agent generator")).strip()
        else:
            continue
        if tname in TOOL_REGISTRY:
            # Guard: do not attach csv_lookup if no CSV exists
            if tname == "csv_lookup" and not has_csv:
                continue
            selected_tools.append(TOOL_REGISTRY[tname].to_spec(reason=treason))

    chunk_size = int(data.get("chunk_size", 600))
    chunk_size = max(350, min(900, chunk_size))
    chunk_overlap = int(data.get("chunk_overlap", 100))
    chunk_overlap = max(40, min(180, chunk_overlap))
    top_k = int(data.get("top_k", settings.forgeai_default_top_k))
    top_k = max(3, min(5, top_k))
    sim_thresh = float(data.get("similarity_threshold", settings.forgeai_default_similarity_threshold))
    sim_thresh = max(0.10, min(0.45, sim_thresh))

    chunk_strategy = str(data.get("chunking_strategy", "recursive_sentence"))
    if chunk_strategy not in {"recursive_sentence", "fixed_char"}:
        chunk_strategy = "recursive_sentence"

    ret_strategy = str(data.get("retrieval_strategy", "hybrid_dense_bm25"))
    if ret_strategy not in {"hybrid_dense_bm25", "dense_only"}:
        ret_strategy = "hybrid_dense_bm25"

    refusal_policy = str(
        data.get(
            "refusal_policy",
            "If the retrieved documents or authorized tools do not contain sufficient evidence, "
            "explicitly refuse to answer and state what information is missing. Never fabricate facts.",
        )
    )

    system_prompt = str(data.get("system_prompt", "")).strip()
    if not system_prompt:
        system_prompt = (
            f"You are {requirements.agent_name}, an AI assistant for {requirements.audience}. "
            f"Tone: {requirements.tone}. Answer strictly using the retrieved context and authorized tools. "
            f"Always cite sources as [Source: filename]. {refusal_policy}"
        )

    if groundability.flagged_gaps and "unsupported" not in system_prompt.lower():
        gaps_note = "; ".join(groundability.flagged_gaps[:5])
        system_prompt += (
            f"\n\nIMPORTANT GROUNDABILITY GUARD: The following topics are NOT supported by the "
            f"uploaded documents and MUST be refused if asked: {gaps_note}."
        )

    return AgentDefinition(
        agent_id=f"agt_{uuid.uuid4().hex[:10]}",
        run_id=run_id,
        agent_name=requirements.agent_name,
        category=str(data.get("category", "General")),
        description=str(data.get("description", requirements.scope)),
        system_prompt=system_prompt,
        knowledge_config=KnowledgeConfig(
            chunking_strategy=chunk_strategy,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            embedding_model=settings.forgeai_embedding_model,
            retrieval_strategy=ret_strategy,
            top_k=top_k,
            similarity_threshold=sim_thresh,
            source_files=[d.filename for d in documents],
        ),
        selected_tools=selected_tools,
        output_contract=OutputContract(
            refusal_policy=refusal_policy,
            require_citations=True,
        ),
        must_answer_topics=requirements.must_answer_topics,
        must_refuse_topics=requirements.must_refuse_topics,
        unsupported_warnings=groundability.flagged_gaps,
    )
