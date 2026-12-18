from __future__ import annotations

import logging
from typing import Any

from backend.app.models.schemas import (
    ClarifyingQuestion,
    DocumentInfo,
    InterviewAnswer,
    RequirementsDocument,
)
from backend.app.prompts.factory_prompts import (
    INTAKE_QUESTIONS_PROMPT,
    REQUIREMENTS_SYNTHESIS_PROMPT,
)
from backend.app.services.llm_client import get_llm_client
from backend.app.tools.tool_registry import TOOL_REGISTRY

logger = logging.getLogger("forgeai.intake")


def _format_docs_summary(documents: list[DocumentInfo]) -> str:
    if not documents:
        return "No documents uploaded."
    lines = []
    for d in documents:
        lines.append(
            f"- {d.filename} ({d.file_type.upper()}, {d.size_bytes} bytes, {d.chunk_count} chunks): {d.summary}"
        )
    return "\n".join(lines)


def generate_clarifying_questions(
    mission_brief: str,
    documents: list[DocumentInfo],
) -> list[ClarifyingQuestion]:
    """Generate up to 5 dynamic clarifying questions from brief and document summaries."""
    llm = get_llm_client()
    prompt = INTAKE_QUESTIONS_PROMPT.format(
        mission_brief=mission_brief,
        documents_summary=_format_docs_summary(documents),
    )
    data = llm.chat_json(
        messages=[
            {"role": "system", "content": "You are an expert AI requirements interviewer. Output valid JSON only."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
    )
    raw_qs = data.get("questions", []) if isinstance(data, dict) else []
    questions: list[ClarifyingQuestion] = []
    for idx, item in enumerate(raw_qs[:5], start=1):
        if not isinstance(item, dict) or not item.get("question"):
            continue
        questions.append(
            ClarifyingQuestion(
                question_id=str(item.get("question_id") or f"q{idx}"),
                question=str(item["question"]).strip(),
                rationale=str(item.get("rationale", "")).strip(),
                suggested_options=[str(o) for o in item.get("suggested_options", [])[:4]],
            )
        )
    return questions[:5]


def synthesize_requirements(
    agent_name: str,
    mission_brief: str,
    documents: list[DocumentInfo],
    answers: list[InterviewAnswer],
) -> RequirementsDocument:
    """Synthesize structured requirements.json from brief, documents, and Q&A."""
    llm = get_llm_client()
    qa_text = (
        "\n".join(f"Q ({a.question_id}): {a.question}\nA: {a.answer}" for a in answers)
        if answers
        else "No clarifying answers provided; infer conservatively from brief and documents."
    )
    prompt = REQUIREMENTS_SYNTHESIS_PROMPT.format(
        agent_name=agent_name,
        mission_brief=mission_brief,
        documents_summary=_format_docs_summary(documents),
        qa_text=qa_text,
    )
    data: dict[str, Any] = llm.chat_json(
        messages=[
            {"role": "system", "content": "You are an expert AI systems architect. Output valid JSON only."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.1,
    )

    raw_tools = [str(t).strip() for t in data.get("required_tools", [])]
    valid_tools = [t for t in raw_tools if t in TOOL_REGISTRY]

    return RequirementsDocument(
        agent_name=agent_name,
        mission_brief=mission_brief,
        scope=str(data.get("scope", mission_brief)),
        audience=str(data.get("audience", "Internal team members")),
        tone=str(data.get("tone", "Professional, concise, and evidence-based")),
        must_answer_topics=[str(x) for x in data.get("must_answer_topics", [])],
        must_refuse_topics=[str(x) for x in data.get("must_refuse_topics", [])],
        knowledge_sources=[d.filename for d in documents],
        required_tools=valid_tools,
        missing_information=[str(x) for x in data.get("missing_information", [])],
        clarifying_qa=answers,
    )
