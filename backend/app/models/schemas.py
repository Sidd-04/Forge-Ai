from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional
from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class StageStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class RunStatus(str, Enum):
    CREATED = "created"
    INTERVIEWING = "interviewing"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class SupportLevel(str, Enum):
    SUPPORTED = "supported"
    PARTIALLY_SUPPORTED = "partially_supported"
    UNSUPPORTED = "unsupported"


class FailureCategory(str, Enum):
    NONE = "none"
    RETRIEVAL_MISS = "retrieval_miss"
    PROMPT_DEFECT = "prompt_defect"
    HALLUCINATION = "hallucination"
    WRONG_REFUSAL = "wrong_refusal"


class DocumentInfo(BaseModel):
    doc_id: str
    filename: str
    file_type: str
    size_bytes: int
    char_count: int = 0
    chunk_count: int = 0
    summary: str = ""
    path: str = ""


class DocumentChunk(BaseModel):
    chunk_id: str
    doc_id: str
    filename: str
    file_type: str
    chunk_index: int
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class ClarifyingQuestion(BaseModel):
    question_id: str
    question: str
    rationale: str = ""
    suggested_options: list[str] = Field(default_factory=list)


class InterviewAnswer(BaseModel):
    question_id: str
    question: str
    answer: str


class GroundabilityItem(BaseModel):
    requirement: str
    status: SupportLevel
    evidence_sources: list[str] = Field(default_factory=list)
    explanation: str = ""


class GroundabilityReport(BaseModel):
    overall_status: SupportLevel
    supported_count: int = 0
    partially_supported_count: int = 0
    unsupported_count: int = 0
    items: list[GroundabilityItem] = Field(default_factory=list)
    flagged_gaps: list[str] = Field(default_factory=list)
    safe_to_proceed: bool = True


class RequirementsDocument(BaseModel):
    agent_name: str
    mission_brief: str
    scope: str
    audience: str
    tone: str
    must_answer_topics: list[str] = Field(default_factory=list)
    must_refuse_topics: list[str] = Field(default_factory=list)
    knowledge_sources: list[str] = Field(default_factory=list)
    required_tools: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    clarifying_qa: list[InterviewAnswer] = Field(default_factory=list)
    groundability: Optional[GroundabilityReport] = None
    created_at: str = Field(default_factory=utc_now_iso)


class KnowledgeConfig(BaseModel):
    chunking_strategy: str = "recursive_sentence"
    chunk_size: int = 600
    chunk_overlap: int = 100
    embedding_model: str = "all-MiniLM-L6-v2"
    retrieval_strategy: str = "hybrid_dense_bm25"
    top_k: int = 5
    similarity_threshold: float = 0.25
    source_files: list[str] = Field(default_factory=list)


class OutputContract(BaseModel):
    format: str = "markdown_with_citations"
    citation_style: str = "[Source: filename]"
    require_citations: bool = True
    refusal_policy: str = (
        "If the uploaded documents and authorized tools do not contain sufficient evidence "
        "to answer the question, clearly refuse and state what information is missing."
    )
    max_response_words: int = 350


class ToolSpec(BaseModel):
    name: str
    description: str
    reason: str = ""
    input_schema: dict[str, Any] = Field(default_factory=dict)


class AgentDefinition(BaseModel):
    agent_id: str
    run_id: str
    agent_name: str
    category: str = "General"
    description: str
    system_prompt: str
    knowledge_config: KnowledgeConfig
    selected_tools: list[ToolSpec] = Field(default_factory=list)
    output_contract: OutputContract = Field(default_factory=OutputContract)
    must_answer_topics: list[str] = Field(default_factory=list)
    must_refuse_topics: list[str] = Field(default_factory=list)
    unsupported_warnings: list[str] = Field(default_factory=list)
    version: int = 1
    created_at: str = Field(default_factory=utc_now_iso)


class EvalCaseType(str, Enum):
    ANSWERABLE = "answerable"
    OUT_OF_SCOPE = "out_of_scope"
    AMBIGUOUS = "ambiguous"
    MULTI_DOCUMENT = "multi_document"
    EDGE_CASE = "edge_case"


class EvalTestCase(BaseModel):
    test_id: str
    case_type: EvalCaseType
    question: str
    expected_behavior: str
    expected_source_document: str = ""
    expected_key_facts: list[str] = Field(default_factory=list)
    refusal_required: bool = False


class EvalResult(BaseModel):
    test_id: str
    case_type: EvalCaseType
    question: str
    expected_behavior: str
    expected_source_document: str = ""
    expected_key_facts: list[str] = Field(default_factory=list)
    refusal_required: bool = False
    generated_response: str = ""
    retrieved_sources: list[dict[str, Any]] = Field(default_factory=list)
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    groundedness_score: float = 0.0
    factual_correctness_score: float = 0.0
    citation_accuracy_score: float = 0.0
    refusal_correctness_score: float = 0.0
    overall_score: float = 0.0
    passed: bool = False
    failure_category: FailureCategory = FailureCategory.NONE
    judge_explanation: str = ""
    grounding_evidence: list[str] = Field(default_factory=list)


class Scorecard(BaseModel):
    run_id: str
    iteration: int
    total_cases: int
    passed_cases: int
    failed_cases: int
    overall_score: float
    groundedness: float
    factual_correctness: float
    citation_accuracy: float
    refusal_accuracy: float
    failure_breakdown: dict[str, int] = Field(default_factory=dict)
    timestamp: str = Field(default_factory=utc_now_iso)


class OptimizationLog(BaseModel):
    iteration: int
    previous_score: float
    new_score: float
    failure_category: FailureCategory
    problem_identified: str
    targeted_change: str
    reason: str
    affected_test_cases: list[str] = Field(default_factory=list)
    changes_applied: dict[str, Any] = Field(default_factory=dict)
    timestamp: str = Field(default_factory=utc_now_iso)


class QualityReport(BaseModel):
    run_id: str
    agent_id: str
    agent_name: str
    status: str
    initial_score: float
    final_score: float
    improvement_delta: float
    iterations_completed: int
    total_test_cases: int
    passed_cases: int
    failed_cases: int
    groundability_summary: Optional[GroundabilityReport] = None
    scorecard: Scorecard
    iteration_scorecards: list[Scorecard] = Field(default_factory=list)
    optimization_logs: list[OptimizationLog] = Field(default_factory=list)
    remaining_failures: list[dict[str, Any]] = Field(default_factory=list)
    known_limitations: list[str] = Field(default_factory=list)
    honest_assessment: str = ""
    telemetry: dict[str, Any] = Field(default_factory=dict)
    generated_at: str = Field(default_factory=utc_now_iso)


class PipelineStageState(BaseModel):
    stage_id: str
    stage_name: str
    order: int
    status: StageStatus = StageStatus.PENDING
    description: str = ""
    logs: list[str] = Field(default_factory=list)
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    error: Optional[str] = None
    details: dict[str, Any] = Field(default_factory=dict)


class CreateRunRequest(BaseModel):
    agent_name: str = Field(..., min_length=2, max_length=120)
    mission_brief: str = Field(..., min_length=10, max_length=5000)
    category: str = "General"


class SubmitInterviewRequest(BaseModel):
    answers: list[InterviewAnswer] = Field(default_factory=list)


class ChatMessageRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    history: list[dict[str, str]] = Field(default_factory=list)


class SettingsUpdateRequest(BaseModel):
    llm_provider: Optional[str] = None
    fallback_provider: Optional[str] = None
    model: Optional[str] = None
    fallback_model: Optional[str] = None
    groq_api_key: Optional[str] = None
    gemini_api_key: Optional[str] = None
    ollama_base_url: Optional[str] = None
    openai_base_url: Optional[str] = None
    openai_api_key: Optional[str] = None
    embedding_model: Optional[str] = None
    default_top_k: Optional[int] = None
    default_similarity_threshold: Optional[float] = None
    max_optimization_iterations: Optional[int] = None
    pass_threshold: Optional[float] = None
