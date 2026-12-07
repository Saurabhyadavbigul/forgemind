"""Pydantic input / output schemas of the ForgeMind tools (docs/PLAN_V2.md section 3.2).

The input models are what an LLM (agent, step 4) or an MCP client (step 6) fills in, so every field
has a description and tight bounds. Output models are what the caller gets back as JSON.
"""
from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from forgemind.retrieval.vector_store import EQUIPMENT_TYPES, SOURCE_TYPES

SourceType = Literal["manual", "sop", "log"]
EquipmentType = Literal["motor", "pump", "compressed_air", "safety", "defect", "other"]
Priority = Literal["low", "medium", "high", "critical"]
Status = Literal["draft", "confirmed", "rejected"]

assert set(SourceType.__args__) == set(SOURCE_TYPES) and set(EquipmentType.__args__) == set(EQUIPMENT_TYPES)


class _In(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)   # unknown args are an error


# --------------------------------------------------------------------------- search_manuals
class Passage(BaseModel):
    n: int = Field(description="Evidence number for [n] citations; stable for the whole request")
    chunk_id: str
    citation: str
    text: str
    score: float
    source_type: SourceType
    equipment_type: EquipmentType


class SearchManualsInput(_In):
    query: str = Field(min_length=3, max_length=500,
                       description="What to look up in the manuals, SOPs and logs, in English if possible")
    k: int = Field(5, ge=1, le=8, description="Number of passages to return")
    source_type: list[SourceType] | None = Field(
        None, description="Only these source types: manual, sop (standard operating procedure), log")
    equipment_type: list[EquipmentType] | None = Field(
        None, description="Only passages about this equipment: motor, pump, compressed_air, safety, defect, other")


class SearchManualsOutput(BaseModel):
    passages: list[Passage]
    confidence: float | None = Field(description="Top rerank score (None without a reranker)")
    below_threshold: bool = Field(description="True when the best passage is below the abstain threshold: "
                                              "the manuals probably do not cover this")
    language: Literal["en", "hinglish", "hi"]
    searched_as: list[str] = Field(description="Queries actually searched ([English translation, original])")


# --------------------------------------------------------------------------- lookup_maintenance_logs
class LogLookupInput(_In):
    equipment: str | None = Field(None, max_length=80, description="Equipment name or part of it, e.g. 'pump'")
    symptom: str | None = Field(None, max_length=200, description="Symptom words, e.g. 'bearing noise'")
    area: str | None = Field(None, max_length=80, description="Plant area, e.g. 'Sinter plant'")
    limit: int = Field(5, ge=1, le=20)


class LogRecord(BaseModel):
    log_id: str
    date: date
    equipment: str
    area: str
    symptom: str
    root_cause: str
    action: str
    downtime_hours: float
    note: str
    n: int | None = Field(None, description="Evidence number when this row is in the search index")
    chunk_id: str | None = None


class LogLookupOutput(BaseModel):
    records: list[LogRecord]
    total_matches: int
    synthetic: bool = Field(description="True when the log rows are synthetic demo data (say so to the user)")
    source: str


# --------------------------------------------------------------------------- detect_defect
class DefectInput(_In):
    image_b64: str | None = Field(None, description="Base64 image of the steel surface (JPG/PNG/BMP, <= 5 MB)")
    defect_label: str | None = Field(None, max_length=40,
                                     description="Defect type chosen by the user when there is no image or model")


class DefectOutput(BaseModel):
    available: bool = Field(description="False when no defect model is installed")
    label: str | None
    confidence: float | None
    area_pct: float | None
    source: Literal["model", "manual"] | None
    query_hint: str | None = Field(description="Search text for the matching SOP section")
    known_labels: list[str]


# --------------------------------------------------------------------------- answer_from_manuals
class AnswerInput(_In):
    question: str = Field(min_length=1, max_length=1000, description="The maintenance question to answer")


class AnswerOutput(BaseModel):
    text: str
    citations: list[Passage]
    route: str
    abstained: bool
    language: str
    translated_query: str | None


# --------------------------------------------------------------------------- work orders
class CitationRef(BaseModel):
    chunk_id: str
    citation: str


class CauseInput(_In):
    cause: str = Field(min_length=3, max_length=300)
    chunk_ids: list[str] = Field(min_length=1, max_length=4,
                                 description="chunk_id of the passages that support this cause")


class Cause(BaseModel):
    cause: str
    citations: list[CitationRef]


class WorkOrderDraftInput(_In):
    equipment: str = Field(min_length=2, max_length=80)
    area: str | None = Field(None, max_length=80)
    symptom: str = Field(min_length=3, max_length=300)
    priority: Priority
    steps: list[str] = Field(min_length=1, max_length=12, description="Repair / inspection steps, in order")
    safety_steps: list[str] = Field(default_factory=list, max_length=6,
                                    description="Isolation / lockout / PPE steps from the manuals")
    parts: list[str] = Field(default_factory=list, max_length=10)
    citation_chunk_ids: list[str] = Field(min_length=1, max_length=10,
                                          description="chunk_id of passages returned earlier in this request")
    defect_label: str | None = Field(None, max_length=40)
    likely_causes: list[CauseInput] = Field(default_factory=list, max_length=5,
                                            description="Likely causes, each with the chunk_ids that support it; "
                                                        "causes without returned evidence are dropped")
    open_questions: list[str] = Field(default_factory=list, max_length=5,
                                      description="What the technician should still verify on site")

    @field_validator("steps", "safety_steps", "parts", "open_questions")
    @classmethod
    def _no_empty_items(cls, v: list[str]) -> list[str]:
        v = [s.strip() for s in v]
        if any(not s for s in v):
            raise ValueError("items must not be empty")
        if any(len(s) > 300 for s in v):
            raise ValueError("each item must be at most 300 characters")
        return v


class WorkOrder(BaseModel):
    id: str
    created_at: datetime
    status: Status = "draft"
    equipment: str
    area: str | None
    symptom: str
    priority: Priority
    lockout_required: bool
    safety_steps: list[str]
    steps: list[str]
    parts: list[str]
    citations: list[CitationRef]
    defect_label: str | None
    language: str
    request_id: str
    likely_causes: list[Cause] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)
    confidence: float | None = Field(None, description="Best rerank confidence of this request's searches")
    confirmed_by: str | None = None          # who decided (confirmed or rejected)
    confirmed_at: datetime | None = None
    decision_reason: str | None = None       # required for a rejection


class WorkOrderDraftOutput(BaseModel):
    work_order: WorkOrder
    needs_confirmation: Literal[True] = True
    warnings: list[str] = Field(default_factory=list)


class GetWorkOrderInput(_In):
    work_order_id: str = Field(pattern=r"^WO-\d{8}-[0-9a-f]{6}$")
