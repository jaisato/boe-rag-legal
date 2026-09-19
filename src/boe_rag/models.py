from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from boe_rag.utils import normalize_date, parse_iso_date


class LegalSection(BaseModel):
    id: str
    title: str
    text: str
    order: int = 0
    kind: str = "section"
    article_number: str | None = None
    effective_from: str | None = None
    published_at: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class LegalDocument(BaseModel):
    id: str
    source: Literal["boe_original", "boe_consolidated", "local"]
    title: str
    sections: list[LegalSection]
    source_url: str | None = None
    eli_url: str | None = None
    publication_date: str | None = None
    effective_date: str | None = None
    updated_at: str | None = None
    fetched_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    official: bool = False
    consolidated_informative: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def text(self) -> str:
        return "\n\n".join(section.text for section in self.sections if section.text.strip())


class Chunk(BaseModel):
    id: str
    document_id: str
    source: str
    title: str
    section_id: str
    section_title: str
    text: str
    chunk_index: int
    source_url: str | None = None
    publication_date: str | None = None
    effective_date: str | None = None
    updated_at: str | None = None
    article_number: str | None = None
    consolidated_informative: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def embedding_text(self) -> str:
        parts = [self.title, self.section_title, self.text]
        return "\n".join(part for part in parts if part and part.strip())


class SearchFilters(BaseModel):
    source: str | None = None
    document_ids: list[str] = Field(default_factory=list)
    article_number: str | None = None
    published_from: str | None = None
    published_to: str | None = None

    @field_validator("published_from", "published_to", mode="before")
    @classmethod
    def normalize_filter_date(cls, value: object) -> str | None:
        if value in (None, ""):
            return None
        parsed = parse_iso_date(str(value))
        if not parsed:
            raise ValueError("Use a valid date in YYYY-MM-DD or YYYYMMDD format")
        return normalize_date(str(value))

    @model_validator(mode="after")
    def valid_date_range(self) -> "SearchFilters":
        if self.published_from and self.published_to and self.published_from > self.published_to:
            raise ValueError("published_from cannot be after published_to")
        return self


class SearchHit(BaseModel):
    chunk: Chunk
    score: float
    dense_score: float | None = None
    lexical_score: float | None = None
    reranker_score: float | None = None


class Citation(BaseModel):
    number: int
    document_id: str
    title: str
    section_title: str
    source_url: str | None = None
    article_number: str | None = None
    score: float
    excerpt: str
    consolidated_informative: bool = False


class RAGAnswer(BaseModel):
    query: str
    answer: str
    citations: list[Citation]
    retrieval_ms: float
    generation_ms: float
    model: str
    warning: str = (
        "Información documental, no asesoramiento jurídico. "
        "Verifique el texto oficial vigente en el BOE."
    )


class IngestionResult(BaseModel):
    document_id: str
    status: Literal["indexed", "skipped", "failed"]
    chunks: int = 0
    message: str = ""


class JobStatus(BaseModel):
    id: str
    kind: str
    status: Literal["queued", "running", "completed", "failed"] = "queued"
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    started_at: str | None = None
    finished_at: str | None = None
    total: int = 0
    completed: int = 0
    failed: int = 0
    result: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
