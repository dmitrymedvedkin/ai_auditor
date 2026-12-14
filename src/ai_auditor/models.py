from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


def stable_id(*parts: object) -> str:
    value = "|".join(str(part) for part in parts)
    return hashlib.sha1(value.encode("utf-8")).hexdigest()[:16]


class DocumentRole(str, Enum):
    CONTRACT = "contract"
    CONTENT_REPORT = "content_report"
    FINANCIAL_REPORT = "financial_report"
    ACT = "act"
    INVOICE = "invoice"
    UPD = "upd"
    PRIMARY = "primary"
    OTHER = "other"


class Severity(str, Enum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INFO = "info"


class SourceRef(BaseModel):
    fragment_id: str
    document_id: str
    document_name: str
    page: int
    bbox: tuple[float, float, float, float] | None = None
    quote: str = ""
    image_path: str | None = None


class Fragment(BaseModel):
    id: str
    document_id: str
    page: int
    text: str = ""
    kind: Literal["text", "table", "ocr", "image"] = "text"
    bbox: tuple[float, float, float, float] | None = None
    confidence: float = 1.0
    section: str = ""
    image_path: str | None = None

    def ref(self, document_name: str, quote_limit: int = 700) -> SourceRef:
        return SourceRef(
            fragment_id=self.id,
            document_id=self.document_id,
            document_name=document_name,
            page=self.page,
            bbox=self.bbox,
            quote=self.text[:quote_limit],
            image_path=self.image_path,
        )


class Document(BaseModel):
    id: str
    path: str
    name: str
    role: DocumentRole
    sha256: str
    page_count: int = 0
    fragments: list[Fragment] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class Requirement(BaseModel):
    id: str
    clause: str
    title: str
    text: str
    source: SourceRef
    category: str = ""
    conditions: list[str] = Field(default_factory=list)


class CostItem(BaseModel):
    id: str
    line_number: str = ""
    name: str
    kind: Literal["calculation", "financial", "act", "upd", "invoice"]
    unit: str = ""
    quantity: float | None = None
    unit_price: float | None = None
    amount: float | None = None
    actual_quantity: float | None = None
    actual_unit_price: float | None = None
    actual_amount: float | None = None
    actual_total: float | None = None
    vat_amount: float | None = None
    verified: bool = True
    source: SourceRef


class Finding(BaseModel):
    id: str
    check_id: str
    type: str
    severity: Severity
    title: str
    explanation: str
    expected: str = ""
    actual: str = ""
    confidence: float = Field(ge=0, le=1)
    manual_review: bool = True
    recommendation: str = "Проверить исходные фрагменты вручную."
    evidence: list[SourceRef] = Field(default_factory=list)
    status: Literal["new", "confirmed", "rejected", "needs_info"] = "new"


class AuditResult(BaseModel):
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    model: str
    documents: list[Document]
    requirements: list[Requirement] = Field(default_factory=list)
    cost_items: list[CostItem] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
