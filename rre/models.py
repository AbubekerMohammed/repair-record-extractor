from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import date


@dataclass
class RepairOrder:
    """One repair order, normalized from any dealer management system (DMS)."""

    dealer_id: str
    ro_number: str
    vin: str | None
    open_date: date | None
    mileage: int | None
    customer_concern: str | None
    labor_ops: list[str] = field(default_factory=list)
    parts: list[str] = field(default_factory=list)
    dtc_codes: list[str] = field(default_factory=list)
    source_system: str = ""
    raw: dict = field(default_factory=dict)

    @property
    def key(self) -> str:
        return f"{self.dealer_id}:{self.ro_number}"


@dataclass
class TranscriptSegment:
    start_s: float
    speaker: str
    text: str


@dataclass
class Transcript:
    dealer_id: str
    ro_number: str
    technician: str
    segments: list[TranscriptSegment]
    media_key: str | None = None


@dataclass
class Evidence:
    """Where in the recording a claim came from, so a reviewer can jump to it."""

    field: str
    start_s: float
    quote: str


@dataclass
class RepairRecord:
    """The ground-truth unit: symptom, diagnosis, fix, outcome."""

    dealer_id: str
    ro_number: str
    vin: str | None
    mileage: int | None
    symptom: str | None
    diagnosis: str | None
    fix: str | None
    outcome: str | None
    dtc_codes: list[str]
    parts: list[str]
    labor_ops: list[str]
    technician: str | None
    media_key: str | None
    evidence: list[Evidence]
    confidence: float
    extractor_version: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class QualityIssue:
    severity: str  # "error" blocks the record from training sets, "warn" flags for review
    check: str
    record_key: str
    detail: str
