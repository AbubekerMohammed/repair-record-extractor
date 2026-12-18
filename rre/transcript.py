"""Parse technician transcripts and extract symptom / diagnosis / fix / outcome.

Transcripts are what speech-to-text gives back from the bay recording:
timestamped segments with a speaker label. The RuleExtractor here is a
fast, deterministic baseline. LLMExtractor shows where a model slots in
behind the same interface, so the rules become the fallback and the eval
baseline rather than the whole system.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable, Protocol

from .dms_adapters import extract_dtcs
from .models import Evidence, RepairOrder, RepairRecord, Transcript, TranscriptSegment

SEG_RE = re.compile(r"^\[(\d+):(\d{2})\]\s*([A-Z]+):\s*(.+)$")


def parse_transcript(path: Path) -> Transcript:
    header: dict[str, str] = {}
    segments: list[TranscriptSegment] = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        m = SEG_RE.match(line)
        if m:
            mins, secs, speaker, text = m.groups()
            segments.append(TranscriptSegment(int(mins) * 60 + int(secs), speaker, text.strip()))
        elif ":" in line and not segments:
            k, v = line.split(":", 1)
            header[k.strip().lower()] = v.strip()
    return Transcript(
        dealer_id=header.get("dealer", ""),
        ro_number=header.get("ro", ""),
        technician=header.get("tech", ""),
        segments=segments,
        media_key=header.get("media"),
    )


# Order matters: a line with "replaced" is a fix even if it also says "found".
CUES = {
    "outcome": [r"road test", r"cleared (the )?codes", r"no codes (came )?back", r"verified",
                r"comes back", r"still (there|doing it|present)", r"good to go", r"resolved"],
    "fix": [r"\breplaced\b", r"\binstalled\b", r"\breflash(ed)?\b", r"\bswapped\b",
            r"\brepaired\b", r"\bcleaned\b", r"\btorqued\b", r"\bupdated? (the )?software\b"],
    "diagnosis": [r"\bfound\b", r"\bconfirmed\b", r"\bmeasured\b", r"\btested\b", r"caused by",
                  r"root cause", r"smoke test", r"\bpulled\b.*codes?", r"\bscan(ned)?\b",
                  r"\bleak(ing)?\b", r"\bout of spec\b"],
    "symptom": [r"customer (says|states|reports)", r"complain", r"\bconcern\b", r"\bnoise\b",
                r"light (is )?on", r"\bvibration\b", r"\bhesitat", r"\bstall"],
}

DIAG_OVERRIDE = re.compile(r"followed the|swap test|moved with the")
NEGATIVE_OUTCOME =re.compile(r"comes back|still (there|doing it|present)|not fixed", re.I)


class Extractor(Protocol):
    version: str

    def extract(self, transcript: Transcript, ro: RepairOrder | None) -> RepairRecord: ...


class RuleExtractor:
    version = "rules-v1"

    def _classify(self, text: str) -> str | None:
        low = text.lower()
        # Techs swap parts to *test* ("swapped coils, misfire followed the coil").
        # That's diagnosis, not the fix, and mislabeling it corrupts training data.
        if DIAG_OVERRIDE.search(low):
            return "diagnosis"
        for field, patterns in CUES.items():
            if any(re.search(p, low) for p in patterns):
                return field
        return None

    def extract(self, transcript: Transcript, ro: RepairOrder | None) -> RepairRecord:
        buckets: dict[str, list[TranscriptSegment]] = {k: [] for k in CUES}
        for seg in transcript.segments:
            field = self._classify(seg.text)
            if field:
                buckets[field].append(seg)

        evidence = [Evidence(f, s.start_s, s.text) for f, segs in buckets.items() for s in segs]
        evidence.sort(key=lambda e: e.start_s)

        def join(field: str) -> str | None:
            segs = buckets[field]
            return " ".join(s.text for s in segs) if segs else None

        symptom = join("symptom") or (ro.customer_concern if ro else None)
        outcome = join("outcome")
        if outcome and NEGATIVE_OUTCOME.search(outcome):
            outcome = "UNRESOLVED: " + outcome

        all_text = " ".join(s.text for s in transcript.segments)
        dtcs = extract_dtcs(all_text)
        for code in (ro.dtc_codes if ro else []):
            if code not in dtcs:
                dtcs.append(code)

        fields = [symptom, join("diagnosis"), join("fix"), outcome]
        confidence = round(sum(f is not None for f in fields) / 4, 2)
        if outcome and outcome.startswith("UNRESOLVED"):
            confidence = min(confidence, 0.5)

        return RepairRecord(
            dealer_id=transcript.dealer_id,
            ro_number=transcript.ro_number,
            vin=ro.vin if ro else None,
            mileage=ro.mileage if ro else None,
            symptom=symptom,
            diagnosis=join("diagnosis"),
            fix=join("fix"),
            outcome=outcome,
            dtc_codes=dtcs,
            parts=ro.parts if ro else [],
            labor_ops=ro.labor_ops if ro else [],
            technician=transcript.technician or None,
            media_key=transcript.media_key,
            evidence=evidence,
            confidence=confidence,
            extractor_version=self.version,
        )


EXTRACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "symptom": {"type": ["string", "null"]},
        "diagnosis": {"type": ["string", "null"]},
        "fix": {"type": ["string", "null"]},
        "outcome": {"type": ["string", "null"]},
        "resolved": {"type": ["boolean", "null"]},
        "evidence": {
            "type": "array",
            "items": {"type": "object", "properties": {
                "field": {"type": "string"}, "start_s": {"type": "number"}, "quote": {"type": "string"}}},
        },
    },
    "required": ["symptom", "diagnosis", "fix", "outcome", "resolved", "evidence"],
}


def validate_extraction(out) -> list[str]:
    """Check model output against EXTRACTION_SCHEMA. Returns a list of problems
    (empty means valid). Stdlib only, so no jsonschema dependency."""
    if not isinstance(out, dict):
        return ["output is not a JSON object"]
    errs = [f"missing key: {k}" for k in EXTRACTION_SCHEMA["required"] if k not in out]
    for k in ("symptom", "diagnosis", "fix", "outcome"):
        if k in out and out[k] is not None and not isinstance(out[k], str):
            errs.append(f"{k} must be string or null")
    if "resolved" in out and out["resolved"] is not None and not isinstance(out["resolved"], bool):
        errs.append("resolved must be boolean or null")
    ev = out.get("evidence", [])
    if not isinstance(ev, list):
        errs.append("evidence must be an array")
    else:
        for i, e in enumerate(ev):
            if not isinstance(e, dict):
                errs.append(f"evidence[{i}] is not an object")
                continue
            if e.get("field") not in ("symptom", "diagnosis", "fix", "outcome"):
                errs.append(f"evidence[{i}].field invalid: {e.get('field')!r}")
            if not isinstance(e.get("start_s"), (int, float)) or isinstance(e.get("start_s"), bool):
                errs.append(f"evidence[{i}].start_s must be a number")
            if not isinstance(e.get("quote"), str):
                errs.append(f"evidence[{i}].quote must be a string")
    return errs


class LLMExtractor:
    """Same interface, model-backed. `complete` is any fn(prompt) -> JSON string,
    so this stays vendor-neutral and testable with a fake.

    Guards, each counted in self.stats so you can see them fire:
      * invalid JSON or schema violations -> fall back to the rules result
      * evidence quotes not found verbatim in the transcript -> dropped
    """

    version = "llm-v1"

    def __init__(self, complete: Callable[[str], str], fallback: Extractor | None = None,
                 version: str | None = None):
        self.complete = complete
        self.fallback = fallback or RuleExtractor()
        if version:
            self.version = version
        self.stats: dict[str, int] = {"calls": 0, "fallback_bad_json": 0,
                                      "fallback_schema": 0, "quotes_dropped": 0}
        self.errors: list[str] = []

    def build_prompt(self, t: Transcript, ro: RepairOrder | None) -> str:
        lines = "\n".join(f"[{s.start_s:.0f}s] {s.speaker}: {s.text}" for s in t.segments)
        ro_ctx = json.dumps({"concern": ro.customer_concern, "parts": ro.parts,
                             "dtcs": ro.dtc_codes} if ro else {})
        return (
            "Extract the repair as JSON matching this schema. Use only facts said in the "
            "transcript; quote evidence verbatim with its start time in seconds. A part swapped "
            "to test a theory is diagnosis, not fix. Return only the JSON object.\n"
            f"SCHEMA: {json.dumps(EXTRACTION_SCHEMA)}\nRO: {ro_ctx}\nTRANSCRIPT:\n{lines}"
        )

    def extract(self, transcript: Transcript, ro: RepairOrder | None) -> RepairRecord:
        self.stats["calls"] += 1
        base = self.fallback.extract(transcript, ro)
        base.extractor_version = self.version
        key = f"{transcript.dealer_id}:{transcript.ro_number}"
        try:
            out = json.loads(self.complete(self.build_prompt(transcript, ro)))
        except (json.JSONDecodeError, TypeError) as e:
            self.stats["fallback_bad_json"] += 1
            self.errors.append(f"{key}: bad JSON ({e})")
            return base
        problems = validate_extraction(out)
        if problems:
            self.stats["fallback_schema"] += 1
            self.errors.append(f"{key}: schema: {'; '.join(problems)}")
            return base

        full_text = " ".join(s.text for s in transcript.segments)
        ev = []
        for e in out["evidence"]:
            if e["quote"] and e["quote"] in full_text:
                ev.append(Evidence(e["field"], float(e["start_s"]), e["quote"]))
            else:
                self.stats["quotes_dropped"] += 1
                self.errors.append(f"{key}: dropped quote not in transcript: {e['quote']!r}")
        for f in ("symptom", "diagnosis", "fix", "outcome"):
            if out.get(f):
                setattr(base, f, out[f])
        if out.get("resolved") is False and base.outcome and not base.outcome.startswith("UNRESOLVED"):
            base.outcome = "UNRESOLVED: " + base.outcome
        base.evidence = ev or base.evidence
        filled = sum(getattr(base, f) is not None for f in ("symptom", "diagnosis", "fix", "outcome"))
        base.confidence = round(filled / 4 if out.get("resolved") is not False else min(filled / 4, 0.5), 2)
        return base
