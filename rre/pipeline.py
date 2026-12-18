"""End to end: dealer exports + bay recordings -> verified repair records.

    python -m rre.pipeline sample_data --out out
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from . import db, quality
from .dms_adapters import load_dealer_export
from .media_store import MediaStore
from .models import RepairOrder
from .transcript import LLMExtractor, RuleExtractor, parse_transcript


def make_extractor(name: str):
    if name == "rules":
        return RuleExtractor()
    if name == "mock-llm":
        from .llm_clients import mock_complete
        return LLMExtractor(mock_complete, version="mock-llm-v1")
    if name == "claude":
        from .llm_clients import claude_complete
        return LLMExtractor(claude_complete, version="claude-v1")
    raise ValueError(f"unknown extractor {name!r}")


def run(data_dir: Path, out_dir: Path, extractor=None) -> dict:
    extractor = extractor or RuleExtractor()
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    # 1. Ingest DMS exports (one file per rooftop)
    orders: list[RepairOrder] = []
    for path in sorted((data_dir / "dms").glob("*")):
        orders.extend(load_dealer_export(path))
    ro_by_key = {o.key: o for o in orders}

    # 2. Ingest media into the content-addressed store
    store = MediaStore(out_dir / "media_store")
    media_entries = {}
    for path in sorted((data_dir / "media").glob("*")):
        logical = path.name  # e.g. dealer_a__RO1001.m4a
        media_entries[logical] = store.put(path, logical)

    # 3. Parse transcripts and extract records
    transcripts = [parse_transcript(p) for p in sorted((data_dir / "transcripts").glob("*.txt"))]
    records = []
    for t in transcripts:
        rec = extractor.extract(t, ro_by_key.get(f"{t.dealer_id}:{t.ro_number}"))
        if rec.media_key in media_entries:
            rec.media_key = f"sha256:{media_entries[rec.media_key]['sha256']}"
        records.append(rec)

    # 4. Quality gates
    issues = (quality.check_orders(orders) + quality.check_links(orders, transcripts)
              + quality.check_records(records, ro_by_key))
    blocked = {i.record_key for i in issues if i.severity == "error"}

    # 5. Persist (idempotent: rerunning the same inputs changes nothing)
    conn = db.connect(out_dir / "rre.db")
    with conn:
        db.upsert_orders(conn, list(ro_by_key.values()))
        db.upsert_records(conn, records)
        db.write_issues(conn, run_id, issues)

    # 6. Training-ready export: only records that passed every error-level gate
    clean = [r for r in records if f"{r.dealer_id}:{r.ro_number}" not in blocked]
    with (out_dir / "records.jsonl").open("w") as f:
        for r in clean:
            f.write(json.dumps(r.to_dict()) + "\n")

    summary = {
        "run_id": run_id,
        "repair_orders": len(ro_by_key),
        "transcripts": len(transcripts),
        "media_objects": len(media_entries),
        "records_extracted": len(records),
        "records_exported": len(clean),
        "extractor": extractor.version,
        "issues": dict(Counter(f"{i.severity}:{i.check}" for i in issues)),
    }
    if hasattr(extractor, "stats"):
        summary["extractor_guards"] = extractor.stats
        summary["extractor_guard_log"] = extractor.errors
    (out_dir / "quality_report.md").write_text(render_report(summary, issues, records))
    return summary


def render_report(summary: dict, issues, records) -> str:
    lines = [f"# Quality report, run {summary['run_id']}", "",
             f"- Repair orders: {summary['repair_orders']}",
             f"- Transcripts: {summary['transcripts']}",
             f"- Records extracted: {summary['records_extracted']}",
             f"- Records cleared for training export: {summary['records_exported']}", "",
             "## Issues", "", "| Severity | Check | Record | Detail |", "|---|---|---|---|"]
    for i in sorted(issues, key=lambda i: (i.severity != "error", i.check, i.record_key)):
        lines.append(f"| {i.severity} | {i.check} | {i.record_key} | {i.detail.replace('|', '/')} |")
    lines += ["", "## Records", "", "| Record | Symptom | Fix | Outcome | Conf |", "|---|---|---|---|---|"]
    for r in records:
        def cut(s):
            return (s or "").replace("|", "/")[:60]
        lines.append(f"| {r.dealer_id}:{r.ro_number} | {cut(r.symptom)} | {cut(r.fix)} | "
                     f"{cut(r.outcome)} | {r.confidence} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Repair Record Extractor")
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("--out", type=Path, default=Path("out"))
    ap.add_argument("--extractor", choices=["rules", "mock-llm", "claude"], default="rules")
    args = ap.parse_args(argv)
    summary = run(args.data_dir, args.out, make_extractor(args.extractor))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
