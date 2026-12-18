"""Compare extractor versions side by side, and score them against human labels.

    python -m rre.compare out/rre.db --labels sample_data/eval/labels.jsonl

Fill rate says how often a field is populated. Accuracy says how often it
matches what a human labeled. A model can win on fill rate and lose on
accuracy, which is exactly why both are shown.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from pathlib import Path

FIELDS = ("symptom", "diagnosis", "fix", "outcome")
MATCH_THRESHOLD = 0.7  # token F1 needed to count a field as correct


def tokens(s: str | None) -> set[str]:
    stop = {"the", "a", "an", "and", "to", "of", "on", "at", "is", "it", "with", "from", "for", "in"}
    return {t for t in re.findall(r"[a-z0-9]+", (s or "").lower()) if t not in stop}


def field_match(pred: str | None, gold: str | None) -> bool:
    if gold is None:
        return pred is None
    p, g = tokens(pred), tokens(gold)
    if not p or not g:
        return False
    overlap = len(p & g)
    if not overlap:
        return False
    precision, recall = overlap / len(p), overlap / len(g)
    # F1, so a field stuffed with extra lines is penalized, not just a missing one
    return 2 * precision * recall / (precision + recall) >= MATCH_THRESHOLD


def load_labels(path: Path | None) -> dict[str, dict]:
    if not path:
        return {}
    labels = {}
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            labels[f"{row['dealer_id']}:{row['ro_number']}"] = row
    return labels


def compare(db_path: Path, labels_path: Path | None = None) -> dict:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT * FROM repair_records ORDER BY extractor_version, dealer_id, ro_number").fetchall()
    labels = load_labels(labels_path)

    by_version: dict[str, list] = {}
    for r in rows:
        by_version.setdefault(r["extractor_version"], []).append(r)

    report = {}
    for version, recs in by_version.items():
        n = len(recs)
        stats = {
            "records": n,
            "mean_confidence": round(sum(r["confidence"] for r in recs) / n, 2),
            "fill_rate": {f: round(sum(r[f] is not None for r in recs) / n, 2) for f in FIELDS},
        }
        labeled = [r for r in recs if f"{r['dealer_id']}:{r['ro_number']}" in labels]
        if labeled:
            acc = {}
            for f in FIELDS:
                ok = sum(field_match(r[f], labels[f"{r['dealer_id']}:{r['ro_number']}"][f]) for r in labeled)
                acc[f] = round(ok / len(labeled), 2)
            gold_res = [(r, labels[f"{r['dealer_id']}:{r['ro_number']}"]["resolved"]) for r in labeled]
            gold_res = [(r, g) for r, g in gold_res if g is not None]
            if gold_res:
                ok = sum(r["resolved"] is not None and bool(r["resolved"]) == g for r, g in gold_res)
                acc["resolved"] = round(ok / len(gold_res), 2)
            stats["labeled_records"] = len(labeled)
            stats["accuracy"] = acc
        report[version] = stats

    # Where versions disagree on the fix: the records worth a human look
    disagreements = []
    versions = list(by_version)
    if len(versions) >= 2:
        idx = {v: {f"{r['dealer_id']}:{r['ro_number']}": r for r in by_version[v]} for v in versions}
        a, b = versions[0], versions[1]
        for key in sorted(set(idx[a]) & set(idx[b])):
            fa, fb = idx[a][key]["fix"], idx[b][key]["fix"]
            if tokens(fa) != tokens(fb):
                disagreements.append({"record": key, a: fa, b: fb})
    return {"versions": report, "fix_disagreements": disagreements}


def render(result: dict) -> str:
    out = []
    versions = result["versions"]
    names = list(versions)
    w = max(12, *(len(n) for n in names)) + 2
    out.append("metric".ljust(22) + "".join(n.ljust(w) for n in names))
    out.append("-" * (22 + w * len(names)))

    def row(label, getter):
        out.append(label.ljust(22) + "".join(str(getter(versions[n])).ljust(w) for n in names))

    row("records", lambda s: s["records"])
    row("mean confidence", lambda s: s["mean_confidence"])
    for f in FIELDS:
        row(f"fill rate: {f}", lambda s, f=f: s["fill_rate"][f])
    if any("accuracy" in s for s in versions.values()):
        row("labeled records", lambda s: s.get("labeled_records", "-"))
        for f in (*FIELDS, "resolved"):  # resolved: only records with a human verdict
            row(f"accuracy: {f}", lambda s, f=f: s.get("accuracy", {}).get(f, "-"))
    if result["fix_disagreements"]:
        out.append("\nFix disagreements (send to human review):")
        for d in result["fix_disagreements"]:
            out.append(f"  {d['record']}")
            for k, v in d.items():
                if k != "record":
                    out.append(f"    {k}: {v}")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Compare extractor versions")
    ap.add_argument("db", type=Path)
    ap.add_argument("--labels", type=Path)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    result = compare(args.db, args.labels)
    print(json.dumps(result, indent=2) if args.json else render(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
