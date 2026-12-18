"""Data quality checks. The goal: catch it before the dealer (or the model) does.

"error" means the record is excluded from training/eval exports.
"warn" means it ships but goes to a human review queue.
"""

from __future__ import annotations

import re
from collections import defaultdict

from .models import QualityIssue, RepairOrder, RepairRecord, Transcript
from .vin import is_valid_vin

LOW_CONFIDENCE = 0.75


def check_orders(orders: list[RepairOrder]) -> list[QualityIssue]:
    issues: list[QualityIssue] = []
    seen: dict[str, int] = defaultdict(int)
    by_vin: dict[str, list[RepairOrder]] = defaultdict(list)

    for ro in orders:
        seen[ro.key] += 1
        if not is_valid_vin(ro.vin):
            issues.append(QualityIssue("error", "invalid_vin", ro.key, f"VIN {ro.vin!r} fails check digit or length"))
        else:
            by_vin[ro.vin].append(ro)
        if ro.open_date is None:
            issues.append(QualityIssue("warn", "unparseable_date", ro.key, f"raw row: {ro.raw}"[:160]))
        if ro.mileage is None:
            issues.append(QualityIssue("warn", "missing_mileage", ro.key, "no odometer reading"))

    for key, n in seen.items():
        if n > 1:
            issues.append(QualityIssue("warn", "duplicate_ro", key, f"appears {n} times in export"))

    # Odometers only go up. A drop means a typo, a swapped VIN, or worse.
    for vin, ros in by_vin.items():
        dated = sorted((r for r in ros if r.open_date and r.mileage is not None), key=lambda r: r.open_date)
        for prev, cur in zip(dated, dated[1:]):
            if cur.mileage < prev.mileage:
                issues.append(QualityIssue(
                    "error", "mileage_regression", cur.key,
                    f"{vin}: {prev.mileage} on {prev.open_date} then {cur.mileage} on {cur.open_date} ({prev.key})"))
    return issues


def check_links(orders: list[RepairOrder], transcripts: list[Transcript]) -> list[QualityIssue]:
    ro_keys = {o.key for o in orders}
    t_keys = {f"{t.dealer_id}:{t.ro_number}" for t in transcripts}
    issues = [QualityIssue("error", "orphan_transcript", k, "recording has no matching repair order")
              for k in sorted(t_keys - ro_keys)]
    issues += [QualityIssue("warn", "missing_recording", k, "repair order has no bay recording")
               for k in sorted(ro_keys - t_keys)]
    return issues


def check_records(records: list[RepairRecord], orders: dict[str, RepairOrder]) -> list[QualityIssue]:
    issues: list[QualityIssue] = []
    for rec in records:
        key = f"{rec.dealer_id}:{rec.ro_number}"
        ro = orders.get(key)
        if rec.fix and not rec.outcome:
            issues.append(QualityIssue("warn", "unverified_fix", key, "fix recorded but no road test / verification"))
        if rec.outcome and rec.outcome.startswith("UNRESOLVED"):
            issues.append(QualityIssue("warn", "unresolved_repair", key, rec.outcome[:140]))
        if rec.confidence < LOW_CONFIDENCE:
            issues.append(QualityIssue("warn", "low_confidence", key, f"confidence {rec.confidence}"))
        if ro:
            spoken = set(rec.dtc_codes) - set(ro.dtc_codes)
            if spoken and ro.dtc_codes is not None:
                issues.append(QualityIssue("warn", "dtc_not_on_ro", key,
                                           f"tech mentioned {sorted(spoken)} but RO lists {ro.dtc_codes}"))
            if rec.fix and re.search(r"\breplaced\b|\binstalled\b", rec.fix, re.I) and not ro.parts:
                issues.append(QualityIssue("warn", "possible_unbilled_part", key,
                                           "tech replaced/installed a part but RO has no parts lines"))
    return issues
