"""Adapters that turn each dealer's export into a RepairOrder.

Every DMS (CDK, Reynolds, Tekion, Dealertrack...) exports repair orders
differently, and individual rooftops customize them further. The pattern
here: one adapter per *format family*, plus a header alias table so a new
rooftop with renamed columns is a config change, not a code change.
"""

from __future__ import annotations

import csv
import json
import re
from datetime import date, datetime
from pathlib import Path

from .models import RepairOrder
from .vin import normalize_vin

DTC_RE = re.compile(r"\b[PBCU][0-3][0-9A-F]{3}\b")

# canonical field -> header spellings seen in the wild
HEADER_ALIASES = {
    "ro_number": ["ro", "ro#", "ro_number", "ronum", "repair order", "repair_order_no"],
    "vin": ["vin", "vin_number", "vehicle vin", "vin#"],
    "open_date": ["open_date", "opendate", "date", "date opened", "ro_open"],
    "mileage": ["mileage", "miles", "odometer", "odometer_in", "odo"],
    "customer_concern": ["concern", "customer concern", "complaint", "notes", "customer_states"],
    "labor_ops": ["labor_ops", "laborops", "op codes", "opcodes"],
    "parts": ["parts", "parts_used", "part desc"],
    "dtc_codes": ["dtc", "dtcs", "codes", "trouble codes"],
}

DATE_FORMATS = ["%m/%d/%Y", "%Y-%m-%d", "%Y/%m/%d", "%m-%d-%Y", "%d-%b-%Y"]


def parse_date(raw: str | None) -> date | None:
    if not raw:
        return None
    raw = raw.strip()
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(raw, fmt).date()
        except ValueError:
            continue
    return None


def parse_mileage(raw) -> int | None:
    if raw is None or raw == "":
        return None
    digits = re.sub(r"[^\d]", "", str(raw))
    return int(digits) if digits else None


def split_list(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [p.strip() for p in re.split(r"[;|]", raw) if p.strip()]


def extract_dtcs(*texts: str | None) -> list[str]:
    found: list[str] = []
    for t in texts:
        for code in DTC_RE.findall((t or "").upper()):
            if code not in found:
                found.append(code)
    return found


def _canonical_headers(headers: list[str]) -> dict[str, str]:
    lookup = {}
    for h in headers:
        norm = h.strip().lower()
        for canon, aliases in HEADER_ALIASES.items():
            if norm in aliases:
                lookup[h] = canon
    return lookup


def load_csv(path: Path, dealer_id: str) -> list[RepairOrder]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        mapping = _canonical_headers(reader.fieldnames or [])
        orders = []
        for row in reader:
            c = {canon: row.get(h) for h, canon in mapping.items()}
            if not (c.get("ro_number") or "").strip():
                continue  # blank trailer rows are common in DMS exports
            concern = (c.get("customer_concern") or "").strip() or None
            orders.append(
                RepairOrder(
                    dealer_id=dealer_id,
                    ro_number=c["ro_number"].strip(),
                    vin=normalize_vin(c.get("vin")),
                    open_date=parse_date(c.get("open_date")),
                    mileage=parse_mileage(c.get("mileage")),
                    customer_concern=concern,
                    labor_ops=split_list(c.get("labor_ops")),
                    parts=split_list(c.get("parts")),
                    dtc_codes=extract_dtcs(c.get("dtc_codes"), concern),
                    source_system="csv",
                    raw=row,
                )
            )
        return orders


def load_nested_json(path: Path, dealer_id: str) -> list[RepairOrder]:
    """Reynolds-style export: one RO with many 'lines', each its own complaint."""
    data = json.loads(path.read_text())
    orders = []
    for item in data.get("repairOrders", []):
        ro = item.get("repairOrder", item)
        lines = ro.get("lines", [])
        concerns = [ln.get("complaint", "").strip() for ln in lines if ln.get("complaint")]
        orders.append(
            RepairOrder(
                dealer_id=dealer_id,
                ro_number=str(ro.get("roNum")),
                vin=normalize_vin(ro.get("vehicle", {}).get("vin")),
                open_date=parse_date(ro.get("dateOpened")),
                mileage=parse_mileage(ro.get("vehicle", {}).get("odometerIn")),
                customer_concern=" / ".join(concerns) or None,
                labor_ops=[ln["opCode"] for ln in lines if ln.get("opCode")],
                parts=[p["desc"] for ln in lines for p in ln.get("parts", []) if p.get("desc")],
                dtc_codes=extract_dtcs(*(ln.get("codes") for ln in lines), *concerns),
                source_system="nested_json",
                raw=item,
            )
        )
    return orders


def load_dealer_export(path: Path) -> list[RepairOrder]:
    """Dealer id comes from the filename: <dealer_id>.<ext>."""
    dealer_id = path.stem
    if path.suffix.lower() == ".csv":
        return load_csv(path, dealer_id)
    if path.suffix.lower() == ".json":
        return load_nested_json(path, dealer_id)
    raise ValueError(f"No adapter for {path.name}")
