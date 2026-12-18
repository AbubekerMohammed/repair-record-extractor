"""Storage layer. SQLite for the demo; schema is written to port to Postgres
(swap INTEGER PRIMARY KEY for BIGSERIAL, TEXT json columns for JSONB)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from .models import QualityIssue, RepairOrder, RepairRecord

SCHEMA = """
CREATE TABLE IF NOT EXISTS repair_orders (
    dealer_id        TEXT NOT NULL,
    ro_number        TEXT NOT NULL,
    vin              TEXT,
    open_date        TEXT,
    mileage          INTEGER,
    customer_concern TEXT,
    labor_ops        TEXT,   -- json array
    parts            TEXT,   -- json array
    dtc_codes        TEXT,   -- json array
    source_system    TEXT,
    PRIMARY KEY (dealer_id, ro_number)
);

CREATE TABLE IF NOT EXISTS repair_records (
    dealer_id         TEXT NOT NULL,
    ro_number         TEXT NOT NULL,
    extractor_version TEXT NOT NULL,
    vin               TEXT,
    mileage           INTEGER,
    symptom           TEXT,
    diagnosis         TEXT,
    fix               TEXT,
    outcome           TEXT,
    resolved          INTEGER,
    dtc_codes         TEXT,
    parts             TEXT,
    technician        TEXT,
    media_key         TEXT,
    confidence        REAL,
    evidence          TEXT,  -- json: [{field, start_s, quote}]
    PRIMARY KEY (dealer_id, ro_number, extractor_version)
);

CREATE TABLE IF NOT EXISTS record_dtcs (
    dealer_id TEXT, ro_number TEXT, extractor_version TEXT, dtc TEXT,
    PRIMARY KEY (dealer_id, ro_number, extractor_version, dtc)
);
CREATE INDEX IF NOT EXISTS idx_record_dtcs_dtc ON record_dtcs(dtc);

CREATE TABLE IF NOT EXISTS quality_issues (
    run_id     TEXT,
    severity   TEXT,
    check_name TEXT,
    record_key TEXT,
    detail     TEXT
);
"""


def connect(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    return conn


def upsert_orders(conn: sqlite3.Connection, orders: list[RepairOrder]) -> None:
    conn.executemany(
        """INSERT INTO repair_orders VALUES (?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT(dealer_id, ro_number) DO UPDATE SET
             vin=excluded.vin, open_date=excluded.open_date, mileage=excluded.mileage,
             customer_concern=excluded.customer_concern, labor_ops=excluded.labor_ops,
             parts=excluded.parts, dtc_codes=excluded.dtc_codes, source_system=excluded.source_system""",
        [(o.dealer_id, o.ro_number, o.vin, o.open_date.isoformat() if o.open_date else None, o.mileage,
          o.customer_concern, json.dumps(o.labor_ops), json.dumps(o.parts), json.dumps(o.dtc_codes),
          o.source_system) for o in orders],
    )


def upsert_records(conn: sqlite3.Connection, records: list[RepairRecord]) -> None:
    for r in records:
        resolved = None if r.outcome is None else int(not r.outcome.startswith("UNRESOLVED"))
        conn.execute(
            """INSERT INTO repair_records VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(dealer_id, ro_number, extractor_version) DO UPDATE SET
                 vin=excluded.vin, mileage=excluded.mileage, symptom=excluded.symptom,
                 diagnosis=excluded.diagnosis, fix=excluded.fix, outcome=excluded.outcome,
                 resolved=excluded.resolved, dtc_codes=excluded.dtc_codes, parts=excluded.parts,
                 technician=excluded.technician, media_key=excluded.media_key,
                 confidence=excluded.confidence, evidence=excluded.evidence""",
            (r.dealer_id, r.ro_number, r.extractor_version, r.vin, r.mileage, r.symptom, r.diagnosis,
             r.fix, r.outcome, resolved, json.dumps(r.dtc_codes), json.dumps(r.parts), r.technician,
             r.media_key, r.confidence, json.dumps([e.__dict__ for e in r.evidence])),
        )
        conn.execute("DELETE FROM record_dtcs WHERE dealer_id=? AND ro_number=? AND extractor_version=?",
                     (r.dealer_id, r.ro_number, r.extractor_version))
        conn.executemany("INSERT INTO record_dtcs VALUES (?,?,?,?)",
                         [(r.dealer_id, r.ro_number, r.extractor_version, d) for d in r.dtc_codes])


def write_issues(conn: sqlite3.Connection, run_id: str, issues: list[QualityIssue]) -> None:
    conn.executemany("INSERT INTO quality_issues VALUES (?,?,?,?,?)",
                     [(run_id, i.severity, i.check, i.record_key, i.detail) for i in issues])
