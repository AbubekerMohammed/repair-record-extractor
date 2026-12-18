import json
import shutil
import sqlite3
from pathlib import Path

import pytest

from rre.dms_adapters import load_dealer_export, parse_mileage, parse_date
from rre.media_store import MediaStore
from rre.pipeline import run
from rre.transcript import LLMExtractor, RuleExtractor, parse_transcript
from rre.vin import is_valid_vin

DATA = Path(__file__).resolve().parent.parent / "sample_data"


def test_vin_check_digit():
    assert is_valid_vin("1HGCV1F37LA012345")
    assert not is_valid_vin("1HGCV1F38LA012345")  # wrong check digit
    assert not is_valid_vin("2T1BURHE6JCO43511")  # letter O typed for zero


def test_messy_fields():
    assert parse_mileage("48,213 mi") == 48213
    assert parse_mileage("") is None
    assert str(parse_date("2026/12/04")) == "2026-12-04"
    assert str(parse_date("12/01/2026")) == "2026-12-01"


def test_csv_header_aliases_and_blank_rows():
    a = load_dealer_export(DATA / "dms" / "dealer_a.csv")
    c = load_dealer_export(DATA / "dms" / "dealer_c.csv")
    assert len(a) == 4  # blank trailer row skipped
    assert a[0].vin == "1HGCV1F37LA012345"  # lowercased in export, normalized
    assert a[0].dtc_codes == ["P0300", "P0302"]
    assert c[0].labor_ops == ["HVAC-DIAG", "HVAC-RECHARGE"]


def test_nested_json_vin_with_spaces():
    b = load_dealer_export(DATA / "dms" / "dealer_b.json")
    assert b[0].vin == "JTDKN3DU6A0198254"
    assert b[1].customer_concern == "Car stalls at stop lights / Cabin air filter"


def test_swap_test_is_diagnosis_not_fix():
    t = parse_transcript(DATA / "transcripts" / "dealer_a__RO1001.txt")
    rec = RuleExtractor().extract(t, None)
    assert "followed the coil" in rec.diagnosis
    assert rec.fix.startswith("Replaced all four plugs")
    assert rec.confidence == 1.0


def test_unresolved_outcome_flagged():
    t = parse_transcript(DATA / "transcripts" / "dealer_b__55013.txt")
    rec = RuleExtractor().extract(t, None)
    assert rec.outcome.startswith("UNRESOLVED")
    assert rec.confidence <= 0.5


def test_llm_extractor_drops_hallucinated_evidence_and_falls_back():
    t = parse_transcript(DATA / "transcripts" / "dealer_c__7781.txt")
    fake = lambda prompt: json.dumps({
        "symptom": "AC warm", "diagnosis": "leak at service port", "fix": "replaced o-ring",
        "outcome": "vent temp 41F", "resolved": True,
        "evidence": [{"field": "fix", "start_s": 225, "quote": "Replaced the o-ring"},
                     {"field": "fix", "start_s": 9, "quote": "replaced the compressor"}]})
    rec = LLMExtractor(fake).extract(t, None)
    assert [e.quote for e in rec.evidence] == ["Replaced the o-ring"]
    assert LLMExtractor(lambda p: "not json").extract(t, None).fix is not None


def test_media_store_dedupes_and_versions(tmp_path):
    store = MediaStore(tmp_path / "store")
    f = tmp_path / "clip.m4a"
    f.write_bytes(b"a" * 5000)
    v1 = store.put(f, "dealer_x__RO1.m4a")
    again = store.put(f, "dealer_x__RO1.m4a")  # flaky tablet retries the upload
    assert again == v1 and len(store.versions("dealer_x__RO1.m4a")) == 1
    f.write_bytes(b"b" * 5000)  # re-recorded
    v2 = store.put(f, "dealer_x__RO1.m4a")
    assert v2["version"] == 2 and v2["sha256"] != v1["sha256"]


@pytest.fixture
def out(tmp_path):
    return tmp_path / "out"


def test_end_to_end_quality_gates(out):
    s = run(DATA, out)
    issues = s["issues"]
    for expected in ["error:invalid_vin", "error:mileage_regression", "error:orphan_transcript",
                     "warn:duplicate_ro", "warn:dtc_not_on_ro", "warn:possible_unbilled_part",
                     "warn:unresolved_repair", "warn:unverified_fix"]:
        assert expected in issues, expected
    exported = [json.loads(l) for l in (out / "records.jsonl").read_text().splitlines()]
    assert "7799" not in {r["ro_number"] for r in exported}  # orphan blocked from training data


def test_rerun_is_idempotent(out):
    run(DATA, out)
    run(DATA, out)
    conn = sqlite3.connect(out / "rre.db")
    assert conn.execute("select count(*) from repair_records").fetchone()[0] == 6
    assert conn.execute("select count(*) from repair_orders").fetchone()[0] == 8
    manifest = (out / "media_store" / "manifest.jsonl").read_text().splitlines()
    assert len(manifest) == 4  # same media, no new versions


def test_queryable_by_dtc(out):
    run(DATA, out)
    conn = sqlite3.connect(out / "rre.db")
    rows = conn.execute("""select r.fix from record_dtcs d join repair_records r
                           using (dealer_id, ro_number, extractor_version)
                           where d.dtc = 'P0302' and r.resolved = 1""").fetchall()
    assert len(rows) == 1 and "ignition coil" in rows[0][0]


def test_schema_validation_rejects_bad_shapes():
    from rre.transcript import validate_extraction
    good = {"symptom": "x", "diagnosis": None, "fix": "y", "outcome": None, "resolved": None,
            "evidence": [{"field": "fix", "start_s": 3, "quote": "y"}]}
    assert validate_extraction(good) == []
    assert "missing key: fix" in validate_extraction({k: v for k, v in good.items() if k != "fix"})
    assert validate_extraction({**good, "resolved": "yes"})
    assert validate_extraction({**good, "evidence": [{"field": "price", "start_s": "3", "quote": 1}]})


def test_schema_violation_falls_back_to_rules():
    t = parse_transcript(DATA / "transcripts" / "dealer_c__7781.txt")
    ext = LLMExtractor(lambda p: json.dumps({"symptom": 42}), version="bad-v1")
    rec = ext.extract(t, None)
    assert ext.stats["fallback_schema"] == 1
    assert rec.fix.startswith("Replaced the o-ring")  # rules result kept
    assert rec.extractor_version == "bad-v1"


def test_mock_llm_trips_both_guards(out):
    from rre.pipeline import make_extractor
    s = run(DATA, out, make_extractor("mock-llm"))
    assert s["extractor_guards"]["fallback_bad_json"] == 1
    assert s["extractor_guards"]["quotes_dropped"] == 1


def test_compare_catches_what_fill_rate_misses(out):
    from rre.compare import compare
    from rre.pipeline import make_extractor
    run(DATA, out)
    run(DATA, out, make_extractor("mock-llm"))
    r = compare(out / "rre.db", DATA / "eval" / "labels.jsonl")["versions"]
    assert r["rules-v1"]["fill_rate"]["fix"] == r["mock-llm-v1"]["fill_rate"]["fix"]
    assert r["rules-v1"]["accuracy"]["fix"] > r["mock-llm-v1"]["accuracy"]["fix"]
