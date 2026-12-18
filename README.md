# Repair Record Extractor

A small, working version of the pipeline that turns a car repair into ground truth:
**symptom, diagnosis, fix, outcome**, with timestamped evidence back to the bay recording.

It takes the two messy inputs a service department actually produces:

1. **Dealer management system (DMS) exports**, in different formats per rooftop
   (CSV with renamed headers, nested JSON with multi-line ROs, typo'd VINs, `"48,213 mi"` odometers, blank trailer rows)
2. **Technician bay recordings + transcripts**, timestamped and speaker-labeled

and produces structured, queryable repair records plus a quality report that
catches problems before a dealer or a model does.

```
python3 -m rre.pipeline sample_data --out out
python3 -m pytest -q        # 15 tests, stdlib only (pytest just for tests)
```

## Comparing extractors (the eval loop)

```
python3 -m rre.pipeline sample_data --out out                        # rules-v1
python3 -m rre.pipeline sample_data --out out --extractor mock-llm   # mock-llm-v1
python3 -m rre.compare out/rre.db --labels sample_data/eval/labels.jsonl
```

Both versions land in the same database side by side. `compare` shows fill rate,
confidence, and accuracy against 5 human-labeled records (token F1 >= 0.7 per field),
then lists records where the versions disagree on the fix, for human review.

On the sample data the two versions have identical fill rate and confidence, but the
mock scores lower on fix accuracy because it counts a diagnostic coil swap as part of
the fix. That's the point: fill rate alone would have promoted the worse model.

The mock is offline and deterministic, not a model. It also returns broken JSON for
one transcript and invents a quote for another, so you can watch the guards fire in
the pipeline output (`extractor_guards`, `extractor_guard_log`).

To run a real model: `export ANTHROPIC_API_KEY=...` then `--extractor claude`
(model set by `RRE_MODEL`, default `claude-sonnet-5-5`).

## What it catches on the sample data

| Check | Severity | Example from the sample run |
|---|---|---|
| `invalid_vin` | error | `2T1BURHE6JCO43511`: letter O typed for zero, fails the ISO 3779 check digit |
| `mileage_regression` | error | Same VIN reads 48,213 on Dec 1, then 41,213 on Dec 9 |
| `orphan_transcript` | error | Recording for RO 7799 with no repair order in the DMS |
| `dtc_not_on_ro` | warn | Tech found pending `P0137`, RO only lists `P0420` |
| `possible_unbilled_part` | warn | Tech says "replaced the O2 sensor", RO has no parts lines |
| `unresolved_repair` | warn | Road test: "still stalls after ten minutes warm" |
| `unverified_fix` | warn | Brake job with no road test recorded |
| `duplicate_ro`, `missing_recording`, `low_confidence` | warn | |

Errors keep a record out of the training export (`records.jsonl`). Warnings ship
but land in a review queue. Two of these (unbilled part, missing DTC) are also
direct revenue and warranty signals for the dealer, not just data hygiene.

## Design choices worth calling out

- **Adapters per format family + a header alias table.** A new rooftop with renamed
  columns is a config change, not a code change (`rre/dms_adapters.py`).
- **Content-addressed media store.** Objects keyed by SHA-256, streamed hashing,
  atomic publish, versioned logical keys, access tier on every object since audio
  contains customer voices. Flaky tablet retries cost nothing (`rre/media_store.py`).
- **Pluggable extractors.** `RuleExtractor` is a deterministic baseline. `LLMExtractor`
  uses the same interface, validates output against a schema, falls back to rules on bad output, and **drops any evidence
  quote that isn't literally in the transcript**, so hallucinations never reach training data.
- **Swap tests are diagnosis, not fixes.** "Swapped coil two and three, misfire followed
  the coil" is a test. Labeling it as the fix would teach a model the wrong repair.
- **Idempotent and versioned.** Rerunning the same inputs changes nothing. Records are
  keyed by `extractor_version`, so a better model can backfill side by side and be
  compared before promotion.
- **Queryable.** DTCs are normalized into their own indexed table, so "how was P0302
  actually fixed, when the fix held" is one join:

```sql
SELECT r.fix FROM record_dtcs d
JOIN repair_records r USING (dealer_id, ro_number, extractor_version)
WHERE d.dtc = 'P0302' AND r.resolved = 1;
```

## Layout

```
rre/
  dms_adapters.py   CSV + nested JSON adapters, header aliases, date/mileage/DTC parsing
  vin.py            VIN normalization + check digit validation
  transcript.py     transcript parser, RuleExtractor, LLMExtractor
  media_store.py    content-addressed, versioned object store (S3 stand-in)
  quality.py        order, link, and record level checks
  db.py             schema (SQLite here, written to port to Postgres) + idempotent upserts
  pipeline.py       end to end run, training export, markdown quality report
  llm_clients.py    offline mock model + Anthropic API client
  compare.py        side-by-side extractor eval against human labels
sample_data/        3 dealers, 8 ROs, 6 transcripts, 4 media files, planted issues
sample_data/eval/   human labels for 5 repairs
tests/              15 tests
ARCHITECTURE.md     how this scales from 80 to 1,000 rooftops
```

## What's deliberately out of scope

Speech-to-text and diarization (transcripts are given), video frame analysis, real DMS
APIs (CDK, Reynolds, Tekion), and write-back. `ARCHITECTURE.md` covers where each one goes.
