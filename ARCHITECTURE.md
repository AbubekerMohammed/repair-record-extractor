# From the service bay to the platform: scaling to 1,000 rooftops

This repo is the core logic. Below is how I'd run it in production.

## Flow

```
Bay tablet / mic
   | chunked, resumable upload (presigned multipart URLs, client-side SHA-256)
   v
Object store: raw/   (content-addressed, per-dealer prefix, encrypted, lifecycle to cold tier)
   | object-created event
   v
Queue: transcribe ----> STT + diarization workers ----> transcripts/ (versioned)
   |
   v
Queue: extract  ----> extractor workers (LLM, rules fallback, evidence verified against transcript)
   |                          ^
   |                          | join on (dealer_id, ro_number)
   |               DMS sync service: per-vendor adapters, poll or webhook, raw payload kept
   v
Quality gates ----> errors: quarantine table + alert
   |               warns:  review queue (advisor/tech UI)
   v
Postgres (records, ROs, issues, row-level security by dealer)
   |---> write-back to DMS (tech story, missing parts/DTCs) with idempotency keys
   '---> training/eval export: Parquet snapshots keyed by extractor_version, PII redacted
```

## Rough sizing (assumptions, to be replaced with real numbers)

- Today: ~4,000 cars/day across 80+ dealerships. At 1,000 rooftops, plan for ~50,000/day.
- Audio at ~1 MB/min and ~20 min per repair is ~20 MB/repair, so ~1 TB/day of audio at
  1,000 rooftops. Video is 10x to 50x that, so storage tiering and per-object lifecycle
  matter more than the database.
- Traffic is spiky, not flat: drop-off surge in the morning, closeout surge late afternoon.
  Queues between every stage give backpressure, so a STT slowdown delays records instead
  of dropping uploads.

## Reliability

- **Every stage is idempotent.** Content hashes for media, `(dealer, ro, extractor_version)`
  keys for records, idempotency keys on DMS write-back. Retries are always safe.
- **Raw is immutable.** Raw DMS payloads and raw media are never overwritten, so any bug
  in parsing or extraction is fixed by replaying, not by asking the dealer to resend.
- **Dead letter queues** per stage with the failing input attached.

## Monitoring that catches things before dealers do

- **Freshness per rooftop:** last RO synced, last recording received. A rooftop going quiet
  at 10am on a Tuesday is an outage, not a slow day.
- **Issue rate per rooftop vs its own baseline:** a sudden jump in `unparseable_date` or
  `invalid_vin` at one dealer almost always means their DMS export changed.
- **Link rate:** share of recordings matched to an RO within N hours.
- **Extractor drift:** confidence distribution and field fill rate per `extractor_version`,
  plus a fixed, human-labeled eval set every new version must beat before promotion.

## Multi-tenancy and access

- Per-dealer object prefixes and Postgres row-level security keyed on `dealer_id`.
- Media access tiers: raw audio/video is `restricted_pii`; training exports use redacted
  transcripts and never include customer names or phone numbers.
- Every read of raw media is logged.

## Adding a rooftop

1. Identify the DMS vendor and export shape.
2. If the format family exists, add header aliases (config). If not, add an adapter.
3. Backfill 30 days of ROs, run quality checks, review the issue report with the dealer.
4. Turn on recording ingestion. Watch link rate and freshness for the first week.

The goal is that step 2 is usually config, so onboarding scales with ops, not engineering.
