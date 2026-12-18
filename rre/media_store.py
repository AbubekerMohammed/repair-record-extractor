"""Content-addressed media store (local stand-in for S3/GCS).

Bay recordings are big, get re-uploaded when a tablet's connection flaps,
and get re-transcribed when models improve. So:
  * objects are keyed by SHA-256, so a retried upload costs nothing
  * logical keys (dealer/ro/file) point at versions, never overwrite
  * hashing streams in chunks, so a 2 GB video never sits in memory
  * every object carries an access tier, because audio has customer voices
"""

from __future__ import annotations

import hashlib
import json
import mimetypes
import shutil
from datetime import datetime, timezone
from pathlib import Path

CHUNK = 1 << 20


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


class MediaStore:
    def __init__(self, root: Path):
        self.root = root
        self.objects = root / "objects"
        self.manifest = root / "manifest.jsonl"
        self.objects.mkdir(parents=True, exist_ok=True)
        self.manifest.touch(exist_ok=True)

    def _entries(self) -> list[dict]:
        return [json.loads(l) for l in self.manifest.read_text().splitlines() if l.strip()]

    def versions(self, logical_key: str) -> list[dict]:
        return [e for e in self._entries() if e["logical_key"] == logical_key]

    def put(self, src: Path, logical_key: str, access_tier: str = "restricted_pii") -> dict:
        digest = sha256_file(src)
        existing = self.versions(logical_key)
        if existing and existing[-1]["sha256"] == digest:
            return existing[-1]  # idempotent retry

        obj_path = self.objects / digest[:2] / digest
        if not obj_path.exists():
            obj_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = obj_path.with_suffix(".part")
            shutil.copyfile(src, tmp)
            tmp.rename(obj_path)  # atomic publish, no half-written objects

        entry = {
            "logical_key": logical_key,
            "version": len(existing) + 1,
            "sha256": digest,
            "size_bytes": src.stat().st_size,
            "content_type": mimetypes.guess_type(src.name)[0] or "application/octet-stream",
            "access_tier": access_tier,
            "uploaded_at": datetime.now(timezone.utc).isoformat(),
        }
        with self.manifest.open("a") as f:
            f.write(json.dumps(entry) + "\n")
        return entry

    def path_for(self, digest: str) -> Path:
        return self.objects / digest[:2] / digest
