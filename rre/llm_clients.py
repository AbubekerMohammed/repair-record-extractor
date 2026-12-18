"""Model backends for LLMExtractor. Each is just fn(prompt) -> str.

mock_complete  runs offline and is deterministic, so you can demo the
               pipeline and its guards with no API key. It is NOT a model:
               it uses different heuristics than the rules extractor (so the
               comparison has something to show), makes one classic labeling
               mistake (treats a diagnostic coil swap as part of the fix, which
               the eval catches), and deliberately misbehaves on two
               transcripts to prove the guards work:
                 * "stalls" transcript -> returns broken JSON (fallback fires)
                 * "AC blowing" transcript -> invents a quote (quote is dropped)

claude_complete calls the Anthropic Messages API with ANTHROPIC_API_KEY.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request

LINE_RE = re.compile(r"^\[(\d+)s\] ([A-Z]+): (.+)$", re.M)


def mock_complete(prompt: str) -> str:
    transcript = prompt.split("TRANSCRIPT:\n", 1)[-1]
    lines = [(int(t), spk, txt) for t, spk, txt in LINE_RE.findall(transcript)]

    if "stalls" in transcript:
        return '{"symptom": "car stalls", "diagnosis": '  # truncated, like a cut-off response

    out = {"symptom": None, "diagnosis": None, "fix": None, "outcome": None,
           "resolved": None, "evidence": []}

    def take(field, pred):
        hits = [(t, txt) for t, _, txt in lines if pred(txt.lower())]
        if hits:
            out[field] = " ".join(txt for _, txt in hits)
            out["evidence"] += [{"field": field, "start_s": t, "quote": txt} for t, txt in hits]

    take("symptom", lambda s: s.startswith("customer") or "concern" in s)
    take("diagnosis", lambda s: any(w in s for w in ("found", "tested", "followed", "pulled", "measured")))
    # Classic model mistake, on purpose: counts a diagnostic swap as part of the fix.
    take("fix", lambda s: any(w in s for w in ("replaced", "installed", "cleaned", "recharged", "swapped")))
    take("outcome", lambda s: any(w in s for w in ("road test", "verified", "good to go")))
    if out["outcome"]:
        out["resolved"] = not re.search(r"still|comes back", out["outcome"].lower())

    if "AC blowing" in transcript:
        out["evidence"].append({"field": "fix", "start_s": 200, "quote": "Replaced the AC compressor."})
    return json.dumps(out)


def claude_complete(prompt: str) -> str:
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise RuntimeError("Set ANTHROPIC_API_KEY to use --extractor claude")
    body = json.dumps({
        "model": os.environ.get("RRE_MODEL", "claude-sonnet-5-5"),
        "max_tokens": 1500,
        "messages": [{"role": "user", "content": prompt}],
    }).encode()
    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages", data=body, method="POST",
        headers={"x-api-key": key, "anthropic-version": "2023-06-01",
                 "content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read())
    text = "".join(b.get("text", "") for b in data.get("content", []))
    m = re.search(r"\{.*\}", text, re.S)  # tolerate ```json fences or a preamble
    return m.group(0) if m else text
