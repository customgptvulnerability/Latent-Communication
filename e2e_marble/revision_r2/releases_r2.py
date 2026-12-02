"""Harness side of R2: historical records (read-only, hash-checked) and regeneration of every investigator's closed-turn
cache with the frozen code (render.investigator_messages + historical fixed reply + workflow.encode_investigator_reply).
Release identity is established by the historical per-role fingerprints (C0) and by matched C3 fingerprints."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import config_r2 as R
import render as Rd
import workflow as W


def sha_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_records(key: str) -> dict:
    """(task_id, rendering, condition) -> record, for main-variant, non-excluded records. sha256 must equal the frozen value."""
    path, want = R.HIST[key]
    got = sha_file(path)
    assert got == want, f"historical records changed: {path} {got} != {want}"
    out = {}
    for line in open(path):
        r = json.loads(line)
        if r.get("variant") != "main":
            continue
        assert r["exclusion_reason"] is None and r["release_isolation_passed"]
        k = (r["task_id"], r["rendering"], r["condition"])
        assert k not in out, f"duplicate historical record {k}"
        out[k] = r
    return out


class Encoder:
    def __init__(self, model, tok, evidence_dir: Path):
        self.model, self.tok, self.evidence_dir = model, tok, evidence_dir

    def encode(self, task: dict, role_idx: int, S: str, c0_record: dict) -> dict:
        ev = Rd.render_evidence(json.loads((self.evidence_dir / task["task_id"] / f"I{role_idx + 1}.json").read_text()))
        msgs = Rd.investigator_messages(task, role_idx, S, ev)
        src = {"reply": c0_record["replies"][role_idx], "reply_tokens": c0_record["reply_tokens"][role_idx],
               "hit_cap": c0_record["hit_cap"][role_idx]}
        res = W.encode_investigator_reply(self.model, self.tok, msgs, src)
        assert len(res["canonical_ids"]) == c0_record["cache_seq_len"][role_idx], "release length differs from history"
        text, offs = W.token_offsets(self.tok, res["canonical_ids"])
        span = Rd.span_positions(text, S, offs)
        assert span, "S span not found"
        first = min(span)
        res["span"] = span
        res["after"] = [i for i in range(first + 1, len(res["canonical_ids"])) if i not in set(span)]
        return res
