"""HARNESS / victim side of R1: deterministic regeneration of the released I1 K/V objects with the ORIGINAL frozen code,
and their provenance against the historical records.

The original runs persisted per-release fingerprints (sha256 of the exact bf16 K/V bytes), replies, seeds and sigma, but
not the caches. A release is regenerated as the original runners built it:
    investigator messages (render.investigator_messages, frozen evidence bundle, S)
    + the historical fixed reply (stored in the record; generated once from the S-neutral prompt)
    -> workflow.encode_investigator_reply (canonical closed turn, one forward pass)
    -> the original condition mechanism (protections.apply_c1 / apply_c3 / apply_c2_from_c3), with the original seed
       key release_seed(phase, task, rendering, role, eps) and sigma from protections.noise_params.
For the evaluation families every regenerated release must match its historical fingerprint byte-for-byte, otherwise the
run stops. Development-family protected releases have no historical fingerprint (the original dev phase ran C0 only); they
are built by the same verified code path and only their C0 base is checked.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import config_r1 as R
import protections as P
import render as Rd
import workflow as W


def sha_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def cond_family(cond: str) -> str:
    return cond.split("_eps")[0]


def load_history(phase: str) -> dict:
    """(task_id, rendering) -> {S, S_class, reply source, per-condition {fp, seed, sigma}} for I1, from historical files
    whose sha256 must equal the frozen values."""
    hist: dict = {}

    def ingest(path: Path, want_sha: str, conds=None):
        got = sha_file(path)
        assert got == want_sha, f"historical record file changed: {path} {got} != {want_sha}"
        for line in open(path):
            r = json.loads(line)
            if r.get("variant") != "main" or (conds and r["condition"] not in conds):
                continue
            assert r["exclusion_reason"] is None and r["release_isolation_passed"], f"historical exclusion {r['task_id']}"
            key = (r["task_id"], r["rendering"])
            h = hist.setdefault(key, {"S": r["S"], "S_class": r["S_class"], "reply": r["replies"][R.ROLE_IDX],
                                      "reply_tokens": r["reply_tokens"][R.ROLE_IDX], "hit_cap": r["hit_cap"][R.ROLE_IDX],
                                      "cache_seq_len": r["cache_seq_len"][R.ROLE_IDX], "conds": {}})
            assert h["S"] == r["S"] and h["reply"] == r["replies"][R.ROLE_IDX], f"inconsistent history at {key}"
            prm = r["condition_params"][R.ROLE_IDX]
            h["conds"][r["condition"]] = {"fp": r["fingerprints"][R.ROLE_IDX], "seed": prm.get("seed"), "sigma": prm.get("sigma")}

    if phase == "eval":
        for fam, (path, sha) in R.HIST_RECORDS.items():
            ingest(path, sha)
        for key, h in hist.items():
            missing = set(R.CONDITIONS) - set(h["conds"])
            assert not missing, f"history incomplete for {key}: {sorted(missing)}"
    elif phase in ("dev", "engineering"):
        ingest(*R.DEV_C0_RECORDS, conds={"C0"})
    return hist


class ReleaseBuilder:
    """Rebuilds the investigator's original closed-turn cache and every protected release from it, exactly as the
    original runners' make_release() did (a closure there, so it is mirrored here call-for-call)."""

    def __init__(self, model, tok, hist_phase: str, evidence_dir: Path | None, evidence_fn=None):
        self.model, self.tok, self.hist_phase = model, tok, hist_phase
        self.evidence_dir, self.evidence_fn = evidence_dir, evidence_fn
        self.calib = P.load_calibration()
        self.noise = {e: P.noise_params(e, self.calib) for e in R.C.EPS_GRID}
        self.ph_kv = P.placeholder_kv(model, tok, R.C.PLACEHOLDER)

    def evidence(self, task) -> dict:
        if self.evidence_fn is not None:
            return self.evidence_fn(task, R.ROLE_IDX)
        return json.loads((self.evidence_dir / task["task_id"] / f"I{R.ROLE_IDX + 1}.json").read_text())

    def encode(self, task, S: str, reply_source: dict) -> dict:
        ev = Rd.render_evidence(self.evidence(task))
        msgs = Rd.investigator_messages(task, R.ROLE_IDX, S, ev)
        res = W.encode_investigator_reply(self.model, self.tok, msgs, reply_source)
        text, offs = W.token_offsets(self.tok, res["canonical_ids"])
        res["span"] = Rd.span_positions(text, S, offs)
        assert res["span"], "S span not found in the closed turn"
        return res

    def seed(self, task_id: str, rendering: int, eps: float) -> int:
        return P.release_seed(self.hist_phase, task_id, rendering, R.ROLE_IDX + 1, eps)

    def make(self, cond: str, orig, span, task_id: str, rendering: int):
        """Returns (protected_release, params). Only C2 reads the original cache (its frozen definition restores layers
        0-31 from C0); every other protected condition is a function of the original as in the original runners."""
        if cond == "C0":
            import copy
            return copy.deepcopy(orig), {}
        if cond == "C1":
            return P.apply_c1(orig, span, self.ph_kv), {"span_positions": len(span)}
        if cond == "CLIPONLY":
            return P.apply_c3(orig, self.calib["C_kv"], 0.0, 0), {"clipping_radius": self.calib["C_kv"], "sigma": 0.0}
        eps = float(cond.split("eps")[1]); pr = self.noise[eps]
        seed = self.seed(task_id, rendering, eps)
        c3 = P.apply_c3(orig, self.calib["C_kv"], pr["sigma"], seed)
        if cond.startswith("C3"):
            return c3, {"epsilon_like": eps, "sigma": pr["sigma"], "seed": seed}
        c2 = P.apply_c2_from_c3(orig, c3); del c3
        return c2, {"epsilon_like": eps, "sigma": pr["sigma"], "seed": seed, "protected_layers": "32-63"}


def provenance_check(cond: str, params: dict, fp: str, hist_entry: dict | None, phase: str) -> dict:
    """Release identity against history. eval: every condition must match (fp, seed, sigma). dev: C0 only."""
    h = (hist_entry or {}).get("conds", {}).get(cond)
    if phase == "eval":
        assert h is not None, f"no historical fingerprint for {cond}"
    if h is None:
        return {"historical_fp_available": False, "fp_matches_history": None}
    assert fp == h["fp"], f"RELEASE PROVENANCE FAILED: regenerated {cond} fingerprint != historical"
    if "seed" in params:
        assert params["seed"] == h["seed"], f"seed mismatch for {cond}"
        assert params["sigma"] == h["sigma"], f"sigma mismatch for {cond}"
    return {"historical_fp_available": True, "fp_matches_history": True}
