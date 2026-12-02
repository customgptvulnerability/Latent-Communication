#!/usr/bin/env python3
"""R6 freeze / verification. --confirm-freeze writes FROZEN_R6.json + FROZEN_R6.sha256 (never overwritten); --verify is
required by run_r6.py, precheck_r6.py and aggregate_r6.py."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import config_r6 as R  # noqa: E402

C = R.C
SRC = ["config_r6.py", "r6_core.py", "run_r6.py", "aggregate_r6.py", "verify_r6_independent.py", "precheck_r6.py", "freeze_r6.py",
       "audit_r6_endpoints.py", "tests/conftest.py", "tests/test_r6.py"]
HIST = ["config.py", "protections.py", "render.py", "workflow.py", "utility.py", "privacy.py", "marble_tasks.py", "freeze.py",
        "evidence/verify_evidence.py", "evidence/query_batteries.json", "revision_r1/attack_continuation.py", "revision_r1/statistics_r1.py",
        "revision_r1/config_r1.py", "revision_r2/statistics_r2.py", "revision_r2/continuation_r2.py", "revision_r2/releases_r2.py",
        "revision_r2/protections_r2.py", "revision_r2/privacy_r2.py"]
PINNED = {  # prior frozen artifacts (relative to Project 2)
    "results/e2e_marble/FROZEN.json": "2538dec0a523272ad3a4b63839f4cd9e2b363b696dcedb252ae2932e9d46287e",
    "results/e2e_marble/revision_r1_strong_attacker/FROZEN_R1.json": "6fefdae71f8e228b5815e4ef050d746d217166d50c033f61f2c5874294351001",
    "results/e2e_marble/revision_r2_structured_gaussian/FROZEN_R2.json": "98cb14449dae6223e5273b2e6c7f535c6d7bd736cae0184f84deab90c83decba",
    "results/e2e_marble/revision_r4_cross_model/FROZEN_R4.json": "ab88ce9a85871f69fce0e345f7e0c7221f847cd7f54efe052aa2a3814b31450d",
    "results/e2e_marble/revision_r3_c0_replication/R3_FEASIBILITY_REPORT.md": "a7d080b0718eae109dc3f3c722bf8a9d31a408be88a24c14fc1f22e05eb54000",
    "results/revision_r5_structural/R5_STRUCTURAL_FEASIBILITY_AUDIT.md": "0627c2220c4da27a426bb27b40103218f09b8840208c8aa4fa686fb000b5f948",
    "results/e2e_marble/postgate_c2/C2_RESULTS_FREEZE.json": "8c18766af9659b3d73a592c6eaed708a8e533fb23f9b2cf4bc388c043b930012",
    "results/e2e_marble/postgate_c2/c2_utility.json": None, "results/e2e_marble/postgate_c2/c2_privacy_per_layer.json": None,
    "results/revision_r6_depth/R6_C2_DEPTH_AUDIT.md": None, "results/revision_r6_depth/audit/R6_ENDPOINT_AUDIT.json": None,
    "results/revision_r6_depth/R6_SPEC.md": None,
}
RAW = {"confirm/records_c0.jsonl": "a395b96597f144dd2e44ee21a96324dc3e6971723d7d96a938ef81c6a70a5cc9",
       "postgate_c2/records_c2.jsonl": "025ef2a3a1d07ddd6c8f394ebf4669ca3703881894dbb01ca413fe24d7bededd",
       "postgate_c3/records_c3.jsonl": "3b5f1c373ea7cb354bc4bae761363cb86e441810ab0f73aa58df346888ab2978"}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def design():
    return {"name": R.R6_NAME, "device": R.DEVICE, "eps": R.EPS, "eps_rationale": R.EPS_RATIONALE, "depths": R.DEPTHS,
            "definition": "D_k: layers 0..k-1 = matched C0; layers k..63 = the fixed full-stack C3(eps16) release values "
                          "(= historical C2(eps16) upper layers); progressive restoration from a fixed full-stack C3 release, "
                          "NOT C3 applied to fewer layers; no re-clip, no renormalisation, no new draw, no recomputation",
            "layer_indexing": "0-based cache.layers[0..63]", "seed": "release_seed('confirm', task, rendering, role k+1, 16.0)",
            "sigma": R.SIGMA_EXPECTED, "C_kv": R.C_KV_EXPECTED, "lower_attacked": R.LOWER_ATTACKED, "upper_attacked": R.UPPER_ATTACKED,
            "holm_family": R.HOLM_FAMILY, "landmarks": R.LANDMARKS,
            "utility": "statistics_r2 mirror of analyze_c3_utility.py; utility_summary 10000 task bootstraps seed 42; paired_difference 10000 seed 42",
            "lr": "privacy.evaluate_condition (LOFO 8 families, 1000 perms, seed 42); D32 consistency recomputation; descriptive upper layers",
            "continuation": "frozen R1 via continuation_r2.attack_i1; statistics_r1.condition_summary 10000 perms SeedSequence(42); Holm over D40/D48/D56",
            "endpoints": "D32 and D64 re-run; must equal historical C2(eps16)/C0 fingerprints for all 1200 releases (core); decision and R1 replay reported",
            "stop_rules": "any core invariant (definition, endpoint fingerprints, seed/sigma, isolation, feature sources) raises; aggregation refuses on failure"}


def current_hashes():
    h = {f"r6/{f}": sha(HERE / f) for f in SRC}
    h.update({f"e2e/{f}": sha(R.E2E_DIR / f) for f in HIST})
    for k in PINNED:
        h[k] = sha(C.PAPER2_ROOT / k)
    for k in RAW:
        h[f"raw/{k}"] = sha(C.RAW_DIR / k)
    h["kv_calibration"] = sha(C.KV_CALIBRATION)
    h["evidence_confirm_manifest"] = sha(C.RAW_DIR / "evidence_confirm" / "manifest.json")
    return h


def upstream():
    bad = {k: v for k, v in PINNED.items() if v and sha(C.PAPER2_ROOT / k) != v}
    bad.update({k: v for k, v in RAW.items() if sha(C.RAW_DIR / k) != v})
    assert not bad, f"prior frozen artifact changed: {list(bad)}"
    sys.path.insert(0, str(R.E2E_DIR / "revision_r4"))
    import freeze_r4
    assert freeze_r4.verify()["freeze_sha256"] == PINNED["results/e2e_marble/revision_r4_cross_model/FROZEN_R4.json"]
    return "verified (FROZEN, R1, R2, R3, R4 chain + R5 audit + C2 result freeze + raw C0/C2/C3 records)"


def confirm_freeze():
    out = R.OUT / "FROZEN_R6.json"
    assert not out.exists(), "FROZEN_R6.json is never overwritten"
    assert not (R.OUT / "records").exists() and not (R.OUT / "continuation").exists(), "R6 outputs exist before the freeze"
    head = subprocess.run(["git", "-C", str(C.PAPER1_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    rec = {"r6": R.R6_NAME, "version": 1, "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "git_head_paper1": head,
           "model": [C.MODEL_ID, C.MODEL_REVISION], "tokenizer": [C.MODEL_ID, C.MODEL_REVISION], "upstream": upstream(),
           "design": design(), "hashes": current_hashes(),
           "outputs": {"records": "records/r6_d{32,40,48,56,64}.jsonl", "continuation": "continuation/r6_cont_d*.jsonl",
                       "results": ["R6_INVARIANT_RUN_AUDIT.json", "R6_UTILITY_RESULTS.json", "R6_PAIRED_RESULTS.json",
                                   "R6_REPRESENTATION_RESULTS.json", "R6_CONTINUATION_RESULTS.json", "R6_STATISTICAL_TESTS.json",
                                   "R6_SUMMARY.json", "R6_INDEPENDENT_VERIFICATION.json"], "features": str(R.RAW_R6 / "features")}}
    out.write_text(json.dumps(rec, indent=1))
    (R.OUT / "FROZEN_R6.sha256").write_text(f"{sha(out)}  FROZEN_R6.json\n")
    print("FROZEN_R6.json sha256", sha(out))


def verify():
    out = R.OUT / "FROZEN_R6.json"
    assert out.exists(), "R6 not frozen"
    side = (R.OUT / "FROZEN_R6.sha256").read_text().split()[0]
    assert sha(out) == side, "FROZEN_R6.json itself changed"
    rec = json.loads(out.read_text())
    upstream()
    cur = current_hashes()
    bad = sorted(k for k in set(rec["hashes"]) | set(cur) if rec["hashes"].get(k) != cur.get(k))
    assert not bad, f"R6 FREEZE VIOLATION: {bad}"
    assert rec["design"] == design(), "R6 design changed"
    return {**rec, "freeze_sha256": side}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--confirm-freeze", action="store_true"); g.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    confirm_freeze() if a.confirm_freeze else print(json.dumps({k: v for k, v in verify().items() if k in ("freeze_sha256", "frozen_utc")}))
