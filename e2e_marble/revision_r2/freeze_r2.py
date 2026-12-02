#!/usr/bin/env python3
"""R2 declaration, profile freeze, full freeze and verification.

  --declare          PRE_R2_DECLARATION.json, before any calibration or STRUCTGAUSS output exists.
  --freeze-profile   R2_PROFILE_FREEZE.json: sha256 of the frozen layer profile + calibration intermediates, after
                     calibrate_layer_sensitivity.py and its exact GPU recomputation (--verify) both succeeded.
  --confirm-freeze   FROZEN_R2.json (refuses unless every test passes, the original FROZEN.json and FROZEN_R1.json verify,
                     the profile freeze verifies and the matched-C3 precheck passed). Never overwrites.
  --verify           used by run_r2.py and aggregate_r2.py; any hash change refuses.
"""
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
import config_r2 as R  # noqa: E402

C = R.C
OUT = R.RESULTS_R2
SNAP = Path(C.HF_HOME) / "hub" / "models--Qwen--Qwen3-32B" / "snapshots" / C.MODEL_REVISION

R2_SOURCES = ["config_r2.py", "protections_r2.py", "calibrate_layer_sensitivity.py", "releases_r2.py", "run_r2.py",
              "privacy_r2.py", "continuation_r2.py", "statistics_r2.py", "aggregate_r2.py", "freeze_r2.py", "precheck_r2.py",
              "tests/conftest.py", "tests/test_r2.py"]
HIST_MODULES = ["config.py", "protections.py", "render.py", "workflow.py", "utility.py", "privacy.py", "marble_tasks.py",
                "freeze.py", "evidence/verify_evidence.py", "evidence/query_batteries.json"]
R1_MODULES = ["attack_continuation.py", "statistics_r1.py", "config_r1.py", "freeze_r1.py", "releases.py"]
HIST_ANALYSIS = ["postgate_c3/analyze_c3_utility.py", "postgate_c3/analyze_c3_privacy.py", "postgate_c3/c3_utility.json",
                 "postgate_c3/c3_privacy_per_layer.json", "postgate_cliponly/cliponly_utility.json",
                 "postgate_cliponly/cliponly_privacy_per_layer.json", "postgate_c1/privacy_c0_c1_per_layer.json",
                 "POSTGATE_CONTINUATION.md", "FROZEN.json", "split.json"]
TOKENIZER_FILES = ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "config.json",
                   "generation_config.json", "model.safetensors.index.json"]
TESTBED = C.PAPER2_ROOT / "experiments" / "prisml_testbed_multiproducer.py"


def sha_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha_obj(o) -> str:
    return hashlib.sha256(json.dumps(o, sort_keys=True).encode()).hexdigest()


def design() -> dict:
    return {"condition": R.CONDITION_ID, "mechanism": R.MECHANISM, "calibration": R.CALIBRATION_DEFINITION,
            "energy_tol": R.ENERGY_TOL, "candidate_rule": R.CANDIDATE_RULE, "eps_grid": R.EPS_GRID,
            "dev_families": R.DEV_FAMILIES, "eval_families": R.EVAL_FAMILIES, "primary_role": "I1",
            "seed_rule": "release_seed(phase='confirm', task, rendering, role k+1, eps) -- identical to historical C3",
            "lr": {"n_perm": R.N_PERM_LR, "layers": C.PRIMARY_LAYERS, "procedure": "privacy.evaluate_condition, with_max_stat=True",
                   "multiplicity": "Holm across the 11 STRUCTGAUSS max-statistic p values"},
            "r1": "frozen R1 attacker and statistics, Holm across 11 settings",
            "utility": {"n_boot": R.N_BOOT_UTILITY, "paired_n_boot": R.N_BOOT_PAIRED, "seed": R.SEED}}


def declare() -> None:
    out = OUT / "PRE_R2_DECLARATION.json"
    assert not out.exists(), "already declared"
    for f in ("R2_LAYER_SENSITIVITY_PROFILE.json", "R2_RAW_RECORDS.jsonl", "FROZEN_R2.json"):
        assert not (OUT / f).exists(), f"{f} exists: the declaration must precede calibration and every STRUCTGAUSS output"
    out.write_text(json.dumps({
        "declared_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "statement": "Written before any layer-sensitivity calibration and before any STRUCTGAUSS release or result existed. "
                     "One mechanism, one profile rule, one candidate rule; no outcome-adaptive changes.",
        "design": design(), "design_sha256": sha_obj(design()),
        "spec_sha256": sha_file(OUT / "REVISION_STRUCTURED_GAUSSIAN_SPEC.md"),
        "config_r2_sha256": sha_file(HERE / "config_r2.py"),
        "protections_r2_sha256": sha_file(HERE / "protections_r2.py"),
        "original_FROZEN_sha256": sha_file(C.RESULTS / "FROZEN.json"),
        "FROZEN_R1_sha256": sha_file(R.R1_RESULTS / "FROZEN_R1.json"),
    }, indent=1))
    print("wrote", out)


def profile_hashes() -> dict:
    prof = json.loads((OUT / "R2_LAYER_SENSITIVITY_PROFILE.json").read_text())
    return {"profile_file": sha_file(OUT / "R2_LAYER_SENSITIVITY_PROFILE.json"),
            "intermediates": sha_file(R.RAW_R2 / "calibration_intermediates.npz"),
            "weights": sha_obj(prof["weights_w"]), "C_l": sha_obj(prof["C_l"]), "r_l": sha_obj(prof["r_l"]),
            "DeltaHat_l": sha_obj(prof["DeltaHat_l"])}


def freeze_profile() -> None:
    out = OUT / "R2_PROFILE_FREEZE.json"
    assert not out.exists(), "profile already frozen"
    prof = json.loads((OUT / "R2_LAYER_SENSITIVITY_PROFILE.json").read_text())
    rc = json.loads((OUT / "R2_PROFILE_RECOMPUTATION.json").read_text())
    assert rc["all_exact"] is True, "profile must be reproduced exactly by an independent GPU recomputation"
    assert all(prof[k] is not None for k in ("C_l", "r_l", "DeltaHat_l", "weights_w"))
    out.write_text(json.dumps({"frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "hashes": profile_hashes(),
                               "statement": "Layer weights frozen before any STRUCTGAUSS release was generated."}, indent=1))
    print("wrote", out)


def current_hashes() -> dict:
    h = {f"r2/{f}": sha_file(HERE / f) for f in R2_SOURCES}
    h.update({f"hist/{f}": sha_file(R.E2E_DIR / f) for f in HIST_MODULES})
    h.update({f"r1/{f}": sha_file(R.R1_DIR / f) for f in R1_MODULES})
    h.update({f"hist_results/{f}": sha_file(C.RESULTS / f) for f in HIST_ANALYSIS})
    h["hist/prisml_testbed_multiproducer.py"] = sha_file(TESTBED)
    h["kv_calibration"] = sha_file(C.KV_CALIBRATION)
    h["FROZEN_R1.json"] = sha_file(R.R1_RESULTS / "FROZEN_R1.json")
    h.update({f"model_snapshot/{f}": sha_file(SNAP / f) for f in TOKENIZER_FILES})
    for k, (p, _) in R.HIST.items():
        h[f"hist_records/{k}"] = sha_file(p)
    for f in ("REVISION_STRUCTURED_GAUSSIAN_SPEC.md", "PRE_R2_DECLARATION.json", "R2_LAYER_SENSITIVITY_PROFILE.json",
              "R2_PROFILE_FREEZE.json", "R2_PROFILE_RECOMPUTATION.json", "R2_C3_CALIBRATION_AUDIT.md", "R2_MATCHED_C3_AUDIT_PRECHECK.json"):
        h[f"r2_results/{f}"] = sha_file(OUT / f)
    h["calibration_intermediates.npz"] = sha_file(R.RAW_R2 / "calibration_intermediates.npz")
    return h


def _verify_upstream() -> dict:
    import freeze as F0
    import freeze_r1
    rec0 = json.loads((C.RESULTS / "FROZEN.json").read_text())
    cur0 = F0.current_hashes()
    bad0 = [k for k, v in cur0.items() if rec0["hashes"].get(k) != v]
    assert not bad0 and sha_file(C.RESULTS / "FROZEN.json") == R.ORIGINAL_FROZEN_SHA256, f"original FROZEN.json fails: {bad0}"
    r1 = freeze_r1.verify()
    assert r1["freeze_sha256"] == R.FROZEN_R1_SHA256, "FROZEN_R1.json changed"
    pf = json.loads((OUT / "R2_PROFILE_FREEZE.json").read_text())
    assert pf["hashes"] == profile_hashes(), "layer profile changed after its freeze"
    return {"original_FROZEN": "verified", "FROZEN_R1": r1["freeze_sha256"], "profile_freeze": "verified"}


def confirm_freeze() -> None:
    out = OUT / "FROZEN_R2.json"
    assert not out.exists(), "FROZEN_R2.json exists; a re-freeze is a deviation and must be recorded, not overwritten"
    up = _verify_upstream()
    pre = json.loads((OUT / "R2_MATCHED_C3_AUDIT_PRECHECK.json").read_text())
    assert pre["all_passed"], "matched-C3 precheck failed"
    py = sys.executable
    tests = {}
    for name, path in (("historical", R.E2E_DIR / "tests"), ("r1", R.R1_DIR / "tests"), ("r2", HERE / "tests")):
        t = subprocess.run([py, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(path)], capture_output=True, text=True)
        assert t.returncode == 0, f"{name} tests failing:\n" + t.stdout[-2000:]
        tests[name] = t.stdout.strip().splitlines()[-1]
    prof = json.loads((OUT / "R2_LAYER_SENSITIVITY_PROFILE.json").read_text())
    import freeze_r1
    r1 = json.loads((R.R1_RESULTS / "FROZEN_R1.json").read_text())
    rec = {"r2": R.R2_NAME, "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "status": "post-review prospectively specified validation experiment; frozen before any evaluation-family STRUCTGAUSS release",
           "model": [C.MODEL_ID, C.MODEL_REVISION], "tokenizer": [C.MODEL_ID, C.MODEL_REVISION],
           "upstream": up, "tests": tests, "hashes": current_hashes(), "design": design(), "design_sha256": sha_obj(design()),
           "weights_w": prof["weights_w"], "weights_sha256": sha_obj(prof["weights_w"]), "layer_dims": prof["layer_dims"],
           "r1_selected_suffix": r1["selected_suffix"], "r1_selected_suffix_sha256": r1["selected_suffix_sha256"]}
    out.write_text(json.dumps(rec, indent=1))
    (OUT / "FROZEN_R2.json.sha256").write_text(f"{sha_file(out)}  FROZEN_R2.json\n")
    print("wrote", out, sha_file(out))


def verify() -> dict:
    out = OUT / "FROZEN_R2.json"
    assert out.exists(), "R2 not frozen"
    side = (OUT / "FROZEN_R2.json.sha256").read_text().split()[0]
    assert sha_file(out) == side, "FROZEN_R2.json itself changed"
    rec = json.loads(out.read_text())
    _verify_upstream()
    cur = current_hashes()
    bad = sorted(k for k in set(rec["hashes"]) | set(cur) if rec["hashes"].get(k) != cur.get(k))
    assert not bad, f"R2 FREEZE VIOLATION -- hashes changed: {bad}"
    assert sha_obj(design()) == rec["design_sha256"], "R2 FREEZE VIOLATION -- design changed"
    return {**rec, "freeze_sha256": side}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    for f in ("declare", "freeze_profile", "confirm_freeze", "verify"):
        g.add_argument("--" + f.replace("_", "-"), action="store_true")
    a = ap.parse_args()
    if a.declare:
        declare()
    elif a.freeze_profile:
        freeze_profile()
    elif a.confirm_freeze:
        confirm_freeze()
    else:
        print(json.dumps({k: v for k, v in verify().items() if k in ("freeze_sha256", "frozen_utc")}))
