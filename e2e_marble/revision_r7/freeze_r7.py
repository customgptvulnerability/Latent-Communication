#!/usr/bin/env python3
"""R7 declaration, freeze and verification.

  --declare          PRE_R7_DECLARATION.json: after the PRE-declaration integrity precheck and engineering run (both must
                     have passed; their outputs are hashed in), before any development or evaluation record exists.
  --confirm-freeze   FROZEN_R7.json: after the development run, the one-round refinement (R7_GRID_REFINEMENT.json) and, if
                     points were added, their development run; refuses unless the refinement record reproduces the rule,
                     every test suite passes, the upstream freezes verify and the GPU precheck passed. Never overwrites.
                     The final grid = declared development grid + refinement points; it is fixed here, before any
                     evaluation-family release exists, and is never changed from evaluation outcomes.
  --verify           used by run_r7.py (eval) and aggregate_r7.py; any hash change refuses.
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
import config_r7 as R  # noqa: E402

C = R.C
OUT = R.RESULTS_R7
R2_DIR = R.E2E_DIR / "revision_r2"
SNAP = Path(C.HF_HOME) / "hub" / "models--Qwen--Qwen3-32B" / "snapshots" / C.MODEL_REVISION

R7_SOURCES = ["config_r7.py", "protections_r7.py", "run_r7.py", "refine_grid_r7.py", "statistics_r7.py", "privacy_r7.py",
              "aggregate_r7.py", "freeze_r7.py", "precheck_r7.py", "estimate_r7.py", "engineering_r7.py", "tests/conftest.py",
              "tests/test_r7.py"]
R2_HARNESS = ["config_r2.py", "releases_r2.py", "continuation_r2.py", "protections_r2.py", "privacy_r2.py", "freeze_r2.py"]
HIST_MODULES = ["config.py", "protections.py", "render.py", "workflow.py", "utility.py", "privacy.py", "marble_tasks.py",
                "freeze.py", "evidence/verify_evidence.py", "evidence/query_batteries.json"]
R1_MODULES = ["attack_continuation.py", "statistics_r1.py", "config_r1.py", "freeze_r1.py", "releases.py"]
TOKENIZER_FILES = ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "config.json",
                   "generation_config.json", "model.safetensors.index.json"]
TESTBED = C.PAPER2_ROOT / "experiments" / "prisml_testbed_multiproducer.py"
SPEC = "REVISION_R7_SMALL_NOISE_SPEC.md"


def sha_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha_obj(o) -> str:
    return hashlib.sha256(json.dumps(o, sort_keys=True).encode()).hexdigest()


def design() -> dict:
    import statistics_r7
    return {"condition": R.CONDITION_ID, "mechanism": R.MECHANISM, "C_KV": R.C_KV, "object_dim": R.OBJECT_DIM,
            "rho_definition": "rho = sqrt(d) * sigma / C_KV; sigma = rho * C_KV / sqrt(d)",
            "rho_dev_grid": [repr(x) for x in R.RHO_DEV_GRID], "endpoint": {"eps_like": R.ENDPOINT_EPS,
            "sigma": repr(R.ENDPOINT_SIGMA), "rho": repr(R.ENDPOINT_RHO)}, "n_replicates": R.N_REPLICATES,
            "max_nonzero_settings": R.MAX_NONZERO_SETTINGS, "refinement_rule": R.REFINEMENT_RULE, "seed_rule": R.SEED_RULE,
            "stages": R.STAGES, "engineering": R.ENGINEERING,
            "engineering_limits": {"max_peak_gib": R.ENGINEERING_MAX_PEAK_GIB, "max_median_s": R.ENGINEERING_MAX_MEDIAN_S},
            "grid_binding": R.GRID_BINDING, "candidate_rule": R.CANDIDATE_RULE, "dev_families": R.DEV_FAMILIES,
            "eval_families": R.EVAL_FAMILIES, "primary_role": "I1", "primary_layers": C.PRIMARY_LAYERS,
            "statistics_plan": statistics_r7.__doc__,
            "n_perm": {"lr": R.N_PERM_LR, "r1": R.N_PERM_R1}, "n_boot": {"utility": R.N_BOOT_UTILITY, "paired": R.N_BOOT_PAIRED},
            "seed": R.SEED}


def upstream_hashes() -> dict:
    h = {f"hist/{f}": sha_file(R.E2E_DIR / f) for f in HIST_MODULES}
    h.update({f"r1/{f}": sha_file(R.R1_DIR / f) for f in R1_MODULES})
    h.update({f"r2/{f}": sha_file(R2_DIR / f) for f in R2_HARNESS})
    h["hist/prisml_testbed_multiproducer.py"] = sha_file(TESTBED)
    h["kv_calibration"] = sha_file(C.KV_CALIBRATION)
    for f in ("FROZEN.json", "POSTGATE_CONTINUATION.md", "split.json", "postgate_c3/c3_utility.json",
              "postgate_cliponly/cliponly_utility.json", "revision_r1_strong_attacker/FROZEN_R1.json",
              "revision_r2_structured_gaussian/FROZEN_R2.json"):
        h[f"hist_results/{f}"] = sha_file(C.RESULTS / f)
    for k, (p, _) in R.HIST.items():
        h[f"hist_records/{k}"] = sha_file(p)
    h.update({f"model_snapshot/{f}": sha_file(SNAP / f) for f in TOKENIZER_FILES})
    return h


def current_hashes() -> dict:
    h = {f"r7/{f}": sha_file(HERE / f) for f in R7_SOURCES}
    h.update(upstream_hashes())
    for f in (SPEC, "PRE_R7_DECLARATION.json", "R7_PRECHECK.json", "R7_ENGINEERING_REPORT.json", "R7_GRID_REFINEMENT.json",
              "R7_SELECTED_GRID.json"):
        h[f"r7_results/{f}"] = sha_file(OUT / f)
    h["r7_raw/R7_DEV_RECORDS.jsonl"] = sha_file(R.RAW_R7 / "records" / "R7_DEV_RECORDS.jsonl")
    h["r7_raw/R7_ENGINEERING_RECORDS.jsonl"] = sha_file(R.RAW_R7 / "engineering" / "R7_ENGINEERING_RECORDS.jsonl")
    return h


def _verify_upstream() -> dict:
    import freeze as F0
    import freeze_r1
    sys.path.insert(0, str(R2_DIR))
    import freeze_r2
    rec0 = json.loads((C.RESULTS / "FROZEN.json").read_text())
    bad0 = [k for k, v in F0.current_hashes().items() if rec0["hashes"].get(k) != v]
    assert not bad0 and sha_file(C.RESULTS / "FROZEN.json") == R.ORIGINAL_FROZEN_SHA256, f"original FROZEN.json fails: {bad0}"
    assert freeze_r1.verify()["freeze_sha256"] == R.FROZEN_R1_SHA256, "FROZEN_R1.json changed"
    r2 = freeze_r2.verify()["freeze_sha256"]
    assert sha_file(C.KV_CALIBRATION) == R.KV_CALIBRATION_SHA256
    for k, (p, want) in R.HIST.items():
        assert sha_file(p) == want, f"historical records changed: {k}"
    return {"original_FROZEN": "verified", "FROZEN_R1": R.FROZEN_R1_SHA256, "FROZEN_R2": r2, "historical_records": "verified"}


def declare() -> None:
    out = OUT / "PRE_R7_DECLARATION.json"
    assert not out.exists(), "already declared"
    assert not (R.RAW_R7 / "records").exists() or not any((R.RAW_R7 / "records").iterdir()), \
        "development/evaluation records exist: the declaration must precede them"
    pc = json.loads((OUT / "R7_PRECHECK.json").read_text())
    assert pc["all_passed"], "the pre-declaration integrity precheck must pass"
    eng = json.loads((OUT / "R7_ENGINEERING_REPORT.json").read_text())
    assert eng["passed"] and eng["records_sha256"] == sha_file(R.RAW_R7 / "engineering" / "R7_ENGINEERING_RECORDS.jsonl"), \
        "the pre-declaration engineering run must pass (and its records must be the reported ones)"
    up = _verify_upstream()
    OUT.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "declared_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "statement": "Written before any R7 release, record or result (development included). Post-review follow-up on the "
                     "previously evaluated population; not an independent replication; not a repair of the failed C0 gate.",
        "design": design(), "design_sha256": sha_obj(design()), "spec_sha256": sha_file(OUT / SPEC),
        "r7_sources": {f: sha_file(HERE / f) for f in R7_SOURCES}, "upstream": up, "upstream_hashes": upstream_hashes(),
        "precheck_sha256": sha_file(OUT / "R7_PRECHECK.json"), "engineering_report_sha256": sha_file(OUT / "R7_ENGINEERING_REPORT.json"),
        "engineering_records_sha256": eng["records_sha256"],
        "grid_binding": "the development-derived grid is NOT part of this declaration; it is produced by the declared rule as "
                        "R7_SELECTED_GRID.json and bound in FROZEN_R7.json (config_r7.GRID_BINDING)"},
        indent=1))
    print("wrote", out)


def confirm_freeze() -> None:
    import refine_grid_r7
    out = OUT / "FROZEN_R7.json"
    assert not out.exists(), "FROZEN_R7.json exists; a re-freeze is a deviation and must be recorded, not overwritten"
    assert not any(R.RAW_R7.joinpath("records").glob("R7_EVAL_RECORDS*")), "evaluation records exist before the freeze"
    pre = json.loads((OUT / "PRE_R7_DECLARATION.json").read_text())
    assert pre["design_sha256"] == sha_obj(design()), "design changed since the declaration"
    assert pre["r7_sources"] == {f: sha_file(HERE / f) for f in R7_SOURCES}, "R7 source changed since the declaration"
    assert pre["spec_sha256"] == sha_file(OUT / SPEC), "specification changed since the declaration"
    decl_sha = sha_file(OUT / "PRE_R7_DECLARATION.json")
    assert pre["precheck_sha256"] == sha_file(OUT / "R7_PRECHECK.json")
    assert pre["engineering_report_sha256"] == sha_file(OUT / "R7_ENGINEERING_REPORT.json")
    ref = json.loads((OUT / "R7_GRID_REFINEMENT.json").read_text())
    refine_grid_r7.check_record(ref)
    ref_sha = sha_file(OUT / "R7_GRID_REFINEMENT.json")
    final = refine_grid_r7.check_selected(json.loads((OUT / "R7_SELECTED_GRID.json").read_text()), ref, ref_sha, decl_sha)
    assert set(R.RHO_DEV_GRID) <= set(final), "a declared setting was dropped"
    _check_dev_complete(final)
    up = _verify_upstream()
    py = sys.executable
    tests = {}
    for name, path in (("historical", R.E2E_DIR / "tests"), ("r1", R.R1_DIR / "tests"), ("r2", R2_DIR / "tests"), ("r7", HERE / "tests")):
        t = subprocess.run([py, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(path)], capture_output=True, text=True)
        assert t.returncode == 0, f"{name} tests failing:\n" + t.stdout[-2000:]
        tests[name] = t.stdout.strip().splitlines()[-1]
    r1 = json.loads((R.R1_RESULTS / "FROZEN_R1.json").read_text())
    rec = {"r7": R.R7_NAME, "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "status": "frozen after development and the one-round refinement; before any evaluation-family R7 release",
           "model": [C.MODEL_ID, C.MODEL_REVISION], "upstream": up, "tests": tests, "hashes": current_hashes(),
           "design": design(), "design_sha256": sha_obj(design()),
           "bound_artefacts_sha256": {"declaration": decl_sha, "selected_grid": sha_file(OUT / "R7_SELECTED_GRID.json"),
                                      "refinement_record": ref_sha,
                                      "dev_records": sha_file(R.RAW_R7 / "records" / "R7_DEV_RECORDS.jsonl"),
                                      "dev_records_at_refinement": ref["inputs"]["dev_records_sha256"]},
           "final_rho_grid": final, "final_rho_grid_repr": [repr(x) for x in final],
           "final_settings": R.settings_from_grid(final), "K_nonzero_settings": len(final) + 1,
           "r1_selected_suffix": r1["selected_suffix"], "r1_selected_suffix_sha256": r1["selected_suffix_sha256"]}
    out.write_text(json.dumps(rec, indent=1))
    (OUT / "FROZEN_R7.json.sha256").write_text(f"{sha_file(out)}  FROZEN_R7.json\n")
    print("wrote", out, sha_file(out))


def _check_dev_complete(final: list[float]) -> None:
    recs = [json.loads(l) for l in open(R.RAW_R7 / "records" / "R7_DEV_RECORDS.jsonl")]
    have = {(r["task_id"], r["rendering_id"], r["setting"], r["replicate"]) for r in recs}
    for s in R.settings_from_grid(final):
        n = sum(1 for k in have if k[2] == s["id"])
        assert n == 20 * 3 * len(s["replicates"]), f"development run incomplete for {s['id']}: {n}"


def verify() -> dict:
    out = OUT / "FROZEN_R7.json"
    assert out.exists(), "R7 not frozen"
    side = (OUT / "FROZEN_R7.json.sha256").read_text().split()[0]
    assert sha_file(out) == side, "FROZEN_R7.json itself changed"
    rec = json.loads(out.read_text())
    _verify_upstream()
    cur = current_hashes()
    bad = sorted(k for k in set(rec["hashes"]) | set(cur) if rec["hashes"].get(k) != cur.get(k))
    assert not bad, f"R7 FREEZE VIOLATION -- hashes changed: {bad}"
    assert sha_obj(design()) == rec["design_sha256"], "R7 FREEZE VIOLATION -- design changed"
    return {**rec, "freeze_sha256": side}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    for f in ("declare", "confirm_freeze", "verify", "upstream"):
        g.add_argument("--" + f.replace("_", "-"), action="store_true")
    a = ap.parse_args()
    if a.declare:
        declare()
    elif a.confirm_freeze:
        confirm_freeze()
    elif a.upstream:
        print(json.dumps(_verify_upstream(), indent=1))
    else:
        print(json.dumps({k: v for k, v in verify().items() if k in ("freeze_sha256", "frozen_utc", "final_rho_grid_repr")}))
