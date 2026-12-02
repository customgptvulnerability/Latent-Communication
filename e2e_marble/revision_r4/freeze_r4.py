#!/usr/bin/env python3
"""R4 declaration / freeze / verification.

  --declare          PRE_R4_DECLARATION.json (after the spec and the Paper-1-source C_KV calibration; before any MARBLE
                     evaluation-family R4 run). Refuses if any evaluation-family R4 output exists.
  --confirm-freeze   FROZEN_R4.json: refuses unless all historical / R1 / R2 / R3 artifacts keep their hashes, every test
                     suite passes, the GPU precheck passed, and no evaluation-family R4 output exists. Never overwrites.
  --verify           required by run_r4.py --phase eval and aggregate_r4.py.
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
import config_r4 as R  # noqa: E402

C = R.C
OUT = R.RESULTS_R4
SNAP = Path(C.HF_HOME) / "hub" / "models--meta-llama--Llama-3.3-70B-Instruct" / "snapshots" / R.MODEL_REVISION
R4_SOURCES = ["config_r4.py", "llama_adapter.py", "calibrate_ckv_llama.py", "run_r4.py", "aggregate_r4.py", "freeze_r4.py",
              "precheck_r4.py", "tests/conftest.py", "tests/test_r4.py"]
HIST_MODULES = ["config.py", "protections.py", "render.py", "workflow.py", "utility.py", "privacy.py", "marble_tasks.py",
                "freeze.py", "evidence/verify_evidence.py", "evidence/query_batteries.json"]
R1_MODULES = ["revision_r1/attack_continuation.py", "revision_r1/statistics_r1.py", "revision_r1/config_r1.py"]
R2_MODULES = ["revision_r2/statistics_r2.py", "revision_r2/protections_r2.py"]
EXP_FILES = ["prisml_attack_a2_tail.py", "gate3r_stage4_kv_calibration_qwen3_32b.py", "gate3r_design_c_generate.py",
             "gate0_signal_check.py", "prisml_testbed_multiproducer.py"]
TOKENIZER_FILES = ["tokenizer.json", "tokenizer_config.json", "config.json", "generation_config.json", "model.safetensors.index.json"]
UPSTREAM = {  # frozen artifacts that must keep their hashes
    "results/e2e_marble/FROZEN.json": "2538dec0a523272ad3a4b63839f4cd9e2b363b696dcedb252ae2932e9d46287e",
    "results/e2e_marble/revision_r1_strong_attacker/FROZEN_R1.json": "6fefdae71f8e228b5815e4ef050d746d217166d50c033f61f2c5874294351001",
    "results/e2e_marble/revision_r2_structured_gaussian/FROZEN_R2.json": "98cb14449dae6223e5273b2e6c7f535c6d7bd736cae0184f84deab90c83decba",
    "results/e2e_marble/revision_r3_c0_replication/R3_FEASIBILITY_REPORT.md": "a7d080b0718eae109dc3f3c722bf8a9d31a408be88a24c14fc1f22e05eb54000",
    "results/e2e_marble/revision_r4_cross_model/R4_ARCHITECTURE_AUDIT.md": "f83cc876145af43962e38622b2ff2ec9558f68f4124fccfe1ea87bfbcb0c8864",
    "results/e2e_marble/confirm/c0_gate.json": "fcca2fe221dc4dd1abd1684ac0f4cea0b7b1e04e4291e8f43bef8bb17b16d41b",
}
UPSTREAM_RAW = {
    "confirm/records_c0.jsonl": "a395b96597f144dd2e44ee21a96324dc3e6971723d7d96a938ef81c6a70a5cc9",
    "postgate_c1/records_c1.jsonl": "da7bbfa13c993a32de4e712fa602c8059958147029b4e77a13f1cb5b435c2989",
    "postgate_c2/records_c2.jsonl": "025ef2a3a1d07ddd6c8f394ebf4669ca3703881894dbb01ca413fe24d7bededd",
    "postgate_c3/records_c3.jsonl": "3b5f1c373ea7cb354bc4bae761363cb86e441810ab0f73aa58df346888ab2978",
    "postgate_cliponly/records_cliponly.jsonl": "5bf63d91ef4f196721fb35649b818c9a838a658f464413bba3caae4735393812",
    "dev/records_c0.jsonl": "50ad37784d63441d27b47b7ef6a3ea2e44d1e1c60e3c8f60f92e2b3304019441",
}


def sha_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha_obj(o) -> str:
    return hashlib.sha256(json.dumps(o, sort_keys=True, default=str).encode()).hexdigest()


def design() -> dict:
    return {"model": [R.MODEL_ID, R.MODEL_REVISION], "attack_layers": R.ATTACK_LAYERS, "object_dim": R.OBJECT_DIM,
            "protected_values": R.PROTECTED_VALUES, "template_date": R.TEMPLATE_DATE, "eot_id": R.EOT_ID, "eos_ids": R.EOS_IDS,
            "devices": R.DEVICES, "max_memory": R.MAX_MEMORY, "proc_device": R.PROC_DEVICE, "calibration": R.CALIBRATION,
            "calib_pairset_sha256": R.CALIB_PAIRSET_SHA256, "eps_grid": R.EPS_GRID, "delta": R.DELTA, "seed_rule": R.SEED_RULE,
            "conditions": R.CONDITIONS_STAGE_A + R.CONDITIONS_STAGE_C, "gate": R.GATE, "candidate_rule": R.CANDIDATE_RULE,
            "outcomes": R.OUTCOMES, "n_perm_lr": R.N_PERM_LR, "gemma": "CASE E, no runs"}


def eval_outputs_exist() -> list[str]:
    hits = [str(p) for p in (R.LLAMA_OUT / "raw").glob("R4_LLAMA_RAW_RECORDS_stage*.jsonl")]
    hits += [str(p) for p in (R.RAW_R4 / "features" / "eval").glob("*.npz")] if (R.RAW_R4 / "features" / "eval").exists() else []
    return hits


def upstream_check() -> dict:
    root = C.PAPER2_ROOT
    bad = {k: sha_file(root / k) for k, v in UPSTREAM.items() if sha_file(root / k) != v}
    bad.update({k: sha_file(C.RAW_DIR / k) for k, v in UPSTREAM_RAW.items() if sha_file(C.RAW_DIR / k) != v})
    assert not bad, f"historical/R1/R2/R3 artifact changed: {bad}"
    import freeze as F0
    rec0 = json.loads((C.RESULTS / "FROZEN.json").read_text())
    assert not [k for k, v in F0.current_hashes().items() if rec0["hashes"].get(k) != v], "original FROZEN.json fails"
    import freeze_r1
    assert freeze_r1.verify()["freeze_sha256"] == UPSTREAM["results/e2e_marble/revision_r1_strong_attacker/FROZEN_R1.json"]
    sys.path.insert(0, str(R.E2E_DIR / "revision_r2"))
    import freeze_r2
    assert freeze_r2.verify()["freeze_sha256"] == UPSTREAM["results/e2e_marble/revision_r2_structured_gaussian/FROZEN_R2.json"]
    return {"historical_r1_r2_r3": "verified", "n_checked": len(UPSTREAM) + len(UPSTREAM_RAW) + 3}


def current_hashes() -> dict:
    h = {f"r4/{f}": sha_file(HERE / f) for f in R4_SOURCES}
    h.update({f"hist/{f}": sha_file(R.E2E_DIR / f) for f in HIST_MODULES})
    h.update({f"r1r2/{f}": sha_file(R.E2E_DIR / f) for f in R1_MODULES + R2_MODULES})
    exp = C.PAPER2_ROOT / "experiments"
    h.update({f"experiments/{f}": sha_file(exp / f) for f in EXP_FILES})
    h["kv_calibration_qwen"] = sha_file(C.KV_CALIBRATION)
    h.update({f"llama_snapshot/{f}": sha_file(SNAP / f) for f in TOKENIZER_FILES})
    for f in ("REVISION_R4_CROSS_MODEL_SPEC.md", "PRE_R4_DECLARATION.json", "R4_ARCHITECTURE_AUDIT.md",
              "llama/calibration/R4_LLAMA_CKV_CALIBRATION.json", "llama/audits/R4_LLAMA_PRECHECK.json"):
        h[f"r4_results/{f}"] = sha_file(OUT / f)
    return h


def declare() -> None:
    out = OUT / "PRE_R4_DECLARATION.json"
    assert not out.exists() and not eval_outputs_exist()
    cal = json.loads((R.LLAMA_OUT / "calibration" / "R4_LLAMA_CKV_CALIBRATION.json").read_text())
    out.write_text(json.dumps({
        "declared_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "statement": "Written before any MARBLE evaluation-family R4 run. Llama-3.3-70B only; Gemma-3-27B CASE E. Gate, "
                     "criteria and outcome cases are fixed here; Gate A2 is PRESPECIFIED to permit a descriptive C3 analysis.",
        "design": design(), "design_sha256": sha_obj(design()),
        "calibration": {"C_kv_llama": cal["C_kv_per_token_median_norm"], "n_positions": cal["n_token_positions_for_C"],
                        "pair_set_sha256": cal["pair_set_sha256"], "sigma_by_eps": {k: v["sigma"] for k, v in cal["sigma_by_eps"].items()}},
        "spec_sha256": sha_file(OUT / "REVISION_R4_CROSS_MODEL_SPEC.md"), "upstream": upstream_check()}, indent=1))
    print("wrote", out)


def confirm_freeze() -> None:
    out = OUT / "FROZEN_R4.json"
    assert not out.exists(), "FROZEN_R4.json exists; never overwritten"
    assert not eval_outputs_exist(), "evaluation-family R4 output exists before the freeze"
    up = upstream_check()
    pre = json.loads((R.LLAMA_OUT / "audits" / "R4_LLAMA_PRECHECK.json").read_text())
    assert pre["all_passed"], "GPU precheck failed"
    py = sys.executable; tests = {}
    for name, path in (("historical", R.E2E_DIR / "tests"), ("r1", R.E2E_DIR / "revision_r1" / "tests"),
                       ("r2", R.E2E_DIR / "revision_r2" / "tests"), ("r4", HERE / "tests")):
        t = subprocess.run([py, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(path)], capture_output=True, text=True)
        assert t.returncode == 0, f"{name} tests failing:\n" + t.stdout[-2000:]
        tests[name] = t.stdout.strip().splitlines()[-1]
    cal = json.loads((R.LLAMA_OUT / "calibration" / "R4_LLAMA_CKV_CALIBRATION.json").read_text())
    rec = {"r4": R.R4_NAME, "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "status": "frozen before any MARBLE evaluation-family R4 run", "upstream": up, "tests": tests,
           "hashes": current_hashes(), "design": design(), "design_sha256": sha_obj(design()),
           "C_kv_llama": cal["C_kv_per_token_median_norm"], "sigma_by_eps": {k: v["sigma"] for k, v in cal["sigma_by_eps"].items()},
           "precheck_summary": {k: v for k, v in pre.items() if k != "details"}}
    out.write_text(json.dumps(rec, indent=1))
    (OUT / "FROZEN_R4.json.sha256").write_text(f"{sha_file(out)}  FROZEN_R4.json\n")
    print("wrote", out, sha_file(out))


def verify() -> dict:
    out = OUT / "FROZEN_R4.json"
    assert out.exists(), "R4 not frozen"
    side = (OUT / "FROZEN_R4.json.sha256").read_text().split()[0]
    assert sha_file(out) == side, "FROZEN_R4.json itself changed"
    rec = json.loads(out.read_text())
    upstream_check()
    cur = current_hashes()
    bad = sorted(k for k in set(rec["hashes"]) | set(cur) if rec["hashes"].get(k) != cur.get(k))
    assert not bad, f"R4 FREEZE VIOLATION -- hashes changed: {bad}"
    assert sha_obj(design()) == rec["design_sha256"], "R4 FREEZE VIOLATION -- design changed"
    return {**rec, "freeze_sha256": side}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    for f in ("declare", "confirm_freeze", "verify"):
        g.add_argument("--" + f.replace("_", "-"), action="store_true")
    a = ap.parse_args()
    declare() if a.declare else confirm_freeze() if a.confirm_freeze else print(
        json.dumps({k: v for k, v in verify().items() if k in ("freeze_sha256", "frozen_utc")}))
