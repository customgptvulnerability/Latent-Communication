#!/usr/bin/env python3
"""R6 pre-run invariant audit (after FROZEN_R6, before the run). Construction-only: no decision, attack or utility output
is computed. Evaluation tasks 3 and 4 (first two by id) x 3 renderings x 5 roles, plus the pytest suites.
Writes results/revision_r6_depth/audit/R6_INVARIANT_AUDIT.json."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import config_r6 as R  # noqa: E402

C = R.C


def main():
    out = R.OUT / "audit" / "R6_INVARIANT_AUDIT.json"
    assert not out.exists()
    import freeze_r6
    fz = freeze_r6.verify()
    py = sys.executable; tests = {}
    for name, path in (("historical", R.E2E_DIR / "tests"), ("r1", R.E2E_DIR / "revision_r1" / "tests"),
                       ("r2", R.E2E_DIR / "revision_r2" / "tests"), ("r4", R.E2E_DIR / "revision_r4" / "tests"), ("r6", HERE / "tests")):
        t = subprocess.run([py, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(path)], capture_output=True, text=True)
        tests[name] = {"returncode": t.returncode, "summary": t.stdout.strip().splitlines()[-1]}
    os.environ["HF_HOME"] = C.HF_HOME
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import protections as P
    import render as Rd
    import workflow as W
    import r6_core as RC
    from marble_tasks import load_tasks, schema_split
    from releases_r2 import Encoder, load_records
    tasks = load_tasks(); split = schema_split(tasks)
    ev = sorted([t for t in tasks if t["family_id"] in split["confirm_families"]], key=lambda t: int(t["task_id"]))[:2]
    c0r = load_records("C0"); c3r = load_records("C3")
    c2r = {(r["task_id"], r["rendering"]): r for r in map(json.loads, open(R.HIST_C2[0])) if r["condition"] == "C2_eps16"}
    tok = AutoTokenizer.from_pretrained(C.MODEL_ID, revision=C.MODEL_REVISION)
    model = AutoModelForCausalLM.from_pretrained(C.MODEL_ID, revision=C.MODEL_REVISION, dtype=torch.bfloat16).to(R.DEVICE).eval()
    classes = Rd.admissible_s_classes(tok)["classes"]
    calib = P.load_calibration(); sigma = P.noise_params(R.EPS, calib)["sigma"]
    enc = Encoder(model, tok, C.RAW_DIR / "evidence_confirm")
    chk = {k: [] for k in ("d32_eq_hist_c2", "d64_eq_hist_c0", "d40_split", "d48_split", "d56_split", "seed_replay", "sigma_replay",
                           "upper_layers_eq_c3_no_second_clip", "deterministic_replay", "lower_features_invariant",
                           "upper_features_restore_at_boundary", "rendering_and_task_match", "device_cuda2", "seq_len_unchanged")}
    for t in ev:
        for ri, S in enumerate(classes):
            c0rec = c0r[(t["task_id"], ri, "C0")]; c2rec = c2r[(t["task_id"], ri)]; c3rec = c3r[(t["task_id"], ri, "C3_eps16")]
            chk["rendering_and_task_match"].append(c0rec["S"] == S == c2rec["S"] and c0rec["task_id"] == t["task_id"])
            for k in range(5):
                e_ = enc.encode(t, k, S, c0rec)
                seed = P.release_seed("confirm", t["task_id"], ri, k + 1, R.EPS)
                chk["seed_replay"].append(seed == c2rec["condition_params"][k]["seed"])
                chk["sigma_replay"].append(sigma == c2rec["condition_params"][k]["sigma"] == R.SIGMA_EXPECTED)
                c3 = P.apply_c3(e_["cache"], calib["C_kv"], sigma, seed)
                assert P.fingerprint(c3) == c3rec["fingerprints"][k]
                c2 = P.apply_c2_from_c3(e_["cache"], c3)
                deps = {d: RC.restore(e_["cache"], c2, d) for d in R.DEPTHS}
                chk["d32_eq_hist_c2"].append(P.fingerprint(deps[32]) == c2rec["fingerprints"][k])
                chk["d64_eq_hist_c0"].append(P.fingerprint(deps[64]) == c0rec["fingerprints"][k])
                for d in (40, 48, 56):
                    chk[f"d{d}_split"].append(RC.check_definition(deps[d], e_["cache"], c2, d))
                chk["upper_layers_eq_c3_no_second_clip"].append(all(
                    torch.equal(deps[d].layers[l].keys, c3.layers[l].keys) and torch.equal(deps[d].layers[l].values, c3.layers[l].values)
                    for d in R.DEPTHS for l in range(d, 64)))
                chk["deterministic_replay"].append(P.fingerprint(RC.restore(e_["cache"], c2, 48)) == P.fingerprint(deps[48]))
                chk["device_cuda2"].append(all(str(l.keys.device) == R.DEVICE for d in deps.values() for l in d.layers))
                chk["seq_len_unchanged"].append(all(d.get_seq_length() == len(e_["canonical_ids"]) for d in deps.values()))
                if k == 0:
                    feats = {d: W.release_features(deps[d], e_["after"]) for d in R.DEPTHS}
                    with np.load(C.RAW_DIR / "confirm" / f"features_C0_{t['task_id']}_{ri}_I1.npz") as z0, \
                         np.load(C.RAW_DIR / "postgate_c2" / f"features_C2_eps16_{t['task_id']}_{ri}_I1.npz") as z2:
                        chk["lower_features_invariant"].append(all(np.array_equal(feats[d][l], z0[str(l)]) for d in R.DEPTHS for l in R.LOWER_ATTACKED))
                        chk["upper_features_restore_at_boundary"].append(all(
                            np.array_equal(feats[d][l], (z0 if l < d else z2)[str(l)]) for d in R.DEPTHS for l in R.UPPER_ATTACKED))
                del c3, c2, deps
            torch.cuda.empty_cache()
    summary = {k: f"{sum(v)}/{len(v)}" for k, v in chk.items()}
    allp = all(all(v) for v in chk.values()) and all(x["returncode"] == 0 for x in tests.values())
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "frozen_r6_sha256": fz["freeze_sha256"],
                               "tests": tests, "construction_checks": summary, "tasks": [t["task_id"] for t in ev],
                               "note": "construction only; no decision/attack/utility output computed", "all_passed": allp}, indent=1))
    print(json.dumps({"tests": tests, "checks": summary, "all_passed": allp}, indent=1))


if __name__ == "__main__":
    main()
