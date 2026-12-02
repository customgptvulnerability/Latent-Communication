#!/usr/bin/env python3
"""PRE-DECLARATION GPU integrity precheck on REAL caches -> R7_PRECHECK.json. No decision agent, no attacker, no outcome.

On evaluation caches ONLY predetermined integrity checks are made, and ONLY their booleans/counts (and the identities of any
failing release) are stored: no norm, diagnostic, feature, score or statistic of an evaluation cache is computed or saved.

Part A (evaluation families, provenance only -- the R2 precedent): first 2 evaluation tasks x 3 renderings x 5 roles:
  - the regenerated C0 release == historical C0 fingerprint;
  - rho = 0 release (build_release) == historical CLIPONLY fingerprint;
  - replicate-0 endpoint release (base_seed rep 0) == protections.apply_c3(cache, C_KV, sigma_8192, historical seed)
    == historical C3_eps8192 fingerprint, and base_seed(rep 0) == the historical seed.
Part B (first evaluation task only, all roles x renderings): every nonzero setting x replicate release ==
  protections.apply_c3(cache, C_KV, sigma, base_seed(rep)) byte-for-byte (so the replicate's single base draw is what every
  sigma scales), and the 3 replicate seeds are distinct.
Part C (first development task, all roles, rendering 0, every setting x replicate): numerical diagnostics only
  (casting survival of very small noise); descriptive, never used for any decision.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import config_r7 as R  # noqa: E402

C = R.C
sys.path.insert(0, str(R.E2E_DIR / "revision_r2"))
OUT = R.RESULTS_R7


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cuda:2"); a = ap.parse_args()
    assert a.device in C.ALLOWED_DEVICES
    out = OUT / "R7_PRECHECK.json"
    assert not out.exists()
    assert not (OUT / "PRE_R7_DECLARATION.json").exists(), "the integrity precheck runs BEFORE the declaration"
    os.environ["HF_HOME"] = C.HF_HOME
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import protections as P
    import protections_r7 as P7
    import releases_r2 as RL
    import render as Rd
    from marble_tasks import load_tasks
    tasks = load_tasks()
    tok = AutoTokenizer.from_pretrained(C.MODEL_ID, revision=C.MODEL_REVISION)
    model = AutoModelForCausalLM.from_pretrained(C.MODEL_ID, revision=C.MODEL_REVISION, dtype=torch.bfloat16).to(a.device).eval()
    classes = Rd.admissible_s_classes(tok)["classes"]
    calib = P.load_calibration(); assert calib["C_kv"] == R.C_KV
    Ck = calib["C_kv"]
    settings = R.settings_from_grid(list(R.RHO_DEV_GRID))
    endpoint = next(s for s in settings if s["kind"] == "historical_endpoint")
    rho0 = settings[0]
    res = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "grid": [s["id"] for s in settings]}

    ev = sorted([t for t in tasks if t["family_id"] in R.EVAL_FAMILIES], key=lambda t: int(t["task_id"]))
    c0r, c3r, cor = RL.load_records("C0"), RL.load_records("C3"), RL.load_records("CLIPONLY")
    enc = RL.Encoder(model, tok, C.RAW_DIR / "evidence_confirm")
    A = {"n": 0, "pass": 0, "failures": []}
    B = {"n": 0, "pass": 0, "failures": [], "distinct_replicate_seeds": True}
    for ti, t in enumerate(ev[:2]):
        for ri, S in enumerate(classes):
            c0 = c0r[(t["task_id"], ri, "C0")]
            for k in range(R.N_ROLES):
                e = enc.encode(t, k, S, c0)
                fp0 = P.fingerprint(e["cache"])
                rel0, _ = P7.build_release(e["cache"], Ck, rho0, None, want_diag=False)
                h3 = c3r[(t["task_id"], ri, f"C3_eps{R.ENDPOINT_EPS:g}")]
                sd = P7.base_seed("confirm", t["task_id"], ri, k + 1, 0)
                relH, _ = P7.build_release(e["cache"], Ck, endpoint, sd, want_diag=False)
                fpH = P.fingerprint(relH)
                ok = (fp0 == c0["fingerprints"][k] and P.fingerprint(rel0) == cor[(t["task_id"], ri, "CLIPONLY")]["fingerprints"][k]
                      and sd == h3["condition_params"][k]["seed"] and fpH == h3["fingerprints"][k]
                      and fpH == P.fingerprint(P.apply_c3(e["cache"], Ck, R.ENDPOINT_SIGMA, sd)))
                A["n"] += 1; A["pass"] += ok
                if not ok:
                    A["failures"].append([t["task_id"], ri, k + 1])
                del rel0, relH
                if ti == 0:
                    sds = [P7.base_seed("confirm", t["task_id"], ri, k + 1, r) for r in range(R.N_REPLICATES)]
                    B["distinct_replicate_seeds"] &= len(set(sds)) == R.N_REPLICATES
                    for s in settings[1:]:
                        for r in s["replicates"]:
                            rel, _ = P7.build_release(e["cache"], Ck, s, sds[r], want_diag=False)
                            ok2 = P.fingerprint(rel) == P.fingerprint(P.apply_c3(e["cache"], Ck, s["sigma"], sds[r]))
                            B["n"] += 1; B["pass"] += ok2
                            if not ok2:
                                B["failures"].append([t["task_id"], ri, k + 1, s["id"], r])
                            del rel
                del e
                torch.cuda.empty_cache()
    res["part_A_eval_historical_provenance"] = A
    res["part_B_eval_replicate_draw_identity"] = B

    dev_t = sorted([t for t in tasks if t["family_id"] in R.DEV_FAMILIES], key=lambda t: int(t["task_id"]))[0]
    d0 = RL.load_records("DEV_C0")[(dev_t["task_id"], 0, "C0")]
    encd = RL.Encoder(model, tok, C.DEV_EVIDENCE_DIR)
    Cdiag = []
    for k in range(R.N_ROLES):
        e = encd.encode(dev_t, k, classes[0], d0)
        assert P.fingerprint(e["cache"]) == d0["fingerprints"][k]
        base = P7.role_base_diagnostics(e["cache"], Ck)
        for s in settings[1:]:
            for r in s["replicates"]:
                _, d = P7.build_release(e["cache"], Ck, s, P7.base_seed("dev", dev_t["task_id"], 0, k + 1, r))
                Cdiag.append({"role": k + 1, "setting": s["id"], "replicate": r, "diag": d})
        Cdiag.append({"role": k + 1, "base": base})
        del e
        torch.cuda.empty_cache()
    res["part_C_dev_numerical_diagnostics_descriptive"] = {"task": dev_t["task_id"], "rendering": 0, "records": Cdiag}
    res["all_passed"] = bool(A["n"] == A["pass"] == 2 * 3 * R.N_ROLES and not A["failures"] and B["n"] == B["pass"] > 0
                             and not B["failures"] and B["distinct_replicate_seeds"])
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "part_C_dev_numerical_diagnostics_descriptive"}, indent=1))


if __name__ == "__main__":
    main()
