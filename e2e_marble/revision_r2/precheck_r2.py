#!/usr/bin/env python3
"""Pre-freeze GPU precheck -> R2_MATCHED_C3_AUDIT_PRECHECK.json.

Part A (evaluation families; NO STRUCTGAUSS release with the real weights is built or evaluated there):
  for the first 2 evaluation tasks x 3 renderings x 5 roles x 11 eps:
    - historical protections.apply_c3 reproduces the historical C3 fingerprint;
    - matched_c3_and_struct with w == 1 gives C3 == STRUCT byte-for-byte == historical fingerprint (invariant D on real caches).
Part B (one development task, real frozen weights; no downstream outcome computed):
    - clip_global == apply_c3's pre-noise object; base_draw == apply_c3's draw (E, F);
    - STRUCT - x_clip == (n*sigma)*w_vec exactly in float32, before the bf16 cast;
    - every K and every V block of every layer differs from the clipped object (I);
    - empirical per-layer noise energy ratio STRUCT/C3 ~= w_l^2 (descriptive) and the total ratio ~= 1 (G);
    - determinism: a second call reproduces the release fingerprint (M).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import config_r2 as R  # noqa: E402

C = R.C
OUT = R.RESULTS_R2


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cuda:2"); a = ap.parse_args()
    out = OUT / "R2_MATCHED_C3_AUDIT_PRECHECK.json"
    assert not out.exists()
    os.environ["HF_HOME"] = C.HF_HOME
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import protections as P
    import protections_r2 as P2
    import render as Rd
    import releases_r2 as RL
    from marble_tasks import load_tasks, schema_split
    tasks = load_tasks(); split = schema_split(tasks)
    tok = AutoTokenizer.from_pretrained(C.MODEL_ID, revision=C.MODEL_REVISION)
    model = AutoModelForCausalLM.from_pretrained(C.MODEL_ID, revision=C.MODEL_REVISION, dtype=torch.bfloat16).to(a.device).eval()
    classes = Rd.admissible_s_classes(tok)["classes"]
    calib = P.load_calibration(); noise = {e: P.noise_params(e, calib) for e in R.EPS_GRID}
    weights = json.loads((OUT / "R2_LAYER_SENSITIVITY_PROFILE.json").read_text())["weights_w"]
    w_vec = P2.weight_vector(weights, R.N_LAYERS, R.LAYER_BLOCK_DIM, a.device)
    ones = P2.weight_vector([1.0] * R.N_LAYERS, R.N_LAYERS, R.LAYER_BLOCK_DIM, a.device)
    res = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    # ---- Part A ----
    ev_tasks = sorted([t for t in tasks if t["family_id"] in R.EVAL_FAMILIES], key=lambda t: int(t["task_id"]))[:2]
    c0r = RL.load_records("C0"); c3r = RL.load_records("C3")
    enc = RL.Encoder(model, tok, C.RAW_DIR / "evidence_confirm")
    n_ok = n = 0; fails = []
    for t in ev_tasks:
        for ri, S in enumerate(classes):
            c0 = c0r[(t["task_id"], ri, "C0")]
            for k in range(R.N_ROLES):
                e_ = enc.encode(t, k, S, c0)
                assert P.fingerprint(e_["cache"]) == c0["fingerprints"][k]
                for eps in R.EPS_GRID:
                    h = c3r[(t["task_id"], ri, f"C3_eps{eps:g}")]
                    seed = P.release_seed("confirm", t["task_id"], ri, k + 1, eps)
                    assert seed == h["condition_params"][k]["seed"] and noise[eps]["sigma"] == h["condition_params"][k]["sigma"]
                    hist_ok = P.fingerprint(P.apply_c3(e_["cache"], calib["C_kv"], noise[eps]["sigma"], seed)) == h["fingerprints"][k]
                    c3, st1, _ = P2.matched_c3_and_struct(e_["cache"], calib["C_kv"], noise[eps]["sigma"], seed, ones, want_hashes=False)
                    f3, fs = P.fingerprint(c3), P.fingerprint(st1)
                    ok = hist_ok and f3 == h["fingerprints"][k] and fs == f3
                    n += 1; n_ok += ok
                    if not ok:
                        fails.append([t["task_id"], ri, k + 1, eps])
                    del c3, st1
                del e_
            torch.cuda.empty_cache()
    res["part_A_eval_C3_regeneration_and_all_ones_identity"] = {"tasks": [t["task_id"] for t in ev_tasks], "n_checks": n,
                                                                "n_pass": n_ok, "failures": fails}

    # ---- Part B ----
    dev_t = sorted([t for t in tasks if t["family_id"] in R.DEV_FAMILIES], key=lambda t: int(t["task_id"]))[0]
    d0 = RL.load_records("DEV_C0")[(dev_t["task_id"], 0, "C0")]
    encd = RL.Encoder(model, tok, C.DEV_EVIDENCE_DIR)
    e_ = encd.encode(dev_t, 0, classes[0], d0)
    assert P.fingerprint(e_["cache"]) == d0["fingerprints"][0]
    eps = 8.0; sig = noise[eps]["sigma"]; seed = P.release_seed("dev", dev_t["task_id"], 0, 1, eps)
    # reference: apply_c3 internals recomputed independently
    xr = P._flat(copy.deepcopy(e_["cache"])); nr = xr.norm(dim=1, keepdim=True)
    xr = xr * torch.clamp(calib["C_kv"] / nr.clamp_min(1e-12), max=1.0)
    gr = torch.randn(xr.shape, generator=torch.Generator(device=xr.device).manual_seed(seed), device=xr.device, dtype=xr.dtype)
    x2 = P2.clip_global(copy.deepcopy(e_["cache"]), calib["C_kv"]); g2 = P2.base_draw(x2, seed)
    clip_identical = bool(torch.equal(xr, x2)); draw_identical = bool(torch.equal(gr, g2))
    pre_struct = x2 + (g2 * sig) * w_vec
    c3, st, info = P2.matched_c3_and_struct(e_["cache"], calib["C_kv"], sig, seed, w_vec)
    built = copy.deepcopy(e_["cache"]); P._unflat(built, pre_struct)
    exact_struct_noise = P.fingerprint(built) == P.fingerprint(st)          # STRUCT == cast(x_clip + (n*sigma)*w) byte-for-byte
    st_again = P2.apply_structgauss(e_["cache"], calib["C_kv"], sig, seed, w_vec)
    determinism = P.fingerprint(st) == P.fingerprint(st_again)
    # K/V block coverage vs the clipped (pre-noise) object, per layer
    clipped_cache = copy.deepcopy(e_["cache"]); P._unflat(clipped_cache, x2)
    kv_cov = [bool(not torch.equal(st.layers[l].keys, clipped_cache.layers[l].keys) and not torch.equal(st.layers[l].values, clipped_cache.layers[l].values))
              for l in range(R.N_LAYERS)]
    # empirical noise energy (float32, before cast)
    ns = ((g2 * sig) * w_vec).view(-1, R.N_LAYERS, R.LAYER_BLOCK_DIM).pow(2).sum(dim=(0, 2)).double()
    nc = (g2 * sig).view(-1, R.N_LAYERS, R.LAYER_BLOCK_DIM).pow(2).sum(dim=(0, 2)).double()
    per_layer_ratio = (ns / nc).cpu().numpy(); w2 = np.asarray(weights) ** 2
    res["part_B_dev_real_weights"] = {
        "task": dev_t["task_id"], "role": "I1", "eps": eps,
        "pre_noise_clip_identical_to_apply_c3": clip_identical, "base_draw_identical_to_apply_c3": draw_identical,
        "struct_equals_cast_of_xclip_plus_sigma_w_g": exact_struct_noise, "determinism_fingerprint_equal": bool(determinism),
        "kv_blocks_all_layers_perturbed": all(kv_cov), "n_layers_perturbed": int(sum(kv_cov)),
        "per_layer_energy_ratio_vs_w2_max_rel_err": float(np.max(np.abs(per_layer_ratio - w2) / w2)),
        "total_energy_ratio_struct_over_c3": float(ns.sum() / nc.sum()),
        "info_hashes": info, "c3_fp_differs_from_struct": P.fingerprint(c3) != P.fingerprint(st)}
    b = res["part_B_dev_real_weights"]
    res["all_passed"] = bool(n_ok == n and not fails and clip_identical and draw_identical and b["struct_equals_cast_of_xclip_plus_sigma_w_g"]
                             and determinism and all(kv_cov) and b["per_layer_energy_ratio_vs_w2_max_rel_err"] < 1e-5
                             and abs(b["total_energy_ratio_struct_over_c3"] - 1) < 0.01 and b["c3_fp_differs_from_struct"])
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
