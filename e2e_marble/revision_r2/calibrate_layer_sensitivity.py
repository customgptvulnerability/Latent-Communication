#!/usr/bin/env python3
"""Development-only layer-sensitivity calibration for STRUCTGAUSS (families {0,1}, condition C0, 300 releases).

  (default)   compute C_l, r_l, DeltaHat_l, w_l -> R2_LAYER_SENSITIVITY_PROFILE.json + RAW_R2/calibration_intermediates.npz
  --verify    independent recomputation in a new process; must reproduce the profile and intermediates exactly
              -> R2_PROFILE_RECOMPUTATION.json

This module never reads evaluation-family data or any STRUCTGAUSS output (asserted by test L).
"""
from __future__ import annotations

import argparse
import hashlib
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
PAIRS = [(0, 1), (0, 2), (1, 2)]


def compute(device: str) -> dict:
    os.environ["HF_HOME"] = C.HF_HOME
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import protections as P
    import render as Rd
    import releases_r2 as RL
    from marble_tasks import load_tasks, schema_split
    from verify_evidence import verify

    tasks = load_tasks(); split = schema_split(tasks)
    assert sorted(split["dev_families"]) == R.DEV_FAMILIES and sorted(split["confirm_families"]) == R.EVAL_FAMILIES
    dev = sorted([t for t in tasks if t["family_id"] in R.DEV_FAMILIES], key=lambda t: int(t["task_id"]))
    assert len(dev) == 20 and all(t["family_id"] in R.DEV_FAMILIES for t in dev)
    ev_info = verify(C.DEV_EVIDENCE_DIR, "dev")
    recs = RL.load_records("DEV_C0")
    tok = AutoTokenizer.from_pretrained(C.MODEL_ID, revision=C.MODEL_REVISION)
    model = AutoModelForCausalLM.from_pretrained(C.MODEL_ID, revision=C.MODEL_REVISION, dtype=torch.bfloat16).to(device).eval()
    classes = Rd.admissible_s_classes(tok)["classes"]
    enc = RL.Encoder(model, tok, C.DEV_EVIDENCE_DIR)

    def layer_blocks(cache):
        x = P._flat(cache)                                         # [seq, 131072] float32, frozen layout
        assert x.shape[1] == R.OBJECT_DIM
        return x.view(x.shape[0], R.N_LAYERS, R.LAYER_BLOCK_DIM)

    # ---- pass 1: C_l ----
    norms, fps, order = [], [], []
    for t in dev:
        for ri, S in enumerate(classes):
            rec = recs[(t["task_id"], ri, "C0")]
            assert rec["S"] == S
            for k in range(R.N_ROLES):
                res = enc.encode(t, k, S, rec)
                fp = P.fingerprint(res["cache"])
                assert fp == rec["fingerprints"][k], f"dev C0 release {t['task_id']} r{ri} I{k+1} does not reproduce history"
                norms.append(layer_blocks(res["cache"]).norm(dim=2).cpu().numpy())
                fps.append(fp); order.append([t["task_id"], ri, k + 1])
                del res
        torch.cuda.empty_cache()
    allnorms = np.concatenate(norms, axis=0)                         # [N_positions, 64] float32
    C_l = np.median(allnorms.astype(np.float64), axis=0)
    assert np.isfinite(C_l).all() and (C_l > 0).all(), "STOP: invalid C_l"

    # ---- pass 2: adjacent-pair clipped differences ----
    Cl_t = torch.tensor(C_l, dtype=torch.float32, device=device).view(1, R.N_LAYERS, 1)
    maxd = np.zeros((len(dev), R.N_ROLES, len(PAIRS), R.N_LAYERS), dtype=np.float32)
    argpos = np.zeros_like(maxd, dtype=np.int64)
    in_span = np.zeros_like(maxd, dtype=bool)
    n_pos_pairs = 0
    for ti, t in enumerate(dev):
        for k in range(R.N_ROLES):
            blocks, spans, ids = [], [], []
            for ri, S in enumerate(classes):
                rec = recs[(t["task_id"], ri, "C0")]
                res = enc.encode(t, k, S, rec)
                assert P.fingerprint(res["cache"]) == rec["fingerprints"][k]
                z = layer_blocks(res["cache"])
                zc = z * torch.clamp(Cl_t / z.norm(dim=2, keepdim=True).clamp_min(1e-12), max=1.0)
                blocks.append(zc); spans.append(set(res["span"])); ids.append(res["canonical_ids"])
                del res
            for ri in (1, 2):                                       # frozen adjacency: equal length, differ only at S
                Rd.assert_canonical_adjacent(tok, ids[0], ids[ri], classes[0], classes[ri])
            assert len({len(i) for i in ids}) == 1, "STOP: adjacent renderings not aligned"
            for pi, (a, b) in enumerate(PAIRS):
                d = (blocks[a] - blocks[b]).norm(dim=2)              # [seq, 64]
                m, am = d.max(dim=0)
                maxd[ti, k, pi] = m.cpu().numpy(); argpos[ti, k, pi] = am.cpu().numpy()
                in_span[ti, k, pi] = [int(p) in (spans[a] | spans[b]) for p in am.cpu().tolist()]
                n_pos_pairs += d.shape[0]
            del blocks
        torch.cuda.empty_cache()
    D_l = maxd.reshape(-1, R.N_LAYERS).max(axis=0).astype(np.float64)
    assert np.isfinite(D_l).all() and (D_l > 0).all(), "STOP: invalid DeltaHat_l"
    r_l = D_l / (2 * C_l)
    import protections_r2 as P2
    dims = [R.LAYER_BLOCK_DIM] * R.N_LAYERS
    w = P2.energy_normalise(D_l.tolist(), dims)
    assert all(np.isfinite(w)) and min(w) > 0, "STOP: invalid w_l"
    en = P2.energy_check(w, dims)
    assert en["relative_error"] < R.ENERGY_TOL, f"STOP: energy match fails {en}"
    flat_idx = maxd.reshape(-1, R.N_LAYERS).argmax(axis=0)
    loc = np.array(np.unravel_index(flat_idx, maxd.shape[:3])).T          # [64, 3] (task_i, role, pair)
    return {"C_l": C_l, "D_l": D_l, "r_l": r_l, "w": np.asarray(w), "allnorms": allnorms, "maxd": maxd, "argpos": argpos,
            "in_span": in_span, "loc": loc, "fps": fps, "order": order, "dev_tasks": [t["task_id"] for t in dev],
            "n_pos_pairs": n_pos_pairs, "energy": en, "evidence": ev_info, "classes": classes}


def summary(v):
    v = np.asarray(v, dtype=np.float64)
    return {"min": float(v.min()), "max": float(v.max()), "median": float(np.median(v)), "mean": float(v.mean()),
            "rms": float(np.sqrt((v ** 2).mean()))}


def write(res: dict) -> None:
    prof_path = OUT / "R2_LAYER_SENSITIVITY_PROFILE.json"
    assert not prof_path.exists(), "profile exists; recalibration is not permitted"
    R.RAW_R2.mkdir(parents=True, exist_ok=True)
    npz = R.RAW_R2 / "calibration_intermediates.npz"
    assert not npz.exists()
    np.savez(npz, allnorms=res["allnorms"], maxd=res["maxd"], argpos=res["argpos"], in_span=res["in_span"],
             C_l=res["C_l"], D_l=res["D_l"])
    dev_tasks = res["dev_tasks"]
    layers = []
    for l in range(R.N_LAYERS):
        ti, k, pi = res["loc"][l]
        layers.append({"layer": l, "dim": R.LAYER_BLOCK_DIM, "C_l": float(res["C_l"][l]), "r_l": float(res["r_l"][l]),
                       "DeltaHat_l": float(res["D_l"][l]), "w_l": float(res["w"][l]), "sigma_l_over_sigma_C3": float(res["w"][l]),
                       "n_calibration_positions": int(res["allnorms"].shape[0]), "n_adjacent_position_comparisons": int(res["n_pos_pairs"]),
                       "argmax": {"task_id": dev_tasks[ti], "role": f"I{k + 1}", "pair": list(PAIRS[pi]),
                                  "position": int(res["argpos"][ti, k, pi, l]), "position_in_S_span": bool(res["in_span"][ti, k, pi, l])}})
    prof = {"r2": R.R2_NAME, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "status": "empirical development-only layer-sensitivity profile; DeltaHat_l is NOT a worst-case sensitivity bound; not DP",
            "definition": R.CALIBRATION_DEFINITION, "layer_dims": [R.LAYER_BLOCK_DIM] * R.N_LAYERS,
            "C_l": res["C_l"].tolist(), "r_l": res["r_l"].tolist(), "DeltaHat_l": res["D_l"].tolist(), "weights_w": res["w"].tolist(),
            "energy_check": res["energy"], "summary": {"C_l": summary(res["C_l"]), "r_l": summary(res["r_l"]),
                                                       "DeltaHat_l": summary(res["D_l"]), "w_l": summary(res["w"])},
            "fraction_of_layer_maxima_in_S_span": float(np.mean([x["argmax"]["position_in_S_span"] for x in layers])),
            "calibration_data": {"phase": "dev", "families": R.DEV_FAMILIES, "tasks": dev_tasks, "n_tasks": len(dev_tasks),
                                 "renderings": res["classes"], "roles": [f"I{k + 1}" for k in range(R.N_ROLES)],
                                 "n_releases": len(res["fps"]), "adjacent_pairs": [list(p) for p in PAIRS],
                                 "positions": "all positions of each release"},
            "calibration_inputs": {"dev_c0_records_sha256": R.HIST["DEV_C0"][1],
                                   "release_fingerprints_sha256": hashlib.sha256(json.dumps([res["order"], res["fps"]]).encode()).hexdigest(),
                                   "dev_evidence": res["evidence"], "intermediates_npz_sha256": hashlib.sha256(npz.read_bytes()).hexdigest()},
            "layers": layers}
    prof_path.write_text(json.dumps(prof, indent=1))
    print("wrote", prof_path)


def verify_recompute(res: dict) -> None:
    prof = json.loads((OUT / "R2_LAYER_SENSITIVITY_PROFILE.json").read_text())
    z = np.load(R.RAW_R2 / "calibration_intermediates.npz")
    checks = {"allnorms": bool(np.array_equal(z["allnorms"], res["allnorms"])), "maxd": bool(np.array_equal(z["maxd"], res["maxd"])),
              "C_l": prof["C_l"] == res["C_l"].tolist(), "r_l": prof["r_l"] == res["r_l"].tolist(),
              "DeltaHat_l": prof["DeltaHat_l"] == res["D_l"].tolist(), "weights_w": prof["weights_w"] == res["w"].tolist()}
    out = OUT / "R2_PROFILE_RECOMPUTATION.json"
    assert not out.exists()
    out.write_text(json.dumps({"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "exact_match": checks,
                               "all_exact": all(checks.values())}, indent=1))
    assert all(checks.values()), f"STOP: profile not reproducible {checks}"
    print("recomputation exact:", checks)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cuda:2"); ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    assert a.device in C.ALLOWED_DEVICES
    res = compute(a.device)
    verify_recompute(res) if a.verify else write(res)
