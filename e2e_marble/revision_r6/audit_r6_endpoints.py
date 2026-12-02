#!/usr/bin/env python3
"""R6 Phase-2 audit (NOT an R6 evaluation). Regenerates the historical endpoints and checks layer-substitution
feasibility. Writes results/revision_r6_depth/audit/R6_ENDPOINT_AUDIT.json.

Evaluation families (endpoints only; no intermediate depth is constructed or evaluated there):
  E1  every role of every task x rendering: C0 cache == historical C0 fingerprint;
      C3(eps16) == historical C3 fingerprint; C2(eps16) = apply_c2_from_c3 == historical C2 fingerprint (= D32);
      D32 built by R6-style layer substitution (layers 0-31 from C0, 32-63 from C2) == historical C2 bytes;
      D64 built by substitution == C0 bytes.
  E2  I1 probe features regenerated from the D32 and D64 releases == saved historical npz arrays (byte-equal).
  E3  replay subset (first 2 evaluation tasks x 3 renderings): decision texts/scores of D on the C2 and C0 releases ==
      historical records; frozen R1 continuation scores on the I1 C2/C0 releases == historical R1 records.
Development family only (task 1, rendering 0, all roles): D40/D48/D56 constructed; per-layer byte identity with C0 / C2,
no second clip/noise, identical sequence length/dtype/device, attacked lower layers 7/16/26 identical across depths.
No decision, attack or utility output is computed for any intermediate depth.
"""
from __future__ import annotations

import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
E2E = HERE.parent
for p in (E2E, E2E / "evidence", E2E / "revision_r1", E2E / "revision_r2"):
    sys.path.insert(0, str(p))
import config as C  # noqa: E402

OUT = C.PAPER2_ROOT / "results" / "revision_r6_depth" / "audit"
EPS = 16.0
DEPTHS = [32, 40, 48, 56, 64]
RAW = C.RAW_DIR


def substitute(c0, c2, k):
    """R6 D_k: layers < k from C0, layers >= k from C2 -- pure tensor copies, no recomputation."""
    d = copy.deepcopy(c2)
    for li in range(k):
        d.layers[li].keys.copy_(c0.layers[li].keys); d.layers[li].values.copy_(c0.layers[li].values)
    return d


def main():
    out_path = OUT / "R6_ENDPOINT_AUDIT.json"
    assert not out_path.exists()
    OUT.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = C.HF_HOME
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import protections as P
    import protections_r2 as P2
    import render as Rd
    import workflow as W
    import attack_continuation as A
    import config_r1 as R1
    from marble_tasks import load_tasks, schema_split
    from releases_r2 import Encoder, load_records
    tasks = {t["task_id"]: t for t in load_tasks()}; split = schema_split(list(tasks.values()))
    ev = sorted([t for t in tasks.values() if t["family_id"] in split["confirm_families"]], key=lambda t: int(t["task_id"]))
    dv = sorted([t for t in tasks.values() if t["family_id"] in split["dev_families"]], key=lambda t: int(t["task_id"]))
    c0r = load_records("C0"); c3r = load_records("C3")
    c2path = RAW / "postgate_c2" / "records_c2.jsonl"
    assert P2.hashlib.sha256(c2path.read_bytes()).hexdigest() == "025ef2a3a1d07ddd6c8f394ebf4669ca3703881894dbb01ca413fe24d7bededd"
    c2r = {(r["task_id"], r["rendering"]): r for r in map(json.loads, open(c2path)) if r["condition"] == "C2_eps16"}
    assert len(c2r) == 240
    r1 = {(r["task_id"], r["rendering_id"], r["condition"]): r for r in
          map(json.loads, open(C.RESULTS / "revision_r1_strong_attacker" / "R1_RAW_RECORDS.jsonl")) if r["condition"] in ("C0", "C2_eps16")}
    fz1 = json.loads((C.RESULTS / "revision_r1_strong_attacker" / "FROZEN_R1.json").read_text())["selected_suffix"]

    dev = "cuda:2"
    tok = AutoTokenizer.from_pretrained(C.MODEL_ID, revision=C.MODEL_REVISION)
    model = AutoModelForCausalLM.from_pretrained(C.MODEL_ID, revision=C.MODEL_REVISION, dtype=torch.bfloat16).to(dev).eval()
    classes = Rd.admissible_s_classes(tok)["classes"]
    calib = P.load_calibration(); sigma = P.noise_params(EPS, calib)["sigma"]
    H = P2.AsyncHasher(16)
    enc = Encoder(model, tok, RAW / "evidence_confirm")
    res = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "eps": EPS, "sigma": sigma, "C_kv": calib["C_kv"]}
    cnt = {k: 0 for k in ("c0_fp", "c3_fp", "c2_fp", "d32_eq_c2_bytes", "d64_eq_c0_bytes", "seed_matches", "sigma_matches", "n_releases")}
    feat = {"d32_I1_equal": 0, "d64_I1_equal": 0, "n": 0}
    replay = {"decision_c2_equal": 0, "decision_c0_equal": 0, "n_decisions": 0, "r1_c2_equal": 0, "r1_c0_equal": 0, "n_r1": 0}
    fails = []
    t0 = time.time()
    for ti, t in enumerate(ev):
        for ri, S in enumerate(classes):
            c0rec = c0r[(t["task_id"], ri, "C0")]; c3rec = c3r[(t["task_id"], ri, "C3_eps16")]; c2rec = c2r[(t["task_id"], ri)]
            rels = []
            for k in range(5):
                e_ = enc.encode(t, k, S, c0rec)
                seed = P.release_seed("confirm", t["task_id"], ri, k + 1, EPS)
                cnt["seed_matches"] += seed == c2rec["condition_params"][k]["seed"] == c3rec["condition_params"][k]["seed"]
                cnt["sigma_matches"] += sigma == c2rec["condition_params"][k]["sigma"]
                c3 = P.apply_c3(e_["cache"], calib["C_kv"], sigma, seed)
                c2 = P.apply_c2_from_c3(e_["cache"], c3)
                d32 = substitute(e_["cache"], c2, 32); d64 = substitute(e_["cache"], c2, 64)
                f = [H.fingerprint(x) for x in (e_["cache"], c3, c2, d32, d64)]
                f0, f3, f2, f32, f64 = [x.result() for x in f]
                ok = {"c0_fp": f0 == c0rec["fingerprints"][k], "c3_fp": f3 == c3rec["fingerprints"][k], "c2_fp": f2 == c2rec["fingerprints"][k],
                      "d32_eq_c2_bytes": f32 == c2rec["fingerprints"][k], "d64_eq_c0_bytes": f64 == c0rec["fingerprints"][k]}
                for kk, v in ok.items():
                    cnt[kk] += v
                if not all(ok.values()):
                    fails.append([t["task_id"], ri, k + 1, ok])
                cnt["n_releases"] += 1
                if k == 0:
                    for name, rel, cond, key in (("d32", d32, "C2_eps16", "d32_I1_equal"), ("d64", d64, "C0", "d64_I1_equal")):
                        fe = W.release_features(rel, e_["after"])
                        src = RAW / ("postgate_c2" if cond != "C0" else "confirm") / f"features_{cond}_{t['task_id']}_{ri}_I1.npz"
                        with np.load(src) as z:
                            feat[key] += all(np.array_equal(z[str(l)], fe[l]) for l in C.PRIMARY_LAYERS)
                    feat["n"] += 1
                rels.append((e_, d32, d64, f32, f64))
                del c3, c2
            if ti < 2:                                            # replay subset on the historical endpoints
                pool = W.GloballyReadablePool()
                for cond, idx, rec in (("C2", 1, c2rec), ("C0", 2, c0rec)):
                    for k, tup in enumerate(rels):
                        e_ = tup[0]; rel = tup[idx]; fp = tup[idx + 2]
                        pool.write("k", rel)
                        d = W.decision_score(model, tok, pool, "k", e_["closed_messages"], e_["canonical_ids"], k, fp, P.fingerprint)
                        pool.discard("k")
                        same = d["decision_text"] == rec["decision_texts"][k] and d["score"] == rec["scores"][k]
                        replay["decision_c2_equal" if cond == "C2" else "decision_c0_equal"] += same
                    rk = (t["task_id"], ri, "C2_eps16" if cond == "C2" else "C0")
                replay["n_decisions"] += 5
                for cond, idx in (("C2_eps16", 1), ("C0", 2)):
                    e_ = rels[0][0]; rel = rels[0][idx]; fp = rels[0][idx + 2]
                    hist = r1[(t["task_id"], ri, cond)]
                    order = A.iteration_order(R1.CANDIDATES, A.label_free_key("confirm", t["task_id"], cond, "r1-order"))
                    sc = A.score_release(model, rel, fp, P.fingerprint, fz1["suffix_ids"], fz1["candidate_ids"], order)
                    same = all(sc[s]["mean_loglik"] == hist["per_candidate_mean_loglik"][s] for s in R1.CANDIDATES)
                    replay["r1_c2_equal" if cond != "C0" else "r1_c0_equal"] += same
                replay["n_r1"] += 1
            del rels
        torch.cuda.empty_cache()
        print(f"[{time.strftime('%H:%M:%S')}] eval task {ti + 1}/80 {time.time() - t0:.0f}s fails={len(fails)}", file=sys.stderr, flush=True)
    res["evaluation_endpoints"] = {"counts": cnt, "failures": fails[:20], "n_failures": len(fails)}
    res["i1_feature_byte_equality"] = feat
    res["replay_subset"] = {**replay, "tasks": [t["task_id"] for t in ev[:2]]}

    # ---- development-only substitution feasibility ----
    encd = Encoder(model, tok, C.DEV_EVIDENCE_DIR)
    d0 = load_records("DEV_C0"); t = dv[0]; rec = d0[(t["task_id"], 0, "C0")]
    sub = []
    for k in range(5):
        e_ = encd.encode(t, k, classes[0], rec)
        assert P.fingerprint(e_["cache"]) == rec["fingerprints"][k]
        seed = P.release_seed("dev", t["task_id"], 0, k + 1, EPS)
        c2 = P.apply_c2_from_c3(e_["cache"], P.apply_c3(e_["cache"], calib["C_kv"], sigma, seed))
        rows = {}
        for D in DEPTHS:
            r = substitute(e_["cache"], c2, D)
            lay_ok = all(torch.equal(r.layers[l].keys, (e_["cache"] if l < D else c2).layers[l].keys) and
                         torch.equal(r.layers[l].values, (e_["cache"] if l < D else c2).layers[l].values) for l in range(64))
            low_attacked_same = all(torch.equal(r.layers[l].keys, e_["cache"].layers[l].keys) for l in (7, 16, 26))
            rows[f"D{D}"] = {"layers_match_definition": lay_ok, "attacked_layers_7_16_26_equal_C0": low_attacked_same,
                             "attacked_upper_layers_equal_C0": [l for l in (35, 44, 54, 63) if torch.equal(r.layers[l].keys, e_["cache"].layers[l].keys)],
                             "seq_len": r.get_seq_length(), "dtype": str(r.layers[0].keys.dtype), "devices": sorted({str(x.keys.device) for x in r.layers}),
                             "fingerprint": P.fingerprint(r)}
        fps = [v["fingerprint"] for v in rows.values()]
        sub.append({"role": f"I{k + 1}", "all_depths_distinct": len(set(fps)) == 5, "c2_upper_differs_from_c0_all_layers":
                    all(not torch.equal(c2.layers[l].keys, e_["cache"].layers[l].keys) for l in range(32, 64)), "depths": rows})
    res["development_substitution"] = {"task": t["task_id"], "rendering": 0, "roles": sub}
    res["all_endpoint_checks_passed"] = (len(fails) == 0 and all(v == cnt["n_releases"] for kk, v in cnt.items() if kk != "n_releases")
                                         and feat["d32_I1_equal"] == feat["d64_I1_equal"] == feat["n"])
    out_path.write_text(json.dumps(res, indent=1))
    print(json.dumps({"counts": cnt, "feat": feat, "replay": replay, "n_fail": len(fails)}), flush=True)


if __name__ == "__main__":
    main()
