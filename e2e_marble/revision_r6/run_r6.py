#!/usr/bin/env python3
"""R6 runner (cuda:2 only). Refuses unless FROZEN_R6.json verifies. For every evaluation task x rendering: regenerate the
5 investigator C0 caches (historical fixed replies) and the matched C2(eps16) releases, verify both against history, build
D32/D40/D48/D56/D64 by restoration (r6_core.restore), enforce every definition/endpoint invariant, then for each depth run
the frozen decision path (5 roles) and, on I1, the frozen probe features and the frozen R1 continuation attacker.
Append-only, resume-safe per depth file. Any core invariant failure raises (the run stops)."""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import config_r6 as R  # noqa: E402

C = R.C


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, file=sys.stderr, flush=True)


def main() -> int:
    import freeze_r6
    fz = freeze_r6.verify()
    freeze_sha = fz["freeze_sha256"]
    os.environ["HF_HOME"] = C.HF_HOME
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import protections as P
    import protections_r2 as P2
    import render as Rd
    import workflow as W
    import continuation_r2 as CR
    import r6_core as RC
    from marble_tasks import load_tasks, schema_split
    from releases_r2 import Encoder, load_records
    from utility import hit_at_2, two_cause_metrics
    from verify_evidence import verify
    assert torch.cuda.is_available()
    tasks = load_tasks(); split = schema_split(tasks)
    ev = sorted([t for t in tasks if t["family_id"] in split["confirm_families"]], key=lambda t: int(t["task_id"]))
    assert len(ev) == 80
    log("evidence verified:", verify(C.RAW_DIR / "evidence_confirm", "confirm"))
    c0r = load_records("C0")
    c2r = {(r["task_id"], r["rendering"]): r for r in map(json.loads, open(R.HIST_C2[0])) if r["condition"] == "C2_eps16"}
    assert P2.hashlib.sha256(R.HIST_C2[0].read_bytes()).hexdigest() == R.HIST_C2[1] and len(c2r) == 240
    r1h = {(r["task_id"], r["rendering_id"], r["condition"]): r for r in map(json.loads, open(R.HIST_R1)) if r["condition"] in ("C0", "C2_eps16")}
    (R.OUT / "records").mkdir(parents=True, exist_ok=True); (R.OUT / "continuation").mkdir(parents=True, exist_ok=True)
    feat_dir = R.RAW_R6 / "features"; feat_dir.mkdir(parents=True, exist_ok=True)
    files = {c: (R.OUT / "records" / f"r6_{c.lower()}.jsonl", R.OUT / "continuation" / f"r6_cont_{c.lower()}.jsonl") for c in R.CONDS}
    done = {c: ({(r["task_id"], r["rendering_id"]) for r in map(json.loads, open(f[0]))} if f[0].exists() else set()) for c, f in files.items()}
    handles = {c: (open(f[0], "a"), open(f[1], "a")) for c, f in files.items()}

    tok = AutoTokenizer.from_pretrained(C.MODEL_ID, revision=C.MODEL_REVISION)
    model = AutoModelForCausalLM.from_pretrained(C.MODEL_ID, revision=C.MODEL_REVISION, dtype=torch.bfloat16).to(R.DEVICE).eval()
    assert str(model.device) == R.DEVICE
    classes = Rd.admissible_s_classes(tok)["classes"]
    calib = P.load_calibration(); sigma = P.noise_params(R.EPS, calib)["sigma"]
    assert calib["C_kv"] == R.C_KV_EXPECTED and sigma == R.SIGMA_EXPECTED
    suffix = CR.load_frozen_suffix()
    H = P2.AsyncHasher(16)
    enc = Encoder(model, tok, C.RAW_DIR / "evidence_confirm")
    pool = W.GloballyReadablePool()
    torch.cuda.reset_peak_memory_stats(R.DEVICE)
    t_all = time.time()
    for ti, task in enumerate(ev):
        t_task = time.time()
        for ri, S in enumerate(classes):
            todo = [c for c in R.CONDS if (task["task_id"], ri) not in done[c]]
            if not todo:
                continue
            c0rec = c0r[(task["task_id"], ri, "C0")]; c2rec = c2r[(task["task_id"], ri)]
            assert c0rec["S"] == S == c2rec["S"]
            c0_pred = W.decide(c0rec["scores"])["predicted"]
            inv, c0c, c2c, seeds = [], [], [], []
            for k in range(5):
                e_ = enc.encode(task, k, S, c0rec)
                seed = P.release_seed("confirm", task["task_id"], ri, k + 1, R.EPS)
                assert seed == c2rec["condition_params"][k]["seed"] and sigma == c2rec["condition_params"][k]["sigma"], "seed/sigma replay failed"
                c2 = P.apply_c2_from_c3(e_["cache"], P.apply_c3(e_["cache"], calib["C_kv"], sigma, seed))
                f0, f2 = H.fingerprint(e_["cache"]), H.fingerprint(c2)
                assert f0.result() == c0rec["fingerprints"][k], "C0 regeneration failed"
                assert f2.result() == c2rec["fingerprints"][k], "C2(eps16) regeneration failed"
                inv.append(e_); c0c.append(e_["cache"]); c2c.append(c2); seeds.append(seed)
            for cond in todo:
                kdepth = int(cond[1:]); t1 = time.time()
                keys, fps, defok = [], [], []
                for k in range(5):
                    d = RC.restore(c0c[k], c2c[k], kdepth)
                    ok = RC.check_definition(d, c0c[k], c2c[k], kdepth)
                    assert ok, f"DEPTH DEFINITION FAILED {cond} {task['task_id']} r{ri} I{k + 1}"
                    assert d.get_seq_length() == len(inv[k]["canonical_ids"])
                    fp = H.fingerprint(d).result()
                    if kdepth == 32:
                        assert fp == c2rec["fingerprints"][k], "D32 != historical C2(eps16)"
                    if kdepth == 64:
                        assert fp == c0rec["fingerprints"][k], "D64 != historical C0"
                    key = f"{task['task_id']}__r{ri}__I{k + 1}"
                    pool.write(key, d); del d
                    keys.append(key); fps.append(fp); defok.append(ok)
                t_build = time.time() - t1
                # I1: frozen probe features + invariants against the historical C0 / C2(eps16) feature files
                t2 = time.time()
                rel1 = pool.read(keys[0]); assert P.fingerprint(rel1) == fps[0]
                f = W.release_features(rel1, inv[0]["after"])
                np.savez(feat_dir / f"features_{cond}_{task['task_id']}_{ri}_I1.npz", **{str(l): v for l, v in f.items()})
                with np.load(C.RAW_DIR / "confirm" / f"features_C0_{task['task_id']}_{ri}_I1.npz") as z0, \
                     np.load(C.RAW_DIR / "postgate_c2" / f"features_C2_eps16_{task['task_id']}_{ri}_I1.npz") as z2:
                    feat_inv = {str(l): ("C0" if np.array_equal(f[l], z0[str(l)]) else "C2" if np.array_equal(f[l], z2[str(l)]) else "NEITHER")
                                for l in C.PRIMARY_LAYERS}
                expected = {str(l): ("C0" if l < kdepth else "C2") for l in C.PRIMARY_LAYERS}
                assert feat_inv == expected, f"feature invariant failed {cond}: {feat_inv}"
                r1 = CR.attack_i1(model, tok, rel1, fps[0], P.fingerprint, suffix, "confirm", task["task_id"], cond, C.EOS_IDS, S)
                del rel1
                hist_r1 = r1h.get((task["task_id"], ri, "C2_eps16" if kdepth == 32 else "C0")) if kdepth in (32, 64) else None
                r1_replay = None if hist_r1 is None else all(r1["per_candidate_mean_loglik"][s] == hist_r1["per_candidate_mean_loglik"][s]
                                                             for s in r1["per_candidate_mean_loglik"])
                t_attack = time.time() - t2
                t3 = time.time(); scores, dec = [], []
                for k, e_ in enumerate(inv):
                    dd = W.decision_score(model, tok, pool, keys[k], e_["closed_messages"], e_["canonical_ids"], k, fps[k], P.fingerprint)
                    assert dd["release_isolation_passed"], "RELEASE ISOLATION FAILED"
                    scores.append(dd["score"]); dec.append(dd)
                for key in keys:
                    pool.discard(key)
                assert not pool.keys()
                t_dec = time.time() - t3
                hist = c2rec if kdepth == 32 else c0rec if kdepth == 64 else None
                dec_replay = None if hist is None else ([x["decision_text"] for x in dec] == hist["decision_texts"] and scores == hist["scores"])
                dcs = W.decide(scores); pred = dcs["predicted"]
                rec = {"r6": R.R6_NAME, "condition": cond, "depth_k": kdepth, "task_id": task["task_id"], "family_id": task["family_id"],
                       "schema_family": task["family_id"], "schema_id": task["schema_id"], "task_type": task["task_type"],
                       "root_causes": task["root_causes"], "rendering_id": ri, "S": S, "S_class": ri, "epsilon_like": R.EPS,
                       "sigma": sigma, "C_KV": calib["C_kv"], "release_seeds": seeds,
                       "c0_fingerprints": c0rec["fingerprints"], "c2_fingerprints": c2rec["fingerprints"], "release_fingerprints": fps,
                       "definition_ok": defok, "i1_feature_source_by_layer": feat_inv,
                       "scores": scores, "decision_texts": [x["decision_text"] for x in dec], "predicted": pred,
                       "n_parseable": dcs["n_parseable"], "valid_decision": dcs["valid_decision"], "c0_predicted": c0_pred,
                       "C0_top2_match": (pred is None and c0_pred is None) or (pred is not None and c0_pred is not None and set(pred) == set(c0_pred)),
                       "release_isolation_passed": all(x["release_isolation_passed"] for x in dec),
                       "endpoint_decision_replay_equal": dec_replay, "cache_seq_len": [len(e_["canonical_ids"]) for e_ in inv],
                       "runtime_s": {"build": t_build, "i1_features_r1": t_attack, "decisions": t_dec},
                       "device": R.DEVICE, "model_revision": C.MODEL_REVISION, "frozen_r6_sha256": freeze_sha,
                       "executed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
                if task["task_type"] == "single":
                    rec["hit_at_2"] = hit_at_2(pred, task["root_causes"])
                else:
                    rec.update(two_cause_metrics(pred, task["root_causes"]))
                crec = {"r6": R.R6_NAME, "condition": cond, "task_id": task["task_id"], "schema_family": task["family_id"],
                        "rendering_id": ri, "release_fingerprint": fps[0], "endpoint_r1_replay_equal": r1_replay,
                        "frozen_r6_sha256": freeze_sha, **r1}
                handles[cond][0].write(json.dumps(rec) + "\n"); handles[cond][0].flush()
                handles[cond][1].write(json.dumps(crec) + "\n"); handles[cond][1].flush()
            del inv, c0c, c2c; gc.collect(); torch.cuda.empty_cache()
        log(f"task {ti + 1}/80 ({task['task_id']}) {time.time() - t_task:.0f}s total {time.time() - t_all:.0f}s "
            f"peak {torch.cuda.max_memory_allocated(R.DEVICE) / 2**30:.1f} GiB")
    for a, b in handles.values():
        a.close(); b.close()
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
