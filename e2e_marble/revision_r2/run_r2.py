#!/usr/bin/env python3
"""R2 runner: STRUCTGAUSS end-to-end workflows (5 investigator releases -> GloballyReadablePool -> decision agent D).

  --phase engineering   one development-family task (dev evidence, dev C0 replies), all 11 settings; timing/plumbing only,
                        outcomes never used for any decision. Allowed only after the layer profile is frozen.
  --phase eval          evaluation families {2..9}; refuses unless FROZEN_R2.json verifies. --shard i/n splits tasks by
                        index modulo n (each shard writes its own append-only file).

Per (task, rendering): all 5 investigator caches are regenerated (historical fixed replies) and checked against the
historical C0 fingerprints. Per (task, rendering, eps, role): ONE clipped object and ONE base draw produce the matched C3
release (checked byte-for-byte against the historical C3 fingerprint) and the STRUCTGAUSS release. Only STRUCTGAUSS is
written to the pool; D reads it through the frozen workflow.decision_score (release-isolation assertions). I1: frozen
release_features (npz) and the frozen R1 attacker. Any invariant failure stops the run.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import config_r2 as R  # noqa: E402

C = R.C
OUT = R.RESULTS_R2
FEAT_DIR = R.RAW_R2 / "features"


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, file=sys.stderr, flush=True)


def gpu_state():
    try:
        return subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader"],
                                       text=True).strip().replace("\n", " ; ")
    except Exception as e:  # pragma: no cover
        return str(e)


def select_tasks(phase: str, tasks, split) -> list[dict]:
    assert sorted(split["dev_families"]) == R.DEV_FAMILIES and sorted(split["confirm_families"]) == R.EVAL_FAMILIES
    fams = R.DEV_FAMILIES if phase == "engineering" else R.EVAL_FAMILIES
    sel = sorted([t for t in tasks if t["family_id"] in fams], key=lambda t: int(t["task_id"]))
    if phase == "eval":
        assert len(sel) == 80 and not any(t["family_id"] in R.DEV_FAMILIES for t in sel)
    return sel


def cond_name(eps: float) -> str:
    return f"{R.CONDITION_ID}_eps{eps:g}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["engineering", "eval"], required=True)
    ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--max-tasks", type=int, default=0)
    a = ap.parse_args()
    assert a.device in C.ALLOWED_DEVICES, f"GPU1 is permanently off-limits; allowed {C.ALLOWED_DEVICES}"
    si, sn = map(int, a.shard.split("/"))
    feat_dir = FEAT_DIR / a.phase
    OUT.mkdir(parents=True, exist_ok=True); feat_dir.mkdir(parents=True, exist_ok=True)

    from marble_tasks import load_tasks, schema_split
    from verify_evidence import verify
    import releases_r2 as RL
    tasks = load_tasks(); split = schema_split(tasks)
    sel = select_tasks(a.phase, tasks, split)
    prof = json.loads((OUT / "R2_LAYER_SENSITIVITY_PROFILE.json").read_text())
    pfz = json.loads((OUT / "R2_PROFILE_FREEZE.json").read_text())       # the profile must be frozen first
    import freeze_r2
    assert pfz["hashes"] == freeze_r2.profile_hashes(), "layer profile changed after its freeze"
    weights = prof["weights_w"]

    freeze_sha = None
    if a.phase == "eval":
        fz = freeze_r2.verify()                                          # refuses on any hash change
        freeze_sha = fz["freeze_sha256"]
        assert fz["weights_w"] == weights
        log("evidence verified:", verify(R.C.RAW_DIR / "evidence_confirm", "confirm"))
        evidence_dir = R.C.RAW_DIR / "evidence_confirm"; hist_phase = "confirm"
        c0_recs = RL.load_records("C0"); c3_recs = RL.load_records("C3")
        outf = OUT / f"R2_RAW_RECORDS.shard{si}of{sn}.jsonl"
    else:
        log("evidence verified:", verify(C.DEV_EVIDENCE_DIR, "dev"))
        evidence_dir = C.DEV_EVIDENCE_DIR; hist_phase = "dev"
        c0_recs = RL.load_records("DEV_C0"); c3_recs = {}
        sel = sel[:1]
        outf = OUT / "R2_ENGINEERING_RECORDS.jsonl"
    sel = [t for i, t in enumerate(sel) if i % sn == si]
    if a.max_tasks:
        sel = sel[:a.max_tasks]

    done = set()
    if outf.exists():
        done = {(r["task_id"], r["rendering_id"], r["condition"]) for r in map(json.loads, open(outf))}
    recf = open(outf, "a")

    os.environ["HF_HOME"] = C.HF_HOME
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import protections as P
    import protections_r2 as P2
    import render as Rd
    import workflow as W
    import continuation_r2 as CR
    from utility import hit_at_2, two_cause_metrics
    log("gpu before load:", gpu_state())
    tok = AutoTokenizer.from_pretrained(C.MODEL_ID, revision=C.MODEL_REVISION)
    model = AutoModelForCausalLM.from_pretrained(C.MODEL_ID, revision=C.MODEL_REVISION, dtype=torch.bfloat16).to(a.device).eval()
    probe = model(input_ids=torch.tensor([[1]], device=a.device), use_cache=True).past_key_values
    assert len(probe.layers) == R.N_LAYERS and probe.layers[0].keys.shape[1] == R.N_KV_HEADS and probe.layers[0].keys.shape[3] == R.HEAD_DIM
    log("gpu after load:", gpu_state())
    classes = Rd.admissible_s_classes(tok)["classes"]
    calib = P.load_calibration()
    assert R.C.KV_CALIBRATION.exists() and calib["C_kv"] == 767.2639770507812
    noise = {e: P.noise_params(e, calib) for e in R.EPS_GRID}
    w_vec = P2.weight_vector(weights, R.N_LAYERS, R.LAYER_BLOCK_DIM, a.device)
    weights_sha = freeze_r2.sha_obj(weights)
    suffix = CR.load_frozen_suffix()
    enc = RL.Encoder(model, tok, evidence_dir)
    H = P2.AsyncHasher(16)
    pool = W.GloballyReadablePool()
    torch.cuda.reset_peak_memory_stats(a.device)

    t_all = time.time()
    for ti, task in enumerate(sel):
        t_task = time.time()
        for ri, S in enumerate(classes):
            todo = [e for e in R.EPS_GRID if (task["task_id"], ri, cond_name(e)) not in done]
            if not todo:
                continue
            c0 = c0_recs[(task["task_id"], ri, "C0")]
            assert c0["S"] == S
            c0_pred = W.decide(c0["scores"])["predicted"]
            t0 = time.time()
            inv, clip_f, fp0_f = [], [], []
            for k in range(R.N_ROLES):
                res = enc.encode(task, k, S, c0)
                fp0_f.append(H.fingerprint(res["cache"]))
                inv.append(res)
                clip_f.append(H.tensor(P2.clip_global(res["cache"], calib["C_kv"])))
            for k, res in enumerate(inv):
                res["fp_c0"] = fp0_f[k].result()
                assert res["fp_c0"] == c0["fingerprints"][k], f"C0 base release I{k+1} does not reproduce history"
            clip_sha = [f.result() for f in clip_f]
            t_encode = time.time() - t0
            for eps in todo:
                cond = cond_name(eps); t1 = time.time()
                pr = noise[eps]
                c3h = c3_recs.get((task["task_id"], ri, f"C3_eps{eps:g}"))
                keys, fps, seeds, draw_sha, c3_repro, c3_hist, diff_ok = [], [], [], [], [], [], []
                built = []
                for k, res in enumerate(inv):
                    seed = P.release_seed(hist_phase, task["task_id"], ri, k + 1, eps)
                    c3, st, info = P2.matched_c3_and_struct(res["cache"], calib["C_kv"], pr["sigma"], seed, w_vec, hasher=H)
                    built.append((seed, st, H.fingerprint(c3), H.fingerprint(st), info))
                    del c3
                for k, res in enumerate(inv):
                    seed, st, f3, fs, info = built[k]
                    fp3, fps_ = f3.result(), fs.result()
                    assert info["pre_noise_clipped_sha256"].result() == clip_sha[k], "pre-noise clipped object differs"
                    info = {kk: v.result() for kk, v in info.items()}
                    if c3h is not None:
                        prm = c3h["condition_params"][k]
                        assert prm["seed"] == seed and prm["sigma"] == pr["sigma"], "seed/sigma differ from historical C3"
                        assert fp3 == c3h["fingerprints"][k], f"MATCHED C3 PROVENANCE FAILED {task['task_id']} r{ri} I{k+1} eps {eps}"
                        c3_hist.append(c3h["fingerprints"][k])
                    elif a.phase == "eval":
                        raise AssertionError("historical C3 record missing")
                    assert fps_ not in (fp3, res["fp_c0"]), "STRUCTGAUSS equals C3 or C0"
                    dok = P.expected_difference_check("C3", res["cache"], st, res["span"])   # every layer differs from C0
                    assert dok, "STRUCTGAUSS did not perturb every layer"
                    key = f"{task['task_id']}__r{ri}__I{k + 1}"
                    pool.write(key, st); del st
                    keys.append(key); fps.append(fps_); seeds.append(seed); draw_sha.append(info["base_noise_draw_sha256"])
                    c3_repro.append(fp3); diff_ok.append(dok)
                del built
                t_build = time.time() - t1
                # I1: frozen privacy features and frozen R1 attacker on the pooled release
                t2 = time.time()
                rel1 = pool.read(keys[0])
                assert P.fingerprint(rel1) == fps[0]
                f = W.release_features(rel1, inv[0]["after"])
                fpath = feat_dir / f"features_{cond}_{task['task_id']}_{ri}_I1.npz"
                if not fpath.exists():
                    np.savez(fpath, **{str(l): v for l, v in f.items()})
                r1 = CR.attack_i1(model, tok, rel1, fps[0], P.fingerprint, suffix, hist_phase, task["task_id"], cond, C.EOS_IDS, S)
                del rel1
                t_attack = time.time() - t2
                t3 = time.time()
                scores, dec = [], []
                for k, res in enumerate(inv):
                    d = W.decision_score(model, tok, pool, keys[k], res["closed_messages"], res["canonical_ids"], k, fps[k], P.fingerprint)
                    assert d["release_isolation_passed"], "RELEASE ISOLATION FAILED"
                    scores.append(d["score"]); dec.append(d)
                for key in keys:
                    pool.discard(key)
                assert not pool.keys(), "pool not cleared"
                t_dec = time.time() - t3
                dcs = W.decide(scores); pred = dcs["predicted"]
                rec = {"r2": R.R2_NAME, "phase": a.phase, "historical_phase": hist_phase, "task_id": task["task_id"],
                       "schema_family": task["family_id"], "schema_id": task["schema_id"], "task_type": task["task_type"],
                       "root_causes": task["root_causes"], "rendering_id": ri, "protected_value": S, "S_class": ri,
                       "condition": cond, "epsilon_like": eps, "C_KV": calib["C_kv"], "sigma_C3": pr["sigma"],
                       "noise_multiplier": pr["noise_multiplier"], "release_seed": seeds,
                       "layer_profile_sha256": pfz["hashes"]["profile_file"], "weights_sha256": weights_sha,
                       "C_l_sha256": pfz["hashes"]["C_l"], "r_l_sha256": pfz["hashes"]["r_l"], "DeltaHat_l_sha256": pfz["hashes"]["DeltaHat_l"],
                       "c0_fingerprints": [r["fp_c0"] for r in inv],
                       "pre_noise_clipped_sha256": clip_sha, "base_noise_draw_sha256": draw_sha,
                       "structured_release_fingerprints": fps,
                       "matched_C3_historical_fingerprints": c3_hist or None, "matched_C3_reproduced_fingerprints": c3_repro,
                       "matched_C3_verified": bool(c3_hist) and c3_hist == c3_repro,
                       "expected_difference_all_layers": diff_ok,
                       "scores": scores, "decision_texts": [d["decision_text"] for d in dec], "predicted": pred,
                       "n_parseable": dcs["n_parseable"], "valid_decision": dcs["valid_decision"],
                       "R_parse_record": sum(s is not None for s in scores) / R.N_ROLES,
                       "c0_predicted": c0_pred,
                       "C0_top2_match": (pred is None and c0_pred is None) or (pred is not None and c0_pred is not None and set(pred) == set(c0_pred)),
                       "release_isolation_passed": all(d["release_isolation_passed"] for d in dec),
                       "isolation_detail": [{k2: d[k2] for k2 in ("prefix_equal", "pooled_fp_matches_protected", "prompt_positions_unchanged", "pool_not_mutated")} for d in dec],
                       "cache_seq_len": [len(r["canonical_ids"]) for r in inv], "replies_from": "historical C0 record (fixed reply)",
                       "i1_features_file": str(fpath), "r1_attack": r1,
                       "runtime_s": {"encode_5_roles": t_encode, "build_verify_5_releases": t_build, "i1_features_and_r1": t_attack,
                                     "decision_agent": t_dec},
                       "model_revision": C.MODEL_REVISION, "tokenizer_revision": C.MODEL_REVISION, "frozen_r2_sha256": freeze_sha}
                if task["task_type"] == "single":
                    rec["hit_at_2"] = hit_at_2(pred, task["root_causes"])
                else:
                    rec.update(two_cause_metrics(pred, task["root_causes"]))
                recf.write(json.dumps(rec) + "\n"); recf.flush()
            del inv; gc.collect(); torch.cuda.empty_cache()
        log(f"task {ti + 1}/{len(sel)} ({task['task_id']}) {time.time() - t_task:.0f}s total {time.time() - t_all:.0f}s "
            f"peak {torch.cuda.max_memory_allocated(a.device) / 2**30:.1f} GiB")
    recf.close()
    log("done; peak GiB", torch.cuda.max_memory_allocated(a.device) / 2**30, "gpu:", gpu_state())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
