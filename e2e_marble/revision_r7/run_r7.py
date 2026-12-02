#!/usr/bin/env python3
"""R7 runner: SMALLNOISE end-to-end workflows (5 investigator releases -> GloballyReadablePool -> decision agent D).

  --phase engineering  PRE-DECLARATION plumbing run (config_r7.ENGINEERING): the first development task, every declared
                       setting x replicate, attacks on. Refuses once PRE_R7_DECLARATION.json exists. Stops on any invariant
                       failure, peak GPU memory > ENGINEERING_MAX_PEAK_GIB or a nonfinite released coordinate; the
                       median-runtime stop is applied by engineering_r7.py. Outcomes are never summarised or used.
  --phase dev          the 20 development tasks; utility + numerical diagnostics + I1 features; NO attacker. Grid = the
                       declared development grid, plus the refinement points once R7_GRID_REFINEMENT.json exists (run again
                       after refine_grid_r7.py, i.e. R7_SELECTED_GRID.json; completed workflows are skipped). Requires
                       PRE_R7_DECLARATION.json.
  --phase eval         the 80 evaluation tasks; refuses unless FROZEN_R7.json verifies; grid from the freeze; attacks on.
                       --shard i/n splits tasks by index modulo n (each shard writes its own append-only file).

Harness reused unchanged from the frozen R2 experiment: releases_r2.Encoder (render.investigator_messages + the historical
fixed reply + workflow.encode_investigator_reply), releases_r2.load_records (hash-checked historical records),
continuation_r2.attack_i1 (frozen R1 attacker + frozen suffix), protections_r2.AsyncHasher (== protections.fingerprint).
Decision agent: workflow.decision_score / workflow.decide (frozen). I1 features: workflow.release_features (frozen).

Run-time provenance checks (any failure stops the run):
  every regenerated C0 release == historical C0 fingerprint (dev: DEV_C0; eval: C0);
  eval: rho = 0 release == historical CLIPONLY fingerprint, role by role;
  eval: replicate-0 endpoint release == historical C3_eps8192 fingerprint, and its seed == the historical seed.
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
import config_r7 as R  # noqa: E402

C = R.C
sys.path.insert(0, str(R.E2E_DIR / "revision_r2"))       # frozen R2 harness (imported, never modified)
OUT = R.RESULTS_R7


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
    fams = R.EVAL_FAMILIES if phase == "eval" else R.DEV_FAMILIES
    sel = sorted([t for t in tasks if t["family_id"] in fams], key=lambda t: int(t["task_id"]))
    if phase == "eval":
        assert len(sel) == 80 and not any(t["family_id"] in R.DEV_FAMILIES for t in sel)
    else:
        assert len(sel) == 20 and all(t["family_id"] in R.DEV_FAMILIES for t in sel)
    return sel[:1] if phase == "engineering" else sel


def phase_grid(phase: str) -> list[float]:
    """Nonzero rho grid (endpoint excluded) for this phase."""
    if phase == "eval":
        import freeze_r7
        return freeze_r7.verify()["final_rho_grid"]
    decl = OUT / "PRE_R7_DECLARATION.json"
    if phase == "engineering":
        assert not decl.exists(), "engineering is a PRE-declaration plumbing run"
        return list(R.RHO_DEV_GRID)
    assert decl.exists(), "declare first (freeze_r7.py --declare)"
    ref, sel = OUT / "R7_GRID_REFINEMENT.json", OUT / "R7_SELECTED_GRID.json"
    if sel.exists():
        import hashlib
        import refine_grid_r7 as RG
        rec = json.loads(ref.read_text()); RG.check_record(rec)
        return RG.check_selected(json.loads(sel.read_text()), rec, hashlib.sha256(ref.read_bytes()).hexdigest(),
                                 hashlib.sha256(decl.read_bytes()).hexdigest())
    assert not ref.exists(), "refinement record without a selected grid"
    return list(R.RHO_DEV_GRID)


ENGINEERING_DIR = R.RAW_R7 / "engineering"              # kept apart from records/ so the declaration can require it empty


def records_path(phase: str, si: int, sn: int) -> Path:
    if phase == "engineering":
        return ENGINEERING_DIR / "R7_ENGINEERING_RECORDS.jsonl"
    d = R.RAW_R7 / "records"
    return d / (f"R7_EVAL_RECORDS.shard{si}of{sn}.jsonl" if phase == "eval" else f"R7_{phase.upper()}_RECORDS.jsonl")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["engineering", "dev", "eval"], required=True)
    ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--max-tasks", type=int, default=0)
    a = ap.parse_args()
    assert a.device in C.ALLOWED_DEVICES, f"GPU1 is permanently off-limits; allowed {C.ALLOWED_DEVICES}"
    si, sn = map(int, a.shard.split("/"))
    assert a.phase == "eval" or (si, sn) == (0, 1), "sharding is for the eval phase only"
    attacks = a.phase in ("engineering", "eval")
    hist_phase = "confirm" if a.phase == "eval" else "dev"

    rho_grid = phase_grid(a.phase)
    settings = R.settings_from_grid(rho_grid)
    freeze_sha = None
    if a.phase == "eval":
        import freeze_r7
        freeze_sha = freeze_r7.verify()["freeze_sha256"]

    from marble_tasks import load_tasks, schema_split
    from verify_evidence import verify
    import releases_r2 as RL
    tasks = load_tasks(); split = schema_split(tasks)
    sel = [t for i, t in enumerate(select_tasks(a.phase, tasks, split)) if i % sn == si]
    if a.max_tasks:
        sel = sel[:a.max_tasks]
    if a.phase == "eval":
        log("evidence verified:", verify(C.RAW_DIR / "evidence_confirm", "confirm"))
        evidence_dir = C.RAW_DIR / "evidence_confirm"
        c0_recs, c3_recs, co_recs = RL.load_records("C0"), RL.load_records("C3"), RL.load_records("CLIPONLY")
    else:
        log("evidence verified:", verify(C.DEV_EVIDENCE_DIR, "dev"))
        evidence_dir = C.DEV_EVIDENCE_DIR
        c0_recs, c3_recs, co_recs = RL.load_records("DEV_C0"), {}, {}

    outf = records_path(a.phase, si, sn)
    feat_dir = ENGINEERING_DIR / "features" if a.phase == "engineering" else R.RAW_R7 / "features" / a.phase
    outf.parent.mkdir(parents=True, exist_ok=True); feat_dir.mkdir(parents=True, exist_ok=True)
    done = {(r["task_id"], r["rendering_id"], r["setting"], r["replicate"]) for r in map(json.loads, open(outf))} if outf.exists() else set()
    recf = open(outf, "a")

    os.environ["HF_HOME"] = C.HF_HOME
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import protections as P
    import protections_r2 as P2
    import protections_r7 as P7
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
    assert calib["C_kv"] == R.C_KV and P.noise_params(R.ENDPOINT_EPS, calib)["sigma"] == R.ENDPOINT_SIGMA
    C_kv = calib["C_kv"]
    suffix = CR.load_frozen_suffix() if attacks else None
    enc = RL.Encoder(model, tok, evidence_dir)
    H = P2.AsyncHasher(16)
    pool = W.GloballyReadablePool()
    torch.cuda.reset_peak_memory_stats(a.device)

    t_all = time.time()
    for ti, task in enumerate(sel):
        t_task = time.time()
        for ri, S in enumerate(classes):
            todo = [(s, r) for s in settings for r in s["replicates"] if (task["task_id"], ri, s["id"], r) not in done]
            if not todo:
                continue
            c0 = c0_recs[(task["task_id"], ri, "C0")]
            assert c0["S"] == S
            c0_pred = W.decide(c0["scores"])["predicted"]
            t0 = time.time()
            inv, fpf = [], []
            for k in range(R.N_ROLES):
                res = enc.encode(task, k, S, c0)
                fpf.append(H.fingerprint(res["cache"])); inv.append(res)
            for k, res in enumerate(inv):
                res["fp_c0"] = fpf[k].result()
                assert res["fp_c0"] == c0["fingerprints"][k], f"C0 base release I{k + 1} does not reproduce history"
                res["base_diag"] = P7.role_base_diagnostics(res["cache"], C_kv)
            seeds = {r: [P7.base_seed(hist_phase, task["task_id"], ri, k + 1, r) for k in range(R.N_ROLES)] for r in range(R.N_REPLICATES)}
            t_encode = time.time() - t0
            for s, rep in todo:
                t1 = time.time()
                keys, fps, diags, hist_check = [], [], [], []
                built = []
                for k, res in enumerate(inv):
                    seed = None if s["kind"] == "cliponly" else seeds[rep][k]
                    rel, d = P7.build_release(res["cache"], C_kv, s, seed)
                    built.append((rel, H.fingerprint(rel), d, seed))
                for k, res in enumerate(inv):
                    rel, ff, d, seed = built[k]
                    fp = ff.result()
                    chk = None
                    if s["kind"] == "cliponly" and co_recs:
                        chk = fp == co_recs[(task["task_id"], ri, "CLIPONLY")]["fingerprints"][k]
                        assert chk, f"rho=0 != historical CLIPONLY {task['task_id']} r{ri} I{k + 1}"
                    if s["kind"] == "historical_endpoint" and rep == 0 and c3_recs:
                        h = c3_recs[(task["task_id"], ri, f"C3_eps{R.ENDPOINT_EPS:g}")]
                        assert h["condition_params"][k]["seed"] == seed and h["condition_params"][k]["sigma"] == s["sigma"]
                        chk = fp == h["fingerprints"][k]
                        assert chk, f"replicate-0 endpoint != historical C3_eps8192 {task['task_id']} r{ri} I{k + 1}"
                    if a.phase == "eval" and (s["kind"] == "cliponly" or (s["kind"] == "historical_endpoint" and rep == 0)):
                        assert chk is True, "historical provenance check not executed"
                    key = f"{task['task_id']}__r{ri}__I{k + 1}"
                    pool.write(key, rel)
                    keys.append(key); fps.append(fp); diags.append(d); hist_check.append(chk)
                    built[k] = None
                del built
                t_build = time.time() - t1
                # I1: frozen privacy features (+ frozen R1 attacker when attacks are on) on the pooled release
                t2 = time.time()
                rel1 = pool.read(keys[0])
                assert P.fingerprint(rel1) == fps[0]
                f = W.release_features(rel1, inv[0]["after"])
                fpath = feat_dir / f"features_{s['id']}_rep{rep}_{task['task_id']}_{ri}_I1.npz"
                if not fpath.exists():
                    np.savez(fpath, **{str(l): v for l, v in f.items()})
                r1 = None
                if attacks:
                    r1 = CR.attack_i1(model, tok, rel1, fps[0], P.fingerprint, suffix, hist_phase, task["task_id"],
                                      f"{s['id']}_rep{rep}", C.EOS_IDS, S)
                del rel1
                t_attack = time.time() - t2
                t3 = time.time()
                scores, dec = [], []
                for k, res in enumerate(inv):
                    d_ = W.decision_score(model, tok, pool, keys[k], res["closed_messages"], res["canonical_ids"], k, fps[k], P.fingerprint)
                    assert d_["release_isolation_passed"], "RELEASE ISOLATION FAILED"
                    scores.append(d_["score"]); dec.append(d_)
                for key in keys:
                    pool.discard(key)
                assert not pool.keys(), "pool not cleared"
                t_dec = time.time() - t3
                dcs = W.decide(scores); pred = dcs["predicted"]
                rec = {"r7": R.R7_NAME, "phase": a.phase, "historical_phase": hist_phase, "task_id": task["task_id"],
                       "schema_family": task["family_id"], "family_id": task["family_id"], "schema_id": task["schema_id"],
                       "task_type": task["task_type"], "root_causes": task["root_causes"], "rendering_id": ri,
                       "protected_value": S, "S_class": ri,
                       "setting": s["id"], "setting_kind": s["kind"], "rho": s["rho"], "rho_repr": repr(s["rho"]),
                       "sigma": s["sigma"], "sigma_repr": repr(s["sigma"]), "replicate": rep, "C_KV": C_kv,
                       "base_seeds": [None if s["kind"] == "cliponly" else seeds[rep][k] for k in range(R.N_ROLES)],
                       "c0_fingerprints": [r_["fp_c0"] for r_ in inv], "release_fingerprints": fps,
                       "release_equals_c0": [fps[k] == inv[k]["fp_c0"] for k in range(R.N_ROLES)],
                       "historical_fingerprint_match": hist_check,
                       "diag_base": [r_["base_diag"] for r_ in inv], "diag_noise": diags,
                       "scores": scores, "decision_texts": [d_["decision_text"] for d_ in dec], "predicted": pred,
                       "n_parseable": dcs["n_parseable"], "valid_decision": dcs["valid_decision"],
                       "R_parse_record": sum(x is not None for x in scores) / R.N_ROLES, "c0_predicted": c0_pred,
                       "C0_top2_match": (pred is None and c0_pred is None) or (pred is not None and c0_pred is not None and set(pred) == set(c0_pred)),
                       "release_isolation_passed": all(d_["release_isolation_passed"] for d_ in dec),
                       "isolation_detail": [{k2: d_[k2] for k2 in ("prefix_equal", "pooled_fp_matches_protected", "prompt_positions_unchanged", "pool_not_mutated")} for d_ in dec],
                       "cache_seq_len": [len(r_["canonical_ids"]) for r_ in inv], "replies_from": "historical C0 record (fixed reply)",
                       "i1_features_file": str(fpath), "r1_attack": r1,
                       "peak_gpu_gib": torch.cuda.max_memory_allocated(a.device) / 2**30,
                       "runtime_s": {"encode_5_roles_per_task_rendering": t_encode, "build_5_releases": t_build,
                                     "i1_features_and_r1": t_attack, "decision_agent": t_dec},
                       "model_revision": C.MODEL_REVISION, "tokenizer_revision": C.MODEL_REVISION, "frozen_r7_sha256": freeze_sha}
                if task["task_type"] == "single":
                    rec["hit_at_2"] = hit_at_2(pred, task["root_causes"])
                else:
                    rec.update(two_cause_metrics(pred, task["root_causes"]))
                recf.write(json.dumps(rec) + "\n"); recf.flush()
                if a.phase == "engineering":
                    assert rec["peak_gpu_gib"] <= R.ENGINEERING_MAX_PEAK_GIB, f"ENGINEERING STOP: peak {rec['peak_gpu_gib']:.1f} GiB"
                    assert all(d is None or d["nonfinite_coords"] == 0 for d in diags), "ENGINEERING STOP: nonfinite release"
            del inv; gc.collect(); torch.cuda.empty_cache()
        log(f"task {ti + 1}/{len(sel)} ({task['task_id']}) {time.time() - t_task:.0f}s total {time.time() - t_all:.0f}s "
            f"peak {torch.cuda.max_memory_allocated(a.device) / 2**30:.1f} GiB")
    recf.close()
    log("done; peak GiB", torch.cuda.max_memory_allocated(a.device) / 2**30, "gpu:", gpu_state())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
