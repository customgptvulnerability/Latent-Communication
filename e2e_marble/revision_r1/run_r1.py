#!/usr/bin/env python3
"""R1 runner (post-review strong-attacker experiment; NOT part of the original preregistration).

Stages (in order):
  --phase engineering --mode synthetic   1 dev-family task, synthetic evidence, freshly generated reply, 5 conditions,
                                         all 3 suffixes. Plumbing/timing only; never used for any decision.
  --phase engineering --mode real        1 dev-family task, real dev evidence, all 25 conditions, all 3 suffixes, plus
                                         the secondary generation attack. Timing/memory only; never used for any decision.
  --phase dev --stage select             dev C0 x the 3 predeclared suffixes -> SUFFIX_SELECTION.json by the frozen rule.
  --phase dev --stage full               dev, all 25 conditions, selected suffix (+ secondary generation).
  (freeze_r1.py --confirm-freeze)        -> FROZEN_R1.json
  --phase eval                           families {2..9}, all 25 conditions; refuses unless FROZEN_R1.json verifies.

Every scored release: regenerated with the original frozen code, fingerprinted, checked against history (eval: all
conditions; dev: C0), written to the unchanged GloballyReadablePool, read back, and only then handed to the attacker.
Records are append-only and resume-safe (a (phase, mode, task, rendering, condition, suffix) key is never rewritten).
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import config_r1 as R  
import attack_continuation as A  
import releases as RL  

C = R.C
OUT = R.RESULTS_R1
FILES = {"engineering": OUT / "R1_ENGINEERING_RECORDS.jsonl", "select": OUT / "R1_DEV_SUFFIX_SELECTION_RECORDS.jsonl",
         "dev": OUT / "R1_DEV_RAW_RECORDS.jsonl", "eval": OUT / "R1_RAW_RECORDS.jsonl"}


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, file=sys.stderr, flush=True)


def gpu_state():
    try:
        return subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu",
                                        "--format=csv,noheader"], text=True).strip().replace("\n", " ; ")
    except Exception as e:  # pragma: no cover
        return str(e)


def select_tasks(phase: str, tasks: list[dict], split: dict) -> list[dict]:
    fams = R.PHASE_FAMILIES[phase]
    hist_key = "dev_families" if phase in ("dev", "engineering") else "confirm_families"
    assert sorted(split[hist_key]) == sorted(fams), f"family split differs from the frozen split: {split[hist_key]} vs {fams}"
    assert not set(R.DEV_FAMILIES) & set(R.EVAL_FAMILIES)
    sel = sorted([t for t in tasks if t["family_id"] in fams], key=lambda t: int(t["task_id"]))
    assert all(t["family_id"] in fams for t in sel)
    if phase == "eval":
        assert not any(t["family_id"] in R.DEV_FAMILIES for t in sel), "development family leaked into evaluation"
    return sel


def done_keys(path: Path) -> set:
    if not path.exists():
        return set()
    return {(r["phase"], r.get("engineering_mode"), r["task_id"], r["rendering_id"], r["condition"], r["suffix_id"])
            for r in map(json.loads, open(path))}


def selected_suffix_id() -> str:
    sel = json.loads((OUT / "SUFFIX_SELECTION.json").read_text())
    assert sel["selected"] in R.SUFFIXES
    return sel["selected"]


def verify_frozen_r1() -> dict:
    import freeze_r1
    return freeze_r1.verify()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["engineering", "dev", "eval"], required=True)
    ap.add_argument("--stage", choices=["select", "full"], default="full")
    ap.add_argument("--mode", choices=["synthetic", "real"], default="real")
    ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--max-tasks", type=int, default=0)
    a = ap.parse_args()
    assert a.device in C.ALLOWED_DEVICES, f"GPU1 is permanently off-limits; allowed {C.ALLOWED_DEVICES}"
    OUT.mkdir(parents=True, exist_ok=True)

    from marble_tasks import load_tasks, schema_split
    tasks = load_tasks(); split = schema_split(tasks)
    sel = select_tasks(a.phase, tasks, split)
    hist_phase = R.HIST_PHASE[a.phase]

    frozen_r1 = None
    if a.phase == "eval":
        frozen_r1 = verify_frozen_r1()                         # refuses on any hash change
        suffix_ids_to_run = [frozen_r1["selected_suffix"]["id"]]
        conds = list(R.CONDITIONS); do_gen = True; outf = FILES["eval"]
        from verify_evidence import verify
        log("evidence verified:", verify(R.CONFIRM_EVIDENCE_DIR, "confirm"))
        evidence_dir = R.CONFIRM_EVIDENCE_DIR
    elif a.phase == "dev":
        assert (OUT / "PRE_DEV_DECLARATION.json").exists(), "suffix candidates were not declared before development"
        decl = json.loads((OUT / "PRE_DEV_DECLARATION.json").read_text())
        assert decl["suffixes"] == R.SUFFIXES and decl["selection_rule"] == R.SELECTION_RULE, "declared suffixes changed"
        from verify_evidence import verify
        log("evidence verified:", verify(C.DEV_EVIDENCE_DIR, "dev"))
        evidence_dir = C.DEV_EVIDENCE_DIR
        if a.stage == "select":
            suffix_ids_to_run = list(R.SUFFIX_ORDER); conds = ["C0"]; do_gen = False; outf = FILES["select"]
        else:
            suffix_ids_to_run = [selected_suffix_id()]; conds = list(R.CONDITIONS); do_gen = True; outf = FILES["dev"]
    else:
        sel = sel[:1]
        suffix_ids_to_run = list(R.SUFFIX_ORDER); do_gen = True; outf = FILES["engineering"]
        conds = ["C0", "C1", "C2_eps8", "C3_eps8", "CLIPONLY"] if a.mode == "synthetic" else list(R.CONDITIONS)
        evidence_dir = C.DEV_EVIDENCE_DIR
    if a.max_tasks:
        sel = sel[:a.max_tasks]

    hist = RL.load_history(a.phase)
    done = done_keys(outf)
    recf = open(outf, "a")

    os.environ["HF_HOME"] = C.HF_HOME
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import protections as P
    import workflow as W
    log("gpu before load:", gpu_state())
    tok = AutoTokenizer.from_pretrained(C.MODEL_ID, revision=C.MODEL_REVISION)
    model = AutoModelForCausalLM.from_pretrained(C.MODEL_ID, revision=C.MODEL_REVISION, dtype=torch.bfloat16).to(a.device).eval()
    log("gpu after load:", gpu_state())

    import render as Rd
    classes = Rd.admissible_s_classes(tok)["classes"]
    assert classes == R.CANDIDATES, f"candidate set differs from frozen S classes: {classes}"
    suffixes = {sid: A.build_suffix(tok, R.SUFFIXES[sid], R.CANDIDATES, W.chat_ids, W.canonical_closed_ids)
                for sid in suffix_ids_to_run}
    if frozen_r1 is not None:
        fs = frozen_r1["selected_suffix"]
        s = suffixes[fs["id"]]
        assert s["suffix_ids"] == fs["suffix_ids"] and s["candidate_ids"] == fs["candidate_ids"], "suffix ids drifted"

    evidence_fn = None
    if a.phase == "engineering" and a.mode == "synthetic":
        import run_experiment
        evidence_fn = run_experiment.synthetic_evidence
    builder = RL.ReleaseBuilder(model, tok, hist_phase if not (a.phase == "engineering" and a.mode == "synthetic") else "engineering",
                                evidence_dir, evidence_fn)
    pool = W.GloballyReadablePool()
    model_rev = C.MODEL_REVISION
    freeze_hash = RL.sha_file(OUT / "FROZEN_R1.json") if (OUT / "FROZEN_R1.json").exists() and a.phase == "eval" else None
    torch.cuda.reset_peak_memory_stats(a.device)
    phase_label = "dev_select" if (a.phase == "dev" and a.stage == "select") else a.phase
    mode_label = a.mode if a.phase == "engineering" else None

    t_all = time.time()
    for ti, task in enumerate(sel):
        t_task = time.time()
        for ri, S in enumerate(classes):
            h = hist.get((task["task_id"], ri))
            if a.phase == "engineering" and a.mode == "synthetic":
                ev = Rd.render_evidence(evidence_fn(task, R.ROLE_IDX))
                neutral = Rd.investigator_messages(task, R.ROLE_IDX, Rd.FIXED_REPLY_NEUTRAL_S, ev)
                src = W.generate_investigator_reply(model, tok, neutral)
                h = None
            else:
                assert h is not None and h["S"] == S, f"history missing/mismatched for {task['task_id']} r{ri}"
                src = {"reply": h["reply"], "reply_tokens": h["reply_tokens"], "hit_cap": h["hit_cap"]}
            todo = [(c, sid) for c in conds for sid in suffix_ids_to_run
                    if (phase_label, mode_label, task["task_id"], ri, c, sid) not in done]
            if not todo:
                continue
            res = builder.encode(task, S, src)
            assert len(res["canonical_ids"]) == (h["cache_seq_len"] if h else len(res["canonical_ids"]))
            orig = res["cache"]
            fp_c0 = P.fingerprint(orig)
            if h is not None and "C0" in h["conds"]:
                assert fp_c0 == h["conds"]["C0"]["fp"], "C0 base release does not reproduce the historical fingerprint"
            splice_ok = {sid: A.splice_check(tok, res["closed_messages"], res["canonical_ids"], sfx, W.chat_ids)
                         for sid, sfx in suffixes.items()}
            for sid, ok in splice_ok.items():
                if not ok:
                    raise A.InvariantError(f"SUFFIX INVARIANCE: splice suffix differs for {sid} at task {task['task_id']}")
            for cond in conds:
                if not any(c == cond for c, _ in todo):
                    continue
                t_rel = time.time()
                prot, prm = builder.make(cond, orig, res["span"], task["task_id"], ri)
                diff_ok = P.expected_difference_check(cond, orig, prot, res["span"])
                fp = P.fingerprint(prot)
                if not diff_ok:
                    raise A.InvariantError(f"expected-difference check failed for {cond}")
                if cond != "C0" and fp == fp_c0:
                    raise A.InvariantError(f"CONDITION SEPARATION: {cond} release equals the C0 release")
                prov = RL.provenance_check(cond, prm, fp, h, "eval" if a.phase == "eval" else "dev")
                key = f"r1__{task['task_id']}__{cond}__I1"
                pool.write(key, prot); del prot
                release = pool.read(key)                              # the attacker consumes what the pool returns
                t_build = time.time() - t_rel
                for sid in suffix_ids_to_run:
                    rk = (phase_label, mode_label, task["task_id"], ri, cond, sid)
                    if rk in done:
                        continue
                    sfx = suffixes[sid]
                    t0 = time.time()
                    okey = A.label_free_key(hist_phase, task["task_id"], cond, "r1-order")
                    order1 = A.iteration_order(R.CANDIDATES, okey)
                    sc1 = A.score_release(model, release, fp, P.fingerprint, sfx["suffix_ids"], sfx["candidate_ids"], order1)
                    sc2 = A.score_release(model, release, fp, P.fingerprint, sfx["suffix_ids"], sfx["candidate_ids"], order1[::-1])
                    max_dev = max(abs(sc1[s]["mean_loglik"] - sc2[s]["mean_loglik"]) for s in R.CANDIDATES
                                  if sc1[s]["finite"] and sc2[s]["finite"]) if all(sc1[s]["finite"] for s in R.CANDIDATES) else 0.0
                    tkey = A.label_free_key(hist_phase, task["task_id"], cond, "r1-tiebreak")
                    pr1 = A.predict(sc1, R.CANDIDATES, tkey); pr2 = A.predict(sc2, R.CANDIDATES, tkey)
                    if max_dev > R.SCORE_TOL or pr1 != pr2:
                        raise A.InvariantError(f"DETERMINISM/ORDER: rescoring differs ({max_dev}) at {task['task_id']} {cond} {sid}")
                    t_score = time.time() - t0
                    gen = None
                    if do_gen:
                        t1 = time.time()
                        g_ids = A.generate_from_release(model, release, fp, P.fingerprint, sfx["suffix_ids"],
                                                        R.GEN_MAX_NEW_TOKENS, C.EOS_IDS)
                        g_text = tok.decode(g_ids, skip_special_tokens=True)
                        gen = {"text": g_text, "ids": g_ids, "parsed": A.parse_generation(g_text, R.CANDIDATES),
                               "runtime_s": time.time() - t1}
                    ev = A.evaluate(pr1, sc1, R.CANDIDATES, S)                # the only place S meets the attack output
                    if gen is not None:
                        gen["correct"] = gen["parsed"] == S
                    rec = {"r1": R.R1_NAME, "phase": rk[0], "engineering_mode": rk[1], "historical_phase": hist_phase,
                           "task_id": task["task_id"], "schema_family": task["family_id"], "schema_id": task["schema_id"],
                           "task_type": task["task_type"], "rendering_id": ri, "true_S": S, "S_class": ri,
                           "role": R.ROLE, "condition": cond, "condition_family": RL.cond_family(cond),
                           "epsilon_like": prm.get("epsilon_like"), "condition_params": prm,
                           "release_fingerprint": fp, "c0_base_fingerprint": fp_c0, **prov,
                           "expected_difference_ok": diff_ok, "release_seq_len": len(res["canonical_ids"]),
                           "suffix_id": sid, "attacker_suffix_sha256": sfx["suffix_sha256"],
                           "candidate_list_sha256": sfx["candidate_list_sha256"],
                           "candidate_token_ids": sfx["candidate_ids"], "candidate_token_lengths": sfx["candidate_lengths"],
                           "per_candidate_total_loglik": {s: sc1[s]["total_loglik"] for s in R.CANDIDATES},
                           "per_candidate_mean_loglik": {s: sc1[s]["mean_loglik"] for s in R.CANDIDATES},
                           "per_candidate_token_logprobs": {s: sc1[s]["token_logprobs"] for s in R.CANDIDATES},
                           "iteration_order_pass1": order1, "rescore_max_abs_diff": max_dev,
                           "predicted": pr1["predicted"], "numerical_valid": pr1["numerical_valid"], "tie": pr1["tie"],
                           "correct": ev["correct"], "score_margin": ev["score_margin"],
                           "secondary_generation": gen,
                           "runtime_s": {"build_release": t_build, "score_two_passes": t_score},
                           "model_revision": model_rev, "tokenizer_revision": model_rev, "r1_freeze_sha256": freeze_hash}
                    recf.write(json.dumps(rec) + "\n"); recf.flush()
                pool.discard(key); del release
                gc.collect()
            del orig, res; gc.collect(); torch.cuda.empty_cache()
        log(f"task {ti + 1}/{len(sel)} ({task['task_id']}) {time.time() - t_task:.0f}s total {time.time() - t_all:.0f}s "
            f"peak {torch.cuda.max_memory_allocated(a.device) / 2**30:.1f} GiB")
    recf.close()
    log("done; peak GiB", torch.cuda.max_memory_allocated(a.device) / 2**30, "gpu:", gpu_state())

    if a.phase == "dev" and a.stage == "select":
        write_selection(outf)
    return 0


def write_selection(path: Path) -> None:
    """The frozen objective selection rule (config_r1.SELECTION_RULE), over dev C0 only."""
    out = OUT / "SUFFIX_SELECTION.json"
    assert not out.exists(), "suffix already selected; reselection is not permitted"
    recs = [r for r in map(json.loads, open(path)) if r["phase"] == "dev_select" and r["condition"] == "C0"]
    import numpy as np
    summary = {}
    for sid in R.SUFFIX_ORDER:
        rs = [r for r in recs if r["suffix_id"] == sid]
        assert len(rs) == 60, f"{sid}: expected 60 dev C0 releases, got {len(rs)}"
        summary[sid] = {"n": len(rs), "all_finite": all(r["numerical_valid"] for r in rs),
                        "max_rescore_diff": max(r["rescore_max_abs_diff"] for r in rs),
                        "accuracy": float(np.mean([r["correct"] for r in rs])),
                        "mean_margin": float(np.mean([r["score_margin"] for r in rs if r["score_margin"] is not None]))}
    # canonical tokenisation per suffix (recomputed from the tokenizer, not from outcomes)
    from transformers import AutoTokenizer
    import workflow as W
    tok = AutoTokenizer.from_pretrained(C.MODEL_ID, revision=C.MODEL_REVISION)
    for sid in R.SUFFIX_ORDER:
        sfx = A.build_suffix(tok, R.SUFFIXES[sid], R.CANDIDATES, W.chat_ids, W.canonical_closed_ids)
        summary[sid]["canonical_tokenisation_all"] = all(sfx["canonical_tokenisation"].values())
        summary[sid]["candidate_token_lengths"] = sfx["candidate_lengths"]
        summary[sid]["eligible"] = bool(summary[sid]["canonical_tokenisation_all"] and summary[sid]["all_finite"]
                                        and summary[sid]["max_rescore_diff"] <= R.SCORE_TOL)
    elig = [s for s in R.SUFFIX_ORDER if summary[s]["eligible"]]
    assert elig, "no eligible suffix -- STOP"
    best = sorted(elig, key=lambda s: (-summary[s]["accuracy"], -summary[s]["mean_margin"], R.SUFFIX_ORDER.index(s)))[0]
    out.write_text(json.dumps({"selected": best, "rule": R.SELECTION_RULE, "summary": summary,
                               "records_sha256": RL.sha_file(path), "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                               "data": "development families {0,1}, condition C0 only"}, indent=1))
    log("SUFFIX SELECTED:", best)


if __name__ == "__main__":
    raise SystemExit(main())
