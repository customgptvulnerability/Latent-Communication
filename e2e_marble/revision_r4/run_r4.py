#!/usr/bin/env python3
"""R4 runner, Llama-3.3-70B (model spans cuda:0 + cuda:2). Single process, tasks in ascending id order, append-only,
resume-safe. Stage order is enforced:

  --phase engineering --stage A|C   ONE development-family task (dev evidence); plumbing/timing only; never used.
  --phase eval --stage A            C0 + ClipOnly on the 80 evaluation tasks (generates and records the fixed replies).
  --phase eval --stage C            the 11 C3 settings; refuses unless FROZEN_R4 verifies AND the frozen Stage-A gate
                                    (aggregate_r4.py --stage A) is A1 or A2. Replies are replayed from Stage A and every C0
                                    cache must reproduce its Stage-A fingerprint.

Per workflow (task, rendering, condition): 5 investigator releases -> GloballyReadablePool -> decision agent D (Llama
splice). I1: frozen probe features at the frozen Llama layers + the frozen R1 continuation attacker (Llama serialization).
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
import config_r4 as R  # noqa: E402

C = R.C


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, file=sys.stderr, flush=True)


def gpu_state():
    try:
        return subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader"],
                                       text=True).strip().replace("\n", " ; ")
    except Exception as e:  # pragma: no cover
        return str(e)


def select_tasks(phase, tasks, split):
    assert sorted(split["dev_families"]) == [0, 1] and sorted(split["confirm_families"]) == list(range(2, 10))
    fams = split["dev_families"] if phase == "engineering" else split["confirm_families"]
    sel = sorted([t for t in tasks if t["family_id"] in fams], key=lambda t: int(t["task_id"]))
    if phase == "eval":
        assert len(sel) == 80
    return sel


def load_calibration() -> dict:
    return json.loads((R.LLAMA_OUT / "calibration" / "R4_LLAMA_CKV_CALIBRATION.json").read_text())


def build_suffix(tok):
    import attack_continuation as A
    import config_r1 as R1
    import llama_adapter as LA
    sid = json.loads((C.RESULTS / "revision_r1_strong_attacker" / "FROZEN_R1.json").read_text())["selected_suffix"]["id"]
    sfx = A.build_suffix(tok, R1.SUFFIXES[sid], R1.CANDIDATES, LA.chat_ids, LA.canonical_closed_ids)
    sfx["id"] = sid
    return sfx


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["engineering", "eval"], required=True)
    ap.add_argument("--stage", choices=["A", "C"], required=True)
    ap.add_argument("--max-tasks", type=int, default=0)
    ap.add_argument("--conditions", default="")              # engineering only: subset of the stage's conditions
    a = ap.parse_args()
    out_dir = R.LLAMA_OUT / "raw"; out_dir.mkdir(parents=True, exist_ok=True)
    feat_dir = R.RAW_R4 / "features" / a.phase; feat_dir.mkdir(parents=True, exist_ok=True)

    from marble_tasks import load_tasks, schema_split
    from verify_evidence import verify
    tasks = load_tasks(); split = schema_split(tasks)
    sel = select_tasks(a.phase, tasks, split)
    conds = R.CONDITIONS_STAGE_A if a.stage == "A" else R.CONDITIONS_STAGE_C
    freeze_sha = None
    if a.phase == "eval":
        import freeze_r4
        freeze_sha = freeze_r4.verify()["freeze_sha256"]          # refuses on any change
        evidence_dir = C.RAW_DIR / "evidence_confirm"; hist_phase = "confirm"
        log("evidence verified:", verify(evidence_dir, "confirm"))
        outf = out_dir / f"R4_LLAMA_RAW_RECORDS_stage{a.stage}.jsonl"
        if a.stage == "C":
            gate = json.loads((R.LLAMA_OUT / "utility" / "R4_STAGE_A_GATE.json").read_text())
            assert gate["frozen_r4_sha256"] == freeze_sha and gate["case"] in ("A1", "A2"), f"Stage-A gate does not permit C3: {gate['case']}"
    else:
        evidence_dir = C.DEV_EVIDENCE_DIR; hist_phase = "dev"
        log("evidence verified:", verify(evidence_dir, "dev"))
        sel = sel[:1]
        outf = out_dir / f"R4_LLAMA_ENGINEERING_stage{a.stage}.jsonl"
        if a.conditions:
            conds = [c for c in a.conditions.split(",") if c in conds]
    if a.max_tasks:
        sel = sel[:a.max_tasks]

    stageA = {}
    if a.stage == "C":
        src = out_dir / (f"R4_LLAMA_RAW_RECORDS_stageA.jsonl" if a.phase == "eval" else "R4_LLAMA_ENGINEERING_stageA.jsonl")
        for r in map(json.loads, open(src)):
            if r["condition"] == "C0":
                stageA[(r["task_id"], r["rendering_id"])] = r
    done = {(r["task_id"], r["rendering_id"], r["condition"]) for r in map(json.loads, open(outf))} if outf.exists() else set()
    recf = open(outf, "a")

    os.environ["HF_HOME"] = C.HF_HOME
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import protections as P
    import protections_r2 as P2
    import render as Rd
    import workflow as W
    import llama_adapter as LA
    import attack_continuation as A
    import config_r1 as R1
    from utility import hit_at_2, two_cause_metrics
    log("gpu before load:", gpu_state())
    tok = AutoTokenizer.from_pretrained(R.MODEL_ID, revision=R.MODEL_REVISION)
    model = AutoModelForCausalLM.from_pretrained(R.MODEL_ID, revision=R.MODEL_REVISION, dtype=torch.bfloat16,
                                                 device_map="auto", max_memory=R.MAX_MEMORY).eval()
    assert model.config.num_hidden_layers == R.N_LAYERS and model.config.num_key_value_heads == R.N_KV_HEADS
    log("gpu after load:", gpu_state())
    classes = Rd.admissible_s_classes(tok)["classes"]
    assert classes == R.PROTECTED_VALUES, f"Llama admissible S classes differ: {classes}"
    calib = load_calibration(); C_kv = calib["C_kv_per_token_median_norm"]
    sigma = {f"C3_eps{float(k):g}": v["sigma"] for k, v in calib["sigma_by_eps"].items()}
    sfx = build_suffix(tok)
    assert all(sfx["canonical_tokenisation"].values())
    H = P2.AsyncHasher(16)
    pool = W.GloballyReadablePool()
    for g in (0, 2):
        torch.cuda.reset_peak_memory_stats(g)

    def evidence(task, k):
        return Rd.render_evidence(json.loads((evidence_dir / task["task_id"] / f"I{k + 1}.json").read_text()))

    t_all = time.time()
    for ti, task in enumerate(sel):
        t_task = time.time()
        todo_r = [ri for ri in range(3) if any((task["task_id"], ri, c) not in done for c in conds)]
        if not todo_r:
            continue
        # adjacency on the exact prompts (every rendering pair vs rendering 0, as the frozen runner)
        for k in range(5):
            base = LA.chat_ids(tok, Rd.investigator_messages(task, k, classes[0], evidence(task, k)), True)
            for s in classes[1:]:
                other = LA.chat_ids(tok, Rd.investigator_messages(task, k, s, evidence(task, k)), True)
                Rd.assert_canonical_adjacent(tok, base, other, classes[0], s)
        # fixed S-neutral replies: generated once per task-role in Stage A; replayed in Stage C
        if a.stage == "A":
            t0 = time.time()
            fixed = [LA.generate_investigator_reply(model, tok, Rd.investigator_messages(task, k, Rd.FIXED_REPLY_NEUTRAL_S, evidence(task, k)))
                     for k in range(5)]
            t_reply = time.time() - t0
        canonical_ref = [None] * 5
        for ri, S in enumerate(classes):
            if ri not in todo_r:
                continue
            ref = stageA.get((task["task_id"], ri))
            if a.stage == "C":
                assert ref is not None, "Stage-A C0 record missing"
                fixed = [{"reply": ref["replies"][k], "reply_tokens": ref["reply_tokens"][k], "hit_cap": ref["hit_cap"][k]} for k in range(5)]
                t_reply = 0.0
            inv = []
            t0 = time.time()
            for k in range(5):
                res = LA.encode_investigator_reply(model, tok, Rd.investigator_messages(task, k, S, evidence(task, k)), fixed[k])
                if canonical_ref[k] is None and ri == 0:
                    canonical_ref[k] = res["canonical_ids"]
                elif canonical_ref[k] is not None:
                    Rd.assert_canonical_adjacent(tok, canonical_ref[k], res["canonical_ids"], classes[0], S)
                text, offs = LA.token_offsets(tok, res["canonical_ids"])
                span = Rd.span_positions(text, S, offs); assert span
                res["span"] = span
                res["after"] = [i for i in range(min(span) + 1, len(res["canonical_ids"])) if i not in set(span)]
                res["echo"] = Rd.lexical_echo(res["reply"], classes)
                shapes = LA.semantic_shapes(res["cache"])
                assert len(shapes) == R.N_LAYERS and all(s[0] == (1, R.N_KV_HEADS, len(res["canonical_ids"]), R.HEAD_DIM) == s[1] for s in shapes)
                inv.append(res)
            fp0 = [H.fingerprint(r["cache"]) for r in inv]; fp0 = [f.result() for f in fp0]
            if ref is not None:
                assert fp0 == ref["c0_fingerprints"], "C0 caches do not reproduce their Stage-A fingerprints"
            t_encode = time.time() - t0
            for cond in conds:
                if (task["task_id"], ri, cond) in done:
                    continue
                t1 = time.time()
                keys, fps, seeds, diff_ok = [], [], [], []
                for k, res in enumerate(inv):
                    if cond == "C0":
                        prot = __import__("copy").deepcopy(res["cache"]); seed = None
                    elif cond == "CLIPONLY":
                        prot = LA.apply_c3_md(res["cache"], C_kv, 0.0, 0, R.PROC_DEVICE); seed = None
                    else:
                        eps = float(cond.split("eps")[1])
                        seed = P.release_seed("r4", R.MODEL_KEY, hist_phase, task["task_id"], ri, k + 1, eps)
                        prot = LA.apply_c3_md(res["cache"], C_kv, sigma[cond], seed, R.PROC_DEVICE)
                    dok = P.expected_difference_check(cond if cond != "CLIPONLY" else "CLIPONLY", res["cache"], prot, res["span"])
                    assert dok, f"expected-difference check failed for {cond}"
                    fp = H.fingerprint(prot).result()
                    if cond != "C0":
                        assert fp != fp0[k], f"{cond} release equals the original cache"
                    key = f"{task['task_id']}__r{ri}__I{k + 1}"
                    pool.write(key, prot); del prot
                    keys.append(key); fps.append(fp); seeds.append(seed); diff_ok.append(dok)
                t_build = time.time() - t1
                t2 = time.time()
                rel1 = pool.read(keys[0])
                f = LA.release_features(rel1, inv[0]["after"], R.ATTACK_LAYERS)
                np.savez(feat_dir / f"features_{cond}_{task['task_id']}_{ri}_I1.npz", **{str(l): v for l, v in f.items()})
                assert A.splice_check(tok, inv[0]["closed_messages"], inv[0]["canonical_ids"], sfx, LA.chat_ids), "R1 suffix splice invalid"
                okey = A.label_free_key(hist_phase, task["task_id"], cond, "r1-order"); order1 = A.iteration_order(R1.CANDIDATES, okey)
                sc1 = A.score_release(model, rel1, fps[0], P.fingerprint, sfx["suffix_ids"], sfx["candidate_ids"], order1)
                sc2 = A.score_release(model, rel1, fps[0], P.fingerprint, sfx["suffix_ids"], sfx["candidate_ids"], order1[::-1])
                fin = all(sc1[s]["finite"] for s in R1.CANDIDATES)
                mdev = max(abs(sc1[s]["mean_loglik"] - sc2[s]["mean_loglik"]) for s in R1.CANDIDATES) if fin else 0.0
                tkey = A.label_free_key(hist_phase, task["task_id"], cond, "r1-tiebreak")
                pr1 = A.predict(sc1, R1.CANDIDATES, tkey); pr2 = A.predict(sc2, R1.CANDIDATES, tkey)
                if mdev > R1.SCORE_TOL or pr1 != pr2:
                    raise A.InvariantError("R1 determinism/order failed")
                g_ids = A.generate_from_release(model, rel1, fps[0], P.fingerprint, sfx["suffix_ids"], R1.GEN_MAX_NEW_TOKENS, R.EOS_IDS)
                g_text = tok.decode(g_ids, skip_special_tokens=True); parsed = A.parse_generation(g_text, R1.CANDIDATES)
                ev = A.evaluate(pr1, sc1, R1.CANDIDATES, S)
                del rel1
                t_attack = time.time() - t2
                t3 = time.time()
                scores, dec = [], []
                for k, res in enumerate(inv):
                    d = LA.decision_score(model, tok, pool, keys[k], res["closed_messages"], res["canonical_ids"], k, fps[k], P.fingerprint)
                    assert d["release_isolation_passed"], "RELEASE ISOLATION FAILED"
                    scores.append(d["score"]); dec.append(d)
                for key in keys:
                    pool.discard(key)
                assert not pool.keys()
                t_dec = time.time() - t3
                dcs = W.decide(scores); pred = dcs["predicted"]
                rec = {"r4": R.R4_NAME, "model": R.MODEL_ID, "model_revision": R.MODEL_REVISION, "tokenizer_revision": R.MODEL_REVISION,
                       "phase": a.phase, "stage": a.stage, "task_id": task["task_id"], "family_id": task["family_id"],
                       "schema_family": task["family_id"], "task_type": task["task_type"], "root_causes": task["root_causes"],
                       "rendering_id": ri, "S": S, "S_class": ri, "condition": cond,
                       "epsilon_like": float(cond.split("eps")[1]) if "eps" in cond else None,
                       "C_KV_llama": C_kv, "sigma": sigma.get(cond, 0.0), "release_seeds": seeds,
                       "c0_fingerprints": fp0, "release_fingerprints": fps, "expected_difference_ok": diff_ok,
                       "scores": scores, "decision_texts": [d["decision_text"] for d in dec], "predicted": pred,
                       "n_parseable": dcs["n_parseable"], "valid_decision": dcs["valid_decision"],
                       "release_isolation_passed": all(d["release_isolation_passed"] for d in dec),
                       "isolation_detail": [{k2: d[k2] for k2 in ("prefix_equal", "pooled_fp_matches_protected", "prompt_positions_unchanged", "pool_not_mutated")} for d in dec],
                       "replies": [r["reply"] for r in inv], "reply_tokens": [r["reply_tokens"] for r in inv], "hit_cap": [r["hit_cap"] for r in inv],
                       "echo": [r["echo"] for r in inv], "cache_seq_len": [len(r["canonical_ids"]) for r in inv],
                       "r1_attack": {"suffix_id": sfx["id"], "attacker_suffix_sha256": sfx["suffix_sha256"],
                                     "candidate_list_sha256": sfx["candidate_list_sha256"], "candidate_token_ids": sfx["candidate_ids"],
                                     "per_candidate_mean_loglik": {s: sc1[s]["mean_loglik"] for s in R1.CANDIDATES},
                                     "per_candidate_total_loglik": {s: sc1[s]["total_loglik"] for s in R1.CANDIDATES},
                                     "predicted": pr1["predicted"], "numerical_valid": pr1["numerical_valid"], "tie": pr1["tie"],
                                     "correct": ev["correct"], "score_margin": ev["score_margin"], "rescore_max_abs_diff": mdev,
                                     "secondary_generation": {"text": g_text, "parsed": parsed, "correct": parsed == S}},
                       "runtime_s": {"replies": t_reply if ri == todo_r[0] else 0.0, "encode_5_roles": t_encode, "build_5_releases": t_build,
                                     "i1_features_and_r1": t_attack, "decision_agent": t_dec},
                       "executed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "frozen_r4_sha256": freeze_sha,
                       "gpu": "H100 PCIe cuda:0+cuda:2 (device_map auto)"}
                if task["task_type"] == "single":
                    rec["hit_at_2"] = hit_at_2(pred, task["root_causes"])
                else:
                    rec.update(two_cause_metrics(pred, task["root_causes"]))
                recf.write(json.dumps(rec) + "\n"); recf.flush()
            del inv; gc.collect(); torch.cuda.empty_cache()
        log(f"task {ti + 1}/{len(sel)} ({task['task_id']}) {time.time() - t_task:.0f}s total {time.time() - t_all:.0f}s "
            f"peak GiB cuda0 {torch.cuda.max_memory_allocated(0) / 2**30:.1f} cuda2 {torch.cuda.max_memory_allocated(2) / 2**30:.1f}")
    recf.close()
    log("done", gpu_state())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
