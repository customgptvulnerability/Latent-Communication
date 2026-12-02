"""Frozen R1 continuation-likelihood attacker applied to STRUCTGAUSS I1 releases, unchanged.

Uses revision_r1/attack_continuation.py (hashed into FROZEN_R2.json) and the suffix/candidate token ids recorded in
FROZEN_R1.json. The procedure mirrors run_r1.py exactly: pass 1 in the label-free seeded order, pass 2 reversed, exact
agreement required, label-free hash tie-break, non-finite -> no prediction, 16-token greedy generation as secondary.
"""
from __future__ import annotations

import json

import attack_continuation as A
import config_r1 as R1
import config_r2 as R


def load_frozen_suffix() -> dict:
    fz = json.loads((R.R1_RESULTS / "FROZEN_R1.json").read_text())
    s = fz["selected_suffix"]
    return {"id": s["id"], "suffix_ids": s["suffix_ids"], "candidate_ids": s["candidate_ids"], "suffix_sha256": s["suffix_sha256"],
            "candidate_list_sha256": s["candidate_list_sha256"]}


def attack_i1(model, tok, release, fp: str, fingerprint_fn, suffix: dict, phase: str, task_id: str, condition: str,
              eos_ids, true_s: str) -> dict:
    okey = A.label_free_key(phase, task_id, condition, "r1-order")
    order1 = A.iteration_order(R1.CANDIDATES, okey)
    sc1 = A.score_release(model, release, fp, fingerprint_fn, suffix["suffix_ids"], suffix["candidate_ids"], order1)
    sc2 = A.score_release(model, release, fp, fingerprint_fn, suffix["suffix_ids"], suffix["candidate_ids"], order1[::-1])
    finite = all(sc1[s]["finite"] for s in R1.CANDIDATES)
    max_dev = max(abs(sc1[s]["mean_loglik"] - sc2[s]["mean_loglik"]) for s in R1.CANDIDATES) if finite else 0.0
    tkey = A.label_free_key(phase, task_id, condition, "r1-tiebreak")
    pr1 = A.predict(sc1, R1.CANDIDATES, tkey); pr2 = A.predict(sc2, R1.CANDIDATES, tkey)
    if max_dev > R1.SCORE_TOL or pr1 != pr2:
        raise A.InvariantError(f"R1 DETERMINISM/ORDER failed at {task_id} {condition}")
    g_ids = A.generate_from_release(model, release, fp, fingerprint_fn, suffix["suffix_ids"], R1.GEN_MAX_NEW_TOKENS, eos_ids)
    g_text = tok.decode(g_ids, skip_special_tokens=True)
    parsed = A.parse_generation(g_text, R1.CANDIDATES)
    ev = A.evaluate(pr1, sc1, R1.CANDIDATES, true_s)                # the only place the label meets the attack output
    return {"suffix_id": suffix["id"], "attacker_suffix_sha256": suffix["suffix_sha256"],
            "candidate_list_sha256": suffix["candidate_list_sha256"],
            "per_candidate_total_loglik": {s: sc1[s]["total_loglik"] for s in R1.CANDIDATES},
            "per_candidate_mean_loglik": {s: sc1[s]["mean_loglik"] for s in R1.CANDIDATES},
            "iteration_order_pass1": order1, "rescore_max_abs_diff": max_dev,
            "predicted": pr1["predicted"], "numerical_valid": pr1["numerical_valid"], "tie": pr1["tie"],
            "correct": ev["correct"], "score_margin": ev["score_margin"], "true_S": true_s,
            "secondary_generation": {"text": g_text, "ids": g_ids, "parsed": parsed, "correct": parsed == true_s}}
