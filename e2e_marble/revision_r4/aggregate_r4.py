#!/usr/bin/env python3
"""R4 aggregation (Llama). Both modes verify FROZEN_R4 first and never overwrite outputs.

  --stage A   frozen Stage-A gate from the C0/ClipOnly records -> llama/utility/R4_STAGE_A_GATE.json (+ stage-A utility).
              The gate case (A1..A4) is computed mechanically by the rule frozen in config_r4.GATE.
  --stage final   all conditions: utility, paired differences, frozen LR/MLP privacy, frozen R1 continuation statistics,
              Holm (11 C3 settings, within model), candidate operating points, outcome case, cross-model summary + table.
Utility reuses the frozen historical code (workflow.decide, utility.utility_summary) through statistics_r2's mirror of
analyze_c3_utility.py; LR/MLP reuses privacy.evaluate_condition; R1 statistics reuse statistics_r1.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import config_r4 as R  # noqa: E402

C = R.C
L = R.LLAMA_OUT


def _new(p: Path, obj) -> None:
    assert not p.exists(), f"refusing to overwrite {p}"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1, default=float))


def load(stage: str) -> list[dict]:
    recs = [json.loads(l) for l in open(L / "raw" / f"R4_LLAMA_RAW_RECORDS_stage{stage}.jsonl")]
    keys = [(r["task_id"], r["rendering_id"], r["condition"]) for r in recs]
    assert len(keys) == len(set(keys)), "duplicate workflow records"
    assert {r["family_id"] for r in recs} == set(range(2, 10))
    return recs


def utility_block(rr: list[dict], c0_pred: dict | None) -> dict:
    import statistics_r2 as ST
    rr = [ST.rescore(r) for r in rr]
    for r in rr:
        if c0_pred is not None:
            p0 = c0_pred[(r["task_id"], r["rendering_id"])]
            r["C0_top2_match"] = (r["predicted"] is None and p0 is None) or (r["predicted"] is not None and p0 is not None and set(r["predicted"]) == set(p0))
    return ST.utility_entry(rr)


def stage_a_gate(util: dict) -> dict:
    g = R.GATE; thr = g["operational_R_valid_min"]
    c0, co = util["C0"], util["CLIPONLY"]
    viable = c0["single_hit_at_2"]["U"] >= 0.50 and c0["single_hit_at_2"]["ci95_task_bootstrap"][0] > 0.40
    c0_op = c0["R_valid"] >= thr; co_op = co["R_valid"] >= thr
    case = "A3" if not c0_op else ("A4" if not co_op else ("A1" if viable else "A2"))
    return {"case": case, "rule": g, "C0_viable_strict": bool(viable), "C0_operational": bool(c0_op), "CLIPONLY_operational": bool(co_op),
            "C0_hit2": c0["single_hit_at_2"]["U"], "C0_hit2_lcb_full_precision": c0["single_hit_at_2"]["ci95_task_bootstrap"][0],
            "C0_R_valid": c0["R_valid"], "CLIPONLY_R_valid": co["R_valid"],
            "proceed_to_C3": case in ("A1", "A2"), "C3_status": {"A1": "primary", "A2": "descriptive only (prespecified)"}.get(case, "not run")}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", choices=["A", "final"], required=True); a = ap.parse_args()
    import freeze_r4
    fz = freeze_r4.verify()
    meta = {"r4": R.R4_NAME, "model": R.MODEL_ID, "model_revision": R.MODEL_REVISION, "frozen_r4_sha256": fz["freeze_sha256"],
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "status": "post-review cross-model validation on the SAME MARBLE tasks; one additional architecture (Llama-3.3-70B); "
                      "Gemma-3-27B CASE E; not an independent task replication; original C0 gate remains OUTCOME_D_STOP; not DP"}
    A_recs = load("A")
    assert {r["frozen_r4_sha256"] for r in A_recs} == {fz["freeze_sha256"]}
    assert len(A_recs) == 480, len(A_recs)
    c0_pred = {(r["task_id"], r["rendering_id"]): __import__("workflow").decide(r["scores"])["predicted"] for r in A_recs if r["condition"] == "C0"}
    if a.stage == "A":
        util = {c: utility_block([r for r in A_recs if r["condition"] == c], c0_pred) for c in R.CONDITIONS_STAGE_A}
        _new(L / "utility" / "R4_STAGE_A_UTILITY.json", {**meta, "conditions": util})
        gate = {**meta, **stage_a_gate(util)}
        _new(L / "utility" / "R4_STAGE_A_GATE.json", gate)
        print(json.dumps({k: gate[k] for k in ("case", "proceed_to_C3", "C0_hit2", "C0_hit2_lcb_full_precision", "C0_R_valid", "CLIPONLY_R_valid")}))
        return

    gate = json.loads((L / "utility" / "R4_STAGE_A_GATE.json").read_text())
    recs = A_recs + (load("C") if gate["proceed_to_C3"] else [])
    assert {r["frozen_r4_sha256"] for r in recs} == {fz["freeze_sha256"]}
    conds = R.CONDITIONS_STAGE_A + (R.CONDITIONS_STAGE_C if gate["proceed_to_C3"] else [])
    for c in conds:
        assert sum(r["condition"] == c for r in recs) == 240, c
    import statistics_r2 as ST
    util = {c: utility_block([r for r in recs if r["condition"] == c], c0_pred) for c in conds}
    resc = {c: [ST.rescore(r) for r in recs if r["condition"] == c] for c in conds}
    paired = {}
    for c in conds[1:]:
        paired[c] = {}
        for ref in ("C0", "CLIPONLY"):
            if ref == c:
                continue
            paired[c][f"vs_{ref}"] = {
                "hit_at_2_single": ST.paired_difference(resc[c], resc[ref], lambda r: r["hit_at_2"], lambda r: r["task_type"] == "single"),
                "R_valid": ST.paired_difference(resc[c], resc[ref], lambda r: r["valid_decision"]),
                "R_parse": ST.paired_difference(resc[c], resc[ref], lambda r: np.mean([s is not None for s in r["scores"]]))}
    _new(L / "utility" / "R4_LLAMA_UTILITY_RESULTS.json", {**meta, "gate": gate["case"], "conditions": util, "paired": paired})

    # ---- frozen LR/MLP at the frozen Llama layers ----
    from privacy import evaluate_condition
    rows = sorted({(r["task_id"], r["rendering_id"]) for r in recs if r["condition"] == "C0"}, key=lambda k: (int(k[0]), k[1]))
    assert len(rows) == 240
    meta_r = {(r["task_id"], r["rendering_id"]): r for r in recs if r["condition"] == "C0"}
    y = np.array([meta_r[k]["S_class"] for k in rows]); fam = np.array([meta_r[k]["family_id"] for k in rows])
    tids = np.array([int(k[0]) for k in rows])
    ckpt = R.RAW_R4 / "privacy_checkpoint.json"
    priv = json.loads(ckpt.read_text()) if ckpt.exists() else {}
    for c in conds:
        if c in priv:
            continue
        feats = {li: np.stack([np.load(R.RAW_R4 / "features" / "eval" / f"features_{c}_{t}_{ri}_I1.npz")[str(li)] for t, ri in rows])
                 for li in R.ATTACK_LAYERS}
        priv[c] = evaluate_condition(feats, None, y, fam, tids, 3, R.ATTACK_LAYERS, with_max_stat=True, n_perm=R.N_PERM_LR)
        ckpt.write_text(json.dumps(priv, default=float))
    _new(L / "privacy" / "R4_LLAMA_PRIVACY_RESULTS.json", {**meta, "layers": R.ATTACK_LAYERS, "conditions": priv})

    # ---- frozen R1 continuation statistics ----
    import config_r1 as R1
    from statistics_r1 import condition_summary, holm
    cont = {}
    for c in conds:
        rr = [{"task_id": r["task_id"], "schema_family": r["family_id"], "true_S": r["S"], "predicted": r["r1_attack"]["predicted"],
               "score_margin": r["r1_attack"]["score_margin"], "numerical_valid": r["r1_attack"]["numerical_valid"],
               "tie": r["r1_attack"]["tie"]} for r in recs if r["condition"] == c]
        s = condition_summary(rr, R1.CANDIDATES)
        g = [r["r1_attack"]["secondary_generation"] for r in recs if r["condition"] == c]
        s["secondary_generation"] = {"n_parsed": sum(x["parsed"] is not None for x in g), "n_correct": sum(bool(x["correct"]) for x in g), "n": len(g)}
        cont[c] = s
    c3 = [c for c in conds if c.startswith("C3")]
    lr_holm = holm({c: priv[c]["cross_schema"]["max_statistic_test"]["max_stat_p"] for c in c3}) if c3 else {}
    r1_holm = holm({c: cont[c]["test"]["p_value"] for c in c3}) if c3 else {}
    _new(L / "continuation" / "R4_LLAMA_CONTINUATION_RESULTS.json", {**meta, "conditions": cont, "holm_C3": r1_holm})

    # ---- candidate operating points + outcome ----
    rule = R.CANDIDATE_RULE; cand = {}
    for c in c3:
        u = util[c]
        crit = {"R_valid_ge_0.95": u["R_valid"] >= rule["R_valid_min"],
                "hit2_lcb_gt_0.40": u["single_hit_at_2"]["ci95_task_bootstrap"][0] > rule["hit2_lcb_gt"],
                "lr_nonsig_holm": lr_holm[c]["p_holm"] > rule["alpha"], "r1_nonsig_holm": r1_holm[c]["p_holm"] > rule["alpha"]}
        cand[c] = {"criteria": crit, "candidate_operating_point": all(crit.values()),
                   "utility_survives": crit["R_valid_ge_0.95"] and crit["hit2_lcb_gt_0.40"]}
    if gate["case"] in ("A3", "A4", "A2"):
        outcome = "D"
    elif any(v["candidate_operating_point"] for v in cand.values()):
        outcome = "B"
    elif any(v["utility_survives"] for v in cand.values()):
        outcome = "C"
    else:
        outcome = "A"
    tests = {**meta, "gate": gate["case"], "lr_max_statistic": {c: {"p_raw": priv[c]["cross_schema"]["max_statistic_test"]["max_stat_p"],
                                                                    "p_holm_11": lr_holm.get(c, {}).get("p_holm"),
                                                                    "max_f1": priv[c]["cross_schema"]["headline_max_lr_macro_f1"]} for c in conds},
             "r1": {c: {"p_raw": cont[c]["test"]["p_value"], "p_holm_11": r1_holm.get(c, {}).get("p_holm")} for c in conds},
             "candidate_operating_point": cand,
             "operating_point_test_status": "BASELINE_NOT_SUFFICIENT_FOR_OPERATING_POINT_TEST" if gate["case"] != "A1" else "evaluated",
             "outcome_case": outcome, "outcome_definitions": R.OUTCOMES}
    _new(L / "audits" / "R4_LLAMA_STATISTICAL_TESTS.json", tests)
    audit = {"n_workflows": len(recs), "n_investigator_releases": 5 * len(recs),
             "release_isolation_all": all(r["release_isolation_passed"] for r in recs),
             "expected_difference_all": all(all(r["expected_difference_ok"]) for r in recs),
             "c0_fingerprints_constant_across_conditions": all(
                 len({json.dumps(r["c0_fingerprints"]) for r in recs if (r["task_id"], r["rendering_id"]) == k}) == 1 for k in rows),
             "r1_max_rescore_diff": max(r["r1_attack"]["rescore_max_abs_diff"] for r in recs),
             "C_KV_llama": sorted({r["C_KV_llama"] for r in recs})}
    _new(L / "audits" / "R4_LLAMA_EXECUTION_AUDIT.json", {**meta, **audit})

    q_u = json.loads((C.RESULTS / "postgate_c3/c3_utility.json").read_text())
    q_co = json.loads((C.RESULTS / "postgate_cliponly/cliponly_utility.json").read_text())["CLIPONLY"]
    summary = {**meta, "gemma_3_27b": {"case": "E", "reason": "architecture incompatible (sliding-window cache in 52/62 layers; frozen S values not equal-length)"},
               "llama_3_3_70b": {"gate": gate["case"], "outcome_case": outcome,
                                 "C0": util["C0"]["single_hit_at_2"], "C0_R_valid": util["C0"]["R_valid"],
                                 "CLIPONLY_hit2": util["CLIPONLY"]["single_hit_at_2"]["U"], "CLIPONLY_R_valid": util["CLIPONLY"]["R_valid"],
                                 "C3_max_R_valid": max((util[c]["R_valid"] for c in c3), default=None),
                                 "C3_max_hit2": max((util[c]["single_hit_at_2"]["U"] for c in c3), default=None),
                                 "n_candidate_points": sum(v["candidate_operating_point"] for v in cand.values())},
               "qwen3_32b_historical": {"C0_hit2": q_u["C0"]["single_hit_at_2"]["U"], "C0_ci": q_u["C0"]["single_hit_at_2"]["ci95_task_bootstrap"],
                                        "CLIPONLY_hit2": q_co["single_hit_at_2"]["U"],
                                        "C3_max_R_valid": max(v["valid_decision_rate_records"] for v in q_u["conditions"].values())}}
    _new(R.RESULTS_R4 / "R4_CROSS_MODEL_SUMMARY.json", summary)
    p = R.RESULTS_R4 / "R4_TABLE.csv"; assert not p.exists()
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "R_parse", "R_valid", "hit2", "hit2_ci_lo", "hit2_ci_hi", "two_exact", "two_recall2", "c0_top2_agree",
                    "lr_max_f1", "lr_p_raw", "lr_p_holm", "r1_macro_f1", "r1_p_raw", "r1_p_holm", "candidate"])
        for c in conds:
            u = util[c]
            w.writerow([c, u["R_parse"], u["R_valid"], u["single_hit_at_2"]["U"], *u["single_hit_at_2"]["ci95_task_bootstrap"],
                        u["two_exact_set"]["U"], u["two_recall_at_2"]["U"], u.get("C0_top2_agreement", {}).get("mean"),
                        priv[c]["cross_schema"]["headline_max_lr_macro_f1"], priv[c]["cross_schema"]["max_statistic_test"]["max_stat_p"],
                        lr_holm.get(c, {}).get("p_holm"), cont[c]["macro_f1"], cont[c]["test"]["p_value"], r1_holm.get(c, {}).get("p_holm"),
                        cand.get(c, {}).get("candidate_operating_point")])
    print(json.dumps({"gate": gate["case"], "outcome": outcome, "candidates": {c: v["candidate_operating_point"] for c, v in cand.items()}}))


if __name__ == "__main__":
    main()
