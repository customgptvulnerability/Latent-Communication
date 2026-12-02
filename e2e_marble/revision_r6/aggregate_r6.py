#!/usr/bin/env python3
"""R6 aggregation (verifies FROZEN_R6 first; never overwrites). Frozen machinery only:
utility via statistics_r2 (mirror of analyze_c3_utility.py: workflow.decide + utility.utility_summary, 10000 task
bootstraps seed 42), paired task differences via statistics_r2.paired_difference; LR/MLP via privacy.evaluate_condition
(one consistency recomputation for D32 against the frozen historical C2_eps16 result + per-depth descriptive values);
continuation via statistics_r1.condition_summary + statistics_r1.holm over {D40, D48, D56}."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import config_r6 as R  # noqa: E402

C = R.C
RES = R.OUT / "results"


def _new(name, obj):
    p = RES / name
    assert not p.exists(), f"refusing to overwrite {p}"
    RES.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1, default=float))


def load():
    recs, cont = {}, {}
    for c in R.CONDS:
        recs[c] = [json.loads(l) for l in open(R.OUT / "records" / f"r6_{c.lower()}.jsonl")]
        cont[c] = [json.loads(l) for l in open(R.OUT / "continuation" / f"r6_cont_{c.lower()}.jsonl")]
        assert len(recs[c]) == len(cont[c]) == 240, (c, len(recs[c]), len(cont[c]))
        assert len({(r["task_id"], r["rendering_id"]) for r in recs[c]}) == 240
    return recs, cont


def landmarks(util):
    out = {}
    rules = {"FIRST_VALID": lambda u: u["R_valid"] > 0, "FIRST_HIGH_VALID": lambda u: u["R_valid"] >= 0.95,
             "FIRST_C0_AGREEMENT": lambda u: u["C0_top2_agreement"]["mean"] >= 0.95,
             "FIRST_NONZERO_HIT2": lambda u: u["single_hit_at_2"]["U"] > 0}
    for name, f in rules.items():
        hit = [c for c in R.CONDS if f(util[c])]
        out[name] = hit[0] if hit else "none (not even D64)"
    return out


def main():
    import freeze_r6
    fz = freeze_r6.verify()
    import statistics_r2 as ST
    recs, cont = load()
    for c in R.CONDS:
        assert {r["frozen_r6_sha256"] for r in recs[c] + cont[c]} == {fz["freeze_sha256"]}
    meta = {"r6": R.R6_NAME, "frozen_r6_sha256": fz["freeze_sha256"], "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "status": "post-review block-level mechanistic diagnostic; progressive restoration from a fixed full-stack C3(eps=16) "
                      "release; not a defence, not an operating-point test; original C0 gate remains OUTCOME_D_STOP"}

    # ---- invariants ----
    inv = {c: {"definition_ok_all": all(all(r["definition_ok"]) for r in recs[c]),
               "isolation_all": all(r["release_isolation_passed"] for r in recs[c]),
               "feature_sources": sorted({json.dumps(r["i1_feature_source_by_layer"], sort_keys=True) for r in recs[c]}),
               "endpoint_decision_replay_equal": (None if c not in ("D32", "D64") else sum(bool(r["endpoint_decision_replay_equal"]) for r in recs[c])),
               "endpoint_r1_replay_equal": (None if c not in ("D32", "D64") else sum(bool(x["endpoint_r1_replay_equal"]) for x in cont[c])),
               "D32_eq_hist_C2_fp": (sum(r["release_fingerprints"] == r["c2_fingerprints"] for r in recs[c]) if c == "D32" else None),
               "D64_eq_hist_C0_fp": (sum(r["release_fingerprints"] == r["c0_fingerprints"] for r in recs[c]) if c == "D64" else None),
               "device": sorted({r["device"] for r in recs[c]})} for c in R.CONDS}
    core_ok = all(v["definition_ok_all"] and v["isolation_all"] for v in inv.values()) and \
        inv["D32"]["D32_eq_hist_C2_fp"] == 240 and inv["D64"]["D64_eq_hist_C0_fp"] == 240
    assert core_ok, "core invariant failed: aggregation stopped"
    _new("R6_INVARIANT_RUN_AUDIT.json", {**meta, "core_invariants_passed": core_ok, "per_condition": inv})

    # ---- utility ----
    resc = {c: [ST.rescore(r) for r in recs[c]] for c in R.CONDS}
    for c in R.CONDS:
        for r in resc[c]:
            r["C0_top2_match"] = next(x["C0_top2_match"] for x in recs[c] if (x["task_id"], x["rendering_id"]) == (r["task_id"], r["rendering_id"]))
    util = {c: ST.utility_entry(resc[c]) for c in R.CONDS}
    for c in R.CONDS:
        util[c]["n_protocol_valid_scores"] = sum(s is not None for r in recs[c] for s in r["scores"])
        util[c]["n_invalid_decisions"] = sum(not r["valid_decision"] for r in recs[c])
    lm = landmarks(util)
    _new("R6_UTILITY_RESULTS.json", {**meta, "conditions": util, "landmarks": lm})

    metrics = {"R_valid": (lambda r: r["valid_decision"], None),
               "hit_at_2_single": (lambda r: r["hit_at_2"], lambda r: r["task_type"] == "single"),
               "two_exact_set": (lambda r: r["exact_set"], lambda r: r["task_type"] == "two"),
               "two_recall_at_2": (lambda r: r["recall_at_2"], lambda r: r["task_type"] == "two"),
               "C0_top2_agreement": (lambda r: r["C0_top2_match"], None)}
    pairs = {"adjacent": [("D40", "D32"), ("D48", "D40"), ("D56", "D48"), ("D64", "D56")],
             "vs_D32": [("D40", "D32"), ("D48", "D32"), ("D56", "D32"), ("D64", "D32")],
             "vs_D64": [("D32", "D64"), ("D40", "D64"), ("D48", "D64"), ("D56", "D64")]}
    paired = {fam: {f"{a}-{b}": {m: ST.paired_difference(resc[a], resc[b], fn, sub) for m, (fn, sub) in metrics.items()}
                    for a, b in lst} for fam, lst in pairs.items()}
    _new("R6_PAIRED_RESULTS.json", {**meta, "paired_task_bootstrap": "statistics_r2.paired_difference, 10000 resamples, seed 42", "paired": paired})

    # ---- representation ----
    from privacy import evaluate_condition
    import privacy_r2 as PR
    rows, y, fam, tids, K = PR.rows_and_labels()
    priv = {}
    for c in R.CONDS:
        feats = {li: np.stack([np.load(R.RAW_R6 / "features" / f"features_{c}_{t}_{ri}_I1.npz")[str(li)] for t, ri in rows]) for li in C.PRIMARY_LAYERS}
        priv[c] = evaluate_condition(feats, None, y, fam, tids, K, list(C.PRIMARY_LAYERS), with_max_stat=(c == "D32"), n_perm=C.N_PERM)
    hist = json.loads((C.RESULTS / "postgate_c2" / "c2_privacy_per_layer.json").read_text())["conditions"]["C2_eps16"]
    consistency = json.dumps(json.loads(json.dumps(priv["D32"], default=float)), sort_keys=True) == json.dumps(hist, sort_keys=True)
    lower_identical = all(priv[c]["cross_schema"]["per_layer"][str(l)] == priv["D32"]["cross_schema"]["per_layer"][str(l)]
                          for c in R.CONDS for l in R.LOWER_ATTACKED)
    upper = {c: {str(l): {"source": ("C0" if l < int(c[1:]) else "C2"), "lr_macro_f1": priv[c]["cross_schema"]["per_layer"][str(l)]["lr"]["macro_f1"],
                          "mlp_macro_f1": priv[c]["cross_schema"]["per_layer"][str(l)]["mlp"]["macro_f1"]} for l in R.UPPER_ATTACKED} for c in R.CONDS}
    _new("R6_REPRESENTATION_RESULTS.json", {**meta, "lower_layer_invariant": {"layers": R.LOWER_ATTACKED, "byte_identical_features_all_depths":
                                            all(r["i1_feature_source_by_layer"][str(l)] == "C0" for c in R.CONDS for r in recs[c] for l in R.LOWER_ATTACKED),
                                            "per_layer_probe_values_identical_across_depths": lower_identical},
                                            "D32_consistency_recomputation_equals_frozen_historical_C2_eps16": consistency,
                                            "D32_max_statistic": priv["D32"]["cross_schema"]["max_statistic_test"],
                                            "upper_layer_descriptive": upper,
                                            "note": "five depths are not five independent tests of the lower-layer path; upper-layer values descriptive, no new criterion",
                                            "full_per_depth": priv})

    # ---- continuation ----
    import config_r1 as R1
    from statistics_r1 import condition_summary, holm
    cs = {}
    for c in R.CONDS:
        rows_c = [{"task_id": x["task_id"], "schema_family": x["schema_family"], "true_S": x["true_S"], "predicted": x["predicted"],
                   "score_margin": x["score_margin"], "numerical_valid": x["numerical_valid"], "tie": x["tie"]} for x in cont[c]]
        s = condition_summary(rows_c, R1.CANDIDATES)
        g = [x["secondary_generation"] for x in cont[c]]
        s["greedy"] = {"n_parsed": sum(x["parsed"] is not None for x in g), "n_correct": sum(bool(x["correct"]) for x in g), "n": len(g)}
        s["max_rescore_abs_diff"] = max(x["rescore_max_abs_diff"] for x in cont[c])
        cs[c] = s
    h = holm({c: cs[c]["test"]["p_value"] for c in R.HOLM_FAMILY})
    _new("R6_CONTINUATION_RESULTS.json", {**meta, "conditions": cs, "holm_family": R.HOLM_FAMILY, "holm": h})
    _new("R6_STATISTICAL_TESTS.json", {**meta, "continuation_holm": h,
                                         "continuation_raw_p": {c: cs[c]["test"]["p_value"] for c in R.CONDS},
                                         "D32_lr_max_statistic_p": priv["D32"]["cross_schema"]["max_statistic_test"]["max_stat_p"],
                                         "note": "D32/D64 are endpoint controls (unadjusted); no utility hypothesis test; landmarks descriptive"})
    summ = {**meta, "landmarks": lm,
            "utility_curve": {c: {"R_parse": util[c]["R_parse"], "R_valid": util[c]["R_valid"], "hit2": util[c]["single_hit_at_2"]["U"],
                                  "hit2_ci": util[c]["single_hit_at_2"]["ci95_task_bootstrap"], "exact_set": util[c]["two_exact_set"]["U"],
                                  "recall2": util[c]["two_recall_at_2"]["U"], "c0_agree": util[c]["C0_top2_agreement"]["mean"]} for c in R.CONDS},
            "continuation_curve": {c: {"accuracy": cs[c]["accuracy"], "macro_f1": cs[c]["macro_f1"], "p_raw": cs[c]["test"]["p_value"],
                                       "p_holm": h.get(c, {}).get("p_holm")} for c in R.CONDS}}
    _new("R6_SUMMARY.json", summ)
    print(json.dumps({"landmarks": lm, "utility": {c: (round(v["R_valid"], 3), round(v["hit2"], 3), round(v["c0_agree"], 3)) for c, v in summ["utility_curve"].items()},
                      "cont": {c: (round(v["accuracy"], 3), v["p_raw"], v["p_holm"]) for c, v in summ["continuation_curve"].items()}}))


if __name__ == "__main__":
    main()
