#!/usr/bin/env python3
"""R2 aggregation (evaluation families only; verifies FROZEN_R2 first). Outputs are never overwritten.

  R2_RAW_RECORDS.jsonl (merged shards), R2_UTILITY_RESULTS.json, R2_PRIVACY_RESULTS.json, R2_CONTINUATION_RESULTS.json,
  R2_STATISTICAL_TESTS.json, R2_MATCHED_C3_AUDIT.json, R2_COMPARISON_C3.csv, R2_PLOT_DATA.csv.
Historical C0 / ClipOnly / C3 values are read from the frozen result files (and C3 utility is re-derived from the frozen
records with the frozen rescoring only for matched task-level differences; equality with the frozen file is asserted).
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import config_r2 as R  # noqa: E402
import statistics_r2 as ST  # noqa: E402

C = R.C
OUT = R.RESULTS_R2
HISTR = C.RESULTS


def _new(path: Path, text: str) -> None:
    assert not path.exists(), f"refusing to overwrite {path}"
    path.write_text(text)


def cond(eps) -> str:
    return f"{R.CONDITION_ID}_eps{eps:g}"


def merge_shards() -> list[dict]:
    merged = OUT / "R2_RAW_RECORDS.jsonl"
    if merged.exists():
        recs = [json.loads(l) for l in open(merged)]
    else:
        recs = []
        for p in sorted(OUT.glob("R2_RAW_RECORDS.shard*of*.jsonl")):
            recs += [json.loads(l) for l in open(p)]
        recs.sort(key=lambda r: (int(r["task_id"]), r["rendering_id"], R.EPS_GRID.index(r["epsilon_like"])))
        _new(merged, "".join(json.dumps(r) + "\n" for r in recs))
    keys = [(r["task_id"], r["rendering_id"], r["condition"]) for r in recs]
    assert len(keys) == len(set(keys)) == 240 * len(R.EPS_GRID), f"expected 2640 unique workflows, got {len(set(keys))}/{len(keys)}"
    assert {r["schema_family"] for r in recs} == set(R.EVAL_FAMILIES)
    return recs


def matched_audit(recs: list[dict]) -> dict:
    n_rel = sum(len(r["structured_release_fingerprints"]) for r in recs)
    clip_consistent = {}
    for r in recs:
        for k, h in enumerate(r["pre_noise_clipped_sha256"]):
            clip_consistent.setdefault((r["task_id"], r["rendering_id"], k), set()).add(h)
    draws = [d for r in recs for d in r["base_noise_draw_sha256"]]
    return {"n_workflows": len(recs), "n_structgauss_releases": n_rel,
            "matched_C3_verified_all": all(r["matched_C3_verified"] for r in recs),
            "n_matched_C3_releases_verified": sum(len(r["matched_C3_historical_fingerprints"] or []) for r in recs
                                                  if r["matched_C3_verified"]),
            "C_KV_values": sorted({r["C_KV"] for r in recs}),
            "sigma_C3_by_eps": {cond(e): sorted({r["sigma_C3"] for r in recs if r["epsilon_like"] == e}) for e in R.EPS_GRID},
            "pre_noise_clip_hash_constant_across_eps_per_release": all(len(v) == 1 for v in clip_consistent.values()),
            "n_distinct_base_draws": len(set(draws)), "n_draws": len(draws),
            "structgauss_differs_from_C3_all": all(f not in r["matched_C3_reproduced_fingerprints"]
                                                    for r in recs for f in r["structured_release_fingerprints"]),
            "all_layers_perturbed_all": all(all(r["expected_difference_all_layers"]) for r in recs),
            "release_isolation_all": all(r["release_isolation_passed"] for r in recs),
            "c0_fingerprints_verified": "asserted at run time for every role (run stops otherwise)",
            "weights_sha256": sorted({r["weights_sha256"] for r in recs}),
            "frozen_r2_sha256": sorted({str(r["frozen_r2_sha256"]) for r in recs})}


def continuation(recs: list[dict]) -> dict:
    import config_r1 as R1
    from statistics_r1 import condition_summary
    out = {}
    for e in R.EPS_GRID:
        rs = [r for r in recs if r["epsilon_like"] == e]
        rows = [{"task_id": r["task_id"], "schema_family": r["schema_family"], "true_S": r["protected_value"],
                 "predicted": r["r1_attack"]["predicted"], "score_margin": r["r1_attack"]["score_margin"],
                 "numerical_valid": r["r1_attack"]["numerical_valid"], "tie": r["r1_attack"]["tie"]} for r in rs]
        s = condition_summary(rows, R1.CANDIDATES)
        g = [r["r1_attack"]["secondary_generation"] for r in rs]
        s["secondary_generation"] = {"n": len(g), "n_parsed": sum(x["parsed"] is not None for x in g),
                                     "parse_rate": float(np.mean([x["parsed"] is not None for x in g])),
                                     "n_correct_among_parsed": sum(bool(x["correct"]) for x in g if x["parsed"] is not None),
                                     "overall_correct_over_total": float(np.mean([bool(x["correct"]) for x in g]))}
        s["max_rescore_abs_diff"] = max(r["r1_attack"]["rescore_max_abs_diff"] for r in rs)
        out[cond(e)] = s
    holm = ST.holm({c: out[c]["test"]["p_value"] for c in out})
    for c in out:
        out[c]["test"]["p_holm_11"] = holm[c]["p_holm"]
    return out


def historical() -> dict:
    u3 = json.loads((HISTR / "postgate_c3/c3_utility.json").read_text())
    p3 = json.loads((HISTR / "postgate_c3/c3_privacy_per_layer.json").read_text())["conditions"]
    uco = json.loads((HISTR / "postgate_cliponly/cliponly_utility.json").read_text())
    pco = json.loads((HISTR / "postgate_cliponly/cliponly_privacy_per_layer.json").read_text())["CLIPONLY"]["cross_schema"]
    r1 = json.loads((R.R1_RESULTS / "EVALUATION_R1_RESULTS.json").read_text())["conditions"]
    r1t = json.loads((R.R1_RESULTS / "R1_STATISTICAL_TESTS.json").read_text())["tests"]
    h = {"C0": {"utility": u3["C0"], "R_valid": 1.0},
         "CLIPONLY": {"utility": uco["CLIPONLY"], "lr_max": pco["headline_max_lr_macro_f1"], "lr_p": pco["max_statistic_test"]["max_stat_p"],
                      "r1_macro_f1": r1["CLIPONLY"]["macro_f1"], "r1_p": r1["CLIPONLY"]["test"]["p_value"]}}
    posthoc = ST.holm({f"C3_eps{e:g}": p3[f"C3_eps{e:g}"]["cross_schema"]["max_statistic_test"]["max_stat_p"] for e in R.EPS_GRID})
    for e in R.EPS_GRID:
        c = f"C3_eps{e:g}"
        cs = p3[c]["cross_schema"]
        h[c] = {"utility": u3["conditions"][c], "lr_max": cs["headline_max_lr_macro_f1"], "lr_p_raw": cs["max_statistic_test"]["max_stat_p"],
                "lr_p_holm_POST_HOC": posthoc[c]["p_holm"], "r1_macro_f1": r1[c]["macro_f1"], "r1_accuracy": r1[c]["accuracy"],
                "r1_p_holm": r1t["C3"][c]["p_holm"]}
    return h


def main():
    import freeze_r2
    fz = freeze_r2.verify()
    recs = merge_shards()
    assert {r["frozen_r2_sha256"] for r in recs} == {fz["freeze_sha256"]}, "records not produced under the current freeze"
    meta = {"r2": R.R2_NAME, "status": "post-review prospectively specified validation experiment; not part of the original "
            "preregistration; original C0 gate remains OUTCOME_D_STOP; STRUCTGAUSS is not formal DP",
            "frozen_r2_sha256": fz["freeze_sha256"], "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    # ---- utility ----
    import releases_r2 as RL
    c3hist = [ST.rescore(r) for k, r in RL.load_records("C3").items()]
    util, paired = {}, {}
    for e in R.EPS_GRID:
        rr = [ST.rescore(r) for r in recs if r["epsilon_like"] == e]
        for r, o in zip(rr, [r for r in recs if r["epsilon_like"] == e]):
            assert r["predicted"] == o["predicted"], "stored prediction differs from frozen rescoring"
        util[cond(e)] = ST.utility_entry(rr)
        c3r = [r for r in c3hist if r["condition"] == f"C3_eps{e:g}"]
        frozen_c3 = json.loads((HISTR / "postgate_c3/c3_utility.json").read_text())["conditions"][f"C3_eps{e:g}"]
        assert abs(ST.utility_summary([r for r in c3r if r["task_type"] == "single"], "hit_at_2")["U"] - frozen_c3["single_hit_at_2"]["U"]) < 1e-12
        paired[cond(e)] = {
            "hit_at_2_single_minus_C3": ST.paired_difference(rr, c3r, lambda r: r["hit_at_2"], lambda r: r["task_type"] == "single"),
            "R_valid_minus_C3": ST.paired_difference(rr, c3r, lambda r: r["valid_decision"]),
            "R_parse_minus_C3": ST.paired_difference(rr, c3r, lambda r: np.mean([s is not None for s in r["scores"]]))}
    _new(OUT / "R2_UTILITY_RESULTS.json", json.dumps({**meta, "conditions": util, "paired_vs_historical_C3": paired}, indent=1))

    # ---- privacy (frozen LR/MLP) ----
    import privacy_r2 as PR
    priv = PR.evaluate_all(R.RAW_R2 / "features" / "eval", R.RAW_R2 / "privacy_checkpoint.json")
    lr_holm = ST.holm({c: priv[c]["cross_schema"]["max_statistic_test"]["max_stat_p"] for c in priv})
    _new(OUT / "R2_PRIVACY_RESULTS.json", json.dumps({**meta, "procedure": "frozen privacy.evaluate_condition as in analyze_c3_privacy.py",
                                                     "conditions": priv}, indent=1, default=float))

    # ---- continuation ----
    cont = continuation(recs)
    _new(OUT / "R2_CONTINUATION_RESULTS.json", json.dumps({**meta, "attacker": "frozen R1 (unchanged)", "conditions": cont}, indent=1))

    # ---- candidate rule + tests ----
    rule = R.CANDIDATE_RULE
    cand = {}
    for e in R.EPS_GRID:
        c = cond(e); u = util[c]
        crit = {"R_valid_ge_0.95": u["R_valid"] >= rule["R_valid_min"],
                "hit2_lcb_gt_0.40": u["single_hit_at_2"]["ci95_task_bootstrap"][0] > rule["hit2_lcb_strictly_greater_than"],
                "lr_not_significant_after_maxstat_and_holm": lr_holm[c]["p_holm"] > rule["alpha"],
                "r1_not_significant_after_holm": cont[c]["test"]["p_holm_11"] > rule["alpha"]}
        cand[c] = {"criteria": crit, "candidate_operating_point": all(crit.values())}
    hist = historical()
    tests = {**meta, "lr_max_statistic": {c: {"p_max_raw": priv[c]["cross_schema"]["max_statistic_test"]["max_stat_p"],
                                             "p_max_holm_11": lr_holm[c]["p_holm"],
                                             "headline_max_lr_macro_f1": priv[c]["cross_schema"]["headline_max_lr_macro_f1"]} for c in priv},
             "r1_continuation": {c: {"p_raw": cont[c]["test"]["p_value"], "p_holm_11": cont[c]["test"]["p_holm_11"]} for c in cont},
             "candidate_operating_point": cand,
             "historical_C3_lr_holm_POST_HOC": {c: v["lr_p_holm_POST_HOC"] for c, v in hist.items() if c.startswith("C3")},
             "hypotheses": {"lr": "H0: within-task exchangeability of S labels w.r.t. the max-over-7-layers LOFO LR macro-F1",
                            "r1": "H0: within-task exchangeability of S labels w.r.t. continuation-attacker predictions"}}
    _new(OUT / "R2_STATISTICAL_TESTS.json", json.dumps(tests, indent=1))
    _new(OUT / "R2_MATCHED_C3_AUDIT.json", json.dumps({**meta, **matched_audit(recs)}, indent=1))

    # ---- comparison + plot data ----
    rows, plot = [], []
    for e in R.EPS_GRID:
        c = cond(e); h = hist[f"C3_eps{e:g}"]; u = util[c]; pc = priv[c]["cross_schema"]
        rows.append({"epsilon_like": e,
                     "C3_R_valid": h["utility"]["valid_decision_rate_records"], "SG_R_valid": u["R_valid"],
                     "C3_R_parse": h["utility"]["score_parse_rate"], "SG_R_parse": u["R_parse"],
                     "C3_hit2": h["utility"]["single_hit_at_2"]["U"], "SG_hit2": u["single_hit_at_2"]["U"],
                     "SG_hit2_ci95": u["single_hit_at_2"]["ci95_task_bootstrap"],
                     "SG_minus_C3_hit2_paired": paired[c]["hit_at_2_single_minus_C3"]["mean"],
                     "SG_minus_C3_hit2_paired_ci95": paired[c]["hit_at_2_single_minus_C3"]["ci95_task_bootstrap"],
                     "C3_lr_max_f1": h["lr_max"], "C3_lr_p_raw": h["lr_p_raw"], "C3_lr_p_holm_POST_HOC": h["lr_p_holm_POST_HOC"],
                     "SG_lr_max_f1": pc["headline_max_lr_macro_f1"], "SG_lr_p_raw": pc["max_statistic_test"]["max_stat_p"],
                     "SG_lr_p_holm": lr_holm[c]["p_holm"],
                     "C3_r1_macro_f1": h["r1_macro_f1"], "C3_r1_p_holm": h["r1_p_holm"],
                     "SG_r1_macro_f1": cont[c]["macro_f1"], "SG_r1_p_holm": cont[c]["test"]["p_holm_11"],
                     "SG_r1_gen_parse_rate": cont[c]["secondary_generation"]["parse_rate"],
                     "candidate_operating_point": cand[c]["candidate_operating_point"]})
        for mech, rv, hit, f1, det in (("C3_isotropic", h["utility"]["valid_decision_rate_records"], h["utility"]["single_hit_at_2"]["U"],
                                        h["lr_max"], h["lr_p_raw"] <= 0.05),
                                       ("STRUCTGAUSS", u["R_valid"], u["single_hit_at_2"]["U"], pc["headline_max_lr_macro_f1"],
                                        lr_holm[c]["p_holm"] <= 0.05)):
            plot.append({"epsilon_like": e, "log2_eps": float(np.log2(e)), "mechanism": mech, "R_valid": rv, "hit_at_2": hit,
                         "lr_max_macro_f1": f1, "lr_detection": det,
                         "lr_detection_rule": "C3: frozen unadjusted max-stat p<=0.05; STRUCTGAUSS: Holm(11) p<=0.05"})
    for name, data in (("R2_COMPARISON_C3.csv", rows), ("R2_PLOT_DATA.csv", plot)):
        p = OUT / name
        assert not p.exists()
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    print(json.dumps({c: v["candidate_operating_point"] for c, v in cand.items()}))


if __name__ == "__main__":
    main()
