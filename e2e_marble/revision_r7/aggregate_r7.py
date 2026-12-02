#!/usr/bin/env python3
"""R7 aggregation (evaluation families only; verifies FROZEN_R7 first). Outputs are never overwritten.

  RAW: R7_EVAL_RECORDS.jsonl (merged shards, on /data)   RESULTS: R7_UTILITY_RESULTS.json, R7_PRIVACY_RESULTS.json,
  R7_CONTINUATION_RESULTS.json, R7_STATISTICAL_TESTS.json, R7_NUMERICAL_DIAGNOSTICS.json, R7_PROVENANCE_AUDIT.json,
  R7_SUMMARY.csv.
  --dev-summary  descriptive development summary (utility + diagnostics only) -> R7_DEV_SUMMARY.json
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import config_r7 as R  # noqa: E402
import statistics_r7 as ST  # noqa: E402

C = R.C
OUT = R.RESULTS_R7
RAWREC = R.RAW_R7 / "records"


def _new(path: Path, text: str) -> None:
    assert not path.exists(), f"refusing to overwrite {path}"
    path.write_text(text)


def merge_shards(settings: list[dict]) -> list[dict]:
    merged = RAWREC / "R7_EVAL_RECORDS.jsonl"
    if merged.exists():
        recs = [json.loads(l) for l in open(merged)]
    else:
        recs = []
        for p in sorted(RAWREC.glob("R7_EVAL_RECORDS.shard*of*.jsonl")):
            recs += [json.loads(l) for l in open(p)]
        order = {s["id"]: i for i, s in enumerate(settings)}
        recs.sort(key=lambda r: (int(r["task_id"]), r["rendering_id"], order[r["setting"]], r["replicate"]))
        _new(merged, "".join(json.dumps(r) + "\n" for r in recs))
    keys = [(r["task_id"], r["rendering_id"], r["setting"], r["replicate"]) for r in recs]
    n_expected = 240 * sum(len(s["replicates"]) for s in settings)
    assert len(keys) == len(set(keys)) == n_expected, f"expected {n_expected} unique workflows, got {len(set(keys))}/{len(keys)}"
    assert {r["schema_family"] for r in recs} == set(R.EVAL_FAMILIES)
    return recs


def provenance(recs: list[dict], settings: list[dict]) -> dict:
    seeds = {}
    for r in recs:
        if r["setting_kind"] == "cliponly":
            continue
        for k, sd in enumerate(r["base_seeds"]):
            seeds.setdefault((r["task_id"], r["rendering_id"], k, r["replicate"]), set()).add(sd)
    unit_seeds = [next(iter(v)) for v in seeds.values()]
    return {"n_workflows": len(recs),
            "base_draw_shared_across_settings_within_replicate": all(len(v) == 1 for v in seeds.values()),
            "n_distinct_seeds": len(set(unit_seeds)), "n_seed_units": len(unit_seeds),
            "cliponly_matches_historical_all": all(all(x is True for x in r["historical_fingerprint_match"])
                                                   for r in recs if r["setting_kind"] == "cliponly"),
            "endpoint_rep0_matches_historical_C3_eps8192_all": all(all(x is True for x in r["historical_fingerprint_match"])
                                                                   for r in recs if r["setting_kind"] == "historical_endpoint" and r["replicate"] == 0),
            "release_isolation_all": all(r["release_isolation_passed"] for r in recs),
            "n_releases_equal_to_c0": int(sum(sum(r["release_equals_c0"]) for r in recs)),
            "sigma_by_setting": {s["id"]: sorted({r["sigma_repr"] for r in recs if r["setting"] == s["id"]}) for s in settings},
            "frozen_r7_sha256": sorted({str(r["frozen_r7_sha256"]) for r in recs})}


def continuation(recs, settings) -> dict:
    import config_r1 as R1
    out = {}
    for s in settings:
        by_rep = {}
        for rep in s["replicates"]:
            by_rep[rep] = [{"task_id": r["task_id"], "schema_family": r["schema_family"], "true_S": r["protected_value"],
                            "predicted": r["r1_attack"]["predicted"], "score_margin": r["r1_attack"]["score_margin"],
                            "numerical_valid": r["r1_attack"]["numerical_valid"], "tie": r["r1_attack"]["tie"]}
                           for r in recs if r["setting"] == s["id"] and r["replicate"] == rep]
        res = ST.r1_combined(by_rep, R1.CANDIDATES)
        from statistics_r1 import condition_summary
        res["per_replicate_frozen_condition_summary"] = {str(k): condition_summary(v, R1.CANDIDATES) for k, v in by_rep.items()}
        g = [r["r1_attack"]["secondary_generation"] for r in recs if r["setting"] == s["id"]]
        res["secondary_generation"] = {"n": len(g), "parse_rate": float(np.mean([x["parsed"] is not None for x in g])),
                                       "overall_correct_over_total": float(np.mean([bool(x["correct"]) for x in g]))}
        out[s["id"]] = res
    return out


def dev_summary() -> None:
    recs = [json.loads(l) for l in open(RAWREC / "R7_DEV_RECORDS.jsonl")]
    ids = sorted({r["setting"] for r in recs}, key=lambda i: next(r["rho"] for r in recs if r["setting"] == i))
    out = {"status": "DEVELOPMENT, descriptive only; the only decision taken from these records is the prespecified "
                     "R_valid-based grid refinement", "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "settings": {}}
    for sid in ids:
        rr = [ST.rescore(r) for r in recs if r["setting"] == sid]
        nrep = len({r["replicate"] for r in rr})
        out["settings"][sid] = {"rho": rr[0]["rho"], "sigma": rr[0]["sigma"], "utility": ST.utility_entry(rr, 20, nrep),
                                "diagnostics": ST.diagnostics_summary(rr)}
    p = OUT / "R7_DEV_SUMMARY.json"
    if p.exists():                                         # second dev pass after refinement gets its own file
        p = OUT / "R7_DEV_SUMMARY_after_refinement.json"
    _new(p, json.dumps(out, indent=1))
    print("wrote", p)


def main():
    import freeze_r7
    fz = freeze_r7.verify()
    settings = R.settings_from_grid(fz["final_rho_grid"])
    nz = [s for s in settings if s["kind"] != "cliponly"]
    recs = merge_shards(settings)
    assert {r["frozen_r7_sha256"] for r in recs} == {fz["freeze_sha256"]}, "records not produced under the current freeze"
    meta = {"r7": R.R7_NAME, "status": "post-review follow-up on the previously evaluated population; not an independent "
            "replication; not part of the original preregistration; original C0 gate remains OUTCOME_D_STOP; not DP",
            "frozen_r7_sha256": fz["freeze_sha256"], "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "eval_records_sha256": hashlib.sha256((RAWREC / "R7_EVAL_RECORDS.jsonl").read_bytes()).hexdigest()}

    rs = {s["id"]: [ST.rescore(r) for r in recs if r["setting"] == s["id"]] for s in settings}
    for s in settings:
        for a, o in zip(rs[s["id"]], [r for r in recs if r["setting"] == s["id"]]):
            assert a["predicted"] == o["predicted"], "stored prediction differs from frozen rescoring"
    util = {s["id"]: ST.utility_entry(rs[s["id"]], 80, len(s["replicates"])) for s in settings}
    ref = rs[settings[0]["id"]]
    paired = {s["id"]: {"hit_at_2_single_minus_rho0": ST.paired_vs_reference(rs[s["id"]], ref, lambda r: r["hit_at_2"], lambda r: r["task_type"] == "single"),
                        "R_valid_minus_rho0": ST.paired_vs_reference(rs[s["id"]], ref, lambda r: r["valid_decision"])} for s in nz}
    _new(OUT / "R7_UTILITY_RESULTS.json", json.dumps({**meta, "conditions": util, "paired_vs_rho0": paired}, indent=1))

    import privacy_r7 as PR
    priv = PR.evaluate_all(settings, R.RAW_R7 / "features" / "eval", R.RAW_R7 / "privacy_checkpoint.json")
    _new(OUT / "R7_PRIVACY_RESULTS.json", json.dumps({**meta, "conditions": priv}, indent=1, default=float))
    cont = continuation(recs, settings)
    _new(OUT / "R7_CONTINUATION_RESULTS.json", json.dumps({**meta, "attacker": "frozen R1 (unchanged)", "conditions": cont}, indent=1))

    lr_h = ST.holm({s["id"]: priv[s["id"]]["combined"]["max_stat_p"] for s in nz})
    r1_h = ST.holm({s["id"]: cont[s["id"]]["p_value"] for s in nz})
    lr_rep_h = ST.holm({f"{s['id']}|rep{k}": v["cross_schema"]["max_statistic_test"]["max_stat_p"]
                        for s in nz for k, v in priv[s["id"]]["per_replicate_frozen_evaluate_condition"].items()})
    r1_rep_h = ST.holm({f"{s['id']}|rep{k}": v["test"]["p_value"]
                        for s in nz for k, v in cont[s["id"]]["per_replicate_frozen_condition_summary"].items()})
    cand = {s["id"]: ST.candidate(util[s["id"]], lr_h[s["id"]]["p_holm"], r1_h[s["id"]]["p_holm"]) for s in nz}
    ref_id = settings[0]["id"]
    tests = {**meta, "family_K": len(nz),
             "lr_primary": {k: {**v, "T": priv[k]["combined"]["T_max_over_layers_of_replicate_mean_lr_macro_f1"]} for k, v in lr_h.items()},
             "r1_primary": {k: {**v, "replicate_mean_macro_f1": cont[k]["replicate_mean_macro_f1"]} for k, v in r1_h.items()},
             "rho0_reference_unadjusted": {"lr_p": priv[ref_id]["combined"]["max_stat_p"], "r1_p": cont[ref_id]["p_value"]},
             "per_replicate_secondary_holm_over_all_replicate_tests": {"lr": lr_rep_h, "r1": r1_rep_h},
             "candidate_operating_point": cand}
    _new(OUT / "R7_STATISTICAL_TESTS.json", json.dumps(tests, indent=1))
    _new(OUT / "R7_NUMERICAL_DIAGNOSTICS.json", json.dumps({**meta, "settings": {s["id"]: ST.diagnostics_summary(rs[s["id"]]) for s in settings}}, indent=1))
    _new(OUT / "R7_PROVENANCE_AUDIT.json", json.dumps({**meta, **provenance(recs, settings)}, indent=1))

    rows = []
    for s in settings:
        u = util[s["id"]]; pc = priv[s["id"]]["combined"]; c = cont[s["id"]]
        rows.append({"setting": s["id"], "rho": repr(s["rho"]), "sigma": repr(s["sigma"]), "n_replicates": len(s["replicates"]),
                     "R_parse": u["R_parse"], "R_valid": u["R_valid"], "hit2": u["single_hit_at_2"]["U"],
                     "hit2_ci95": u["single_hit_at_2"]["ci95_task_bootstrap"], "two_exact_set": u["two_exact_set"]["U"],
                     "two_recall_at_2": u["two_recall_at_2"]["U"],
                     "lr_T": pc["T_max_over_layers_of_replicate_mean_lr_macro_f1"], "lr_null_q95": pc["null_q95"],
                     "lr_p": pc["max_stat_p"], "lr_p_holm": lr_h.get(s["id"], {}).get("p_holm"),
                     "r1_macro_f1": c["replicate_mean_macro_f1"], "r1_ci95": c["ci95_task_bootstrap_macro_f1"],
                     "r1_accuracy": c["replicate_mean_accuracy"], "r1_p": c["p_value"], "r1_p_holm": r1_h.get(s["id"], {}).get("p_holm"),
                     "candidate_operating_point": cand.get(s["id"], {}).get("candidate_operating_point")})
    p = OUT / "R7_SUMMARY.csv"
    assert not p.exists()
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(json.dumps({k: v["candidate_operating_point"] for k, v in cand.items()}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--dev-summary", action="store_true"); a = ap.parse_args()
    dev_summary() if a.dev_summary else main()
