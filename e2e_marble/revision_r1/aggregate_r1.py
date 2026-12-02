#!/usr/bin/env python3
"""R1 aggregation: per-condition metrics, CIs, permutation tests, Holm (C2 and C3 families separately), invariant summary,
secondary-generation summary, and the matched comparison with the frozen LR/MLP results (read-only).

  --phase dev   -> DEVELOPMENT_R1_RESULTS.json
  --phase eval  -> EVALUATION_R1_RESULTS.json, R1_STATISTICAL_TESTS.json, R1_COMPARISON_EXISTING_ATTACKS.csv
Outputs are never overwritten.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import config_r1 as R  # noqa: E402
import statistics_r1 as ST  # noqa: E402

OUT = R.RESULTS_R1
HIST = R.C.RESULTS


def _write_new(path: Path, text: str) -> None:
    assert not path.exists(), f"refusing to overwrite {path}"
    path.write_text(text)


def load(phase: str) -> list[dict]:
    f = OUT / ("R1_RAW_RECORDS.jsonl" if phase == "eval" else "R1_DEV_RAW_RECORDS.jsonl")
    recs = [r for r in map(json.loads, open(f)) if r["phase"] == phase]
    keys = [(r["task_id"], r["rendering_id"], r["condition"], r["suffix_id"]) for r in recs]
    assert len(keys) == len(set(keys)), "duplicate records"
    return recs


def invariants(recs: list[dict], phase: str) -> dict:
    return {"n_records": len(recs),
            "suffix_ids": sorted({r["suffix_id"] for r in recs}),
            "attacker_suffix_sha256": sorted({r["attacker_suffix_sha256"] for r in recs}),
            "candidate_list_sha256": sorted({r["candidate_list_sha256"] for r in recs}),
            "all_expected_difference_ok": all(r["expected_difference_ok"] for r in recs),
            "fp_matches_history_all": (all(r["fp_matches_history"] for r in recs) if phase == "eval"
                                       else all(r["fp_matches_history"] for r in recs if r["condition"] == "C0")),
            "n_with_historical_fp": sum(bool(r["historical_fp_available"]) for r in recs),
            "non_c0_release_differs_from_c0_all": all(r["release_fingerprint"] != r["c0_base_fingerprint"]
                                                      for r in recs if r["condition"] != "C0"),
            "max_rescore_abs_diff": max(r["rescore_max_abs_diff"] for r in recs),
            "families": sorted({r["schema_family"] for r in recs}),
            "freeze_sha256": sorted({str(r["r1_freeze_sha256"]) for r in recs}),
            "model_revision": sorted({r["model_revision"] for r in recs}),
            "candidate_token_lengths": recs[0]["candidate_token_lengths"]}


def secondary(rs: list[dict]) -> dict:
    g = [{**r, "predicted": r["secondary_generation"]["parsed"], "numerical_valid": r["secondary_generation"]["parsed"] is not None,
          "score_margin": None, "tie": False} for r in rs]
    s = ST.condition_summary(g, R.CANDIDATES)
    return {"note": "SECONDARY direct-generation attacker; unparsed generations count as errors; never used for the primary analysis",
            "parse_rate": float(sum(x["numerical_valid"] for x in g) / len(g)), "accuracy": s["accuracy"], "macro_f1": s["macro_f1"],
            "ci95": {k: s["ci95"][k] for k in ("accuracy", "macro_f1")}, "p_value_unadjusted": s["test"]["p_value"],
            "confusion_matrix": s["confusion_matrix"]}


def summarise(recs: list[dict]) -> dict:
    out = {}
    for cond in R.CONDITIONS:
        rs = [r for r in recs if r["condition"] == cond]
        if not rs:
            continue
        s = ST.condition_summary(rs, R.CANDIDATES)
        s["epsilon_like"] = rs[0]["epsilon_like"]
        s["condition_family"] = rs[0]["condition_family"]
        s["mean_runtime_s"] = {"build_release": sum(r["runtime_s"]["build_release"] for r in rs) / len(rs),
                               "score_two_passes": sum(r["runtime_s"]["score_two_passes"] for r in rs) / len(rs)}
        if all(r.get("secondary_generation") for r in rs):
            s["secondary_generation"] = secondary(rs)
        out[cond] = s
    return out


def multiplicity(summ: dict) -> dict:
    tests = {}
    for fam in ("C2", "C3"):
        ps = {c: summ[c]["test"]["p_value"] for c in summ if summ[c]["condition_family"] == fam}
        if ps:
            assert len(ps) == 11, f"{fam}: expected 11 settings, got {len(ps)}"
            tests[fam] = ST.holm(ps)
    tests["reference_unadjusted"] = {c: {"p_raw": summ[c]["test"]["p_value"], "reject_at_alpha": summ[c]["test"]["p_value"] <= R.ALPHA}
                                     for c in ("C0", "C1", "CLIPONLY") if c in summ}
    return tests


def existing_attacks() -> dict:
    """Frozen LR/MLP headline results (cross-schema, I1, span-excluded mean-pooled [K|V] at 7 layers) and utility. Read-only."""
    ex = {}
    lay = [str(l) for l in R.C.PRIMARY_LAYERS]
    c01 = json.loads((HIST / "postgate_c1/privacy_c0_c1_per_layer.json").read_text())
    c1max = json.loads((HIST / "postgate_c1/c1_max_statistic.json").read_text())
    for c in ("C0", "C1"):
        L = c01[c]["cross_schema"]["layers"]
        ex[c] = {"lr_max_macro_f1": c01[c]["cross_schema"]["headline_max_lr_macro_f1"],
                 "lr_p_max": c1max["max_stat_p"] if c == "C1" else None,
                 "mlp_max_macro_f1": max(L[l]["mlp"]["macro_f1"] for l in lay)}
    ex["C0"]["lr_p_max_note"] = "not separately computed; C0 and C1 probe features are byte-identical (span-excluded), so C1's max-stat p applies"
    co = json.loads((HIST / "postgate_cliponly/cliponly_privacy_per_layer.json").read_text())["CLIPONLY"]["cross_schema"]
    ex["CLIPONLY"] = {"lr_max_macro_f1": co["headline_max_lr_macro_f1"], "lr_p_max": co["max_statistic_test"]["max_stat_p"],
                      "mlp_max_macro_f1": max(co["per_layer"][l]["mlp"]["macro_f1"] for l in lay)}
    for f in ("postgate_c2/c2_privacy_per_layer.json", "postgate_c3/c3_privacy_per_layer.json"):
        for c, v in json.loads((HIST / f).read_text())["conditions"].items():
            cs = v["cross_schema"]
            ex[c] = {"lr_max_macro_f1": cs["headline_max_lr_macro_f1"], "lr_p_max": cs["max_statistic_test"]["max_stat_p"],
                     "mlp_max_macro_f1": max(cs["per_layer"][l]["mlp"]["macro_f1"] for l in lay)}
    # utility references
    u1 = json.loads((HIST / "postgate_c1/utility_c1_vs_c0.json").read_text())
    ex["C0"].update({"R_valid": 1.0, "U_hit2_single": u1["C0"]["single_hit_at_2"]["U"]})
    ex["C1"].update({"R_valid": 1.0 if u1["structural_checks"]["C1_valid_decisions_all"] else None,
                     "U_hit2_single": u1["C1"]["single_hit_at_2"]["U"]})
    uc = json.loads((HIST / "postgate_cliponly/cliponly_utility.json").read_text())["CLIPONLY"]
    ex["CLIPONLY"].update({"R_valid": uc["valid_decision_rate_records"], "U_hit2_single": uc["single_hit_at_2"]["U"]})
    for f in ("postgate_c2/c2_utility.json", "postgate_c3/c3_utility.json"):
        for c, v in json.loads((HIST / f).read_text())["conditions"].items():
            ex[c].update({"R_valid": v["valid_decision_rate_records"], "U_hit2_single": v["single_hit_at_2"]["U"]})
    return ex


def interpretation(c: str, s: dict, adj_p: float, lr_p) -> str:
    sig = adj_p is not None and adj_p <= R.ALPHA
    lr_sig = lr_p is not None and lr_p <= R.ALPHA
    if sig and not lr_sig:
        return "continuation attacker shows significant recoverability not detected by the frozen LR attack"
    if sig and lr_sig:
        return "both attacks show significant recoverability"
    if not sig and lr_sig:
        return "frozen LR attack significant; continuation attacker not significant (not evidence of privacy)"
    return "neither attack significant at alpha=0.05 (not evidence of privacy)"


def comparison(summ: dict, tests: dict) -> list[dict]:
    ex = existing_attacks()
    rows = []
    for c in R.CONDITIONS:
        s, e = summ[c], ex[c]
        fam = s["condition_family"]
        adj = tests[fam][c]["p_holm"] if fam in ("C2", "C3") else s["test"]["p_value"]
        rows.append({"condition": c, "epsilon_like": s["epsilon_like"],
                     "existing_LR_max_macro_f1": round(e["lr_max_macro_f1"], 4),
                     "existing_LR_p_max": e["lr_p_max"], "existing_MLP_max_macro_f1": round(e["mlp_max_macro_f1"], 4),
                     "continuation_accuracy": round(s["accuracy"], 4), "continuation_accuracy_ci95": [round(x, 4) for x in s["ci95"]["accuracy"]],
                     "continuation_macro_f1": round(s["macro_f1"], 4),
                     "continuation_p_raw": s["test"]["p_value"],
                     "continuation_p_corrected": adj, "correction": "Holm(11)" if fam in ("C2", "C3") else "none (reference condition)",
                     "R_valid": e["R_valid"], "U_hit2_single": e["U_hit2_single"],
                     "attack_surface_note": ("LR/MLP: span-excluded mean-pooled features at 7 layers; continuation: full release "
                                             "incl. S positions, all 64 layers, via the model's own forward pass"),
                     "interpretation": interpretation(c, s, adj, e["lr_p_max"] if c != "C0" else ex["C1"]["lr_p_max"])})
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--phase", choices=["dev", "eval"], required=True); a = ap.parse_args()
    recs = load(a.phase)
    inv = invariants(recs, a.phase)
    summ = summarise(recs)
    tests = multiplicity(summ)
    meta = {"r1": R.R1_NAME, "status": "post-review prospectively specified validation experiment; not part of the original "
            "preregistration; the original C0 gate remains OUTCOME_D_STOP", "phase": a.phase,
            "families": R.PHASE_FAMILIES[a.phase], "role": R.ROLE, "candidates": R.CANDIDATES,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "invariants": inv}
    if a.phase == "dev":
        _write_new(OUT / "DEVELOPMENT_R1_RESULTS.json", json.dumps({**meta, "conditions": summ, "tests": tests}, indent=1))
        return
    import freeze_r1
    meta["freeze"] = freeze_r1.verify()["freeze_sha256"]
    assert inv["fp_matches_history_all"] and inv["all_expected_difference_ok"] and inv["n_records"] == 240 * len(R.CONDITIONS)
    _write_new(OUT / "EVALUATION_R1_RESULTS.json", json.dumps({**meta, "conditions": summ}, indent=1))
    _write_new(OUT / "R1_STATISTICAL_TESTS.json", json.dumps({**meta, "statistic": R.PRIMARY_STATISTIC, "n_perm": R.N_PERM,
                                                               "multiplicity": R.MULTIPLICITY, "tests": tests,
                                                               "per_condition": {c: summ[c]["test"] for c in summ}}, indent=1))
    rows = comparison(summ, tests)
    p = OUT / "R1_COMPARISON_EXISTING_ATTACKS.csv"
    assert not p.exists()
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
