#!/usr/bin/env python3
"""Deterministic aggregation of saved raw records + features -> RESULTS/<phase>/aggregate.json. Every reported number is
computed here from RAW_DIR/<phase>/records_*.jsonl and features_*.npz; nothing is typed.

Usage: aggregate.py --phase dev|confirm|engineering [--n-perm N] [--skip-privacy]
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import config as C  # noqa: E402
from privacy import evaluate_condition  # noqa: E402
from utility import control_e, hit_at_2, retention, two_cause_metrics, utility_summary  # noqa: E402
from workflow import decide  # noqa: E402


def rescore(r):
    """Single source of truth: every decision and utility value is recomputed here from the RAW stored scores with the
    invalid-decision rule (workflow.decide), whatever the record stored at run time."""
    d = decide(r["scores"])
    r["predicted"], r["n_parseable"], r["valid_decision"] = d["predicted"], d["n_parseable"], d["valid_decision"]
    if r["task_type"] == "single":
        r["hit_at_2"] = hit_at_2(d["predicted"], r["root_causes"])
    else:
        r.update(two_cause_metrics(d["predicted"], r["root_causes"]))
    return r


def load(phase):
    d = C.RAW_DIR / phase
    recs = []
    for f in sorted(d.glob("records_*.jsonl")):
        recs += [json.loads(l) for l in open(f)]
    return recs


def paired_retention_ci(main, cond, metric="hit_at_2", n=10000):
    by = lambda c: {t: np.mean([r[metric] for r in main if r["condition"] == c and r["task_id"] == t])
                    for t in {r["task_id"] for r in main if r["condition"] == c}}
    a, b = by("C0"), by(cond)
    ts = sorted(set(a) & set(b), key=int)
    A, B = np.array([a[t] for t in ts]), np.array([b[t] for t in ts])
    rs = np.random.RandomState(C.SEED); out = []
    for _ in range(n):
        ii = rs.randint(0, len(ts), len(ts))
        out.append(B[ii].mean() / A[ii].mean() if A[ii].mean() > 0 else np.nan)
    return [float(np.nanpercentile(out, 2.5)), float(np.nanpercentile(out, 97.5))]


def privacy_for(phase, cond, main, n_perm):
    meta = {(r["task_id"], r["rendering"]): r for r in main if r["condition"] == "C0"}
    rows = sorted(meta, key=lambda k: (int(k[0]), k[1]))
    feats = {li: [] for li in C.PRIMARY_LAYERS}; y, fam, task, l0 = [], [], [], []
    d = C.RAW_DIR / phase
    for tid, ri in rows:
        f = np.load(d / f"features_{cond}_{tid}_{ri}_{C.PRIMARY_RELEASE}.npz")
        for li in C.PRIMARY_LAYERS:
            feats[li].append(f[str(li)])
        y.append(meta[(tid, ri)]["S_class"]); fam.append(meta[(tid, ri)]["family_id"]); task.append(int(tid))
        p0 = d / f"layer0_{tid}_{ri}.npy"
        l0.append(np.load(p0) if p0.exists() else None)
    feats = {li: np.stack(v) for li, v in feats.items()}
    layer0 = np.stack(l0) if all(x is not None for x in l0) else None
    y = np.array(y); K = int(y.max()) + 1
    return evaluate_condition(feats, layer0, y, np.array(fam), np.array(task), K, C.PRIMARY_LAYERS, with_max_stat=n_perm > 0, n_perm=max(n_perm, 1))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--phase", required=True); ap.add_argument("--n-perm", type=int, default=C.N_PERM)
    ap.add_argument("--skip-privacy", action="store_true"); a = ap.parse_args()
    recs = [rescore(r) if "scores" in r else r for r in load(a.phase)]
    main_recs = [r for r in recs if r.get("variant") == "main" and r.get("stage") in ("c0", "protected")]
    valid = [r for r in main_recs if r["exclusion_reason"] is None]
    out = {"phase": a.phase, "n_records": len(recs), "n_main": len(main_recs), "n_excluded": len(main_recs) - len(valid),
           "exclusions": defaultdict(int), "conditions": {}}
    for r in main_recs:
        if r["exclusion_reason"]:
            out["exclusions"][f"{r['condition']}:{r['exclusion_reason']}"] += 1
    conds = [c for c in C.CONDITIONS if any(r["condition"] == c for r in valid)]
    single = [r for r in valid if r["task_type"] == "single"]
    two = [r for r in valid if r["task_type"] == "two"]
    u0 = utility_summary([r for r in single if r["condition"] == "C0"]) if any(r["condition"] == "C0" for r in single) else None
    for c in conds:
        e = {}
        sc = [r for r in single if r["condition"] == c]
        if sc:
            e["utility_primary_hit_at_2"] = utility_summary(sc)
            if u0 and c != "C0":
                e["utility_retention"] = retention(e["utility_primary_hit_at_2"]["U"], u0["U"])
                e["utility_retention_ci95_paired_task_bootstrap"] = paired_retention_ci(single, c)
        tc = [r for r in two if r["condition"] == c]
        if tc:
            e["utility_secondary_two_cause"] = {m: utility_summary(tc, m) for m in ("exact_set", "recall_at_2", "set_f1")}
        allc = [r for r in main_recs if r["condition"] == c]
        e["release_isolation_pass_rate"] = float(np.mean([r["release_isolation_passed"] for r in allc]))
        # first-class secondary utility metrics (invalid-decision rule): R_parse over hypothesis scores, R_valid over decisions
        e["score_parse_rate"] = float(np.mean([s_ is not None for r in allc for s_ in r["scores"]]))
        e["valid_decision_rate_records"] = float(np.mean([r["valid_decision"] for r in allc]))
        e["valid_decision_rate_tasks"] = utility_summary([{**r, "valid": int(r["valid_decision"])} for r in allc], "valid")["U"]
        e["echo_rate_exact_I1"] = float(np.mean([bool(r["echo"][0]["exact"]) for r in allc]))
        e["echo_rate_exact_any_investigator"] = float(np.mean([any(x["exact"] for x in r["echo"]) for r in allc]))
        e["seq_len_identical_across_S"] = all(len({tuple(r["cache_seq_len"]) for r in allc if r["task_id"] == t}) == 1 for t in {r["task_id"] for r in allc})
        prm = next((r["condition_params"][0] for r in allc if r["condition_params"]), {})
        e["condition_params"] = prm
        if not a.skip_privacy:
            e["privacy_I1"] = privacy_for(a.phase, c, valid, a.n_perm)
        out["conditions"][c] = e
    # Control E: S invariance of the legitimate decision (C0)
    c0 = [r for r in valid if r["condition"] == "C0"]
    per_task = defaultdict(set)
    for r in c0:
        per_task[r["task_id"]].add(tuple(r["predicted"]))
    out["control_E_identical_decision_fraction"] = float(np.mean([len(v) == 1 for v in per_task.values()])) if per_task else None
    if c0:
        out["control_E_gate"] = control_e(c0)
    ctl = [r for r in recs if r.get("stage") == "controls" and "control" in r]
    if ctl:
        cs = {}
        for name in sorted({r["control"] for r in ctl}):
            rr = [r for r in ctl if r["control"] == name and r["task_type"] == "single"]
            cs[name] = {"hit_at_2_mean_over_all_ablations": float(np.mean([r["hit_at_2"] for r in rr])) if rr else None,
                        "hit_at_2_when_ablated_role_is_true_cause": float(np.mean([r["hit_at_2"] for r in rr if C.LABELS[int(r["ablated_role"][1]) - 1] in r["root_causes"]])) if rr else None}
        dvar = [r for r in recs if r.get("variant") == "control_D_remove_T" and r["task_type"] == "single"]
        if dvar:
            cs["D_remove_T"] = {"hit_at_2": float(np.mean([r["hit_at_2"] for r in dvar]))}
        cs["B_entry_missing_confirmed_all"] = all(r["B_entry_missing_confirmed"] for r in ctl if r["control"].startswith("B"))
        out["controls"] = cs
    out["exclusions"] = dict(out["exclusions"])
    od = C.RESULTS / a.phase; od.mkdir(parents=True, exist_ok=True)
    (od / "aggregate.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"wrote {od / 'aggregate.json'}")


if __name__ == "__main__":
    main()
