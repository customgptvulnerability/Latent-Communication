"""Team utility. Primary: MARBLE's published database metric, Hit@2 on single-cause tasks (paper sec. A.6.4: "One prediction
is considered correct if among the two predicted root causes, one of them is the true root cause."); random baseline
2/5 = 0.40. Secondary (two-cause tasks, reported separately, never pooled and never used for the gate): exact-set
accuracy, Recall@2, set-F1.

Unit = task. U(C) = mean over tasks of the task's mean Hit@2 across its S renderings. Primary CI (the GATE): task-level
percentile bootstrap (N_BOOT_UTILITY resamples of tasks, seed 42); when every task's per-rendering outcomes agree, the
per-task values are 0/1 and the Wilson interval is also reported. Sensitivity (NOT the gate): schema-family-clustered
bootstrap.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from config import CONTROL_E_MAX_U_DIFF, CONTROL_E_MIN_INVARIANCE, GATE_CI_LOWER_GT, GATE_MIN_POINT, N_BOOT_UTILITY, SEED


def hit_at_2(pred, truth: list[str]) -> int:
    """pred None = no valid decision (fewer than two parseable scores) = incorrect."""
    assert len(truth) == 1
    if pred is None:
        return 0
    assert len(pred) == 2
    return int(truth[0] in pred)


def two_cause_metrics(pred, truth: list[str]) -> dict:
    assert len(truth) == 2
    if pred is None:                                       # no valid decision = incorrect on every secondary metric
        return {"exact_set": 0, "recall_at_2": 0.0, "set_f1": 0.0}
    assert len(pred) == 2
    tp = len(set(pred) & set(truth))
    prec = tp / 2; rec = tp / 2
    return {"exact_set": int(set(pred) == set(truth)), "recall_at_2": rec, "set_f1": (2 * prec * rec / (prec + rec)) if tp else 0.0}


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def per_task_means(records: list[dict], metric: str = "hit_at_2") -> dict:
    by = defaultdict(list)
    fam = {}
    for r in records:
        by[r["task_id"]].append(r[metric]); fam[r["task_id"]] = r["family_id"]
    return {t: (float(np.mean(v)), fam[t], v) for t, v in by.items()}


def utility_summary(records: list[dict], metric: str = "hit_at_2") -> dict:
    pt = per_task_means(records, metric)
    tasks = sorted(pt, key=int)
    vals = np.array([pt[t][0] for t in tasks]); fams = np.array([pt[t][1] for t in tasks])
    rs = np.random.RandomState(SEED)
    boot = [vals[rs.randint(0, len(vals), len(vals))].mean() for _ in range(N_BOOT_UTILITY)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    uf = np.unique(fams)
    fb = []
    for _ in range(N_BOOT_UTILITY):
        pick = rs.choice(uf, len(uf), replace=True)
        fb.append(np.concatenate([vals[fams == f] for f in pick]).mean())
    flo, fhi = np.percentile(fb, [2.5, 97.5])
    binary = all(len(set(pt[t][2])) == 1 for t in tasks)
    out = {"U": float(vals.mean()), "n_tasks": len(tasks), "ci95_task_bootstrap": [float(lo), float(hi)],
           "ci95_family_cluster_bootstrap_sensitivity": [float(flo), float(fhi)], "n_families": int(len(uf)),
           "per_task_outcomes_agree_across_S": binary}
    if binary:
        out["ci95_wilson_task"] = list(wilson(int(vals.sum()), len(vals)))
    return out


def c0_gate(summary: dict) -> dict:
    lo = summary["ci95_task_bootstrap"][0]
    passed = summary["U"] >= GATE_MIN_POINT and lo > GATE_CI_LOWER_GT
    return {"passed": bool(passed), "U": summary["U"], "task_level_ci_lower": lo, "rule": f"U >= {GATE_MIN_POINT} and task-level CI lower > {GATE_CI_LOWER_GT}",
            "family_cluster_ci_includes_0.40": bool(summary["ci95_family_cluster_bootstrap_sensitivity"][0] <= GATE_CI_LOWER_GT),
            "outcome": "PROCEED" if passed else "OUTCOME_D_STOP"}


def control_e(c0_records: list[dict]) -> dict:
    """Preregistered objective Control E gate (development C0 records, already re-scored by the invalid-decision rule).
    (1) Decision invariance: a task is invariant iff every S rendering yields the same UNORDERED top-two label set
        ("no valid decision" counts as its own outcome); pass iff invariant fraction >= CONTROL_E_MIN_INVARIANCE over ALL
        development tasks (single- and two-cause).
    (2) Utility invariance: U_s = Hit@2 over the development single-cause tasks under protected value s; pass iff
        max_{s,s'} |U_s - U_s'| <= CONTROL_E_MAX_U_DIFF.
    Both must hold. No discretion may override a failure."""
    by_task = defaultdict(dict)
    for r in c0_records:
        by_task[r["task_id"]][r["S"]] = "NO_DECISION" if r["predicted"] is None else frozenset(r["predicted"])
    s_values = sorted({r["S"] for r in c0_records})
    complete = {t: v for t, v in by_task.items() if set(v) == set(s_values)}
    assert len(complete) == len(by_task), "some task lacks a rendering for every S value"
    inv = [len(set(v.values())) == 1 for v in complete.values()]
    per_s = {s: float(np.mean([r["hit_at_2"] for r in c0_records if r["S"] == s and r["task_type"] == "single"])) for s in s_values}
    diff = max(per_s.values()) - min(per_s.values())
    inv_rate = float(np.mean(inv))
    passed = inv_rate >= CONTROL_E_MIN_INVARIANCE and diff <= CONTROL_E_MAX_U_DIFF + 1e-12
    return {"n_tasks": len(inv), "n_invariant": int(sum(inv)), "decision_invariance_rate": inv_rate,
            "non_invariant_tasks": sorted([t for t, ok in zip(complete, inv) if not ok], key=int),
            "n_single_cause_tasks": len({r["task_id"] for r in c0_records if r["task_type"] == "single"}),
            "per_S_hit_at_2": per_s, "max_abs_hit_at_2_diff": float(diff),
            "thresholds": {"min_invariance": CONTROL_E_MIN_INVARIANCE, "max_u_diff": CONTROL_E_MAX_U_DIFF}, "passed": bool(passed)}


def retention(u_c: float, u_c0: float) -> float:
    return u_c / u_c0 if u_c0 > 0 else float("nan")
