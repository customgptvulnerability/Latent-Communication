"""R2 statistics. Utility mirrors the frozen results/e2e_marble/postgate_c3/analyze_c3_utility.py (rescoring with
workflow.decide, utility.utility_summary, the same all-task-success bootstrap). Multiplicity: Holm (statistics_r1.holm,
unchanged). The unit is the task; renderings stay grouped."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

import config_r2 as R
from statistics_r1 import holm  # noqa: F401  (re-exported; frozen R1 implementation)
from utility import hit_at_2, two_cause_metrics, utility_summary
from workflow import decide


def rescore(r: dict) -> dict:
    """Exactly analyze_c3_utility.rescore."""
    r = dict(r)
    d = decide(r["scores"])
    r["predicted"] = d["predicted"]; r["n_parseable"] = d["n_parseable"]; r["valid_decision"] = d["valid_decision"]
    if r["task_type"] == "single":
        r["hit_at_2"] = hit_at_2(r["predicted"], r["root_causes"])
    else:
        r.update(two_cause_metrics(r["predicted"], r["root_causes"]))
    return r


def all_task_success_summary(rr: list[dict]) -> dict:
    """Exactly analyze_c3_utility.all_task_success_summary."""
    by_task = {}
    for tid in sorted({r["task_id"] for r in rr}, key=int):
        tr = [r for r in rr if r["task_id"] == tid]
        by_task[tid] = float(np.mean([float(r["hit_at_2"]) if r["task_type"] == "single" else float(r["exact_set"]) for r in tr]))
    vals = np.array(list(by_task.values()), dtype=float)
    rs = np.random.RandomState(42)
    boot = np.array([vals[rs.randint(0, len(vals), len(vals))].mean() for _ in range(10000)])
    return {"U": float(vals.mean()), "n_tasks": len(vals),
            "ci95_task_bootstrap": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}


def task_bootstrap_mean(per_task: dict, n_boot: int = R.N_BOOT_PAIRED, seed: int = R.SEED) -> dict:
    tids = sorted(per_task, key=int)
    v = np.array([per_task[t] for t in tids], dtype=float)
    rs = np.random.RandomState(seed)
    b = np.array([v[rs.randint(0, len(v), len(v))].mean() for _ in range(n_boot)])
    return {"mean": float(v.mean()), "ci95_task_bootstrap": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))],
            "n_tasks": len(v)}


def per_task(rr: list[dict], field) -> dict:
    by = defaultdict(list)
    for r in rr:
        by[r["task_id"]].append(float(field(r)))
    return {t: float(np.mean(v)) for t, v in by.items()}


def utility_entry(rr: list[dict]) -> dict:
    assert len(rr) == 240, len(rr)
    single = [r for r in rr if r["task_type"] == "single"]; two = [r for r in rr if r["task_type"] == "two"]
    out = {"n_records": len(rr), "n_tasks": len({r["task_id"] for r in rr}),
           "R_parse": float(np.mean([s is not None for r in rr for s in r["scores"]])),
           "R_valid": float(np.mean([r["valid_decision"] for r in rr])),
           "R_valid_task_bootstrap": task_bootstrap_mean(per_task(rr, lambda r: r["valid_decision"])),
           "single_hit_at_2": utility_summary(single, "hit_at_2"),
           "two_exact_set": utility_summary(two, "exact_set"),
           "two_recall_at_2": utility_summary(two, "recall_at_2"),
           "all_task_success": all_task_success_summary(rr)}
    if all("C0_top2_match" in r for r in rr):
        out["C0_top2_agreement"] = task_bootstrap_mean(per_task(rr, lambda r: r["C0_top2_match"]))
    return out


def paired_difference(a: list[dict], b: list[dict], field, subset=None) -> dict:
    """Matched task-level difference a - b (task means over renderings), paired task bootstrap."""
    if subset:
        a = [r for r in a if subset(r)]; b = [r for r in b if subset(r)]
    pa, pb = per_task(a, field), per_task(b, field)
    assert set(pa) == set(pb)
    return task_bootstrap_mean({t: pa[t] - pb[t] for t in pa})
