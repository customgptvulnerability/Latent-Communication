#!/usr/bin/env python3
"""RETROSPECTIVE DESCRIPTIVE SENSITIVITY ANALYSIS (audit 2026-10-17). Not preregistered; changes no historical result.
The preregistered tie-break (MARBLE label order) governs every reported result, and the C0 gate remains OUTCOME_D_STOP.

Inputs: saved C0 / C1 / ClipOnly confirmatory records only (no model, no GPU). Kept fixed: the frozen parser output (the
stored per-hypothesis scores), the frozen invalid-decision rule (fewer than two parseable scores -> no valid decision ->
incorrect), the frozen metrics (utility.hit_at_2, utility.two_cause_metrics) and the frozen bootstrap
(utility.utility_summary: task-level percentile bootstrap, N_BOOT_UTILITY resamples, RandomState(SEED)). Varied: only the
order that breaks ties between equal valid scores, over all 5! = 120 orders of the five labels; each order is applied
identically to every task, rendering and condition.

Outputs (written next to this script; full precision):
  tie_order_per_order.csv        one row per order x condition: U metrics, frozen-bootstrap CIs, gate statistic
  tie_order_per_order_paired.csv one row per order: paired task-mean differences, C0-vs-C1 prediction differences
  tie_order_results.json         summary (frozen order, min/max/median, counts), sanity checks, input hashes, settings
"""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
E2E = HERE.parents[2] / "e2e_marble"
sys.path.insert(0, str(E2E))
import config as C  # noqa: E402
import utility as U  # noqa: E402
import workflow as W  # noqa: E402
from config import LABELS  # noqa: E402

RECORDS = {"C0": C.RAW_DIR / "confirm" / "records_c0.jsonl",
           "C1": C.RAW_DIR / "postgate_c1" / "records_c1.jsonl",
           "CLIPONLY": C.RAW_DIR / "postgate_cliponly" / "records_cliponly.jsonl"}
# sha256 values frozen for these files in revision_r1/config_r1.py HIST_RECORDS (independent historical record)
EXPECTED_SHA = {"C0": "a395b96597f144dd2e44ee21a96324dc3e6971723d7d96a938ef81c6a70a5cc9",
                "C1": "da7bbfa13c993a32de4e712fa602c8059958147029b4e77a13f1cb5b435c2989",
                "CLIPONLY": "5bf63d91ef4f196721fb35649b818c9a838a658f464413bba3caae4735393812"}


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def decide(scores: list, order: tuple) -> list | None:
    """workflow.decide with the tie key replaced by the label's position in `order` (identical otherwise)."""
    rank = {lab: i for i, lab in enumerate(order)}
    valid = [(s, i) for i, s in enumerate(scores) if s is not None]
    if len(valid) < 2:
        return None
    return [LABELS[i] for _, i in sorted(valid, key=lambda si: (-si[0], rank[LABELS[si[1]]]))[:2]]


def rescore(recs: list[dict], order: tuple) -> tuple[list[dict], list[dict]]:
    single, two = [], []
    for r in recs:
        p = decide(r["scores"], order)
        if r["task_type"] == "single":
            single.append({**r, "predicted": p, "hit_at_2": U.hit_at_2(p, r["root_causes"])})
        else:
            two.append({**r, "predicted": p, **U.two_cause_metrics(p, r["root_causes"])})
    return single, two


def task_means(recs: list[dict], metric: str) -> dict:
    return {t: v[0] for t, v in U.per_task_means(recs, metric).items()}


def main() -> int:
    hashes = {c: sha(p) for c, p in RECORDS.items()}
    assert hashes == EXPECTED_SHA, f"source records differ from their frozen hashes: {hashes}"
    R = {c: [json.loads(l) for l in open(p)] for c, p in RECORDS.items()}
    for c, rs in R.items():
        assert len(rs) == 240 and all(r["variant"] == "main" and r["exclusion_reason"] is None for r in rs), c
        assert all(decide(r["scores"], tuple(LABELS)) == r["predicted"] == W.decide(r["scores"])["predicted"] for r in rs), \
            f"{c}: frozen order does not reproduce the stored predictions"

    orders = list(itertools.permutations(LABELS))
    assert len(orders) == 120
    frozen = tuple(LABELS)
    rows, prow = [], []
    for oi, o in enumerate(orders):
        tm = {}
        for c, rs in R.items():
            single, two = rescore(rs, o)
            s = U.utility_summary(single, "hit_at_2")             # frozen bootstrap settings (seed 42, 10,000 resamples)
            g = U.c0_gate(s)
            tm[c] = {"hit_at_2": task_means(single, "hit_at_2"), "exact_set": task_means(two, "exact_set"),
                     "recall_at_2": task_means(two, "recall_at_2"), "set_f1": task_means(two, "set_f1"),
                     "pred": {(r["task_id"], r["rendering"]): frozenset(r["predicted"] or []) for r in single + two}}
            rows.append({"order_index": oi, "order": "|".join(o), "is_frozen_order": o == frozen, "condition": c,
                         "hit_at_2_U": s["U"], "hit_at_2_ci95_task_lo": s["ci95_task_bootstrap"][0],
                         "hit_at_2_ci95_task_hi": s["ci95_task_bootstrap"][1],
                         "hit_at_2_ci95_family_lo": s["ci95_family_cluster_bootstrap_sensitivity"][0],
                         "hit_at_2_ci95_family_hi": s["ci95_family_cluster_bootstrap_sensitivity"][1],
                         "gate_rule_passed": g["passed"],
                         "exact_set_U": float(np.mean(list(tm[c]["exact_set"].values()))),
                         "recall_at_2_U": float(np.mean(list(tm[c]["recall_at_2"].values()))),
                         "set_f1_U": float(np.mean(list(tm[c]["set_f1"].values()))),
                         "n_valid_decisions": sum(1 for r in single + two if r["predicted"] is not None)})
        p = {"order_index": oi, "order": "|".join(o), "is_frozen_order": o == frozen}
        for c in ("C1", "CLIPONLY"):
            for m in ("hit_at_2", "exact_set", "recall_at_2", "set_f1"):
                ts = sorted(tm["C0"][m], key=int)
                p[f"{c}_minus_C0_{m}"] = float(np.mean([tm[c][m][t] - tm["C0"][m][t] for t in ts]))
        p["C0_vs_C1_n_workflows_prediction_differs"] = sum(tm["C0"]["pred"][k] != tm["C1"]["pred"][k] for k in tm["C0"]["pred"])
        prow.append(p)

    for name, data in (("tie_order_per_order.csv", rows), ("tie_order_per_order_paired.csv", prow)):
        with open(HERE / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)

    def summ(vals, frozen_val):
        return {"frozen_order": frozen_val, "min": min(vals), "max": max(vals), "median": float(np.median(vals)),
                "n_distinct": len(set(round(v, 12) for v in vals))}
    out = {"analysis": "retrospective descriptive tie-order sensitivity; not preregistered; no historical result changed",
           "audit_date": "2026-10-17", "n_orders": len(orders), "frozen_order": list(frozen), "metrics": {}, "paired": {}}
    for c in R:
        cr = [r for r in rows if r["condition"] == c]; fr = next(r for r in cr if r["is_frozen_order"])
        out["metrics"][c] = {k: summ([r[k] for r in cr], fr[k]) for k in
                             ("hit_at_2_U", "hit_at_2_ci95_task_lo", "exact_set_U", "recall_at_2_U", "set_f1_U")}
        out["metrics"][c]["gate_rule_n_orders_passing"] = sum(r["gate_rule_passed"] for r in cr)
    fp = next(p for p in prow if p["is_frozen_order"])
    for k in prow[0]:
        if k.endswith(("hit_at_2", "exact_set", "recall_at_2", "set_f1")) or k.startswith("C0_vs_C1"):
            out["paired"][k] = summ([p[k] for p in prow], fp[k])
    out["paired"]["C0_vs_C1_n_orders_identical_predictions"] = sum(p["C0_vs_C1_n_workflows_prediction_differs"] == 0 for p in prow)
    k = lambda r: (r["task_id"], r["rendering"])
    s0, s1 = {k(r): r["scores"] for r in R["C0"]}, {k(r): r["scores"] for r in R["C1"]}
    out["C0_vs_C1_workflows_with_any_score_difference"] = sum(s0[x] != s1[x] for x in s0)
    out["rank2_boundary_ties_frozen_scores"] = {c: sum(1 for r in rs if (lambda v: len(v) >= 3 and v[1] == v[2])(
        sorted([s for s in r["scores"] if s is not None], reverse=True))) for c, rs in R.items()}
    out["settings"] = {"bootstrap": {"function": "utility.utility_summary", "type": "task-level percentile bootstrap (gate) + "
                                     "schema-family cluster bootstrap (sensitivity)", "n_resamples": C.N_BOOT_UTILITY,
                                     "rng": f"numpy RandomState({C.SEED}), re-seeded per call", "ci": "2.5/97.5 percentiles"},
                       "gate_rule": f"U >= {C.GATE_MIN_POINT} and task-level CI lower > {C.GATE_CI_LOWER_GT}",
                       "unit": "task; per-task mean over its 3 S renderings", "n_single_tasks": 40, "n_two_cause_tasks": 40}
    out["inputs"] = {c: {"path": str(p), "sha256": hashes[c], "matches_frozen_hash_in": "revision_r1/config_r1.py HIST_RECORDS"}
                     for c, p in RECORDS.items()}
    out["code"] = {"this_script_sha256": sha(Path(__file__)),
                   **{f"e2e_marble/{f}": sha(E2E / f) for f in ("utility.py", "workflow.py", "config.py")}}
    out["sanity"] = {"frozen_order_reproduces_all_stored_predictions": True, "all_records_main_unexcluded": True}
    (HERE / "tie_order_results.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({c: out["metrics"][c]["hit_at_2_U"] for c in R}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
