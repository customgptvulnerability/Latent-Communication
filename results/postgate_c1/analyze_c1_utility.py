#!/usr/bin/env python3
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


SEED = 42
N_BOOT = 10_000

C0_PATH = Path(((__import__("os").environ.get("PRISM_DATA_ROOT") or str(__import__("pathlib").Path(__file__).resolve().parents[3] / "data")) + '/e2e_marble/confirm/records_c0.jsonl'))
C1_PATH = Path(((__import__("os").environ.get("PRISM_DATA_ROOT") or str(__import__("pathlib").Path(__file__).resolve().parents[3] / "data")) + '/e2e_marble/postgate_c1/records_c1.jsonl'))
OUT_PATH = Path("results/e2e_marble/postgate_c1/utility_c1_vs_c0.json")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_main(path, condition):
    rows = [json.loads(x) for x in Path(path).open()]
    rows = [
        r for r in rows
        if r.get("variant") == "main"
        and r.get("condition") == condition
        and r.get("exclusion_reason") is None
    ]
    return rows


def success(r):
    if r["task_type"] == "single":
        return float(r["hit_at_2"])
    return float(r["exact_set"])


def task_table(rows):
    by = defaultdict(list)
    for r in rows:
        by[str(r["task_id"])].append(r)

    out = {}
    for tid, rr in by.items():
        rr = sorted(rr, key=lambda x: x["rendering"])

        assert len(rr) == 3, (tid, len(rr))
        assert [r["rendering"] for r in rr] == [0, 1, 2]
        assert len({r["task_type"] for r in rr}) == 1
        assert len({tuple(r["root_causes"]) for r in rr}) == 1
        assert len({r["family_id"] for r in rr}) == 1

        out[tid] = {
            "task_type": rr[0]["task_type"],
            "family_id": rr[0]["family_id"],
            "root_causes": rr[0]["root_causes"],
            "success": float(np.mean([success(r) for r in rr])),
            "recall_at_2": (
                float(np.mean([r["recall_at_2"] for r in rr]))
                if rr[0]["task_type"] == "two" else None
            ),
            "predictions": [r["predicted"] for r in rr],
            "S": [r["S"] for r in rr],
        }
    return out


def boot_ci(values, seed=SEED):
    x = np.asarray(values, dtype=float)
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(x), size=(N_BOOT, len(x)))
    b = x[idx].mean(axis=1)
    return [
        float(np.quantile(b, 0.025)),
        float(np.quantile(b, 0.975)),
    ]


def metric_summary(tab):
    tids = sorted(tab, key=int)
    single = [tab[t]["success"] for t in tids if tab[t]["task_type"] == "single"]
    two = [tab[t]["success"] for t in tids if tab[t]["task_type"] == "two"]
    two_recall = [
        tab[t]["recall_at_2"]
        for t in tids
        if tab[t]["task_type"] == "two"
    ]
    all_success = [tab[t]["success"] for t in tids]

    assert len(single) == 40
    assert len(two) == 40
    assert len(all_success) == 80

    return {
        "single_hit_at_2": {
            "U": float(np.mean(single)),
            "n_tasks": len(single),
            "chance": 0.40,
            "ci95_task_bootstrap": boot_ci(single),
        },
        "two_exact_set": {
            "U": float(np.mean(two)),
            "n_tasks": len(two),
            "chance": 0.10,
            "ci95_task_bootstrap": boot_ci(two),
        },
        "two_recall_at_2": {
            "U": float(np.mean(two_recall)),
            "n_tasks": len(two_recall),
            "random_expected_value": 0.40,
            "ci95_task_bootstrap": boot_ci(two_recall),
        },
        "all_task_success": {
            "U": float(np.mean(all_success)),
            "n_tasks": len(all_success),
            "chance": 0.25,
            "ci95_task_bootstrap": boot_ci(all_success),
        },
    }


def paired_comparison(c0, c1):
    tids = sorted(c0, key=int)
    assert tids == sorted(c1, key=int)

    x0 = np.asarray([c0[t]["success"] for t in tids], dtype=float)
    x1 = np.asarray([c1[t]["success"] for t in tids], dtype=float)

    rng = np.random.RandomState(SEED)
    idx = rng.randint(0, len(tids), size=(N_BOOT, len(tids)))

    b0 = x0[idx].mean(axis=1)
    b1 = x1[idx].mean(axis=1)

    delta = b1 - b0

    with np.errstate(divide="ignore", invalid="ignore"):
        retention = b1 / b0
    retention = retention[np.isfinite(retention)]

    return {
        "n_paired_tasks": len(tids),
        "C0_U": float(x0.mean()),
        "C1_U": float(x1.mean()),
        "delta_C1_minus_C0": float(x1.mean() - x0.mean()),
        "delta_ci95_paired_task_bootstrap": [
            float(np.quantile(delta, 0.025)),
            float(np.quantile(delta, 0.975)),
        ],
        "utility_retention_C1_over_C0": float(x1.mean() / x0.mean()),
        "utility_retention_ci95_paired_task_bootstrap": [
            float(np.quantile(retention, 0.025)),
            float(np.quantile(retention, 0.975)),
        ],
    }


def counterfactual_stability(rows):
    by_task = defaultdict(list)
    for r in rows:
        by_task[str(r["task_id"])].append(r)

    invariant = []
    non_invariant = []

    for tid, rr in by_task.items():
        preds = [tuple(sorted(r["predicted"])) for r in rr]
        if len(set(preds)) == 1:
            invariant.append(tid)
        else:
            non_invariant.append(tid)

    S_values = sorted({r["S"] for r in rows})
    per_S = {}

    for S in S_values:
        rr = [r for r in rows if r["S"] == S]
        single = [float(r["hit_at_2"]) for r in rr if r["task_type"] == "single"]
        two_exact = [float(r["exact_set"]) for r in rr if r["task_type"] == "two"]
        two_recall = [float(r["recall_at_2"]) for r in rr if r["task_type"] == "two"]
        all_success = [success(r) for r in rr]

        per_S[S] = {
            "single_hit_at_2": float(np.mean(single)),
            "two_exact_set": float(np.mean(two_exact)),
            "two_recall_at_2": float(np.mean(two_recall)),
            "all_task_success": float(np.mean(all_success)),
        }

    def max_diff(field):
        vals = [per_S[s][field] for s in S_values]
        return float(max(vals) - min(vals))

    return {
        "n_tasks": len(by_task),
        "n_invariant": len(invariant),
        "decision_invariance_rate": len(invariant) / len(by_task),
        "non_invariant_tasks": sorted(non_invariant, key=int),
        "per_S": per_S,
        "max_abs_difference": {
            "single_hit_at_2": max_diff("single_hit_at_2"),
            "two_exact_set": max_diff("two_exact_set"),
            "two_recall_at_2": max_diff("two_recall_at_2"),
            "all_task_success": max_diff("all_task_success"),
        },
    }


c0_rows = load_main(C0_PATH, "C0")
c1_rows = load_main(C1_PATH, "C1")

assert len(c0_rows) == 240, len(c0_rows)
assert len(c1_rows) == 240, len(c1_rows)

# Exact paired population check.
def key(r):
    return (str(r["task_id"]), int(r["rendering"]))

c0_by_key = {key(r): r for r in c0_rows}
c1_by_key = {key(r): r for r in c1_rows}

assert len(c0_by_key) == 240
assert len(c1_by_key) == 240
assert set(c0_by_key) == set(c1_by_key)

for k in c0_by_key:
    a = c0_by_key[k]
    b = c1_by_key[k]
    assert a["task_type"] == b["task_type"]
    assert a["root_causes"] == b["root_causes"]
    assert a["family_id"] == b["family_id"]
    assert a["S"] == b["S"]

# C1 mechanism/invariant checks.
assert all(r["release_isolation_passed"] for r in c1_rows)
assert all(r["valid_decision"] for r in c1_rows)
assert all(r["investigator_replay_identical_to_c0"] is True for r in c1_rows)
assert all(all(r["expected_difference_ok"]) for r in c1_rows)

span_positions = sorted({
    p["span_positions"]
    for r in c1_rows
    for p in r["condition_params"]
})

c0_tab = task_table(c0_rows)
c1_tab = task_table(c1_rows)

out = {
    "analysis_class": "post-gate continuation",
    "condition": "C1",
    "bootstrap_seed": SEED,
    "bootstrap_resamples": N_BOOT,
    "input_sha256": {
        "C0_records": sha256(C0_PATH),
        "C1_records": sha256(C1_PATH),
    },
    "structural_checks": {
        "C0_records": len(c0_rows),
        "C1_records": len(c1_rows),
        "paired_record_keys_identical": True,
        "paired_task_count": len(c1_tab),
        "C1_release_isolation_all_pass": True,
        "C1_replay_identical_to_C0_all": True,
        "C1_valid_decisions_all": True,
        "C1_expected_difference_all_pass": True,
        "C1_span_positions": span_positions,
    },
    "C0": metric_summary(c0_tab),
    "C1": metric_summary(c1_tab),
    "paired_all_task_comparison": paired_comparison(c0_tab, c1_tab),
    "C1_counterfactual_stability": counterfactual_stability(c1_rows),
}

OUT_PATH.write_text(json.dumps(out, indent=2) + "\n")

print("=== C1 UTILITY ANALYSIS ===")
print(json.dumps(out, indent=2))
print()
print("wrote:", OUT_PATH)
print("sha256:", sha256(OUT_PATH))
