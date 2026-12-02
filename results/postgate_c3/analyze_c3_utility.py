#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "e2e_marble"))

from workflow import decide
from utility import (
    hit_at_2,
    two_cause_metrics,
    utility_summary,
)

RAW = Path(((__import__("os").environ.get("PRISM_DATA_ROOT") or str(__import__("pathlib").Path(__file__).resolve().parents[3] / "data")) + '/e2e_marble/postgate_c3/records_c3.jsonl'))
C0_RAW = Path(((__import__("os").environ.get("PRISM_DATA_ROOT") or str(__import__("pathlib").Path(__file__).resolve().parents[3] / "data")) + '/e2e_marble/confirm/records_c0.jsonl'))
OUT = ROOT / "results/e2e_marble/postgate_c3/c3_utility.json"

EPS = [0.5, 1, 2, 4, 8, 16, 32, 128, 512, 2048, 8192]


def sha256(p: Path):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def load_jsonl(p):
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def rescore(r):
    r = dict(r)
    d = decide(r["scores"])
    r["predicted"] = d["predicted"]
    r["n_parseable"] = d["n_parseable"]
    r["valid_decision"] = d["valid_decision"]

    if r["task_type"] == "single":
        r["hit_at_2"] = hit_at_2(r["predicted"], r["root_causes"])
    else:
        r.update(two_cause_metrics(r["predicted"], r["root_causes"]))
    return r


def all_task_success_summary(rr):
    by_task = {}
    for tid in sorted({r["task_id"] for r in rr}, key=int):
        tr = [r for r in rr if r["task_id"] == tid]
        vals = []
        for r in tr:
            if r["task_type"] == "single":
                vals.append(float(r["hit_at_2"]))
            else:
                vals.append(float(r["exact_set"]))
        by_task[tid] = float(np.mean(vals))

    vals = np.array(list(by_task.values()), dtype=float)
    rs = np.random.RandomState(42)
    boot = np.array([
        vals[rs.randint(0, len(vals), len(vals))].mean()
        for _ in range(10000)
    ])
    return {
        "U": float(vals.mean()),
        "n_tasks": len(vals),
        "ci95_task_bootstrap": [
            float(np.percentile(boot, 2.5)),
            float(np.percentile(boot, 97.5)),
        ],
    }


rows = [rescore(r) for r in load_jsonl(RAW)]
c0 = [
    rescore(r) for r in load_jsonl(C0_RAW)
    if r.get("variant") == "main"
    and r.get("condition") == "C0"
    and r.get("exclusion_reason") is None
]

c0_single = [r for r in c0 if r["task_type"] == "single"]
c0_two = [r for r in c0 if r["task_type"] == "two"]

out = {
    "analysis_class": "post-gate continuation",
    "condition": "C3",
    "input_sha256": {
        "C0_records": sha256(C0_RAW),
        "C3_records": sha256(RAW),
    },
    "C0": {
        "single_hit_at_2": utility_summary(c0_single, "hit_at_2"),
        "two_exact_set": utility_summary(c0_two, "exact_set"),
        "two_recall_at_2": utility_summary(c0_two, "recall_at_2"),
        "all_task_success": all_task_success_summary(c0),
    },
    "conditions": {},
}

for eps in EPS:
    cond = f"C3_eps{eps:g}"
    rr = [
        r for r in rows
        if r["condition"] == cond
        and r.get("exclusion_reason") is None
    ]

    assert len(rr) == 240, (cond, len(rr))

    single = [r for r in rr if r["task_type"] == "single"]
    two = [r for r in rr if r["task_type"] == "two"]

    parse_rate = float(np.mean([
        s is not None
        for r in rr
        for s in r["scores"]
    ]))

    valid_record_rate = float(np.mean([
        r["valid_decision"] for r in rr
    ]))

    entry = {
        "n_records": len(rr),
        "n_tasks": len({r["task_id"] for r in rr}),
        "score_parse_rate": parse_rate,
        "valid_decision_rate_records": valid_record_rate,
        "single_hit_at_2": utility_summary(single, "hit_at_2"),
        "two_exact_set": utility_summary(two, "exact_set"),
        "two_recall_at_2": utility_summary(two, "recall_at_2"),
        "all_task_success": all_task_success_summary(rr),
        "utility_retention_all_task_vs_C0":
            all_task_success_summary(rr)["U"]
            / out["C0"]["all_task_success"]["U"],
        "release_isolation_all_pass":
            all(r["release_isolation_passed"] for r in rr),
        "investigator_replay_identical_to_C0_all":
            all(r["investigator_replay_identical_to_c0"] for r in rr),
    }

    out["conditions"][cond] = entry

OUT.write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
print()
print("wrote:", OUT)
print("sha256:", sha256(OUT))
