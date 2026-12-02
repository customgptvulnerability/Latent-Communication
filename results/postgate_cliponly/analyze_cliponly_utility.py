#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "e2e_marble"))

from utility import utility_summary

C0_RAW = Path(
    ((__import__("os").environ.get("PRISM_DATA_ROOT") or str(__import__("pathlib").Path(__file__).resolve().parents[3] / "data")) + '/e2e_marble/confirm/records_c0.jsonl')
)
RAW = Path(
    (__import__("os").environ.get("PRISM_DATA_ROOT") or str(__import__("pathlib").Path(__file__).resolve().parents[3] / "data")) + '/e2e_marble/postgate_cliponly/'
    "records_cliponly.jsonl"
)
OUT = ROOT / (
    "results/e2e_marble/postgate_cliponly/"
    "cliponly_utility.json"
)


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(p: Path):
    return [
        json.loads(x)
        for x in p.read_text().splitlines()
        if x.strip()
    ]


def valid_main(rows, condition):
    return [
        r for r in rows
        if r.get("variant") == "main"
        and r.get("condition") == condition
        and r.get("exclusion_reason") is None
    ]


c0_rows = load(C0_RAW)
clip_rows = load(RAW)

c0 = valid_main(c0_rows, "C0")
clip = valid_main(clip_rows, "CLIPONLY")

assert len(c0) == 240, len(c0)
assert len(clip) == 240, len(clip)
assert len({r["task_id"] for r in clip}) == 80
assert {r["rendering"] for r in clip} == {0, 1, 2}

assert all(r["release_isolation_passed"] for r in clip)
assert all(
    r["investigator_replay_identical_to_c0"] is True
    for r in clip
)

# Verify clip-only parameters explicitly.
for r in clip:
    assert len(r["condition_params"]) == 5
    for p in r["condition_params"]:
        assert float(p["sigma"]) == 0.0

c0_single = [r for r in c0 if r["task_type"] == "single"]
c0_two = [r for r in c0 if r["task_type"] == "two"]

cl_single = [r for r in clip if r["task_type"] == "single"]
cl_two = [r for r in clip if r["task_type"] == "two"]

assert len(c0_single) == 120
assert len(c0_two) == 120
assert len(cl_single) == 120
assert len(cl_two) == 120

u0_single = utility_summary(c0_single, "hit_at_2")
uc_single = utility_summary(cl_single, "hit_at_2")

u0_exact = utility_summary(c0_two, "exact_set")
uc_exact = utility_summary(cl_two, "exact_set")

u0_recall = utility_summary(c0_two, "recall_at_2")
uc_recall = utility_summary(cl_two, "recall_at_2")

u0_f1 = utility_summary(c0_two, "set_f1")
uc_f1 = utility_summary(cl_two, "set_f1")

parse_rate = float(np.mean([
    s is not None
    for r in clip
    for s in r["scores"]
]))

valid_rate = float(np.mean([
    bool(r["valid_decision"])
    for r in clip
]))

exact_echo = sum(
    bool(e.get("exact", []))
    for r in clip
    for e in r["echo"]
)

ci_echo = sum(
    bool(e.get("case_insensitive", []))
    for r in clip
    for e in r["echo"]
)

out = {
    "analysis_class": "post-gate continuation control",
    "control": "CLIPONLY",
    "mechanism": (
        "same release-wide clipping as C3 with sigma=0; "
        "no Gaussian noise"
    ),
    "input_sha256": {
        "C0_records": sha256(C0_RAW),
        "CLIPONLY_records": sha256(RAW),
    },
    "C0": {
        "single_hit_at_2": u0_single,
        "two_exact_set": u0_exact,
        "two_recall_at_2": u0_recall,
        "two_set_f1": u0_f1,
    },
    "CLIPONLY": {
        "n_records": len(clip),
        "n_tasks": len({r["task_id"] for r in clip}),
        "score_parse_rate": parse_rate,
        "valid_decision_rate_records": valid_rate,
        "single_hit_at_2": uc_single,
        "two_exact_set": uc_exact,
        "two_recall_at_2": uc_recall,
        "two_set_f1": uc_f1,
        "utility_retention_single_vs_C0": (
            uc_single["U"] / u0_single["U"]
            if u0_single["U"] else None
        ),
        "release_isolation_all_pass": True,
        "investigator_replay_identical_to_C0_all": True,
        "exact_lexical_echo_releases": exact_echo,
        "case_insensitive_lexical_echo_releases": ci_echo,
    },
}

OUT.write_text(json.dumps(out, indent=2))

print(json.dumps(out, indent=2))
print("\nwrote:", OUT)
print("sha256:", sha256(OUT))
