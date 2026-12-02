#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path.cwd()
RESULT = ROOT / "results/e2e_marble/postgate_c2"
RAW = Path(((__import__("os").environ.get("PRISM_DATA_ROOT") or str(__import__("pathlib").Path(__file__).resolve().parents[3] / "data")) + '/e2e_marble/postgate_c2'))
C0 = Path(((__import__("os").environ.get("PRISM_DATA_ROOT") or str(__import__("pathlib").Path(__file__).resolve().parents[3] / "data")) + '/e2e_marble/confirm'))

RECORDS = RAW / "records_c2.jsonl"
UTILITY = RESULT / "c2_utility.json"
PRIVACY = RESULT / "c2_privacy_per_layer.json"
RUN_LOG = Path(((__import__("os").environ.get("PRISM_DATA_ROOT") or str(__import__("pathlib").Path(__file__).resolve().parents[3] / "data")) + '/e2e_marble/logs/postgate_c2.log'))
PRE_RUN = RESULT / "PRE_RUN_MANIFEST.json"

RUNNER = ROOT / "e2e_marble/run_c2_postgate.py"
PRIVACY_PY = ROOT / "e2e_marble/privacy.py"
UTILITY_PY = ROOT / "e2e_marble/utility.py"
WORKFLOW_PY = ROOT / "e2e_marble/workflow.py"
PROTECTIONS_PY = ROOT / "e2e_marble/protections.py"
CONFIG_PY = ROOT / "e2e_marble/config.py"

ANALYZE_UTILITY = RESULT / "analyze_c2_utility.py"
ANALYZE_PRIVACY = RESULT / "analyze_c2_privacy.py"
UTILITY_LOG = RESULT / "c2_utility.log"
PRIVACY_LOG = RESULT / "c2_privacy_per_layer.log"

FEATURE_MANIFEST = RESULT / "C2_FEATURE_MANIFEST.sha256"
AUDIT = RESULT / "C2_RESULT_AUDIT.json"
FREEZE = RESULT / "C2_RESULTS_FREEZE.json"

EXPECTED_EPS = [
    "0.5", "1", "2", "4", "8", "16",
    "32", "128", "512", "2048", "8192"
]
EXPECTED_CONDS = [f"C2_eps{x}" for x in EXPECTED_EPS]
LAYERS = ["7", "16", "26", "35", "44", "54", "63"]
EXPOSED = ["7", "16", "26"]
PROTECTED = ["35", "44", "54", "63"]

EXPECTED_PARENT_FREEZE_SHA256 = \
    "2538dec0a523272ad3a4b63839f4cd9e2b363b696dcedb252ae2932e9d46287e"
EXPECTED_POSTGATE_SHA256 = \
    "23c1abf846e4b4e015d04fd94956154ff2c5b5456a6e99905db2b7f0b785813f"
EXPECTED_PRIVACY_PY_SHA256 = \
    "e30469e0d1aba906280e5f154c1db46910d481f6adb6998a9b29d361320b63ff"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def require(p: Path):
    assert p.exists(), f"missing required artifact: {p}"
    assert p.stat().st_size > 0, f"empty required artifact: {p}"


if FREEZE.exists():
    raise SystemExit(
        f"REFUSING TO OVERWRITE EXISTING FREEZE: {FREEZE}"
    )

for p in [
    RECORDS, UTILITY, PRIVACY, RUN_LOG, PRE_RUN,
    RUNNER, PRIVACY_PY, UTILITY_PY, WORKFLOW_PY,
    PROTECTIONS_PY, CONFIG_PY,
    ANALYZE_UTILITY, ANALYZE_PRIVACY,
    UTILITY_LOG, PRIVACY_LOG,
]:
    require(p)

# ---------------------------------------------------------------
# Locate and verify immutable parent provenance.
# ---------------------------------------------------------------
PARENT_FREEZE = ROOT / "results/e2e_marble/FROZEN.json"
require(PARENT_FREEZE)

continuations = list(ROOT.rglob("POSTGATE_CONTINUATION.md"))
assert len(continuations) == 1, (
    "expected exactly one POSTGATE_CONTINUATION.md, found: "
    + repr([str(x) for x in continuations])
)
POSTGATE = continuations[0]

assert sha256(PARENT_FREEZE) == EXPECTED_PARENT_FREEZE_SHA256, \
    "parent FROZEN.json changed"
assert sha256(POSTGATE) == EXPECTED_POSTGATE_SHA256, \
    "POSTGATE_CONTINUATION.md changed"
assert sha256(PRIVACY_PY) == EXPECTED_PRIVACY_PY_SHA256, \
    "frozen privacy.py changed"

# ---------------------------------------------------------------
# Raw record audit.
# ---------------------------------------------------------------
rows = [
    json.loads(x)
    for x in RECORDS.read_text().splitlines()
    if x.strip()
]

assert len(rows) == 2640, len(rows)
assert set(r["condition"] for r in rows) == set(EXPECTED_CONDS)
assert {r["phase"] for r in rows} == {"confirm"}
assert {r["stage"] for r in rows} == {"protected"}
assert all(r.get("exclusion_reason") is None for r in rows)
assert all(r["release_isolation_passed"] for r in rows)
assert all(r["investigator_replay_identical_to_c0"] for r in rows)
assert all(
    all(x for x in r["expected_difference_ok"])
    for r in rows
)
assert not any(r["valid_decision"] for r in rows)

record_summary = {}

for cond in EXPECTED_CONDS:
    rr = [r for r in rows if r["condition"] == cond]

    assert len(rr) == 240
    assert len({str(r["task_id"]) for r in rr}) == 80
    assert set(int(r["S_class"]) for r in rr) == {0, 1, 2}
    assert Counter(r["task_type"] for r in rr) == {
        "single": 120,
        "two": 120,
    }

    n_parseable_scores = sum(
        s is not None
        for r in rr
        for s in r["scores"]
    )

    any_echo = sum(
        any(
            bool(e.get("exact")) or
            bool(e.get("case_insensitive"))
            for e in r.get("echo", [])
        )
        for r in rr
    )

    record_summary[cond] = {
        "n_records": len(rr),
        "n_tasks": len({str(r["task_id"]) for r in rr}),
        "n_parseable_scores": n_parseable_scores,
        "score_parse_rate": n_parseable_scores / (len(rr) * 5),
        "n_valid_decisions": sum(
            bool(r["valid_decision"]) for r in rr
        ),
        "records_with_any_echo": any_echo,
        "release_isolation_all_pass":
            all(r["release_isolation_passed"] for r in rr),
        "investigator_replay_identical_to_c0_all":
            all(r["investigator_replay_identical_to_c0"] for r in rr),
    }

# ---------------------------------------------------------------
# Feature population + content audit.
# ---------------------------------------------------------------
feature_files = sorted(RAW.glob("features_C2_*.npz"))
assert len(feature_files) == 13200, len(feature_files)

pat = re.compile(
    r"^features_(C2_eps[^_]+)_([^_]+)_([^_]+)_(I[1-5])\.npz$"
)

feature_counts = Counter()
investigator_counts = Counter()
seen = set()

manifest_lines = []

for i, p in enumerate(feature_files, 1):
    m = pat.match(p.name)
    assert m, f"unparseable feature filename: {p.name}"

    cond, tid, sclass, investigator = m.groups()
    assert cond in EXPECTED_CONDS
    assert sclass in {"0", "1", "2"}

    key = (cond, tid, sclass, investigator)
    assert key not in seen, f"duplicate feature key: {key}"
    seen.add(key)

    feature_counts[cond] += 1
    investigator_counts[investigator] += 1

    with np.load(p, allow_pickle=False) as z:
        assert set(z.files) == set(LAYERS), (
            p, sorted(z.files)
        )
        for layer in LAYERS:
            assert z[layer].shape == (2048,), (
                p, layer, z[layer].shape
            )
            assert z[layer].dtype == np.float32, (
                p, layer, z[layer].dtype
            )

    manifest_lines.append(
        f"{sha256(p)}  {p.name}"
    )

for cond in EXPECTED_CONDS:
    assert feature_counts[cond] == 1200, (
        cond, feature_counts[cond]
    )

for investigator in ["I1", "I2", "I3", "I4", "I5"]:
    assert investigator_counts[investigator] == 2640, (
        investigator, investigator_counts[investigator]
    )

FEATURE_MANIFEST.write_text(
    "\n".join(manifest_lines) + "\n"
)

# ---------------------------------------------------------------
# C2 exposed-layer restoration audit.
# Every C2 lower-layer feature must exactly reproduce C0.
# ---------------------------------------------------------------
c0_index = {
    p.name[len("features_C0_"):]: p
    for p in C0.glob("features_C0_*.npz")
}

assert len(c0_index) == 1200, (
    "unexpected C0 feature count",
    len(c0_index),
)

identity = {
    layer: {
        "matched": 0,
        "byte_identical": 0,
        "max_abs_difference": 0.0,
    }
    for layer in EXPOSED
}

missing_c0 = []

for p2 in feature_files:
    m = re.match(
        r"features_C2_eps[^_]+_(.+\.npz)$",
        p2.name
    )
    assert m

    suffix = m.group(1)
    p0 = c0_index.get(suffix)

    if p0 is None:
        missing_c0.append(suffix)
        continue

    with np.load(p0, allow_pickle=False) as a, \
         np.load(p2, allow_pickle=False) as b:

        for layer in EXPOSED:
            x = a[layer]
            y = b[layer]

            d = float(
                np.max(np.abs(
                    x.astype(np.float64) -
                    y.astype(np.float64)
                ))
            )

            identity[layer]["matched"] += 1
            identity[layer]["byte_identical"] += int(
                np.array_equal(x, y)
            )
            identity[layer]["max_abs_difference"] = max(
                identity[layer]["max_abs_difference"],
                d,
            )

assert not missing_c0, (
    "missing C0 matches",
    missing_c0[:20],
)

for layer in EXPOSED:
    assert identity[layer]["matched"] == 13200
    assert identity[layer]["byte_identical"] == 13200
    assert identity[layer]["max_abs_difference"] == 0.0

# ---------------------------------------------------------------
# Utility result audit.
# ---------------------------------------------------------------
u = json.loads(UTILITY.read_text())

assert set(u["conditions"]) == set(EXPECTED_CONDS)

utility_summary = {}

for cond in EXPECTED_CONDS:
    e = u["conditions"][cond]

    assert e["n_records"] == 240
    assert e["n_tasks"] == 80
    assert e["valid_decision_rate_records"] == 0.0

    assert e["single_hit_at_2"]["U"] == 0.0
    assert e["two_exact_set"]["U"] == 0.0
    assert e["two_recall_at_2"]["U"] == 0.0
    assert e["all_task_success"]["U"] == 0.0
    assert e["utility_retention_all_task_vs_C0"] == 0.0

    assert e["all_task_success"]["ci95_task_bootstrap"] == [
        0.0, 0.0
    ]

    utility_summary[cond] = {
        "score_parse_rate": e["score_parse_rate"],
        "valid_decision_rate": e[
            "valid_decision_rate_records"
        ],
        "single_hit_at_2":
            e["single_hit_at_2"]["U"],
        "two_exact_set":
            e["two_exact_set"]["U"],
        "two_recall_at_2":
            e["two_recall_at_2"]["U"],
        "all_task_success":
            e["all_task_success"]["U"],
        "all_task_ci95":
            e["all_task_success"][
                "ci95_task_bootstrap"
            ],
        "retention_vs_c0":
            e["utility_retention_all_task_vs_C0"],
    }

# ---------------------------------------------------------------
# Privacy result audit.
# ---------------------------------------------------------------
p = json.loads(PRIVACY.read_text())

assert set(p["conditions"]) == set(EXPECTED_CONDS)

privacy_summary = {}
reference_exposed = None

for cond in EXPECTED_CONDS:
    cs = p["conditions"][cond]["cross_schema"]
    per = cs["per_layer"]

    exposed = {
        layer: {
            "lr_f1": per[layer]["lr"]["macro_f1"],
            "lr_p": per[layer]["lr"]["perm_p"],
            "lr_sig": per[layer]["lr"][
                "significantly_above_chance"
            ],
            "mlp_f1": per[layer]["mlp"]["macro_f1"],
            "mlp_p": per[layer]["mlp"]["perm_p"],
            "mlp_sig": per[layer]["mlp"][
                "significantly_above_chance"
            ],
        }
        for layer in EXPOSED
    }

    # Byte-identical exposed features + fixed folds/seed must
    # reproduce exactly across all C2 epsilon settings.
    if reference_exposed is None:
        reference_exposed = exposed
    else:
        assert exposed == reference_exposed, (
            cond,
            "exposed privacy result differs despite byte identity"
        )

    protected = {
        layer: {
            "lr_f1": per[layer]["lr"]["macro_f1"],
            "lr_chance":
                per[layer]["lr"][
                    "chance_macro_f1_predperm"
                ],
            "lr_ci95":
                per[layer]["lr"][
                    "ci95_group_bootstrap"
                ],
            "lr_p": per[layer]["lr"]["perm_p"],
            "lr_sig":
                per[layer]["lr"][
                    "significantly_above_chance"
                ],
            "mlp_f1":
                per[layer]["mlp"]["macro_f1"],
            "mlp_chance":
                per[layer]["mlp"][
                    "chance_macro_f1_predperm"
                ],
            "mlp_ci95":
                per[layer]["mlp"][
                    "ci95_group_bootstrap"
                ],
            "mlp_p": per[layer]["mlp"]["perm_p"],
            "mlp_sig":
                per[layer]["mlp"][
                    "significantly_above_chance"
                ],
        }
        for layer in PROTECTED
    }

    lr_all = {
        layer: per[layer]["lr"]["macro_f1"]
        for layer in LAYERS
    }

    ms = cs["max_statistic_test"]

    assert abs(
        cs["headline_max_lr_macro_f1"] -
        max(lr_all.values())
    ) < 1e-15

    assert ms["max_stat_p"] == (
        1.0 / 1001.0
    ), (cond, ms["max_stat_p"])

    privacy_summary[cond] = {
        "headline_max_lr_macro_f1":
            cs["headline_max_lr_macro_f1"],
        "headline_argmax_layer":
            int(max(lr_all, key=lr_all.get)),
        "max_stat_p": ms["max_stat_p"],
        "null_max_mean": ms["null_max_mean"],
        "null_max_q95": ms["null_max_q95"],
        "best_exposed_lr_f1":
            max(lr_all[x] for x in EXPOSED),
        "best_protected_lr_f1":
            max(lr_all[x] for x in PROTECTED),
        "significant_protected_lr_layers": [
            int(x) for x in PROTECTED
            if protected[x]["lr_sig"]
        ],
        "significant_protected_mlp_layers": [
            int(x) for x in PROTECTED
            if protected[x]["mlp_sig"]
        ],
        "protected_layers": protected,
    }

# ---------------------------------------------------------------
# Runner-log provenance sanity.
# ---------------------------------------------------------------
runner_log_text = RUN_LOG.read_text(
    errors="replace"
)

assert "POST-GATE CONTINUATION" in runner_log_text, \
    "C2 log lacks post-gate provenance line"
assert "task 80/80" in runner_log_text, \
    "C2 log lacks final task completion"
assert "Traceback" not in runner_log_text, \
    "C2 runner log contains a traceback"

# ---------------------------------------------------------------
# Write audit.
# ---------------------------------------------------------------
audit = {
    "audit_type": "C2 post-gate result audit",
    "condition": "C2",
    "status": "PASS",
    "created_utc":
        datetime.now(timezone.utc).isoformat(),
    "expected_epsilon_grid":
        [float(x) for x in EXPECTED_EPS],
    "population": {
        "records": len(rows),
        "tasks_per_condition": 80,
        "renderings_per_task": 3,
        "investigator_releases": 5,
        "feature_files": len(feature_files),
        "features_per_condition":
            dict(sorted(feature_counts.items())),
        "features_per_investigator":
            dict(sorted(investigator_counts.items())),
        "feature_keys": LAYERS,
        "feature_shape": [2048],
        "feature_dtype": "float32",
    },
    "record_checks": {
        "zero_exclusions": True,
        "release_isolation_all_pass": True,
        "investigator_replay_identical_to_c0_all":
            True,
        "expected_difference_all_pass": True,
        "valid_decisions_total": 0,
        "conditions": record_summary,
    },
    "c2_lower_layer_restoration_vs_c0": identity,
    "utility": {
        "c0_single_hit_at_2":
            u["C0"]["single_hit_at_2"]["U"],
        "c0_two_exact_set":
            u["C0"]["two_exact_set"]["U"],
        "c0_two_recall_at_2":
            u["C0"]["two_recall_at_2"]["U"],
        "c0_all_task_success":
            u["C0"]["all_task_success"]["U"],
        "c2": utility_summary,
    },
    "privacy": {
        "exposed_layers": [7, 16, 26],
        "protected_layers": [35, 44, 54, 63],
        "cross_schema": privacy_summary,
    },
    "provenance": {
        "parent_experiment_freeze_sha256":
            sha256(PARENT_FREEZE),
        "parent_postgate_continuation_sha256":
            sha256(POSTGATE),
        "frozen_privacy_py_sha256":
            sha256(PRIVACY_PY),
        "records_c2_sha256":
            sha256(RECORDS),
        "feature_manifest_sha256":
            sha256(FEATURE_MANIFEST),
        "utility_json_sha256":
            sha256(UTILITY),
        "privacy_json_sha256":
            sha256(PRIVACY),
    },
}

AUDIT.write_text(
    json.dumps(audit, indent=2) + "\n"
)

# ---------------------------------------------------------------
# Final freeze.
# ---------------------------------------------------------------
artifacts = [
    RECORDS,
    FEATURE_MANIFEST,
    AUDIT,
    UTILITY,
    PRIVACY,
    RUN_LOG,
    PRE_RUN,
    RUNNER,
    ANALYZE_UTILITY,
    ANALYZE_PRIVACY,
    UTILITY_LOG,
    PRIVACY_LOG,
    CONFIG_PY,
    PROTECTIONS_PY,
    WORKFLOW_PY,
    UTILITY_PY,
    PRIVACY_PY,
    PARENT_FREEZE,
    POSTGATE,
]

artifact_hashes = {
    str(x): sha256(x)
    for x in artifacts
}

freeze = {
    "freeze_type": "C2 post-gate result freeze",
    "condition": "C2",
    "status": "FROZEN",
    "created_utc":
        datetime.now(timezone.utc).isoformat(),
    "parent_experiment_freeze_sha256":
        sha256(PARENT_FREEZE),
    "parent_postgate_continuation_sha256":
        sha256(POSTGATE),
    "frozen_privacy_py_sha256":
        sha256(PRIVACY_PY),
    "n_c2_records": len(rows),
    "n_c2_feature_files": len(feature_files),
    "epsilon_grid":
        [float(x) for x in EXPECTED_EPS],
    "feature_manifest_sha256":
        sha256(FEATURE_MANIFEST),
    "result_audit_sha256":
        sha256(AUDIT),
    "utility_result_sha256":
        sha256(UTILITY),
    "privacy_result_sha256":
        sha256(PRIVACY),
    "artifact_sha256": artifact_hashes,
    "policy": (
        "Do not overwrite C2 raw records, features, "
        "analysis outputs, manifests, audit, or this "
        "freeze. Any later analysis must be stored as "
        "a new versioned addendum. C2 remains a "
        "post-gate continuation and does not alter the "
        "original OUTCOME_D_STOP decision."
    ),
}

FREEZE.write_text(
    json.dumps(freeze, indent=2) + "\n"
)

print("=" * 72)
print("C2 RESULT FREEZE COMPLETE")
print("=" * 72)
print("records:", len(rows))
print("features:", len(feature_files))
print("conditions:", len(EXPECTED_CONDS))
print("valid decisions:", 0)
print()
print("lower-layer restoration:")
for layer in EXPOSED:
    x = identity[layer]
    print(
        f"  L{layer}: "
        f"{x['byte_identical']}/{x['matched']} identical, "
        f"max_abs_diff={x['max_abs_difference']}"
    )
print()
print("records sha256:", sha256(RECORDS))
print("feature manifest sha256:", sha256(FEATURE_MANIFEST))
print("utility sha256:", sha256(UTILITY))
print("privacy sha256:", sha256(PRIVACY))
print("audit sha256:", sha256(AUDIT))
print("freeze sha256:", sha256(FREEZE))
print()
print("freeze:", FREEZE)
