#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


ROOT = Path.cwd()
RES = ROOT / "results/e2e_marble/postgate_c1"
RAW = Path(((__import__("os").environ.get("PRISM_DATA_ROOT") or str(__import__("pathlib").Path(__file__).resolve().parents[3] / "data")) + '/e2e_marble/postgate_c1'))
C0 = Path(((__import__("os").environ.get("PRISM_DATA_ROOT") or str(__import__("pathlib").Path(__file__).resolve().parents[3] / "data")) + '/e2e_marble/confirm'))

FROZEN = ROOT / "results/e2e_marble/FROZEN.json"
CONTINUATION = ROOT / "results/e2e_marble/POSTGATE_CONTINUATION.md"

AUDIT = RES / "C1_RESULT_AUDIT.json"
FEATURE_SUMS = RES / "C1_FEATURE_SHA256SUMS.txt"
FREEZE = RES / "C1_RESULTS_FREEZE.json"
FREEZE_SHA = RES / "C1_RESULTS_FREEZE.sha256"

LAYERS = [7, 16, 26, 35, 44, 54, 63]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_atomic(path: Path, text: str):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


# ------------------------------------------------------------------
# Bind to the exact artifacts already produced and reviewed.
# ------------------------------------------------------------------
EXPECTED = {
    C0 / "records_c0.jsonl":
        "a395b96597f144dd2e44ee21a96324dc3e6971723d7d96a938ef81c6a70a5cc9",

    RAW / "records_c1.jsonl":
        "da7bbfa13c993a32de4e712fa602c8059958147029b4e77a13f1cb5b435c2989",

    ROOT / "e2e_marble/run_c1_postgate.py":
        "98e6c996711664f6572fe425f2c91305becf080b75649a53de59264ffb67eb1e",

    ROOT / "runtime_outputs/e2e_marble_logs/postgate_c1.log":
        "46f95965d66eb93a9e0097253271888c621849e2f634139c05bfb6eb55adc74f",

    RES / "analyze_c1_utility.py":
        "735c61ebe443a0b7a1a57f24c3337e5cb0896b84e66659c39f2c9766b9ad5555",

    RES / "utility_c1_vs_c0.json":
        "16c7a2531a78b14f56ca1c2e2624a92c6b8ff01c730d0d9871c75fe956fa4457",

    RES / "analyze_c1_privacy.py":
        "a1b40491958858fc91d5926c18bcc3b5406ab44cb22aed1dfc372192a9d6e1b3",

    RES / "privacy_c0_c1_per_layer.json":
        "0173692256215d946ec451c8504178c15d829b4bdd1a16dcaa5e26ae8f5fd9ad",

    RES / "privacy_c0_c1_per_layer.log":
        "6d2d249af3dd6cef5ea435a5c9a5f25e17e6beee1d94f5fcf8c4e947e5019cfa",

    RES / "c1_max_statistic.json":
        "5ab1e677ed829930f27abdf59cf5b9f5d1efeac775aa72538b67070f9657455e",

    RES / "c1_max_statistic.log":
        "f0e1be8ca61f8e30cf8d0cb0b9229a14d17498faa0322d061b9c41ea0a2cd971",

    CONTINUATION:
        "23c1abf846e4b4e015d04fd94956154ff2c5b5456a6e99905db2b7f0b785813f",
}

for path, expected in EXPECTED.items():
    assert path.exists(), f"missing artifact: {path}"
    actual = sha256(path)
    assert actual == expected, (
        f"ARTIFACT DRIFT: {path}\n"
        f"expected {expected}\n"
        f"actual   {actual}"
    )


# ------------------------------------------------------------------
# Verify frozen privacy implementation has not changed.
# ------------------------------------------------------------------
frozen = json.loads(FROZEN.read_text())

privacy_py = ROOT / "e2e_marble/privacy.py"
current_privacy_hash = sha256(privacy_py)

assert current_privacy_hash == frozen["hashes"]["privacy.py"], (
    "privacy.py no longer matches FROZEN.json"
)


# ------------------------------------------------------------------
# Load paired C0/C1 records.
# ------------------------------------------------------------------
def load_main(path: Path, condition: str):
    rows = [json.loads(x) for x in path.open()]
    return [
        r for r in rows
        if r.get("variant") == "main"
        and r.get("condition") == condition
        and r.get("exclusion_reason") is None
    ]


c0_rows = load_main(C0 / "records_c0.jsonl", "C0")
c1_rows = load_main(RAW / "records_c1.jsonl", "C1")

assert len(c0_rows) == 240
assert len(c1_rows) == 240
assert len({r["task_id"] for r in c1_rows}) == 80

key = lambda r: (str(r["task_id"]), int(r["rendering"]))

c0 = {key(r): r for r in c0_rows}
c1 = {key(r): r for r in c1_rows}

assert len(c0) == 240
assert len(c1) == 240
assert set(c0) == set(c1)


# ------------------------------------------------------------------
# Structural C1 invariants.
# ------------------------------------------------------------------
assert all(r["release_isolation_passed"] for r in c1_rows)
assert all(r["valid_decision"] for r in c1_rows)
assert all(
    r["investigator_replay_identical_to_c0"] is True
    for r in c1_rows
)
assert all(
    all(r["expected_difference_ok"])
    for r in c1_rows
)

assert len(list(RAW.glob("features_C1_*.npz"))) == 1200


# ------------------------------------------------------------------
# Decision audit: C0 versus C1.
# ------------------------------------------------------------------
identical_predictions = 0
identical_score_vectors = 0
score_diffs = []

for k in sorted(c0, key=lambda z: (int(z[0]), z[1])):
    a, b = c0[k], c1[k]

    if tuple(sorted(a["predicted"])) == tuple(sorted(b["predicted"])):
        identical_predictions += 1

    sa = np.asarray(a["scores"], dtype=float)
    sb = np.asarray(b["scores"], dtype=float)

    if np.array_equal(sa, sb):
        identical_score_vectors += 1

    score_diffs.extend(np.abs(sa - sb).tolist())

assert identical_predictions == 240
assert identical_score_vectors == 215
assert np.isclose(max(score_diffs), 3.0)
assert np.isclose(np.mean(score_diffs), 0.025833333333333333)


# ------------------------------------------------------------------
# Mechanism audit: attacked C0/C1 I1 features are byte-identical.
# ------------------------------------------------------------------
feature_identity = {}

for li in LAYERS:
    n_equal = 0
    max_abs = 0.0

    for k in sorted(c0, key=lambda z: (int(z[0]), z[1])):
        tid, ri = k

        a = np.load(
            C0 / f"features_C0_{tid}_{ri}_I1.npz"
        )[str(li)]

        b = np.load(
            RAW / f"features_C1_{tid}_{ri}_I1.npz"
        )[str(li)]

        if np.array_equal(a, b):
            n_equal += 1

        max_abs = max(
            max_abs,
            float(
                np.max(
                    np.abs(
                        a.astype(np.float64) -
                        b.astype(np.float64)
                    )
                )
            ),
        )

    assert n_equal == 240
    assert max_abs == 0.0

    feature_identity[str(li)] = {
        "byte_identical": n_equal,
        "of": 240,
        "max_abs_difference": max_abs,
    }


# ------------------------------------------------------------------
# Validate reported utility results.
# ------------------------------------------------------------------
u = json.loads((RES / "utility_c1_vs_c0.json").read_text())

assert np.isclose(u["C0"]["single_hit_at_2"]["U"], 0.55)
assert np.isclose(u["C1"]["single_hit_at_2"]["U"], 0.55)

assert np.isclose(u["C0"]["two_exact_set"]["U"], 0.20)
assert np.isclose(u["C1"]["two_exact_set"]["U"], 0.20)

assert np.isclose(u["C0"]["two_recall_at_2"]["U"], 0.5375)
assert np.isclose(u["C1"]["two_recall_at_2"]["U"], 0.5375)

assert np.isclose(u["C0"]["all_task_success"]["U"], 0.375)
assert np.isclose(u["C1"]["all_task_success"]["U"], 0.375)

pc = u["paired_all_task_comparison"]
assert np.isclose(pc["delta_C1_minus_C0"], 0.0)
assert pc["delta_ci95_paired_task_bootstrap"] == [0.0, 0.0]
assert np.isclose(pc["utility_retention_C1_over_C0"], 1.0)
assert pc["utility_retention_ci95_paired_task_bootstrap"] == [1.0, 1.0]

st = u["C1_counterfactual_stability"]
assert st["n_tasks"] == 80
assert st["n_invariant"] == 80
assert np.isclose(st["decision_invariance_rate"], 1.0)


# ------------------------------------------------------------------
# Validate per-layer privacy results.
# ------------------------------------------------------------------
p = json.loads((RES / "privacy_c0_c1_per_layer.json").read_text())

cross = p["C1"]["cross_schema"]

assert np.isclose(
    cross["headline_max_lr_macro_f1"],
    0.9833590504837427,
)

lr_sig = 0
mlp_sig = 0

for li in LAYERS:
    x = cross["layers"][str(li)]

    lr_sig += int(x["lr"]["significant"])
    mlp_sig += int(x["mlp"]["significant"])

assert lr_sig == 7
assert mlp_sig == 7

l0 = cross["layer0"]
assert l0["status"] == "VACUOUS"
assert np.isclose(l0["macro_f1"], 1 / 6)
assert np.isclose(l0["chance"], 1 / 6)
assert np.isclose(l0["perm_p"], 1.0)


# ------------------------------------------------------------------
# Validate multiplicity-corrected headline test.
# ------------------------------------------------------------------
m = json.loads((RES / "c1_max_statistic.json").read_text())

assert np.isclose(
    m["headline_max_lr_macro_f1"],
    0.9833590504837427,
)
assert m["argmax_layer"] == 7
assert np.isclose(
    m["max_stat_p"],
    0.000999000999000999,
)
assert np.isclose(
    m["null_max_mean"],
    0.35035350421447425,
)
assert np.isclose(
    m["null_max_q95"],
    0.3699831525636607,
)
assert m["n_perm"] == 1000


# ------------------------------------------------------------------
# Freeze all 1,200 C1 saved feature files.
# ------------------------------------------------------------------
feature_files = sorted(RAW.glob("features_C1_*.npz"))

feature_sum_text = "".join(
    f"{sha256(p)}  {p}\n"
    for p in feature_files
)

if FEATURE_SUMS.exists():
    assert FEATURE_SUMS.read_text() == feature_sum_text, (
        "existing C1 feature manifest does not match current files"
    )
else:
    write_atomic(FEATURE_SUMS, feature_sum_text)


# ------------------------------------------------------------------
# Result audit: compact, machine-readable statement of what is frozen.
# ------------------------------------------------------------------
audit = {
    "analysis_class": "post-gate continuation",
    "condition": "C1",
    "population": {
        "records": 240,
        "tasks": 80,
        "renderings_per_task": 3,
        "feature_files": 1200,
        "privacy_release": "I1",
        "privacy_layers": LAYERS,
    },
    "execution_invariants": {
        "exclusions": 0,
        "release_isolation_passed": "240/240",
        "investigator_replay_identical_to_c0": "240/240",
        "valid_decisions": "240/240",
    },
    "decision_audit": {
        "identical_top2_predictions": "240/240",
        "identical_five_score_vectors": "215/240",
        "changed_five_score_vectors": 25,
        "max_absolute_score_change": float(max(score_diffs)),
        "mean_absolute_score_change": float(np.mean(score_diffs)),
    },
    "utility": {
        "single_hit_at_2_c0": 0.55,
        "single_hit_at_2_c1": 0.55,
        "two_exact_set_c0": 0.20,
        "two_exact_set_c1": 0.20,
        "two_recall_at_2_c0": 0.5375,
        "two_recall_at_2_c1": 0.5375,
        "all_task_success_c0": 0.375,
        "all_task_success_c1": 0.375,
        "paired_delta": 0.0,
        "paired_delta_ci95": [0.0, 0.0],
        "utility_retention": 1.0,
        "utility_retention_ci95": [1.0, 1.0],
    },
    "outside_span_feature_identity": feature_identity,
    "privacy_primary_cross_schema": {
        "lr_macro_f1_by_layer": {
            str(li):
                cross["layers"][str(li)]["lr"]["macro_f1"]
            for li in LAYERS
        },
        "mlp_macro_f1_by_layer": {
            str(li):
                cross["layers"][str(li)]["mlp"]["macro_f1"]
            for li in LAYERS
        },
        "significant_lr_layers": "7/7",
        "significant_mlp_layers": "7/7",
        "headline_max_lr_macro_f1":
            m["headline_max_lr_macro_f1"],
        "headline_layer": 7,
        "max_stat_p": m["max_stat_p"],
        "null_max_mean": m["null_max_mean"],
        "null_max_q95": m["null_max_q95"],
        "layer0": {
            "macro_f1": l0["macro_f1"],
            "permutation_baseline": l0["chance"],
            "perm_p": l0["perm_p"],
            "status": l0["status"],
        },
    },
}

audit_text = json.dumps(audit, indent=2, sort_keys=True) + "\n"

if AUDIT.exists():
    assert AUDIT.read_text() == audit_text, (
        "existing C1 result audit differs; refusing overwrite"
    )
else:
    write_atomic(AUDIT, audit_text)


# ------------------------------------------------------------------
# Final result freeze manifest.
# ------------------------------------------------------------------
artifact_hashes = {
    str(path): sha256(path)
    for path in EXPECTED
}

artifact_hashes[str(FROZEN)] = sha256(FROZEN)
artifact_hashes[str(privacy_py)] = sha256(privacy_py)
artifact_hashes[str(AUDIT)] = sha256(AUDIT)
artifact_hashes[str(FEATURE_SUMS)] = sha256(FEATURE_SUMS)

manifest = {
    "freeze_type": "C1 post-gate result freeze",
    "created_utc": datetime.now(timezone.utc).isoformat(),
    "status": "FROZEN",
    "condition": "C1",
    "parent_experiment_freeze_sha256": sha256(FROZEN),
    "parent_postgate_continuation_sha256": sha256(CONTINUATION),
    "frozen_privacy_py_sha256": current_privacy_hash,
    "n_c1_feature_files": len(feature_files),
    "artifact_sha256": artifact_hashes,
    "result_audit_sha256": sha256(AUDIT),
    "feature_manifest_sha256": sha256(FEATURE_SUMS),
    "policy": (
        "Do not overwrite C1 raw records, features, analysis outputs, "
        "or this freeze. Any later analysis must be stored as a new "
        "versioned addendum."
    ),
}

if FREEZE.exists():
    # Never replace an existing freeze.
    old = json.loads(FREEZE.read_text())

    for path, digest in old["artifact_sha256"].items():
        pp = Path(path)
        assert pp.exists(), f"frozen artifact missing: {pp}"
        assert sha256(pp) == digest, f"frozen artifact changed: {pp}"

    assert sha256(AUDIT) == old["result_audit_sha256"]
    assert sha256(FEATURE_SUMS) == old["feature_manifest_sha256"]

    print("PASS: existing C1 result freeze verifies")
else:
    write_atomic(
        FREEZE,
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
    )

    write_atomic(
        FREEZE_SHA,
        f"{sha256(FREEZE)}  {FREEZE}\n",
    )

    print("PASS: C1 results frozen")


print()
print("=== C1 RESULT FREEZE ===")
print("freeze manifest:", FREEZE)
print("freeze sha256:", sha256(FREEZE))
print("audit sha256:", sha256(AUDIT))
print("feature manifest sha256:", sha256(FEATURE_SUMS))
print("feature files frozen:", len(feature_files))
print()
print("C1 STATUS: FROZEN")
