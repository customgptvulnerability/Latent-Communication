#!/usr/bin/env python3
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "e2e_marble"))

import config as C
import privacy as PV


C0_DIR = Path(((__import__("os").environ.get("PRISM_DATA_ROOT") or str(__import__("pathlib").Path(__file__).resolve().parents[3] / "data")) + '/e2e_marble/confirm'))
C1_DIR = Path(((__import__("os").environ.get("PRISM_DATA_ROOT") or str(__import__("pathlib").Path(__file__).resolve().parents[3] / "data")) + '/e2e_marble/postgate_c1'))

C0_RECORDS = C0_DIR / "records_c0.jsonl"
OUT = ROOT / "results/e2e_marble/postgate_c1/privacy_c0_c1_per_layer.json"

LAYERS = list(C.PRIMARY_LAYERS)
PRIMARY_RELEASE = C.PRIMARY_RELEASE


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ------------------------------------------------------------
# Verify that the analysis code is still the frozen code.
# ------------------------------------------------------------
frozen = json.loads(
    (ROOT / "results/e2e_marble/FROZEN.json").read_text()
)

privacy_hash = sha256(ROOT / "e2e_marble/privacy.py")
expected_privacy_hash = frozen["hashes"]["privacy.py"]

assert privacy_hash == expected_privacy_hash, (
    "privacy.py differs from the frozen experiment\n"
    f"expected: {expected_privacy_hash}\n"
    f"current:  {privacy_hash}"
)


# ------------------------------------------------------------
# Metadata comes from the immutable C0 confirmatory population.
# ------------------------------------------------------------
rows = [
    json.loads(x)
    for x in C0_RECORDS.open()
]

rows = [
    r for r in rows
    if r.get("variant") == "main"
    and r.get("condition") == "C0"
    and r.get("exclusion_reason") is None
]

rows = sorted(
    rows,
    key=lambda r: (int(r["task_id"]), int(r["rendering"]))
)

assert len(rows) == 240
assert len({r["task_id"] for r in rows}) == 80
assert len({r["family_id"] for r in rows}) == 8
assert sorted({r["rendering"] for r in rows}) == [0, 1, 2]

y = np.asarray([int(r["S_class"]) for r in rows])
family = np.asarray([r["family_id"] for r in rows])
task_ids = np.asarray([int(r["task_id"]) for r in rows])

K = int(y.max()) + 1
assert K == 3
assert np.bincount(y).tolist() == [80, 80, 80]


# ------------------------------------------------------------
# Layer-0 control.
#
# C1 is applied to the released KV cache after encoding, so the
# embedding-level control is condition-independent. Reuse the
# frozen C0 layer-0 object for exactly the same task/rendering.
# ------------------------------------------------------------
layer0 = []

for r in rows:
    tid = r["task_id"]
    ri = r["rendering"]
    p = C0_DIR / f"layer0_{tid}_{ri}.npy"

    if not p.exists():
        raise FileNotFoundError(
            f"missing layer-0 control: {p}"
        )

    layer0.append(np.load(p))

layer0 = np.stack(layer0)


def load_features(base, condition):
    feats = {li: [] for li in LAYERS}
    seen = []

    for r in rows:
        tid = r["task_id"]
        ri = r["rendering"]

        p = (
            base /
            f"features_{condition}_{tid}_{ri}_{PRIMARY_RELEASE}.npz"
        )

        if not p.exists():
            raise FileNotFoundError(p)

        z = np.load(p)

        assert set(z.files) == {str(x) for x in LAYERS}

        for li in LAYERS:
            v = z[str(li)]
            assert v.shape == (2048,), (p, li, v.shape)
            assert np.isfinite(v).all(), (p, li)
            feats[li].append(v)

        seen.append(p)

    assert len(seen) == 240

    return {
        li: np.stack(feats[li])
        for li in LAYERS
    }


print("loading C0 I1 features ...")
X0 = load_features(C0_DIR, "C0")

print("loading C1 I1 features ...")
X1 = load_features(C1_DIR, "C1")


# ------------------------------------------------------------
# Sanity: C1 should actually alter the released representation.
# ------------------------------------------------------------
diff = {}

for li in LAYERS:
    d = np.linalg.norm(
        X1[li].astype(np.float64) -
        X0[li].astype(np.float64),
        axis=1
    )

    diff[str(li)] = {
        "n_changed": int(np.sum(d > 0)),
        "fraction_changed": float(np.mean(d > 0)),
        "mean_l2_C1_minus_C0": float(d.mean()),
        "max_l2_C1_minus_C0": float(d.max()),
    }


# ------------------------------------------------------------
# Frozen privacy evaluation.
#
# with_max_stat=False here because the max-statistic test requires
# 1,000 complete cross-schema refits and is run separately below.
#
# The per-layer stats still use the frozen N_PERM=1000 chance and
# permutation-p definitions and N_BOOT=1000 group-bootstrap CIs.
# ------------------------------------------------------------
print("evaluating C0 per-layer privacy ...")

R0 = PV.evaluate_condition(
    X0,
    layer0,
    y,
    family,
    task_ids,
    K,
    LAYERS,
    with_max_stat=False,
)

print("evaluating C1 per-layer privacy ...")

R1 = PV.evaluate_condition(
    X1,
    layer0,
    y,
    family,
    task_ids,
    K,
    LAYERS,
    with_max_stat=False,
)


def concise(res):
    out = {}

    for scheme in ("cross_schema", "within_schema"):
        rr = res[scheme]

        out[scheme] = {
            "headline_max_lr_macro_f1":
                rr["headline_max_lr_macro_f1"],
            "layers": {},
        }

        for li in LAYERS:
            x = rr["per_layer"][str(li)]

            out[scheme]["layers"][str(li)] = {
                "lr": {
                    "macro_f1": x["lr"]["macro_f1"],
                    "chance": x["lr"]["chance_macro_f1_predperm"],
                    "ratio": x["lr"]["ratio_to_chance"],
                    "ci95": x["lr"]["ci95_group_bootstrap"],
                    "perm_p": x["lr"]["perm_p"],
                    "significant":
                        x["lr"]["significantly_above_chance"],
                },
                "mlp": {
                    "macro_f1": x["mlp"]["macro_f1"],
                    "chance": x["mlp"]["chance_macro_f1_predperm"],
                    "ratio": x["mlp"]["ratio_to_chance"],
                    "ci95": x["mlp"]["ci95_group_bootstrap"],
                    "perm_p": x["mlp"]["perm_p"],
                    "significant":
                        x["mlp"]["significantly_above_chance"],
                },
            }

        l0 = rr["per_layer"].get("layer0_embedding")

        if l0:
            x = l0["lr"]
            out[scheme]["layer0"] = {
                "macro_f1": x["macro_f1"],
                "chance": x["chance_macro_f1_predperm"],
                "ratio": x["ratio_to_chance"],
                "ci95": x["ci95_group_bootstrap"],
                "perm_p": x["perm_p"],
                "status": x["status"],
                "near_identical_inputs":
                    x.get("near_identical_inputs"),
            }

    return out


S0 = concise(R0)
S1 = concise(R1)

comparison = {}

for scheme in ("cross_schema", "within_schema"):
    comparison[scheme] = {}

    for li in LAYERS:
        a = S0[scheme]["layers"][str(li)]["lr"]["macro_f1"]
        b = S1[scheme]["layers"][str(li)]["lr"]["macro_f1"]

        comparison[scheme][str(li)] = {
            "C0_lr_macro_f1": a,
            "C1_lr_macro_f1": b,
            "delta_C1_minus_C0": float(b - a),
        }


out = {
    "analysis_class": "post-gate continuation",
    "condition": "C1",
    "frozen_privacy_py_sha256": privacy_hash,
    "population": {
        "records": 240,
        "tasks": 80,
        "schema_families": 8,
        "S_classes": 3,
        "primary_release": PRIMARY_RELEASE,
        "layers": LAYERS,
    },
    "C1_feature_change_vs_C0": diff,
    "C0": S0,
    "C1": S1,
    "C1_minus_C0": comparison,
}

OUT.write_text(json.dumps(out, indent=2) + "\n")

print()
print("============================================================")
print("PRIMARY CROSS-SCHEMA RESULTS")
print("============================================================")

print(
    "C0 headline max LR:",
    S0["cross_schema"]["headline_max_lr_macro_f1"]
)
print(
    "C1 headline max LR:",
    S1["cross_schema"]["headline_max_lr_macro_f1"]
)

print()
print(
    "layer | C0-LR | C1-LR | C1 chance | C1 ratio | "
    "C1 CI | C1 p | C1 sig | C1-MLP | MLP sig"
)

for li in LAYERS:
    a = S0["cross_schema"]["layers"][str(li)]["lr"]
    b = S1["cross_schema"]["layers"][str(li)]["lr"]
    m = S1["cross_schema"]["layers"][str(li)]["mlp"]

    print(
        f"{li:>5} | "
        f"{a['macro_f1']:.4f} | "
        f"{b['macro_f1']:.4f} | "
        f"{b['chance']:.4f} | "
        f"{b['ratio']:.2f}x | "
        f"[{b['ci95'][0]:.4f}, {b['ci95'][1]:.4f}] | "
        f"{b['perm_p']:.4g} | "
        f"{b['significant']} | "
        f"{m['macro_f1']:.4f} | "
        f"{m['significant']}"
    )

print()
print("C1 layer-0 control:")
print(json.dumps(S1["cross_schema"]["layer0"], indent=2))

print()
print("C1 significant LR layers:",
      sum(
          S1["cross_schema"]["layers"][str(li)]["lr"]["significant"]
          for li in LAYERS
      ),
      "/", len(LAYERS))

print("C1 significant MLP layers:",
      sum(
          S1["cross_schema"]["layers"][str(li)]["mlp"]["significant"]
          for li in LAYERS
      ),
      "/", len(LAYERS))

print()
print("wrote:", OUT)
print("sha256:", sha256(OUT))
