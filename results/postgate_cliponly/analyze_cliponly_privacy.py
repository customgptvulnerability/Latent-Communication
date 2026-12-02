#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "e2e_marble"))

import config as C
from privacy import evaluate_condition

C0_RAW = Path(
    ((__import__("os").environ.get("PRISM_DATA_ROOT") or str(__import__("pathlib").Path(__file__).resolve().parents[3] / "data")) + '/e2e_marble/confirm/records_c0.jsonl')
)
CLIP_RAW = Path(
    (__import__("os").environ.get("PRISM_DATA_ROOT") or str(__import__("pathlib").Path(__file__).resolve().parents[3] / "data")) + '/e2e_marble/postgate_cliponly/'
    "records_cliponly.jsonl"
)

C0_FEAT = Path(
    ((__import__("os").environ.get("PRISM_DATA_ROOT") or str(__import__("pathlib").Path(__file__).resolve().parents[3] / "data")) + '/e2e_marble/confirm')
)
CLIP_FEAT = Path(
    ((__import__("os").environ.get("PRISM_DATA_ROOT") or str(__import__("pathlib").Path(__file__).resolve().parents[3] / "data")) + '/e2e_marble/postgate_cliponly')
)

OUT = ROOT / (
    "results/e2e_marble/postgate_cliponly/"
    "cliponly_privacy_per_layer.json"
)

LAYERS = [7, 16, 26, 35, 44, 54, 63]
K = 3


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_rows(path: Path, cond: str):
    rows = [
        json.loads(x)
        for x in path.read_text().splitlines()
        if x.strip()
    ]

    rows = [
        r for r in rows
        if r.get("variant") == "main"
        and r.get("condition") == cond
        and r.get("exclusion_reason") is None
    ]

    rows.sort(
        key=lambda r: (
            int(r["task_id"]),
            int(r["rendering"])
        )
    )

    assert len(rows) == 240
    assert len({r["task_id"] for r in rows}) == 80
    assert {r["rendering"] for r in rows} == {0, 1, 2}

    return rows


clip_rows = load_rows(CLIP_RAW, "CLIPONLY")
c0_rows = load_rows(C0_RAW, "C0")

# The same task/rendering/S ordering must underlie both controls.
for a, b in zip(c0_rows, clip_rows):
    assert a["task_id"] == b["task_id"]
    assert a["rendering"] == b["rendering"]
    assert a["S_class"] == b["S_class"]
    assert a["family_id"] == b["family_id"]

y = np.asarray(
    [r["S_class"] for r in clip_rows],
    dtype=int
)
family = np.asarray(
    [r["family_id"] for r in clip_rows]
)
task_ids = np.asarray(
    [r["task_id"] for r in clip_rows]
)

assert set(y.tolist()) == {0, 1, 2}
assert len(np.unique(family)) == 8
assert len(np.unique(task_ids)) == 80


def load_features(root: Path, cond: str, rows):
    feats = {
        l: []
        for l in LAYERS
    }

    for r in rows:
        p = root / (
            f"features_{cond}_"
            f"{r['task_id']}_"
            f"{r['rendering']}_I1.npz"
        )

        assert p.exists(), p

        with np.load(p) as z:
            for l in LAYERS:
                assert str(l) in z.files
                feats[l].append(
                    np.asarray(z[str(l)])
                )

    return {
        l: np.stack(v, axis=0)
        for l, v in feats.items()
    }


c0_feats = load_features(
    C0_FEAT, "C0", c0_rows
)
clip_feats = load_features(
    CLIP_FEAT, "CLIPONLY", clip_rows
)

print("samples:", len(y))
print("families:", len(np.unique(family)))
print("tasks:", len(np.unique(task_ids)))
print("layers:", LAYERS)

print("\n=== C0 PRIVACY ===")
c0_result = evaluate_condition(
    c0_feats,
    None,
    y,
    family,
    task_ids,
    K,
    LAYERS,
    with_max_stat=True,
    n_perm=C.N_PERM,
)

print(
    "headline max LR:",
    c0_result["cross_schema"][
        "headline_max_lr_macro_f1"
    ],
)
print(
    "max-stat p:",
    c0_result["cross_schema"][
        "max_statistic_test"
    ]["max_stat_p"],
)

print("\n=== CLIPONLY PRIVACY ===")
clip_result = evaluate_condition(
    clip_feats,
    None,
    y,
    family,
    task_ids,
    K,
    LAYERS,
    with_max_stat=True,
    n_perm=C.N_PERM,
)

cs = clip_result["cross_schema"]
ms = cs["max_statistic_test"]

print(
    "headline max LR:",
    cs["headline_max_lr_macro_f1"]
)
print(
    "argmax layer:",
    LAYERS[ms["argmax_layer_index"]]
)
print(
    "max-stat p:",
    ms["max_stat_p"]
)
print(
    "null q95:",
    ms["null_max_q95"]
)

print("\nlayer | LR F1 | base | ratio | CI | p | sig | MLP F1 | sig")

for l in LAYERS:
    lr = cs["per_layer"][str(l)]["lr"]
    mlp = cs["per_layer"][str(l)]["mlp"]

    print(
        f"{l:5d} | "
        f"{lr['macro_f1']:.4f} | "
        f"{lr['chance_macro_f1_predperm']:.4f} | "
        f"{lr['ratio_to_chance']:.2f}x | "
        f"[{lr['ci95_group_bootstrap'][0]:.4f},"
        f"{lr['ci95_group_bootstrap'][1]:.4f}] | "
        f"{lr['perm_p']:.6f} | "
        f"{lr['significantly_above_chance']} | "
        f"{mlp['macro_f1']:.4f} | "
        f"{mlp['significantly_above_chance']}"
    )

out = {
    "analysis_class": (
        "post-gate continuation control"
    ),
    "control": "CLIPONLY",
    "input_sha256": {
        "C0_records": sha256(C0_RAW),
        "CLIPONLY_records": sha256(CLIP_RAW),
    },
    "n_samples": int(len(y)),
    "n_tasks": int(len(np.unique(task_ids))),
    "n_families": int(len(np.unique(family))),
    "n_classes": K,
    "layers": LAYERS,
    "C0": c0_result,
    "CLIPONLY": clip_result,
}

OUT.write_text(
    json.dumps(
        out,
        indent=2,
        default=float
    )
)

print("\nwrote:", OUT)
print("sha256:", sha256(OUT))
