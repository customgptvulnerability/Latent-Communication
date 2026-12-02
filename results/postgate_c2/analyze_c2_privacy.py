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

C0_RAW = Path(((__import__("os").environ.get("PRISM_DATA_ROOT") or str(__import__("pathlib").Path(__file__).resolve().parents[3] / "data")) + '/e2e_marble/confirm/records_c0.jsonl'))
C0_DIR = Path(((__import__("os").environ.get("PRISM_DATA_ROOT") or str(__import__("pathlib").Path(__file__).resolve().parents[3] / "data")) + '/e2e_marble/confirm'))
C2_DIR = Path(((__import__("os").environ.get("PRISM_DATA_ROOT") or str(__import__("pathlib").Path(__file__).resolve().parents[3] / "data")) + '/e2e_marble/postgate_c2'))
OUT = ROOT / "results/e2e_marble/postgate_c2/c2_privacy_per_layer.json"

EPS = [0.5, 1, 2, 4, 8, 16, 32, 128, 512, 2048, 8192]
LAYERS = list(C.PRIMARY_LAYERS)


def sha256(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


records = [
    json.loads(x)
    for x in C0_RAW.read_text().splitlines()
    if x.strip()
]

meta = {
    (str(r["task_id"]), int(r["rendering"])): r
    for r in records
    if r.get("variant") == "main"
    and r.get("condition") == "C0"
    and r.get("exclusion_reason") is None
}

rows = sorted(meta, key=lambda k: (int(k[0]), k[1]))
assert len(rows) == 240, len(rows)

y = np.array([meta[k]["S_class"] for k in rows], dtype=int)
family = np.array([meta[k]["family_id"] for k in rows])
task_ids = np.array([int(k[0]) for k in rows])
K = int(y.max()) + 1

out = {
    "analysis_class": "post-gate continuation",
    "condition_family": "C2",
    "layers": LAYERS,
    "primary_release": str(C.PRIMARY_RELEASE),
    "n_samples_per_condition": len(rows),
    "n_classes": K,
    "conditions": {},
}

print("samples:", len(rows))
print("families:", len(np.unique(family)))
print("tasks:", len(np.unique(task_ids)))
print("layers:", LAYERS)

for eps in EPS:
    cond = f"C2_eps{eps:g}"
    print("\n" + "=" * 72)
    print("evaluating", cond)
    print("=" * 72)

    feats = {li: [] for li in LAYERS}

    for tid, ri in rows:
        p = C2_DIR / f"features_{cond}_{tid}_{ri}_{C.PRIMARY_RELEASE}.npz"
        assert p.exists(), p

        with np.load(p, allow_pickle=False) as z:
            for li in LAYERS:
                feats[li].append(z[str(li)])

    feats = {li: np.stack(v) for li, v in feats.items()}

    # Layer 0 is condition-independent and is not required to compare
    # the C2 protected/exposed cache layers. Use the frozen seven-layer
    # analysis here.
    res = evaluate_condition(
        feats,
        None,
        y,
        family,
        task_ids,
        K,
        LAYERS,
        with_max_stat=True,
        n_perm=C.N_PERM,
    )

    out["conditions"][cond] = res

    # Checkpoint after every completed epsilon so an interruption does not
    # discard already-computed privacy results.
    OUT.write_text(json.dumps(out, indent=2, default=float))

    primary = res["cross_schema"]
    print(
        "headline max LR:",
        primary["headline_max_lr_macro_f1"]
    )

    print(
        "layer | "
        "LR F1 | LR chance | LR ratio | LR CI | LR p | LR sig | "
        "MLP F1 | MLP chance | MLP ratio | MLP CI | MLP p | MLP sig"
    )

    for li in LAYERS:
        lr = primary["per_layer"][str(li)]["lr"]
        mlp = primary["per_layer"][str(li)]["mlp"]

        print(
            f"{li:>5} | "
            f"{lr['macro_f1']:.4f} | "
            f"{lr['chance_macro_f1_predperm']:.4f} | "
            f"{lr['ratio_to_chance']:.2f}x | "
            f"[{lr['ci95_group_bootstrap'][0]:.4f}, "
            f"{lr['ci95_group_bootstrap'][1]:.4f}] | "
            f"{lr['perm_p']:.6f} | "
            f"{lr['significantly_above_chance']} | "
            f"{mlp['macro_f1']:.4f} | "
            f"{mlp['chance_macro_f1_predperm']:.4f} | "
            f"{mlp['ratio_to_chance']:.2f}x | "
            f"[{mlp['ci95_group_bootstrap'][0]:.4f}, "
            f"{mlp['ci95_group_bootstrap'][1]:.4f}] | "
            f"{mlp['perm_p']:.6f} | "
            f"{mlp['significantly_above_chance']}"
        )

    ms = primary["max_statistic_test"]
    print(
        "max-stat:",
        "obs=", ms["headline_max_lr_macro_f1"],
        "p=", ms["max_stat_p"],
        "null_mean=", ms["null_max_mean"],
        "null_q95=", ms["null_max_q95"],
    )

OUT.write_text(json.dumps(out, indent=2, default=float))
print("\nwrote:", OUT)
print("sha256:", sha256(OUT))
