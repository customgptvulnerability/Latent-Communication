"""Frozen representation-level attack on STRUCTGAUSS I1 releases, called exactly as the frozen
results/e2e_marble/postgate_c3/analyze_c3_privacy.py calls it: rows = the 240 confirmatory C0 (task, rendering) keys
sorted by (int task, rendering); y = S_class; groups = family / task; privacy.evaluate_condition(feats, None, y, family,
task_ids, K, PRIMARY_LAYERS, with_max_stat=True, n_perm=config.N_PERM). Checkpointed per epsilon on /data."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import config_r2 as R
from privacy import evaluate_condition

C = R.C
LAYERS = list(C.PRIMARY_LAYERS)


def rows_and_labels():
    import releases_r2 as RL
    meta = {(k[0], k[1]): r for k, r in RL.load_records("C0").items() if k[2] == "C0"}
    rows = sorted(meta, key=lambda k: (int(k[0]), k[1]))
    assert len(rows) == 240
    y = np.array([meta[k]["S_class"] for k in rows], dtype=int)
    family = np.array([meta[k]["family_id"] for k in rows])
    task_ids = np.array([int(k[0]) for k in rows])
    return rows, y, family, task_ids, int(y.max()) + 1


def evaluate_all(feature_dir: Path, checkpoint: Path) -> dict:
    rows, y, family, task_ids, K = rows_and_labels()
    out = json.loads(checkpoint.read_text()) if checkpoint.exists() else {}
    for eps in R.EPS_GRID:
        cond = f"{R.CONDITION_ID}_eps{eps:g}"
        if cond in out:
            continue
        feats = {li: [] for li in LAYERS}
        for tid, ri in rows:
            p = feature_dir / f"features_{cond}_{tid}_{ri}_I1.npz"
            assert p.exists(), p
            with np.load(p, allow_pickle=False) as z:
                for li in LAYERS:
                    feats[li].append(z[str(li)])
        feats = {li: np.stack(v) for li, v in feats.items()}
        out[cond] = evaluate_condition(feats, None, y, family, task_ids, K, LAYERS, with_max_stat=True, n_perm=C.N_PERM)
        checkpoint.write_text(json.dumps(out, default=float))
        print("privacy done:", cond, out[cond]["cross_schema"]["max_statistic_test"]["max_stat_p"], flush=True)
    return out
