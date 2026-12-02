"""LR evaluation of SMALLNOISE I1 releases. Rows, labels and groups exactly as the frozen analyze_c3_privacy.py (via the
frozen privacy_r2.rows_and_labels: the 240 evaluation C0 (task, rendering) keys sorted by (int task, rendering); y = S_class;
groups = family / task). Per replicate: the frozen privacy.evaluate_condition (secondary). Per setting: the replicate-combined
max-statistic test (primary) and a descriptive task-bootstrap interval. Checkpointed on /data."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

import config_r7 as R
import statistics_r7 as ST
from privacy import evaluate_condition

sys.path.insert(0, str(R.E2E_DIR / "revision_r2"))
C = R.C
LAYERS = list(C.PRIMARY_LAYERS)


def rows_and_labels():
    import privacy_r2
    return privacy_r2.rows_and_labels()


def load_features(feature_dir: Path, setting_id: str, rep: int, rows) -> dict:
    feats = {li: [] for li in LAYERS}
    for tid, ri in rows:
        p = feature_dir / f"features_{setting_id}_rep{rep}_{tid}_{ri}_I1.npz"
        assert p.exists(), p
        with np.load(p, allow_pickle=False) as z:
            for li in LAYERS:
                feats[li].append(z[str(li)])
    return {li: np.stack(v) for li, v in feats.items()}


def evaluate_all(settings: list[dict], feature_dir: Path, checkpoint: Path) -> dict:
    rows, y, family, task_ids, K = rows_and_labels()
    out = json.loads(checkpoint.read_text()) if checkpoint.exists() else {}
    for s in settings:
        if s["id"] in out:
            continue
        per_rep, Xs_by_rep = {}, []
        for rep in s["replicates"]:
            feats = load_features(feature_dir, s["id"], rep, rows)
            per_rep[str(rep)] = evaluate_condition(feats, None, y, family, task_ids, K, LAYERS, with_max_stat=True, n_perm=C.N_PERM)
            Xs_by_rep.append([feats[li] for li in LAYERS])
        res = {"per_replicate_frozen_evaluate_condition": per_rep,
               "combined": ST.combined_max_statistic_test(Xs_by_rep, y, family, task_ids, K),
               "combined_descriptive_ci": ST.lr_task_bootstrap_ci(Xs_by_rep, y, family, task_ids, K)}
        out[s["id"]] = res
        checkpoint.write_text(json.dumps(out, default=float))
        print("privacy done:", s["id"], res["combined"]["max_stat_p"], flush=True)
    return out
