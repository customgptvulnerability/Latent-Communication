"""R1 statistics (prespecified; hashed into FROZEN_R1.json before any evaluation-family outcome).

Unit: the MARBLE task. Each task contributes exactly one I1 release per protected-value rendering (K = 3), and all of
its renderings stay together in every resample/permutation. n is never inflated by tokens, layers, candidates, other
investigators or repeated continuations.

Per condition:
  top-1 accuracy, macro-F1 (A2/privacy.py definition; a missing prediction is an error in its true class's recall and
  is not credited to any predicted class), balanced accuracy (mean per-class recall), per-class recall, confusion matrix
  (K x (K+1), last column = no prediction), n valid, numerical-failure rate, tie rate, score margin.
  95% CIs: task-cluster percentile bootstrap, N_BOOT resamples, seed SEED.
  Test: H0(c) = "within each task, the attacker's prediction is exchangeable with respect to the S labels of that task's
  renderings" (no S-dependence detectable by this attacker at the task level). Statistic: macro-F1 (one-sided, larger =
  more recoverable). Null: N_PERM within-task label permutations, the same permutation stream for every condition
  (np.random.SeedSequence(SEED)). p = (1 + #{null >= obs}) / (1 + N_PERM).
  Multiplicity: Holm across the 11 epsilon-like settings, separately for C2 and C3. C0, C1, CLIPONLY unadjusted.
A non-significant p is NOT evidence of privacy.
"""
from __future__ import annotations

import numpy as np

import config_r1 as R


def confusion(y: np.ndarray, p: np.ndarray, K: int) -> np.ndarray:
    """y in [0,K), p in [0,K) or -1 (no prediction) -> K x (K+1)."""
    pp = np.where(p < 0, K, p)
    return np.bincount(y * (K + 1) + pp, minlength=K * (K + 1)).reshape(K, K + 1)


def metrics_from_cm(cm: np.ndarray) -> dict:
    K = cm.shape[0]
    tp = np.diag(cm[:, :K]).astype(float)
    row = cm.sum(1).astype(float)                 # true counts (incl. no-prediction)
    col = cm[:, :K].sum(0).astype(float)          # predicted counts
    recall = np.where(row > 0, tp / np.maximum(row, 1), 0.0)
    den = row + col
    f1 = np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)
    n = cm.sum()
    return {"accuracy": float(tp.sum() / n) if n else None, "macro_f1": float(f1.mean()),
            "balanced_accuracy": float(recall.mean()), "per_class_recall": recall.tolist()}


def _fast_stat(y2: np.ndarray, p2: np.ndarray, K: int, stat: str) -> float:
    cm = confusion(y2.ravel(), p2.ravel(), K)
    return metrics_from_cm(cm)[stat]


def arrange(records: list[dict], candidates: list[str]) -> dict:
    """Task-major arrays [n_tasks, K]: true class, predicted class (-1 = none), margin (nan = invalid)."""
    K = len(candidates)
    by_task: dict = {}
    for r in records:
        by_task.setdefault(r["task_id"], []).append(r)
    tids = sorted(by_task, key=int)
    for t in tids:
        assert len(by_task[t]) == K, f"task {t} has {len(by_task[t])} releases, expected {K}"
        assert sorted(x["true_S"] for x in by_task[t]) == sorted(candidates), f"task {t} renderings incomplete"
    idx = {s: i for i, s in enumerate(candidates)}
    rows = [sorted(by_task[t], key=lambda x: idx[x["true_S"]]) for t in tids]
    y = np.array([[idx[x["true_S"]] for x in row] for row in rows])
    p = np.array([[idx[x["predicted"]] if x["predicted"] is not None else -1 for x in row] for row in rows])
    m = np.array([[x["score_margin"] if x["score_margin"] is not None else np.nan for x in row] for row in rows], float)
    valid = np.array([[bool(x["numerical_valid"]) for x in row] for row in rows])
    tie = np.array([[bool(x.get("tie", False)) for x in row] for row in rows])
    fam = [rows[i][0]["schema_family"] for i in range(len(rows))]
    return {"task_ids": tids, "y": y, "p": p, "margin": m, "valid": valid, "tie": tie, "family": fam, "K": K}


def permutation_null(y: np.ndarray, p: np.ndarray, K: int, n_perm: int, stat: str) -> np.ndarray:
    """Within-task label permutation (rows = tasks). Fixed stream: SeedSequence(SEED) -> one generator."""
    rng = np.random.default_rng(np.random.SeedSequence(R.SEED))
    T = y.shape[0]
    null = np.empty(n_perm)
    rows = np.arange(T)[:, None]
    for b in range(n_perm):
        perm = np.argsort(rng.random((T, K)), axis=1)
        null[b] = _fast_stat(y[rows, perm], p, K, stat)
    return null


def bootstrap(y, p, margin, K, n_boot: int) -> dict:
    rng = np.random.default_rng(np.random.SeedSequence([R.SEED, 1]))
    T = y.shape[0]
    acc, mf, bal, mar = [], [], [], []
    for _ in range(n_boot):
        ii = rng.integers(0, T, T)
        mm = metrics_from_cm(confusion(y[ii].ravel(), p[ii].ravel(), K))
        acc.append(mm["accuracy"]); mf.append(mm["macro_f1"]); bal.append(mm["balanced_accuracy"])
        mar.append(np.nanmean(margin[ii]) if np.isfinite(margin[ii]).any() else np.nan)
    ci = lambda v: [float(x) for x in np.nanpercentile(np.asarray(v, float), [2.5, 97.5])]
    return {"accuracy": ci(acc), "macro_f1": ci(mf), "balanced_accuracy": ci(bal), "mean_margin": ci(mar),
            "n_boot": n_boot, "unit": "task (all K renderings resampled together)"}


def condition_summary(records: list[dict], candidates: list[str], n_boot=R.N_BOOT, n_perm=R.N_PERM) -> dict:
    a = arrange(records, candidates)
    y, p, K = a["y"], a["p"], a["K"]
    cm = confusion(y.ravel(), p.ravel(), K)
    met = metrics_from_cm(cm)
    label_freq = np.bincount(y.ravel(), minlength=K) / y.size
    null = permutation_null(y, p, K, n_perm, R.PRIMARY_STATISTIC)
    null_acc = permutation_null(y, p, K, n_perm, "accuracy")
    obs = met[R.PRIMARY_STATISTIC]
    margin = a["margin"]
    return {
        "n_releases": int(y.size), "n_tasks": int(y.shape[0]), "n_families": len(set(a["family"])),
        **met,
        "confusion_matrix": {"rows_true": candidates, "cols_pred": candidates + ["NO_PREDICTION"], "counts": cm.tolist()},
        "n_numerically_valid": int(a["valid"].sum()), "numerical_failure_rate": float(1 - a["valid"].mean()),
        "n_ties": int(a["tie"].sum()),
        "score_margin": {"mean": float(np.nanmean(margin)) if np.isfinite(margin).any() else None,
                         "median": float(np.nanmedian(margin)) if np.isfinite(margin).any() else None,
                         "fraction_positive": float(np.nanmean(margin > 0)) if np.isfinite(margin).any() else None},
        "chance": {"K_candidates": K, "label_frequencies": label_freq.tolist(),
                   "accuracy_label_independent_predictor": (1.0 / K) if np.allclose(label_freq, 1.0 / K) else None,
                   "accuracy_note": "with balanced labels any label-independent predictor has expected accuracy sum_c pi_c q_c = 1/K",
                   "macro_f1_permutation_null_mean": float(null.mean()), "macro_f1_permutation_null_q95": float(np.quantile(null, 0.95)),
                   "accuracy_permutation_null_mean": float(null_acc.mean())},
        "ci95": bootstrap(y, p, margin, K, n_boot),
        "test": {"statistic": R.PRIMARY_STATISTIC, "observed": obs, "n_perm": n_perm,
                 "p_value": float((1 + (null >= obs - 1e-12).sum()) / (1 + n_perm)),
                 "p_value_accuracy_secondary": float((1 + (null_acc >= met["accuracy"] - 1e-12).sum()) / (1 + n_perm)),
                 "H0": "within each task, predictions are exchangeable w.r.t. the S labels of its renderings",
                 "alternative": "greater", "permutation": "S labels shuffled within each task; predictions fixed"},
    }


def holm(pvals: dict[str, float], alpha: float = R.ALPHA) -> dict:
    keys = sorted(pvals, key=lambda k: pvals[k])
    m = len(keys)
    adj, running = {}, 0.0
    for i, k in enumerate(keys):
        running = max(running, min(1.0, (m - i) * pvals[k]))
        adj[k] = running
    return {k: {"p_raw": pvals[k], "p_holm": adj[k], "reject_at_alpha": adj[k] <= alpha} for k in pvals}
