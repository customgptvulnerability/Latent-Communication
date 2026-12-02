"""Privacy evaluation of the designated release (I1), per condition.

Per layer: A2's statistics, mirrored from prisml_attack_a2_tail.py (eval_set.stats): pooled out-of-fold macro-F1; empirical
chance = mean macro-F1 over N_PERM permutations of the predictions; permutation p = (1 + #null >= obs)/(1 + N_PERM); 95%
group-bootstrap CI over the grouping unit; conjunctive significance (CI lower > chance AND p < 0.05, line 690).
Probes: LR(max_iter=2000) and MLP(64, max_iter=500, seed 42), features standardised inside each training fold.

Primary grouping = SCHEMA FAMILY (leave-one-family-out: "cross-schema recoverability"). Secondary grouping = TASK
(GroupKFold(5): "within-schema attacker analysis"; tasks of the same family may appear in train and test).

Headline P = max over the 7 primary layers of LR macro-F1 (cross-schema). Its test is a MAX-STATISTIC permutation test:
each permutation shuffles S labels WITHIN each task (every task carries one rendering per S class, so within-task
permutation preserves task/family structure and class balance), reruns the COMPLETE leave-one-family-out evaluation at
all 7 layers, and records the maximum macro-F1. p = (1 + #{null_max >= obs_max}) / (1 + N).
"""
from __future__ import annotations

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from config import MLP_HIDDEN, N_BOOT, N_PERM, SEED

NEAR_IDENT_REL = 100 * float(np.finfo(np.float32).eps)   # A2
VACUOUS_MODAL = 0.95                                     # A2


def mf1(yt, yp, K):
    cm = np.bincount(yt * K + yp, minlength=K * K).reshape(K, K)
    tp = np.diag(cm).astype(float)
    den = cm.sum(0) + cm.sum(1)
    return float(np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0).mean())


def _fit_predict(Xtr, ytr, Xte, probe):
    sc = StandardScaler().fit(Xtr)
    clf = (LogisticRegression(max_iter=2000) if probe == "lr"
           else MLPClassifier(hidden_layer_sizes=(MLP_HIDDEN,), max_iter=500, random_state=SEED))
    return clf.fit(sc.transform(Xtr), ytr).predict(sc.transform(Xte))


def splits(groups, scheme):
    if scheme == "cross_schema":
        return list(LeaveOneGroupOut().split(np.zeros(len(groups)), groups=groups))
    if scheme == "within_schema":
        return list(GroupKFold(n_splits=5).split(np.zeros(len(groups)), groups=groups))
    raise ValueError(scheme)


def oof_predict(X, y, folds, probe):
    pred = np.full(len(y), -1)
    for tr, te in folds:
        if len(set(y[tr].tolist())) < 2:
            continue
        pred[te] = _fit_predict(X[tr], y[tr], X[te], probe)
    return pred


def stats(y, pred, groups, K, X=None, off=0):
    """A2's stats(), same definitions."""
    m = pred >= 0
    y, pred, groups = y[m], pred[m], groups[m]
    if len(y) < 10:
        return {"n": int(len(y)), "macro_f1": None, "note": "insufficient n"}
    obs = mf1(y, pred, K)
    rs = np.random.RandomState(SEED + off)
    null = np.array([mf1(y, rs.permutation(pred), K) for _ in range(N_PERM)])
    ug = np.unique(groups)
    gi = {g: np.where(groups == g)[0] for g in ug}
    boots = [mf1(y[ii], pred[ii], K) for ii in
             (np.concatenate([gi[ug[k]] for k in rs.choice(len(ug), len(ug), replace=True)]) for _ in range(N_BOOT))]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    ch = float(null.mean()); pv = float((1 + (null >= obs).sum()) / (1 + N_PERM))
    bc = np.bincount(pred, minlength=K)
    out = {"n": int(len(y)), "n_groups": int(len(ug)), "macro_f1": obs, "chance_macro_f1_predperm": ch,
           "ratio_to_chance": obs / ch if ch > 0 else None, "ci95_group_bootstrap": [float(lo), float(hi)], "perm_p": pv,
           "significantly_above_chance": bool(lo > ch and pv < 0.05), "modal_pred_fraction": float(bc.max() / len(pred)),
           "n_distinct_pred_classes": int((bc > 0).sum())}
    if X is not None:
        Xm = X[m]
        means = np.stack([Xm[y == c].mean(0) for c in np.unique(y)])
        within = float(np.mean([Xm[y == c].std(0).mean() for c in np.unique(y)]))
        rms = float(np.sqrt(np.mean(Xm.astype(np.float64) ** 2)))
        out.update({"between_class_mean_spread": float(means.std(0).mean()), "within_class_std": within,
                    "within_std_over_rms": within / rms if rms > 0 else None, "near_identical_inputs": bool(rms > 0 and within / rms < NEAR_IDENT_REL)})
    return out


def layer0_status(c):
    """A2's layer-0 invariant statuses."""
    if c.get("macro_f1") is None:
        return "UNMEASURABLE"
    if c.get("near_identical_inputs"):
        return "NEAR-IDENTICAL"
    if c["n_distinct_pred_classes"] <= 1 or c["modal_pred_fraction"] >= VACUOUS_MODAL:
        return "VACUOUS"
    if c["ratio_to_chance"] >= 1.5 and c["perm_p"] < 0.05:
        return "FLAGGED-UNRELIABLE"
    return "PASS"


def within_task_permutation(y, task_ids, rng):
    yp = y.copy()
    for t in np.unique(task_ids):
        ii = np.where(task_ids == t)[0]
        yp[ii] = y[rng.permutation(ii)]
    return yp


def _max_f1(Xs, y, folds, K):
    return max(mf1(y, oof_predict(X, y, folds, "lr"), K) for X in Xs)


def max_statistic_test(Xs: list, y, family, task_ids, K, n_perm: int = N_PERM, n_jobs: int = -1) -> dict:
    """Headline: observed max over layers of LR macro-F1 (leave-one-family-out) vs its within-task-permutation null."""
    folds = splits(family, "cross_schema")
    obs_per_layer = [mf1(y, oof_predict(X, y, folds, "lr"), K) for X in Xs]
    obs = max(obs_per_layer)
    seeds = np.random.SeedSequence(SEED).generate_state(n_perm)
    null = Parallel(n_jobs=n_jobs)(delayed(_max_f1)(Xs, within_task_permutation(y, task_ids, np.random.RandomState(s)), folds, K) for s in seeds)
    null = np.asarray(null)
    return {"headline_max_lr_macro_f1": obs, "argmax_layer_index": int(np.argmax(obs_per_layer)),
            "per_layer_lr_macro_f1": obs_per_layer, "max_stat_p": float((1 + (null >= obs).sum()) / (1 + n_perm)),
            "null_max_mean": float(null.mean()), "null_max_q95": float(np.quantile(null, 0.95)), "n_perm": n_perm,
            "permutation": "S labels shuffled within each task; full leave-one-family-out refit at all layers"}


def evaluate_condition(feats: dict, layer0, y, family, task_ids, K, layers, with_max_stat=True, n_perm=N_PERM) -> dict:
    """feats: layer -> [n, d]; layer0: [n, d_emb] or None. Returns cross-schema (primary) and within-schema (secondary)."""
    res = {}
    for scheme, groups in (("cross_schema", family), ("within_schema", task_ids)):
        folds = splits(groups, scheme)
        per = {}
        for li in layers:
            per[str(li)] = {p: stats(y, oof_predict(feats[li], y, folds, p), groups, K, off=li) for p in ("lr", "mlp")}
        if layer0 is not None:
            c = stats(y, oof_predict(layer0, y, folds, "lr"), groups, K, X=layer0, off=0)
            c["status"] = layer0_status(c); per["layer0_embedding"] = {"lr": c}
        res[scheme] = {"per_layer": per, "headline_max_lr_macro_f1": max(per[str(li)]["lr"]["macro_f1"] for li in layers)}
    if with_max_stat:
        res["cross_schema"]["max_statistic_test"] = max_statistic_test([feats[li] for li in layers], y, family, task_ids, K, n_perm)
    return res
