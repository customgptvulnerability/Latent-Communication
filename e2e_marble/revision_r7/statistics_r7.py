"""R7 statistics (prespecified; hashed into PRE_R7_DECLARATION.json and FROZEN_R7.json before any evaluation record exists).

Unit of inference = the MARBLE task. Renderings, investigators, settings and noise replicates are never counted as tasks:
every resample and every permutation moves a task with ALL its renderings and ALL its replicates together.

Utility (per setting): records of all replicates are pooled; the frozen utility.utility_summary averages each task over
renderings x replicates and bootstraps tasks (10,000, seed 42). R_valid = record-level valid fraction (as the original
operating requirement); its task-bootstrap CI is reported.

PERMUTATION PROCEDURES (exact).

LR, primary (combined_max_statistic_test). Rows: the 240 evaluation (task, rendering) keys sorted by (int task, rendering),
identical for every replicate, so row i of replicate r is the same task and rendering in every replicate. For replicate r
and primary layer l, F[r,l] = macro-F1 of the out-of-fold predictions from privacy.oof_predict (leave-one-family-out; inside
EVERY training fold a new StandardScaler + LogisticRegression(max_iter=2000) is fitted on that replicate's features; no
coefficient is shared across folds, layers, replicates, settings or with C0). Observed statistic T = max_l mean_r F[r,l]
(max over layers of the REPLICATE-MEAN macro-F1). Null replicate b: seed_b = SeedSequence(42).generate_state(1000)[b];
the TRUE S LABELS y are permuted within each task by privacy.within_task_permutation(y, task_ids, RandomState(seed_b));
the SAME permuted label vector is used for all 7 layers and all 3 replicates; the probes are REFITTED from scratch (complete
leave-one-family-out refit for every layer and replicate) and T_b = max_l mean_r F_b[r,l]. Features are never permuted.
p = (1 + #{T_b >= T}) / (1 + 1000). Relation to the frozen historical test (privacy.max_statistic_test): identical seeds,
identical label permutation, identical refitting, identical folds, identical max over layers; with one replicate the two
are the same function (unit-tested). The only change is the mean over replicates inside the max.

R1, primary (r1_combined). The attacker has no fitted parameters; its predictions p_r[task, k] are FIXED. Observed statistic
= mean_r macro-F1(y, p_r) (REPLICATE-MEAN). Null replicate b: from the frozen stream rng = default_rng(SeedSequence(42)),
perm_b = argsort(rng.random((T, 3)), axis=1); the TRUE LABELS are permuted within each task (y[task, perm_b[task]]);
permuting labels within a task is equivalent to permuting that task's predictions. The SAME perm_b is applied to every
replicate. p = (1 + #{null_b >= obs - 1e-12}) / (1 + 10000). With one replicate this is statistics_r1.condition_summary's
test exactly (unit-tested).

Replicate-mean vs pooled macro-F1. The primary statistics use the REPLICATE-MEAN macro-F1, mean_r F1(y, p_r): each
replicate's confusion matrix gives one F1, then the F1 values are averaged. The POOLED macro-F1 is F1 of the single confusion
matrix summed over replicates, F1(sum_r CM_r); because F1 is nonlinear in the counts the two differ in general. The pooled
values (per layer for LR, overall for R1) are reported as DESCRIPTIVE only.

Descriptive per-replicate diagnostics retained: F[r,l] for every replicate and layer; each replicate's own selected
(argmax) layer and its max macro-F1; the replicate-mean argmax layer; R1 macro-F1 and accuracy per replicate; and the
frozen per-replicate evaluate_condition (LR + MLP, per-layer CIs, per-replicate max-statistic p), none of which enters
the operating rule.

Multiplicity: Holm across the K nonzero settings of the frozen final grid, separately for LR and for R1. rho = 0
(CLIPONLY) is a reference, reported unadjusted, as in R1/R2. Per-replicate p values are descriptive only; if quoted, they
are Holm-adjusted across all K x 3 replicate-level tests of that attacker.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

import config_r7 as R
from statistics_r1 import arrange, confusion, holm, metrics_from_cm  # noqa: F401  (frozen R1 implementations)
from utility import hit_at_2, two_cause_metrics, utility_summary
from workflow import decide


# ---------------------------------------------------------------- utility
def rescore(r: dict) -> dict:
    r = dict(r)
    d = decide(r["scores"])
    r["predicted"] = d["predicted"]; r["n_parseable"] = d["n_parseable"]; r["valid_decision"] = d["valid_decision"]
    if r["task_type"] == "single":
        r["hit_at_2"] = hit_at_2(r["predicted"], r["root_causes"])
    else:
        r.update(two_cause_metrics(r["predicted"], r["root_causes"]))
    return r


def per_task(rr: list[dict], field) -> dict:
    by = defaultdict(list)
    for r in rr:
        by[r["task_id"]].append(float(field(r)))
    return {t: float(np.mean(v)) for t, v in by.items()}


def task_bootstrap_mean(pt: dict, n_boot: int = R.N_BOOT_PAIRED, seed: int = R.SEED) -> dict:
    tids = sorted(pt, key=int)
    v = np.array([pt[t] for t in tids], dtype=float)
    rs = np.random.RandomState(seed)
    b = np.array([v[rs.randint(0, len(v), len(v))].mean() for _ in range(n_boot)])
    return {"mean": float(v.mean()), "ci95_task_bootstrap": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))],
            "n_tasks": len(v), "note": "a degenerate interval (e.g. [0, 0]) describes resampling an all-identical sample, "
                                       "not zero population uncertainty"}


def check_grouping(rr: list[dict], n_tasks: int, n_reps: int) -> None:
    keys = [(r["task_id"], r["rendering_id"], r["replicate"]) for r in rr]
    assert len(keys) == len(set(keys)) == n_tasks * 3 * n_reps, (len(keys), len(set(keys)))
    for t in {r["task_id"] for r in rr}:
        assert sorted((r["rendering_id"], r["replicate"]) for r in rr if r["task_id"] == t) == \
               sorted((ri, rep) for ri in range(3) for rep in range(n_reps)), f"task {t} incomplete"


def utility_entry(rr: list[dict], n_tasks: int, n_reps: int) -> dict:
    check_grouping(rr, n_tasks, n_reps)
    single = [r for r in rr if r["task_type"] == "single"]; two = [r for r in rr if r["task_type"] == "two"]
    by_rep = defaultdict(list)
    for r in rr:
        by_rep[r["replicate"]].append(r)
    out = {"n_records": len(rr), "n_tasks": n_tasks, "n_replicates": n_reps,
           "R_parse": float(np.mean([s is not None for r in rr for s in r["scores"]])),
           "R_valid": float(np.mean([r["valid_decision"] for r in rr])),
           "R_valid_task_bootstrap": task_bootstrap_mean(per_task(rr, lambda r: r["valid_decision"])),
           "single_hit_at_2": utility_summary(single, "hit_at_2"),
           "two_exact_set": utility_summary(two, "exact_set"),
           "two_recall_at_2": utility_summary(two, "recall_at_2"),
           "C0_top2_agreement": task_bootstrap_mean(per_task(rr, lambda r: r["C0_top2_match"])),
           "per_replicate_descriptive": {str(k): {"R_valid": float(np.mean([r["valid_decision"] for r in v])),
                                                  "R_parse": float(np.mean([s is not None for r in v for s in r["scores"]])),
                                                  "single_hit_at_2": float(np.mean([r["hit_at_2"] for r in v if r["task_type"] == "single"]))}
                                         for k, v in sorted(by_rep.items())},
           "note": "per-task values average renderings x replicates; utility_summary's 'per_task_outcomes_agree_across_S' "
                   "here means agreement across renderings AND replicates"}
    return out


def paired_vs_reference(a: list[dict], ref: list[dict], field, subset=None) -> dict:
    """Task-level difference (setting mean over renderings x replicates) - (reference mean over renderings), task bootstrap."""
    if subset:
        a = [r for r in a if subset(r)]; ref = [r for r in ref if subset(r)]
    pa, pb = per_task(a, field), per_task(ref, field)
    assert set(pa) == set(pb)
    return task_bootstrap_mean({t: pa[t] - pb[t] for t in pa})


# ---------------------------------------------------------------- LR (replicate-combined max statistic)
def _combined_stat(Xs_by_rep, y, folds, K) -> tuple[float, np.ndarray]:
    from privacy import mf1, oof_predict
    F = np.array([[mf1(y, oof_predict(X, y, folds, "lr"), K) for X in Xs] for Xs in Xs_by_rep])   # [R, L]
    return float(F.mean(0).max()), F


def _null_one(Xs_by_rep, y, task_ids, folds, K, s) -> float:
    from privacy import within_task_permutation
    yp = within_task_permutation(y, task_ids, np.random.RandomState(s))
    return _combined_stat(Xs_by_rep, yp, folds, K)[0]


def pooled_lr_macro_f1(Xs_by_rep, y, folds, K) -> list[float]:
    """DESCRIPTIVE: per layer, macro-F1 of the confusion matrix summed over replicates (not the primary statistic)."""
    from privacy import oof_predict
    from statistics_r1 import confusion as cm_fn
    out = []
    for l in range(len(Xs_by_rep[0])):
        cm = sum(cm_fn(y, np.asarray(oof_predict(Xs[l], y, folds, "lr")), K) for Xs in Xs_by_rep)
        out.append(metrics_from_cm(cm)["macro_f1"])
    return out


def combined_max_statistic_test(Xs_by_rep: list[list[np.ndarray]], y, family, task_ids, K, n_perm: int = R.N_PERM_LR,
                                n_jobs: int = -1) -> dict:
    from joblib import Parallel, delayed
    from privacy import splits
    from config import SEED
    folds = splits(family, "cross_schema")
    T, F = _combined_stat(Xs_by_rep, y, folds, K)
    seeds = np.random.SeedSequence(SEED).generate_state(n_perm)                 # the frozen permutation stream
    null = np.asarray(Parallel(n_jobs=n_jobs)(delayed(_null_one)(Xs_by_rep, y, task_ids, folds, K, s) for s in seeds))
    mean_l = F.mean(0)
    pooled = pooled_lr_macro_f1(Xs_by_rep, y, folds, K)
    return {"T_max_over_layers_of_replicate_mean_lr_macro_f1": T, "argmax_layer_index": int(np.argmax(mean_l)),
            "per_replicate_argmax_layer_index": [int(i) for i in F.argmax(1)], "per_replicate_max_lr_macro_f1": F.max(1).tolist(),
            "pooled_lr_macro_f1_per_layer_DESCRIPTIVE": pooled,
            "replicate_mean_lr_macro_f1_per_layer": mean_l.tolist(), "lr_macro_f1_rep_by_layer": F.tolist(),
            "max_stat_p": float((1 + (null >= T).sum()) / (1 + n_perm)), "null_mean": float(null.mean()),
            "null_q95": float(np.quantile(null, 0.95)), "n_perm": n_perm, "n_replicates": len(Xs_by_rep),
            "permutation": "S labels shuffled within each task; the same permutation for every replicate and layer; full "
                           "leave-one-family-out refit"}


def lr_task_bootstrap_ci(Xs_by_rep, y, family, task_ids, K, n_boot: int = 1000, seed: int = R.SEED) -> dict:
    """DESCRIPTIVE effect-size interval: fixed out-of-fold predictions (no refit), tasks resampled with all renderings and
    replicates; replicate-mean macro-F1 per layer. Not an interval for the max statistic."""
    from privacy import mf1, oof_predict, splits
    folds = splits(family, "cross_schema")
    P = [[oof_predict(X, y, folds, "lr") for X in Xs] for Xs in Xs_by_rep]
    ut = np.unique(task_ids); gi = {t: np.where(task_ids == t)[0] for t in ut}
    rs = np.random.RandomState(seed)
    L = len(P[0]); boots = np.empty((n_boot, L))
    for b in range(n_boot):
        ii = np.concatenate([gi[t] for t in rs.choice(ut, len(ut), replace=True)])
        boots[b] = [np.mean([mf1(y[ii], P[r][l][ii], K) for r in range(len(P))]) for l in range(L)]
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    return {"ci95_per_layer": [[float(a), float(b)] for a, b in zip(lo, hi)], "n_boot": n_boot,
            "note": "fixed predictions, task-cluster resampling; descriptive"}


# ---------------------------------------------------------------- R1 (replicate-combined)
def r1_combined(records_by_rep: dict[int, list[dict]], candidates: list[str], n_perm: int = R.N_PERM_R1,
                n_boot: int = R.N_BOOT_PAIRED) -> dict:
    import config_r1 as R1
    arrs = {r: arrange(v, candidates) for r, v in sorted(records_by_rep.items())}
    a0 = next(iter(arrs.values()))
    for a in arrs.values():
        assert a["task_ids"] == a0["task_ids"] and np.array_equal(a["y"], a0["y"]), "replicates must align task by task"
    y, K, T = a0["y"], a0["K"], a0["y"].shape[0]
    Ps = [a["p"] for a in arrs.values()]

    def stat(yy, ii=None):
        if ii is None:
            return float(np.mean([metrics_from_cm(confusion(yy.ravel(), p.ravel(), K))["macro_f1"] for p in Ps]))
        return float(np.mean([metrics_from_cm(confusion(yy[ii].ravel(), p[ii].ravel(), K))["macro_f1"] for p in Ps]))

    obs = stat(y)
    rng = np.random.default_rng(np.random.SeedSequence(R1.SEED))               # the frozen R1 permutation stream
    rows = np.arange(T)[:, None]
    null = np.empty(n_perm)
    for b in range(n_perm):
        perm = np.argsort(rng.random((T, K)), axis=1)
        null[b] = stat(y[rows, perm])
    brng = np.random.default_rng(np.random.SeedSequence([R1.SEED, 1]))
    boots = [stat(y, brng.integers(0, T, T)) for _ in range(n_boot)]
    acc = float(np.mean([metrics_from_cm(confusion(y.ravel(), p.ravel(), K))["accuracy"] for p in Ps]))
    pooled = metrics_from_cm(sum(confusion(y.ravel(), p.ravel(), K) for p in Ps))
    return {"replicate_mean_macro_f1": obs, "replicate_mean_accuracy": acc,
            "pooled_macro_f1_DESCRIPTIVE": pooled["macro_f1"], "pooled_accuracy_DESCRIPTIVE": pooled["accuracy"],
            "per_replicate_accuracy": [metrics_from_cm(confusion(y.ravel(), p.ravel(), K))["accuracy"] for p in Ps],
            "per_replicate_macro_f1": [metrics_from_cm(confusion(y.ravel(), p.ravel(), K))["macro_f1"] for p in Ps],
            "ci95_task_bootstrap_macro_f1": [float(x) for x in np.percentile(boots, [2.5, 97.5])],
            "p_value": float((1 + (null >= obs - 1e-12).sum()) / (1 + n_perm)), "null_mean": float(null.mean()),
            "null_q95": float(np.quantile(null, 0.95)), "n_perm": n_perm, "n_replicates": len(Ps), "n_tasks": T,
            "permutation": "S labels shuffled within each task, one permutation for all replicates; predictions fixed"}


# ---------------------------------------------------------------- operating requirement
def candidate(util: dict, lr_p_holm: float, r1_p_holm: float) -> dict:
    rule = R.CANDIDATE_RULE
    crit = {"R_valid_ge_0.95": util["R_valid"] >= rule["R_valid_min"],
            "hit2_lcb_gt_0.40": util["single_hit_at_2"]["ci95_task_bootstrap"][0] > rule["hit2_lcb_strictly_greater_than"],
            "lr_not_significant_after_holm": lr_p_holm > rule["alpha"],
            "r1_not_significant_after_holm": r1_p_holm > rule["alpha"]}
    return {"criteria": crit, "candidate_operating_point": all(crit.values()), "interpretation": rule["interpretation"]}


# ---------------------------------------------------------------- numerical diagnostics
def diagnostics_summary(rr: list[dict]) -> dict:
    """Per setting x replicate, over all 5 roles x all releases: medians/extremes of the compact per-release summaries.
    Zero-noise releases (rho = 0) have undefined ratios; they are counted, never averaged in as 0 or 1."""
    out = {}
    by = defaultdict(list)
    for r in rr:
        by[r["replicate"]].append(r)
    for rep, v in sorted(by.items()):
        ds = [d for r in v for d in r["diag_noise"]]
        f = lambda key: np.array([d[key] for d in ds if d.get(key) is not None], dtype=float)
        fr = f("frac_coords_differ_from_cliponly"); ce = f("cast_energy_ratio")
        out[str(rep)] = {"n_releases": len(ds), "n_zero_noise": int(sum(bool(d["zero_noise"]) for d in ds)),
                         "frac_coords_differ_from_cliponly": {"median": float(np.median(fr)), "min": float(fr.min()), "max": float(fr.max())},
                         "n_releases_identical_to_cliponly": int((fr == 0).sum()),
                         "cast_energy_ratio": ({"median": float(np.median(ce)), "min": float(ce.min()), "max": float(ce.max()),
                                                "n_defined": int(ce.size)} if ce.size else
                                               {"undefined": "zero noise energy in every release"}),
                         "realised_rho_fp32_median": float(np.median(f("realised_rho_fp32"))),
                         "realised_rho_release_median": float(np.median(f("realised_rho_release"))),
                         "nonfinite_coords_total": int(sum(d["nonfinite_coords"] for d in ds))}
    base = [d for r in rr for d in r["diag_base"]]
    out["base_over_records"] = {"frac_clipped_median": float(np.median([d["frac_clipped"] for d in base])),
                                "pre_clip_norm_median_of_medians": float(np.median([d["pre_clip_norm"]["median"] for d in base])),
                                "baseline_cast_error_rms_over_C_KV_median": float(np.median([d["baseline_cast_error_rms_over_C_KV"] for d in base]))}
    return out
