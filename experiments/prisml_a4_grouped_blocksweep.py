#!/usr/bin/env python3
"""PRISM-L A4 -- (1) intervals under the project's connected-component grouping, and (2) a block-size sweep.
CPU only (tokenizers). Writes results/prisml_a4_grouped_blocksweep.json; touches no existing file.

(1) The saved runs' intervals (prisml_attack_a4_main.py) are Wilson intervals over PAIRS: accuracy CI95 via
    _wilson_ci(n_correct, n_pairs), and the equivalence CI90 via Wilson on the pair-level block-rounded error rate. Pairs
    sharing a scenario or an identical text are not independent, so these are replaced here by group-bootstrap intervals
    over connected components of {scenario_id, tau_text, tau_prime_text} (the project's grouping rule; 1000 resamples,
    seed 42, percentile intervals: 95% for accuracies, 90% for the paired difference, i.e. TOST at alpha=0.05). The old
    Wilson intervals are kept beside the new ones. Equivalence is re-decided on the new CI90 with the pre-registered rule
    (PREREGISTRATION.md Amendment 3): Confirmed = CI90 inside the margin AND power >= 0.80; Refuted = CI90 lower bound
    beyond the margin; otherwise Underpowered. +/-0.05 is primary (pre-registered as preferred), +/-0.10 secondary.
    Power uses the saved runs' own formula with n = number of groups (the statistical unit), and is also given at
    n = pairs (the saved runs' convention). Verdict stability is checked over 20 bootstrap seeds and at 10000 resamples.
    Folds: connected-component GroupKFold is PRIMARY (project convention); the saved runs' scenario-only folds are kept
    beside it. For plaintext the fold rule cannot matter (asserted); for the block-rounded condition it can, because pairs
    collapsed to the same block are assigned whatever constant the fold's fit gives a zero difference.
(2) Block-rounded condition at b = 16 (the paper's main-table setting, primary), 32 and 64 (the other block sizes the
    paper evaluates, Luo et al., NDSS 2026, arXiv:2508.09442v4), same pairs, same folds, both populations, all three
    models, each with the Eq. 9 dimension assertion at that b.

Two roots: this file lives under Project/Project 2/experiments/.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np

PAPER2_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPER2_ROOT / "experiments"))
import prisml_attack_a4_main as A4  # noqa: E402
import prisml_a4_verify as V  # noqa: E402

os.environ["HF_HOME"] = A4.HF_HOME
RESULTS = PAPER2_ROOT / "results"
BLOCKS = [16, 32, 64]
PRIMARY_B = 16
MARGINS = [0.05, 0.10]           # pre-registered order: +/-0.05 preferred (primary), +/-0.10 secondary
N_BOOT, BOOT_SEED = 1000, 42
STAB_SEEDS, BIG_BOOT = range(20), 10000


def cc_ids(pairs, idx):
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x

    for i in idx:
        p = pairs[i]
        r = find(("s", p["scenario_id"]))
        parent[find(("t", p["tau_text"]))] = r
        parent[find(("u", p["tau_prime_text"]))] = find(("s", p["scenario_id"]))
    roots = [find(("s", pairs[i]["scenario_id"])) for i in idx]
    uniq = {r: k for k, r in enumerate(dict.fromkeys(roots))}
    return np.array([uniq[r] for r in roots])


def boot(gid, cp, cr, n_boot, seed):
    """Group bootstrap: resample groups with replacement, pool their pairs. Returns arrays of acc_plain, acc_round, diff."""
    rng = np.random.default_rng(seed)
    G = gid.max() + 1
    by_g = [np.flatnonzero(gid == g) for g in range(G)]
    sp = np.array([cp[ix].sum() for ix in by_g], float); sr = np.array([cr[ix].sum() for ix in by_g], float)
    nn = np.array([len(ix) for ix in by_g], float)
    draws = rng.integers(0, G, size=(n_boot, G))
    N = nn[draws].sum(1)
    ap, ar = sp[draws].sum(1) / N, sr[draws].sum(1) / N
    return ap, ar, ap - ar


def verdict(lo, hi, power, m):
    if hi <= m and lo >= -m and power >= 0.80:
        return "Confirmed"
    if lo > m or hi < -m:
        return "Refuted"
    return "Underpowered"


def main():
    from transformers import AutoTokenizer
    from sklearn.model_selection import GroupKFold
    head_dim = {m: json.load(open(RESULTS / f"prisml_attack_a2_split_{m}_employee_department_485.json"))["real_head_dim"] for m in A4.MODEL_REGISTRY}
    out = {"method": __doc__.split("(2)")[0].strip(), "blocks": BLOCKS, "primary_block": PRIMARY_B, "margins_primary_first": MARGINS,
           "n_boot": N_BOOT, "boot_seed": BOOT_SEED, "per_model": {}}
    for m, (mid, rev) in A4.MODEL_REGISTRY.items():
        tok = AutoTokenizer.from_pretrained(mid, revision=rev)
        out["per_model"][m] = {}
        for pop, suf in V.POPS.items():
            saved = json.load(open(RESULTS / f"prisml_attack_a4_main_{m}{suf}.json"))
            pairs = V.load_pairs(pop)
            L = lambda s: len(tok(s, add_special_tokens=False)["input_ids"])
            lo_ = np.array([L(str(p["p_original"])) for p in pairs]); la = np.array([L(str(p["p_alternative"])) for p in pairs])
            lt = np.array([L(p["tau_text"]) for p in pairs]); lp = np.array([L(p["tau_prime_text"]) for p in pairs])
            sc = lo_ != la; idx = np.flatnonzero(sc)
            label = (lo_[sc] > la[sc]).astype(int)
            sid = np.array([p["scenario_id"] for p in pairs])[sc]
            gid = cc_ids(pairs, idx); n_groups = int(gid.max() + 1); n = int(sc.sum())
            splits = list(GroupKFold(n_splits=min(5, len(set(sid.tolist())))).split(np.zeros(n), label, groups=sid))      # the saved runs' folds
            splits_cc = list(GroupKFold(n_splits=5).split(np.zeros(n), label, groups=gid))                                # project-rule folds
            dpl = (lt[sc] - lp[sc]).astype(float)
            cp = A4._within_pair_oof(dpl, label, splits) == label
            assert int(cp.sum()) == saved["within_pair_plaintext"]["n_correct"]
            assert np.array_equal(cp, A4._within_pair_oof(dpl, label, splits_cc) == label)   # fold rule irrelevant for plaintext
            rec = {"n_pairs_usable": n, "n_groups_cc": n_groups, "tied_fraction": float((~sc).mean()), "n_tied": int((~sc).sum()),
                   "n_pairs_total": len(pairs),
                   "plaintext": {"n_correct": int(cp.sum()), "accuracy": float(cp.mean()),
                                 "all_groups_correct": bool(cp.all()),
                                 "exact_lower_bound_95_two_sided": 0.025 ** (1 / n_groups) if cp.all() else None,
                                 "old_wilson_ci95_pairs": saved["within_pair_plaintext"]["ci95"]},
                   "by_block": {}}
            for b in BLOCKS:
                V.kvcloak_eq9_shape_check(list(lt) + list(lp), head_dim[m], b)                   # asserted, at this b
                dro = (np.ceil(lt[sc] / b) * b - np.ceil(lp[sc] / b) * b).astype(float)
                cr = A4._within_pair_oof(dro, label, splits) == label
                cr_cc = A4._within_pair_oof(dro, label, splits_cc) == label
                if b == PRIMARY_B:
                    assert int(cr.sum()) == saved["within_pair_block_rounded"]["n_correct"], (m, pop)
                def stats(cr_):
                    ap, ar, df = boot(gid, cp.astype(float), cr_.astype(float), N_BOOT, BOOT_SEED)
                    gap = float(cp.mean() - cr_.mean())
                    ci95 = [float(np.percentile(ar, 2.5)), float(np.percentile(ar, 97.5))]
                    ci90 = [float(np.percentile(df, 5)), float(np.percentile(df, 95))]
                    wil95 = list(A4._wilson_ci(int(cr_.sum()), n))
                    wil90 = list(A4._wilson_ci(n - int(cr_.sum()), n, 1.645)) if cp.all() else None
                    eq = []
                    for mg in MARGINS:
                        pw_g = V.power_at(gap, n_groups, mg) if 0 < gap < 1 else float("nan")
                        pw_p = V.power_at(gap, n, mg) if 0 < gap < 1 else float("nan")
                        stab = []
                        for s_ in STAB_SEEDS:
                            _, _, d_ = boot(gid, cp.astype(float), cr_.astype(float), N_BOOT, s_)
                            stab.append(verdict(float(np.percentile(d_, 5)), float(np.percentile(d_, 95)), pw_g, mg))
                        _, _, dB = boot(gid, cp.astype(float), cr_.astype(float), BIG_BOOT, BOOT_SEED)
                        ci90_big = [float(np.percentile(dB, 5)), float(np.percentile(dB, 95))]
                        eq.append({"margin": mg, "role": "primary" if mg == MARGINS[0] else "secondary", "gap": gap,
                                   "ci90_group_bootstrap": ci90, "ci90_old_wilson_pairs": wil90,
                                   "power_n_groups": pw_g, "power_n_pairs": pw_p,
                                   "verdict_new": verdict(ci90[0], ci90[1], pw_g, mg),
                                   "verdict_old_wilson": verdict(wil90[0], wil90[1], pw_p, mg) if wil90 else None,
                                   "verdict_over_20_seeds": {k: stab.count(k) for k in set(stab)},
                                   "ci90_10000_resamples": ci90_big, "verdict_10000_resamples": verdict(ci90_big[0], ci90_big[1], pw_g, mg)})
                    return {"n_correct": int(cr_.sum()), "accuracy": float(cr_.mean()), "ci95_group_bootstrap": ci95, "ci95_old_wilson_pairs": wil95,
                            "band_verdict": A4._band_verdict(float(cr_.mean())), "band_verdict_ci_lower": A4._band_verdict(ci95[0]), "equivalence": eq}

                prim, scen = stats(cr_cc), stats(cr)
                if b == PRIMARY_B:   # the saved runs used scenario-only folds and pair-level Wilson intervals: their verdicts must reproduce
                    for e, s_ in zip(sorted(scen["equivalence"], key=lambda e: e["margin"]), sorted(saved["equivalence_tests"], key=lambda e: e["margin"])):
                        assert e["verdict_old_wilson"] == s_["verdict"], (m, pop, b, e["margin"], e["verdict_old_wilson"], s_["verdict"])
                rec["by_block"][str(b)] = {
                    "primary_cc_folds": prim, "scenario_only_folds": scen, "fold_rule_changes_n_correct": prim["n_correct"] != scen["n_correct"],
                    "n_collapsed_same_block": int(np.sum(np.ceil(lt[sc] / b) == np.ceil(lp[sc] / b))), "shape_preserved_eq9": True}
                x = prim
                print(f"[{m}/{pop}/b={b}] acc {x['accuracy']:.3f} ci95 [{x['ci95_group_bootstrap'][0]:.3f},{x['ci95_group_bootstrap'][1]:.3f}] band {x['band_verdict']} "
                      f"(scenario folds {scen['accuracy']:.3f}) "
                      + " ".join(f"±{e['margin']}: {e['verdict_new']} {e['verdict_over_20_seeds']} 10k:{e['verdict_10000_resamples']}" for e in x["equivalence"]),
                      file=sys.stderr)
            out["per_model"][m][pop] = rec
    (RESULTS / "prisml_a4_grouped_blocksweep.json").write_text(json.dumps(out, indent=2))
    print("wrote results/prisml_a4_grouped_blocksweep.json", file=sys.stderr)


if __name__ == "__main__":
    main()
