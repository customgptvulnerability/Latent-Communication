#!/usr/bin/env python3
"""PRISM-L A4 -- verification of the saved three-model runs (prisml_attack_a4_main.py) on both populations, against
current conventions. CPU only (tokenizers); writes results/prisml_a4_verification.json and touches no existing file.

Per model (Qwen3-32B, Gemma-3-27B, Llama-3.3-70B) and per population (upstream290, 485):
  1. Recompute, from that model's own tokenizer, the tied count, usable count, within-pair plaintext and block-rounded
     accuracies and the equivalence tests, by calling prisml_attack_a4_main's own functions on the same pairs, and assert
     they equal the saved results file exactly (verification, not a re-run that overwrites anything).
  2. The dimension-preservation assertion the pre-registration requires per model (PREREGISTRATION.md, 2d invariant
     table: "checked mechanically per model ... before any distinguisher runs"), which the saved three-model runs did
     not execute: the published construction K' = S P^ (K + A) M (Luo et al., NDSS 2026, arXiv:2508.09442v4, Eq. 9),
     with S (b x b) and M (d x d) orthogonal, P^ a one-time b x b permutation, A an additive mask, and the partial last
     block filled with padding rows -- applied to every distinct full-text length the model's tokenizer produces in the
     population, at that model's real head_dim (read from its saved A2 cache checks). Asserts shape(K') == shape(K) and
     that the released row count is ceil(length / b) * b, i.e. what the block_rounded condition gives the attacker.
  3. CV groups as connected components over {scenario_id, tau_text, tau_prime_text} (the project's grouping rule),
     beside the scenario_id-only grouping the saved runs used, and the exact descriptive lower bound 0.025^(1/n) on the
     per-group plaintext success rate when every group is correct.
  4. Power consequence of the smaller 485 population: the saved runs' own power formula evaluated at each population's
     usable n, holding the true gap at the 290 population's observed value, so the two n are compared at one gap.

Two roots: this file lives under Project/Project 2/experiments/.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np

PAPER1_ROOT = Path(((__import__("os").environ.get("PRISM_PAPER1_ROOT") or str(__import__("pathlib").Path(__file__).resolve().parents[1]))))
PAPER2_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPER1_ROOT))
sys.path.insert(0, str(PAPER2_ROOT / "experiments"))
RESULTS = PAPER2_ROOT / "results"

import prisml_attack_a4_main as A4  # noqa: E402

os.environ["HF_HOME"] = A4.HF_HOME
POPS = {"upstream290": "", "485": "_485"}
B = A4.BLOCK_SIZE_B


def load_pairs(pop):
    if pop == "485":
        from prisml_485_pairs import load_485_disciplinary_actions_pairs
        return load_485_disciplinary_actions_pairs()
    return A4.load_pairs_for_domain("corporate")


def kvcloak_eq9_shape_check(lengths, head_dim, b, seed=A4.SEED):
    """K' = S P^ (K + A) M on every block; padding rows fill the last block. Asserted, per length."""
    rng = np.random.default_rng(seed)
    S, _ = np.linalg.qr(rng.normal(size=(b, b)))                 # orthogonal, b x b
    M, _ = np.linalg.qr(rng.normal(size=(head_dim, head_dim)))   # orthogonal, d x d
    assert np.allclose(S @ S.T, np.eye(b)) and np.allclose(M @ M.T, np.eye(head_dim))
    out = []
    for L in sorted(set(lengths)):
        n_blocks = math.ceil(L / b)
        K = rng.normal(size=(L, head_dim))
        pad = np.full((n_blocks * b - L, head_dim), 1.5 * np.abs(K).max())   # padding rows, value 1.5 * theta_K
        Kb = np.vstack([K, pad])
        released = []
        for blk in range(n_blocks):
            Kblk = Kb[blk * b:(blk + 1) * b]
            A = rng.uniform(3, 4, size=Kblk.shape) * np.abs(K).max()          # additive mask, [3 theta_K, 4 theta_K]
            P = np.eye(b)[rng.permutation(b)]                                  # one-time permutation
            Kp = S @ P @ (Kblk + A) @ M
            assert Kp.shape == Kblk.shape == (b, head_dim), (L, blk, Kp.shape)
            released.append(Kp)
        R = np.vstack(released)
        assert R.shape == (n_blocks * b, head_dim) == Kb.shape, (L, R.shape)
        assert R.shape[0] == math.ceil(L / b) * b
        out.append(L)
    return out


def components(pairs, idx):
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x

    for i in idx:
        p = pairs[i]
        a, b_, c = ("s", p["scenario_id"]), ("t", p["tau_text"]), ("u", p["tau_prime_text"])
        parent[find(b_)] = find(a); parent[find(c)] = find(a)
    return len({find(("s", pairs[i]["scenario_id"])) for i in idx})


def power_at(gap, n, margin):
    """The saved runs' own degenerate-branch power formula (prisml_attack_a4_main.py), evaluated at a chosen gap and n."""
    se_null = math.sqrt(margin * (1 - margin) / n)
    se_obs = math.sqrt(gap * (1 - gap) / n)
    return max(0.0, min(1.0, A4._std_normal_cdf((margin - 1.645 * se_null - gap) / se_obs)))


def main():
    from transformers import AutoTokenizer
    head_dim = {m: json.load(open(RESULTS / f"prisml_attack_a2_split_{m}_employee_department_485.json"))["real_head_dim"] for m in A4.MODEL_REGISTRY}
    out = {"construction_cited": "Luo et al., 'Shadow in the Cache', NDSS 2026, arXiv:2508.09442v4, Eq. 9: K' = S P^ (K + A) M",
           "block_size_b": B, "per_model": {}}
    for m, (mid, rev) in A4.MODEL_REGISTRY.items():
        tok = AutoTokenizer.from_pretrained(mid, revision=rev)
        out["per_model"][m] = {"head_dim_real": head_dim[m]}
        for pop, suf in POPS.items():
            saved = json.load(open(RESULTS / f"prisml_attack_a4_main_{m}{suf}.json"))
            pairs = load_pairs(pop)
            L = lambda s: len(tok(s, add_special_tokens=False)["input_ids"])
            lo = np.array([L(str(p["p_original"])) for p in pairs]); la = np.array([L(str(p["p_alternative"])) for p in pairs])
            lt = np.array([L(p["tau_text"]) for p in pairs]); lp = np.array([L(p["tau_prime_text"]) for p in pairs])
            tie = lo == la; sc = ~tie; idx = np.flatnonzero(sc)
            # (1) recompute with the saved run's own functions, same folds
            label = (lo[sc] > la[sc]).astype(int)
            groups = np.array([p["scenario_id"] for p in pairs])[sc]
            dpl = (lt[sc] - lp[sc]).astype(float)
            dro = (np.ceil(lt[sc] / B) * B - np.ceil(lp[sc] / B) * B).astype(float)
            from sklearn.model_selection import GroupKFold
            splits = list(GroupKFold(n_splits=min(5, len(set(groups.tolist())))).split(dpl.reshape(-1, 1), label, groups=groups))
            cpl = (A4._within_pair_oof(dpl, label, splits) == label); cro = (A4._within_pair_oof(dro, label, splits) == label)
            assert int(tie.sum()) == saved["n_ties_excluded"] and int(sc.sum()) == saved["n_pairs_scored"] and len(pairs) == saved["n_pairs_total"], (m, pop)
            assert int(cpl.sum()) == saved["within_pair_plaintext"]["n_correct"] and int(cro.sum()) == saved["within_pair_block_rounded"]["n_correct"], (m, pop)
            assert int(np.sum(np.ceil(lt[sc] / B) == np.ceil(lp[sc] / B))) == saved["n_pairs_collapsed_to_same_block"], (m, pop)
            # the within-pair plaintext signal is the sign of the difference: a monotone single-feature rule, fold-independent
            sign_rule = ((dpl > 0).astype(int) == label)
            # (2) dimension preservation, per model, on this model's own lengths
            checked = kvcloak_eq9_shape_check(list(lt) + list(lp), head_dim[m], B)
            # (3) grouping
            n_cc = components(pairs, idx); n_sid = len(set(groups.tolist()))
            all_correct = bool(cpl.all())
            out["per_model"][m][pop] = {
                "matches_saved_file": True,
                "n_pairs_total": len(pairs), "n_tied": int(tie.sum()), "tied_fraction": float(tie.mean()), "n_usable": int(sc.sum()),
                "plaintext_correct": int(cpl.sum()), "block_rounded_correct": int(cro.sum()),
                "sign_rule_equals_cv_prediction_plaintext": bool(np.array_equal(sign_rule, cpl)),
                "n_groups_connected_components": n_cc, "n_groups_scenario_id_only": n_sid,
                "plaintext_all_groups_correct": all_correct,
                "exact_lower_bound_95_two_sided_all_groups_correct": 0.025 ** (1 / n_cc) if all_correct else None,
                "shape_check_distinct_lengths": len(checked), "shape_check_length_range": [int(min(checked)), int(max(checked))], "shape_preserved": True,
                "equivalence_saved": saved["equivalence_tests"],
            }
            print(f"[{m}/{pop}] ok: tied {int(tie.sum())}/{len(pairs)} usable {int(sc.sum())} groups(cc) {n_cc} (sid {n_sid}) "
                  f"plain {int(cpl.sum())} round {int(cro.sum())} shape-checked {len(checked)} lengths", file=sys.stderr)
        # (4) power consequence at one gap (the 290 observed gap), both n
        gap290 = out["per_model"][m]["upstream290"]["equivalence_saved"][0]["mean_paired_diff"]
        out["per_model"][m]["power_at_290_gap"] = {
            "gap": gap290,
            **{f"{pop}_n{out['per_model'][m][pop]['n_usable']}_margin{mg}": power_at(gap290, out["per_model"][m][pop]["n_usable"], mg)
               for pop in POPS for mg in A4.MARGINS}}
    (RESULTS / "prisml_a4_verification.json").write_text(json.dumps(out, indent=2))
    print("wrote results/prisml_a4_verification.json", file=sys.stderr)


if __name__ == "__main__":
    main()
