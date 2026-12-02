#!/usr/bin/env python3
"""PRISM-L A4 -- three-model attack experiment, Run 1.

Exact reuse of the pilot's corrected methodology
(prisml_attack_a4_withinpair.py's within-pair distinguisher,
prisml_attack_a4_equivalence.py's paired equivalence test), parameterized
by model/tokenizer instead of hardcoded to the pilot's Qwen2.5-7B. No
GPU: A4 needs only token lengths, computed with each model's own
tokenizer.

Two roots: this file lives under Project/Project 2/experiments/.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

PAPER1_ROOT = Path(((__import__("os").environ.get("PRISM_PAPER1_ROOT") or str(__import__("pathlib").Path(__file__).resolve().parents[1]))))
PAPER2_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPER1_ROOT))
sys.path.insert(0, str(PAPER2_ROOT / "experiments"))

from gate3r_design_c_generate import load_pairs_for_domain  # noqa: E402

HF_HOME = ((__import__("os").environ.get("PRISM_HF_HOME") or __import__("os").path.expanduser("~/.cache/huggingface")))
SEED = 42
BLOCK_SIZE_B = 16
MARGINS = [0.10, 0.05]  # ±0.10 primary per this task; ±0.05 reported alongside
RESULTS_DIR = PAPER2_ROOT / "results"
RAW_DIR = Path(((__import__("os").environ.get("PRISM_SCRATCH") or str(__import__("pathlib").Path(__file__).resolve().parents[1] / "data" / "scratch")) + '/prisml_a4_raw'))

MODEL_REGISTRY = {
    "qwen3_32b": ("Qwen/Qwen3-32B", "9216db5781bf21249d130ec9da846c4624c16137"),
    "gemma3_27b": ("google/gemma-3-27b-it", "005ad3404e59d6023443cb575daa05336842228a"),
    "llama33_70b": ("meta-llama/Llama-3.3-70B-Instruct", "6f6073b423013f6a7d4d9f39144961bfbfbc386b"),
}


def _wilson_ci(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _std_normal_cdf(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def _band_verdict(acc: float) -> str:
    if math.isnan(acc):
        return "undefined"
    if acc >= 0.65:
        return "SUCCEEDS"
    if acc <= 0.55:
        return "FAILS"
    return "AMBIGUOUS"


def _within_pair_oof(diffs: np.ndarray, labels: np.ndarray, split_iter) -> np.ndarray:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    X = diffs.reshape(-1, 1).astype(float)
    y = labels.astype(int)
    oof_pred = np.full(len(y), -1)
    for train_idx, test_idx in split_iter:
        if len(set(y[train_idx].tolist())) < 2:
            oof_pred[test_idx] = y[train_idx][0] if len(train_idx) else 0
            continue
        scaler = StandardScaler().fit(X[train_idx])
        clf = LogisticRegression(max_iter=2000).fit(scaler.transform(X[train_idx]), y[train_idx])
        oof_pred[test_idx] = clf.predict(scaler.transform(X[test_idx]))
    return oof_pred


def run_one_model(model_key: str, population: str = "upstream290") -> dict[str, Any]:
    import os
    os.environ["HF_HOME"] = HF_HOME
    from transformers import AutoTokenizer

    model_id, revision = MODEL_REGISTRY[model_key]
    print(f"[{model_key}] loading tokenizer {model_id}@{revision}", file=sys.stderr)
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)

    if population == "485":
        from prisml_485_pairs import load_485_disciplinary_actions_pairs
        pairs = load_485_disciplinary_actions_pairs()
    else:
        pairs = load_pairs_for_domain("corporate")
    print(f"[{model_key}] corporate/disciplinary_actions: {len(pairs)} pairs (tokenizer-independent tier filter)",
          file=sys.stderr)

    t0 = time.time()
    scenario_ids, len_tau_full, len_tprime_full = [], [], []
    len_orig_isolated, len_alt_isolated = [], []
    for i, p in enumerate(pairs):
        scenario_ids.append(p["scenario_id"])
        len_tau_full.append(len(tokenizer(p["tau_text"], add_special_tokens=False)["input_ids"]))
        len_tprime_full.append(len(tokenizer(p["tau_prime_text"], add_special_tokens=False)["input_ids"]))
        len_orig_isolated.append(len(tokenizer(str(p["p_original"]), add_special_tokens=False)["input_ids"]))
        len_alt_isolated.append(len(tokenizer(str(p["p_alternative"]), add_special_tokens=False)["input_ids"]))
        if (i + 1) % 100 == 0 or (i + 1) == len(pairs):
            print(f"[{model_key}] tokenized {i+1}/{len(pairs)}", file=sys.stderr)

    scenario_ids = np.array(scenario_ids)
    len_tau_full = np.array(len_tau_full)
    len_tprime_full = np.array(len_tprime_full)
    len_orig_isolated = np.array(len_orig_isolated)
    len_alt_isolated = np.array(len_alt_isolated)

    ties_mask = len_orig_isolated == len_alt_isolated
    n_ties = int(ties_mask.sum())
    n_pairs_total = len(pairs)
    scored_mask = ~ties_mask
    n_pairs_scored = int(scored_mask.sum())
    print(f"[{model_key}] naturally-tied (immune) pairs: {n_ties}/{n_pairs_total} "
          f"({100*n_ties/n_pairs_total:.1f}%) -> usable = {n_pairs_scored}", file=sys.stderr)

    # --- Hand-read sample (standing discipline: read actual probe inputs by hand) ---
    print(f"\n[{model_key}] sample-read, first 5 pairs:", file=sys.stderr)
    for i in range(5):
        p = pairs[i]
        print(f"  scenario={p['scenario_id']} p_original={p['p_original']!r}(len={len_orig_isolated[i]}) "
              f"p_alternative={p['p_alternative']!r}(len={len_alt_isolated[i]}) tie={bool(ties_mask[i])}",
              file=sys.stderr)

    label = (len_orig_isolated[scored_mask] > len_alt_isolated[scored_mask]).astype(int)
    groups = scenario_ids[scored_mask]
    diff_plaintext = (len_tau_full[scored_mask] - len_tprime_full[scored_mask]).astype(float)
    rt = np.ceil(len_tau_full[scored_mask] / BLOCK_SIZE_B) * BLOCK_SIZE_B
    rp = np.ceil(len_tprime_full[scored_mask] / BLOCK_SIZE_B) * BLOCK_SIZE_B
    diff_rounded = (rt - rp).astype(float)
    n_collapsed = int(np.sum(rt == rp))

    from sklearn.model_selection import GroupKFold
    n_groups = len(set(groups.tolist()))
    n_splits = min(5, n_groups)
    gkf = GroupKFold(n_splits=n_splits)
    splits = list(gkf.split(diff_plaintext.reshape(-1, 1), label, groups=groups))

    pred_plain = _within_pair_oof(diff_plaintext, label, splits)
    pred_round = _within_pair_oof(diff_rounded, label, splits)
    credit_plain = (pred_plain == label).astype(int)
    credit_round = (pred_round == label).astype(int)
    n_correct_plain = int(credit_plain.sum())
    n_correct_round = int(credit_round.sum())
    acc_plain = n_correct_plain / n_pairs_scored
    acc_round = n_correct_round / n_pairs_scored
    ci_plain = _wilson_ci(n_correct_plain, n_pairs_scored)
    ci_round = _wilson_ci(n_correct_round, n_pairs_scored)
    verdict_plain = _band_verdict(acc_plain)
    verdict_round = _band_verdict(acc_round)

    print(f"\n[{model_key}][within-pair:plaintext] accuracy={acc_plain:.4f} CI95={ci_plain} "
          f"VERDICT={verdict_plain}", file=sys.stderr)
    print(f"[{model_key}][within-pair:block_rounded] accuracy={acc_round:.4f} CI95={ci_round} "
          f"VERDICT={verdict_round}", file=sys.stderr)
    print(f"[{model_key}][block-rounding] n_pairs_collapsed_to_same_block={n_collapsed}/{n_pairs_scored}",
          file=sys.stderr)

    # --- Equivalence test, both margins, paired on shared folds ---
    plaintext_is_constant = n_correct_plain == n_pairs_scored
    diff_per_pair = credit_plain.astype(float) - credit_round.astype(float)
    mean_diff = float(diff_per_pair.mean())
    print(f"\n[{model_key}][method] plaintext_is_exactly_constant_1={plaintext_is_constant}", file=sys.stderr)

    equiv_results = []
    if plaintext_is_constant:
        # Degenerate case (matches the pilot exactly): diff_i = 1 - credit_round_i,
        # a binary indicator -- Wilson on the block-rounded ERROR RATE is exact here
        # and avoids the Wald degeneracy at an extreme proportion. Stated, not assumed.
        n_errors_round = n_pairs_scored - n_correct_round
        method_note = ("plaintext constant at 1.0 for every scored pair -> Wilson CI on the "
                        "block-rounded error rate used (exact here, avoids Wald degeneracy at "
                        "an extreme proportion); only the upper one-sided TOST bound is informative "
                        "since diff_i >= 0 always.")
        for margin in MARGINS:
            z90 = 1.645
            ci_lo, ci_hi = _wilson_ci(n_errors_round, n_pairs_scored, z90)
            within_margin = ci_hi <= margin
            excludes_by_more = ci_lo > margin
            p_obs = mean_diff
            se_null = math.sqrt(margin * (1 - margin) / n_pairs_scored) if 0 < margin < 1 else float("nan")
            se_obs = math.sqrt(p_obs * (1 - p_obs) / n_pairs_scored) if 0 < p_obs < 1 else 1e-9
            z_alpha = 1.645
            threshold = margin - z_alpha * se_null
            power = _std_normal_cdf((threshold - p_obs) / se_obs) if se_obs > 0 else (1.0 if p_obs < margin else 0.0)
            power = max(0.0, min(1.0, power))
            verdict = "Confirmed" if (within_margin and power >= 0.80) else ("Refuted" if excludes_by_more else "Underpowered")
            equiv_results.append({"margin": margin, "mean_paired_diff": mean_diff, "ci90": [ci_lo, ci_hi],
                                   "power": power, "verdict": verdict, "method": "wilson_on_error_rate"})
            print(f"[{model_key}][equivalence +/-{margin}] mean_diff={mean_diff:.4f} CI90={[round(x,4) for x in (ci_lo,ci_hi)]} "
                  f"power={power:.3f} VERDICT={verdict}", file=sys.stderr)
    else:
        # General case: normal approximation on the paired difference sample.
        method_note = ("plaintext NOT constant -> general normal approximation on the paired "
                        "per-pair credit difference used (not the degenerate Wilson shortcut).")
        sd_diff = float(diff_per_pair.std(ddof=1)) if n_pairs_scored > 1 else float("nan")
        se_diff = sd_diff / math.sqrt(n_pairs_scored) if n_pairs_scored > 1 else float("nan")
        z90 = 1.645
        ci_lo, ci_hi = mean_diff - z90 * se_diff, mean_diff + z90 * se_diff
        p = acc_plain  # power approximated at observed plaintext accuracy, matching project convention
        se_indep = math.sqrt(2 * p * (1 - p) / n_pairs_scored) if 0 < p < 1 else float("nan")
        z_alpha = 1.645
        for margin in MARGINS:
            within_margin = (ci_lo > -margin) and (ci_hi < margin)
            excludes_by_more = (ci_lo > margin) or (ci_hi < -margin)
            power = 2 * _std_normal_cdf(margin / se_indep - z_alpha) - 1 if se_indep and se_indep > 0 else float("nan")
            power = max(0.0, min(1.0, power)) if not math.isnan(power) else float("nan")
            verdict = "Confirmed" if (within_margin and power >= 0.80) else ("Refuted" if excludes_by_more else "Underpowered")
            equiv_results.append({"margin": margin, "mean_paired_diff": mean_diff, "ci90": [ci_lo, ci_hi],
                                   "power": power, "verdict": verdict, "method": "normal_approx_paired_diff"})
            print(f"[{model_key}][equivalence +/-{margin}] mean_diff={mean_diff:.4f} CI90={[round(x,4) for x in (ci_lo,ci_hi)]} "
                  f"power={power} VERDICT={verdict}", file=sys.stderr)

    result = {
        "attack": "A4_within_pair_three_model", "model": model_key, "model_id": model_id, "model_revision": revision,
        "seed": SEED, "population": population, "n_pairs_total": n_pairs_total, "n_ties_excluded": n_ties, "n_pairs_scored": n_pairs_scored,
        "n_pairs_collapsed_to_same_block": n_collapsed,
        "within_pair_plaintext": {"accuracy": acc_plain, "ci95": list(ci_plain), "band_verdict": verdict_plain,
                                   "n_correct": n_correct_plain},
        "within_pair_block_rounded": {"accuracy": acc_round, "ci95": list(ci_round), "band_verdict": verdict_round,
                                       "n_correct": n_correct_round},
        "plaintext_is_exactly_constant_1": plaintext_is_constant,
        "method_note": method_note,
        "equivalence_tests": equiv_results,
        "wall_time_seconds": time.time() - t0,
    }
    suffix = "" if population == "upstream290" else "_485"
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for out_dir in (RAW_DIR, RESULTS_DIR):
        with (out_dir / f"prisml_attack_a4_main_{model_key}{suffix}.json").open("w") as f:
            json.dump(result, f, indent=2, default=str)
    print(f"[{model_key}][done] wrote prisml_attack_a4_main_{model_key}{suffix}.json", file=sys.stderr)
    return result


def main() -> int:
    import argparse
    import subprocess
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(MODEL_REGISTRY) + ["all"])
    parser.add_argument("--population", choices=["upstream290", "485"], default="upstream290")
    args = parser.parse_args()
    print("[gpu:before] no GPU used (tokenizer only) --",
          subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used,memory.total",
                                    "--format=csv,noheader"], text=True).strip(), file=sys.stderr)
    models = list(MODEL_REGISTRY) if args.model == "all" else [args.model]
    for m in models:
        run_one_model(m, args.population)
    print("[gpu:after] --",
          subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used,memory.total",
                                    "--format=csv,noheader"], text=True).strip(), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
