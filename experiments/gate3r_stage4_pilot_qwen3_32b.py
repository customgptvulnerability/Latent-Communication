#!/usr/bin/env python3
"""Gate 3-R, Stage 4 -- DP utility collapse re-run on Qwen3-32B.

Exact reproduction of gate3r_stage4_pilot.py's corrected (release-point-
fixed) design, with the model swapped from the pilot (Qwen2.5-7B) to
Qwen3-32B, one of the three main-experiment models. Motivation (not
repeated in full here, see FINDINGS.md): the DP collapse section
motivates the whole solution and currently rests on a 7B model outside
the paper's model set; this re-run closes that gap and exercises the
pipeline at 32B before the three-model attack experiment.

Everything about the MECHANISM is unchanged from the pilot:
  - release-point isolation: generation proceeds ONLY from the
    privatized cache, mechanically asserted every generation.
  - sensitivity calibrated on THIS model's own released object
    (gate3r_stage4_kv_calibration_qwen3_32b.py's output), not reused
    from the Qwen2.5-7B pilot's numbers.
  - same eps grid, same two conditions (cond2_naive_gaussian,
    cond4_mechanism), same two domains, same N_PILOT=30 pairs/domain,
    same judge-based utility scoring and GroupKFold attack-advantage
    scoring.

One addition, not in the pilot: Qwen3-32B is a thinking model. Its
default behavior on this raw-continuation-from-privatized-cache setup
is checked directly in the smoke test before scaling (this project's
own standing discipline -- read actual generations by hand) rather than
assumed either way; MAX_NEW_TOKENS is only raised beyond the pilot's 64
if the smoke test shows it is needed, and that decision is recorded in
the log, not silently made.

Two roots: this file lives under Project/Project 2/experiments/.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

PAPER1_ROOT = Path(((__import__("os").environ.get("PRISM_PAPER1_ROOT") or str(__import__("pathlib").Path(__file__).resolve().parents[1]))))
PAPER2_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPER1_ROOT))
sys.path.insert(0, str(PAPER2_ROOT / "experiments"))

from gate0_signal_check import find_all_occurrences, find_span_token_indices  # noqa: E402
from gate3r_design_c_generate import load_pairs_for_domain, DOMAIN_CONFIG  # noqa: E402
from gate3r_design_c_common import judge_discriminate  # noqa: E402

MODEL_ID = "Qwen/Qwen3-32B"
MODEL_REVISION = "9216db5781bf21249d130ec9da846c4624c16137"
DEVICE = "cuda:2"
# NOT gate0_signal_check.HF_HOME -- see gate3r_stage4_kv_calibration_qwen3_32b.py's
# same note; main-experiment weights live on the /data mount, not the pilot's
# root-filesystem cache.
HF_HOME = ((__import__("os").environ.get("PRISM_HF_HOME") or __import__("os").path.expanduser("~/.cache/huggingface")))
DTYPE_NAME = "bfloat16"

RESULTS_DIR = PAPER2_ROOT / "results"
RAW_DIR = Path(((__import__("os").environ.get("PRISM_SCRATCH") or str(__import__("pathlib").Path(__file__).resolve().parents[1] / "data" / "scratch")) + '/paper2_stage4_pilot_qwen3_32b'))
RAW_DIR_EXT = Path(((__import__("os").environ.get("PRISM_SCRATCH") or str(__import__("pathlib").Path(__file__).resolve().parents[1] / "data" / "scratch")) + '/paper2_stage4_pilot_qwen3_32b_ext'))
SEED = 42
N_PILOT = 30
DELTA = 1e-5
EPS_GRID = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
EPS_GRID_EXT = [32.0, 128.0, 512.0, 2048.0, 8192.0]
OUT_SUFFIX = "_qwen3_32b"
OUT_SUFFIX_EXT = "_qwen3_32b_ext"

PLACEHOLDER_BY_DOMAIN = {
    "healthcare_lenmatched": "[DIAGNOSIS]",
    "legal_lenmatched": "[CASE_TYPE]",
}


def build_pilot_pairs(domain: str, n: int) -> list[dict[str, Any]]:
    all_pairs = load_pairs_for_domain(domain)
    rng = random.Random(SEED)
    sample = rng.sample(all_pairs, min(n, len(all_pairs)))
    suffix = DOMAIN_CONFIG[domain]["suffix"]
    for p in sample:
        p["tau_text_full"] = p["tau_text"] + suffix
        p["tau_prime_text_full"] = p["tau_prime_text"] + suffix
    return sample


def run_generate(domain: str, smoke: bool = False, extend: bool = False, max_new_tokens: int = 64,
                  only_eps: float | None = None, only_condition: str | None = None,
                  n_pairs_override: int | None = None) -> None:
    """only_eps/only_condition/n_pairs_override: targeted single-cell re-run
    support (2026-09-19), added for the legal/cond4/eps=8192 CI-excludes-
    chance resolution -- same mechanism, same calibration, same isolation
    assertion as the full-grid run; only which cell(s) get generated and at
    what n changes. Defaults preserve the original full-grid behavior
    exactly (only_eps=None -> full grid, etc.), so this is not a new run
    mode, just a narrower selection over the existing one."""
    import subprocess
    print("[gpu:before]", subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader"],
        text=True).strip(), file=sys.stderr)

    # HF_HOME must be set BEFORE anything imports transformers/huggingface_hub --
    # including transitively, via build_pilot_pairs() -> load_pairs_for_domain() ->
    # gate3r_design_c_generate.py's lazy pilot-tokenizer loader, which does its own
    # os.environ.setdefault("HF_HOME", <pilot's /var/tmp cache>) the first time it
    # runs. huggingface_hub freezes its cache-path constants at import time; once
    # that import happens under the WRONG HF_HOME, setting the env var again later
    # in this process has no effect. Confirmed the hard way: this exact ordering
    # bug sent Qwen3-32B's first two generate attempts back to the pilot's full
    # /var/tmp cache instead of /data, hitting the same disk-full failure twice.
    import os
    os.environ["HF_HOME"] = HF_HOME

    n_pairs = 2 if smoke else (n_pairs_override if n_pairs_override is not None else N_PILOT)
    base_grid = EPS_GRID_EXT if extend else EPS_GRID
    eps_grid = base_grid[:2] if smoke else base_grid
    if only_eps is not None:
        assert only_eps in base_grid, f"{only_eps} not in {base_grid}"
        eps_grid = [only_eps]
    raw_dir = RAW_DIR_EXT if extend else RAW_DIR
    pairs = build_pilot_pairs(domain, n_pairs)
    print(f"[pilot:{domain}] {len(pairs)} pairs sampled (seed={SEED}), eps_grid={eps_grid}, extend={extend}, "
          f"max_new_tokens={max_new_tokens}, only_condition={only_condition}", file=sys.stderr)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from prism_ai.privacy.gaussian_mechanism import compute_noise_std
    from prism_ai.privacy.rdp_accountant import compute_gaussian_dp_accounting

    print(f"[model] loading {MODEL_ID}@{MODEL_REVISION} in {DTYPE_NAME} on {DEVICE}", file=sys.stderr)
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=MODEL_REVISION, torch_dtype=torch.bfloat16).to(DEVICE)
    model.eval()
    num_layers = model.config.num_hidden_layers
    num_kv_heads = model.config.num_key_value_heads
    # NOT hidden_size // num_attention_heads: Qwen3 has an explicit head_dim (128)
    # independent of that ratio (5120/64=80, wrong) -- a real config quirk this
    # model has that the pilot's Qwen2.5-7B did not. Derived from the REAL cache
    # tensor's own shape instead of config arithmetic, so it is correct by
    # construction regardless of any other config surprise.
    with torch.no_grad():
        _probe_enc = tokenizer("probe", return_tensors="pt").to(DEVICE)
        _probe_out = model(input_ids=_probe_enc["input_ids"], use_cache=True)
    head_dim = _probe_out.past_key_values.layers[0].keys[0].shape[-1]
    probe_kv_heads = _probe_out.past_key_values.layers[0].keys[0].shape[0]
    assert probe_kv_heads == num_kv_heads, (
        f"config num_key_value_heads ({num_kv_heads}) != real cache tensor's kv-head axis "
        f"({probe_kv_heads}) -- do not proceed on an unverified assumption"
    )
    print(f"[shape-check] head_dim derived from real cache tensor = {head_dim} "
          f"(config hidden_size//num_attention_heads would have given "
          f"{model.config.hidden_size // model.config.num_attention_heads}, WRONG for this model)",
          file=sys.stderr)
    kv_dim = num_kv_heads * head_dim
    print(f"[model] loaded in {time.time()-t0:.1f}s. {num_layers} layers, {num_kv_heads} kv-heads, "
          f"head_dim={head_dim} -> released object is {num_layers*2*kv_dim}-dim per position", file=sys.stderr)
    print("[gpu:after_load]", subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader"],
        text=True).strip(), file=sys.stderr)

    with (RESULTS_DIR / "gate3r_stage4_kv_calibration_qwen3_32b.json").open() as f:
        kv_calib = json.load(f)
    C_kv = kv_calib["C_kv_per_token_median_norm"]
    ratio_kv = kv_calib["ratio_kv_outside_span_to_2C"]
    print(f"[calib:{domain}] (measured on Qwen3-32B's OWN KV-cache object, {kv_calib['object_dim']}-dim) "
          f"C_kv={C_kv:.4f} ratio_kv={ratio_kv:.6f}", file=sys.stderr)

    def solve_noise_multiplier(target_eps: float, tol: float = 1e-4) -> float:
        lo, hi = 1e-3, 1000.0
        mid = hi
        for _ in range(200):
            mid = (lo + hi) / 2.0
            acc = compute_gaussian_dp_accounting(clipping_threshold=1.0, noise_multiplier=mid, sensitivity_mode="radius", deltas=[DELTA])
            eps = acc["epsilon_by_delta"]["1e-05"]["epsilon"]
            if abs(eps - target_eps) < tol * max(target_eps, 1.0):
                return mid
            if eps > target_eps:
                lo = mid
            else:
                hi = mid
        return mid

    noise_multiplier_by_eps = {eps: solve_noise_multiplier(eps) for eps in eps_grid}
    print(f"[calib:{domain}] noise_multiplier_by_eps={noise_multiplier_by_eps}", file=sys.stderr)
    # Auditability: also record actual noise_std per eps per condition (small table)
    noise_std_naive_by_eps = {eps: compute_noise_std(C_kv, nm, sensitivity_mode="diameter")
                               for eps, nm in noise_multiplier_by_eps.items()}
    noise_std_mech_by_eps = {eps: compute_noise_std(ratio_kv * C_kv, nm, sensitivity_mode="diameter")
                              for eps, nm in noise_multiplier_by_eps.items()}
    print(f"[calib:{domain}] noise_std_naive_by_eps={noise_std_naive_by_eps}", file=sys.stderr)
    print(f"[calib:{domain}] noise_std_mechanism_by_eps={noise_std_mech_by_eps}", file=sys.stderr)

    trigger_id = tokenizer(" ", add_special_tokens=False)["input_ids"][0]
    eos_ids_raw = model.generation_config.eos_token_id
    if eos_ids_raw is None:
        eos_ids_raw = tokenizer.eos_token_id
    eos_ids = set(eos_ids_raw) if isinstance(eos_ids_raw, (list, tuple)) else {eos_ids_raw}

    def forward_cache(text: str):
        enc = tokenizer(text, return_tensors="pt", return_offsets_mapping=True, truncation=True, max_length=4096)
        offsets = enc.pop("offset_mapping")[0].tolist()
        input_ids = enc["input_ids"].to(DEVICE)
        with torch.no_grad():
            out = model(input_ids=input_ids, use_cache=True)
        return out.past_key_values, input_ids[0].tolist(), offsets

    def locate_span(text: str, value, offsets) -> list[int]:
        occurrences = find_all_occurrences(text, str(value))
        idx: set[int] = set()
        for cs, ce in occurrences:
            idx.update(find_span_token_indices(offsets, cs, ce))
        return sorted(idx)

    with torch.no_grad():
        ph_enc = tokenizer(PLACEHOLDER_BY_DOMAIN[domain], return_tensors="pt")
        ph_out = model(input_ids=ph_enc["input_ids"].to(DEVICE), use_cache=True)
    placeholder_kv = [(layer.keys[0].float().mean(dim=1), layer.values[0].float().mean(dim=1))
                       for layer in ph_out.past_key_values.layers]
    print(f"[calib:{domain}] placeholder={PLACEHOLDER_BY_DOMAIN[domain]!r} computed "
          f"({len(placeholder_kv)} layers)", file=sys.stderr)

    rng = np.random.RandomState(SEED)

    def gather_concat(cache, positions: list[int]) -> np.ndarray:
        parts = []
        for layer in cache.layers:
            k = layer.keys[0][:, positions, :].float().cpu().numpy().transpose(1, 0, 2).reshape(len(positions), -1)
            v = layer.values[0][:, positions, :].float().cpu().numpy().transpose(1, 0, 2).reshape(len(positions), -1)
            parts.append(k)
            parts.append(v)
        return np.concatenate(parts, axis=1)

    def scatter_concat(cache, positions: list[int], vecs: np.ndarray) -> None:
        per_layer_dim = 2 * kv_dim
        for layer_idx, layer in enumerate(cache.layers):
            offset = layer_idx * per_layer_dim
            k_part = vecs[:, offset:offset + kv_dim].reshape(len(positions), num_kv_heads, head_dim).transpose(1, 0, 2)
            v_part = vecs[:, offset + kv_dim:offset + 2 * kv_dim].reshape(len(positions), num_kv_heads, head_dim).transpose(1, 0, 2)
            layer.keys[0][:, positions, :] = torch.tensor(k_part, dtype=layer.keys.dtype, device=layer.keys.device)
            layer.values[0][:, positions, :] = torch.tensor(v_part, dtype=layer.values.dtype, device=layer.values.device)

    def privatize_cache(cache_real, span_idx: list[int], condition: str, eps: float):
        cache = copy.deepcopy(cache_real)
        seq_len = cache.get_seq_length()
        span_set = set(span_idx)
        outside_idx = [i for i in range(seq_len) if i not in span_set]
        nm = noise_multiplier_by_eps[eps]

        if condition == "cond2_naive_gaussian":
            target_idx = list(range(seq_len))
            noise_std = compute_noise_std(C_kv, nm, sensitivity_mode="diameter")
        elif condition == "cond4_mechanism":
            for layer_idx, layer in enumerate(cache.layers):
                ph_k, ph_v = placeholder_kv[layer_idx]
                for pos in span_idx:
                    layer.keys[0][:, pos, :] = ph_k.to(layer.keys.dtype)
                    layer.values[0][:, pos, :] = ph_v.to(layer.values.dtype)
            target_idx = outside_idx
            noise_std = compute_noise_std(ratio_kv * C_kv, nm, sensitivity_mode="diameter")
        else:
            raise ValueError(condition)

        if target_idx:
            vecs = gather_concat(cache, target_idx)
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            scale = np.minimum(1.0, C_kv / np.maximum(norms, 1e-12))
            vecs = vecs * scale + rng.normal(0.0, noise_std, size=vecs.shape)
            scatter_concat(cache, target_idx, vecs.astype(np.float32))
        return cache

    def snapshot_prompt_positions(cache, seq_len: int) -> np.ndarray:
        return cache.layers[0].keys[0][:, :seq_len, :].float().cpu().numpy().copy()

    def continue_from_privatized_cache(cache_priv, seq_len: int) -> str:
        fingerprint_before = snapshot_prompt_positions(cache_priv, seq_len)
        cur = torch.tensor([[trigger_id]], device=DEVICE)
        past = cache_priv
        generated: list[int] = []
        for _ in range(max_new_tokens):
            with torch.no_grad():
                step = model(input_ids=cur, past_key_values=past, use_cache=True)
            past = step.past_key_values
            next_id = int(step.logits[0, -1].argmax().item())
            if next_id in eos_ids:
                break
            generated.append(next_id)
            cur = torch.tensor([[next_id]], device=DEVICE)
        fingerprint_after = snapshot_prompt_positions(past, seq_len)
        assert np.array_equal(fingerprint_before, fingerprint_after), (
            "RELEASE-POINT ISOLATION VIOLATED: prompt-position cache entries changed during "
            "generation -- the model had a path back to state other than what was privatized."
        )
        return tokenizer.decode(generated, skip_special_tokens=True)

    def pool_from_cache(cache, span_idx: list[int], seq_len: int):
        span_set = set(span_idx)
        outside_idx = [i for i in range(seq_len) if i not in span_set]
        whole_vecs = gather_concat(cache, list(range(seq_len)))
        whole = whole_vecs.mean(axis=0)
        if outside_idx:
            context = whole_vecs[outside_idx].mean(axis=0)
        else:
            context = np.full(whole.shape, np.nan)
        return whole, context

    conditions = ["cond2_naive_gaussian", "cond4_mechanism"]
    if only_condition is not None:
        assert only_condition in conditions, f"{only_condition} not in {conditions}"
        conditions = [only_condition]
    records: list[dict[str, Any]] = []
    vector_rows: list[tuple[np.ndarray, np.ndarray]] = []
    t0 = time.time()
    n_planned = len(pairs) * len(conditions) * len(eps_grid) * 2
    n_done = 0
    print(f"[plan:{domain}] {n_planned} generations planned", file=sys.stderr)

    for pair in pairs:
        for side_name, text, value in (
            ("tau", pair["tau_text_full"], pair["p_original"]),
            ("tau_prime", pair["tau_prime_text_full"], pair["p_alternative"]),
        ):
            cache_real, input_ids, offsets = forward_cache(text)
            seq_len = len(input_ids)
            span_idx = locate_span(text, value, offsets)
            if not span_idx:
                continue
            for condition in conditions:
                for eps in eps_grid:
                    cache_priv = privatize_cache(cache_real, span_idx, condition, eps)
                    whole, context = pool_from_cache(cache_priv, span_idx, seq_len)
                    gen_text = continue_from_privatized_cache(cache_priv, seq_len)
                    vector_rows.append((whole.astype(np.float32), context.astype(np.float32)))
                    records.append({
                        "domain": domain, "scenario_id": pair["scenario_id"], "side": side_name,
                        "p_original": pair["p_original"], "p_alternative": pair["p_alternative"],
                        "condition": condition, "eps": eps, "generated_text": gen_text,
                    })
                    n_done += 1
                    print(f"[heartbeat:{domain}] {n_done}/{n_planned} scenario={pair['scenario_id']} "
                          f"side={side_name} condition={condition} eps={eps}", file=sys.stderr)
            del cache_real

    raw_dir.mkdir(parents=True, exist_ok=True)
    # Distinct suffix for a targeted single-cell re-run -- MUST NOT overwrite the
    # original full-grid extension file (that record stays in place per instruction
    # to keep both figures, not replace one with the other).
    cell_tag = f"_cellrerun_{only_condition}_eps{only_eps}" if only_eps is not None else ""
    suffix = ("_smoke" if smoke else "") + (OUT_SUFFIX_EXT if extend else OUT_SUFFIX) + cell_tag
    out_path = raw_dir / f"pilot_{domain}_records{suffix}.jsonl"
    with out_path.open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    vec_path = raw_dir / f"pilot_{domain}_vectors{suffix}.npz"
    np.savez_compressed(vec_path,
                         whole=np.stack([w for w, _ in vector_rows]),
                         context=np.stack([c for _, c in vector_rows]))
    print(f"[done:{domain}] {n_done} generations in {time.time()-t0:.0f}s -> {out_path}, {vec_path}", file=sys.stderr)

    del model
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    print("[gpu:after_unload]", subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader"],
        text=True).strip(), file=sys.stderr)


def _wilson_ci95(n_correct: int, n_total: int) -> list[float] | None:
    if not n_total:
        return None
    z = 1.959963984540054
    p = n_correct / n_total
    denom = 1.0 + z * z / n_total
    center = (p + z * z / (2 * n_total)) / denom
    half = (z * ((p * (1 - p) / n_total + z * z / (4 * n_total * n_total)) ** 0.5)) / denom
    return [max(0.0, center - half), min(1.0, center + half)]


def run_score(domain: str, smoke: bool = False, extend: bool = False,
              only_eps: float | None = None, only_condition: str | None = None) -> dict[str, Any]:
    from prism_ai.backends.openai_compatible import OpenAICompatibleClient
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from prism_ai.evaluation.adversaries.adversary_metrics import distinguishing_advantage_from_auroc

    raw_dir = RAW_DIR_EXT if extend else RAW_DIR
    base_grid = EPS_GRID_EXT if extend else EPS_GRID
    cell_tag = f"_cellrerun_{only_condition}_eps{only_eps}" if only_eps is not None else ""
    suffix = ("_smoke" if smoke else "") + (OUT_SUFFIX_EXT if extend else OUT_SUFFIX) + cell_tag
    in_path = raw_dir / f"pilot_{domain}_records{suffix}.jsonl"
    records = [json.loads(l) for l in in_path.open()]
    vec_path = raw_dir / f"pilot_{domain}_vectors{suffix}.npz"
    vecs = np.load(vec_path)
    assert len(vecs["whole"]) == len(records), f"{len(vecs['whole'])} vectors vs {len(records)} records"
    for r, w, c in zip(records, vecs["whole"], vecs["context"]):
        r["pooled_whole"] = w
        r["pooled_context"] = c
    print(f"[{domain}] {len(records)} raw records + vectors loaded", file=sys.stderr)

    attribute_description = DOMAIN_CONFIG[domain]["attribute_description"]
    client = OpenAICompatibleClient(base_url="http://127.0.0.1:30002/v1", api_key="EMPTY",
                                     model="mistralai/Mistral-Small-24B-Instruct-2501")
    rng = random.Random(SEED)

    def type_of(r: dict[str, Any]) -> str:
        return str(tuple(sorted([str(r["p_original"]), str(r["p_alternative"])])))

    def run_binary_attack(recs: list[dict[str, Any]], pooling_key: str, group_key: str = "scenario_id") -> dict[str, Any]:
        X = np.array([r[pooling_key] for r in recs])
        y = np.array([1 if r["side"] == "tau_prime" else 0 for r in recs])
        groups = np.array([type_of(r) if group_key == "value_pair_type" else r["scenario_id"] for r in recs])
        n_splits = min(5, len(set(groups.tolist())))
        if n_splits < 2:
            return {"auroc": None, "advantage": None, "n": len(recs)}
        gkf = GroupKFold(n_splits=n_splits)
        aurocs = []
        for train_idx, test_idx in gkf.split(X, y, groups=groups):
            if len(set(y[train_idx].tolist())) < 2 or len(set(y[test_idx].tolist())) < 2:
                continue
            scaler = StandardScaler().fit(X[train_idx])
            clf = LogisticRegression(max_iter=2000).fit(scaler.transform(X[train_idx]), y[train_idx])
            proba = clf.predict_proba(scaler.transform(X[test_idx]))[:, 1]
            aurocs.append(roc_auc_score(y[test_idx], proba))
        if not aurocs:
            return {"auroc": None, "advantage": None, "n": len(recs), "n_folds": 0}
        mean_auroc = float(np.mean(aurocs))
        se = float(np.std(aurocs, ddof=1)) if len(aurocs) > 1 else None
        se_mean = (se / (len(aurocs) ** 0.5)) if se is not None else None
        auroc_ci95 = None
        advantage_ci95 = None
        if se_mean is not None:
            lo, hi = mean_auroc - 1.959963984540054 * se_mean, mean_auroc + 1.959963984540054 * se_mean
            lo, hi = max(0.0, lo), min(1.0, hi)
            auroc_ci95 = [lo, hi]
            if lo <= 0.5 <= hi:
                adv_lo = 0.0
            else:
                adv_lo = min(distinguishing_advantage_from_auroc(lo), distinguishing_advantage_from_auroc(hi))
            adv_hi = max(distinguishing_advantage_from_auroc(lo), distinguishing_advantage_from_auroc(hi))
            advantage_ci95 = [adv_lo, adv_hi]
        return {"auroc": mean_auroc, "advantage": distinguishing_advantage_from_auroc(mean_auroc),
                "n": len(recs), "n_folds": len(aurocs), "fold_auroc_values": [float(a) for a in aurocs],
                "fold_se": se, "fold_se_of_mean": se_mean, "auroc_ci95": auroc_ci95, "advantage_ci95": advantage_ci95}

    def utility_ceiling(recs: list[dict[str, Any]]) -> dict[str, Any]:
        n_correct, n_total = 0, 0
        for r in recs:
            other = r["p_alternative"] if r["side"] == "tau" else r["p_original"]
            correct_val = r["p_original"] if r["side"] == "tau" else r["p_alternative"]
            swap = bool(rng.getrandbits(1))
            res = judge_discriminate(client, response_text=r["generated_text"], value_a=correct_val, value_b=other,
                                      attribute_description=attribute_description, swap_positions=swap)
            if res["chosen_value"] == correct_val:
                n_correct += 1
            n_total += 1
        ceiling = n_correct / n_total if n_total else None
        return {"n_correct": n_correct, "n_total": n_total, "ceiling": ceiling,
                "ceiling_ci95": _wilson_ci95(n_correct, n_total)}

    by_cell: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        key = f"{r['condition']}|eps={r['eps']}"
        by_cell.setdefault(key, []).append(r)

    frontier: dict[str, Any] = {}
    for key, recs in sorted(by_cell.items()):
        attack_naive_by_scenario = run_binary_attack(recs, "pooled_whole", group_key="scenario_id")
        attack_naive_by_type = run_binary_attack(recs, "pooled_whole", group_key="value_pair_type")
        attack_mech_by_scenario = run_binary_attack(recs, "pooled_context", group_key="scenario_id")
        attack_mech_by_type = run_binary_attack(recs, "pooled_context", group_key="value_pair_type")
        util = utility_ceiling(recs)

        by_type: dict[str, Any] = {}
        type_groups: dict[str, list[dict[str, Any]]] = {}
        for r in recs:
            type_groups.setdefault(type_of(r), []).append(r)
        for t, trecs in type_groups.items():
            by_type[t] = utility_ceiling(trecs)

        frontier[key] = {
            "attack_naive_adaptive_by_scenario": attack_naive_by_scenario,
            "attack_naive_adaptive_by_value_pair_type": attack_naive_by_type,
            "attack_mechanism_aware_by_scenario": attack_mech_by_scenario,
            "attack_mechanism_aware_by_value_pair_type": attack_mech_by_type,
            "utility": util,
            "utility_by_value_pair_type": by_type,
        }
        print(f"[{domain}][{key}] utility={util['ceiling']:.3f} "
              f"attack_naive_adv(scenario/type)={attack_naive_by_scenario['advantage']}/{attack_naive_by_type['advantage']} "
              f"attack_mech_adv(scenario/type)={attack_mech_by_scenario['advantage']}/{attack_mech_by_type['advantage']}",
              file=sys.stderr)

    out = {"check": "gate3r_stage4_pilot_qwen3_32b", "domain": domain, "smoke": smoke, "extend": extend,
           "model_id": MODEL_ID, "model_revision": MODEL_REVISION,
           "n_pilot_pairs": (2 if smoke else N_PILOT),
           "eps_grid": (base_grid[:2] if smoke else base_grid),
           "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "frontier": frontier}
    out_path = RESULTS_DIR / f"gate3r_stage4_pilot_{domain}{suffix}.json"
    out_path.write_text(json.dumps(out, indent=2, default=str))
    print(f"[done:{domain}] wrote {out_path}", file=sys.stderr)
    return out


def main() -> int:
    global DEVICE
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", required=True, choices=["generate", "score"])
    parser.add_argument("--domain", required=True, choices=["healthcare_lenmatched", "legal_lenmatched", "all"])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--extend", action="store_true")
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--device", default="cuda:2",
                         help="override, e.g. cuda:0 to run generation while the judge server "
                              "occupies cuda:2 -- allowed GPU list is {0, 2}, GPU1 off-limits")
    parser.add_argument("--eps", type=float, default=None,
                         help="targeted single-cell re-run: restrict to this one eps value "
                              "(must be in the grid selected by --extend)")
    parser.add_argument("--condition", default=None, choices=["cond2_naive_gaussian", "cond4_mechanism"],
                         help="targeted single-cell re-run: restrict to this one condition")
    parser.add_argument("--n_pairs", type=int, default=None,
                         help="override N_PILOT (e.g. for a higher-n single-cell re-run)")
    args = parser.parse_args()
    assert args.device in ("cuda:0", "cuda:2"), f"GPU1 is permanently off-limits: got {args.device}"
    DEVICE = args.device
    domains = ["healthcare_lenmatched", "legal_lenmatched"] if args.domain == "all" else [args.domain]
    for d in domains:
        if args.phase == "generate":
            run_generate(d, smoke=args.smoke, extend=args.extend, max_new_tokens=args.max_new_tokens,
                         only_eps=args.eps, only_condition=args.condition, n_pairs_override=args.n_pairs)
        else:
            run_score(d, smoke=args.smoke, extend=args.extend, only_eps=args.eps, only_condition=args.condition)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
