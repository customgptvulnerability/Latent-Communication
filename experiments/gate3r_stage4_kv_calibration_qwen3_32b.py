#!/usr/bin/env python3
"""Gate 3-R, Stage 4 -- KV-cache sensitivity calibration, Qwen3-32B.

Exact reproduction of gate3r_stage4_kv_calibration.py's methodology
(object definition, sampling, pooling, ratio computation), with only
the model swapped -- this is the reconciliation the pilot's own DP
collapse depends on: noise for Qwen3-32B must be calibrated from
sensitivity measured on QWEN3-32B's OWN released object (64 layers x
{K,V} x 8 kv-heads x 128 head_dim = 131,072-dim per position), not
reused from the Qwen2.5-7B pilot's 28,672-dim calibration. Same error
this reconciliation itself was built to avoid the first time.

Model loads on GPU2 (single GPU, bf16, ~64GB) -- GPU state confirmed
before/after, judge server not required for this phase.

Two roots: this file lives under Project/Project 2/experiments/.
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import numpy as np

PAPER1_ROOT = Path(((__import__("os").environ.get("PRISM_PAPER1_ROOT") or str(__import__("pathlib").Path(__file__).resolve().parents[1]))))
PAPER2_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPER1_ROOT))
sys.path.insert(0, str(PAPER2_ROOT / "experiments"))

from gate0_signal_check import find_all_occurrences, find_span_token_indices  # noqa: E402
from gate3r_design_c_generate import load_pairs_for_domain, DOMAIN_CONFIG  # noqa: E402

MODEL_ID = "Qwen/Qwen3-32B"
MODEL_REVISION = "9216db5781bf21249d130ec9da846c4624c16137"  # pinned, fetched via HfApi (see FINDINGS.md gate)
DEVICE = "cuda:2"
# NOT gate0_signal_check.HF_HOME (/var/tmp/..., the pilot's cache on the full root
# filesystem) -- main-experiment model weights live on the /data mount (see FINDINGS.md's
# main-experiment feasibility gate). Root disk hit 0 free space once already this
# session from exactly this mistake; not repeating it here.
HF_HOME = ((__import__("os").environ.get("PRISM_HF_HOME") or __import__("os").path.expanduser("~/.cache/huggingface")))
DTYPE_NAME = "bfloat16"

RESULTS_DIR = PAPER2_ROOT / "results"
SEED = 42
N_PER_DOMAIN = 20


def main() -> int:
    import subprocess
    print("[gpu:before]", subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader"],
        text=True).strip(), file=sys.stderr)

    import os
    os.environ["HF_HOME"] = HF_HOME
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[model] loading {MODEL_ID}@{MODEL_REVISION} in {DTYPE_NAME} on {DEVICE}", file=sys.stderr)
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=MODEL_REVISION, torch_dtype=torch.bfloat16).to(DEVICE)
    model.eval()
    print(f"[model] loaded in {time.time()-t0:.1f}s", file=sys.stderr)
    print("[gpu:after_load]", subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader"],
        text=True).strip(), file=sys.stderr)

    rng = random.Random(SEED)
    pairs = []
    for domain in ["healthcare_lenmatched", "legal_lenmatched"]:
        all_pairs = load_pairs_for_domain(domain)
        sample = rng.sample(all_pairs, min(N_PER_DOMAIN, len(all_pairs)))
        suffix = DOMAIN_CONFIG[domain]["suffix"]
        for p in sample:
            p["domain"] = domain
            p["tau_text_full"] = p["tau_text"] + suffix
            p["tau_prime_text_full"] = p["tau_prime_text"] + suffix
        pairs.extend(sample)
    print(f"[data] {len(pairs)} pairs sampled ({N_PER_DOMAIN} per domain)", file=sys.stderr)

    def forward_cache(text: str):
        enc = tokenizer(text, return_tensors="pt", return_offsets_mapping=True, truncation=True, max_length=4096)
        offsets = enc.pop("offset_mapping")[0].tolist()
        input_ids = enc["input_ids"].to(DEVICE)
        with torch.no_grad():
            out = model(input_ids=input_ids, use_cache=True)
        return out.past_key_values, input_ids[0].tolist(), offsets

    def locate_span(text: str, value, offsets) -> list[int]:
        occ = find_all_occurrences(text, str(value))
        idx: set[int] = set()
        for cs, ce in occ:
            idx.update(find_span_token_indices(offsets, cs, ce))
        return sorted(idx)

    def concat_kv_per_position(cache) -> np.ndarray:
        parts = []
        for layer in cache.layers:
            k = layer.keys[0].float().cpu().numpy()
            v = layer.values[0].float().cpu().numpy()
            k = k.transpose(1, 0, 2).reshape(k.shape[1], -1)
            v = v.transpose(1, 0, 2).reshape(v.shape[1], -1)
            parts.append(k)
            parts.append(v)
        return np.concatenate(parts, axis=1)

    all_token_norms: list[float] = []
    outside_span_diffs: list[float] = []
    t0 = time.time()
    n_span_missing = 0
    for i, p in enumerate(pairs):
        cache_tau, ids_tau, off_tau = forward_cache(p["tau_text_full"])
        cache_tprime, ids_tprime, off_tprime = forward_cache(p["tau_prime_text_full"])
        span_tau = locate_span(p["tau_text_full"], p["p_original"], off_tau)
        span_tprime = locate_span(p["tau_prime_text_full"], p["p_alternative"], off_tprime)
        if not span_tau or not span_tprime:
            n_span_missing += 1
            continue

        kv_tau = concat_kv_per_position(cache_tau)
        kv_tprime = concat_kv_per_position(cache_tprime)

        norms = np.linalg.norm(kv_tau, axis=1)
        all_token_norms.extend(norms.tolist())

        span_tau_set, span_tprime_set = set(span_tau), set(span_tprime)
        outside_tau = [j for j in range(kv_tau.shape[0]) if j not in span_tau_set]
        outside_tprime = [j for j in range(kv_tprime.shape[0]) if j not in span_tprime_set]
        if not outside_tau or not outside_tprime:
            continue
        pooled_tau = kv_tau[outside_tau].mean(axis=0)
        pooled_tprime = kv_tprime[outside_tprime].mean(axis=0)
        diff = float(np.linalg.norm(pooled_tau - pooled_tprime))
        outside_span_diffs.append(diff)

        print(f"[calib] {i+1}/{len(pairs)} pairs processed ({time.time()-t0:.0f}s)", file=sys.stderr)

    C_kv = float(np.median(all_token_norms))
    bound_2C_kv = 2.0 * C_kv
    median_outside_span_diff = float(np.median(outside_span_diffs))
    ratio_kv = median_outside_span_diff / bound_2C_kv

    num_layers = model.config.num_hidden_layers
    num_kv_heads = model.config.num_key_value_heads
    # NOT hidden_size // num_attention_heads -- see gate3r_stage4_pilot_qwen3_32b.py's
    # same note; Qwen3 has an explicit head_dim independent of that ratio. Derived
    # from the last real cache already computed above (cache_tprime), not guessed.
    head_dim = cache_tprime.layers[0].keys[0].shape[-1]
    real_kv_heads = cache_tprime.layers[0].keys[0].shape[0]
    assert real_kv_heads == num_kv_heads, (
        f"config num_key_value_heads ({num_kv_heads}) != real cache tensor's kv-head axis ({real_kv_heads})"
    )
    print(f"[shape-check] head_dim derived from real cache tensor = {head_dim} "
          f"(config hidden_size//num_attention_heads would have given "
          f"{model.config.hidden_size // model.config.num_attention_heads}, WRONG for this model)",
          file=sys.stderr)
    object_dim = num_layers * 2 * num_kv_heads * head_dim

    out = {
        "check": "gate3r_stage4_kv_calibration_qwen3_32b",
        "model_id": MODEL_ID, "model_revision": MODEL_REVISION,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "object_definition": f"concatenation of every layer's key and value vectors at a token "
                              f"position -- {num_layers} layers x {{K,V}} x {num_kv_heads} kv-heads x "
                              f"{head_dim} head_dim = {object_dim}-dim",
        "num_layers": num_layers, "num_kv_heads": num_kv_heads, "head_dim": head_dim, "object_dim": object_dim,
        "n_pairs_sampled": len(pairs), "n_span_missing": n_span_missing,
        "n_token_positions_for_C": len(all_token_norms),
        "n_pairs_for_ratio": len(outside_span_diffs),
        "C_kv_per_token_median_norm": C_kv,
        "bound_2C_kv": bound_2C_kv,
        "median_outside_span_diff": median_outside_span_diff,
        "ratio_kv_outside_span_to_2C": ratio_kv,
        "comparison_to_pilot_qwen2_5_7b_calibration": {
            "pilot_model": "Qwen2.5-7B-Instruct", "pilot_object_dim": 28672,
            "pilot_C_kv": 1149.2, "pilot_ratio_kv": 0.0023,
            "note": "different object (different layer count / kv-head count / head_dim) -- "
                    "not expected to numerically match, reported side by side for the record.",
        },
    }
    out_path = RESULTS_DIR / "gate3r_stage4_kv_calibration_qwen3_32b.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n[SUMMARY] object_dim={object_dim} C_kv={C_kv:.4f} bound_2C_kv={bound_2C_kv:.4f} "
          f"median_outside_span_diff={median_outside_span_diff:.4f} ratio_kv={ratio_kv:.6f}", file=sys.stderr)
    print(f"[done] wrote {out_path}", file=sys.stderr)

    del model
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    print("[gpu:after_unload]", subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader"],
        text=True).strip(), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
