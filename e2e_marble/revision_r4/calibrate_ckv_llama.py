#!/usr/bin/env python3
"""Llama-3.3-70B C_KV calibration: the historical C3 calibration SOURCE and RULE with only the model swapped.

Mirrors experiments/gate3r_stage4_kv_calibration_qwen3_32b.py line for line (pair sampling with random.Random(42): 20
healthcare_lenmatched then 20 legal_lenmatched; text + domain suffix; tokenizer(text, truncation=True, max_length=4096)
with default special tokens; one forward pass; per-position [K|V] concat over all layers; C_kv = median token norm over
tau positions; ratio = median outside-span pooled difference / 2C, recorded only). No MARBLE data is used.
Fidelity check: the identical pair set must give the historical 4,463 positions under Qwen's tokenizer.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import config_r4 as R  # noqa: E402

C = R.C
EXP = C.PAPER2_ROOT / "experiments"
sys.path.insert(0, str(C.PAPER1_ROOT)); sys.path.insert(0, str(EXP))


def calibration_pairs() -> tuple[list[dict], str]:
    from gate3r_design_c_generate import load_pairs_for_domain, DOMAIN_CONFIG
    rng = random.Random(42)
    pairs = []
    for domain in ["healthcare_lenmatched", "legal_lenmatched"]:
        all_pairs = load_pairs_for_domain(domain)
        sample = rng.sample(all_pairs, min(20, len(all_pairs)))
        suffix = DOMAIN_CONFIG[domain]["suffix"]
        for p in sample:
            p["domain"] = domain
            p["tau_text_full"] = p["tau_text"] + suffix
            p["tau_prime_text_full"] = p["tau_prime_text"] + suffix
        pairs.extend(sample)
    digest = hashlib.sha256(json.dumps([[p["domain"], p["tau_text_full"], p["tau_prime_text_full"], str(p["p_original"]),
                                         str(p["p_alternative"])] for p in pairs]).encode()).hexdigest()
    return pairs, digest


def main() -> int:
    out_path = R.LLAMA_OUT / "calibration" / "R4_LLAMA_CKV_CALIBRATION.json"
    assert not out_path.exists(), "calibration exists; recalibration is not permitted"
    os.environ["HF_HOME"] = C.HF_HOME
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from gate0_signal_check import find_all_occurrences, find_span_token_indices
    import protections as P
    from prism_ai.privacy.gaussian_mechanism import compute_noise_std

    pairs, digest = calibration_pairs()
    assert len(pairs) == 40 and digest == R.CALIB_PAIRSET_SHA256, f"calibration pair set differs: {digest}"
    qtok = AutoTokenizer.from_pretrained(C.MODEL_ID, revision=C.MODEL_REVISION)
    n_qwen = sum(len(qtok(p["tau_text_full"], truncation=True, max_length=4096)["input_ids"]) for p in pairs)
    assert n_qwen == R.QWEN_HISTORICAL_N_POSITIONS, f"pair set does not reproduce the historical 4463 Qwen positions: {n_qwen}"

    tok = AutoTokenizer.from_pretrained(R.MODEL_ID, revision=R.MODEL_REVISION)
    model = AutoModelForCausalLM.from_pretrained(R.MODEL_ID, revision=R.MODEL_REVISION, dtype=torch.bfloat16,
                                                 device_map="auto", max_memory=R.MAX_MEMORY).eval()
    assert model.config.num_hidden_layers == R.N_LAYERS and model.config.num_key_value_heads == R.N_KV_HEADS

    def forward_cache(text):
        enc = tok(text, return_tensors="pt", return_offsets_mapping=True, truncation=True, max_length=4096)
        offsets = enc.pop("offset_mapping")[0].tolist()
        with torch.no_grad():
            out = model(input_ids=enc["input_ids"].to(model.device), use_cache=True)
        return out.past_key_values, offsets

    def locate_span(text, value, offsets):
        idx = set()
        for cs, ce in find_all_occurrences(text, str(value)):
            idx.update(find_span_token_indices(offsets, cs, ce))
        return sorted(idx)

    def concat_kv_per_position(cache) -> np.ndarray:                 # verbatim historical layout
        parts = []
        for layer in cache.layers:
            k = layer.keys[0].float().cpu().numpy(); v = layer.values[0].float().cpu().numpy()
            parts.append(k.transpose(1, 0, 2).reshape(k.shape[1], -1)); parts.append(v.transpose(1, 0, 2).reshape(v.shape[1], -1))
        return np.concatenate(parts, axis=1)

    norms_all, diffs, n_missing, devices = [], [], 0, set()
    for i, p in enumerate(pairs):
        c_t, off_t = forward_cache(p["tau_text_full"]); c_p, off_p = forward_cache(p["tau_prime_text_full"])
        devices |= {str(l.keys.device) for l in c_t.layers}
        s_t = locate_span(p["tau_text_full"], p["p_original"], off_t); s_p = locate_span(p["tau_prime_text_full"], p["p_alternative"], off_p)
        if not s_t or not s_p:
            n_missing += 1; continue
        kv_t, kv_p = concat_kv_per_position(c_t), concat_kv_per_position(c_p)
        assert kv_t.shape[1] == R.OBJECT_DIM
        norms_all.extend(np.linalg.norm(kv_t, axis=1).tolist())
        ot = [j for j in range(kv_t.shape[0]) if j not in set(s_t)]; op = [j for j in range(kv_p.shape[0]) if j not in set(s_p)]
        if ot and op:
            diffs.append(float(np.linalg.norm(kv_t[ot].mean(0) - kv_p[op].mean(0))))
        print(f"[calib] {i + 1}/40", file=sys.stderr, flush=True)
    C_kv = float(np.median(norms_all)); ratio = float(np.median(diffs)) / (2 * C_kv)
    sig = {}
    for e in R.EPS_GRID:
        nm = P.solve_noise_multiplier(e)
        sig[f"{e:g}"] = {"epsilon_like": e, "noise_multiplier": nm, "sigma": compute_noise_std(C_kv, nm, sensitivity_mode="diameter"),
                         "sigma_over_per_coord_rms_of_C": compute_noise_std(C_kv, nm, sensitivity_mode="diameter") / (C_kv / R.OBJECT_DIM ** 0.5)}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "model_id": R.MODEL_ID, "model_revision": R.MODEL_REVISION, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "procedure": R.CALIBRATION, "pair_set_sha256": digest, "n_pairs": len(pairs), "n_span_missing": n_missing,
        "qwen_tokenizer_positions_check": n_qwen, "object_dim": R.OBJECT_DIM, "cache_devices": sorted(devices),
        "n_token_positions_for_C": len(norms_all), "n_pairs_for_ratio": len(diffs),
        "C_kv_per_token_median_norm": C_kv, "bound_2C_kv": 2 * C_kv, "median_outside_span_diff": float(np.median(diffs)),
        "ratio_kv_outside_span_to_2C": ratio, "delta": R.DELTA, "sigma_by_eps": sig,
        "qwen_reference": {"C_kv": 767.2639770507812, "object_dim": 131072,
                           "note": "different object; not expected to match; reported side by side only"}}, indent=1))
    print("C_kv", C_kv, "ratio", ratio, file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
