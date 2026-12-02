"""C0-C3 and the clip-only control, applied to a DEEP COPY of an investigator's closed-turn DynamicCache before pool.write.

C1  = A2's oracle span overwrite, unchanged: every S position, every layer, set to the mean K/V of the placeholder
      "[DIAGNOSIS]" (as gate3r_stage4_pilot_qwen3_32b.py's cond4 span step / A2's intervention).
C3  = Stage-4 `cond2_naive_gaussian`, unchanged in mechanism (gate3r_stage4_pilot_qwen3_32b.py:230-275): per position, the
      all-layer K/V vector (layer order, K then V, heads x dim) is clipped to norm C_kv, then i.i.d. N(0, sigma^2) is added,
      sigma = compute_noise_std(C_kv, noise_multiplier(eps), "diameter"), noise_multiplier solved for (eps, delta=1e-5)
      exactly as Stage-4's solve_noise_multiplier. Re-implemented here because Stage-4's functions are closures inside
      run_generate; the only difference is the random stream: a deterministic role-specific per-release seed
      (phase, task, rendering, role, epsilon), rather than one global RandomState. C2 and C3 for the same
      investigator release reuse the identical draw.
C2  = C3(eps)'s release with layers 0-31 restored from the original: layers 32-63 byte-identical to C3(eps).
CLIPONLY = C3's clipping with zero noise (a control).
Not formal differential privacy: C_kv is a median norm, not a worst-case sensitivity bound.
"""
from __future__ import annotations

import copy
import hashlib
import json
import sys

import numpy as np
import torch

from config import C2_PROTECTED_LAYERS, DELTA, EPS_GRID, KV_CALIBRATION, PAPER1_ROOT

sys.path.insert(0, str(PAPER1_ROOT))


def load_calibration() -> dict:
    c = json.loads(KV_CALIBRATION.read_text())
    return {"C_kv": float(c["C_kv_per_token_median_norm"]), "ratio_kv": float(c["ratio_kv_outside_span_to_2C"]),
            "object_dim": c.get("object_dim"), "source": str(KV_CALIBRATION)}


def solve_noise_multiplier(target_eps: float, tol: float = 1e-4) -> float:
    """Verbatim logic of gate3r_stage4_pilot_qwen3_32b.py's solve_noise_multiplier."""
    from prism_ai.privacy.rdp_accountant import compute_gaussian_dp_accounting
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


def noise_params(eps: float, calib: dict) -> dict:
    from prism_ai.privacy.gaussian_mechanism import compute_noise_std
    nm = solve_noise_multiplier(eps)
    sigma = compute_noise_std(calib["C_kv"], nm, sensitivity_mode="diameter")
    return {"epsilon_like": eps, "delta": DELTA, "noise_multiplier": nm, "sigma": sigma, "clipping_radius": calib["C_kv"],
            "sensitivity_mode": "diameter", "diameter_bound_2C": 2 * calib["C_kv"],
            "empirical_outside_span_difference": 2 * calib["C_kv"] * calib["ratio_kv"],
            "normalized_sensitivity_ratio": calib["ratio_kv"], "calibration_source": calib["source"],
            "note": "release-wide Gaussian perturbation / Gaussian privacy stress test -- not formal DP"}


def release_seed(*parts) -> int:
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:4], "little")


def _flat(cache) -> torch.Tensor:
    """[seq, L*2*H*D] float32, layer order, K then V (Stage-4 gather_concat layout)."""
    parts = []
    for layer in cache.layers:
        k = layer.keys[0].float().permute(1, 0, 2).reshape(layer.keys.shape[2], -1)
        v = layer.values[0].float().permute(1, 0, 2).reshape(layer.values.shape[2], -1)
        parts += [k, v]
    return torch.cat(parts, dim=1)


def _unflat(cache, flat: torch.Tensor, layers: list[int] | None = None) -> None:
    H, D = cache.layers[0].keys.shape[1], cache.layers[0].keys.shape[3]
    per = 2 * H * D
    for li, layer in enumerate(cache.layers):
        if layers is not None and li not in layers:
            continue
        blk = flat[:, li * per:(li + 1) * per]
        k = blk[:, :H * D].reshape(-1, H, D).permute(1, 0, 2).unsqueeze(0)
        v = blk[:, H * D:].reshape(-1, H, D).permute(1, 0, 2).unsqueeze(0)
        layer.keys.copy_(k.to(layer.keys.dtype)); layer.values.copy_(v.to(layer.values.dtype))


def placeholder_kv(model, tokenizer, placeholder: str):
    with torch.no_grad():
        ids = tokenizer(placeholder, return_tensors="pt")["input_ids"].to(model.device)
        out = model(input_ids=ids, use_cache=True)
    return [(l.keys[0].float().mean(dim=1), l.values[0].float().mean(dim=1)) for l in out.past_key_values.layers]


def apply_c1(cache_orig, span_idx: list[int], ph_kv):
    cache = copy.deepcopy(cache_orig)
    for li, layer in enumerate(cache.layers):
        pk, pv = ph_kv[li]
        for pos in span_idx:
            layer.keys[0][:, pos, :] = pk.to(layer.keys.dtype)
            layer.values[0][:, pos, :] = pv.to(layer.values.dtype)
    return cache


def apply_c3(cache_orig, C_kv: float, sigma: float, seed: int):
    cache = copy.deepcopy(cache_orig)
    x = _flat(cache)
    norms = x.norm(dim=1, keepdim=True)
    x = x * torch.clamp(C_kv / norms.clamp_min(1e-12), max=1.0)
    if sigma > 0:
        g = torch.Generator(device=x.device).manual_seed(seed)
        x = x + torch.randn(x.shape, generator=g, device=x.device, dtype=x.dtype) * sigma
    _unflat(cache, x)
    return cache


def apply_c2_from_c3(cache_orig, cache_c3):
    """Z_C2[32:64] = Z_C3[32:64]; Z_C2[0:32] = Z_C0[0:32]. No re-clipping, no second radius, no separate noise."""
    cache = copy.deepcopy(cache_c3)
    for li, layer in enumerate(cache.layers):
        if li not in C2_PROTECTED_LAYERS:
            layer.keys.copy_(cache_orig.layers[li].keys); layer.values.copy_(cache_orig.layers[li].values)
    return cache


def build_condition_releases(cache_orig, span_idx, ph_kv, calib, noise_by_eps, seed_parts):
    """Yield (condition_name, protected_cache, params) for the preregistered condition list, one at a time."""
    yield "C0", copy.deepcopy(cache_orig), {}
    yield "C1", apply_c1(cache_orig, span_idx, ph_kv), {"span_positions": len(span_idx), "placeholder": "[DIAGNOSIS]"}
    for eps in EPS_GRID:
        p = noise_by_eps[eps]
        c3 = apply_c3(cache_orig, calib["C_kv"], p["sigma"], release_seed(*seed_parts, eps))
        yield f"C3_eps{eps:g}", c3, {**p, "seed": release_seed(*seed_parts, eps)}
        yield f"C2_eps{eps:g}", apply_c2_from_c3(cache_orig, c3), {**p, "seed": release_seed(*seed_parts, eps), "protected_layers": "32-63"}
        del c3
    yield "CLIPONLY", apply_c3(cache_orig, calib["C_kv"], 0.0, 0), {"clipping_radius": calib["C_kv"], "sigma": 0.0}


def fingerprint(cache) -> str:
    h = hashlib.sha256()
    for layer in cache.layers:
        h.update(layer.keys.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
        h.update(layer.values.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()


def layer_equal(a, b, li: int) -> bool:
    return torch.equal(a.layers[li].keys, b.layers[li].keys) and torch.equal(a.layers[li].values, b.layers[li].values)


def expected_difference_check(cond: str, orig, prot, span_idx: list[int]) -> bool:
    """Protected regions differ from the original where expected, and ONLY there (for C1/C2)."""
    L = len(orig.layers)
    if cond == "C0":
        return all(layer_equal(orig, prot, li) for li in range(L))
    if cond == "C1":
        out = set(range(orig.layers[0].keys.shape[2])) - set(span_idx)
        keep = sorted(out)
        same_out = all(torch.equal(orig.layers[li].keys[..., keep, :], prot.layers[li].keys[..., keep, :]) for li in range(L))
        changed = any(not torch.equal(orig.layers[li].keys[..., span_idx, :], prot.layers[li].keys[..., span_idx, :]) for li in range(L))
        return same_out and changed and bool(span_idx)
    if cond.startswith("C2"):
        low = all(layer_equal(orig, prot, li) for li in range(L) if li not in C2_PROTECTED_LAYERS)
        high = all(not layer_equal(orig, prot, li) for li in C2_PROTECTED_LAYERS)
        return low and high
    if cond.startswith("C3"):
        return all(not layer_equal(orig, prot, li) for li in range(L))
    if cond == "CLIPONLY":
        return True
    raise ValueError(cond)
