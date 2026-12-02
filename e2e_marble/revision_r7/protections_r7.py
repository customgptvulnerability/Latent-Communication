"""SMALLNOISE releases built from the frozen historical protections.py primitives (_flat, _unflat, release_seed, apply_c3),
which are imported, never modified.

For one investigator cache, the clipped float32 object x is computed ONCE, and each replicate's standard-normal draw n_r is
computed ONCE; every nonzero setting of replicate r is then  _unflat(x + n_r * sigma)  -- exactly apply_c3's expression
(x + randn * sigma), so the release for (sigma, seed) is byte-identical to protections.apply_c3(cache, C_KV, sigma, seed).
rho = 0 is protections.apply_c3(cache, C_KV, 0.0, 0) (CLIPONLY). Diagnostics are computed on the flat tensors; the bf16
cast in _unflat is elementwise, so cast(flat) and the released cache hold the same values.
"""
from __future__ import annotations

import copy

import numpy as np
import torch

import config_r7 as R
import protections as P


def base_seed(phase: str, task_id: str, rendering: int, role_k1: int, replicate: int) -> int:
    if replicate == 0:
        return P.release_seed(phase, task_id, rendering, role_k1, R.ENDPOINT_EPS)        # historical C3_eps8192 seed
    return P.release_seed(R.R7_SEED_TAG, phase, task_id, rendering, role_k1, "rep", replicate)


def clip_flat(cache, C_kv: float) -> tuple[torch.Tensor, torch.Tensor]:
    """apply_c3's pre-noise operation (same ops, same order). Returns (x_clipped float32 [seq, d], pre-clip norms [seq])."""
    x = P._flat(cache)                                   # read-only (.float() copies); apply_c3 flattens a deep copy
    norms = x.norm(dim=1, keepdim=True)
    x = x * torch.clamp(C_kv / norms.clamp_min(1e-12), max=1.0)
    return x, norms[:, 0]


def base_draw(x: torch.Tensor, seed: int) -> torch.Tensor:
    """apply_c3's Gaussian draw (same generator, device, shape, dtype)."""
    g = torch.Generator(device=x.device).manual_seed(seed)
    return torch.randn(x.shape, generator=g, device=x.device, dtype=x.dtype)


def to_cache(cache_template, flat: torch.Tensor):
    out = copy.deepcopy(cache_template)
    P._unflat(out, flat)
    return out


def _q(v: torch.Tensor) -> dict:
    v = v.double().cpu().numpy()
    return {"min": float(v.min()), "q05": float(np.quantile(v, 0.05)), "median": float(np.median(v)), "mean": float(v.mean()),
            "q95": float(np.quantile(v, 0.95)), "max": float(v.max())}


def base_diagnostics(pre_norms: torch.Tensor, x: torch.Tensor, C_kv: float) -> dict:
    """Per investigator release, independent of the noise: pre-clip norms, clipping frequency, and the BASELINE casting
    error of the clipped object itself, e_t = ||bf16(x_t) - x_t|| (float32 subtraction and norm). The baseline casting
    error is reported here only; it is never mixed into the noise diagnostics."""
    xb = x.to(torch.bfloat16).float()
    cast_err = (xb - x).norm(dim=1)                                    # float32
    return {"n_positions": int(pre_norms.numel()), "pre_clip_norm": _q(pre_norms),
            "pre_clip_norm_over_C_KV": _q(pre_norms / C_kv),
            "n_clipped": int((pre_norms > C_kv).sum()), "frac_clipped": float((pre_norms > C_kv).float().mean()),
            "cliponly_post_cast_norm_over_C_KV": _q(xb.norm(dim=1) / C_kv),
            "baseline_cast_error_norm_over_C_KV": _q(cast_err / C_kv),
            "baseline_cast_error_rms_over_C_KV": float(np.sqrt(np.mean(cast_err.double().cpu().numpy() ** 2)) / C_kv),
            "baseline_cast_abs_change_max": float((xb - x).abs().max())}


def zero_noise_diagnostics() -> dict:
    """rho = 0 (CLIPONLY): the release IS bf16(clipped); delta_release = 0 by definition; every ratio whose denominator is the
    noise energy is undefined and is reported as None with an explicit reason (never 0, never 1)."""
    z = {"min": 0.0, "q05": 0.0, "median": 0.0, "mean": 0.0, "q95": 0.0, "max": 0.0}
    return {"sigma": 0.0, "zero_noise": True, "noise_norm_fp32_over_C_KV": z, "realised_rho_fp32": 0.0,
            "release_perturbation_norm_over_C_KV": z, "realised_rho_release": 0.0,
            "cast_energy_ratio": None, "ratio_undefined_reason": "zero noise energy (sigma = 0)",
            "frac_coords_differ_from_cliponly": 0.0, "frac_positions_any_coord_differs": 0.0, "nonfinite_coords": 0}


def noise_diagnostics(x: torch.Tensor, xb_clip: torch.Tensor, n: torch.Tensor, sigma: float, C_kv: float) -> tuple[torch.Tensor, dict]:
    """Returns (released flat float32 tensor y = x + n*sigma, diagnostics). xb_clip = bf16(x), the CLIPONLY values.

    delta_release = bf16(x + n*sigma) - bf16(x): both operands upcast to float32, subtracted in float32; per-position norms
    ||delta_t|| and ||n_t*sigma|| in float32. Only the cross-position aggregation (sum of <= seq per-position squared norms)
    is accumulated in float64. The baseline casting error bf16(x) - x is NOT part of delta_release (see base_diagnostics)."""
    noise = n * sigma
    y = x + noise                                                      # == apply_c3's x + randn * sigma
    yb = y.to(torch.bfloat16)
    nn_ = noise.norm(dim=1)                                            # float32, per position
    delta = yb.float() - xb_clip.float()                               # float32 subtraction
    dn = delta.norm(dim=1)                                             # float32, per position
    e_noise = float((nn_.double() ** 2).sum()); e_rel = float((dn.double() ** 2).sum())
    T = nn_.numel()
    zero = e_noise == 0.0
    d = {"sigma": sigma, "zero_noise": zero,
         "noise_norm_fp32_over_C_KV": _q(nn_ / C_kv),
         "realised_rho_fp32": float(np.sqrt(e_noise / T) / C_kv),
         "release_perturbation_norm_over_C_KV": _q(dn / C_kv),
         "realised_rho_release": float(np.sqrt(e_rel / T) / C_kv),
         "cast_energy_ratio": None if zero else e_rel / e_noise,      # ~1 survives; <1 partly lost; >1 rounding-inflated
         "ratio_undefined_reason": "zero noise energy (float32 n*sigma underflowed to 0)" if zero else None,
         "frac_coords_differ_from_cliponly": float((yb != xb_clip).float().mean()),
         "frac_positions_any_coord_differs": float((yb != xb_clip).any(dim=1).float().mean()),
         "released_norm_over_C_KV": _q(yb.float().norm(dim=1) / C_kv),
         "nonfinite_coords": int((~torch.isfinite(yb)).sum())}
    return y, d


def role_base_diagnostics(cache, C_kv: float) -> dict:
    """Noise-independent diagnostics of one investigator release (computed once per task x rendering x role)."""
    x, pre = clip_flat(cache, C_kv)
    return base_diagnostics(pre, x, C_kv)


def build_release(cache, C_kv: float, setting: dict, seed: int | None, want_diag: bool = True):
    """One SMALLNOISE release and its noise diagnostics. Setting-major use (all 5 roles of one setting x replicate are built
    together for the decision agent); the clip and the base draw are recomputed deterministically per call, so the same
    (role, replicate) base draw is shared by every sigma. rho = 0: protections.apply_c3(cache, C_kv, 0.0, 0) itself."""
    if setting["kind"] == "cliponly":
        return P.apply_c3(cache, C_kv, 0.0, 0), (zero_noise_diagnostics() if want_diag else None)
    assert setting["sigma"] > 0 and seed is not None
    x, _ = clip_flat(cache, C_kv)
    n = base_draw(x, seed)
    if want_diag:
        y, d = noise_diagnostics(x, x.to(torch.bfloat16), n, setting["sigma"], C_kv)
    else:
        y, d = x + n * setting["sigma"], None
    del x, n
    rel = to_cache(cache, y)
    del y
    return rel, d
