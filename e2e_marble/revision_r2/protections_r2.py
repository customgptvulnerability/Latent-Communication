"""STRUCTGAUSS: layer-sensitivity-weighted structured Gaussian perturbation (NOT formal DP).

Built from the frozen historical protections.py primitives (_flat, _unflat, release_seed, fingerprint) without modifying
them. One call computes, from ONE clipped object and ONE standard-normal draw:
    C3     = x_clip + n * sigma                (byte-identical to protections.apply_c3)
    STRUCT = x_clip + (n * sigma) * w_vec      (w_vec = w_l repeated over the 2048 coordinates of layer block l)
so the matched comparison differs only in how Gaussian energy is allocated across layers.
With w_vec == 1 the STRUCT expression is bit-identical to C3, because (n*sigma)*1.0 == n*sigma exactly in IEEE float.
"""
from __future__ import annotations

import copy
import hashlib

import numpy as np
import torch

import protections as P


def weight_vector(weights: list[float], n_layers: int, block_dim: int, device, dtype=torch.float32) -> torch.Tensor:
    w = torch.tensor(weights, dtype=torch.float64)
    assert w.numel() == n_layers and torch.isfinite(w).all() and (w > 0).all(), "invalid layer weights"
    return w.to(dtype).repeat_interleave(block_dim).to(device)


def tensor_sha256(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def clip_global(cache, C_kv: float) -> torch.Tensor:
    """Exactly apply_c3's pre-noise operation (same ops, same order)."""
    x = P._flat(cache)
    norms = x.norm(dim=1, keepdim=True)
    return x * torch.clamp(C_kv / norms.clamp_min(1e-12), max=1.0)


def base_draw(x: torch.Tensor, seed: int) -> torch.Tensor:
    """Exactly apply_c3's Gaussian draw (same generator, device, shape, dtype)."""
    g = torch.Generator(device=x.device).manual_seed(seed)
    return torch.randn(x.shape, generator=g, device=x.device, dtype=x.dtype)


def matched_c3_and_struct(cache_orig, C_kv: float, sigma: float, seed: int, w_vec: torch.Tensor, want_hashes: bool = True,
                          hasher=None):
    """Returns (c3_cache, struct_cache, info). Neither input cache is modified. With `hasher` (AsyncHasher), info holds
    futures instead of digests."""
    assert sigma > 0
    x = clip_global(copy.deepcopy(cache_orig), C_kv)
    n = base_draw(x, seed)
    noise = n * sigma
    info = {}
    if want_hashes:
        hf = hasher.tensor if hasher is not None else tensor_sha256
        info["pre_noise_clipped_sha256"] = hf(x)
        info["base_noise_draw_sha256"] = hf(n)
    del n
    c3 = copy.deepcopy(cache_orig); P._unflat(c3, x + noise)
    st = copy.deepcopy(cache_orig); P._unflat(st, x + noise * w_vec)
    del x, noise
    return c3, st, info


def apply_structgauss(cache_orig, C_kv: float, sigma: float, seed: int, w_vec: torch.Tensor):
    """STRUCTGAUSS alone (same computation path as matched_c3_and_struct)."""
    x = clip_global(copy.deepcopy(cache_orig), C_kv)
    n = base_draw(x, seed)
    st = copy.deepcopy(cache_orig); P._unflat(st, x + (n * sigma) * w_vec)
    return st


def energy_check(weights: list[float], dims: list[int]) -> dict:
    w = np.asarray(weights, dtype=np.float64); d = np.asarray(dims, dtype=np.float64)
    lhs = float((d * w ** 2).sum()); rhs = float(d.sum())
    return {"sum_d_w2": lhs, "sum_d": rhs, "relative_error": abs(lhs - rhs) / rhs}


def energy_normalise(a: list[float], dims: list[int]) -> list[float]:
    a = np.asarray(a, dtype=np.float64); d = np.asarray(dims, dtype=np.float64)
    assert np.isfinite(a).all() and (a > 0).all(), "STOP: invalid raw layer weights"
    return (a / np.sqrt((d * a ** 2).sum() / d.sum())).tolist()


class AsyncHasher:
    """Engineering only: SHA-256 digests computed on CPU worker threads (hashlib releases the GIL), so GPU work proceeds.
    fingerprint() reproduces protections.fingerprint byte-for-byte (same byte stream, same order); tensor() reproduces
    tensor_sha256. Device->host copies are synchronous, so the GPU tensors may be freed immediately after submission."""

    def __init__(self, workers: int = 16):
        from concurrent.futures import ThreadPoolExecutor
        self.pool = ThreadPoolExecutor(max_workers=workers)

    @staticmethod
    def _digest(chunks) -> str:
        h = hashlib.sha256()
        for c in chunks:
            h.update(memoryview(c).cast("B"))
        return h.hexdigest()

    def fingerprint(self, cache):
        chunks = []
        for layer in cache.layers:
            chunks.append(layer.keys.detach().contiguous().view(torch.uint8).cpu().numpy())
            chunks.append(layer.values.detach().contiguous().view(torch.uint8).cpu().numpy())
        return self.pool.submit(self._digest, chunks)

    def tensor(self, t: torch.Tensor):
        return self.pool.submit(self._digest, [t.detach().contiguous().cpu().numpy()])
