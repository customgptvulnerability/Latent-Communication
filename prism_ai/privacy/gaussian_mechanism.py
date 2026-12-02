"""
PRISM-AI Gaussian Mechanism.

This module applies calibrated Gaussian noise to clipped vector representations.

It supports two sensitivity modes:

1. radius:
   sensitivity_bound = C

2. diameter:
   sensitivity_bound = 2C

For PRISM-AI trajectory-level substitution adjacency, diameter mode is the
recommended default because tau and tau_prime are both clipped into an L2 ball
of radius C, so their maximum possible distance is 2C.

Core formula:

    z_noisy = z_clipped + Normal(0, noise_std^2 I)

where:

    noise_std = noise_multiplier * sensitivity_bound
"""

from __future__ import annotations

from typing import Any

import numpy as np


VALID_SENSITIVITY_MODES = {"radius", "diameter"}


def _require_positive_finite(value: float, name: str) -> float:
    """Validate that a scalar is positive and finite."""
    try:
        value = float(value)
    except Exception as exc:
        raise TypeError(f"{name} must be a numeric scalar, got {type(value)!r}") from exc

    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}")

    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")

    return value


def _validate_sensitivity_mode(sensitivity_mode: str) -> str:
    """Validate sensitivity mode."""
    if not isinstance(sensitivity_mode, str):
        raise TypeError(
            f"sensitivity_mode must be a string in {VALID_SENSITIVITY_MODES}, "
            f"got {type(sensitivity_mode)!r}"
        )

    sensitivity_mode = sensitivity_mode.strip().lower()

    if sensitivity_mode not in VALID_SENSITIVITY_MODES:
        raise ValueError(
            f"Invalid sensitivity_mode={sensitivity_mode!r}. "
            f"Expected one of {sorted(VALID_SENSITIVITY_MODES)}."
        )

    return sensitivity_mode


def _validate_vector_matrix(vectors: np.ndarray, name: str = "vectors") -> np.ndarray:
    """Validate a 2D numeric vector matrix."""
    if not isinstance(vectors, np.ndarray):
        raise TypeError(f"{name} must be a NumPy array, got {type(vectors)!r}")

    if vectors.ndim != 2:
        raise ValueError(f"{name} must be a 2D matrix, got shape {vectors.shape}")

    if not np.issubdtype(vectors.dtype, np.number):
        raise TypeError(f"{name} must be numeric, got dtype {vectors.dtype}")

    if np.isnan(vectors).any():
        raise ValueError(f"{name} contains NaN values")

    if np.isinf(vectors).any():
        raise ValueError(f"{name} contains Inf values")

    return vectors


def compute_sensitivity_bound(
    clipping_threshold: float,
    sensitivity_mode: str = "diameter",
) -> float:
    """
    Compute the sensitivity bound used by the Gaussian mechanism.

    Parameters
    ----------
    clipping_threshold:
        L2 clipping threshold C.

    sensitivity_mode:
        "radius"   -> sensitivity_bound = C
        "diameter" -> sensitivity_bound = 2C

    Returns
    -------
    float
        Sensitivity bound.
    """
    clipping_threshold = _require_positive_finite(
        clipping_threshold,
        "clipping_threshold",
    )
    sensitivity_mode = _validate_sensitivity_mode(sensitivity_mode)

    if sensitivity_mode == "radius":
        return clipping_threshold

    if sensitivity_mode == "diameter":
        return 2.0 * clipping_threshold

    raise AssertionError("Unreachable sensitivity_mode branch")


def compute_noise_std(
    clipping_threshold: float,
    noise_multiplier: float,
    sensitivity_mode: str = "diameter",
) -> float:
    """
    Compute Gaussian noise standard deviation.

    Formula:

        noise_std = noise_multiplier * sensitivity_bound

    where:

        sensitivity_bound = C   for radius mode
        sensitivity_bound = 2C  for diameter mode
    """
    noise_multiplier = _require_positive_finite(
        noise_multiplier,
        "noise_multiplier",
    )
    sensitivity_bound = compute_sensitivity_bound(
        clipping_threshold=clipping_threshold,
        sensitivity_mode=sensitivity_mode,
    )

    return float(noise_multiplier * sensitivity_bound)


def gaussian_noise_matrix(
    shape: tuple[int, int],
    noise_std: float,
    seed: int | None = None,
    dtype: np.dtype = np.float32,
) -> np.ndarray:
    """
    Generate a Gaussian noise matrix.

    Parameters
    ----------
    shape:
        Matrix shape, usually clipped_vectors.shape.

    noise_std:
        Gaussian standard deviation.

    seed:
        Optional deterministic seed.

    dtype:
        Output dtype. Default is float32.

    Returns
    -------
    np.ndarray
        Noise matrix with shape `shape`.
    """
    if not isinstance(shape, tuple) or len(shape) != 2:
        raise TypeError(f"shape must be a tuple of length 2, got {shape!r}")

    n_rows, n_cols = shape

    if not isinstance(n_rows, int) or not isinstance(n_cols, int):
        raise TypeError(f"shape values must be integers, got {shape!r}")

    if n_rows < 0 or n_cols <= 0:
        raise ValueError(f"Invalid shape {shape!r}. Expected rows >= 0 and cols > 0.")

    noise_std = _require_positive_finite(noise_std, "noise_std")

    dtype = np.dtype(dtype)
    if not np.issubdtype(dtype, np.floating):
        raise TypeError(f"dtype must be a floating dtype, got {dtype}")

    rng = np.random.default_rng(seed)
    noise = rng.normal(
        loc=0.0,
        scale=noise_std,
        size=shape,
    )

    noise = noise.astype(dtype, copy=False)

    if np.isnan(noise).any():
        raise ValueError("Generated Gaussian noise contains NaN values")

    if np.isinf(noise).any():
        raise ValueError("Generated Gaussian noise contains Inf values")

    return noise


def _summarize_noise(noise: np.ndarray) -> dict[str, float]:
    """Compute scalar summary statistics for a noise matrix."""
    if noise.size == 0:
        return {
            "noise_mean": 0.0,
            "noise_std_empirical": 0.0,
            "noise_l2_norm_mean": 0.0,
            "noise_l2_norm_median": 0.0,
            "noise_l2_norm_max": 0.0,
        }

    noise_64 = noise.astype(np.float64, copy=False)
    noise_l2_norms = np.linalg.norm(noise_64, axis=1)

    return {
        "noise_mean": float(np.mean(noise_64)),
        "noise_std_empirical": float(np.std(noise_64)),
        "noise_l2_norm_mean": float(np.mean(noise_l2_norms)),
        "noise_l2_norm_median": float(np.median(noise_l2_norms)),
        "noise_l2_norm_max": float(np.max(noise_l2_norms)),
    }


def apply_gaussian_mechanism(
    clipped_vectors: np.ndarray,
    clipping_threshold: float,
    noise_multiplier: float,
    sensitivity_mode: str = "diameter",
    seed: int | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Apply the Gaussian mechanism to clipped vectors.

    Parameters
    ----------
    clipped_vectors:
        2D matrix of clipped vectors, shape [n_vectors, vector_dim].

    clipping_threshold:
        L2 clipping threshold C used in the previous clipping stage.

    noise_multiplier:
        Noise multiplier sigma.

    sensitivity_mode:
        "radius" or "diameter". Default is "diameter".

    seed:
        Optional random seed for reproducible noise.

    Returns
    -------
    tuple[np.ndarray, dict]
        noisy_vectors, mechanism_metadata
    """
    clipped_vectors = _validate_vector_matrix(
        clipped_vectors,
        name="clipped_vectors",
    )

    clipping_threshold = _require_positive_finite(
        clipping_threshold,
        "clipping_threshold",
    )
    noise_multiplier = _require_positive_finite(
        noise_multiplier,
        "noise_multiplier",
    )
    sensitivity_mode = _validate_sensitivity_mode(sensitivity_mode)

    sensitivity_bound = compute_sensitivity_bound(
        clipping_threshold=clipping_threshold,
        sensitivity_mode=sensitivity_mode,
    )

    noise_std = compute_noise_std(
        clipping_threshold=clipping_threshold,
        noise_multiplier=noise_multiplier,
        sensitivity_mode=sensitivity_mode,
    )

    noise = gaussian_noise_matrix(
        shape=clipped_vectors.shape,
        noise_std=noise_std,
        seed=seed,
        dtype=np.float32,
    )

    # Do not mutate the input array.
    clipped_float32 = clipped_vectors.astype(np.float32, copy=True)
    noisy_vectors = clipped_float32 + noise
    noisy_vectors = noisy_vectors.astype(np.float32, copy=False)

    if noisy_vectors.shape != clipped_vectors.shape:
        raise RuntimeError(
            "Noisy vector shape mismatch: "
            f"expected {clipped_vectors.shape}, got {noisy_vectors.shape}"
        )

    if np.isnan(noisy_vectors).any():
        raise ValueError("Noisy vectors contain NaN values")

    if np.isinf(noisy_vectors).any():
        raise ValueError("Noisy vectors contain Inf values")

    noise_summary = _summarize_noise(noise)

    metadata: dict[str, Any] = {
        "clipping_threshold": float(clipping_threshold),
        "noise_multiplier": float(noise_multiplier),
        "sensitivity_mode": sensitivity_mode,
        "sensitivity_bound": float(sensitivity_bound),
        "noise_std": float(noise_std),
        "vector_count": int(clipped_vectors.shape[0]),
        "vector_dim": int(clipped_vectors.shape[1]),
        "seed": seed,
        **noise_summary,
    }

    return noisy_vectors, metadata


def compute_noise_vectors(
    clipped_vectors: np.ndarray,
    noisy_vectors: np.ndarray,
) -> np.ndarray:
    """
    Reconstruct noise vectors as:

        noise = noisy_vectors - clipped_vectors

    This is useful for validation and reporting.
    """
    clipped_vectors = _validate_vector_matrix(
        clipped_vectors,
        name="clipped_vectors",
    )
    noisy_vectors = _validate_vector_matrix(
        noisy_vectors,
        name="noisy_vectors",
    )

    if clipped_vectors.shape != noisy_vectors.shape:
        raise ValueError(
            "Shape mismatch between clipped_vectors and noisy_vectors: "
            f"{clipped_vectors.shape} vs {noisy_vectors.shape}"
        )

    noise = noisy_vectors.astype(np.float32) - clipped_vectors.astype(np.float32)

    if np.isnan(noise).any():
        raise ValueError("Computed noise vectors contain NaN values")

    if np.isinf(noise).any():
        raise ValueError("Computed noise vectors contain Inf values")

    return noise.astype(np.float32, copy=False)


def l2_norms(vectors: np.ndarray) -> np.ndarray:
    """
    Compute row-wise L2 norms for a vector matrix.
    """
    vectors = _validate_vector_matrix(vectors, name="vectors")
    norms = np.linalg.norm(vectors.astype(np.float64, copy=False), axis=1)
    return norms.astype(np.float64, copy=False)