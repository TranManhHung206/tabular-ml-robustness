"""Nested Gaussian noise generation (IID N(0,1)) with independent per-split streams."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np

from src.data import TrainingBundle

NOISE_MULTIPLIERS: dict[str, float] = {
    "N0": 0.0,
    "N25": 0.25,
    "N50": 0.50,
    "N100": 1.0,
}


@dataclass
class NoisyTrainingData:
    """Train/validation arrays after nested noise injection (never holds test data)."""

    dataset: str
    condition: str
    d0: int
    dn: int
    actual_noise_ratio: float
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    feature_names: tuple[str, ...]
    noise_seed_train: int
    noise_seed_val: int
    noise_fingerprint_train: str
    noise_fingerprint_val: str


def compute_dn(d0: int, condition: str) -> int:
    """Compute synthetic noise column count dn = ceil(ratio * d0) for a condition."""
    if d0 <= 0:
        raise ValueError(f"d0 must be positive, got {d0}.")
    if condition not in NOISE_MULTIPLIERS:
        raise ValueError(f"Unknown noise condition {condition!r}; expected one of {list(NOISE_MULTIPLIERS)}.")
    ratio = NOISE_MULTIPLIERS[condition]
    if ratio == 0.0:
        return 0
    return int(math.ceil(ratio * d0))


def compute_actual_noise_ratio(d0: int, dn: int) -> float:
    """Return actual dn / d0 ratio (may differ slightly from nominal due to ceil)."""
    if d0 <= 0:
        raise ValueError(f"d0 must be positive, got {d0}.")
    return float(dn / d0)


def generate_split_noise_pool(n_rows: int, d0: int, noise_seed: int) -> np.ndarray:
    """Generate full N100 IID N(0,1) noise pool of shape (n_rows, d0) for one split."""
    if n_rows <= 0 or d0 <= 0:
        raise ValueError(f"Expected positive n_rows and d0, got n_rows={n_rows}, d0={d0}.")
    rng = np.random.default_rng(int(noise_seed))
    return rng.normal(loc=0.0, scale=1.0, size=(int(n_rows), int(d0))).astype(np.float64)


def inject_noise_split(
    X_orig: np.ndarray,
    d0: int,
    condition: str,
    noise_seed: int,
    noise_pool: np.ndarray | None = None,
) -> tuple[np.ndarray, int, str]:
    """Append dn prefix columns from a split's N100 noise pool after original features."""
    X_arr = np.asarray(X_orig, dtype=np.float64)
    if X_arr.ndim != 2 or X_arr.shape[1] != d0:
        raise ValueError(f"Expected X_orig shape (n, {d0}), got {X_arr.shape}.")

    dn = compute_dn(d0, condition)
    if dn == 0:
        return X_arr.copy(), 0, "none_N0"

    pool = noise_pool if noise_pool is not None else generate_split_noise_pool(X_arr.shape[0], d0, noise_seed)
    if pool.shape != (X_arr.shape[0], d0):
        raise ValueError(f"Noise pool shape mismatch: expected {(X_arr.shape[0], d0)}, got {pool.shape}.")

    Z = np.ascontiguousarray(pool[:, :dn], dtype=np.float64)
    X_noisy = np.hstack([X_arr, Z])
    fingerprint = hashlib.sha256(Z.tobytes()).hexdigest()[:16]
    return X_noisy, dn, fingerprint


def inject_training_bundle_noise(
    bundle: TrainingBundle,
    condition: str,
    noise_seeds: dict[str, int],
    train_pool: np.ndarray | None = None,
    val_pool: np.ndarray | None = None,
) -> NoisyTrainingData:
    """Inject nested Gaussian noise into train and validation splits only (never test)."""
    if not isinstance(bundle, TrainingBundle):
        raise TypeError("inject_training_bundle_noise accepts TrainingBundle only.")

    seed_train = int(noise_seeds["train"])
    seed_val = int(noise_seeds["val"])

    X_train_noisy, dn_train, fp_train = inject_noise_split(
        bundle.X_train,
        d0=bundle.d0,
        condition=condition,
        noise_seed=seed_train,
        noise_pool=train_pool,
    )
    X_val_noisy, dn_val, fp_val = inject_noise_split(
        bundle.X_val,
        d0=bundle.d0,
        condition=condition,
        noise_seed=seed_val,
        noise_pool=val_pool,
    )
    assert dn_train == dn_val

    noise_names = tuple(f"__noise_{i:03d}" for i in range(dn_train))
    return NoisyTrainingData(
        dataset=bundle.dataset,
        condition=condition,
        d0=bundle.d0,
        dn=dn_train,
        actual_noise_ratio=compute_actual_noise_ratio(bundle.d0, dn_train),
        X_train=X_train_noisy,
        y_train=bundle.y_train.copy(),
        X_val=X_val_noisy,
        y_val=bundle.y_val.copy(),
        feature_names=bundle.feature_names + noise_names,
        noise_seed_train=seed_train,
        noise_seed_val=seed_val,
        noise_fingerprint_train=fp_train,
        noise_fingerprint_val=fp_val,
    )
