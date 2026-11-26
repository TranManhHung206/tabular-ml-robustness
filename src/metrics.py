"""Predictive metrics and post-selection diagnostic computations (P7)."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def compute_predictive_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    labels: Sequence[int] = (0, 1),
    zero_division: float = 0.0,
) -> dict[str, float | None]:
    """Compute Accuracy, Macro-F1, and optional ROC-AUC from binary class-1 probabilities."""
    y_t = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_prob, dtype=np.float64)
    if y_t.shape != p.shape or y_t.ndim != 1:
        raise ValueError(f"Shape mismatch: y_true={y_t.shape}, y_prob={p.shape}.")
    if not np.isfinite(p).all() or (p < 0.0).any() or (p > 1.0).any():
        raise ValueError("Probabilities must be finite and within [0, 1].")

    y_pred = (p >= float(threshold)).astype(np.int64)
    acc = float(accuracy_score(y_t, y_pred))
    macro_f1 = float(
        f1_score(y_t, y_pred, labels=list(labels), average="macro", zero_division=float(zero_division))
    )
    roc_auc: float | None = None
    if len(np.unique(y_t)) == 2:
        roc_auc = float(roc_auc_score(y_t, p))

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "roc_auc": roc_auc,
    }


def compute_selection_diagnostics(
    selected_indices: Sequence[int],
    d0: int,
    dn: int,
) -> dict[str, int | float | None]:
    """Compute post-selection original retention, noise rejection, and random theoretical expectation."""
    if d0 <= 0 or dn < 0:
        raise ValueError(f"Invalid d0={d0}, dn={dn}.")
    idx_list = [int(i) for i in selected_indices]
    total_features = d0 + dn
    if len(set(idx_list)) != len(idx_list):
        raise ValueError("selected_indices must be unique.")
    if any(i < 0 or i >= total_features for i in idx_list):
        raise ValueError(f"selected_indices out of bounds [0, {total_features - 1}].")

    k = len(idx_list)
    selected_original = sum(1 for i in idx_list if i < d0)
    selected_noise = sum(1 for i in idx_list if i >= d0)
    assert selected_original + selected_noise == k

    retention = float(selected_original / d0)
    rejection: float | None = float((dn - selected_noise) / dn) if dn > 0 else None
    expected_random_retention = float(k / total_features)
    expected_random_rejection: float | None = float(1.0 - (k / total_features)) if dn > 0 else None

    return {
        "k": k,
        "selected_original_count": selected_original,
        "selected_noise_count": selected_noise,
        "original_retention": retention,
        "noise_rejection": rejection,
        "expected_random_retention": expected_random_retention,
        "expected_random_rejection": expected_random_rejection,
    }


def compute_robustness_drops(acc_n0: float, acc_nx: float) -> tuple[float, float | None]:
    """Compute Absolute drop (pp) and Relative degradation (%) for E2, preserving negative drops."""
    a0 = float(acc_n0)
    ax = float(acc_nx)
    abs_drop_pp = 100.0 * (a0 - ax)
    if a0 == 0.0:
        return abs_drop_pp, None
    rel_drop_pct = 100.0 * (a0 - ax) / a0
    return abs_drop_pp, rel_drop_pct


def compute_paired_deltas(
    acc_rf: float,
    acc_mlp: float,
    acc_random: float,
) -> tuple[float, float]:
    """Compute paired Delta_RF (pp) and Delta_Ranking (pp) for a single matched cell."""
    delta_rf = 100.0 * (float(acc_rf) - float(acc_mlp))
    delta_ranking = 100.0 * (float(acc_rf) - float(acc_random))
    return delta_rf, delta_ranking


def aggregate_mean_sd(values: Sequence[float | None]) -> dict[str, Any]:
    """Compute mean and sample SD (ddof=1); returns sd=None (NA) when n <= 1."""
    valid = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    n = len(valid)
    if n == 0:
        return {"mean": None, "sd": None, "n": 0}
    mean_val = float(np.mean(valid))
    sd_val: float | None = float(np.std(valid, ddof=1)) if n >= 2 else None
    return {"mean": mean_val, "sd": sd_val, "n": n}
