"""Feature selectors: RF MDI Top-k (train-only) and uniform Random matched-k control."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from sklearn.ensemble import RandomForestClassifier


@dataclass
class SelectionResult:
    """Container for selected indices (sorted in input order), timing, and optional RF ranking."""

    selector_id: str
    k: int
    n_input_features: int
    selected_indices: tuple[int, ...]
    selector_time: float
    rf_ranking_indices: tuple[int, ...] | None = None
    rf_importances: tuple[float, ...] | None = None


def compute_k(experiment: str, d0: int, e1_keep_ratio: float = 0.70) -> int:
    """Compute feature budget k for E1 (ceil(0.7 * d0)) or E2 (d0)."""
    if d0 <= 0:
        raise ValueError(f"d0 must be positive, got {d0}.")
    if experiment == "E1":
        return min(d0, max(1, int(math.ceil(float(e1_keep_ratio) * d0))))
    if experiment == "E2":
        return int(d0)
    raise ValueError(f"Unknown experiment {experiment!r}; expected 'E1' or 'E2'.")


def select_rf_features(
    X_train: np.ndarray,
    y_train: np.ndarray,
    k: int,
    rf_config: dict[str, Any],
    seed: int,
) -> SelectionResult:
    """Fit RandomForestClassifier on (X_train, y_train) only and return sorted Top-k MDI indices.

    Tie-breaking sorts descending by MDI feature_importances_ and ascending by feature index.
    Returned selected_indices are sorted ascending in original input feature order.
    """
    X_arr = np.asarray(X_train, dtype=np.float64)
    y_arr = np.asarray(y_train)
    if X_arr.ndim != 2 or X_arr.shape[0] != len(y_arr):
        raise ValueError(f"Incompatible shapes X_train={X_arr.shape}, y_train={y_arr.shape}.")
    n_features = int(X_arr.shape[1])
    if not (1 <= k <= n_features):
        raise ValueError(f"k={k} out of bounds [1, {n_features}].")

    clf = RandomForestClassifier(
        n_estimators=int(rf_config["n_estimators"]),
        criterion=str(rf_config.get("criterion", "gini")),
        max_features=rf_config.get("max_features", "sqrt"),
        min_samples_leaf=int(rf_config.get("min_samples_leaf", 1)),
        n_jobs=int(rf_config.get("n_jobs", 4)),
        random_state=int(seed),
    )

    t0 = time.perf_counter()
    clf.fit(X_arr, y_arr)
    importances = np.asarray(clf.feature_importances_, dtype=np.float64)
    indices = np.arange(n_features, dtype=np.int64)
    # Primary key: -importances ascending (= descending importance); tie-break: index ascending.
    ranking = np.lexsort((indices, -importances))
    top_k_sorted = np.sort(ranking[:k])
    elapsed = time.perf_counter() - t0

    return SelectionResult(
        selector_id="rf_filter",
        k=int(k),
        n_input_features=n_features,
        selected_indices=tuple(int(i) for i in top_k_sorted.tolist()),
        selector_time=float(elapsed),
        rf_ranking_indices=tuple(int(i) for i in ranking.tolist()),
        rf_importances=tuple(float(v) for v in importances.tolist()),
    )


def select_random_features(n_features: int, k: int, seed: int) -> SelectionResult:
    """Uniformly sample k distinct feature indices without replacement (no labels or noise mask)."""
    if n_features <= 0 or not (1 <= k <= n_features):
        raise ValueError(f"Invalid n_features={n_features}, k={k}.")
    t0 = time.perf_counter()
    rng = np.random.default_rng(int(seed))
    chosen = rng.choice(n_features, size=int(k), replace=False)
    selected_sorted = np.sort(chosen)
    elapsed = time.perf_counter() - t0

    return SelectionResult(
        selector_id="random_selection",
        k=int(k),
        n_input_features=int(n_features),
        selected_indices=tuple(int(i) for i in selected_sorted.tolist()),
        selector_time=float(elapsed),
    )


def apply_selected_features(X: np.ndarray, selected_indices: Sequence[int]) -> np.ndarray:
    """Slice feature columns using validated unique, sorted, in-bounds indices."""
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {X_arr.shape}.")
    idx_list = [int(i) for i in selected_indices]
    if not idx_list:
        raise ValueError("selected_indices cannot be empty.")
    if len(set(idx_list)) != len(idx_list):
        raise ValueError("selected_indices must be unique.")
    if idx_list != sorted(idx_list):
        raise ValueError("selected_indices must be sorted ascending in input order.")
    if idx_list[0] < 0 or idx_list[-1] >= X_arr.shape[1]:
        raise ValueError(f"selected_indices out of bounds for n_features={X_arr.shape[1]}.")
    return np.ascontiguousarray(X_arr[:, idx_list], dtype=np.float64)
