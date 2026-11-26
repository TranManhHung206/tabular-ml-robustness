"""Tests for M2 nested Gaussian noise (V2.1-V2.3), selectors (V2.4-V2.5), and diagnostics (V2.6)."""

from __future__ import annotations

import inspect

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier

from src.config import derive_noise_seeds
from src.data import build_training_bundle, create_fixed_splits, encode_binary_target
from src.feature_selection import (
    apply_selected_features,
    compute_k,
    select_random_features,
    select_rf_features,
)
from src.metrics import compute_selection_diagnostics
from src.noise import compute_dn, generate_split_noise_pool, inject_noise_split, inject_training_bundle_noise


def test_v21_dn_counts_and_n0_identity(synthetic_binary_df, repo_config) -> None:
    d0 = 26
    dns = [compute_dn(d0, cond) for cond in ("N0", "N25", "N50", "N100")]
    assert dns == [0, 7, 13, 26]
    assert [d0 + dn for dn in dns] == [26, 33, 39, 52]

    X_df, y_series = synthetic_binary_df
    y, _ = encode_binary_target(y_series)
    manifest = create_fixed_splits(y)
    bundle = build_training_bundle("synth", 0, X_df, y_series, manifest, repo_config)
    noise_seeds = derive_noise_seeds("pol", 42)

    n0_data = inject_training_bundle_noise(bundle, "N0", noise_seeds)
    assert n0_data.dn == 0
    np.testing.assert_array_equal(n0_data.X_train, bundle.X_train)
    np.testing.assert_array_equal(n0_data.y_train, bundle.y_train)
    np.testing.assert_array_equal(n0_data.X_val, bundle.X_val)
    np.testing.assert_array_equal(n0_data.y_val, bundle.y_val)


def test_v22_v23_nested_prefix_order_independence_and_no_test_access(
    synthetic_binary_df, repo_config
) -> None:
    X_df, y_series = synthetic_binary_df
    y, _ = encode_binary_target(y_series)
    manifest = create_fixed_splits(y)
    bundle = build_training_bundle("synth", 0, X_df, y_series, manifest, repo_config)

    seeds_42 = derive_noise_seeds("pol", 42)
    seeds_21 = derive_noise_seeds("pol", 21)

    # Guard: pilot noise injection must NEVER read the "test" noise seed.
    no_test_seeds = {"train": seeds_42["train"], "val": seeds_42["val"]}

    # Call N50 BEFORE N25, then N100, then N25 again.
    d_n50 = inject_training_bundle_noise(bundle, "N50", no_test_seeds)
    d_n100 = inject_training_bundle_noise(bundle, "N100", no_test_seeds)
    d_n25 = inject_training_bundle_noise(bundle, "N25", no_test_seeds)
    d_n25_repeat = inject_training_bundle_noise(bundle, "N25", no_test_seeds)

    # Exact prefix equality per split.
    np.testing.assert_array_equal(d_n25.X_train, d_n100.X_train[:, : 26 + 7])
    np.testing.assert_array_equal(d_n50.X_train, d_n100.X_train[:, : 26 + 13])
    np.testing.assert_array_equal(d_n25.X_val, d_n100.X_val[:, : 26 + 7])
    np.testing.assert_array_equal(d_n50.X_val, d_n100.X_val[:, : 26 + 13])
    np.testing.assert_array_equal(d_n25.X_train, d_n25_repeat.X_train)
    assert d_n25.noise_fingerprint_train == d_n25_repeat.noise_fingerprint_train

    # Original columns and labels are untouched (V2.3).
    np.testing.assert_array_equal(d_n100.X_train[:, :26], bundle.X_train)
    np.testing.assert_array_equal(d_n100.X_val[:, :26], bundle.X_val)
    np.testing.assert_array_equal(d_n100.y_train, bundle.y_train)

    # Independent streams across train vs val, and across different repeat seeds.
    pool_t = generate_split_noise_pool(50, 26, seeds_42["train"])
    pool_v = generate_split_noise_pool(50, 26, seeds_42["val"])
    pool_42_alt, _, _ = inject_noise_split(bundle.X_train[:50], 26, "N100", seeds_21["train"])
    assert not np.allclose(pool_t, pool_v)
    assert not np.allclose(pool_t, pool_42_alt[:, 26:])


def test_v24_rf_selector_train_only_spy_tie_break_and_order(monkeypatch, synthetic_binary_df) -> None:
    X_df, y_series = synthetic_binary_df
    X = X_df.to_numpy()
    y = y_series.to_numpy()

    fit_calls: list[tuple[np.ndarray, np.ndarray]] = []
    orig_fit = RandomForestClassifier.fit

    def spy_fit(self, X_in, y_in, sample_weight=None):
        fit_calls.append((np.asarray(X_in).copy(), np.asarray(y_in).copy()))
        return orig_fit(self, X_in, y_in, sample_weight=sample_weight)

    monkeypatch.setattr(RandomForestClassifier, "fit", spy_fit)

    rf_cfg = {"n_estimators": 20, "criterion": "gini", "max_features": "sqrt", "min_samples_leaf": 1, "n_jobs": 1}
    res = select_rf_features(X, y, k=10, rf_config=rf_cfg, seed=42)
    assert len(fit_calls) == 1
    np.testing.assert_array_equal(fit_calls[0][0], X)
    np.testing.assert_array_equal(fit_calls[0][1], y)
    assert len(res.selected_indices) == 10
    assert list(res.selected_indices) == sorted(set(res.selected_indices))
    assert res.selector_time >= 0.0

    # Deterministic tie-breaking: equal importances must pick smallest indices [0, 1, 2].
    monkeypatch.setattr(RandomForestClassifier, "fit", lambda self, X_in, y_in, sample_weight=None: self)
    monkeypatch.setattr(
        RandomForestClassifier,
        "feature_importances_",
        property(lambda self: np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)),
    )
    tie_res = select_rf_features(X[:, :4], y, k=3, rf_config=rf_cfg, seed=42)
    assert tie_res.selected_indices == (0, 1, 2)

    X_sub = apply_selected_features(X, res.selected_indices)
    assert X_sub.shape == (len(X), 10)
    np.testing.assert_array_equal(X_sub, X[:, list(res.selected_indices)])


def test_v25_v26_random_selector_contract_k_and_diagnostics() -> None:
    sig = inspect.signature(select_random_features)
    assert list(sig.parameters.keys()) == ["n_features", "k", "seed"]

    assert compute_k("E1", 26) == 19
    assert compute_k("E2", 26) == 26

    r1 = select_random_features(52, 26, seed=99)
    r2 = select_random_features(52, 26, seed=99)
    assert r1.selected_indices == r2.selected_indices
    assert len(set(r1.selected_indices)) == 26
    assert list(r1.selected_indices) == sorted(r1.selected_indices)
    assert r1.selected_indices[0] >= 0 and r1.selected_indices[-1] < 52

    # Diagnostics at N100 (d0=26, dn=26, k=26): original_removed == selected_noise.
    diag_n100 = compute_selection_diagnostics(r1.selected_indices, d0=26, dn=26)
    assert diag_n100["selected_original_count"] + diag_n100["selected_noise_count"] == 26
    assert (26 - diag_n100["selected_original_count"]) == diag_n100["selected_noise_count"]
    assert diag_n100["original_retention"] == pytest.approx(diag_n100["selected_original_count"] / 26.0)
    assert diag_n100["noise_rejection"] == pytest.approx((26 - diag_n100["selected_noise_count"]) / 26.0)
    assert diag_n100["expected_random_retention"] == pytest.approx(0.5)
    assert diag_n100["expected_random_rejection"] == pytest.approx(0.5)

    # N25 with d0=26 -> dn=7 -> total=33 -> expected retention=26/33, rejection=7/33.
    diag_n25 = compute_selection_diagnostics(list(range(24)) + [26, 27], d0=26, dn=7)
    assert diag_n25["selected_original_count"] == 24
    assert diag_n25["selected_noise_count"] == 2
    assert diag_n25["expected_random_retention"] == pytest.approx(26.0 / 33.0)
    assert diag_n25["expected_random_rejection"] == pytest.approx(7.0 / 33.0)

    # N0 -> dn=0 -> noise_rejection and expected_random_rejection must be None (NA).
    diag_n0 = compute_selection_diagnostics(list(range(26)), d0=26, dn=0)
    assert diag_n0["noise_rejection"] is None
    assert diag_n0["expected_random_rejection"] is None
