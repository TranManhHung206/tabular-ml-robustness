"""Tests for M1 data splits (D5), anti-leakage preprocessing (V1.2-V1.5), and duplicate audit (A5)."""

from __future__ import annotations

import copy
from dataclasses import fields

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import QuantileTransformer

from src.data import (
    HoldoutBundle,
    TrainingBundle,
    apply_duplicate_policy,
    build_holdout_bundle,
    build_training_bundle,
    create_fixed_splits,
    encode_binary_target,
    inspect_dataset,
)
from src.preprocessing import fit_preprocessor, preprocess_training_bundle, transform_features


def test_stratified_split_disjoint_union_and_balance(synthetic_binary_df) -> None:
    X_df, y_series = synthetic_binary_df
    y, _ = encode_binary_target(y_series)
    manifest = create_fixed_splits(y, train_frac=0.70, val_frac=0.15, test_frac=0.15, train_cap=10000)

    tf = set(manifest["train_full_indices"])
    tu = set(manifest["train_used_indices"])
    val = set(manifest["val_indices"])
    test = set(manifest["test_indices"])

    assert tf.isdisjoint(val) and tf.isdisjoint(test) and val.isdisjoint(test)
    assert (tf | val | test) == set(range(len(y)))
    assert tu == tf
    assert manifest["counts"]["n_val"] == 60
    assert manifest["counts"]["n_test"] == 60

    overall_rate = float(y.mean())
    for idx_key in ("train_used_indices", "val_indices", "test_indices"):
        split_rate = float(y[manifest[idx_key]].mean())
        assert abs(split_rate - overall_rate) < 0.03


def test_train_cap_subsampling_and_discarded_isolation(synthetic_binary_df) -> None:
    _, y_series = synthetic_binary_df
    y, _ = encode_binary_target(y_series)

    m1 = create_fixed_splits(y, train_cap=100, split_seed=42, subsample_seed=43)
    m2 = create_fixed_splits(y, train_cap=100, split_seed=42, subsample_seed=43)

    assert m1["split_id"] == m2["split_id"]
    assert m1["counts"]["n_train_full"] == 280
    assert m1["counts"]["n_train_used"] == 100
    assert m1["counts"]["n_train_discarded"] == 180

    tu = set(m1["train_used_indices"])
    td = set(m1["train_discarded_indices"])
    val = set(m1["val_indices"])
    test = set(m1["test_indices"])

    assert tu.issubset(set(m1["train_full_indices"]))
    assert td.isdisjoint(val) and td.isdisjoint(test)
    assert len(val) == 60 and len(test) == 60


def test_preprocessor_fit_train_only_spy_and_mutation_invariance(
    monkeypatch, synthetic_binary_df, repo_config
) -> None:
    X_df, y_series = synthetic_binary_df
    y, _ = encode_binary_target(y_series)
    manifest = create_fixed_splits(y, train_cap=150, split_seed=42, subsample_seed=43)

    bundle = build_training_bundle("synth", 0, X_df, y_series, manifest, repo_config)
    holdout = build_holdout_bundle("synth", 0, X_df, y_series, manifest, repo_config)

    # Spy on QuantileTransformer.fit to assert it is called once and only with bundle.X_train.
    fit_calls: list[np.ndarray] = []
    orig_fit = QuantileTransformer.fit

    def spy_fit(self, X, y=None):
        fit_calls.append(np.asarray(X).copy())
        return orig_fit(self, X, y)

    monkeypatch.setattr(QuantileTransformer, "fit", spy_fit)

    tx_bundle, fitted = preprocess_training_bundle(bundle, repo_config)
    assert len(fit_calls) == 1
    np.testing.assert_array_equal(fit_calls[0], bundle.X_train)
    assert fitted.d0 == 26
    assert fitted.n_train_fitted == 150
    assert fitted.n_quantiles == 150

    # Mutate validation and test arrays drastically; fitted transformer must remain identical.
    mutated_bundle = copy.deepcopy(bundle)
    mutated_bundle.X_val = mutated_bundle.X_val * 1e4 + 999.0
    _ = holdout.X_test * -1e4

    tx_bundle_2, fitted_2 = preprocess_training_bundle(mutated_bundle, repo_config)
    np.testing.assert_array_equal(fitted.transformer.quantiles_, fitted_2.transformer.quantiles_)
    np.testing.assert_array_equal(tx_bundle.X_train, tx_bundle_2.X_train)

    # Transform holdout without refitting.
    X_test_tx = transform_features(fitted, holdout.X_test)
    assert X_test_tx.shape == holdout.X_test.shape
    assert np.isfinite(X_test_tx).all()
    assert len(fit_calls) == 2  # only the two preprocess_training_bundle calls above


def test_training_bundle_has_no_holdout_fields() -> None:
    bundle_field_names = {f.name for f in fields(TrainingBundle)}
    holdout_field_names = {f.name for f in fields(HoldoutBundle)}
    assert "X_test" not in bundle_field_names
    assert "y_test" not in bundle_field_names
    assert "X_test" in holdout_field_names


def test_validation_rejects_invalid_inputs(synthetic_binary_df, repo_config) -> None:
    X_df, y_series = synthetic_binary_df
    y, _ = encode_binary_target(y_series)
    manifest = create_fixed_splits(y, train_cap=100)
    bundle = build_training_bundle("synth", 0, X_df, y_series, manifest, repo_config)

    bad_nan = bundle.X_train.copy()
    bad_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        fit_preprocessor(bad_nan, bundle.feature_names, repo_config)

    bad_inf = bundle.X_val.copy()
    bad_inf[0, 0] = np.inf
    fitted = fit_preprocessor(bundle.X_train, bundle.feature_names, repo_config)
    with pytest.raises(ValueError, match="inf"):
        transform_features(fitted, bad_inf)

    with pytest.raises(ValueError, match="Expected 26 columns"):
        transform_features(fitted, bundle.X_val[:, :10])

    multiclass_y = pd.Series([0, 1, 2] * 10)
    with pytest.raises(ValueError, match="binary target"):
        encode_binary_target(multiclass_y)


def test_preflight_duplicate_distinctions_and_no_auto_drop(repo_config) -> None:
    # Construct 30 rows with:
    # - exact duplicates (same X, same y)
    # - conflicting-label feature duplicates (same X, y=0 and y=1)
    # - constant column & 1 missing value to ensure preflight flags without auto-dropping
    rng = np.random.default_rng(7)
    X_base = rng.normal(size=(24, 4))
    y_base = np.array([0] * 12 + [1] * 12, dtype=np.int64)

    # Add 2 exact duplicates of row 0 (y=0) and 2 exact duplicates of row 12 (y=1)
    # Add 2 rows with identical features to row 1 (y=0) but flipped label y=1
    X_all = np.vstack([X_base, X_base[[0, 0, 12, 12]], X_base[[1, 1]]])
    y_all = np.concatenate([y_base, np.array([0, 0, 1, 1, 1, 1], dtype=np.int64)])

    df = pd.DataFrame(X_all, columns=["f0", "f1", "f2", "f3"])
    df["const_col"] = 1.0
    df.loc[5, "f0"] = np.nan
    y_s = pd.Series(y_all, name="class")

    report, split_manifest = inspect_dataset(
        "crafted_dup",
        df,
        y_s,
        {"openml_id": 99999, "target_name": "class"},
        repo_config,
    )
    assert split_manifest is not None
    # Must NOT auto-drop any rows or columns (A5).
    assert report["n_samples"] == 30
    assert report["n_features"] == 5
    assert report["constant_columns"] == ["const_col"]
    assert report["missing_values_total"] == 1

    dups = report["duplicates"]
    assert dups["exact_duplicates"]["n_groups"] == 3  # row0x3, row12x3, flipped_row1x2
    assert dups["exact_duplicates"]["n_extra_rows"] == 5
    assert dups["conflicting_label_duplicates"]["n_groups"] == 1
    assert dups["conflicting_label_duplicates"]["n_involved_rows"] == 3  # original row1 + 2 flipped
    assert dups["feature_duplicates"]["n_groups"] == 3  # row0, row1, row12
    assert report["requires_d6_decision"] is True
    assert any("conflicting_label_duplicate_groups" in f for f in report["integrity_flags"])
    assert any("constant_columns" in f for f in report["integrity_flags"])
    assert any("missing_feature_values" in f for f in report["integrity_flags"])


def test_d6_deduplicate_exact_before_split_and_guardrails(repo_config) -> None:
    rng = np.random.default_rng(11)
    X_base = rng.normal(size=(40, 4))
    y_base = np.array([0] * 20 + [1] * 20, dtype=np.int64)
    # Append 6 exact duplicate rows (keep first occurrences 0..39, drop 40..45)
    X_dup = np.vstack([X_base, X_base[[0, 3, 10, 20, 25, 35]]])
    y_dup = np.concatenate([y_base, y_base[[0, 3, 10, 20, 25, 35]]])

    df_raw = pd.DataFrame(X_dup, columns=["f0", "f1", "f2", "f3"])
    y_raw = pd.Series(y_dup, name="binaryClass")
    raw_copy = df_raw.copy(deep=True)

    cfg_pol = copy.deepcopy(repo_config)
    cfg_pol["datasets"]["synth_pol"] = {
        "openml_id": 0,
        "duplicate_policy": "deduplicate_exact_before_split",
        "missing_policy": "none",
        "constant_policy": "none",
    }

    report_1, split_1 = inspect_dataset("synth_pol", df_raw, y_raw, {"openml_id": 0}, cfg_pol)
    report_2, split_2 = inspect_dataset("synth_pol", df_raw, y_raw, {"openml_id": 0}, cfg_pol)

    # Raw DataFrame was never mutated.
    pd.testing.assert_frame_equal(df_raw, raw_copy)
    assert split_1 is not None and split_2 is not None
    assert split_1["split_id"] == split_2["split_id"]
    assert report_1["n_samples_raw"] == 46
    assert report_1["n_samples"] == 40
    assert report_1["deduplication"]["n_rows_dropped"] == 6
    assert report_1["deduplication"]["dropped_original_row_ids"] == [40, 41, 42, 43, 44, 45]
    assert report_1["raw_snapshot_sha256"] != report_1["processed_snapshot_sha256"]
    assert report_1["integrity_flags"] == []
    assert report_1["requires_d6_decision"] is False
    for overlap in report_1["duplicates"]["cross_split"].values():
        assert overlap["n_shared_feature_vectors"] == 0
        assert overlap["n_shared_exact_rows"] == 0

    # Original row IDs remain traceable in TrainingBundle and preprocessed strictly on train.
    X_proc, y_proc, _ = apply_duplicate_policy(df_raw, y_raw, "deduplicate_exact_before_split")
    bundle = build_training_bundle("synth_pol", 0, X_proc, y_proc, split_1, cfg_pol)
    assert set(bundle.row_ids_train.tolist()).isdisjoint(set(range(40, 46)))
    tx_bundle, fitted = preprocess_training_bundle(bundle, cfg_pol)
    assert fitted.n_train_fitted == len(bundle.X_train)
    assert np.isfinite(tx_bundle.X_train).all()

    # Guardrail: conflicting-label feature duplicates must NEVER be silently dropped.
    df_conflict = pd.DataFrame(np.vstack([X_base, X_base[[0]]]), columns=["f0", "f1", "f2", "f3"])
    y_conflict = pd.Series(np.concatenate([y_base, np.array([1 - y_base[0]])]), name="binaryClass")
    with pytest.raises(ValueError, match="conflicting labels"):
        apply_duplicate_policy(df_conflict, y_conflict, "deduplicate_exact_before_split")


def test_d6_drop_all_sentinel_rows_label_independent_and_preserves_partial(repo_config) -> None:
    rng = np.random.default_rng(2026)
    X_normal = rng.normal(size=(35, 4))
    y_normal = np.array([0] * 18 + [1] * 17, dtype=np.int64)

    # 3 all-sentinel rows (-999.0 in ALL columns) with mixed labels + 2 partial-sentinel rows
    X_all_sent = np.full((3, 4), -999.0, dtype=np.float64)
    y_all_sent = np.array([0, 1, 0], dtype=np.int64)
    X_part_sent = rng.normal(size=(2, 4))
    X_part_sent[:, 0] = -999.0
    y_part_sent = np.array([1, 0], dtype=np.int64)

    X_raw = np.vstack([X_normal, X_all_sent, X_part_sent])
    y_raw = np.concatenate([y_normal, y_all_sent, y_part_sent])
    df_raw = pd.DataFrame(X_raw, columns=["c0", "c1", "c2", "c3"])
    y_s = pd.Series(y_raw, name="signal")
    y_flipped = pd.Series(1 - y_raw, name="signal")

    X_p1, y_p1, info_1 = apply_duplicate_policy(
        df_raw, y_s, "drop_all_sentinel_rows_before_split", sentinel_value=-999.0
    )
    X_p2, y_p2, info_2 = apply_duplicate_policy(
        df_raw, y_flipped, "drop_all_sentinel_rows_before_split", sentinel_value=-999.0
    )

    # Strictly label-independent: flipping all labels must drop/keep identical row IDs.
    assert info_1["dropped_original_row_ids"] == [35, 36, 37]
    assert info_1["dropped_original_row_ids"] == info_2["dropped_original_row_ids"]
    assert info_1["kept_original_row_ids"] == info_2["kept_original_row_ids"]
    assert info_1["n_all_sentinel_rows"] == 3
    assert info_1["n_partial_sentinel_rows"] == 2
    assert len(X_p1) == 37  # 35 normal + 2 partial-sentinel rows preserved!
    pd.testing.assert_frame_equal(X_p1, X_p2)

    cfg_sent = copy.deepcopy(repo_config)
    cfg_sent["datasets"]["synth_sent"] = {
        "openml_id": 0,
        "duplicate_policy": "drop_all_sentinel_rows_before_split",
        "sentinel_value": -999.0,
        "missing_policy": "none",
        "constant_policy": "none",
    }
    rep1, split1 = inspect_dataset("synth_sent", df_raw, y_s, {"openml_id": 0}, cfg_sent)
    rep2, split2 = inspect_dataset("synth_sent", df_raw, y_s, {"openml_id": 0}, cfg_sent)
    assert split1 is not None and split2 is not None
    assert split1["split_id"] == split2["split_id"]
    assert rep1["raw_snapshot_sha256"] != rep1["processed_snapshot_sha256"]
    assert rep1["deduplication"]["n_all_sentinel_rows"] == 3
    assert rep1["deduplication"]["n_partial_sentinel_rows"] == 2
    assert rep1["integrity_flags"] == []

    bundle = build_training_bundle("synth_sent", 0, X_p1, y_p1, split1, cfg_sent)
    assert set(bundle.row_ids_train.tolist()).isdisjoint({35, 36, 37})
    tx_bundle, fitted = preprocess_training_bundle(bundle, cfg_sent)
    assert fitted.n_train_fitted == len(bundle.X_train)
    assert np.isfinite(tx_bundle.X_train).all()

