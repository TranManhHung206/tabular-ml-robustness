"""Tests for X2a Block A tuning/pilot (EV2.2, EV2.3), anti-leakage spies, and Core Inventory v1.1 (EA6)."""

from __future__ import annotations

import copy
import csv
import json
from pathlib import Path

import numpy as np

import src.data as data_mod
import src.ext_runner as ext_runner_mod
from src.config import compute_config_sha256, load_config
from src.data import build_training_bundle, create_fixed_splits, encode_binary_target
from src.ext_config import (
    build_core_artifact_inventory,
    compute_ext_scientific_cell_key,
    compute_ext_tuning_identity_key,
    load_extension_config,
    verify_core_artifact_inventory,
)
from src.preprocessing import preprocess_training_bundle


def _isolated_block_a_cfg(tmp_path: Path, base_cfg: dict) -> dict:
    cfg = copy.deepcopy(base_cfg)
    for c in cfg["models"]["xgboost_candidates"]:
        c["n_estimators"] = 10
    cfg["models"]["mlp_training"]["max_epochs"] = 3
    cfg["models"]["mlp_training"]["patience"] = 2
    cfg["selection"]["rf_pilot"]["n_estimators"] = 20
    cfg["datasets"] = {
        "synth_eye": {
            "openml_id": 44130,
            "expected_binary": True,
            "expected_numeric": True,
            "duplicate_policy": "none",
            "missing_policy": "none",
            "constant_policy": "none",
        }
    }
    cfg["paths"] = {
        "data_cache": "data/cache",
        "output_root": "results/extended/a",
        "manifests_dir": "results/extended/a/manifests",
        "pilot_dir": "results/extended/a/pilot",
        "tuning_dir": "results/extended/a/tuning",
        "raw_dir": "results/extended/a/raw",
        "selected_features_dir": "results/extended/a/selected_features",
        "summary_dir": "results/extended/a/summary",
        "figures_dir": "results/extended/a/figures",
        "logs_dir": "results/extended/a/logs",
    }
    return cfg


def test_ev22_block_a_train_only_preprocessing_and_rf_isolation(synthetic_binary_df) -> None:
    X_df, y_series = synthetic_binary_df
    y, _ = encode_binary_target(y_series)
    manifest = create_fixed_splits(y, train_cap=10000)
    core_cfg = load_config("configs/experiment.yaml")

    b1 = build_training_bundle("synth_eye", 44130, X_df, y_series, manifest, core_cfg)
    b2 = copy.deepcopy(b1)
    b2.X_val[:] = b2.X_val * 50.0 + 100.0  # extreme validation mutation

    assert not hasattr(b1, "X_test") and not hasattr(b1, "y_test")
    assert set(b1.row_ids_train.tolist()).isdisjoint(set(b1.row_ids_val.tolist()))

    tx1, prep1 = preprocess_training_bundle(b1, core_cfg)
    tx2, prep2 = preprocess_training_bundle(b2, core_cfg)
    np.testing.assert_allclose(tx1.X_train, tx2.X_train, atol=1e-12)
    np.testing.assert_allclose(prep1.transformer.quantiles_, prep2.transformer.quantiles_, atol=1e-12)


def test_ev23_block_a_tuning_identity_resume_and_zero_test_access(
    monkeypatch, tmp_path: Path, synthetic_binary_df
) -> None:
    X_df, y_series = synthetic_binary_df
    y, _ = encode_binary_target(y_series)
    manifest = create_fixed_splits(y, train_cap=10000)
    ext_cfg_real = load_extension_config("configs/extension_a.yaml")
    cfg = _isolated_block_a_cfg(tmp_path, ext_cfg_real)
    bundle = build_training_bundle("synth_eye", 44130, X_df, y_series, manifest, cfg)

    (tmp_path / "data" / "cache").mkdir(parents=True, exist_ok=True)
    (tmp_path / "results" / "extended" / "a" / "manifests").mkdir(parents=True, exist_ok=True)

    # Spy: build_holdout_bundle must NEVER be called during tuning!
    def forbid_holdout(*args, **kwargs):
        raise AssertionError("Test holdout accessed during Block A tuning!")

    monkeypatch.setattr(data_mod, "build_holdout_bundle", forbid_holdout)
    monkeypatch.setattr(
        ext_runner_mod,
        "load_training_bundle_for_dataset",
        lambda name, c: (bundle, {"dataset": name, "processed_snapshot_sha256": bundle.snapshot_sha256}),
    )

    orig_xgb = ext_runner_mod.train_xgboost
    fit_log: list[str] = []
    failed_once = False

    def flaky_xgb(*args, xgb_cfg, **kwargs):
        nonlocal failed_once
        fit_log.append(xgb_cfg["candidate_id"])
        if xgb_cfg["candidate_id"] == "xgb_c3" and not failed_once:
            failed_once = True
            raise RuntimeError("Transient Block A tuning error on xgb_c3")
        return orig_xgb(*args, xgb_cfg=xgb_cfg, **kwargs)

    orig_mlp = ext_runner_mod.train_mlp

    def tracked_mlp(*args, mlp_arch_cfg, **kwargs):
        fit_log.append(mlp_arch_cfg["candidate_id"])
        return orig_mlp(*args, mlp_arch_cfg=mlp_arch_cfg, **kwargs)

    monkeypatch.setattr(ext_runner_mod, "train_xgboost", flaky_xgb)
    monkeypatch.setattr(ext_runner_mod, "train_mlp", tracked_mlp)

    summary_1 = ext_runner_mod.run_block_a_tuning("synth_eye", "cpu", cfg, resume=False, bundle_loader_fn=lambda n, c: (bundle, {"dataset": n, "processed_snapshot_sha256": bundle.snapshot_sha256}), repo_root=tmp_path)
    assert len(fit_log) == 10
    assert [r["candidate_id"] for r in summary_1["candidates"] if r["status"] == "failed"] == ["xgb_c3"]

    fit_log.clear()
    summary_2 = ext_runner_mod.run_block_a_tuning("synth_eye", "cpu", cfg, resume=True, bundle_loader_fn=lambda n, c: (bundle, {"dataset": n, "processed_snapshot_sha256": bundle.snapshot_sha256}), repo_root=tmp_path)
    assert fit_log == ["xgb_c3"]
    assert all(r["status"] == "success" for r in summary_2["candidates"])

    tuning_dir = tmp_path / "results" / "extended" / "a" / "tuning"
    csvs = sorted(tuning_dir.glob("extA_synth_eye_tune_*.csv"))
    assert len(csvs) == 11  # 10 success + 1 preserved __a01 failure
    for cp in csvs:
        with cp.open("r", encoding="utf-8") as f:
            row = list(csv.DictReader(f))[0]
        assert row["test_accuracy"] == "NA"
        assert row["test_macro_f1"] == "NA"
        assert row["test_roc_auc"] == "NA"


def test_ev22_block_a_pilot_aliases_isolation_and_zero_test_noise(
    monkeypatch, tmp_path: Path, synthetic_binary_df
) -> None:
    X_df, y_series = synthetic_binary_df
    y, _ = encode_binary_target(y_series)
    manifest = create_fixed_splits(y, train_cap=10000)
    ext_cfg_real = load_extension_config("configs/extension_a.yaml")
    cfg = _isolated_block_a_cfg(tmp_path, ext_cfg_real)
    bundle = build_training_bundle("synth_eye", 44130, X_df, y_series, manifest, cfg)

    (tmp_path / "data" / "cache").mkdir(parents=True, exist_ok=True)
    (tmp_path / "results" / "extended" / "a" / "manifests").mkdir(parents=True, exist_ok=True)

    rf_inputs: list[tuple[int, int]] = []
    orig_rf = ext_runner_mod.select_rf_features

    def spy_rf(X_train, y_train, *, k, rf_config, seed):
        rf_inputs.append((X_train.shape[0], len(y_train)))
        assert X_train.shape[0] == bundle.n_train_used
        return orig_rf(X_train, y_train, k=k, rf_config=rf_config, seed=seed)

    rows = ext_runner_mod.run_block_a_pilot(
        "synth_eye",
        42,
        "cpu",
        cfg,
        rf_selector_fn=spy_rf,
        bundle_loader_fn=lambda n, c: (bundle, {"dataset": n, "processed_snapshot_sha256": bundle.snapshot_sha256}),
        repo_root=tmp_path,
    )
    assert len(rows) == 8  # 6 unique + 2 E2/N0 aliases
    assert sum(1 for r in rows if not r["is_alias"]) == 6
    assert sum(1 for r in rows if r["is_alias"]) == 2
    assert len(rf_inputs) == 1

    pilot_dir = tmp_path / "results" / "extended" / "a" / "pilot"
    for mp in sorted(pilot_dir.glob("extA_*.meta.json")):
        m = json.loads(mp.read_text(encoding="utf-8"))
        assert m["phase"] == "pilot_validation_only"
        assert "noise_seed_test" not in m
        assert "noise_fingerprint_test" not in m
    for cp in sorted(pilot_dir.glob("extA_*.csv")):
        with cp.open("r", encoding="utf-8") as f:
            row = list(csv.DictReader(f))[0]
        assert row["test_accuracy"] == "NA" and row["test_macro_f1"] == "NA" and row["test_roc_auc"] == "NA"


def test_ea6_core_inventory_v1_1_includes_pilot_and_keeps_v1_0_compat(tmp_path: Path) -> None:
    (tmp_path / "configs").mkdir(parents=True)
    (tmp_path / "configs" / "experiment.yaml").write_text("frozen: true\n", encoding="utf-8")
    (tmp_path / "DECISIONS.md").write_text("# Core\n", encoding="utf-8")
    (tmp_path / "results" / "raw").mkdir(parents=True)
    (tmp_path / "results" / "raw" / "r1.csv").write_text("x\n1\n", encoding="utf-8")
    (tmp_path / "results" / "pilot").mkdir(parents=True)
    (tmp_path / "results" / "pilot" / "p1.csv").write_text("y\n2\n", encoding="utf-8")

    inv_v1_1 = build_core_artifact_inventory(repo_root=tmp_path, external_backup_path=None)
    assert inv_v1_1["inventory_version"] == "1.1"
    assert "results/pilot/p1.csv" in inv_v1_1["files"]

    b1_1 = tmp_path / "b1_1.json"
    b1_1.write_text(json.dumps(inv_v1_1), encoding="utf-8")
    assert verify_core_artifact_inventory(b1_1, repo_root=tmp_path, external_backup_path=None)["status"] == "PASS"

    # Simulated v1.0 baseline (without results/pilot/) remains compatible without false failures
    inv_v1_0 = {
        "inventory_version": "1.0",
        "files": {k: v for k, v in inv_v1_1["files"].items() if not k.startswith("results/pilot/")},
        "external_backup": None,
    }
    b1_0 = tmp_path / "b1_0.json"
    b1_0.write_text(json.dumps(inv_v1_0), encoding="utf-8")
    assert verify_core_artifact_inventory(b1_0, repo_root=tmp_path, external_backup_path=None)["status"] == "PASS"

    # Mutating results/pilot/ fails v1.1 check
    (tmp_path / "results" / "pilot" / "p1.csv").write_text("y\n99\n", encoding="utf-8")
    res_fail = verify_core_artifact_inventory(b1_1, repo_root=tmp_path, external_backup_path=None)
    assert res_fail["status"] == "FAIL"
    assert res_fail["modified"] == ["results/pilot/p1.csv"]
