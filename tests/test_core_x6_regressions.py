"""Regression tests for X6 Core hardening: F1 split integrity and F2 analyzer completeness/reporting."""

from __future__ import annotations

import copy
import csv
import json
import subprocess
from pathlib import Path
from typing import Any

import matplotlib.axes
import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import analyze_results
import src.config as config_mod
import src.data as data_mod
import src.ext_config as ext_cfg_mod
import src.runner as runner_mod
from src.data import (
    build_holdout_bundle,
    build_training_bundle,
    compute_dataframe_snapshot_sha256,
    create_fixed_splits,
    encode_binary_target,
    validate_split_manifest,
)
from src.runner import enumerate_unique_cells
from src.storage import write_run_record_atomic


def _make_synthetic_df(n_rows: int = 80, n_features: int = 6) -> tuple[pd.DataFrame, pd.Series, np.ndarray, str]:
    rng = np.random.default_rng(777)
    X = rng.normal(size=(n_rows, n_features))
    y = np.array([0, 1] * (n_rows // 2), dtype=np.int64)
    if len(y) < n_rows:
        y = np.concatenate([y, np.zeros(n_rows - len(y), dtype=np.int64)])
    X_df = pd.DataFrame(X, columns=[f"f_{i}" for i in range(n_features)])
    y_s = pd.Series(y, name="target")
    snap = compute_dataframe_snapshot_sha256(X_df, y_s)
    return X_df, y_s, y, snap


def _make_full_split_payload(
    dataset: str = "pol",
    n_rows: int = 80,
    train_cap: int = 10000,
    original_row_ids: np.ndarray | None = None,
) -> tuple[pd.DataFrame, pd.Series, dict[str, Any], list[int]]:
    X_df, y_s, y, snap = _make_synthetic_df(n_rows=n_rows)
    if original_row_ids is None:
        original_row_ids = np.arange(n_rows, dtype=np.int64) * 2
    sp = create_fixed_splits(y, original_row_ids=original_row_ids, train_cap=train_cap)
    payload = {
        "dataset": dataset,
        "processed_snapshot_sha256": snap,
        "snapshot_sha256": snap,
        "n_rows_processed": n_rows,
        **sp,
    }
    return X_df, y_s, payload, original_row_ids.tolist()


def _recompute_split_id(sp: dict[str, Any]) -> str:
    split_core = {
        "split_seed": int(sp["split_seed"]),
        "subsample_seed": int(sp["subsample_seed"]),
        "train_cap": int(sp["train_cap"]),
        "train_frac": float(sp["train_frac"]),
        "val_frac": float(sp["val_frac"]),
        "test_frac": float(sp["test_frac"]),
        "train_full_indices": sp["train_full_indices"],
        "train_used_indices": sp["train_used_indices"],
        "val_indices": sp["val_indices"],
        "test_indices": sp["test_indices"],
        "train_full_original_row_ids": sp["train_full_original_row_ids"],
        "train_used_original_row_ids": sp["train_used_original_row_ids"],
        "val_original_row_ids": sp["val_original_row_ids"],
        "test_original_row_ids": sp["test_original_row_ids"],
    }
    return f"split_{config_mod.compute_canonical_hash(split_core, length=12)}"


def _setup_git_frozen_repo(tmp_path: Path, cfg: dict[str, Any], split_payload: dict[str, Any]) -> tuple[Path, Path, dict[str, Any]]:
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test Lead"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "lead@example.com"], cwd=tmp_path, check=True, capture_output=True)
    (tmp_path / ".gitignore").write_text("results/\ndata/\n", encoding="utf-8")
    (tmp_path / "DECISIONS.md").write_text("# Freeze\n", encoding="utf-8")

    manifests_dir = tmp_path / "results" / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    split_path = manifests_dir / "split_pol.json"
    split_path.write_text(json.dumps(split_payload, indent=2), encoding="utf-8")

    subprocess.run(["git", "add", ".gitignore", "DECISIONS.md"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "frozen"], cwd=tmp_path, check=True, capture_output=True)

    env_meta = config_mod.collect_environment_metadata(device="cpu", cpu_threads=4, repo_root=tmp_path)
    freeze_manifest = config_mod.generate_freeze_manifest(
        cfg=cfg,
        approved_tier="tier1",
        approved_datasets=["pol"],
        approved_seeds=[42],
        approved_environments=[env_meta["environment_id"]],
        decisions_approval_ref="DECISIONS.md#FREEZE",
        approved_by_human="Technical Lead",
        repo_root=tmp_path,
    )
    freeze_path = manifests_dir / "freeze_manifest.json"
    freeze_path.write_text(json.dumps(freeze_manifest, indent=2), encoding="utf-8")
    return freeze_path, split_path, env_meta


# ==============================================================================
# F1 — Core Split Manifest Integrity Regression Tests (14+ Cases)
# ==============================================================================


def test_f1_valid_historical_split_accepted_offline_and_live(repo_config) -> None:
    X_df, y_s, sp, orig_ids = _make_full_split_payload(n_rows=80, train_cap=40)

    # Offline verification (no live dataset loaded)
    res_off = validate_split_manifest(
        sp,
        expected_dataset="pol",
        expected_processed_snapshot_sha256=sp["processed_snapshot_sha256"],
        expected_split_id=sp["split_id"],
        require_snapshot_metadata=True,
    )
    assert res_off["split_id"] == sp["split_id"]
    assert res_off["counts"]["n_train_used"] == 40
    assert res_off["counts"]["n_train_discarded"] == 16

    # Extension delegate agrees
    ext_res = ext_cfg_mod.verify_split_manifest_integrity(
        sp,
        expected_dataset="pol",
        expected_processed_snapshot_sha256=sp["processed_snapshot_sha256"],
        expected_split_id=sp["split_id"],
    )
    assert ext_res["split_id"] == sp["split_id"]

    # Live bundle building
    tb = build_training_bundle(
        "pol", 44122, X_df, y_s, sp, repo_config, expected_original_row_ids=orig_ids, expected_split_id=sp["split_id"]
    )
    hb = build_holdout_bundle(
        "pol", 44122, X_df, y_s, sp, repo_config, expected_original_row_ids=orig_ids, expected_split_id=sp["split_id"]
    )
    assert tb.split_id == hb.split_id == sp["split_id"]


def test_f1_tampered_test_indices_with_kept_split_id_rejected(tmp_path: Path, repo_config) -> None:
    """Reproduces F1 synthetic case: inject train row into test_indices while preserving old split_id."""
    X_df, y_s, sp, orig_ids = _make_full_split_payload(n_rows=80, train_cap=10000)
    cfg = copy.deepcopy(repo_config)
    cfg["frozen"] = True
    cfg["models"]["selected"] = {
        "pol": {
            "xgboost": dict(cfg["models"]["xgboost_candidates"][0]),
            "mlp": dict(cfg["models"]["mlp_candidates"][0]),
        }
    }
    freeze_path, split_path, env_meta = _setup_git_frozen_repo(tmp_path, cfg, sp)

    # Inject a training index into test_indices, keeping split_id and counts unchanged!
    tampered = copy.deepcopy(sp)
    train_pos = tampered["train_used_indices"][0]
    tampered["test_indices"][0] = train_pos
    tampered["test_indices"] = sorted(tampered["test_indices"])
    tampered["test_original_row_ids"][0] = orig_ids[train_pos]
    tampered["test_original_row_ids"] = [orig_ids[i] for i in tampered["test_indices"]]
    assert tampered["split_id"] == sp["split_id"]  # Old split_id preserved!

    with pytest.raises(ValueError):
        validate_split_manifest(tampered, expected_dataset="pol", expected_split_id=sp["split_id"])

    with pytest.raises(ValueError):
        build_holdout_bundle("pol", 44122, X_df, y_s, tampered, cfg)

    split_path.write_text(json.dumps(tampered, indent=2), encoding="utf-8")
    with pytest.raises(ValueError):
        config_mod.validate_freeze_manifest(freeze_path, cfg, ["pol"], [42], env_meta, repo_root=tmp_path)


def test_f1_train_test_overlap_rejected_even_with_recomputed_split_id() -> None:
    _, _, sp, orig_ids = _make_full_split_payload(n_rows=80)
    bad = copy.deepcopy(sp)
    bad["test_indices"] = sorted([bad["train_full_indices"][0]] + bad["test_indices"][1:])
    bad["test_original_row_ids"] = [orig_ids[i] for i in bad["test_indices"]]
    bad["split_id"] = _recompute_split_id(bad)
    with pytest.raises(ValueError, match="overlap"):
        validate_split_manifest(bad)


def test_f1_train_val_overlap_rejected() -> None:
    _, _, sp, orig_ids = _make_full_split_payload(n_rows=80)
    bad = copy.deepcopy(sp)
    bad["val_indices"] = sorted([bad["train_full_indices"][0]] + bad["val_indices"][1:])
    bad["val_original_row_ids"] = [orig_ids[i] for i in bad["val_indices"]]
    bad["split_id"] = _recompute_split_id(bad)
    with pytest.raises(ValueError, match="overlap"):
        validate_split_manifest(bad)


def test_f1_val_test_overlap_rejected() -> None:
    _, _, sp, orig_ids = _make_full_split_payload(n_rows=80)
    bad = copy.deepcopy(sp)
    bad["test_indices"] = sorted([bad["val_indices"][0]] + bad["test_indices"][1:])
    bad["test_original_row_ids"] = [orig_ids[i] for i in bad["test_indices"]]
    bad["split_id"] = _recompute_split_id(bad)
    with pytest.raises(ValueError, match="overlap"):
        validate_split_manifest(bad)


def test_f1_duplicate_indices_within_split_rejected() -> None:
    _, _, sp, _ = _make_full_split_payload(n_rows=80)
    bad = copy.deepcopy(sp)
    bad["test_indices"] = [bad["test_indices"][0], bad["test_indices"][0]] + bad["test_indices"][2:]
    bad["split_id"] = _recompute_split_id(bad)
    with pytest.raises(ValueError, match="duplicate"):
        validate_split_manifest(bad)


def test_f1_out_of_bounds_negative_and_bool_indices_rejected() -> None:
    _, _, sp, _ = _make_full_split_payload(n_rows=80)

    bad_neg = copy.deepcopy(sp)
    bad_neg["test_indices"] = [-1] + bad_neg["test_indices"][1:]
    with pytest.raises(ValueError, match="out of bounds"):
        validate_split_manifest(bad_neg)

    bad_oob = copy.deepcopy(sp)
    bad_oob["test_indices"] = bad_oob["test_indices"][:-1] + [80]
    with pytest.raises(ValueError, match="out of bounds"):
        validate_split_manifest(bad_oob)

    bad_bool = copy.deepcopy(sp)
    bad_bool["test_indices"] = [True] + bad_bool["test_indices"][1:]
    with pytest.raises(ValueError, match="strict int"):
        validate_split_manifest(bad_bool)


def test_f1_missing_or_malformed_index_arrays_rejected() -> None:
    # Stub manifest without index arrays must be rejected!
    with pytest.raises(ValueError, match="missing required split fields"):
        validate_split_manifest({"processed_snapshot_sha256": "snap_pol_123", "split_id": "split_pol_abc"})

    _, _, sp, _ = _make_full_split_payload(n_rows=80)
    bad_type = copy.deepcopy(sp)
    bad_type["test_indices"] = "not_a_list"
    with pytest.raises(ValueError, match="must be a list"):
        validate_split_manifest(bad_type)


def test_f1_train_used_not_subset_of_train_full_rejected() -> None:
    _, _, sp, orig_ids = _make_full_split_payload(n_rows=80, train_cap=40)
    bad = copy.deepcopy(sp)
    bad["train_used_indices"] = sorted([bad["val_indices"][0]] + bad["train_used_indices"][1:])
    bad["train_used_original_row_ids"] = [orig_ids[i] for i in bad["train_used_indices"]]
    bad["split_id"] = _recompute_split_id(bad)
    with pytest.raises(ValueError, match="subset"):
        validate_split_manifest(bad)


def test_f1_train_discarded_not_exact_complement_rejected() -> None:
    _, _, sp, orig_ids = _make_full_split_payload(n_rows=80, train_cap=40)
    bad = copy.deepcopy(sp)
    # Drop one discarded row from train_discarded_indices
    bad["train_discarded_indices"] = bad["train_discarded_indices"][:-1]
    bad["train_discarded_original_row_ids"] = [orig_ids[i] for i in bad["train_discarded_indices"]]
    bad["counts"]["n_train_discarded"] = len(bad["train_discarded_indices"])
    with pytest.raises(ValueError, match="complement"):
        validate_split_manifest(bad)


def test_f1_counts_mismatch_rejected() -> None:
    _, _, sp, _ = _make_full_split_payload(n_rows=80)
    bad = copy.deepcopy(sp)
    bad["counts"]["n_test"] = int(bad["counts"]["n_test"]) + 1
    with pytest.raises(ValueError, match="counts"):
        validate_split_manifest(bad)


def test_f1_live_original_row_id_mismatch_rejected_while_offline_allowed() -> None:
    X_df, y_s, sp, orig_ids = _make_full_split_payload(n_rows=80)
    # Offline passes without live expected_original_row_ids
    assert validate_split_manifest(sp)["split_id"] == sp["split_id"]

    shifted_live_ids = [v + 1 for v in orig_ids]
    with pytest.raises(ValueError, match="original_row_ids"):
        validate_split_manifest(sp, expected_n_rows=80, expected_original_row_ids=shifted_live_ids)

    with pytest.raises(ValueError, match="original_row_ids"):
        build_holdout_bundle("pol", 44122, X_df, y_s, sp, {"split": {"missing_policy": "none"}, "datasets": {}}, expected_original_row_ids=shifted_live_ids)


def test_f1_recomputed_valid_split_id_mismatching_freeze_manifest_rejected(tmp_path: Path, repo_config) -> None:
    _, _, sp, _ = _make_full_split_payload(n_rows=80)
    cfg = copy.deepcopy(repo_config)
    cfg["frozen"] = True
    cfg["models"]["selected"] = {
        "pol": {
            "xgboost": dict(cfg["models"]["xgboost_candidates"][0]),
            "mlp": dict(cfg["models"]["mlp_candidates"][0]),
        }
    }
    freeze_path, split_path, env_meta = _setup_git_frozen_repo(tmp_path, cfg, sp)

    # Create a different valid split (different seed) with recomputed split_id
    _, _, sp2, _ = _make_full_split_payload(n_rows=80, train_cap=40)
    assert sp2["split_id"] != sp["split_id"]
    sp2["processed_snapshot_sha256"] = sp["processed_snapshot_sha256"]
    sp2["snapshot_sha256"] = sp["snapshot_sha256"]
    split_path.write_text(json.dumps(sp2, indent=2), encoding="utf-8")

    with pytest.raises(ValueError, match="Split ID mismatch"):
        config_mod.validate_freeze_manifest(freeze_path, cfg, ["pol"], [42], env_meta, repo_root=tmp_path)


def test_f1_run_final_blocks_invalid_split_before_any_training_or_evaluation(
    monkeypatch, tmp_path: Path, repo_config
) -> None:
    X_df, y_s, sp, orig_ids = _make_full_split_payload(n_rows=80, train_cap=10000)
    cfg = copy.deepcopy(repo_config)
    cfg["frozen"] = True
    cfg["paths"] = {
        "data_cache": str(tmp_path / "cache"),
        "manifests_dir": str(tmp_path / "results" / "manifests"),
        "pilot_dir": str(tmp_path / "results" / "pilot"),
        "tuning_dir": str(tmp_path / "results" / "tuning"),
        "raw_dir": str(tmp_path / "results" / "raw"),
        "selected_features_dir": str(tmp_path / "results" / "selected_features"),
        "summary_dir": str(tmp_path / "results" / "summary"),
        "figures_dir": str(tmp_path / "results" / "figures"),
    }
    cfg["models"]["selected"] = {
        "pol": {
            "xgboost": dict(cfg["models"]["xgboost_candidates"][0]),
            "mlp": dict(cfg["models"]["mlp_candidates"][0]),
        }
    }
    freeze_path, split_path, _ = _setup_git_frozen_repo(tmp_path, cfg, sp)

    # Spy on all trainers, selectors, and evaluator
    model_calls: list[str] = []
    monkeypatch.setattr(runner_mod, "train_xgboost", lambda *a, **kw: model_calls.append("xgb"))
    monkeypatch.setattr(runner_mod, "train_mlp", lambda *a, **kw: model_calls.append("mlp"))
    monkeypatch.setattr(runner_mod, "select_rf_features", lambda *a, **kw: model_calls.append("rf"))
    monkeypatch.setattr(runner_mod, "evaluate_model", lambda *a, **kw: model_calls.append("eval"))
    monkeypatch.setattr(
        runner_mod,
        "fetch_openml_dataset",
        lambda openml_id, cache_dir: (X_df.copy(), y_s.copy(), {"openml_id": openml_id}),
    )

    # Corrupt split on disk while preserving split_id
    tampered = copy.deepcopy(sp)
    leak_idx = tampered["train_used_indices"][0]
    tampered["test_indices"] = sorted([leak_idx] + tampered["test_indices"][1:])
    tampered["test_original_row_ids"] = [orig_ids[i] for i in tampered["test_indices"]]
    split_path.write_text(json.dumps(tampered, indent=2), encoding="utf-8")

    with pytest.raises(ValueError, match="overlap"):
        runner_mod.run_final(
            cfg=cfg,
            freeze_manifest_path=freeze_path,
            device="cpu",
            dataset="pol",
            seed=42,
            resume=False,
            repo_root=tmp_path,
        )
    assert model_calls == []


# ==============================================================================
# F2 — Core Analyzer Completeness & Reporting Regression Tests (10+ Cases)
# ==============================================================================


def _write_synthetic_final_record(
    raw_dir: Path,
    *,
    run_id: str,
    exp: str,
    ds: str,
    model: str,
    cond: str,
    seed: int,
    test_acc: float,
    d0: int = 26,
    config_id: str = "cfg_frozen123",
    split_id: str = "split_pol",
    snapshot_id: str = "snap_pol",
    git_commit: str = "commit_abc",
    env_id: str = "env_cpu_a",
    phase: str = "final",
    status: str = "success",
) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    dn = {"N0": 0, "N25": 7, "N50": 13, "N100": 26}[cond]
    k = 19 if exp == "E1" and model in ("rf_filter", "random_selection") else (d0 if exp == "E2" and model in ("rf_filter", "random_selection") else d0 + dn)
    row = {
        "run_id": run_id,
        "experiment": exp,
        "dataset": ds,
        "openml_id": 44122,
        "model": model,
        "condition": cond,
        "noise_ratio": {"N0": 0.0, "N25": 0.25, "N50": 0.50, "N100": 1.0}[cond],
        "n_original_features": d0,
        "n_noise_features": dn,
        "n_selected_features": k,
        "n_train": 1000,
        "repeat_seed": seed,
        "split_seed": 42,
        "subsample_seed": 43,
        "noise_seed": "NA" if dn == 0 else "tr=1;val=2;te=3",
        "model_seed": 999,
        "selector_seed": None if model in ("xgboost", "mlp") else 888,
        "split_id": split_id,
        "val_accuracy": test_acc,
        "val_macro_f1": test_acc,
        "test_accuracy": None if phase == "pilot" else test_acc,
        "test_macro_f1": None if phase == "pilot" else test_acc,
        "test_roc_auc": None if phase == "pilot" else 0.90,
        "selector_time": 0.5 if model == "rf_filter" else 0.0,
        "train_time": 1.5,
        "total_fit_time": 2.0 if model == "rf_filter" else 1.5,
        "epochs_run": 10,
        "best_epoch": 5,
        "n_params": 100,
        "selected_original_count": min(d0, k),
        "selected_noise_count": max(0, k - min(d0, k)),
        "config_id": config_id,
        "git_commit": git_commit,
        "environment_id": env_id,
        "device": "cpu",
        "status": status,
        "notes": "synthetic",
    }
    meta = {
        "phase": phase,
        "status": status,
        "scientific_cell_key": f"cell_{exp}_{ds}_{cond}_{model}_{seed}",
        "execution_key": f"exec_{run_id}",
        "attempt_id": 1,
        "dataset_snapshot_id": snapshot_id,
        "actual_noise_ratio": dn / d0,
        "cpu_threads": 4,
    }
    write_run_record_atomic(raw_dir / f"{run_id}.csv", raw_dir / f"{run_id}.meta.json", row, meta, phase=phase)


def _write_single_ds_manifest(tmp_path: Path, seeds: list[int]) -> Path:
    manifest_path = tmp_path / "freeze_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "config_id": "cfg_frozen123",
                "approved_datasets": ["pol"],
                "approved_seeds": seeds,
                "approved_environments": ["env_cpu_a"],
                "dataset_snapshots": {"pol": "snap_pol"},
                "split_ids": {"pol": "split_pol"},
                "git_commit": "commit_abc",
            }
        ),
        encoding="utf-8",
    )
    return manifest_path


def _capture_axes(monkeypatch) -> list[matplotlib.axes.Axes]:
    captured: list[matplotlib.axes.Axes] = []
    orig_subplots = plt.subplots

    def spy_subplots(*args, **kwargs):
        fig, ax = orig_subplots(*args, **kwargs)
        if isinstance(ax, np.ndarray):
            captured.extend(ax.ravel().tolist())
        elif isinstance(ax, list):
            captured.extend(ax)
        else:
            captured.append(ax)
        return fig, ax

    monkeypatch.setattr(analyze_results.plt, "subplots", spy_subplots)
    return captured


def test_f2_zero_valid_is_na_not_zero_accuracy_and_one_valid_is_na_not_zero_sd(
    monkeypatch, tmp_path: Path
) -> None:
    """F2 core cases: n_valid=0 -> NA (never Acc=0); n_valid=1 -> SD=NA (no errorbar); genuine 0.0 Acc & 0.0 SD rendered."""
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "out"
    manifest_path = _write_single_ds_manifest(tmp_path, [42, 21, 84])

    for cell in enumerate_unique_cells(["pol"], [42, 21, 84]):
        exp, model, cond, seed = cell["experiment"], cell["model"], cell["condition"], int(cell["repeat_seed"])
        # E1 rf_filter: 0 valid runs (n_valid=0 -> NA)
        if exp == "E1" and model == "rf_filter":
            continue
        # E1 random_selection: 1 valid run (n_valid=1 -> SD=NA)
        if exp == "E1" and model == "random_selection" and seed != 42:
            continue
        # E1 mlp aliases E2/N0 mlp -> genuine Accuracy=0.0, SD=0.0 across 3 seeds!
        if exp == "E2" and cond == "N0" and model == "mlp":
            acc = 0.0
        # E1 xgboost aliases E2/N0 xgboost -> genuine Accuracy=0.75, SD=0.0 across 3 seeds!
        elif exp == "E2" and cond == "N0" and model == "xgboost":
            acc = 0.75
        else:
            acc = 0.80
        _write_synthetic_final_record(
            raw_dir,
            run_id=f"pol_{exp}_{model}_{cond}_seed{seed}",
            exp=exp,
            ds="pol",
            model=model,
            cond=cond,
            seed=seed,
            test_acc=acc,
        )

    captured_axes = _capture_axes(monkeypatch)
    res = analyze_results.analyze_final_results(manifest_path, raw_dir, out_dir)
    assert res["is_complete"] is False
    assert res["audit_status"] == "INCOMPLETE_OR_CONFLICTED_MATRIX"

    # CSV verification
    with (out_dir / "summary" / "summary_e1.csv").open("r", encoding="utf-8") as f:
        e1 = {r["model"]: r for r in csv.DictReader(f)}

    assert e1["rf_filter"]["n_valid"] == "0"
    assert e1["rf_filter"]["test_accuracy_mean"] == "NA"  # serialized None -> NA, NOT 0.0
    assert e1["rf_filter"]["test_accuracy_sd"] == "NA"

    assert e1["random_selection"]["n_valid"] == "1"
    assert float(e1["random_selection"]["test_accuracy_mean"]) == pytest.approx(0.80)
    assert e1["random_selection"]["test_accuracy_sd"] == "NA"  # n_valid=1 -> SD=NA, NOT 0.0

    assert e1["mlp"]["n_valid"] == "3"
    assert float(e1["mlp"]["test_accuracy_mean"]) == pytest.approx(0.0)
    assert float(e1["mlp"]["test_accuracy_sd"]) == pytest.approx(0.0)

    assert e1["xgboost"]["n_valid"] == "3"
    assert float(e1["xgboost"]["test_accuracy_mean"]) == pytest.approx(0.75)
    assert float(e1["xgboost"]["test_accuracy_sd"]) == pytest.approx(0.0)

    # Matplotlib inspection on Figure 1 (captured_axes[0]):
    # Real bars drawn for xgboost (0.75), mlp (0.0), random_selection (0.80) = 3 patches; ZERO bars drawn for rf_filter (n_valid=0)!
    fig1_ax = captured_axes[0]
    heights = sorted([float(p.get_height()) for p in fig1_ax.patches])
    assert len(heights) == 3
    assert heights == pytest.approx([0.0, 0.75, 0.80])

    # Errorbar containers: ONLY xgboost and mlp (2 ErrorbarContainers, both genuine SD=0.0); random_selection (n_valid=1) has NO errorbar!
    from matplotlib.container import ErrorbarContainer

    err_containers = [c for c in fig1_ax.containers if isinstance(c, ErrorbarContainer)]
    assert len(err_containers) == 2

    texts = [t.get_text() for t in fig1_ax.texts]
    assert any("NA\n(0/3)" in t for t in texts)
    assert any("1/3\nSD=NA" in t for t in texts)
    assert "INCOMPLETE MATRIX — DIAGNOSTIC ONLY" in fig1_ax.get_title()


def test_f2_empty_e2_n0_does_not_impute_zero_drop(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "out"
    manifest_path = _write_single_ds_manifest(tmp_path, [42, 21, 84])
    # Only populate seed 42 of E1 xgboost; leave E2 completely empty
    _write_synthetic_final_record(
        raw_dir, run_id="pol_E1_xgboost_N0_seed42", exp="E1", ds="pol", model="xgboost", cond="N0", seed=42, test_acc=0.8
    )
    res = analyze_results.analyze_final_results(manifest_path, raw_dir, out_dir)
    assert res["is_complete"] is False
    with (out_dir / "summary" / "summary_e2.csv").open("r", encoding="utf-8") as f:
        e2_n0_rows = [r for r in csv.DictReader(f) if r["condition"] == "N0"]
    assert all(
        r["n_valid"] == "0" and r["abs_drop_pp_mean"] == "NA" and r["rel_drop_pct_mean"] == "NA"
        for r in e2_n0_rows
    )


def test_f2_missing_unique_and_missing_alias_source_fail_completeness(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "out"
    manifest_path = _write_single_ds_manifest(tmp_path, [42])
    for cell in enumerate_unique_cells(["pol"], [42]):
        # Omit E2/N0 mlp -> triggers missing_unique_cell AND missing_alias_source for E1/N0 xgboost, E2/N0 rf_filter & random_selection
        if cell["experiment"] == "E2" and cell["condition"] == "N0" and cell["model"] == "mlp":
            continue
        _write_synthetic_final_record(
            raw_dir,
            run_id=f"pol_{cell['experiment']}_{cell['model']}_{cell['condition']}_seed42",
            exp=cell["experiment"],
            ds="pol",
            model=cell["model"],
            cond=cell["condition"],
            seed=42,
            test_acc=0.85,
        )

    exit_code = analyze_results.main(
        ["--freeze-manifest", str(manifest_path), "--raw-dir", str(raw_dir), "--out-dir", str(out_dir)]
    )
    assert exit_code == 1
    with (out_dir / "summary" / "missing_and_conflicts_report.csv").open("r", encoding="utf-8") as f:
        issue_types = {r["issue_type"] for r in csv.DictReader(f)}
    assert "missing_unique_cell" in issue_types
    assert "missing_alias_source" in issue_types
    assert (out_dir / "figures" / "fig1_e1_clean_comparison.png").exists()


def test_f2_unresolved_duplicate_conflict_returns_nonzero_exit(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "out"
    manifest_path = _write_single_ds_manifest(tmp_path, [42])
    for cell in enumerate_unique_cells(["pol"], [42]):
        _write_synthetic_final_record(
            raw_dir,
            run_id=f"pol_{cell['experiment']}_{cell['model']}_{cell['condition']}_seed42__a01",
            exp=cell["experiment"],
            ds="pol",
            model=cell["model"],
            cond=cell["condition"],
            seed=42,
            test_acc=0.88,
        )
    # Add duplicate same-env record for E2/N0 mlp -> all 16 unique exist, yet unresolved conflict!
    _write_synthetic_final_record(
        raw_dir,
        run_id="pol_E2_mlp_N0_seed42__a02",
        exp="E2",
        ds="pol",
        model="mlp",
        cond="N0",
        seed=42,
        test_acc=0.84,
    )
    exit_code = analyze_results.main(
        ["--freeze-manifest", str(manifest_path), "--raw-dir", str(raw_dir), "--out-dir", str(out_dir)]
    )
    assert exit_code == 1
    with (out_dir / "summary" / "missing_and_conflicts_report.csv").open("r", encoding="utf-8") as f:
        assert any(r["issue_type"] == "same_environment_duplicate" for r in csv.DictReader(f))


def test_f2_complete_matrix_returns_zero_even_with_quarantined_pilot_and_partial_flag(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "out"
    manifest_path = _write_single_ds_manifest(tmp_path, [42, 21])
    for cell in enumerate_unique_cells(["pol"], [42, 21]):
        _write_synthetic_final_record(
            raw_dir,
            run_id=f"pol_{cell['experiment']}_{cell['model']}_{cell['condition']}_seed{cell['repeat_seed']}",
            exp=cell["experiment"],
            ds="pol",
            model=cell["model"],
            cond=cell["condition"],
            seed=int(cell["repeat_seed"]),
            test_acc=0.85,
        )
    # Quarantined pilot file must not block complete matrix
    _write_synthetic_final_record(
        raw_dir,
        run_id="pol_E2_mlp_N0_seed42_pilot_intruder",
        exp="E2",
        ds="pol",
        model="mlp",
        cond="N0",
        seed=42,
        test_acc=0.10,
        phase="pilot",
    )

    exit_code = analyze_results.main(
        ["--freeze-manifest", str(manifest_path), "--raw-dir", str(raw_dir), "--out-dir", str(out_dir)]
    )
    assert exit_code == 0

    # Valid --pilot-summary workflow still returns 0
    pilot_csv = tmp_path / "pilot.csv"
    with pilot_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "condition", "val_accuracy"])
        w.writeheader()
        for m in ("xgboost", "mlp", "rf_filter", "random_selection"):
            w.writerow({"model": m, "condition": "N0", "val_accuracy": 0.9})
            w.writerow({"model": m, "condition": "N100", "val_accuracy": 0.85})
    assert analyze_results.main(["--pilot-summary", str(pilot_csv), "--out-dir", str(tmp_path / "pilot_out")]) == 0

    # Explicit --allow-incomplete allows diagnostic partial batch run to exit 0
    raw_partial = tmp_path / "raw_partial"
    _write_synthetic_final_record(
        raw_partial, run_id="pol_E2_mlp_N0_seed42", exp="E2", ds="pol", model="mlp", cond="N0", seed=42, test_acc=0.9
    )
    assert (
        analyze_results.main(["--freeze-manifest", str(manifest_path), "--raw-dir", str(raw_partial), "--out-dir", str(tmp_path / "partial_fail")])
        == 1
    )
    assert (
        analyze_results.main(["--freeze-manifest", str(manifest_path), "--raw-dir", str(raw_partial), "--out-dir", str(tmp_path / "partial_ok"), "--allow-incomplete"])
        == 0
    )
