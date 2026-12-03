"""Tests for X2b.1 & X2b.1-R: D12 tie-break, F1-F6 remediation, fail-closed guards, strict audit, portable resume, and batch exit status."""

from __future__ import annotations

import copy
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

import run_extension as run_ext_cli
import src.data as data_mod
import src.ext_runner as ext_runner_mod
from analyze_extension import analyze_block_a_results
from src.config import collect_environment_metadata, compute_config_sha256, load_config
from src.data import (
    build_holdout_bundle,
    build_training_bundle,
    compute_dataframe_snapshot_sha256,
    create_fixed_splits,
    encode_binary_target,
)
from src.ext_config import (
    build_block_a_freeze_scope,
    collect_block_a_dependency_fingerprints,
    generate_extension_freeze_manifest,
    load_extension_config,
    resolve_default_external_core_backup,
)
from src.preprocessing import preprocess_training_bundle, transform_features
from src.runner import select_best_tuning_candidate
from src.storage import CANONICAL_CSV_COLUMNS, write_csv_atomic, write_json_atomic


def _make_synthetic_dataset(seed_offset: int, n_rows: int, n_features: int):
    import pandas as pd

    rng = np.random.default_rng(1000 + seed_offset)
    X = rng.normal(0.0, 1.0, size=(n_rows, n_features))
    logits = 1.4 * X[:, 0] - 0.9 * X[:, 1] + 0.4 * X[:, 2]
    y = (logits > 0.0).astype(np.int64)
    cols = [f"f_{i}" for i in range(n_features)]
    return pd.DataFrame(X, columns=cols), pd.Series(y, name="label")


def _prepare_temp_block_a_repo(tmp_path: Path) -> dict:
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test Lead"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "lead@example.com"], cwd=tmp_path, check=True, capture_output=True)
    (tmp_path / ".gitignore").write_text("results/\ndata/cache/\n", encoding="utf-8")
    (tmp_path / "src_stub.py").write_text("version = 1\n", encoding="utf-8")

    real_core_cfg = load_config("configs/experiment.yaml")
    (tmp_path / "configs").mkdir(parents=True, exist_ok=True)
    (tmp_path / "configs" / "experiment.yaml").write_text(
        Path("configs/experiment.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )

    real_ext_cfg = load_extension_config("configs/extension_a.yaml")
    cfg = copy.deepcopy(real_ext_cfg)
    cfg["frozen"] = True
    cfg["core_reference"]["expected_core_config_sha256"] = compute_config_sha256(real_core_cfg)
    cfg["selection"]["rf_final"]["n_estimators"] = 10
    cfg["selection"]["rf_pilot"]["n_estimators"] = 10
    cfg["models"]["mlp_training"]["max_epochs"] = 2
    cfg["models"]["mlp_training"]["patience"] = 1

    for ds_name in ("eye_movements", "house_16H"):
        cfg["models"]["selected"][ds_name]["xgboost"]["n_estimators"] = 5
        cfg["models"]["selected"][ds_name]["mlp"]["hidden_dims"] = [16, 8]

    manifests_dir = tmp_path / "results" / "extended" / "a" / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    (tmp_path / "data" / "cache").mkdir(parents=True, exist_ok=True)

    contexts: dict[str, dict] = {}
    raw_frames: dict[str, tuple] = {}
    for idx, (ds_name, openml_id, n_feat) in enumerate((("eye_movements", 44130, 20), ("house_16H", 44123, 16))):
        X_df, y_series = _make_synthetic_dataset(idx, n_rows=180, n_features=n_feat)
        y_enc, _ = encode_binary_target(y_series)
        snap = compute_dataframe_snapshot_sha256(X_df, y_series)
        sp = create_fixed_splits(y_enc, train_cap=10000, split_seed=42, subsample_seed=43)
        sp_payload = {
            "dataset": ds_name,
            "openml_id": openml_id,
            "raw_snapshot_sha256": snap,
            "processed_snapshot_sha256": snap,
            "snapshot_sha256": snap,
            "duplicate_policy": cfg["datasets"][ds_name]["duplicate_policy"],
            "n_rows_raw": 180,
            "n_rows_processed": 180,
            "n_rows_dropped": 0,
            **sp,
        }
        (manifests_dir / f"split_{ds_name}.json").write_text(json.dumps(sp_payload), encoding="utf-8")
        pf_payload = {
            "dataset": ds_name,
            "openml": {"openml_id": openml_id, "openml_version": "synthetic"},
            "raw_snapshot_sha256": snap,
            "processed_snapshot_sha256": snap,
            "n_samples_raw": 180,
            "n_samples": 180,
            "n_features": n_feat,
            "splits": {"split_id": sp["split_id"], "counts": sp["counts"]},
        }
        (manifests_dir / f"preflight_{ds_name}.json").write_text(json.dumps(pf_payload), encoding="utf-8")

        bundle = build_training_bundle(ds_name, openml_id, X_df, y_series, sp_payload, cfg)
        holdout = build_holdout_bundle(ds_name, openml_id, X_df, y_series, sp_payload, cfg)
        tx_bundle, fitted_prep = preprocess_training_bundle(bundle, cfg)
        X_test_tx = transform_features(fitted_prep, holdout.X_test)
        contexts[ds_name] = {
            "tx_bundle": tx_bundle,
            "X_test_tx": X_test_tx,
            "y_test": holdout.y_test,
            "provenance": {
                "dataset": ds_name,
                "raw_snapshot_sha256": snap,
                "processed_snapshot_sha256": snap,
            },
        }
        raw_frames[ds_name] = (X_df, y_series, {"openml_id": openml_id, "openml_version": "synthetic"})

    env_meta = collect_environment_metadata(device="cpu", cpu_threads=4, repo_root=tmp_path)
    cfg["execution"]["approved_environments"] = [env_meta["environment_id"]]
    (tmp_path / "configs" / "extension_a.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    subprocess.run(
        ["git", "add", ".gitignore", "src_stub.py", "configs/experiment.yaml", "configs/extension_a.yaml"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    subprocess.run(["git", "commit", "-m", "frozen block a"], cwd=tmp_path, check=True, capture_output=True)
    env_meta = collect_environment_metadata(device="cpu", cpu_threads=4, repo_root=tmp_path)
    scope = build_block_a_freeze_scope(cfg)
    deps = collect_block_a_dependency_fingerprints(cfg, repo_root=tmp_path)
    manifest = generate_extension_freeze_manifest(
        cfg=cfg,
        approved_environments=[env_meta["environment_id"]],
        decisions_approval_ref="docs/EXTENSION_DECISIONS.md#FREEZE-A",
        approved_by_human="Technical Lead",
        dependency_fingerprints=deps,
        scope_payload=scope,
        repo_root=tmp_path,
    )
    manifest_path = manifests_dir / "freeze_manifest_a.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {
        "cfg": cfg,
        "manifest": manifest,
        "manifest_path": manifest_path,
        "env_meta": env_meta,
        "contexts": contexts,
        "raw_frames": raw_frames,
        "scope": scope,
        "deps": deps,
    }


def test_d12_tie_break_ignores_roc_auc_uses_val_loss_then_index() -> None:
    ext_cfg = load_extension_config("configs/extension_a.yaml")
    core_cfg = load_config("configs/experiment.yaml")
    expected_d12 = ["val_accuracy_desc", "val_macro_f1_desc", "val_loss_asc", "candidate_index_asc"]
    assert ext_cfg["models"]["tuning_tie_break"] == expected_d12
    assert core_cfg["models"]["tuning_tie_break"] == expected_d12

    records = [
        {
            "candidate_id": "cand_roc_high_loss_worse",
            "candidate_index": 0,
            "val_accuracy": 0.88,
            "val_macro_f1": 0.88,
            "val_roc_auc": 0.99,
            "val_loss": 0.40,
            "status": "success",
        },
        {
            "candidate_id": "cand_roc_low_loss_better",
            "candidate_index": 1,
            "val_accuracy": 0.88,
            "val_macro_f1": 0.88,
            "val_roc_auc": 0.75,
            "val_loss": 0.25,
            "status": "success",
        },
    ]
    assert select_best_tuning_candidate(records)["candidate_id"] == "cand_roc_low_loss_better"

    idx_tie = [
        {
            "candidate_id": "later_idx",
            "candidate_index": 3,
            "val_accuracy": 0.88,
            "val_macro_f1": 0.88,
            "val_roc_auc": 0.99,
            "val_loss": 0.25,
            "status": "success",
        },
        {
            "candidate_id": "earlier_idx",
            "candidate_index": 1,
            "val_accuracy": 0.88,
            "val_macro_f1": 0.88,
            "val_roc_auc": 0.70,
            "val_loss": 0.25,
            "status": "success",
        },
    ]
    assert select_best_tuning_candidate(idx_tie)["candidate_id"] == "earlier_idx"


def test_block_a_final_fail_closed_guards_and_historical_cannot_authorize(
    monkeypatch, tmp_path: Path
) -> None:
    setup = _prepare_temp_block_a_repo(tmp_path)
    cfg = setup["cfg"]
    manifest = setup["manifest"]
    manifest_path = setup["manifest_path"]

    def forbid_data_or_holdout(*args, **kwargs):
        raise AssertionError("Fail-closed guard failed: dataset/holdout was accessed on invalid state!")

    monkeypatch.setattr(data_mod, "build_holdout_bundle", forbid_data_or_holdout)

    with pytest.raises(ValueError, match="Historical manifest verification cannot authorize"):
        ext_runner_mod.run_block_a_final(
            cfg=cfg, freeze_manifest_path=manifest_path, device="cpu", run_all=True,
            validation_mode="historical", dataset_context_loader_fn=forbid_data_or_holdout, repo_root=tmp_path,
        )

    with pytest.raises(FileNotFoundError):
        ext_runner_mod.run_block_a_final(
            cfg=cfg, freeze_manifest_path=tmp_path / "results" / "extended" / "a" / "manifests" / "missing.json",
            device="cpu", run_all=True, dataset_context_loader_fn=forbid_data_or_holdout, repo_root=tmp_path,
        )

    bad_json = tmp_path / "results" / "extended" / "a" / "manifests" / "corrupt.json"
    bad_json.write_text("{not-json", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSON"):
        ext_runner_mod.run_block_a_final(
            cfg=cfg, freeze_manifest_path=bad_json, device="cpu", run_all=True,
            dataset_context_loader_fn=forbid_data_or_holdout, repo_root=tmp_path,
        )

    core_m = tmp_path / "results" / "extended" / "a" / "manifests" / "core_like.json"
    core_m.write_text(json.dumps({"config_sha256": compute_config_sha256(cfg), "approved_by_human": "Lead"}), encoding="utf-8")
    with pytest.raises(ValueError, match="non-extension"):
        ext_runner_mod.run_block_a_final(
            cfg=cfg, freeze_manifest_path=core_m, device="cpu", run_all=True,
            dataset_context_loader_fn=forbid_data_or_holdout, repo_root=tmp_path,
        )

    unfrozen = copy.deepcopy(cfg)
    unfrozen["frozen"] = False
    with pytest.raises(ValueError, match="config_sha256|frozen=False"):
        ext_runner_mod.run_block_a_final(
            cfg=unfrozen, freeze_manifest_path=manifest_path, device="cpu", run_all=True,
            dataset_context_loader_fn=forbid_data_or_holdout, repo_root=tmp_path,
        )

    with pytest.raises(ValueError, match="outside approved"):
        ext_runner_mod.run_block_a_final(
            cfg=cfg, freeze_manifest_path=manifest_path, device="cpu", dataset="pol", seed=42,
            dataset_context_loader_fn=forbid_data_or_holdout, repo_root=tmp_path,
        )
    with pytest.raises(ValueError, match="outside approved"):
        ext_runner_mod.run_block_a_final(
            cfg=cfg, freeze_manifest_path=manifest_path, device="cpu", dataset="eye_movements", seed=999,
            dataset_context_loader_fn=forbid_data_or_holdout, repo_root=tmp_path,
        )

    bad_env_m = copy.deepcopy(manifest)
    bad_env_m["approved_environments"] = ["env_other"]
    p_env = tmp_path / "results" / "extended" / "a" / "manifests" / "bad_env.json"
    p_env.write_text(json.dumps(bad_env_m), encoding="utf-8")
    with pytest.raises(ValueError, match="approved_environments"):
        ext_runner_mod.run_block_a_final(
            cfg=cfg, freeze_manifest_path=p_env, device="cpu", run_all=True,
            dataset_context_loader_fn=forbid_data_or_holdout, repo_root=tmp_path,
        )

    bad_app_m = copy.deepcopy(manifest)
    bad_app_m["approved_by_human"] = "PENDING"
    p_app = tmp_path / "results" / "extended" / "a" / "manifests" / "bad_app.json"
    p_app.write_text(json.dumps(bad_app_m), encoding="utf-8")
    with pytest.raises(ValueError, match="human approval"):
        ext_runner_mod.run_block_a_final(
            cfg=cfg, freeze_manifest_path=p_app, device="cpu", run_all=True,
            dataset_context_loader_fn=forbid_data_or_holdout, repo_root=tmp_path,
        )

    (tmp_path / "src_stub.py").write_text("version = 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="dirty"):
        ext_runner_mod.run_block_a_final(
            cfg=cfg, freeze_manifest_path=manifest_path, device="cpu", run_all=True,
            dataset_context_loader_fn=forbid_data_or_holdout, repo_root=tmp_path,
        )
    subprocess.run(["git", "add", "src_stub.py"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "advance head"], cwd=tmp_path, check=True, capture_output=True)
    with pytest.raises(ValueError, match="Live HEAD commit mismatch"):
        ext_runner_mod.run_block_a_final(
            cfg=cfg, freeze_manifest_path=manifest_path, device="cpu", run_all=True,
            dataset_context_loader_fn=forbid_data_or_holdout, repo_root=tmp_path,
        )

    unfrozen_cfg = copy.deepcopy(cfg)
    unfrozen_cfg["frozen"] = False
    unfrozen_cfg_path = tmp_path / "unfrozen_extension_a.yaml"
    unfrozen_cfg_path.write_text(__import__("yaml").safe_dump(unfrozen_cfg, sort_keys=False), encoding="utf-8")
    blocked_out = tmp_path / "should_not_exist_freeze_a.json"
    for cli_args in (
        [
            sys.executable,
            "run_extension.py",
            "--block",
            "a",
            "--config",
            str(unfrozen_cfg_path),
            "--generate-freeze-manifest",
            "--approved-by",
            "Lead",
            "--decisions-ref",
            "DEC#FREEZE-A",
            "--out",
            str(blocked_out),
        ],
        [sys.executable, "run_extension.py", "--block", "a", "--final", "--all"],
    ):
        proc = subprocess.run(cli_args, capture_output=True, text=True, check=False)
        assert proc.returncode == 2
    assert not blocked_out.exists()


def test_f1_split_and_dataset_integrity_fail_closed(monkeypatch, tmp_path: Path) -> None:
    setup = _prepare_temp_block_a_repo(tmp_path)
    cfg = setup["cfg"]
    manifest_path = setup["manifest_path"]
    raw_frames = setup["raw_frames"]
    manifests_dir = tmp_path / "results" / "extended" / "a" / "manifests"

    def forbid_holdout(*args, **kwargs):
        raise AssertionError("Holdout built despite F1 split/raw integrity mismatch!")

    monkeypatch.setattr(ext_runner_mod, "build_holdout_bundle", forbid_holdout)

    # Case A: Modify train_used_indices & val_indices while preserving split_id!
    sp_eye_path = manifests_dir / "split_eye_movements.json"
    orig_sp_text = sp_eye_path.read_text(encoding="utf-8")
    sp_tampered = json.loads(orig_sp_text)
    sp_tampered["train_used_indices"][0], sp_tampered["val_indices"][0] = (
        sp_tampered["val_indices"][0],
        sp_tampered["train_used_indices"][0],
    )
    sp_tampered["train_used_indices"].sort()
    sp_tampered["val_indices"].sort()
    sp_eye_path.write_text(json.dumps(sp_tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="canonical split_id mismatch|overlap|mapping"):
        ext_runner_mod.run_block_a_final(
            cfg=cfg, freeze_manifest_path=manifest_path, device="cpu",
            dataset="eye_movements", seed=42, repo_root=tmp_path,
        )

    # Case B: Modify split manifest file bytes after freeze (without changing split_id/counts)
    sp_eye_parsed = json.loads(orig_sp_text)
    sp_eye_path.write_text(json.dumps(sp_eye_parsed, indent=4), encoding="utf-8")
    with pytest.raises(ValueError, match="Dependency fingerprint mismatch for 'split_manifest_sha256'"):
        ext_runner_mod.run_block_a_final(
            cfg=cfg, freeze_manifest_path=manifest_path, device="cpu",
            dataset="eye_movements", seed=42, repo_root=tmp_path,
        )
    sp_eye_path.write_text(orig_sp_text, encoding="utf-8")

    # Case C: Change raw dataset while keeping processed_snapshot_sha256 identical (add exact duplicate row on house_16H)
    X_house, y_house, h_meta = raw_frames["house_16H"]
    X_dup = X_house.iloc[list(range(len(X_house))) + [0]].reset_index(drop=True)
    y_dup = y_house.iloc[list(range(len(y_house))) + [0]].reset_index(drop=True)
    monkeypatch.setattr(ext_runner_mod, "fetch_openml_dataset", lambda openml_id, cache_dir: (X_dup, y_dup, h_meta))
    with pytest.raises(ValueError, match="Actual raw_snapshot_sha256 mismatch"):
        ext_runner_mod.run_block_a_final(
            cfg=cfg, freeze_manifest_path=manifest_path, device="cpu",
            dataset="house_16H", seed=42, repo_root=tmp_path,
        )


def test_f2_missing_core_config_fails_closed(tmp_path: Path) -> None:
    setup = _prepare_temp_block_a_repo(tmp_path)
    cfg = setup["cfg"]
    manifest_path = setup["manifest_path"]
    (tmp_path / "configs" / "experiment.yaml").unlink()

    with pytest.raises(FileNotFoundError, match="Immutable core config not found"):
        collect_block_a_dependency_fingerprints(cfg, repo_root=tmp_path)

    with pytest.raises(FileNotFoundError, match="Immutable core config not found"):
        ext_runner_mod.run_block_a_final(
            cfg=cfg, freeze_manifest_path=manifest_path, device="cpu", run_all=True, repo_root=tmp_path,
        )


def test_f3_batch_authorization_distinction_and_partial_batch_log(tmp_path: Path) -> None:
    setup = _prepare_temp_block_a_repo(tmp_path)
    cfg = setup["cfg"]
    manifest_path = setup["manifest_path"]
    contexts = setup["contexts"]

    batch1_out = ext_runner_mod.run_block_a_final(
        cfg=cfg,
        freeze_manifest_path=manifest_path,
        device="cpu",
        seed=42,
        batch_id="batch1_seed42",
        batch_auth_ref="X2b_Batch1_Seed42_Only",
        dataset_context_loader_fn=lambda ds_name, c: contexts[ds_name],
        repo_root=tmp_path,
    )
    assert batch1_out["batch_complete"] is True
    s = batch1_out["summary"]
    assert s["expected_cells"] == 32
    assert s["successful_new_runs"] == 32
    assert s["valid_resumed_runs"] == 0
    assert s["failed_or_incomplete_cells"] == 0
    assert s["frozen_scientific_scope"]["repeat_seeds"] == [42, 21, 84]
    assert s["authorized_execution_batch"]["requested_seeds"] == [42]
    assert s["authorized_execution_batch"]["batch_id"] == "batch1_seed42"
    assert (tmp_path / batch1_out["batch_log_path"]).exists()

    # Freeze manifest stays intact for full 96-cell scope; analyzer MUST mark partial batch (NOT FULL_MATRIX_PASS)
    raw_dir = tmp_path / "results" / "extended" / "a" / "raw"
    assert len(list(raw_dir.glob("*_seed21_*.csv"))) == 0
    assert len(list(raw_dir.glob("*_seed84_*.csv"))) == 0
    audit = analyze_block_a_results(manifest_path, cfg, repo_root=tmp_path)
    assert audit["n_unique_records"] == 32
    assert audit["matrix_completeness"] == "PARTIAL"
    assert audit["audit_status"] == "PARTIAL_BATCH_VALID"


def test_block_a_synthetic_e2e_and_f4_strict_audit_and_f5_portable_resume(tmp_path: Path) -> None:
    setup = _prepare_temp_block_a_repo(tmp_path)
    cfg = setup["cfg"]
    manifest_path = setup["manifest_path"]
    contexts = setup["contexts"]

    rf_calls: list[dict] = []
    orig_rf = ext_runner_mod.select_rf_features

    def spy_rf(X_train, y_train, *, k, rf_config, seed):
        rf_calls.append({"n_rows": X_train.shape[0], "n_cols": X_train.shape[1], "k": k, "seed": seed})
        return orig_rf(X_train, y_train, k=k, rf_config=rf_config, seed=seed)

    full_out = ext_runner_mod.run_block_a_final(
        cfg=cfg,
        freeze_manifest_path=manifest_path,
        device="cpu",
        run_all=True,
        resume=False,
        validation_mode="live",
        batch_id="full_e2e",
        batch_auth_ref="synthetic_e2e",
        dataset_context_loader_fn=lambda ds_name, c: contexts[ds_name],
        rf_selector_fn=spy_rf,
        repo_root=tmp_path,
    )
    assert full_out["batch_complete"] is True
    assert len(full_out["results"]) == 96 and len(rf_calls) == 24

    raw_dir = tmp_path / "results" / "extended" / "a" / "raw"
    sel_dir = tmp_path / "results" / "extended" / "a" / "selected_features" / "final"
    assert len(list(raw_dir.glob("extA_*.csv"))) == 96
    sel_jsons = sorted(sel_dir.glob("extA_*.json"))
    assert len(sel_jsons) == 48

    # F5: verify all selected_features_path entries are clean repo-relative POSIX strings (zero absolute paths)
    for mp in sorted(raw_dir.glob("extA_*.meta.json")):
        meta = json.loads(mp.read_text(encoding="utf-8"))
        sfp = meta["selected_features_path"]
        if sfp is not None:
            assert sfp.startswith("results/extended/a/selected_features/final/")
            assert not Path(sfp).is_absolute() and ":" not in sfp

    # Idempotent resume skips all 96 cells with 0 fits & 0 __a02
    rf_calls.clear()
    resumed_out = ext_runner_mod.run_block_a_final(
        cfg=cfg,
        freeze_manifest_path=manifest_path,
        device="cpu",
        run_all=True,
        resume=True,
        validation_mode="live",
        dataset_context_loader_fn=lambda ds_name, c: contexts[ds_name],
        rf_selector_fn=spy_rf,
        repo_root=tmp_path,
    )
    assert len(rf_calls) == 0
    assert resumed_out["summary"]["valid_resumed_runs"] == 96
    assert resumed_out["summary"]["successful_new_runs"] == 0
    assert len(list(raw_dir.glob("*__a02.csv"))) == 0

    # F5 strict resume check: swap RF selected_features JSON top-k vs ranking and verify resume MUST re-run ONLY that cell!
    rf_meta_path = sorted(raw_dir.glob("extA_eye_movements_E2_rf_filter_N100_seed42__*.meta.json"))[0]
    rf_meta = json.loads(rf_meta_path.read_text(encoding="utf-8"))
    rf_sel_abs = tmp_path / rf_meta["selected_features_path"]
    orig_sel_bytes = rf_sel_abs.read_bytes()
    tampered_sel = json.loads(orig_sel_bytes.decode("utf-8"))
    tampered_sel["rf_ranking_indices"] = list(reversed(tampered_sel["rf_ranking_indices"]))
    rf_sel_abs.write_text(json.dumps(tampered_sel), encoding="utf-8")

    repair_out = ext_runner_mod.run_block_a_final(
        cfg=cfg,
        freeze_manifest_path=manifest_path,
        device="cpu",
        run_all=True,
        resume=True,
        validation_mode="live",
        dataset_context_loader_fn=lambda ds_name, c: contexts[ds_name],
        rf_selector_fn=spy_rf,
        repo_root=tmp_path,
    )
    assert repair_out["summary"]["valid_resumed_runs"] == 95
    assert repair_out["summary"]["successful_new_runs"] == 1
    assert len(rf_calls) == 1

    # Advance HEAD post-freeze -> FULL_MATRIX_PASS cleanly under historical mode (even before injecting F4 faults)
    (tmp_path / "src_stub.py").write_text("version = 2\n", encoding="utf-8")
    subprocess.run(["git", "add", "src_stub.py"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "post-freeze next block commit"], cwd=tmp_path, check=True, capture_output=True)

    # Note: remove the earlier __a01 with tampered_sel or repair_out kept __a02 valid and __a01 had invalid selection JSON,
    # so analyzer quarantines __a01 and accepts __a02 — restore __a01? Actually __a01's invalid selection JSON is a real blocking audit error unless removed;
    # let's restore orig_sel_bytes on __a01 AND remove __a02 so baseline audit shows FULL_MATRIX_PASS first!
    rf_sel_abs.write_bytes(orig_sel_bytes)
    for extra_a02 in raw_dir.glob("*__a02.*"):
        extra_a02.unlink()
    for extra_sel_a02 in sel_dir.glob("*__a02.json"):
        extra_sel_a02.unlink()

    clean_audit = analyze_block_a_results(manifest_path, cfg, repo_root=tmp_path)
    assert clean_audit["audit_status"] == "FULL_MATRIX_PASS"
    assert clean_audit["matrix_completeness"] == "COMPLETE"
    assert clean_audit["n_unique_records"] == 96
    assert clean_audit["n_rf_selector_fits"] == 24
    assert clean_audit["n_selected_feature_jsons"] == 48
    assert clean_audit["n_alias_rows"] == 24
    assert clean_audit["n_logical_rows"] == 120
    assert clean_audit["n_blocking_issues"] == 0

    # F4 negative audit tests: inject conflicting duplicate, unexpected cell, and corrupt noise_fingerprint -> MUST quarantine!
    target_meta_p = sorted(raw_dir.glob("extA_eye_movements_E2_mlp_N100_seed42__*.meta.json"))[0]
    target_csv_p = target_meta_p.with_name(target_meta_p.name[: -len(".meta.json")] + ".csv")
    base_csv = list(csv.DictReader(target_csv_p.open("r", encoding="utf-8")))[0]
    base_meta = json.loads(target_meta_p.read_text(encoding="utf-8"))

    # 1. Conflicting duplicate with different test_accuracy -> ENTIRE cell excluded
    c_row = dict(base_csv, run_id=base_csv["run_id"].replace("__a01", "__a02"), test_accuracy="0.12345")
    write_json_atomic(raw_dir / f"{c_row['run_id']}.meta.json", dict(base_meta, attempt_id=2))
    write_csv_atomic(raw_dir / f"{c_row['run_id']}.csv", CANONICAL_CSV_COLUMNS, [c_row])

    # 2. Unexpected experimental cell (E1/N100)
    u_row = dict(base_csv, run_id="extA_unexpected__a01", experiment="E1")
    u_meta = dict(base_meta)
    write_json_atomic(raw_dir / "extA_unexpected__a01.meta.json", u_meta)
    write_csv_atomic(raw_dir / "extA_unexpected__a01.csv", CANONICAL_CSV_COLUMNS, [u_row])

    # 3. Noise fingerprint mismatch on N50 xgboost vs other N50 models
    n50_xgb_meta_p = sorted(raw_dir.glob("extA_eye_movements_E2_xgboost_N50_seed42__*.meta.json"))[0]
    n50_meta = json.loads(n50_xgb_meta_p.read_text(encoding="utf-8"))
    n50_meta["noise_fingerprint"]["test"] = "deadbeefdeadbeef"
    write_json_atomic(n50_xgb_meta_p, n50_meta)

    bad_audit = analyze_block_a_results(manifest_path, cfg, repo_root=tmp_path)
    assert bad_audit["audit_status"] == "FAIL_CONFLICTS_OR_INVALID"
    assert bad_audit["matrix_completeness"] == "PARTIAL"
    assert bad_audit["n_blocking_issues"] >= 3
    assert bad_audit["n_unique_records"] < 96
    report_csv = (tmp_path / "results" / "extended" / "a" / "summary" / "missing_and_conflicts_report.csv").read_text(encoding="utf-8")
    assert "conflicting_duplicate_records" in report_csv
    assert "unexpected_experimental_cell" in report_csv
    assert "noise_fingerprint_mismatch" in report_csv


def test_f6_batch_failed_cell_continues_summary_and_nonzero_cli_exit(
    monkeypatch, tmp_path: Path
) -> None:
    setup = _prepare_temp_block_a_repo(tmp_path)
    cfg = setup["cfg"]
    manifest_path = setup["manifest_path"]
    contexts = setup["contexts"]

    # Run 16-cell batch via CLI with monkeypatched CWD/loader and 1 transient failure -> CLI exits 1 and writes 15 successes + 1 failed
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        ext_runner_mod,
        "_load_block_a_final_dataset_context",
        lambda ds_name, c, expected_deps=None, repo_root=None: contexts[ds_name],
    )
    orig_mlp = ext_runner_mod.train_mlp
    fail_once = {"done": False}

    def flaky_mlp(*args, model_id="mlp", **kwargs):
        if model_id == "rf_filter" and not fail_once["done"]:
            fail_once["done"] = True
            raise RuntimeError("Simulated F6 transient failure on rf_filter")
        return orig_mlp(*args, model_id=model_id, **kwargs)

    monkeypatch.setattr(ext_runner_mod, "train_mlp", flaky_mlp)

    rc_fail = run_ext_cli.main([
        "--block", "a",
        "--config", "configs/extension_a.yaml",
        "--final",
        "--freeze-manifest", "results/extended/a/manifests/freeze_manifest_a.json",
        "--dataset", "eye_movements",
        "--seed", "42",
        "--batch-id", "f6_test_batch",
        "--batch-auth-ref", "F6_Test",
    ])
    assert rc_fail == 1

    raw_dir = tmp_path / "results" / "extended" / "a" / "raw"
    assert len(list(raw_dir.glob("extA_eye_movements_*_seed42__*__a01.csv"))) == 16
    assert len(list(raw_dir.glob("*.error.txt"))) == 1

    # Resume clears the failed cell without re-running the 15 valid cells -> CLI exits 0
    rc_ok = run_ext_cli.main([
        "--block", "a",
        "--config", "configs/extension_a.yaml",
        "--final",
        "--freeze-manifest", "results/extended/a/manifests/freeze_manifest_a.json",
        "--dataset", "eye_movements",
        "--seed", "42",
        "--resume",
        "--batch-id", "f6_test_batch_resume",
        "--batch-auth-ref", "F6_Test",
    ])
    assert rc_ok == 0
    assert len(list(raw_dir.glob("*__a02.csv"))) == 1


def test_ext_config_portable_external_backup_no_hardcoded_path(tmp_path: Path, monkeypatch) -> None:
    src_text = Path("src/ext_config.py").read_text(encoding="utf-8")
    assert "d:\\" not in src_text.lower() and "c:\\users" not in src_text.lower()

    backup_zip = tmp_path / "custom_backup.zip"
    backup_zip.write_bytes(b"abc")
    monkeypatch.setenv("CS114_CORE_BACKUP_ZIP", str(backup_zip))
    assert resolve_default_external_core_backup(repo_root=tmp_path) == backup_zip

    monkeypatch.delenv("CS114_CORE_BACKUP_ZIP", raising=False)
    repo_dir = tmp_path / "my_repo"
    repo_dir.mkdir()
    sibling_zip = tmp_path / "my_repo_core_backup" / "CS114_ML_Experiment_Handoff_Tier3_cfg_9a46b8673984.zip"
    sibling_zip.parent.mkdir(parents=True)
    sibling_zip.write_bytes(b"xyz")
    assert resolve_default_external_core_backup(repo_root=repo_dir) == sibling_zip
