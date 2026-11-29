"""Tests for Block E3 (Training Sample Size Sensitivity): subsets, noise bridge, 10k audit, benchmark, final runner, negative tampering, and Block A/E4 historical regression."""

from __future__ import annotations

import copy
import csv
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml

import analyze_extension as analyze_ext_cli
import src.data as data_mod
import src.ext_e3 as ext_e3_mod
from src.config import (
    collect_environment_metadata,
    compute_config_sha256,
    compute_effective_model_config_hash,
    compute_execution_key,
    compute_scientific_cell_key,
    derive_model_seed,
    derive_noise_seeds,
    derive_selector_seed,
    load_config,
)
from src.data import (
    build_holdout_bundle,
    build_training_bundle,
    compute_dataframe_snapshot_sha256,
    create_fixed_splits,
)
from src.ext_config import (
    build_block_e3_freeze_scope,
    compute_ext_scientific_cell_key,
    generate_extension_freeze_manifest,
    load_extension_config,
    summarize_extension_block_matrix,
    to_repo_relative_posix,
    verify_block_a_artifact_inventory,
    verify_block_e4_artifact_inventory,
)
from src.feature_selection import apply_selected_features, select_random_features, select_rf_features
from src.metrics import compute_selection_diagnostics
from src.models import evaluate_model, train_mlp, train_xgboost
from src.noise import compute_dn, generate_split_noise_pool, inject_noise_split, inject_training_bundle_noise
from src.preprocessing import preprocess_training_bundle, transform_features
from src.storage import write_json_atomic, write_run_record_atomic, write_selected_features_atomic


def _prepare_temp_e3_repo(tmp_path: Path, *, frozen: bool = False) -> dict:
    """Create minimal self-contained synthetic Core + E3 repo matching real schemas cleanly."""
    root = Path(".").resolve()
    core_cfg = load_config(root / "configs/experiment.yaml")
    e3_cfg = load_extension_config(root / "configs/extension_e3.yaml", repo_root=root)

    # Keep small fast synthetic dims & train_caps ("5k"->50, "10k"->100, "full"->~196)
    e3_cfg = copy.deepcopy(e3_cfg)
    e3_cfg["frozen"] = bool(frozen)
    e3_cfg["models"]["mlp_training"]["max_epochs"] = 4
    e3_cfg["models"]["mlp_training"]["patience"] = 2
    e3_cfg["models"]["mlp_training"]["batch_size"] = 32
    e3_cfg["selection"]["rf_final"]["n_estimators"] = 10
    e3_cfg["models"]["selected"]["MiniBooNE"]["xgboost"]["n_estimators"] = 10
    e3_cfg["models"]["selected"]["jannis"]["xgboost"]["n_estimators"] = 10
    e3_cfg["e3"]["sizes"] = [
        {"label": "5k", "train_cap": 50, "is_anchor": False},
        {"label": "10k", "train_cap": 100, "is_anchor": True},
        {"label": "full", "train_cap": None, "is_anchor": False},
    ]

    core_cfg = copy.deepcopy(core_cfg)
    core_cfg["split"]["train_cap"] = 100
    core_cfg["models"]["mlp_training"]["max_epochs"] = 4
    core_cfg["models"]["mlp_training"]["patience"] = 2
    core_cfg["models"]["mlp_training"]["batch_size"] = 32
    core_cfg["selection"]["rf_pilot"]["n_estimators"] = 10
    for ds in ("MiniBooNE", "jannis"):
        core_cfg["models"]["selected"][ds]["xgboost"]["n_estimators"] = 10
        core_cfg["models"]["selected"][ds]["mlp"] = e3_cfg["models"]["selected"][ds]["mlp"]

    (tmp_path / "configs").mkdir(parents=True, exist_ok=True)
    (tmp_path / "configs/experiment.yaml").write_text(yaml.safe_dump(core_cfg, sort_keys=False), encoding="utf-8")
    core_sha = compute_config_sha256(core_cfg)
    e3_cfg["core_reference"]["expected_core_config_sha256"] = core_sha

    env_meta = collect_environment_metadata(device="cpu", cpu_threads=4)
    if frozen:
        e3_cfg["execution"]["approved_environments"] = [env_meta["environment_id"]]
    (tmp_path / "configs/extension_e3.yaml").write_text(yaml.safe_dump(e3_cfg, sort_keys=False), encoding="utf-8")

    # Local stub git state for freeze manifest tests
    import subprocess

    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp_path, check=True, capture_output=True)
    (tmp_path / ".gitignore").write_text("results/\ndata/\n", encoding="utf-8")
    subprocess.run(["git", "add", ".gitignore", "configs/experiment.yaml", "configs/extension_e3.yaml"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=tmp_path, check=True, capture_output=True)
    core_git = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=tmp_path, text=True).strip()

    core_manifests = tmp_path / "results/manifests"
    core_raw = tmp_path / "results/raw"
    core_sel = tmp_path / "results/selected_features/final"
    for d in (core_manifests, core_raw, core_sel, tmp_path / "data/cache", tmp_path / "results/extended/e3/manifests"):
        d.mkdir(parents=True, exist_ok=True)

    import pandas as pd

    rng = np.random.default_rng(777)
    core_cfg_id = f"cfg_{core_sha[:12]}"
    core_snaps: dict[str, str] = {}
    core_splits: dict[str, str] = {}
    raw_frames: dict[str, tuple] = {}

    for ds, oid, d0, dup_pol in (
        ("MiniBooNE", 44128, 12, "drop_all_sentinel_rows_before_split"),
        ("jannis", 45021, 14, "none"),
    ):
        n_rows = 280
        X_np = rng.normal(size=(n_rows, d0))
        y_np = ((X_np[:, 0] + 0.6 * X_np[:, 1] + rng.normal(scale=0.3, size=n_rows)) > 0).astype(int)
        X_df = pd.DataFrame(X_np, columns=[f"f{i}" for i in range(d0)])
        y_s = pd.Series(y_np, name="target")
        snap = compute_dataframe_snapshot_sha256(X_df, y_s)
        sp = create_fixed_splits(
            y_s,
            train_frac=0.70,
            val_frac=0.15,
            test_frac=0.15,
            train_cap=100,
            split_seed=42,
            subsample_seed=43,
            original_row_ids=np.arange(n_rows, dtype=np.int64),
        )
        sp_payload = {
            "dataset": ds,
            "openml_id": oid,
            "raw_snapshot_sha256": snap,
            "processed_snapshot_sha256": snap,
            "snapshot_sha256": snap,
            "duplicate_policy": dup_pol if ds != "jannis" else "pending_preflight",
            "n_rows_raw": n_rows,
            "n_rows_processed": n_rows,
            "n_rows_dropped": 0,
            **sp,
        }
        write_json_atomic(core_manifests / f"split_{ds}.json", sp_payload)
        pf_payload = {
            "dataset": ds,
            "openml": {"openml_id": oid, "openml_version": "synthetic"},
            "raw_snapshot_sha256": snap,
            "processed_snapshot_sha256": snap,
            "n_samples_raw": n_rows,
            "n_samples": n_rows,
            "n_features": d0,
            "splits": {"split_id": sp["split_id"], "counts": sp["counts"]},
        }
        write_json_atomic(core_manifests / f"preflight_{ds}.json", pf_payload)
        core_snaps[ds] = snap
        core_splits[ds] = sp["split_id"]
        raw_frames[ds] = (X_df, y_s, {"openml_id": oid, "openml_version": "synthetic"})

        bundle = build_training_bundle(ds, oid, X_df, y_s, sp_payload, core_cfg)
        holdout = build_holdout_bundle(ds, oid, X_df, y_s, sp_payload, core_cfg)
        tx_bundle, fitted_prep = preprocess_training_bundle(bundle, core_cfg)
        X_test_tx = transform_features(fitted_prep, holdout.X_test)

        xgb_arch = core_cfg["models"]["selected"][ds]["xgboost"]
        mlp_arch = core_cfg["models"]["selected"][ds]["mlp"]

        for seed in (42, 21, 84):
            nseeds = derive_noise_seeds(ds, seed, "v1")
            tr_pool = generate_split_noise_pool(tx_bundle.X_train.shape[0], d0, nseeds["train"])
            va_pool = generate_split_noise_pool(tx_bundle.X_val.shape[0], d0, nseeds["val"])
            te_pool = generate_split_noise_pool(X_test_tx.shape[0], d0, nseeds["test"])
            noisy = inject_training_bundle_noise(tx_bundle, "N100", {"train": nseeds["train"], "val": nseeds["val"]}, train_pool=tr_pool, val_pool=va_pool)
            X_te_noisy, _, fp_te = inject_noise_split(X_test_tx, d0=d0, condition="N100", noise_seed=nseeds["test"], noise_pool=te_pool)
            fps_n100 = {"train": noisy.noise_fingerprint_train, "val": noisy.noise_fingerprint_val, "test": fp_te}
            fps_n0 = {"train": "none_N0", "val": "none_N0", "test": "none_N0"}

            for cond, model_id in (
                ("N0", "xgboost"),
                ("N0", "mlp"),
                ("N100", "xgboost"),
                ("N100", "mlp"),
                ("N100", "rf_filter"),
                ("N100", "random_selection"),
            ):
                dn = compute_dn(d0, cond)
                m_seed = derive_model_seed(ds, seed, model_id, "v1")
                s_seed = derive_selector_seed(ds, seed, "E2", cond, model_id, "v1") if (cond == "N100" and model_id in ("rf_filter", "random_selection")) else None
                cell_key = compute_scientific_cell_key(
                    experiment="E2",
                    dataset=ds,
                    dataset_snapshot_id=snap,
                    condition=cond,
                    model=model_id,
                    repeat_seed=seed,
                    split_id=sp["split_id"],
                    config_id=core_cfg_id,
                )
                exec_key = compute_execution_key(
                    identity_key=cell_key,
                    phase="final",
                    git_commit=core_git,
                    environment_id=env_meta["environment_id"],
                    device="cpu",
                    cpu_threads=4,
                )
                run_id = f"{ds}_E2_{model_id}_{cond}_seed{seed}__{exec_key}__a01"

                if cond == "N0":
                    X_tr, y_tr, X_va, y_va, X_te = tx_bundle.X_train, tx_bundle.y_train, tx_bundle.X_val, tx_bundle.y_val, X_test_tx
                    sel_res = None
                    idx_used = list(range(d0))
                    sel_t = 0.0
                else:
                    y_tr, y_va = noisy.y_train, noisy.y_val
                    if model_id == "rf_filter":
                        sel_res = select_rf_features(noisy.X_train, y_tr, d0, core_cfg["selection"]["rf_pilot"], int(s_seed))
                        idx_used = list(sel_res.selected_indices)
                        sel_t = sel_res.selector_time
                        X_tr = apply_selected_features(noisy.X_train, idx_used)
                        X_va = apply_selected_features(noisy.X_val, idx_used)
                        X_te = apply_selected_features(X_te_noisy, idx_used)
                    elif model_id == "random_selection":
                        sel_res = select_random_features(d0 + dn, d0, int(s_seed))
                        idx_used = list(sel_res.selected_indices)
                        sel_t = sel_res.selector_time
                        X_tr = apply_selected_features(noisy.X_train, idx_used)
                        X_va = apply_selected_features(noisy.X_val, idx_used)
                        X_te = apply_selected_features(X_te_noisy, idx_used)
                    else:
                        sel_res = None
                        idx_used = list(range(d0 + dn))
                        sel_t = 0.0
                        X_tr, X_va, X_te = noisy.X_train, noisy.X_val, X_te_noisy

                diag = compute_selection_diagnostics(idx_used, d0=d0, dn=dn)
                sel_rel = None
                if sel_res is not None:
                    sel_p = core_sel / f"{run_id}.json"
                    spay = {
                        "run_id": run_id,
                        "experiment": "E2",
                        "dataset": ds,
                        "condition": "N100",
                        "selector": model_id,
                        "selector_seed": s_seed,
                        "d0": d0,
                        "dn": dn,
                        "k": len(idx_used),
                        "selected_indices": idx_used,
                        "selector_time": sel_t,
                        "diagnostics": diag,
                    }
                    if model_id == "rf_filter":
                        spay["rf_ranking_indices"] = list(sel_res.rf_ranking_indices or [])
                        spay["rf_importances"] = list(sel_res.rf_importances or [])
                    write_selected_features_atomic(sel_p, spay)
                    sel_rel = to_repo_relative_posix(sel_p, repo_root=tmp_path)

                if model_id == "xgboost":
                    fit = train_xgboost(X_tr, y_tr, X_va, y_va, xgb_arch, m_seed, device="cpu")
                    te_m = evaluate_model(fit.model, X_te, holdout.y_test, "xgboost", device="cpu")
                else:
                    fit = train_mlp(X_tr, y_tr, X_va, y_va, mlp_arch, core_cfg["models"]["mlp_training"], m_seed, device="cpu", cpu_threads=4, model_id=model_id)
                    te_m = evaluate_model(fit.model, X_te, holdout.y_test, "mlp", device="cpu")

                row = {
                    "run_id": run_id,
                    "experiment": "E2",
                    "dataset": ds,
                    "openml_id": oid,
                    "model": model_id,
                    "condition": cond,
                    "noise_ratio": 0.0 if cond == "N0" else 1.0,
                    "n_original_features": d0,
                    "n_noise_features": dn,
                    "n_selected_features": len(idx_used),
                    "n_train": tx_bundle.n_train_used,
                    "repeat_seed": seed,
                    "split_seed": 42,
                    "subsample_seed": 43,
                    "noise_seed": f"tr={nseeds['train']};val={nseeds['val']};te={nseeds['test']}" if cond == "N100" else "NA",
                    "model_seed": m_seed,
                    "selector_seed": s_seed if s_seed is not None else "NA",
                    "split_id": sp["split_id"],
                    "val_accuracy": fit.val_accuracy,
                    "val_macro_f1": fit.val_macro_f1,
                    "test_accuracy": te_m["accuracy"],
                    "test_macro_f1": te_m["macro_f1"],
                    "test_roc_auc": te_m["roc_auc"],
                    "selector_time": sel_t,
                    "train_time": fit.train_time,
                    "total_fit_time": sel_t + fit.train_time,
                    "epochs_run": fit.epochs_run if fit.epochs_run is not None else "NA",
                    "best_epoch": fit.best_epoch if fit.best_epoch is not None else "NA",
                    "n_params": fit.n_params if fit.n_params is not None else "NA",
                    "selected_original_count": diag["selected_original_count"],
                    "selected_noise_count": diag["selected_noise_count"],
                    "config_id": core_cfg_id,
                    "git_commit": core_git,
                    "environment_id": env_meta["environment_id"],
                    "device": "cpu",
                    "status": "success",
                    "notes": "synthetic core 10k anchor",
                }
                meta = {
                    "phase": "final",
                    "status": "success",
                    "scientific_cell_key": cell_key,
                    "execution_key": exec_key,
                    "attempt_id": 1,
                    "dataset_snapshot_id": snap,
                    "actual_noise_ratio": 0.0 if cond == "N0" else 1.0,
                    "seed_stream_manifest": {"noise": {k: int(v) for k, v in nseeds.items()}, "model_seed": int(m_seed), "selector_seed": s_seed},
                    "noise_fingerprint": fps_n0 if cond == "N0" else fps_n100,
                    "val_roc_auc": fit.val_roc_auc,
                    "val_loss": fit.val_loss,
                    "diagnostics": diag,
                    "selected_features_path": sel_rel,
                    "cpu_threads": 4,
                    "freeze_manifest_config_sha256": core_sha,
                }
                write_run_record_atomic(core_raw / f"{run_id}.csv", core_raw / f"{run_id}.meta.json", row, meta, phase="final")

    core_fm = {
        "manifest_version": "1.0",
        "config_id": core_cfg_id,
        "config_sha256": core_sha,
        "approved_tier": "tier3",
        "approved_datasets": ["MiniBooNE", "jannis"],
        "approved_seeds": [42, 21, 84],
        "approved_environments": [env_meta["environment_id"]],
        "dataset_snapshots": core_snaps,
        "split_ids": core_splits,
        "git_commit": core_git,
        "decisions_approval_ref": "DECISIONS.md#FREEZE",
        "approved_by_human": "Technical Lead",
    }
    write_json_atomic(core_manifests / "freeze_manifest.json", core_fm)
    return {"tmp_path": tmp_path, "cfg": e3_cfg, "core_cfg": core_cfg, "env_meta": env_meta, "raw_frames": raw_frames}


def _patch_openml_fetch(monkeypatch, raw_frames: dict[str, tuple]) -> None:
    by_oid = {int(meta["openml_id"]): (X_df, y_s, meta) for X_df, y_s, meta in raw_frames.values()}

    def _fake_fetch(openml_id: int, cache_dir: Path):
        return by_oid[int(openml_id)]

    monkeypatch.setattr(ext_e3_mod, "fetch_openml_dataset", _fake_fetch)
    monkeypatch.setattr(data_mod, "fetch_openml_dataset", _fake_fetch)


def test_e3_dry_run_counts_and_config_unfrozen() -> None:
    cfg = load_extension_config("configs/extension_e3.yaml")
    assert isinstance(cfg["frozen"], bool)
    if cfg["frozen"]:
        assert len(cfg["execution"]["approved_environments"]) >= 1
    else:
        assert cfg["execution"]["approved_environments"] == []
    summary = summarize_extension_block_matrix(cfg)
    assert (
        summary["unique_new_predictor_fits"],
        summary["new_rf_selector_fits"],
        summary["new_selected_feature_json"],
        summary["new_alias_rows"],
        summary["source_core_unique_references"],
        summary["source_core_alias_references"],
        summary["source_core_references"],
        summary["logical_result_rows_e3_view"],
        summary["new_tuning_fits"],
        summary["benchmark_validation_only_runs"],
    ) == (72, 12, 24, 24, 36, 12, 48, 144, 0, 4)

    k5 = compute_ext_scientific_cell_key("e3", "MiniBooNE", "s1", "sp1", "sub5", 5000, "E3", "N100", 50, "rf_filter", "rf_filter", 50, 42, "cfg")
    k10 = compute_ext_scientific_cell_key("e3", "MiniBooNE", "s1", "sp1", "sub10", 10000, "E3", "N100", 50, "rf_filter", "rf_filter", 50, 42, "cfg")
    kfull = compute_ext_scientific_cell_key("e3", "MiniBooNE", "s1", "sp1", "subf", 50977, "E3", "N100", 50, "rf_filter", "rf_filter", 50, 42, "cfg")
    assert len({k5, k10, kfull}) == 3


def test_e3_synthetic_end_to_end_subsets_bridge_benchmark_final_resume_and_analysis(tmp_path: Path, monkeypatch) -> None:
    setup = _prepare_temp_e3_repo(tmp_path, frozen=False)
    _patch_openml_fetch(monkeypatch, setup["raw_frames"])
    cfg_unfrozen = setup["cfg"]

    # 1. Pre-freeze full source audit (writes integrity + nested subsets + row-aligned noise bridge + 48 logical 10k refs)
    audit = ext_e3_mod.audit_e3_core_10k_sources(
        cfg_unfrozen, repo_root=tmp_path, include_test_noise_check=False, allow_write_manifests=True
    )
    assert audit["status"] == "PASS"
    assert audit["verified_counts"]["unique_10k_source_records"] == "36/36"
    assert audit["verified_counts"]["n0_alias_10k_references"] == "12/12"
    assert audit["verified_counts"]["total_logical_10k_references"] == "48/48"
    assert audit["noise_bridge_status"] == "PASS"
    assert audit["full_pool_integrity_status"] == "PASS"

    pre_nb_path = tmp_path / "results/extended/e3/manifests/noise_bridge_verification.json"
    pre_nb_bytes = pre_nb_path.read_bytes()
    nb_report = json.loads(pre_nb_bytes.decode("utf-8"))
    assert nb_report["test_noise_generated_any"] is False

    # Freeze config cleanly after pre-freeze audit
    cfg = copy.deepcopy(cfg_unfrozen)
    cfg["frozen"] = True
    cfg["execution"]["approved_environments"] = [setup["env_meta"]["environment_id"]]

    # 2. Validation-only 4-config full-data benchmark (seed=42, zero test eval/noise)
    bench = ext_e3_mod.run_block_e3_benchmark(cfg, device="cpu", repo_root=tmp_path)
    assert bench["benchmark_predictor_fits"] == 4
    assert bench["benchmark_rf_fits"] == 2
    assert bench["test_noise_generated"] is False
    assert bench["test_evaluation_called"] is False
    for r in bench["runs"]:
        assert r["test_accuracy"] == "NA"
        assert r["test_noise_generated"] is False
        assert r["steps_per_epoch"] == math.ceil(r["n_train"] / r["batch_size"])
        assert r["total_optimizer_updates"] == r["epochs_run"] * r["steps_per_epoch"]
        assert r["peak_process_ram_mb"] is None or r["peak_process_ram_mb"] > 0.0

    # 3. Live Freeze & Full 72-fit Final Execution + Idempotent Resume + Full Analysis (144 rows)
    deps = ext_e3_mod.collect_block_e3_dependency_fingerprints(cfg, repo_root=tmp_path)
    assert pre_nb_path.read_bytes() == pre_nb_bytes
    scope = build_block_e3_freeze_scope(cfg, subset_counts_by_dataset=deps["subset_counts"])
    manifest = generate_extension_freeze_manifest(
        cfg=cfg,
        approved_environments=[setup["env_meta"]["environment_id"]],
        decisions_approval_ref="docs/EXTENSION_DECISIONS.md#TEST-E3",
        approved_by_human="Technical Lead",
        dependency_fingerprints=deps,
        scope_payload=scope,
        repo_root=tmp_path,
    )
    mpath = tmp_path / "results/extended/e3/manifests/freeze_manifest_e3.json"
    write_json_atomic(mpath, manifest)

    batch = ext_e3_mod.run_block_e3_final(
        cfg=cfg, freeze_manifest_path=mpath, device="cpu", seeds=[42, 21, 84], resume=False, batch_id="E3-All", repo_root=tmp_path
    )
    assert batch["batch_complete"] is True
    assert batch["summary"]["expected_cells"] == 72
    assert batch["summary"]["successful_new_runs"] == 72
    assert batch["summary"]["new_rf_fits"] == 12

    # Check post-authorization final test-noise verification was written separately and pre-freeze manifest is untouched
    assert pre_nb_path.read_bytes() == pre_nb_bytes
    final_nb = json.loads((tmp_path / "results/extended/e3/manifests/noise_bridge_final_verification.json").read_text(encoding="utf-8"))
    assert final_nb["status"] == "PASS"
    assert final_nb["core_test_noise_match_count"] == "6/6"

    resume_batch = ext_e3_mod.run_block_e3_final(
        cfg=cfg, freeze_manifest_path=mpath, device="cpu", seeds=[42, 21, 84], resume=True, batch_id="E3-Resume", repo_root=tmp_path
    )
    assert resume_batch["batch_complete"] is True
    assert resume_batch["summary"]["valid_resumed_runs"] == 72
    assert resume_batch["summary"]["successful_new_runs"] == 0

    # Verify Random Selection produced identical selected_indices across 5k/10k/full per (dataset, seed)
    for ds in ("MiniBooNE", "jannis"):
        for s in (42, 21, 84):
            core10_p = sorted((tmp_path / "results/selected_features/final").glob(f"{ds}_E2_random_selection_N100_seed{s}__*.json"))[0]
            e3_5k_p = sorted((tmp_path / "results/extended/e3/selected_features/final").glob(f"extE3_{ds}_E3_5k_random_selection_N100_seed{s}__*.json"))[0]
            e3_full_p = sorted((tmp_path / "results/extended/e3/selected_features/final").glob(f"extE3_{ds}_E3_full_random_selection_N100_seed{s}__*.json"))[0]
            idx10 = json.loads(core10_p.read_text(encoding="utf-8"))["selected_indices"]
            idx5 = json.loads(e3_5k_p.read_text(encoding="utf-8"))["selected_indices"]
            idx_full = json.loads(e3_full_p.read_text(encoding="utf-8"))["selected_indices"]
            assert idx5 == idx10 == idx_full

    ana = ext_e3_mod.analyze_block_e3_results(mpath, cfg=cfg, repo_root=tmp_path)
    assert ana["audit_status"] == "FULL_MATRIX_PASS"
    assert ana["matrix_completeness"] == "COMPLETE"
    assert ana["provenance_verification_mode"] == "historical_archived_metadata"
    assert ana["actual_raw_snapshot_verified_during_analysis"] is False
    assert ana["n_new_unique_records"] == 72
    assert ana["n_new_rf_selector_fits"] == 12
    assert ana["n_new_selected_feature_jsons"] == 24
    assert ana["n_new_alias_rows"] == 24
    assert ana["n_source_core_unique_references"] == 36
    assert ana["n_source_core_alias_references"] == 12
    assert ana["n_logical_rows"] == 144
    assert ana["n_blocking_issues"] == 0
    assert (tmp_path / "results/extended/e3/summary/cross_size_paired_changes_e3.csv").exists()
    assert (tmp_path / "results/extended/e3/summary/rf_ranking_stability_e3.csv").exists()
    assert len(list((tmp_path / "results/extended/e3/figures").glob("fig*_extE3_*.png"))) == 3


def test_e3_negative_tampering_contracts(tmp_path: Path, monkeypatch) -> None:
    setup = _prepare_temp_e3_repo(tmp_path, frozen=False)
    _patch_openml_fetch(monkeypatch, setup["raw_frames"])
    cfg_unfrozen = setup["cfg"]

    # Generate pre-freeze manifests first (E3-F2)
    pre = ext_e3_mod.audit_e3_core_10k_sources(cfg_unfrozen, repo_root=tmp_path, allow_write_manifests=True)
    assert pre["status"] == "PASS"

    # 1. frozen=False blocks live freeze manifest generation
    deps = ext_e3_mod.collect_block_e3_dependency_fingerprints(cfg_unfrozen, repo_root=tmp_path)
    scope = build_block_e3_freeze_scope(cfg_unfrozen, subset_counts_by_dataset=deps["subset_counts"])
    with pytest.raises(ValueError, match="frozen.*False"):
        generate_extension_freeze_manifest(cfg_unfrozen, [setup["env_meta"]["environment_id"]], "ref", "Lead", deps, scope, repo_root=tmp_path)

    # 2. Non-nested & row-tampered subsets rejected by verify_e3_subset_manifest
    sp_mb = json.loads((tmp_path / "results/manifests/split_MiniBooNE.json").read_text(encoding="utf-8"))
    sub_mb = json.loads((tmp_path / "results/extended/e3/manifests/subsets_MiniBooNE.json").read_text(encoding="utf-8"))

    bad_non_nested = copy.deepcopy(sub_mb)
    bad_non_nested["subsets"]["5k"]["train_indices"][0] = bad_non_nested["subsets"]["full"]["train_indices"][-1]
    bad_non_nested["subsets"]["5k"]["train_original_row_ids"][0] = bad_non_nested["subsets"]["full"]["train_original_row_ids"][-1]
    with pytest.raises(ValueError):
        ext_e3_mod.verify_e3_subset_manifest(bad_non_nested, sp_mb, cfg_unfrozen)

    bad_row_order = copy.deepcopy(sub_mb)
    bad_row_order["subsets"]["5k"]["train_original_row_ids"][0], bad_row_order["subsets"]["5k"]["train_original_row_ids"][1] = (
        bad_row_order["subsets"]["5k"]["train_original_row_ids"][1],
        bad_row_order["subsets"]["5k"]["train_original_row_ids"][0],
    )
    with pytest.raises(ValueError):
        ext_e3_mod.verify_e3_subset_manifest(bad_row_order, sp_mb, cfg_unfrozen)

    # 3. Noise row-order & extra-stream seed mismatch detected
    nb1 = ext_e3_mod.build_e3_noise_bridge("MiniBooNE", 42, 12, sub_mb, include_test=False)
    sub_swapped_extra = copy.deepcopy(sub_mb)
    extra_rids = [r for r in sub_swapped_extra["subsets"]["full"]["train_original_row_ids"] if r not in set(sub_swapped_extra["subsets"]["10k"]["train_original_row_ids"])]
    assert len(extra_rids) >= 2
    nb_alt_dom = ext_e3_mod.build_e3_noise_bridge("MiniBooNE", 42, 12, sub_mb, include_test=False, extra_domain="E3_WRONG_DOMAIN")
    assert nb1["fingerprints"]["train_full"] != nb_alt_dom["fingerprints"]["train_full"]
    assert nb1["noise_seeds"]["train_extra"] != nb_alt_dom["noise_seeds"]["train_extra"]

    # 4. Core 10k source tampering changes dependency provenance SHA & fails audit on corrupt value
    one_core_csv = sorted((tmp_path / "results/raw").glob("MiniBooNE_E2_mlp_N100_seed42__*.csv"))[0]
    orig_csv = one_core_csv.read_text(encoding="utf-8")
    one_core_csv.write_text(orig_csv + "\n", encoding="utf-8")
    deps_tampered = ext_e3_mod.collect_block_e3_dependency_fingerprints(cfg_unfrozen, repo_root=tmp_path)
    assert deps_tampered["source_provenance_sha256"] != deps["source_provenance_sha256"]
    one_core_csv.write_text(orig_csv.replace(",100,", ",999999,"), encoding="utf-8")
    bad_src = ext_e3_mod.audit_e3_core_10k_sources(cfg_unfrozen, repo_root=tmp_path)
    assert bad_src["status"] == "FAIL"
    one_core_csv.write_text(orig_csv, encoding="utf-8")

    # 5. Cross-split duplicate / conflicting label fails full-pool integrity audit
    X_mb, y_mb, meta_mb = copy.deepcopy(setup["raw_frames"]["MiniBooNE"])
    # Copy test row 0 features into train_full row 0 with flipped label -> cross-split duplicate + conflict!
    tf0 = sp_mb["train_full_indices"][0]
    te0 = sp_mb["test_indices"][0]
    X_mb.iloc[tf0] = X_mb.iloc[te0]
    y_mb.iloc[tf0] = 1 - int(y_mb.iloc[te0])
    # Recompute split hashes in temp split/preflight so snapshot mismatch doesn't mask duplicate detector
    new_snap = compute_dataframe_snapshot_sha256(X_mb, y_mb)
    sp_mb2 = copy.deepcopy(sp_mb)
    sp_mb2["raw_snapshot_sha256"] = new_snap
    sp_mb2["processed_snapshot_sha256"] = new_snap
    sp_mb2["snapshot_sha256"] = new_snap
    write_json_atomic(tmp_path / "results/manifests/split_MiniBooNE.json", sp_mb2)
    pf_mb2 = json.loads((tmp_path / "results/manifests/preflight_MiniBooNE.json").read_text(encoding="utf-8"))
    pf_mb2["raw_snapshot_sha256"] = new_snap
    pf_mb2["processed_snapshot_sha256"] = new_snap
    write_json_atomic(tmp_path / "results/manifests/preflight_MiniBooNE.json", pf_mb2)
    setup_dup_frames = dict(setup["raw_frames"])
    setup_dup_frames["MiniBooNE"] = (X_mb, y_mb, meta_mb)
    _patch_openml_fetch(monkeypatch, setup_dup_frames)
    bad_fp = ext_e3_mod.audit_e3_full_pool_integrity(cfg_unfrozen, repo_root=tmp_path)
    assert bad_fp["status"] == "FAIL"


def test_e3_wrong_n_train_rejected_by_both_resume_and_analyzer(tmp_path: Path, monkeypatch) -> None:
    setup = _prepare_temp_e3_repo(tmp_path, frozen=False)
    _patch_openml_fetch(monkeypatch, setup["raw_frames"])
    cfg_unfrozen = setup["cfg"]
    assert ext_e3_mod.audit_e3_core_10k_sources(cfg_unfrozen, repo_root=tmp_path, allow_write_manifests=True)["status"] == "PASS"
    cfg = copy.deepcopy(cfg_unfrozen)
    cfg["frozen"] = True
    cfg["execution"]["approved_environments"] = [setup["env_meta"]["environment_id"]]
    deps = ext_e3_mod.collect_block_e3_dependency_fingerprints(cfg, repo_root=tmp_path)
    scope = build_block_e3_freeze_scope(cfg, subset_counts_by_dataset=deps["subset_counts"])
    manifest = generate_extension_freeze_manifest(cfg, [setup["env_meta"]["environment_id"]], "docs/EXTENSION_DECISIONS.md#T", "Lead", deps, scope, repo_root=tmp_path)
    mpath = tmp_path / "results/extended/e3/manifests/freeze_manifest_e3.json"
    write_json_atomic(mpath, manifest)

    b = ext_e3_mod.run_block_e3_final(cfg, mpath, device="cpu", dataset="MiniBooNE", size="5k", seed=42, resume=False, repo_root=tmp_path)
    assert b["batch_complete"] is True

    raw_dir = tmp_path / "results/extended/e3/raw"
    csv_p = sorted(raw_dir.glob("extE3_MiniBooNE_E3_5k_mlp_N0_seed42__*.csv"))[0]
    meta_obj = json.loads(csv_p.with_name(f"{csv_p.stem}.meta.json").read_text(encoding="utf-8"))
    assert isinstance(meta_obj.get("runtime_telemetry"), dict)
    assert meta_obj["runtime_telemetry"]["cell_wall_clock_seconds"] >= 0.0

    # Tamper CSV n_train from 50 to 51 -> both resume and analyzer must reject!
    with csv_p.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
        cols = list(rows[0].keys())
    rows[0]["n_train"] = str(int(rows[0]["n_train"]) + 1)
    with csv_p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    exp_fps = ext_e3_mod._build_expected_fps_from_audit_and_manifest(cfg, manifest, tmp_path)
    assert (
        ext_e3_mod.find_valid_block_e3_completed_execution(
            raw_dir,
            "results/extended/e3",
            cfg=cfg,
            manifest=manifest,
            execution_key=meta_obj["execution_key"],
            scientific_cell_key=meta_obj["scientific_cell_key"],
            target_cell=("MiniBooNE", "5k", "N0", "mlp", 42),
            expected_n100_fps_by_size=exp_fps,
            repo_root=tmp_path,
        )
        is None
    )
    ana_bad = ext_e3_mod.analyze_block_e3_results(mpath, cfg=cfg, repo_root=tmp_path)
    assert ana_bad["audit_status"] == "FAIL_CONFLICTS_OR_INVALID"
    assert ana_bad["n_blocking_issues"] >= 1


def test_isolated_historical_block_a_and_block_e4_regression(tmp_path: Path) -> None:
    inv_a = Path("results/extended/logs/block_a_artifact_inventory.json")
    inv_e4 = Path("results/extended/logs/block_e4_artifact_inventory.json")
    if not inv_a.exists() or not inv_e4.exists():
        pytest.skip("Block A / Block E4 inventories not generated yet.")
    assert verify_block_a_artifact_inventory(inv_a)["status"] == "PASS"
    assert verify_block_e4_artifact_inventory(inv_e4)["status"] == "PASS"

    root = Path(".").resolve()
    tmp_cfg = tmp_path / "configs"
    tmp_cfg.mkdir(parents=True, exist_ok=True)
    for fn in ("experiment.yaml", "extension_a.yaml", "extension_e4.yaml"):
        shutil.copy2(root / "configs" / fn, tmp_cfg / fn)
    for sub in ("manifests", "raw", "selected_features/final"):
        shutil.copytree(root / "results" / sub, tmp_path / "results" / sub, dirs_exist_ok=True)

    for blk, fm_name in (("a", "freeze_manifest_a.json"), ("e4", "freeze_manifest_e4.json")):
        dst = tmp_path / f"results/extended/{blk}"
        for sub in ("manifests", "raw", "selected_features/final"):
            shutil.copytree(root / f"results/extended/{blk}" / sub, dst / sub, dirs_exist_ok=True)
        res = analyze_ext_cli.analyze_block_a_results(dst / "manifests" / fm_name, cfg=load_extension_config(tmp_cfg / f"extension_{blk}.yaml", repo_root=tmp_path), repo_root=tmp_path) if blk == "a" else analyze_ext_cli.analyze_block_e4_results(dst / "manifests" / fm_name, cfg=load_extension_config(tmp_cfg / f"extension_{blk}.yaml", repo_root=tmp_path), repo_root=tmp_path)
        assert res["audit_status"] == "FULL_MATRIX_PASS"
        real_audit = json.loads((root / f"results/extended/{blk}/summary/audit_summary.json").read_text(encoding="utf-8"))
        assert res["audit_status"] == real_audit["audit_status"]


def test_e3_remediation_f1_f2_f3_contracts(tmp_path: Path, monkeypatch) -> None:
    setup = _prepare_temp_e3_repo(tmp_path, frozen=False)
    _patch_openml_fetch(monkeypatch, setup["raw_frames"])
    cfg_unfrozen = setup["cfg"]
    assert ext_e3_mod.audit_e3_core_10k_sources(cfg_unfrozen, repo_root=tmp_path, allow_write_manifests=True)["status"] == "PASS"

    cfg = copy.deepcopy(cfg_unfrozen)
    cfg["frozen"] = True
    cfg["execution"]["approved_environments"] = [setup["env_meta"]["environment_id"]]

    # E3-F2: frozen config forbids allow_write_manifests=True
    with pytest.raises(ValueError, match="allow_write_manifests"):
        ext_e3_mod.audit_e3_core_10k_sources(cfg, repo_root=tmp_path, allow_write_manifests=True)

    manifests_dir = tmp_path / "results/extended/e3/manifests"
    watched_files = [
        manifests_dir / "full_pool_integrity_audit.json",
        manifests_dir / "subsets_MiniBooNE.json",
        manifests_dir / "subsets_jannis.json",
        manifests_dir / "noise_bridge_verification.json",
        manifests_dir / "core_10k_source_equivalence_audit.json",
    ]
    before_bytes = {p.name: p.read_bytes() for p in watched_files}

    deps = ext_e3_mod.collect_block_e3_dependency_fingerprints(cfg, repo_root=tmp_path)
    scope = build_block_e3_freeze_scope(cfg, subset_counts_by_dataset=deps["subset_counts"])
    manifest = generate_extension_freeze_manifest(cfg, [setup["env_meta"]["environment_id"]], "docs/EXTENSION_DECISIONS.md#F2", "Lead", deps, scope, repo_root=tmp_path)
    mpath = manifests_dir / "freeze_manifest_e3.json"
    write_json_atomic(mpath, manifest)

    # Read-only audit/collection did not touch pre-freeze manifests
    assert {p.name: p.read_bytes() for p in watched_files} == before_bytes

    # E3-F1: reject validation_mode != "live" BEFORE dataset access or manifest checks, and reject ambiguous/empty/duplicate seed specs
    with pytest.raises(ValueError, match="validation_mode='live'"):
        ext_e3_mod.run_block_e3_final(cfg, mpath, device="cpu", seed=42, validation_mode="historical", repo_root=tmp_path)
    with pytest.raises(ValueError, match="not both"):
        ext_e3_mod.run_block_e3_final(cfg, mpath, device="cpu", seed=42, seeds=[42], repo_root=tmp_path)
    with pytest.raises(ValueError, match="Duplicate seeds"):
        ext_e3_mod.run_block_e3_final(cfg, mpath, device="cpu", seeds=[42, 42], repo_root=tmp_path)
    with pytest.raises(ValueError, match="Explicit seed scope required"):
        ext_e3_mod.run_block_e3_final(cfg, mpath, device="cpu", repo_root=tmp_path)

    # E3-F2: Missing required pre-freeze manifest fails closed when allow_write_manifests=False
    sub_mb_p = manifests_dir / "subsets_MiniBooNE.json"
    sub_mb_tmp = manifests_dir / "subsets_MiniBooNE.json.bak"
    sub_mb_p.rename(sub_mb_tmp)
    try:
        missing_audit = ext_e3_mod.audit_e3_core_10k_sources(cfg, repo_root=tmp_path, allow_write_manifests=False)
        assert missing_audit["status"] == "FAIL"
    finally:
        sub_mb_tmp.rename(sub_mb_p)

    # E3-F2: Tampered Core N100 test sidecar fingerprint fails BEFORE any final run and leaves raw_dir empty & pre-freeze untouched
    core_meta_p = sorted((tmp_path / "results/raw").glob("MiniBooNE_E2_mlp_N100_seed42__*.meta.json"))[0]
    orig_meta_text = core_meta_p.read_text(encoding="utf-8")
    tampered_meta = json.loads(orig_meta_text)
    tampered_meta["noise_fingerprint"]["test"] = "deadbeef00000000"
    core_meta_p.write_text(json.dumps(tampered_meta, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="E3 source audit failed"):
        ext_e3_mod.run_block_e3_final(cfg, mpath, device="cpu", seeds=[42], repo_root=tmp_path)
    with pytest.raises(ValueError, match="final test-noise verification"):
        ext_e3_mod.verify_e3_final_test_noise_bridge(cfg, manifest, repo_root=tmp_path)
    assert list((tmp_path / "results/extended/e3/raw").glob("*.csv")) == []
    assert (manifests_dir / "noise_bridge_verification.json").read_bytes() == before_bytes["noise_bridge_verification.json"]
    assert json.loads((manifests_dir / "noise_bridge_final_verification.json").read_text(encoding="utf-8"))["status"] == "FAIL"
    core_meta_p.write_text(orig_meta_text, encoding="utf-8")

    # Now execute partial Batch (seed=42) legitimately
    batch1 = ext_e3_mod.run_block_e3_final(cfg, mpath, device="cpu", seeds=[42], repo_root=tmp_path)
    assert batch1["batch_complete"] is True
    assert batch1["summary"]["successful_new_runs"] == 24
    assert (manifests_dir / "noise_bridge_verification.json").read_bytes() == before_bytes["noise_bridge_verification.json"]

    # E3-F3: Offline analysis without OpenML downloads + isolated custom figures_dir
    def _no_openml(*args, **kwargs):
        raise AssertionError("OpenML fetch must NOT be called during offline historical analysis!")

    monkeypatch.setattr(ext_e3_mod, "fetch_openml_dataset", _no_openml)
    monkeypatch.setattr(data_mod, "fetch_openml_dataset", _no_openml)

    ana_custom = ext_e3_mod.analyze_block_e3_results(
        mpath,
        cfg=cfg,
        out_dir="results/extended/e3/summary_batch1_isolated",
        repo_root=tmp_path,
    )
    assert ana_custom["audit_status"] == "PARTIAL_BATCH_VALID"
    assert ana_custom["provenance_verification_mode"] == "historical_archived_metadata"
    assert ana_custom["actual_raw_snapshot_verified_during_analysis"] is False
    assert Path(ana_custom["figures_dir"]).name == "figures"
    assert Path(ana_custom["figures_dir"]).parent.name == "summary_batch1_isolated"
    assert not (tmp_path / "results/extended/e3/figures").exists()
    assert (tmp_path / "results/extended/e3/summary_batch1_isolated/cross_size_paired_changes_e3.csv").exists()
    assert (tmp_path / "results/extended/e3/summary_batch1_isolated/rf_ranking_stability_e3.csv").exists()
