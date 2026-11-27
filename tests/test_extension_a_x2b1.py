"""Tests for X2b.1: D12 tie-break regression, Block A final fail-closed guards, portable backup resolution, and synthetic E2E (96/24/48/24/120)."""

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

import src.data as data_mod
import src.ext_runner as ext_runner_mod
from analyze_extension import analyze_block_a_results
from src.config import collect_environment_metadata, compute_config_sha256, load_config
from src.data import build_holdout_bundle, build_training_bundle, create_fixed_splits, encode_binary_target
from src.ext_config import (
    build_block_a_freeze_scope,
    collect_block_a_dependency_fingerprints,
    generate_extension_freeze_manifest,
    load_extension_config,
    resolve_default_external_core_backup,
)
from src.preprocessing import preprocess_training_bundle, transform_features
from src.runner import select_best_tuning_candidate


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

    # Shrink candidate estimators & selected estimators cleanly for fast synthetic E2E
    for ds_name, orig_name in (("eye_movements", "eye_movements"), ("house_16H", "house_16H")):
        cfg["models"]["selected"][ds_name]["xgboost"]["n_estimators"] = 5
        cfg["models"]["selected"][ds_name]["mlp"]["hidden_dims"] = [16, 8]

    manifests_dir = tmp_path / "results" / "extended" / "a" / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    (tmp_path / "data" / "cache").mkdir(parents=True, exist_ok=True)

    contexts: dict[str, dict] = {}
    for idx, (ds_name, openml_id, n_feat) in enumerate((("eye_movements", 44130, 20), ("house_16H", 44123, 16))):
        X_df, y_series = _make_synthetic_dataset(idx, n_rows=180, n_features=n_feat)
        y_enc, _ = encode_binary_target(y_series)
        sp = create_fixed_splits(y_enc, train_cap=10000, split_seed=42, subsample_seed=43)
        snap = f"synth_snap_{ds_name}_00{idx}"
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

        bundle = build_training_bundle(ds_name, openml_id, X_df, y_series, sp_payload, cfg)
        holdout = build_holdout_bundle(ds_name, openml_id, X_df, y_series, sp_payload, cfg)
        tx_bundle, fitted_prep = preprocess_training_bundle(bundle, cfg)
        X_test_tx = transform_features(fitted_prep, holdout.X_test)
        contexts[ds_name] = {
            "tx_bundle": tx_bundle,
            "X_test_tx": X_test_tx,
            "y_test": holdout.y_test,
            "provenance": {"dataset": ds_name, "processed_snapshot_sha256": snap},
        }

    (tmp_path / "configs" / "extension_a.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    subprocess.run(
        ["git", "add", ".gitignore", "src_stub.py", "configs/experiment.yaml", "configs/extension_a.yaml"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    subprocess.run(["git", "commit", "-m", "frozen block a"], cwd=tmp_path, check=True, capture_output=True)

    env_meta = collect_environment_metadata(device="cpu", cpu_threads=4, repo_root=tmp_path)
    cfg["execution"]["approved_environments"] = [env_meta["environment_id"]]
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
        "scope": scope,
        "deps": deps,
    }


def test_d12_tie_break_ignores_roc_auc_uses_val_loss_then_index() -> None:
    ext_cfg = load_extension_config("configs/extension_a.yaml")
    core_cfg = load_config("configs/experiment.yaml")
    expected_d12 = ["val_accuracy_desc", "val_macro_f1_desc", "val_loss_asc", "candidate_index_asc"]
    assert ext_cfg["models"]["tuning_tie_break"] == expected_d12
    assert core_cfg["models"]["tuning_tie_break"] == expected_d12

    # Same val_accuracy & val_macro_f1: cand_roc_high has HIGHER roc_auc (0.99) but WORSE val_loss (0.40);
    # cand_loss_low has LOWER roc_auc (0.75) but BETTER val_loss (0.25) -> D12 must select cand_loss_low!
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
    winner = select_best_tuning_candidate(records)
    assert winner["candidate_id"] == "cand_roc_low_loss_better"

    # Tie on val_accuracy, val_macro_f1, and val_loss -> smaller candidate_index wins regardless of roc_auc.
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

    # 1. Historical verification mode MUST NOT authorize execution
    with pytest.raises(ValueError, match="Historical manifest verification cannot authorize"):
        ext_runner_mod.run_block_a_final(
            cfg=cfg,
            freeze_manifest_path=manifest_path,
            device="cpu",
            run_all=True,
            validation_mode="historical",
            dataset_context_loader_fn=forbid_data_or_holdout,
            repo_root=tmp_path,
        )

    # 2. Missing manifest
    with pytest.raises(FileNotFoundError):
        ext_runner_mod.run_block_a_final(
            cfg=cfg,
            freeze_manifest_path=tmp_path / "results" / "extended" / "a" / "manifests" / "missing.json",
            device="cpu",
            run_all=True,
            dataset_context_loader_fn=forbid_data_or_holdout,
            repo_root=tmp_path,
        )

    # 3. Corrupt manifest
    bad_json = tmp_path / "results" / "extended" / "a" / "manifests" / "corrupt.json"
    bad_json.write_text("{not-json", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSON"):
        ext_runner_mod.run_block_a_final(
            cfg=cfg,
            freeze_manifest_path=bad_json,
            device="cpu",
            run_all=True,
            dataset_context_loader_fn=forbid_data_or_holdout,
            repo_root=tmp_path,
        )

    # 4. Core freeze manifest cannot authorize Block A
    core_m = tmp_path / "results" / "extended" / "a" / "manifests" / "core_like.json"
    core_m.write_text(json.dumps({"config_sha256": compute_config_sha256(cfg), "approved_by_human": "Lead"}), encoding="utf-8")
    with pytest.raises(ValueError, match="non-extension"):
        ext_runner_mod.run_block_a_final(
            cfg=cfg,
            freeze_manifest_path=core_m,
            device="cpu",
            run_all=True,
            dataset_context_loader_fn=forbid_data_or_holdout,
            repo_root=tmp_path,
        )

    # 5. frozen=False rejected
    unfrozen = copy.deepcopy(cfg)
    unfrozen["frozen"] = False
    with pytest.raises(ValueError, match="config_sha256|frozen=False"):
        ext_runner_mod.run_block_a_final(
            cfg=unfrozen,
            freeze_manifest_path=manifest_path,
            device="cpu",
            run_all=True,
            dataset_context_loader_fn=forbid_data_or_holdout,
            repo_root=tmp_path,
        )

    # 6. Out-of-scope dataset/seed, wrong environment, placeholder approval, split mismatch
    with pytest.raises(ValueError, match="outside approved"):
        ext_runner_mod.run_block_a_final(
            cfg=cfg,
            freeze_manifest_path=manifest_path,
            device="cpu",
            dataset="pol",
            seed=42,
            dataset_context_loader_fn=forbid_data_or_holdout,
            repo_root=tmp_path,
        )
    with pytest.raises(ValueError, match="outside approved"):
        ext_runner_mod.run_block_a_final(
            cfg=cfg,
            freeze_manifest_path=manifest_path,
            device="cpu",
            dataset="eye_movements",
            seed=999,
            dataset_context_loader_fn=forbid_data_or_holdout,
            repo_root=tmp_path,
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

    # 7. Dirty working tree & wrong HEAD commit rejected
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

    # 8. Real CLI unfrozen configs/extension_a.yaml must fail closed on both --generate-freeze-manifest and --final
    for cli_args in (
        [sys.executable, "run_extension.py", "--block", "a", "--generate-freeze-manifest", "--approved-by", "Lead", "--decisions-ref", "DEC#FREEZE-A"],
        [sys.executable, "run_extension.py", "--block", "a", "--final", "--all"],
    ):
        proc = subprocess.run(cli_args, capture_output=True, text=True, check=False)
        assert proc.returncode == 2


def test_block_a_synthetic_e2e_96_fits_24_rf_48_sel_24_aliases_120_rows_resume_and_analyzer(
    tmp_path: Path,
) -> None:
    setup = _prepare_temp_block_a_repo(tmp_path)
    cfg = setup["cfg"]
    manifest_path = setup["manifest_path"]
    contexts = setup["contexts"]

    rf_calls: list[dict] = []
    orig_rf = ext_runner_mod.select_rf_features

    def spy_rf(X_train, y_train, *, k, rf_config, seed):
        rf_calls.append({"n_rows": X_train.shape[0], "n_cols": X_train.shape[1], "k": k, "seed": seed})
        return orig_rf(X_train, y_train, k=k, rf_config=rf_config, seed=seed)

    results_1 = ext_runner_mod.run_block_a_final(
        cfg=cfg,
        freeze_manifest_path=manifest_path,
        device="cpu",
        run_all=True,
        resume=False,
        validation_mode="live",
        dataset_context_loader_fn=lambda ds_name, c: contexts[ds_name],
        rf_selector_fn=spy_rf,
        repo_root=tmp_path,
    )
    assert len(results_1) == 96
    assert all(r["status"] == "success" for r in results_1)
    assert len(rf_calls) == 24

    raw_dir = tmp_path / "results" / "extended" / "a" / "raw"
    sel_dir = tmp_path / "results" / "extended" / "a" / "selected_features" / "final"
    assert len(list(raw_dir.glob("extA_*.csv"))) == 96
    sel_jsons = sorted(sel_dir.glob("extA_*.json"))
    assert len(sel_jsons) == 48

    # Verify E1 k=ceil(0.7*d0) and E2 k=d0, sorted selected indices, train-only RF n_rows, and shared MLP seeds / noise fps
    mlp_seeds_by_ds_repeat: dict[tuple[str, int], set[int]] = {}
    noise_fps_by_cell: dict[tuple[str, str, int], set[str]] = {}
    for sp in sel_jsons:
        payload = json.loads(sp.read_text(encoding="utf-8"))
        d0 = payload["d0"]
        exp = payload["experiment"]
        expected_k = 14 if (exp == "E1" and d0 == 20) else 12 if (exp == "E1" and d0 == 16) else d0
        assert payload["k"] == expected_k
        assert payload["selected_indices"] == sorted(payload["selected_indices"])
        assert len(set(payload["selected_indices"])) == expected_k

    for mp in sorted(raw_dir.glob("extA_*.meta.json")):
        meta = json.loads(mp.read_text(encoding="utf-8"))
        csv_row = list(csv.DictReader(mp.with_name(mp.name[:-len(".meta.json")] + ".csv").open("r", encoding="utf-8")))[0]
        ds = csv_row["dataset"]
        rep = int(csv_row["repeat_seed"])
        model = csv_row["model"]
        cond = csv_row["condition"]
        if model in ("mlp", "rf_filter", "random_selection"):
            mlp_seeds_by_ds_repeat.setdefault((ds, rep), set()).add(int(csv_row["model_seed"]))
        noise_fps_by_cell.setdefault((ds, cond, rep), set()).add(json.dumps(meta["noise_fingerprint"], sort_keys=True))
        assert meta["study_block"] == "a" and meta["phase"] == "final"

    assert all(len(v) == 1 for v in mlp_seeds_by_ds_repeat.values())
    assert all(len(v) == 1 for v in noise_fps_by_cell.values())

    # Idempotent resume must skip all 96 cells with zero new fits and zero __a02
    rf_calls.clear()
    resumed = ext_runner_mod.run_block_a_final(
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
    assert len(resumed) == 96 and all(r["status"] == "skipped_resume" for r in resumed)
    assert len(list(raw_dir.glob("*__a02.csv"))) == 0

    # Inject a failed __a01 on one existing stem and verify retry/non-double-count + historical analyzer
    first_meta_path = sorted(raw_dir.glob("extA_eye_movements_E2_mlp_N100_seed42__*.meta.json"))[0]
    first_csv_path = first_meta_path.with_name(first_meta_path.name[:-len(".meta.json")] + ".csv")
    failed_csv_path = raw_dir / first_csv_path.name.replace("__a01.csv", "__a02.csv")
    failed_meta_path = raw_dir / first_meta_path.name.replace("__a01.meta.json", "__a02.meta.json")
    failed_row = list(csv.DictReader(first_csv_path.open("r", encoding="utf-8")))[0]
    failed_row["status"] = "failed"
    failed_row["run_id"] = failed_csv_path.stem
    failed_meta = json.loads(first_meta_path.read_text(encoding="utf-8"))
    failed_meta["status"] = "failed"
    failed_meta["attempt_id"] = 2
    from src.storage import write_csv_atomic, write_json_atomic
    from src.storage import CANONICAL_CSV_COLUMNS

    write_json_atomic(failed_meta_path, failed_meta)
    write_csv_atomic(failed_csv_path, CANONICAL_CSV_COLUMNS, [failed_row])

    # Advance HEAD after freeze commit -> historical analysis MUST STILL PASS (EA1) and exclude failed/pilot/duplicates!
    (tmp_path / "src_stub.py").write_text("version = 2\n", encoding="utf-8")
    subprocess.run(["git", "add", "src_stub.py"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "post-freeze next block commit"], cwd=tmp_path, check=True, capture_output=True)

    # Also inject a same-cell duplicate & a pilot record to verify quarantine/no-double-count
    dup_csv = raw_dir / "extA_dup_intruder__a01.csv"
    dup_meta = raw_dir / "extA_dup_intruder__a01.meta.json"
    dup_row = list(csv.DictReader(first_csv_path.open("r", encoding="utf-8")))[0]
    dup_row["run_id"] = "extA_dup_intruder__a01"
    dup_m = json.loads(first_meta_path.read_text(encoding="utf-8"))
    write_json_atomic(dup_meta, dup_m)
    write_csv_atomic(dup_csv, CANONICAL_CSV_COLUMNS, [dup_row])

    pilot_csv = raw_dir / "extA_pilot_intruder__a01.csv"
    pilot_meta = raw_dir / "extA_pilot_intruder__a01.meta.json"
    p_m = json.loads(first_meta_path.read_text(encoding="utf-8"))
    p_m["phase"] = "pilot_validation_only"
    write_json_atomic(pilot_meta, p_m)
    write_csv_atomic(pilot_csv, CANONICAL_CSV_COLUMNS, [dict(dup_row, run_id="extA_pilot_intruder__a01")])

    audit = analyze_block_a_results(manifest_path, cfg, repo_root=tmp_path)
    assert audit["n_unique_records"] == 96
    assert audit["n_rf_selector_fits"] == 24
    assert audit["n_selected_feature_jsons"] == 48
    assert audit["n_alias_rows"] == 24
    assert audit["n_logical_rows"] == 120
    assert audit["n_failed_records_excluded"] == 1
    assert audit["n_issues"] >= 3  # 1 failed + 1 pilot_intruder + 1 same_env_duplicate
    for fname in ("logical_results.csv", "summary_e1.csv", "summary_e2.csv", "paired_comparisons.csv", "diagnostics_and_runtime.csv", "missing_and_conflicts_report.csv"):
        assert (tmp_path / "results" / "extended" / "a" / "summary" / fname).exists()
    for fpng in ("fig1_extA_e1_clean_comparison.png", "fig2_extA_e2_noise_robustness.png", "fig3_extA_selector_diagnostics.png"):
        assert (tmp_path / "results" / "extended" / "a" / "figures" / fpng).exists()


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
