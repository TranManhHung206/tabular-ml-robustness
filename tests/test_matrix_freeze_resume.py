"""Tests for M5 matrix counts (V5.1), A2 tuning identity, A1/A4 freeze guard (V5.2, V5.5), and atomic resume (V5.3, V5.4)."""

from __future__ import annotations

import copy
import csv
import json
import subprocess
from pathlib import Path

import pytest
import yaml

import src.runner as runner_mod
from src.config import (
    collect_environment_metadata,
    compute_config_sha256,
    compute_effective_model_config_hash,
    compute_execution_key,
    compute_scientific_cell_key,
    compute_tuning_identity_key,
    generate_freeze_manifest,
    validate_freeze_manifest,
)
from src.data import build_training_bundle, create_fixed_splits, encode_binary_target
from src.storage import find_completed_execution, next_attempt_id, write_failed_run_atomic, write_run_record_atomic


def test_v51_exact_matrix_and_dry_run_counts(repo_config) -> None:
    t1 = runner_mod.summarize_matrix_counts(repo_config, "tier1")
    t2 = runner_mod.summarize_matrix_counts(repo_config, "tier2")
    t3 = runner_mod.summarize_matrix_counts(repo_config, "tier3")

    assert t1["unique_predictor_fits"] == 16
    assert t1["rf_selector_fits"] == 4
    assert t1["alias_rows"] == 4
    assert t1["logical_result_rows"] == 20
    assert t1["max_clean_tuning_fits"] == 10

    assert t2["unique_predictor_fits"] == 96
    assert t2["rf_selector_fits"] == 24
    assert t2["alias_rows"] == 24
    assert t2["logical_result_rows"] == 120
    assert t2["max_clean_tuning_fits"] == 20

    assert t3["unique_predictor_fits"] == 144
    assert t3["e2_unique_predictor_fits"] == 126
    assert t3["e1_unique_predictor_fits"] == 18
    assert t3["rf_selector_fits"] == 36
    assert t3["alias_rows"] == 36
    assert t3["logical_result_rows"] == 180
    assert t3["max_clean_tuning_fits"] == 30
    assert t3["total_expected_fits_incl_rf_and_max_tuning"] == 210


def test_a2_candidate_specific_tuning_identity_and_resume(
    monkeypatch, tmp_path: Path, synthetic_binary_df, repo_config
) -> None:
    X_df, y_series = synthetic_binary_df
    y, _ = encode_binary_target(y_series)
    manifest = create_fixed_splits(y, train_cap=10000)
    bundle = build_training_bundle("synth_pol", 44122, X_df, y_series, manifest, repo_config)

    cfg = copy.deepcopy(repo_config)
    for c in cfg["models"]["xgboost_candidates"]:
        c["n_estimators"] = 10
    cfg["models"]["mlp_training"]["max_epochs"] = 3
    cfg["models"]["mlp_training"]["patience"] = 2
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

    # Verify all 10 candidate tuning identity keys are unique and disjoint from final scientific cell keys.
    cfg_id = f"cfg_{compute_config_sha256(cfg)[:12]}"
    tune_keys = set()
    for m_id, key_name in (("xgboost", "xgboost_candidates"), ("mlp", "mlp_candidates")):
        for cand in cfg["models"][key_name]:
            eh = compute_effective_model_config_hash(
                m_id, cand, cfg["models"]["mlp_training"] if m_id == "mlp" else None
            )
            tk = compute_tuning_identity_key(
                "synth_pol", bundle.snapshot_sha256, bundle.split_id, m_id, cand["candidate_id"], eh, 42, cfg_id
            )
            tune_keys.add(tk)
    assert len(tune_keys) == 10
    final_cell = compute_scientific_cell_key(
        "E2", "synth_pol", bundle.snapshot_sha256, "N0", "mlp", 42, bundle.split_id, cfg_id
    )
    assert final_cell not in tune_keys

    # Inject a transient failure on xgb_c3 on first pass, then recover on --resume without re-running other 9 candidates!
    monkeypatch.setattr(
        runner_mod,
        "load_training_bundle_for_dataset",
        lambda name, c: (bundle, {"dataset": name, "processed_snapshot_sha256": bundle.snapshot_sha256}),
    )

    orig_xgb = runner_mod.train_xgboost
    fit_log: list[str] = []
    failed_once = False

    def flaky_xgb(*args, xgb_cfg, **kwargs):
        nonlocal failed_once
        fit_log.append(xgb_cfg["candidate_id"])
        if xgb_cfg["candidate_id"] == "xgb_c3" and not failed_once:
            failed_once = True
            raise RuntimeError("Simulated transient failure on xgb_c3")
        return orig_xgb(*args, xgb_cfg=xgb_cfg, **kwargs)

    orig_mlp = runner_mod.train_mlp

    def tracked_mlp(*args, mlp_arch_cfg, **kwargs):
        fit_log.append(mlp_arch_cfg["candidate_id"])
        return orig_mlp(*args, mlp_arch_cfg=mlp_arch_cfg, **kwargs)

    monkeypatch.setattr(runner_mod, "train_xgboost", flaky_xgb)
    monkeypatch.setattr(runner_mod, "train_mlp", tracked_mlp)

    summary_1 = runner_mod.run_tuning("synth_pol", "cpu", cfg, resume=False)
    assert len(fit_log) == 10
    failed_recs = [r for r in summary_1["candidates"] if r["status"] == "failed"]
    assert len(failed_recs) == 1 and failed_recs[0]["candidate_id"] == "xgb_c3"

    # Resume must ONLY re-run xgb_c3 (creating __a02) and skip the 9 already succeeded candidates!
    fit_log.clear()
    summary_2 = runner_mod.run_tuning("synth_pol", "cpu", cfg, resume=True)
    assert fit_log == ["xgb_c3"]
    assert all(r["status"] == "success" for r in summary_2["candidates"])

    tuning_dir = Path(cfg["paths"]["tuning_dir"])
    c3_csvs = sorted(tuning_dir.glob("*_xgb_c3_*.csv"))
    assert len(c3_csvs) == 2  # __a01 failed preserved + __a02 success


def test_v52_v55_a1_a4_freeze_manifest_fail_closed_and_clean_tree(tmp_path: Path, repo_config) -> None:
    # Build temporary Git repository to test A1 post-commit gitignored manifest lifecycle.
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test Lead"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "lead@example.com"], cwd=tmp_path, check=True, capture_output=True)

    (tmp_path / ".gitignore").write_text("results/\n", encoding="utf-8")
    (tmp_path / "DECISIONS.md").write_text("# Approved\n", encoding="utf-8")
    (tmp_path / "src_stub.py").write_text("x = 1\n", encoding="utf-8")

    cfg = copy.deepcopy(repo_config)
    cfg["frozen"] = True
    cfg["models"]["selected"] = {
        "pol": {
            "xgboost": dict(cfg["models"]["xgboost_candidates"][1]),
            "mlp": dict(cfg["models"]["mlp_candidates"][2]),
        }
    }
    manifests_dir = tmp_path / "results" / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    y_stub = __import__("numpy").array([0, 1] * 20, dtype=__import__("numpy").int64)
    real_split = create_fixed_splits(y_stub, train_cap=10000)
    (manifests_dir / "split_pol.json").write_text(
        json.dumps(
            {
                "dataset": "pol",
                "processed_snapshot_sha256": "snap_pol_123",
                "n_rows_processed": int(len(y_stub)),
                **real_split,
            }
        ),
        encoding="utf-8",
    )

    subprocess.run(["git", "add", ".gitignore", "DECISIONS.md", "src_stub.py"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "frozen source"], cwd=tmp_path, check=True, capture_output=True)

    env_meta = collect_environment_metadata(device="cpu", cpu_threads=4, repo_root=tmp_path)
    manifest = generate_freeze_manifest(
        cfg=cfg,
        approved_tier="tier1",
        approved_datasets=["pol"],
        approved_seeds=[42],
        approved_environments=[env_meta["environment_id"]],
        decisions_approval_ref="DECISIONS.md#FREEZE",
        approved_by_human="Technical Lead",
        repo_root=tmp_path,
    )
    manifest_path = manifests_dir / "freeze_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Gitignored freeze_manifest + extra results artifacts must NOT make tracked tree dirty (A1).
    (tmp_path / "results" / "raw").mkdir(parents=True, exist_ok=True)
    (tmp_path / "results" / "raw" / "artifact.csv").write_text("dummy\n", encoding="utf-8")
    validated = validate_freeze_manifest(manifest_path, cfg, ["pol"], [42], env_meta, repo_root=tmp_path)
    assert validated["git_commit"] == env_meta["git_commit"]

    # Unapproved environment must fail closed (A4).
    bad_env = dict(env_meta, environment_id="env_other_gpu")
    with pytest.raises(ValueError, match="approved_environments"):
        validate_freeze_manifest(manifest_path, cfg, ["pol"], [42], bad_env, repo_root=tmp_path)

    # Dirty tracked source must fail closed (V5.2).
    (tmp_path / "src_stub.py").write_text("x = 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="dirty"):
        validate_freeze_manifest(manifest_path, cfg, ["pol"], [42], env_meta, repo_root=tmp_path)

    # CLI --generate-freeze-manifest must fail closed when config has frozen=False.
    unfrozen_cfg = copy.deepcopy(repo_config)
    unfrozen_cfg["frozen"] = False
    unfrozen_cfg_path = tmp_path / "unfrozen_experiment.yaml"
    unfrozen_cfg_path.write_text(yaml.safe_dump(unfrozen_cfg, sort_keys=False), encoding="utf-8")
    gen_proc = subprocess.run(
        [
            __import__("sys").executable,
            "run_experiment.py",
            "--config",
            str(unfrozen_cfg_path),
            "--generate-freeze-manifest",
            "--approved-by",
            "Technical Lead",
            "--decisions-ref",
            "DECISIONS.md#FREEZE",
            "--out",
            str(tmp_path / "should_not_exist.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert gen_proc.returncode == 2
    assert not (tmp_path / "should_not_exist.json").exists()


def test_v53_v54_atomic_resume_retry_and_no_overwrite(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    sel_dir = tmp_path / "sel"
    sel_dir.mkdir(parents=True, exist_ok=True)

    exec_key_1 = "exec_aaa111222333"
    exec_key_changed = "exec_bbb444555666"
    stem = f"pol_E2_rf_filter_N100_seed42__{exec_key_1}"

    base_row = {
        "run_id": f"{stem}__a01",
        "experiment": "E2",
        "dataset": "pol",
        "openml_id": 44122,
        "model": "rf_filter",
        "condition": "N100",
        "noise_ratio": 1.0,
        "n_original_features": 26,
        "n_noise_features": 26,
        "n_selected_features": 26,
        "n_train": 7036,
        "repeat_seed": 42,
        "split_seed": 42,
        "subsample_seed": 43,
        "noise_seed": "tr=1;val=2;te=3",
        "model_seed": 75195878,
        "selector_seed": 188580404,
        "split_id": "split_abc",
        "val_accuracy": 0.91,
        "val_macro_f1": 0.91,
        "test_accuracy": 0.90,
        "test_macro_f1": 0.90,
        "test_roc_auc": 0.95,
        "selector_time": 1.0,
        "train_time": 2.0,
        "total_fit_time": 3.0,
        "epochs_run": 10,
        "best_epoch": 8,
        "n_params": 1000,
        "selected_original_count": 20,
        "selected_noise_count": 6,
        "config_id": "cfg_123",
        "git_commit": "abc123",
        "environment_id": "env_1",
        "device": "cpu",
        "status": "failed",
        "notes": "final",
    }

    # Attempt 1 fails -> must NOT be skipped by resume.
    assert next_attempt_id(raw_dir, stem) == 1
    write_failed_run_atomic(
        raw_dir / f"{stem}__a01.csv",
        raw_dir / f"{stem}__a01.meta.json",
        raw_dir / f"{stem}__a01.error.txt",
        base_row,
        {"phase": "final", "execution_key": exec_key_1, "attempt_id": 1},
        "Traceback...\n",
        phase="final",
    )
    assert find_completed_execution(raw_dir, exec_key_1, required_phase="final") is None

    # Attempt 2 succeeds with missing selected_features artifact -> still NOT skipped!
    assert next_attempt_id(raw_dir, stem) == 2
    sel_file = sel_dir / f"{stem}__a02.json"
    ok_row = dict(base_row, run_id=f"{stem}__a02", status="success")
    write_run_record_atomic(
        raw_dir / f"{stem}__a02.csv",
        raw_dir / f"{stem}__a02.meta.json",
        ok_row,
        {"phase": "final", "execution_key": exec_key_1, "attempt_id": 2, "selected_features_path": str(sel_file)},
        phase="final",
    )
    assert find_completed_execution(raw_dir, exec_key_1, required_phase="final") is None

    # Once selected_features artifact exists -> resume finds and skips!
    sel_file.write_text(json.dumps({"selected_indices": list(range(26))}), encoding="utf-8")
    found = find_completed_execution(raw_dir, exec_key_1, required_phase="final")
    assert found == raw_dir / f"{stem}__a02.csv"

    # Changed execution_key (config/env/commit/seed change) or wrong phase -> NOT skipped!
    assert find_completed_execution(raw_dir, exec_key_changed, required_phase="final") is None
    assert find_completed_execution(raw_dir, exec_key_1, required_phase="pilot") is None
    # Attempt 1 failed CSV remains intact (never overwritten).
    with (raw_dir / f"{stem}__a01.csv").open("r", encoding="utf-8") as f:
        assert list(csv.DictReader(f))[0]["status"] == "failed"
