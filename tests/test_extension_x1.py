"""Tests for X1 extension isolation (EV1.1), identities (EV1.3), storage/resume (EV1.4), block freeze guard (EV1.5), and matrix counts."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from src.config import collect_environment_metadata, compute_config_sha256, compute_scientific_cell_key, derive_noise_seeds
from src.ext_config import (
    build_core_artifact_inventory,
    compute_ext_execution_key,
    compute_ext_scientific_cell_key,
    compute_ext_tuning_identity_key,
    derive_e3_extra_noise_seed,
    generate_extension_freeze_manifest,
    load_extension_config,
    resolve_safe_extension_path,
    summarize_extension_block_matrix,
    validate_extension_freeze_manifest,
    verify_core_artifact_inventory,
)
from src.storage import find_completed_execution, next_attempt_id, write_failed_run_atomic, write_run_record_atomic


def test_ev11_path_isolation_rejects_core_traversal_and_symlinks(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "configs").mkdir(parents=True)
    (tmp_path / "configs" / "experiment.yaml").write_text("frozen: true\n", encoding="utf-8")
    (tmp_path / "DECISIONS.md").write_text("# Core\n", encoding="utf-8")
    (tmp_path / "results" / "raw").mkdir(parents=True)
    (tmp_path / "results" / "manifests").mkdir(parents=True)
    (tmp_path / "results" / "extended" / "a" / "manifests").mkdir(parents=True)

    # Absent target inside allowed block root succeeds
    ok = resolve_safe_extension_path(
        "results/extended/a/manifests/preflight_eye_movements.json",
        "results/extended/a",
        repo_root=tmp_path,
    )
    assert ok == (tmp_path / "results" / "extended" / "a" / "manifests" / "preflight_eye_movements.json").resolve()

    # Core targets, sibling block escape, parent traversal, absolute path must fail closed
    for bad in (
        "results/raw/foo.csv",
        "results/manifests/freeze_manifest.json",
        "configs/experiment.yaml",
        "DECISIONS.md",
        "results/extended/e3/raw/foo.csv",
        "../outside.json",
        "D:/abs/path.json",
    ):
        with pytest.raises(ValueError):
            resolve_safe_extension_path(bad, "results/extended/a", repo_root=tmp_path)

    # Symlink/junction pointing outside allowed root must fail even when leaf target does not exist yet
    outside_dir = tmp_path / "outside_core"
    outside_dir.mkdir()
    link_dir = tmp_path / "results" / "extended" / "a" / "linked_raw"
    link_created = False
    if sys.platform == "win32":
        proc = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link_dir), str(outside_dir)],
            check=False, capture_output=True, text=True,
        )
        link_created = proc.returncode == 0
    else:
        try:
            os.symlink(outside_dir, link_dir, target_is_directory=True)
            link_created = True
        except OSError:
            link_created = False

    if link_created:
        with pytest.raises(ValueError, match="symlink|junction|escapes"):
            resolve_safe_extension_path(
                "results/extended/a/linked_raw/new_file.csv",
                "results/extended/a",
                repo_root=tmp_path,
            )
    else:
        # Sandbox prohibits OS reparse-point creation; verify guard directly via _has_reparse_or_link + resolve escape.
        import src.ext_config as ext_cfg_mod

        link_dir.mkdir()
        monkeypatch.setattr(ext_cfg_mod, "_has_reparse_or_link", lambda p: p == link_dir)
        with pytest.raises(ValueError, match="symlink|junction"):
            resolve_safe_extension_path(
                "results/extended/a/linked_raw/new_file.csv",
                "results/extended/a",
                repo_root=tmp_path,
            )


def test_ev11_core_artifact_inventory_detects_tampering(tmp_path: Path) -> None:
    (tmp_path / "configs").mkdir(parents=True)
    (tmp_path / "configs" / "experiment.yaml").write_text("frozen: true\n", encoding="utf-8")
    (tmp_path / "DECISIONS.md").write_text("# Core\n", encoding="utf-8")
    (tmp_path / "results" / "raw").mkdir(parents=True)
    (tmp_path / "results" / "raw" / "r1.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    backup = tmp_path / "backup.zip"
    backup.write_bytes(b"zipbytes")

    inv = build_core_artifact_inventory(repo_root=tmp_path, external_backup_path=backup)
    assert inv["core_file_count"] == 3
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps(inv), encoding="utf-8")

    ok_res = verify_core_artifact_inventory(baseline, repo_root=tmp_path, external_backup_path=backup)
    assert ok_res["status"] == "PASS"

    # Mutate core file -> FAIL
    (tmp_path / "results" / "raw" / "r1.csv").write_text("a,b\n1,9\n", encoding="utf-8")
    tamper_res = verify_core_artifact_inventory(baseline, repo_root=tmp_path, external_backup_path=backup)
    assert tamper_res["status"] == "FAIL"
    assert tamper_res["modified"] == ["results/raw/r1.csv"]


def test_ev13_extension_identities_distinct_across_dimensions_and_extra_seed() -> None:
    k_core = compute_scientific_cell_key("E2", "MiniBooNE", "snap1", "N100", "mlp", 42, "split1", "cfg1")
    k_5k = compute_ext_scientific_cell_key("e3", "MiniBooNE", "snap1", "split1", "sub_5k", 5000, "E3", "N100", 50, "mlp", "none", 100, 42, "ext1")
    k_10k = compute_ext_scientific_cell_key("e3", "MiniBooNE", "snap1", "split1", "sub_10k", 10000, "E3", "N100", 50, "mlp", "none", 100, 42, "ext1")
    k_e4_25 = compute_ext_scientific_cell_key("e4", "MiniBooNE", "snap1", "split1", "sub_10k", 10000, "E4", "N100", 50, "rf_filter", "rf_filter", 25, 42, "ext2")
    k_e4_75 = compute_ext_scientific_cell_key("e4", "MiniBooNE", "snap1", "split1", "sub_10k", 10000, "E4", "N100", 50, "rf_filter", "rf_filter", 75, 42, "ext2")
    k_tune = compute_ext_tuning_identity_key("a", "eye_movements", "snap_a", "split_a", "mlp", "mlp_c1", "eff1", 42, "exta")

    assert len({k_core, k_5k, k_10k, k_e4_25, k_e4_75, k_tune}) == 6
    assert not k_5k.startswith("cell_")
    assert k_5k.startswith("extcell_")
    assert k_tune.startswith("exttune_")

    e_cpu = compute_ext_execution_key(k_5k, "e3", "final", "abc", "env1", "cpu", 4)
    e_pilot = compute_ext_execution_key(k_5k, "e3", "pilot", "abc", "env1", "cpu", 4)
    assert e_cpu != e_pilot

    for ds in ("pol", "MiniBooNE", "jannis"):
        for s in (42, 21, 84):
            extra = derive_e3_extra_noise_seed(ds, s)
            assert extra not in set(derive_noise_seeds(ds, s).values())


def test_ev14_isolated_atomic_resume_and_no_overwrite(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    exec_key = "extexec_001122334455"
    stem = f"eye_movements_E2_mlp_N100_seed42__{exec_key}"
    base_row = {
        "run_id": f"{stem}__a01", "experiment": "E2", "dataset": "eye_movements", "openml_id": 44130,
        "model": "mlp", "condition": "N100", "noise_ratio": 1.0, "n_original_features": 20,
        "n_noise_features": 20, "n_selected_features": 40, "n_train": 5325, "repeat_seed": 42,
        "split_seed": 42, "subsample_seed": 43, "noise_seed": "tr=1;val=2;te=3", "model_seed": 11,
        "selector_seed": None, "split_id": "split_em", "val_accuracy": 0.7, "val_macro_f1": 0.7,
        "test_accuracy": 0.69, "test_macro_f1": 0.69, "test_roc_auc": 0.75, "selector_time": 0.0,
        "train_time": 1.2, "total_fit_time": 1.2, "epochs_run": 10, "best_epoch": 5, "n_params": 100,
        "selected_original_count": 20, "selected_noise_count": 20, "config_id": "extcfg_a_1",
        "git_commit": "abc", "environment_id": "env1", "device": "cpu", "status": "failed", "notes": "ext",
    }
    write_failed_run_atomic(
        raw_dir / f"{stem}__a01.csv", raw_dir / f"{stem}__a01.meta.json", raw_dir / f"{stem}__a01.error.txt",
        base_row, {"phase": "final", "execution_key": exec_key, "attempt_id": 1}, "err\n", phase="final",
    )
    assert find_completed_execution(raw_dir, exec_key, required_phase="final") is None
    assert next_attempt_id(raw_dir, stem) == 2

    ok_row = dict(base_row, run_id=f"{stem}__a02", status="success")
    write_run_record_atomic(
        raw_dir / f"{stem}__a02.csv", raw_dir / f"{stem}__a02.meta.json",
        ok_row, {"phase": "final", "execution_key": exec_key, "attempt_id": 2}, phase="final",
    )
    assert find_completed_execution(raw_dir, exec_key, required_phase="final") == raw_dir / f"{stem}__a02.csv"


def test_ev15_block_scoped_freeze_live_vs_historical_and_negative_guards(tmp_path: Path) -> None:
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test Lead"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "lead@example.com"], cwd=tmp_path, check=True, capture_output=True)
    (tmp_path / ".gitignore").write_text("results/\n", encoding="utf-8")
    (tmp_path / "src_file.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", ".gitignore", "src_file.py"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "frozen block e4"], cwd=tmp_path, check=True, capture_output=True)

    cfg = copy.deepcopy(load_extension_config("configs/extension_e4.yaml"))
    cfg["frozen"] = True
    env_meta = collect_environment_metadata(device="cpu", cpu_threads=4, repo_root=tmp_path)
    scope = {"datasets": ["pol", "MiniBooNE", "jannis"], "budget_ratios": [0.25, 0.50, 0.75], "repeat_seeds": [42, 21, 84]}
    deps = {"core_config_sha256": cfg["core_reference"]["expected_core_config_sha256"], "ranking_bundle": "rank_ok"}

    manifest = generate_extension_freeze_manifest(
        cfg=cfg,
        approved_environments=[env_meta["environment_id"]],
        decisions_approval_ref="docs/EXTENSION_DECISIONS.md#FREEZE-E4",
        approved_by_human="Technical Lead",
        dependency_fingerprints=deps,
        scope_payload=scope,
        repo_root=tmp_path,
    )
    mpath = tmp_path / "results" / "extended" / "e4" / "manifests" / "freeze_manifest_e4.json"
    mpath.parent.mkdir(parents=True, exist_ok=True)
    mpath.write_text(json.dumps(manifest), encoding="utf-8")

    # Live passes cleanly
    assert validate_extension_freeze_manifest(mpath, cfg, "e4", scope, env_meta, mode="live", expected_dependency_fingerprints=deps, repo_root=tmp_path)["study_block"] == "e4"

    # Negative guards
    with pytest.raises(ValueError, match="Block freeze scope mismatch"):
        validate_extension_freeze_manifest(mpath, cfg, "a", scope, env_meta, mode="live", repo_root=tmp_path)
    with pytest.raises(ValueError, match="Dependency fingerprint"):
        validate_extension_freeze_manifest(mpath, cfg, "e4", scope, env_meta, mode="live", expected_dependency_fingerprints={"ranking_bundle": "tampered"}, repo_root=tmp_path)
    with pytest.raises(ValueError, match="outside approved"):
        validate_extension_freeze_manifest(mpath, cfg, "e4", {"datasets": ["pol", "eye_movements"]}, env_meta, mode="live", repo_root=tmp_path)
    with pytest.raises(ValueError, match="approved_environments"):
        validate_extension_freeze_manifest(mpath, cfg, "e4", scope, dict(env_meta, environment_id="env_other"), mode="live", repo_root=tmp_path)

    # Core freeze manifest cannot authorize extension (store inside gitignored results/ so tree stays clean)
    core_m = tmp_path / "results" / "core_freeze.json"
    core_m.write_text(json.dumps({"config_sha256": compute_config_sha256(cfg), "approved_by_human": "Lead"}), encoding="utf-8")
    with pytest.raises(ValueError, match="non-extension"):
        validate_extension_freeze_manifest(core_m, cfg, "e4", scope, env_meta, mode="live", repo_root=tmp_path)

    # Move HEAD forward -> live fails on commit mismatch, historical passes (EA1)!
    (tmp_path / "src_file.py").write_text("x = 2\n", encoding="utf-8")
    subprocess.run(["git", "add", "src_file.py"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "next block work"], cwd=tmp_path, check=True, capture_output=True)
    with pytest.raises(ValueError, match="Live HEAD commit mismatch"):
        validate_extension_freeze_manifest(mpath, cfg, "e4", scope, env_meta, mode="live", repo_root=tmp_path)
    hist = validate_extension_freeze_manifest(mpath, cfg, "e4", scope, env_meta, mode="historical", expected_dependency_fingerprints=deps, repo_root=tmp_path)
    assert hist["config_id"] == manifest["config_id"]

    # Dirty tree check on live mode
    (tmp_path / "src_file.py").write_text("x = 3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="dirty"):
        validate_extension_freeze_manifest(mpath, cfg, "e4", scope, env_meta, mode="live", repo_root=tmp_path)


def test_x1_three_block_configs_dry_run_counts_and_cli_fail_closed() -> None:
    cfg_a = load_extension_config("configs/extension_a.yaml")
    cfg_e3 = load_extension_config("configs/extension_e3.yaml")
    cfg_e4 = load_extension_config("configs/extension_e4.yaml")

    assert cfg_a["frozen"] is False and cfg_e3["frozen"] is False and cfg_e4["frozen"] is False
    sa = summarize_extension_block_matrix(cfg_a)
    se3 = summarize_extension_block_matrix(cfg_e3)
    se4 = summarize_extension_block_matrix(cfg_e4)

    assert (sa["unique_new_predictor_fits"], sa["new_rf_selector_fits"], sa["new_alias_rows"], sa["logical_result_rows_block"], sa["max_clean_tuning_fits"]) == (96, 24, 24, 120, 20)
    assert (se3["unique_new_predictor_fits"], se3["new_rf_selector_fits"], se3["new_alias_rows"], se3["source_core_references"], se3["logical_result_rows_e3_view"]) == (72, 12, 24, 48, 144)
    assert (se4["unique_new_predictor_fits"], se4["new_rf_selector_fits"], se4["source_core_budget_references"], se4["source_core_mlp_references_separate"], se4["logical_budget_rows_e4_view"]) == (36, 0, 18, 9, 54)
    assert sa["unique_new_predictor_fits"] + se3["unique_new_predictor_fits"] + se4["unique_new_predictor_fits"] == 204
    assert sa["new_rf_selector_fits"] + se3["new_rf_selector_fits"] + se4["new_rf_selector_fits"] == 36

    proc = subprocess.run(
        [sys.executable, "run_extension.py", "--block", "a", "--final"],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 2
