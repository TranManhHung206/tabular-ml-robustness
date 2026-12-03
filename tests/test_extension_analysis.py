"""Tests for X5 Integrated Study offline historical analysis, EV5.2 contracts, X5-C1/C2 checks, and inventory preservation."""

from __future__ import annotations

import csv
import json
import math
import shutil
from pathlib import Path

import pytest

import src.data as data_mod
import src.ext_analysis as ext_ana_mod
import src.ext_config as ext_cfg_mod
import src.ext_e3 as ext_e3_mod
import src.ext_e4 as ext_e4_mod
import src.models as models_mod
from src.metrics import aggregate_mean_sd, compute_paired_deltas, compute_robustness_drops


def test_x5_ev52_paired_aggregation_ddof1_single_seed_na_and_signed_deltas() -> None:
    # 1. Negative degradation (accuracy improves under noise) must retain negative sign
    abs_drop, rel_drop = compute_robustness_drops(acc_n0=0.80, acc_nx=0.82)
    assert abs_drop == pytest.approx(-2.0)
    assert rel_drop == pytest.approx(-2.5)

    # 2. Signed Delta_RF and Delta_Ranking (negative Δ_RF like eye_movements must retain negative sign)
    drf, drk = compute_paired_deltas(acc_rf=0.60, acc_mlp=0.63, acc_random=0.58)
    assert drf == pytest.approx(-3.0)
    assert drk == pytest.approx(2.0)

    # 3. Sample SD uses ddof=1; n=1 returns sd=None (NA in CSV)
    ag3 = aggregate_mean_sd([-3.0, -1.0, 1.0])
    assert ag3["n"] == 3
    assert ag3["mean"] == pytest.approx(-1.0)
    assert ag3["sd"] == pytest.approx(2.0)

    ag1 = aggregate_mean_sd([-3.0])
    assert ag1["n"] == 1
    assert ag1["mean"] == pytest.approx(-3.0)
    assert ag1["sd"] is None


def test_x5_c1_rejects_contradictory_patience_and_missing_sources_fail_closed(tmp_path: Path) -> None:
    root = Path(".").resolve()
    core_cfg_p = root / "configs/experiment.yaml"
    if not core_cfg_p.exists():
        pytest.skip("Repo configs missing.")

    import yaml

    cfg = yaml.safe_load(core_cfg_p.read_text(encoding="utf-8"))
    # Synthetic src/models.py and src/preprocessing.py check in tmp_path
    (tmp_path / "src").mkdir(parents=True, exist_ok=True)
    shutil.copy2(root / "src/models.py", tmp_path / "src/models.py")
    shutil.copy2(root / "src/preprocessing.py", tmp_path / "src/preprocessing.py")

    bad_runs = [{"run_id": "bad_mlp_1", "epochs_run": 25, "best_epoch": 15}]  # gap=10 != 15
    res_bad = ext_ana_mod.verify_x5_c1_methodology(tmp_path, {"core": cfg}, bad_runs)
    assert res_bad["status"] == "FAIL"
    assert res_bad["confirmed_reporting_correction_only"] is False
    assert "ep-best=10 != 15" in str(res_bad["patience_mismatches"])

    good_runs = [{"run_id": "ok_mlp_1", "epochs_run": 30, "best_epoch": 15}, {"run_id": "ok_mlp_max", "epochs_run": 100, "best_epoch": 92}]
    res_good = ext_ana_mod.verify_x5_c1_methodology(tmp_path, {"core": cfg}, good_runs)
    assert res_good["status"] == "PASS"

    # Fail-closed when manifests are missing (never silently returns partial PASS)
    with pytest.raises(FileNotFoundError):
        ext_ana_mod.analyze_integrated_study(repo_root=tmp_path)


def test_x5_c2_not_verified_blocks_full_integrated_pass_unit(tmp_path: Path) -> None:
    """Release-readiness guard: X5-C2 NOT_VERIFIED or FAIL must never yield FULL_INTEGRATED_PASS."""
    c1_pass = {"check_id": "X5-C1", "status": "PASS"}
    c2_pass = {"check_id": "X5-C2", "status": "PASS"}
    c2_not_ver = {"check_id": "X5-C2", "status": "NOT_VERIFIED", "reason": "missing inventory"}

    assert ext_ana_mod._determine_integrated_audit_status(c1_pass, c2_pass, []) == "FULL_INTEGRATED_PASS"
    assert (
        ext_ana_mod._determine_integrated_audit_status(c1_pass, c2_not_ver, [])
        == "INCOMPLETE_AUDIT_X5_C2_NOT_VERIFIED"
    )
    assert (
        ext_ana_mod._determine_integrated_audit_status(c1_pass, c2_pass, [{"issue_type": "x"}])
        == "INTEGRATED_AUDIT_ISSUES_DETECTED"
    )

    # Verify verify_x5_c2_batch1_log_prefix returns NOT_VERIFIED when inventory missing or prefix corrupted
    res_missing = ext_ana_mod.verify_x5_c2_batch1_log_prefix(tmp_path, "extcfg_e3_6188a6387f22")
    assert res_missing["status"] == "NOT_VERIFIED"
    assert ext_ana_mod._determine_integrated_audit_status(c1_pass, res_missing, []) != "FULL_INTEGRATED_PASS"

    log_p = tmp_path / "results/extended/e3/logs/execution_batch_log.jsonl"
    inv_p = tmp_path / "results/extended/logs/block_e3_batch1_artifact_inventory.json"
    log_p.parent.mkdir(parents=True, exist_ok=True)
    inv_p.parent.mkdir(parents=True, exist_ok=True)
    log_p.write_text('{"corrupt": true}\n', encoding="utf-8")
    inv_p.write_text(
        json.dumps({
            "files": {
                "results/extended/e3/logs/execution_batch_log.jsonl": {
                    "size_bytes": 10,
                    "sha256": "0" * 64,
                }
            }
        }),
        encoding="utf-8",
    )
    res_bad_prefix = ext_ana_mod.verify_x5_c2_batch1_log_prefix(tmp_path, "extcfg_e3_6188a6387f22")
    assert res_bad_prefix["status"] == "NOT_VERIFIED"
    assert ext_ana_mod._determine_integrated_audit_status(c1_pass, res_bad_prefix, []) != "FULL_INTEGRATED_PASS"


def test_x5_isolated_out_dir_guard(tmp_path: Path) -> None:
    """Allow isolated integrated_* output directories while blocking core/block overwrite paths."""
    p_orig = ext_ana_mod._resolve_safe_integrated_output_dir(None, repo_root=tmp_path)
    assert p_orig == (tmp_path / "results/extended/integrated").resolve()
    p_rev = ext_ana_mod._resolve_safe_integrated_output_dir("results/extended/integrated_rev1", repo_root=tmp_path)
    assert p_rev == (tmp_path / "results/extended/integrated_rev1").resolve()

    for bad_dir in (
        "results/extended/a",
        "results/extended/e3",
        "results/extended/e4",
        "results/extended/logs",
        "results/raw",
        "../outside",
    ):
        with pytest.raises(ValueError):
            ext_ana_mod._resolve_safe_integrated_output_dir(bad_dir, repo_root=tmp_path)


def test_x5_offline_integrated_analysis_on_copied_real_archives(tmp_path: Path, monkeypatch) -> None:
    """Archive-dependent integration test: skips on a clean git clone lacking gitignored results/."""
    root = Path(".").resolve()
    req_manifests = [
        root / "results/manifests/freeze_manifest.json",
        root / "results/extended/a/manifests/freeze_manifest_a.json",
        root / "results/extended/e4/manifests/freeze_manifest_e4.json",
        root / "results/extended/e3/manifests/freeze_manifest_e3.json",
        root / "results/extended/logs/block_e3_batch1_artifact_inventory.json",
    ]
    if not all(p.exists() for p in req_manifests):
        pytest.skip("Real historical freeze manifests not all present in workspace.")

    # Fail test if ANY training, test prediction, or OpenML download function is called during X5
    def _forbid(*args, **kwargs):
        raise AssertionError("X5 integrated analysis must NOT call OpenML fetch, model training, or test evaluation!")

    monkeypatch.setattr(data_mod, "fetch_openml_dataset", _forbid)
    monkeypatch.setattr(ext_e3_mod, "fetch_openml_dataset", _forbid)
    monkeypatch.setattr(models_mod, "train_mlp", _forbid)
    monkeypatch.setattr(models_mod, "train_xgboost", _forbid)
    monkeypatch.setattr(models_mod, "evaluate_model", _forbid)

    # Copy read-only configs, src inspection targets, manifests, raw, selected_features, tuning/pilot logs into tmp_path
    shutil.copytree(root / "configs", tmp_path / "configs")
    (tmp_path / "src").mkdir(parents=True, exist_ok=True)
    shutil.copy2(root / "src/models.py", tmp_path / "src/models.py")
    shutil.copy2(root / "src/preprocessing.py", tmp_path / "src/preprocessing.py")

    for rel_dir in (
        "results/manifests",
        "results/raw",
        "results/selected_features/final",
        "results/tuning",
        "results/pilot",
        "results/extended/a/manifests",
        "results/extended/a/raw",
        "results/extended/a/selected_features",
        "results/extended/a/tuning",
        "results/extended/a/pilot",
        "results/extended/e4/manifests",
        "results/extended/e4/raw",
        "results/extended/e4/selected_features",
        "results/extended/e4/pilot",
        "results/extended/e3/manifests",
        "results/extended/e3/raw",
        "results/extended/e3/selected_features",
        "results/extended/e3/pilot",
        "results/extended/e3/summary",
        "results/extended/e3/summary_batch1",
        "results/extended/e3/figures",
        "results/extended/e3/handoff",
        "results/extended/e3/logs",
        "results/extended/logs",
    ):
        src_d = root / rel_dir
        if src_d.exists():
            shutil.copytree(src_d, tmp_path / rel_dir, dirs_exist_ok=True)

    summary = ext_ana_mod.analyze_integrated_study(repo_root=tmp_path)
    assert summary["audit_status"] == "FULL_INTEGRATED_PASS"
    assert summary["training_invoked"] is False
    assert summary["new_test_predictions_invoked"] is False
    assert summary["provenance_verification_mode"] == "historical_archived_metadata"
    assert summary["actual_raw_snapshot_verified_during_analysis"] is False

    assert summary["x5_c1_methodology_verification"]["status"] == "PASS"
    assert summary["x5_c1_methodology_verification"]["unique_mlp_family_runs_checked"] == 264  # 108 Core + 72 A + 36 E4 + 48 E3
    assert summary["x5_c2_batch1_prefix_verification"]["status"] == "PASS"
    assert summary["x5_c2_batch1_prefix_verification"]["immutable_files_preserved_byte_identically"] == 68

    vc = summary["analytical_view_counts"]
    assert vc["e1_e2_integrated"] == {"datasets": 5, "unique_predictors": 240, "aliases": 60, "logical_rows": 300}
    assert vc["e3_sample_size"] == {"new_predictors": 72, "new_aliases": 24, "historical_core_unique_refs": 36, "historical_core_aliases": 12, "logical_rows": 144}
    assert vc["e4_feature_budget"] == {"new_predictors": 36, "historical_core_50pct_refs": 18, "logical_budget_rows": 54, "separate_core_full_mlp_refs": 9}
    assert vc["source_reference_map_rows"] == 507

    db = summary["deduplicated_actual_budget"]
    assert db["unique_final_predictors"] == 348
    assert db["unique_final_rf_fits"] == 72
    assert db["clean_tuning_fits"] == 50
    assert summary["n_missing_or_conflicts"] == 0
    assert len(summary["figures_generated"]) == 6

    # Verify E2 cell sign summary includes negative eye_movements cells
    with (tmp_path / "results/extended/integrated/tables/e2_cell_sign_summary.csv").open(encoding="utf-8") as f:
        signs = {(r["cohort_scope"], r["metric"]): r for r in csv.DictReader(f)}
    comb_drf = signs[("combined_5_datasets", "delta_rf_pp")]
    assert int(comb_drf["n_dataset_condition_cells"]) == 15
    assert int(comb_drf["mean_positive_cells"]) + int(comb_drf["mean_negative_cells"]) + int(comb_drf["mean_zero_cells"]) == 15
    assert int(comb_drf["mean_negative_cells"]) >= 1

    # Targeted negative test: missing Batch 1 inventory (X5-C2 NOT_VERIFIED) must block FULL_INTEGRATED_PASS & return CLI exit 1
    b1_inv = tmp_path / "results/extended/logs/block_e3_batch1_artifact_inventory.json"
    b1_backup = b1_inv.read_bytes()
    b1_inv.unlink()
    try:
        incomplete_summary = ext_ana_mod.analyze_integrated_study(
            repo_root=tmp_path,
            out_dir="results/extended/integrated_rev1",
        )
        assert incomplete_summary["x5_c2_batch1_prefix_verification"]["status"] == "NOT_VERIFIED"
        assert incomplete_summary["audit_status"] == "INCOMPLETE_AUDIT_X5_C2_NOT_VERIFIED"
        assert incomplete_summary["output_dir"] == "results/extended/integrated_rev1"

        import analyze_extension as cli_mod

        monkeypatch.chdir(tmp_path)
        rc = cli_mod.main(["--block", "integrated", "--out-dir", "results/extended/integrated_rev1"])
        assert rc == 1
    finally:
        b1_inv.write_bytes(b1_backup)

    # Negative test: corrupting one historical E4 record MUST fail closed rather than silently exclude
    one_e4_csv = sorted((tmp_path / "results/extended/e4/raw").glob("*.csv"))[0]
    one_e4_csv.write_text(one_e4_csv.read_text(encoding="utf-8").replace(",success,", ",corrupt,"), encoding="utf-8")
    with pytest.raises(ValueError, match="E4 record validation failed"):
        ext_ana_mod.analyze_integrated_study(repo_root=tmp_path)
