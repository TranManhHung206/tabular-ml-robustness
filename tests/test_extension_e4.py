"""Tests for Block E4 (Feature Budget Sensitivity): EV4.1 audit, ranking slicing, smoke test, F1-F6 runner/analyzer, and Block A historical regression."""

from __future__ import annotations

import copy
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

import run_extension as run_ext_cli
import src.data as data_mod
import src.ext_e4 as ext_e4_mod
from analyze_extension import analyze_block_a_results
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
    encode_binary_target,
)
from src.ext_config import (
    build_block_a_artifact_inventory,
    build_block_e4_freeze_scope,
    compute_ext_execution_key,
    compute_ext_scientific_cell_key,
    generate_extension_freeze_manifest,
    load_extension_config,
    resolve_safe_extension_path,
    summarize_extension_block_matrix,
    to_repo_relative_posix,
    validate_extension_freeze_manifest,
    verify_block_a_artifact_inventory,
)
from src.feature_selection import apply_selected_features, select_random_features, select_rf_features
from src.metrics import compute_selection_diagnostics
from src.models import evaluate_model, train_mlp
from src.noise import compute_dn, generate_split_noise_pool, inject_noise_split, inject_training_bundle_noise
from src.preprocessing import preprocess_training_bundle, transform_features
from src.storage import (
    CANONICAL_CSV_COLUMNS,
    write_json_atomic,
    write_run_record_atomic,
    write_selected_features_atomic,
)


def _make_synth_df(seed_offset: int, n_rows: int, n_features: int):
    import pandas as pd

    rng = np.random.default_rng(2000 + seed_offset)
    X = rng.normal(0.0, 1.0, size=(n_rows, n_features))
    logits = 1.5 * X[:, 0] - 1.1 * X[:, 1] + 0.5 * X[:, 2]
    y = (logits > 0.0).astype(np.int64)
    cols = [f"f_{i}" for i in range(n_features)]
    return pd.DataFrame(X, columns=cols), pd.Series(y, name="label")


def _prepare_temp_e4_repo(tmp_path: Path, frozen: bool = True) -> dict:
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test Lead"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "lead@example.com"], cwd=tmp_path, check=True, capture_output=True)
    (tmp_path / ".gitignore").write_text("results/\ndata/cache/\n", encoding="utf-8")
    (tmp_path / "src_stub.py").write_text("version = 1\n", encoding="utf-8")

    real_core_cfg = load_config("configs/experiment.yaml")
    core_cfg = copy.deepcopy(real_core_cfg)
    core_cfg["selection"]["rf_pilot"]["n_estimators"] = 10
    core_cfg["models"]["mlp_training"]["max_epochs"] = 2
    core_cfg["models"]["mlp_training"]["patience"] = 1

    e4_cfg = copy.deepcopy(load_extension_config("configs/extension_e4.yaml"))
    e4_cfg["selection"]["rf_final"]["n_estimators"] = 10
    e4_cfg["models"]["mlp_training"]["max_epochs"] = 2
    e4_cfg["models"]["mlp_training"]["patience"] = 1
    core_sha = compute_config_sha256(core_cfg)
    core_cfg_id = f"cfg_{core_sha[:12]}"
    e4_cfg["core_reference"]["expected_core_config_sha256"] = core_sha

    (tmp_path / "configs").mkdir(parents=True, exist_ok=True)
    (tmp_path / "configs" / "experiment.yaml").write_text(yaml.safe_dump(core_cfg, sort_keys=False), encoding="utf-8")

    env_meta = collect_environment_metadata(device="cpu", cpu_threads=4, repo_root=tmp_path)
    e4_cfg["execution"]["approved_environments"] = [env_meta["environment_id"]]
    e4_cfg["frozen"] = frozen
    (tmp_path / "configs" / "extension_e4.yaml").write_text(yaml.safe_dump(e4_cfg, sort_keys=False), encoding="utf-8")

    subprocess.run(
        ["git", "add", ".gitignore", "src_stub.py", "configs/experiment.yaml", "configs/extension_e4.yaml"],
        cwd=tmp_path, check=True, capture_output=True,
    )
    subprocess.run(["git", "commit", "-m", "init e4 repo"], cwd=tmp_path, check=True, capture_output=True)
    env_meta = collect_environment_metadata(device="cpu", cpu_threads=4, repo_root=tmp_path)
    core_git = env_meta["git_commit"]

    core_manifests = tmp_path / "results" / "manifests"
    core_raw = tmp_path / "results" / "raw"
    core_sel = tmp_path / "results" / "selected_features" / "final"
    core_manifests.mkdir(parents=True, exist_ok=True)
    core_raw.mkdir(parents=True, exist_ok=True)
    core_sel.mkdir(parents=True, exist_ok=True)
    (tmp_path / "data" / "cache").mkdir(parents=True, exist_ok=True)

    ds_specs = (("pol", 44122, 26), ("MiniBooNE", 44128, 50), ("jannis", 45021, 54))
    core_snaps: dict[str, str] = {}
    core_splits: dict[str, str] = {}
    raw_frames: dict[str, tuple] = {}
    contexts: dict[str, dict] = {}

    for idx, (ds, oid, d0) in enumerate(ds_specs):
        X_df, y_s = _make_synth_df(idx, n_rows=200, n_features=d0)
        y_enc, _ = encode_binary_target(y_s)
        snap = compute_dataframe_snapshot_sha256(X_df, y_s)
        sp = create_fixed_splits(y_enc, train_cap=10000, split_seed=42, subsample_seed=43)
        dup_pol = "pending_preflight" if ds == "jannis" else e4_cfg["datasets"][ds]["duplicate_policy"]
        sp_payload = {
            "dataset": ds,
            "openml_id": oid,
            "raw_snapshot_sha256": snap,
            "processed_snapshot_sha256": snap,
            "snapshot_sha256": snap,
            "duplicate_policy": dup_pol,
            "n_rows_raw": 200,
            "n_rows_processed": 200,
            "n_rows_dropped": 0,
            **sp,
        }
        (core_manifests / f"split_{ds}.json").write_text(json.dumps(sp_payload), encoding="utf-8")
        pf_payload = {
            "dataset": ds,
            "openml": {"openml_id": oid, "openml_version": "synthetic"},
            "raw_snapshot_sha256": snap,
            "processed_snapshot_sha256": snap,
            "n_samples_raw": 200,
            "n_samples": 200,
            "n_features": d0,
            "splits": {"split_id": sp["split_id"], "counts": sp["counts"]},
        }
        (core_manifests / f"preflight_{ds}.json").write_text(json.dumps(pf_payload), encoding="utf-8")
        core_snaps[ds] = snap
        core_splits[ds] = sp["split_id"]
        raw_frames[ds] = (X_df, y_s, {"openml_id": oid, "openml_version": "synthetic"})

        bundle = build_training_bundle(ds, oid, X_df, y_s, sp_payload, core_cfg)
        holdout = build_holdout_bundle(ds, oid, X_df, y_s, sp_payload, core_cfg)
        tx_bundle, fitted_prep = preprocess_training_bundle(bundle, core_cfg)
        X_test_tx = transform_features(fitted_prep, holdout.X_test)
        contexts[ds] = {"tx_bundle": tx_bundle, "X_test_tx": X_test_tx, "holdout": holdout, "snap": snap}

        mlp_arch = core_cfg["models"]["selected"][ds]["mlp"]
        for seed in (42, 21, 84):
            nseeds = derive_noise_seeds(ds, seed, "v1")
            tr_pool = generate_split_noise_pool(tx_bundle.X_train.shape[0], d0, nseeds["train"])
            va_pool = generate_split_noise_pool(tx_bundle.X_val.shape[0], d0, nseeds["val"])
            te_pool = generate_split_noise_pool(X_test_tx.shape[0], d0, nseeds["test"])
            noisy = inject_training_bundle_noise(tx_bundle, "N100", {"train": nseeds["train"], "val": nseeds["val"]}, train_pool=tr_pool, val_pool=va_pool)
            X_te_noisy, _, fp_te = inject_noise_split(X_test_tx, d0=d0, condition="N100", noise_seed=nseeds["test"], noise_pool=te_pool)
            fps = {"train": noisy.noise_fingerprint_train, "val": noisy.noise_fingerprint_val, "test": fp_te}
            dn = noisy.dn

            for model_id in ("rf_filter", "random_selection", "mlp"):
                model_seed = derive_model_seed(ds, seed, model_id, "v1")
                sel_seed = derive_selector_seed(ds, seed, "E2", "N100", model_id, "v1") if model_id != "mlp" else None
                cell_key = compute_scientific_cell_key(
                    experiment="E2",
                    dataset=ds,
                    dataset_snapshot_id=snap,
                    condition="N100",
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
                run_id = f"{ds}_E2_{model_id}_N100_seed{seed}__{exec_key}__a01"
                if model_id == "rf_filter":
                    sel_res = select_rf_features(noisy.X_train, noisy.y_train, d0, core_cfg["selection"]["rf_pilot"], sel_seed)
                    idx_used = list(sel_res.selected_indices)
                    sel_t = sel_res.selector_time
                elif model_id == "random_selection":
                    sel_res = select_random_features(d0 + dn, d0, sel_seed)
                    idx_used = list(sel_res.selected_indices)
                    sel_t = sel_res.selector_time
                else:
                    sel_res = None
                    idx_used = list(range(d0 + dn))
                    sel_t = 0.0

                diag = compute_selection_diagnostics(idx_used, d0=d0, dn=dn)
                sel_rel = None
                if sel_res is not None:
                    sel_path = core_sel / f"{run_id}.json"
                    sel_payload = {
                        "run_id": run_id,
                        "experiment": "E2",
                        "dataset": ds,
                        "condition": "N100",
                        "selector": model_id,
                        "selector_seed": sel_seed,
                        "d0": d0,
                        "dn": dn,
                        "k": len(idx_used),
                        "selected_indices": idx_used,
                        "selector_time": sel_t,
                        "diagnostics": diag,
                    }
                    if model_id == "rf_filter":
                        sel_payload["rf_ranking_indices"] = list(sel_res.rf_ranking_indices or [])
                        sel_payload["rf_importances"] = list(sel_res.rf_importances or [])
                    write_selected_features_atomic(sel_path, sel_payload)
                    sel_rel = to_repo_relative_posix(sel_path, repo_root=tmp_path)

                fit = train_mlp(
                    apply_selected_features(noisy.X_train, idx_used),
                    noisy.y_train,
                    apply_selected_features(noisy.X_val, idx_used),
                    noisy.y_val,
                    mlp_arch_cfg=mlp_arch,
                    mlp_train_cfg=core_cfg["models"]["mlp_training"],
                    model_seed=model_seed,
                    device="cpu",
                    cpu_threads=4,
                    model_id=model_id,
                )
                te_m = evaluate_model(fit.model, apply_selected_features(X_te_noisy, idx_used), holdout.y_test, "mlp", device="cpu")
                row = {
                    "run_id": run_id,
                    "experiment": "E2",
                    "dataset": ds,
                    "openml_id": oid,
                    "model": model_id,
                    "condition": "N100",
                    "noise_ratio": 1.0,
                    "n_original_features": d0,
                    "n_noise_features": dn,
                    "n_selected_features": len(idx_used),
                    "n_train": tx_bundle.n_train_used,
                    "repeat_seed": seed,
                    "split_seed": 42,
                    "subsample_seed": 43,
                    "noise_seed": nseeds["train"],
                    "model_seed": model_seed,
                    "selector_seed": sel_seed,
                    "split_id": sp["split_id"],
                    "val_accuracy": fit.val_accuracy,
                    "val_macro_f1": fit.val_macro_f1,
                    "test_accuracy": te_m["accuracy"],
                    "test_macro_f1": te_m["macro_f1"],
                    "test_roc_auc": te_m["roc_auc"],
                    "selector_time": sel_t,
                    "train_time": fit.train_time,
                    "total_fit_time": sel_t + fit.train_time,
                    "epochs_run": fit.epochs_run,
                    "best_epoch": fit.best_epoch,
                    "n_params": fit.n_params,
                    "selected_original_count": diag["selected_original_count"],
                    "selected_noise_count": diag["selected_noise_count"],
                    "config_id": core_cfg_id,
                    "git_commit": core_git,
                    "environment_id": env_meta["environment_id"],
                    "device": "cpu",
                    "status": "success",
                    "notes": "synthetic core anchor",
                }
                meta = {
                    "phase": "final",
                    "status": "success",
                    "scientific_cell_key": cell_key,
                    "execution_key": exec_key,
                    "attempt_id": 1,
                    "dataset_snapshot_id": snap,
                    "actual_noise_ratio": 1.0,
                    "seed_stream_manifest": {"noise": nseeds, "model_seed": model_seed, "selector_seed": sel_seed},
                    "noise_fingerprint": fps,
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
        "approved_datasets": ["pol", "MiniBooNE", "jannis"],
        "approved_seeds": [42, 21, 84],
        "approved_environments": [env_meta["environment_id"]],
        "dataset_snapshots": core_snaps,
        "split_ids": core_splits,
        "git_commit": core_git,
        "decisions_approval_ref": "DECISIONS.md#FREEZE",
        "approved_by_human": "Technical Lead",
    }
    write_json_atomic(core_manifests / "freeze_manifest.json", core_fm)
    return {
        "tmp_path": tmp_path,
        "cfg": e4_cfg,
        "core_cfg": core_cfg,
        "env_meta": env_meta,
        "raw_frames": raw_frames,
        "contexts": contexts,
    }


def _patch_openml_fetch(monkeypatch, raw_frames: dict[str, tuple]) -> None:
    by_oid = {int(meta["openml_id"]): (X_df, y_s, meta) for X_df, y_s, meta in raw_frames.values()}

    def _fake_fetch(openml_id: int, cache_dir: Path):
        return by_oid[int(openml_id)]

    monkeypatch.setattr(ext_e4_mod, "fetch_openml_dataset", _fake_fetch)
    monkeypatch.setattr(data_mod, "fetch_openml_dataset", _fake_fetch)


def test_e4_budget_k_dry_run_identity_and_path_isolation() -> None:
    cfg = load_extension_config("configs/extension_e4.yaml")
    assert isinstance(cfg["frozen"], bool)
    summary = summarize_extension_block_matrix(cfg)
    assert (
        summary["unique_new_predictor_fits"],
        summary["new_rf_selector_fits"],
        summary["new_selected_feature_json"],
        summary["source_core_budget_references"],
        summary["source_core_mlp_references_separate"],
        summary["logical_budget_rows_e4_view"],
    ) == (36, 0, 36, 18, 9, 54)

    assert [ext_e4_mod.compute_e4_k(26, 26, q) for q in (0.25, 0.50, 0.75)] == [13, 26, 39]
    assert [ext_e4_mod.compute_e4_k(50, 50, q) for q in (0.25, 0.50, 0.75)] == [25, 50, 75]
    assert [ext_e4_mod.compute_e4_k(54, 54, q) for q in (0.25, 0.50, 0.75)] == [27, 54, 81]

    k25 = compute_ext_scientific_cell_key("e4", "pol", "s1", "sp1", "sub1", 7036, "E4", "N100", 26, "rf_filter", "rf_filter", 13, 42, "cfg")
    k50 = compute_ext_scientific_cell_key("core", "pol", "s1", "sp1", "sub1", 7036, "E2", "N100", 26, "rf_filter", "rf_filter", 26, 42, "cfg")
    k75 = compute_ext_scientific_cell_key("e4", "pol", "s1", "sp1", "sub1", 7036, "E4", "N100", 26, "rf_filter", "rf_filter", 39, 42, "cfg")
    assert len({k25, k50, k75}) == 3

    # Block E4 cannot write inside Core or Block A output paths.
    with pytest.raises(ValueError):
        resolve_safe_extension_path("results/extended/a/raw/evil.csv", "results/extended/e4")
    with pytest.raises(ValueError):
        resolve_safe_extension_path("results/raw/evil.csv", "results/extended/e4")

    proc = subprocess.run([sys.executable, "run_extension.py", "--block", "e4", "--final"], capture_output=True, text=True, check=False)
    assert proc.returncode == 2


def test_e4_ranking_prefix_slicing_and_random_non_nesting() -> None:
    d0, dn = 10, 10
    total = d0 + dn
    # Permutation where noise indices appear near end and strong signals near front
    importances = [100.0 - i for i in range(total)]
    ranking = list(range(total))
    entry = {
        "source_ranking_id": "srcrank_test123",
        "dataset": "pol",
        "repeat_seed": 42,
        "d0": d0,
        "dn": dn,
        "source_run_id": "pol_E2_rf_filter_N100_seed42__exec_x__a01",
        "source_selected_features_sha256": "abc123",
        "source_selected_features_path": "results/selected_features/final/test.json",
        "source_selector_seed": 999,
        "source_rf_fit_time": 2.5,
        "rf_ranking_indices": ranking,
        "rf_importances": importances,
    }
    names = [f"f_{i}" for i in range(total)]
    s25 = ext_e4_mod.slice_rf_ranking_for_budget(entry, k=5, feature_names=names)
    s50 = ext_e4_mod.slice_rf_ranking_for_budget(entry, k=10, feature_names=names)
    s75 = ext_e4_mod.slice_rf_ranking_for_budget(entry, k=15, feature_names=names)
    assert set(s25["selected_indices"]).issubset(set(s50["selected_indices"]))
    assert set(s50["selected_indices"]).issubset(set(s75["selected_indices"]))
    assert s25["rf_fit_reused"] is True and s25["actual_new_rf_fit_time"] == 0.0
    assert s25["source_rf_fit_time"] == 2.5

    # Arbitrary-k diagnostics: k=5 on d0=10, dn=10 -> if all 5 are original: retention=0.5, rejection=1.0
    assert s25["diagnostics"]["original_retention"] == pytest.approx(0.5)
    assert s25["diagnostics"]["noise_rejection"] == pytest.approx(1.0)
    assert s25["diagnostics"]["expected_random_retention"] == pytest.approx(0.25)
    assert s25["diagnostics"]["expected_random_rejection"] == pytest.approx(0.75)

    r_seed = derive_selector_seed("pol", 42, "E2", "N100", "random_selection", "v1")
    r50 = ext_e4_mod.select_e4_random_for_budget(26, 26, 26, r_seed, [f"c{i}" for i in range(52)])
    assert r50["random_subsets_nested"] is False
    assert r50["selected_indices"] == list(select_random_features(52, 26, r_seed).selected_indices)


def test_ev41_negative_audit_cases_and_freeze_guards(tmp_path: Path, monkeypatch) -> None:
    setup = _prepare_temp_e4_repo(tmp_path, frozen=True)
    _patch_openml_fetch(monkeypatch, setup["raw_frames"])
    cfg = setup["cfg"]

    ok_audit = ext_e4_mod.audit_e4_core_sources(cfg, repo_root=tmp_path, verify_actual_dataset_snapshots=True)
    assert ok_audit["status"] == "PASS"
    assert ok_audit["verified_counts"] == {"rf_rankings": "9/9", "rf_50pct_anchors": "9/9", "random_50pct_anchors": "9/9", "full_mlp_n100_refs": "9/9"}
    assert ok_audit["bit_exact_training_reproducibility_claimed"] is False

    # Case 1: Tamper RF ranking tie-break / permutation
    rf_sel = sorted((tmp_path / "results/selected_features/final").glob("pol_E2_rf_filter_N100_seed42__*.json"))[0]
    orig_rf_txt = rf_sel.read_text(encoding="utf-8")
    tampered_rf = json.loads(orig_rf_txt)
    tampered_rf["rf_ranking_indices"][0], tampered_rf["rf_ranking_indices"][1] = tampered_rf["rf_ranking_indices"][1], tampered_rf["rf_ranking_indices"][0]
    rf_sel.write_text(json.dumps(tampered_rf), encoding="utf-8")
    res = ext_e4_mod.audit_e4_core_sources(cfg, repo_root=tmp_path, verify_actual_dataset_snapshots=False)
    assert res["status"] == "FAIL" and res["fallback_recommendation"]["max_extra_rf_refits"] == 1
    rf_sel.write_text(orig_rf_txt, encoding="utf-8")

    # Case 2: Non-finite RF importance
    tampered_rf = json.loads(orig_rf_txt)
    tampered_rf["rf_importances"][0] = -0.1
    rf_sel.write_text(json.dumps(tampered_rf), encoding="utf-8")
    res = ext_e4_mod.audit_e4_core_sources(cfg, repo_root=tmp_path, verify_actual_dataset_snapshots=False)
    assert res["status"] == "FAIL"
    rf_sel.write_text(orig_rf_txt, encoding="utf-8")

    # Case 3: Random 50% selection mismatch
    rnd_sel = sorted((tmp_path / "results/selected_features/final").glob("MiniBooNE_E2_random_selection_N100_seed21__*.json"))[0]
    orig_rnd_txt = rnd_sel.read_text(encoding="utf-8")
    tampered_rnd = json.loads(orig_rnd_txt)
    tampered_rnd["selected_indices"][0] = (tampered_rnd["selected_indices"][0] + 1) % 100
    tampered_rnd["selected_indices"] = sorted(set(tampered_rnd["selected_indices"]))
    rnd_sel.write_text(json.dumps(tampered_rnd), encoding="utf-8")
    res = ext_e4_mod.audit_e4_core_sources(cfg, repo_root=tmp_path, verify_actual_dataset_snapshots=False)
    assert res["status"] == "FAIL" and res["fallback_recommendation"]["max_extra_50pct_predictor_fits"] == 2
    rnd_sel.write_text(orig_rnd_txt, encoding="utf-8")

    # Case 4: Split index swap keeping split_id constant
    sp_p = tmp_path / "results/manifests/split_pol.json"
    orig_sp_txt = sp_p.read_text(encoding="utf-8")
    tampered_sp = json.loads(orig_sp_txt)
    tampered_sp["train_used_original_row_ids"][0] = 999999
    sp_p.write_text(json.dumps(tampered_sp), encoding="utf-8")
    res = ext_e4_mod.audit_e4_core_sources(cfg, repo_root=tmp_path, verify_actual_dataset_snapshots=False)
    assert res["status"] == "FAIL"
    sp_p.write_text(orig_sp_txt, encoding="utf-8")

    # Case 5: Proposal preview must NEVER pass validate_extension_freeze_manifest
    prop_path = ext_e4_mod.build_proposed_freeze_e4_preview(cfg, repo_root=tmp_path)
    with pytest.raises(ValueError, match="non-extension freeze manifest"):
        validate_extension_freeze_manifest(
            prop_path, cfg, "e4", {"datasets": ["pol"]}, setup["env_meta"], mode="live", repo_root=tmp_path
        )

    # Case 6: Frozen=false blocks final E4 execution
    cfg_unfrozen = copy.deepcopy(cfg)
    cfg_unfrozen["frozen"] = False
    with pytest.raises(ValueError, match="frozen.*False"):
        generate_extension_freeze_manifest(
            cfg_unfrozen, [setup["env_meta"]["environment_id"]], "ref", "Lead", {"x": 1}, {"datasets": ["pol"]}, repo_root=tmp_path
        )


def test_e4_synthetic_end_to_end_smoke_final_resume_failure_and_analysis(tmp_path: Path, monkeypatch) -> None:
    setup = _prepare_temp_e4_repo(tmp_path, frozen=True)
    _patch_openml_fetch(monkeypatch, setup["raw_frames"])
    cfg = setup["cfg"]

    # 1. Validation-only smoke test (zero test predictions/noise)
    smoke = ext_e4_mod.run_block_e4_smoke(cfg, dataset_name="pol", repeat_seed=42, device="cpu", repo_root=tmp_path)
    assert smoke["new_validation_only_fits"] == 4
    assert smoke["new_rf_fits"] == 0
    assert smoke["test_noise_generated"] is False and smoke["test_evaluation_called"] is False
    for row in smoke["rows"]:
        assert row["test_accuracy"] == "NA"

    # 2. Live freeze + Full E4 Final (36 new fits, 0 RF fits)
    deps = ext_e4_mod.collect_block_e4_dependency_fingerprints(cfg, repo_root=tmp_path, verify_actual_dataset_snapshots=True)
    scope = build_block_e4_freeze_scope(cfg, d0_map=deps["n_features"])
    manifest = generate_extension_freeze_manifest(
        cfg=cfg,
        approved_environments=[setup["env_meta"]["environment_id"]],
        decisions_approval_ref="docs/EXTENSION_DECISIONS.md#TEST-E4",
        approved_by_human="Technical Lead",
        dependency_fingerprints=deps,
        scope_payload=scope,
        repo_root=tmp_path,
    )
    mpath = tmp_path / "results/extended/e4/manifests/freeze_manifest_e4.json"
    write_json_atomic(mpath, manifest)

    batch1 = ext_e4_mod.run_block_e4_final(
        cfg=cfg, freeze_manifest_path=mpath, device="cpu", run_all=True, resume=False, batch_id="E4-All", repo_root=tmp_path
    )
    assert batch1["batch_complete"] is True
    assert batch1["summary"]["expected_cells"] == 36
    assert batch1["summary"]["successful_new_runs"] == 36
    assert batch1["summary"]["new_rf_fits"] == 0

    # 3. Idempotent resume check
    batch_resume = ext_e4_mod.run_block_e4_final(
        cfg=cfg, freeze_manifest_path=mpath, device="cpu", run_all=True, resume=True, batch_id="E4-Resume", repo_root=tmp_path
    )
    assert batch_resume["batch_complete"] is True
    assert batch_resume["summary"]["valid_resumed_runs"] == 36
    assert batch_resume["summary"]["successful_new_runs"] == 0

    # 4. Strict Block E4 Analysis + figures + 4-component timing + n_params check
    audit_res = ext_e4_mod.analyze_block_e4_results(mpath, cfg=cfg, repo_root=tmp_path)
    assert audit_res["audit_status"] == "FULL_MATRIX_PASS"
    assert audit_res["matrix_completeness"] == "COMPLETE"
    assert audit_res["n_new_unique_records"] == 36
    assert audit_res["n_new_rf_selector_fits"] == 0
    assert audit_res["n_source_core_50pct_anchors"] == 18
    assert audit_res["n_logical_budget_rows"] == 54
    assert audit_res["n_source_core_full_mlp_references"] == 9
    assert audit_res["n_blocking_issues"] == 0

    summary_dir = tmp_path / "results/extended/e4/summary"
    figures_dir = tmp_path / "results/extended/e4/figures"
    assert (summary_dir / "full_mlp_references.csv").exists()
    assert len(list(figures_dir.glob("fig*_extE4_*.png"))) == 3

    # Verify parameter scaling & non-double-counting timing in logical_budget_results.csv
    with (summary_dir / "logical_budget_results.csv").open(encoding="utf-8") as f:
        lrows = list(csv.DictReader(f))
    assert len(lrows) == 54
    pol_rf_params = {int(r["k"]): int(r["n_params"]) for r in lrows if r["dataset"] == "pol" and r["model"] == "rf_filter"}
    assert pol_rf_params[13] < pol_rf_params[26] < pol_rf_params[39]
    src_rf_unique = audit_res["timing_summary"]["historical_source_compute"]["unique_historical_source_rf_fit_seconds_once"]
    sum_row_hist_rf = sum(float(r["historical_source_rf_fit_time"]) for r in lrows)
    assert sum_row_hist_rf > src_rf_unique  # would overcount by 3x if summed naively; timing_summary avoids double count!
    assert (
        audit_res["timing_summary"]["estimated_standalone_per_config_sum_seconds"]
        > audit_res["timing_summary"]["estimated_full_budget_sweep_with_ranking_reuse_seconds"]
    )
    rand50_rows = [r for r in lrows if r["model"] == "random_selection" and abs(float(r["budget_ratio"]) - 0.50) < 1e-9]
    assert len(rand50_rows) == 9
    for rr in rand50_rows:
        assert float(rr["actual_new_selection_slicing_overhead"]) == 0.0
        assert float(rr["historical_source_selector_time"]) > 0.0

    # 5. Tampered selection JSON quarantined / blocked by E4 analyzer
    one_sel = sorted((tmp_path / "results/extended/e4/selected_features/final").glob("*.json"))[0]
    orig_sel = one_sel.read_text(encoding="utf-8")
    bad_sel = json.loads(orig_sel)
    bad_sel["selected_indices"][0] = (bad_sel["selected_indices"][0] + 1) % 50
    one_sel.write_text(json.dumps(bad_sel), encoding="utf-8")
    tamper_audit = ext_e4_mod.analyze_block_e4_results(mpath, cfg=cfg, repo_root=tmp_path)
    assert tamper_audit["audit_status"] == "FAIL_CONFLICTS_OR_INVALID"
    assert tamper_audit["n_blocking_issues"] >= 1
    one_sel.write_text(orig_sel, encoding="utf-8")

    # 6. Failed attempt simulation: missing cell yields incomplete batch + preserved failed attempt record
    for p in sorted((tmp_path / "results/extended/e4/raw").glob("extE4_pol_E4_rf_filter_N100_q25_seed42__*")):
        p.unlink()
    monkeypatch.setattr(ext_e4_mod, "slice_rf_ranking_for_budget", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("injected E4 failure")))
    fail_batch = ext_e4_mod.run_block_e4_final(
        cfg=cfg, freeze_manifest_path=mpath, device="cpu", dataset="pol", seed=42, resume=True, batch_id="E4-FailSim", repo_root=tmp_path
    )
    assert fail_batch["batch_complete"] is False
    assert fail_batch["summary"]["failed_or_incomplete_cells"] == 1
    assert any(tmp_path.joinpath("results/extended/e4/raw").glob("extE4_pol_E4_rf_filter_N100_q25_seed42__*.error.txt"))


def test_real_block_a_inventory_and_isolated_historical_regression(tmp_path: Path) -> None:
    inv_path = Path("results/extended/logs/block_a_artifact_inventory.json")
    if not inv_path.exists():
        pytest.skip("Block A inventory not generated yet.")
    inv_res = verify_block_a_artifact_inventory(inv_path)
    assert inv_res["status"] == "PASS"
    assert inv_res["modified"] == [] and inv_res["missing"] == [] and inv_res["added_block_a_files"] == []

    # Copy minimal immutable Block A assets into tmp_path and verify historical analysis matches verbatim without touching results/extended/a/
    root = Path(".").resolve()
    cfg_a = load_extension_config(root / "configs/extension_a.yaml", repo_root=root)
    tmp_cfg_dir = tmp_path / "configs"
    tmp_cfg_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(root / "configs/experiment.yaml", tmp_cfg_dir / "experiment.yaml")
    shutil.copy2(root / "configs/extension_a.yaml", tmp_cfg_dir / "extension_a.yaml")

    dst_a = tmp_path / "results/extended/a"
    for sub in ("manifests", "raw", "selected_features/final"):
        shutil.copytree(root / "results/extended/a" / sub, dst_a / sub, dirs_exist_ok=True)

    hist_summary = analyze_block_a_results(
        freeze_manifest_path=dst_a / "manifests/freeze_manifest_a.json",
        cfg=cfg_a,
        repo_root=tmp_path,
    )
    real_audit = json.loads((root / "results/extended/a/summary/audit_summary.json").read_text(encoding="utf-8"))
    assert hist_summary["audit_status"] == real_audit["audit_status"] == "FULL_MATRIX_PASS"
    assert hist_summary["n_unique_records"] == real_audit["n_unique_records"] == 96
    assert hist_summary["n_logical_rows"] == real_audit["n_logical_rows"] == 120
    assert (dst_a / "summary/summary_e1.csv").read_text(encoding="utf-8") == (root / "results/extended/a/summary/summary_e1.csv").read_text(encoding="utf-8")
    assert (dst_a / "summary/summary_e2.csv").read_text(encoding="utf-8") == (root / "results/extended/a/summary/summary_e2.csv").read_text(encoding="utf-8")


def test_e4_remediation_f1_to_f6_contracts(tmp_path: Path, monkeypatch) -> None:
    setup = _prepare_temp_e4_repo(tmp_path, frozen=True)
    _patch_openml_fetch(monkeypatch, setup["raw_frames"])
    cfg = setup["cfg"]

    # F1: Core source sidecar hashes included in dependencies & explicit non-core manifest_kind rejected
    deps_base = ext_e4_mod.collect_block_e4_dependency_fingerprints(cfg, repo_root=tmp_path, verify_actual_dataset_snapshots=True)
    assert "core_freeze_manifest_sha256" in deps_base
    assert set(deps_base["source_anchor_hashes"].keys()) == {"rf_filter", "random_selection", "full_mlp"}
    assert sum(len(v) for v in deps_base["source_anchor_hashes"].values()) == 27

    core_fm_path = tmp_path / "results/manifests/freeze_manifest.json"
    orig_fm_text = core_fm_path.read_text(encoding="utf-8")
    bad_fm = json.loads(orig_fm_text)
    bad_fm["manifest_kind"] = "extension"
    core_fm_path.write_text(json.dumps(bad_fm), encoding="utf-8")
    bad_audit = ext_e4_mod.audit_e4_core_sources(cfg, repo_root=tmp_path, verify_actual_dataset_snapshots=True)
    assert bad_audit["status"] == "FAIL"
    core_fm_path.write_text(orig_fm_text, encoding="utf-8")

    # Tamper one Core sidecar CSV -> source_provenance_sha256 must change
    one_core_csv = sorted((tmp_path / "results/raw").glob("pol_E2_rf_filter_N100_seed42__*.csv"))[0]
    orig_csv = one_core_csv.read_text(encoding="utf-8")
    one_core_csv.write_text(orig_csv + "\n", encoding="utf-8")
    deps_after_tamper = ext_e4_mod.collect_block_e4_dependency_fingerprints(cfg, repo_root=tmp_path, verify_actual_dataset_snapshots=True)
    assert deps_after_tamper["source_provenance_sha256"] != deps_base["source_provenance_sha256"]
    one_core_csv.write_text(orig_csv, encoding="utf-8")

    # Freeze + run 1 dataset (pol, seed 42 -> 4 new fits) cleanly for F2/F3/F4 checks
    scope = build_block_e4_freeze_scope(cfg, d0_map=deps_base["n_features"])
    manifest = generate_extension_freeze_manifest(
        cfg=cfg,
        approved_environments=[setup["env_meta"]["environment_id"]],
        decisions_approval_ref="docs/EXTENSION_DECISIONS.md#TEST-F1-F6",
        approved_by_human="Technical Lead",
        dependency_fingerprints=deps_base,
        scope_payload=scope,
        repo_root=tmp_path,
    )
    mpath = tmp_path / "results/extended/e4/manifests/freeze_manifest_e4.json"
    write_json_atomic(mpath, manifest)

    # F4: Historical validation succeeds under foreign reader env, while live rejects foreign reader env
    foreign_env = dict(setup["env_meta"])
    foreign_env["environment_id"] = "env_foreign_reader"
    validate_extension_freeze_manifest(mpath, cfg, "e4", scope, foreign_env, mode="historical", repo_root=tmp_path)
    with pytest.raises(ValueError, match="approved_environments"):
        validate_extension_freeze_manifest(mpath, cfg, "e4", scope, foreign_env, mode="live", repo_root=tmp_path)
    bad_hist_manifest = copy.deepcopy(manifest)
    bad_hist_manifest["approved_environments"] = []
    bad_mpath = tmp_path / "results/extended/e4/manifests/bad_hist.json"
    write_json_atomic(bad_mpath, bad_hist_manifest)
    with pytest.raises(ValueError, match="approved_environments"):
        validate_extension_freeze_manifest(bad_mpath, cfg, "e4", scope, foreign_env, mode="historical", repo_root=tmp_path)

    b_pol = ext_e4_mod.run_block_e4_final(
        cfg=cfg, freeze_manifest_path=mpath, device="cpu", dataset="pol", seed=42, resume=False, batch_id="F23", repo_root=tmp_path
    )
    assert b_pol["batch_complete"] is True

    # F2 + F3: Both resume lookup and analyzer must reject corrupted total_fit_time, AUC, or RF source hash
    raw_dir = tmp_path / "results/extended/e4/raw"
    rf_csv = sorted(raw_dir.glob("extE4_pol_E4_rf_filter_N100_q25_seed42__*.csv"))[0]
    rf_meta = rf_csv.with_name(f"{rf_csv.stem}.meta.json")
    meta_obj = json.loads(rf_meta.read_text(encoding="utf-8"))
    orig_meta_text = rf_meta.read_text(encoding="utf-8")
    orig_csv_text = rf_csv.read_text(encoding="utf-8")

    with rf_csv.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
        fieldnames = list(rows[0].keys())
    rows_bad = copy.deepcopy(rows)
    rows_bad[0]["total_fit_time"] = str(float(rows_bad[0]["total_fit_time"]) + 10.0)
    with rf_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_bad)

    audit_clean = ext_e4_mod.audit_e4_core_sources(cfg, repo_root=tmp_path, verify_actual_dataset_snapshots=True)
    assert (
        ext_e4_mod.find_valid_block_e4_completed_execution(
            raw_dir,
            "results/extended/e4",
            cfg=cfg,
            manifest=manifest,
            audit=audit_clean,
            execution_key=meta_obj["execution_key"],
            scientific_cell_key=meta_obj["scientific_cell_key"],
            target_cell=("pol", 0.25, "rf_filter", 42),
            repo_root=tmp_path,
        )
        is None
    )
    bad_ana = ext_e4_mod.analyze_block_e4_results(mpath, cfg=cfg, repo_root=tmp_path)
    assert bad_ana["audit_status"] == "FAIL_CONFLICTS_OR_INVALID"
    rf_csv.write_text(orig_csv_text, encoding="utf-8")

    # Corrupt RF provenance hash in meta -> rejected by both resume & analyzer
    meta_bad = copy.deepcopy(meta_obj)
    meta_bad["source_ranking_sha256"] = "0" * 64
    rf_meta.write_text(json.dumps(meta_bad), encoding="utf-8")
    assert (
        ext_e4_mod.find_valid_block_e4_completed_execution(
            raw_dir,
            "results/extended/e4",
            cfg=cfg,
            manifest=manifest,
            audit=audit_clean,
            execution_key=meta_obj["execution_key"],
            scientific_cell_key=meta_obj["scientific_cell_key"],
            target_cell=("pol", 0.25, "rf_filter", 42),
            repo_root=tmp_path,
        )
        is None
    )
    bad_ana2 = ext_e4_mod.analyze_block_e4_results(mpath, cfg=cfg, repo_root=tmp_path)
    assert bad_ana2["audit_status"] == "FAIL_CONFLICTS_OR_INVALID"
    rf_meta.write_text(orig_meta_text, encoding="utf-8")

    # F6: pending_preflight only permitted for jannis, never arbitrary datasets
    bad_cfg = copy.deepcopy(cfg)
    bad_cfg["datasets"]["pol"]["duplicate_policy"] = "pending_preflight"
    bad_f6_audit = ext_e4_mod.audit_e4_core_sources(bad_cfg, repo_root=tmp_path, verify_actual_dataset_snapshots=True)
    assert bad_f6_audit["status"] == "FAIL"

