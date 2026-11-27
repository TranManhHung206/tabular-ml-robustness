"""Isolated Extended Study Block A runner: clean tuning and validation-only pilot reusing core ML contracts."""

from __future__ import annotations

import json
import traceback
from pathlib import Path
from typing import Any, Callable

from src.config import (
    collect_environment_metadata,
    compute_config_sha256,
    compute_effective_model_config_hash,
    derive_model_seed,
    derive_noise_seeds,
    derive_selector_seed,
)
from src.data import (
    apply_duplicate_policy,
    build_holdout_bundle,
    build_training_bundle,
    compute_dataframe_snapshot_sha256,
    fetch_openml_dataset,
    get_dataset_policy,
    load_training_bundle_for_dataset,
)
from src.ext_config import (
    collect_block_a_dependency_fingerprints,
    compute_ext_execution_key,
    compute_ext_scientific_cell_key,
    compute_ext_tuning_identity_key,
    resolve_safe_extension_path,
    validate_extension_freeze_manifest,
)
from src.feature_selection import (
    apply_selected_features,
    compute_k,
    select_random_features,
    select_rf_features,
)
from src.metrics import compute_selection_diagnostics
from src.models import evaluate_model, train_mlp, train_xgboost
from src.noise import (
    compute_actual_noise_ratio,
    generate_split_noise_pool,
    inject_noise_split,
    inject_training_bundle_noise,
)
from src.preprocessing import preprocess_training_bundle, transform_features
from src.runner import _lookup_candidate, enumerate_unique_cells, select_best_tuning_candidate
from src.storage import (
    find_completed_execution,
    next_attempt_id,
    write_csv_atomic,
    write_environment_manifest,
    write_failed_run_atomic,
    write_json_atomic,
    write_pilot_summary_csv,
    write_run_record_atomic,
    write_selected_features_atomic,
)


def _assert_block_a(cfg: dict[str, Any]) -> str:
    if cfg.get("study") != "extended" or cfg.get("study_block") != "a":
        raise ValueError(f"Expected Block A extension config, got study={cfg.get('study')!r}, block={cfg.get('study_block')!r}.")
    return str(cfg["paths"]["output_root"])


def run_block_a_tuning(
    dataset_name: str,
    device: str,
    cfg: dict[str, Any],
    resume: bool = False,
    bundle_loader_fn: Callable[..., Any] = load_training_bundle_for_dataset,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Run clean validation-only tuning for Block A (5 XGBoost + 5 MLP candidates, tuning_seed=42)."""
    output_root = _assert_block_a(cfg)
    if dataset_name not in cfg.get("datasets", {}):
        raise KeyError(f"Dataset {dataset_name!r} not in Block A config.")

    manifests_dir = resolve_safe_extension_path(cfg["paths"]["manifests_dir"], output_root, repo_root=repo_root)
    tuning_dir = resolve_safe_extension_path(cfg["paths"]["tuning_dir"], output_root, repo_root=repo_root)
    # Keep data_cache guarded inside data/cache; load_training_bundle_for_dataset reads split_<ds>.json from paths.manifests_dir.
    resolve_safe_extension_path(cfg["paths"]["data_cache"], "data/cache", repo_root=repo_root)

    bundle, provenance = bundle_loader_fn(dataset_name, cfg)
    tx_bundle, _ = preprocess_training_bundle(bundle, cfg)

    cpu_threads = int(cfg["execution"]["cpu_threads"])
    env_meta = collect_environment_metadata(device=device, cpu_threads=cpu_threads, repo_root=repo_root)
    config_id = f"extcfg_a_{compute_config_sha256(cfg)[:12]}"
    scheme = str(cfg["seed_scheme_version"])
    tuning_seed = int(cfg["seeds"]["tuning_seed"])

    write_environment_manifest(manifests_dir / f"{env_meta['environment_id']}.json", env_meta)

    mlp_train_cfg = cfg["models"]["mlp_training"]
    eval_cfg = cfg["evaluation"]
    labels = tuple(int(x) for x in eval_cfg["labels"])
    zero_div = float(eval_cfg["macro_f1_zero_division"])
    threshold = float(mlp_train_cfg["threshold"])

    all_records: list[dict[str, Any]] = []
    model_grids: list[tuple[str, list[dict[str, Any]]]] = [
        ("xgboost", list(cfg["models"]["xgboost_candidates"])),
        ("mlp", list(cfg["models"]["mlp_candidates"])),
    ]

    for model_id, candidates in model_grids:
        model_seed = derive_model_seed(dataset_name, tuning_seed, model_id, scheme_version=scheme)
        for cand_idx, cand in enumerate(candidates):
            cand_id = str(cand["candidate_id"])
            eff_hash = compute_effective_model_config_hash(
                model_id,
                cand,
                mlp_train_cfg if model_id == "mlp" else None,
            )
            tune_identity = compute_ext_tuning_identity_key(
                study_block="a",
                dataset=dataset_name,
                dataset_snapshot_id=provenance["processed_snapshot_sha256"],
                parent_split_id=tx_bundle.split_id,
                model=model_id,
                candidate_id=cand_id,
                effective_model_config_hash=eff_hash,
                tuning_seed=tuning_seed,
                config_id=config_id,
            )
            exec_key = compute_ext_execution_key(
                identity_key=tune_identity,
                study_block="a",
                phase="tuning",
                git_commit=str(env_meta["git_commit"]),
                environment_id=str(env_meta["environment_id"]),
                device=device,
                cpu_threads=cpu_threads,
            )

            existing_csv = find_completed_execution(tuning_dir, exec_key, required_phase="tuning") if resume else None
            if existing_csv is not None:
                existing_meta = json.loads(
                    existing_csv.with_name(existing_csv.stem + ".meta.json").read_text(encoding="utf-8")
                )
                all_records.append(existing_meta["summary_record"])
                continue

            stem_prefix = f"extA_{dataset_name}_tune_{model_id}_{cand_id}_seed{tuning_seed}__{exec_key}"
            attempt = next_attempt_id(tuning_dir, stem_prefix)
            run_id = f"{stem_prefix}__a{attempt:02d}"
            csv_path = tuning_dir / f"{run_id}.csv"
            sidecar_path = tuning_dir / f"{run_id}.meta.json"
            error_path = tuning_dir / f"{run_id}.error.txt"

            base_row: dict[str, Any] = {
                "run_id": run_id,
                "experiment": "TUNE",
                "dataset": dataset_name,
                "openml_id": tx_bundle.openml_id,
                "model": model_id,
                "condition": "N0",
                "noise_ratio": 0.0,
                "n_original_features": tx_bundle.d0,
                "n_noise_features": 0,
                "n_selected_features": tx_bundle.d0,
                "n_train": tx_bundle.n_train_used,
                "repeat_seed": tuning_seed,
                "split_seed": int(cfg["split"]["split_seed"]),
                "subsample_seed": int(cfg["split"]["subsample_seed"]),
                "noise_seed": "NA",
                "model_seed": model_seed,
                "selector_seed": None,
                "split_id": tx_bundle.split_id,
                "val_accuracy": None,
                "val_macro_f1": None,
                "test_accuracy": None,
                "test_macro_f1": None,
                "test_roc_auc": None,
                "selector_time": 0.0,
                "train_time": None,
                "total_fit_time": None,
                "epochs_run": None,
                "best_epoch": None,
                "n_params": None,
                "selected_original_count": tx_bundle.d0,
                "selected_noise_count": 0,
                "config_id": config_id,
                "git_commit": env_meta["git_commit"],
                "environment_id": env_meta["environment_id"],
                "device": device,
                "status": "failed",
                "notes": f"ext_a_tuning_validation_only;candidate={cand_id}",
            }

            try:
                if model_id == "xgboost":
                    fit_res = train_xgboost(
                        tx_bundle.X_train,
                        tx_bundle.y_train,
                        tx_bundle.X_val,
                        tx_bundle.y_val,
                        xgb_cfg=cand,
                        model_seed=model_seed,
                        device=device,
                        threshold=threshold,
                        labels=labels,
                        zero_division=zero_div,
                    )
                else:
                    fit_res = train_mlp(
                        tx_bundle.X_train,
                        tx_bundle.y_train,
                        tx_bundle.X_val,
                        tx_bundle.y_val,
                        mlp_arch_cfg=cand,
                        mlp_train_cfg=mlp_train_cfg,
                        model_seed=model_seed,
                        device=device,
                        cpu_threads=cpu_threads,
                        labels=labels,
                        zero_division=zero_div,
                        model_id="mlp",
                    )

                row = dict(base_row)
                row.update({
                    "val_accuracy": fit_res.val_accuracy,
                    "val_macro_f1": fit_res.val_macro_f1,
                    "train_time": float(fit_res.train_time),
                    "total_fit_time": float(fit_res.train_time),
                    "epochs_run": fit_res.epochs_run,
                    "best_epoch": fit_res.best_epoch,
                    "n_params": fit_res.n_params,
                    "status": "success",
                })
                summary_rec = {
                    "run_id": run_id,
                    "study_block": "a",
                    "dataset": dataset_name,
                    "model": model_id,
                    "candidate_id": cand_id,
                    "candidate_index": cand_idx,
                    "effective_model_config_hash": eff_hash,
                    "tuning_identity_key": tune_identity,
                    "execution_key": exec_key,
                    "attempt_id": attempt,
                    "val_accuracy": fit_res.val_accuracy,
                    "val_macro_f1": fit_res.val_macro_f1,
                    "val_roc_auc": fit_res.val_roc_auc,
                    "val_loss": fit_res.val_loss,
                    "train_time": float(fit_res.train_time),
                    "epochs_run": fit_res.epochs_run,
                    "best_epoch": fit_res.best_epoch,
                    "n_params": fit_res.n_params,
                    "status": "success",
                    "params": cand,
                }
                sidecar_meta = {
                    "study": "extended",
                    "study_block": "a",
                    "phase": "tuning",
                    "status": "success",
                    "tuning_identity_key": tune_identity,
                    "execution_key": exec_key,
                    "attempt_id": attempt,
                    "candidate_id": cand_id,
                    "candidate_index": cand_idx,
                    "effective_model_config_hash": eff_hash,
                    "summary_record": summary_rec,
                    "dataset_provenance": provenance,
                }
                write_run_record_atomic(csv_path, sidecar_path, row, sidecar_meta, phase="tuning")
                all_records.append(summary_rec)
            except Exception:
                tb = traceback.format_exc()
                summary_rec = {
                    "run_id": run_id,
                    "study_block": "a",
                    "dataset": dataset_name,
                    "model": model_id,
                    "candidate_id": cand_id,
                    "candidate_index": cand_idx,
                    "effective_model_config_hash": eff_hash,
                    "tuning_identity_key": tune_identity,
                    "execution_key": exec_key,
                    "attempt_id": attempt,
                    "val_accuracy": None,
                    "val_macro_f1": None,
                    "val_roc_auc": None,
                    "val_loss": None,
                    "train_time": None,
                    "epochs_run": None,
                    "best_epoch": None,
                    "n_params": None,
                    "status": "failed",
                    "params": cand,
                }
                sidecar_meta = {
                    "study": "extended",
                    "study_block": "a",
                    "phase": "tuning",
                    "status": "failed",
                    "tuning_identity_key": tune_identity,
                    "execution_key": exec_key,
                    "attempt_id": attempt,
                    "candidate_id": cand_id,
                    "candidate_index": cand_idx,
                    "effective_model_config_hash": eff_hash,
                    "summary_record": summary_rec,
                    "dataset_provenance": provenance,
                }
                write_failed_run_atomic(csv_path, sidecar_path, error_path, base_row, sidecar_meta, tb, phase="tuning")
                all_records.append(summary_rec)

    xgb_recs = [r for r in all_records if r["model"] == "xgboost"]
    mlp_recs = [r for r in all_records if r["model"] == "mlp"]
    best_xgb = select_best_tuning_candidate(xgb_recs)
    best_mlp = select_best_tuning_candidate(mlp_recs)

    summary_payload = {
        "study": "extended",
        "study_block": "a",
        "dataset": dataset_name,
        "phase": "tuning_validation_only",
        "tuning_seed": tuning_seed,
        "tie_break": cfg["models"]["tuning_tie_break"],
        "recommended": {
            "xgboost": {
                "candidate_id": best_xgb["candidate_id"],
                "val_accuracy": best_xgb["val_accuracy"],
                "val_macro_f1": best_xgb["val_macro_f1"],
                "val_loss": best_xgb["val_loss"],
                "params": best_xgb["params"],
            },
            "mlp": {
                "candidate_id": best_mlp["candidate_id"],
                "val_accuracy": best_mlp["val_accuracy"],
                "val_macro_f1": best_mlp["val_macro_f1"],
                "val_loss": best_mlp["val_loss"],
                "params": best_mlp["params"],
            },
        },
        "candidates": all_records,
    }
    write_json_atomic(tuning_dir / f"tuning_summary_{dataset_name}.json", summary_payload)
    csv_cols = [
        "run_id", "study_block", "dataset", "model", "candidate_id", "candidate_index",
        "effective_model_config_hash", "tuning_identity_key", "execution_key",
        "attempt_id", "val_accuracy", "val_macro_f1", "val_roc_auc", "val_loss",
        "train_time", "epochs_run", "best_epoch", "n_params", "status",
    ]
    write_csv_atomic(tuning_dir / f"tuning_summary_{dataset_name}.csv", csv_cols, all_records)
    print(json.dumps(summary_payload["recommended"], indent=2, ensure_ascii=False))
    return summary_payload


def run_block_a_pilot(
    dataset_name: str,
    repeat_seed: int,
    device: str,
    cfg: dict[str, Any],
    rf_selector_fn: Callable[..., Any] = select_rf_features,
    bundle_loader_fn: Callable[..., Any] = load_training_bundle_for_dataset,
    repo_root: Path | None = None,
) -> list[dict[str, Any]]:
    """Run Block A validation-only vertical slice pilot (E2, N0 & N100, 1 seed: 6 unique fits + 1 RF + 2 N0 aliases)."""
    output_root = _assert_block_a(cfg)
    if dataset_name not in cfg.get("datasets", {}):
        raise KeyError(f"Dataset {dataset_name!r} not in Block A config.")

    manifests_dir = resolve_safe_extension_path(cfg["paths"]["manifests_dir"], output_root, repo_root=repo_root)
    pilot_dir = resolve_safe_extension_path(cfg["paths"]["pilot_dir"], output_root, repo_root=repo_root)
    sel_dir = resolve_safe_extension_path(
        Path(cfg["paths"]["selected_features_dir"]) / "pilot",
        output_root,
        repo_root=repo_root,
    )
    resolve_safe_extension_path(cfg["paths"]["data_cache"], "data/cache", repo_root=repo_root)

    bundle, provenance = bundle_loader_fn(dataset_name, cfg)
    tx_bundle, _ = preprocess_training_bundle(bundle, cfg)

    cpu_threads = int(cfg["execution"]["cpu_threads"])
    env_meta = collect_environment_metadata(device=device, cpu_threads=cpu_threads, repo_root=repo_root)
    config_id = f"extcfg_a_{compute_config_sha256(cfg)[:12]}"
    scheme = str(cfg["seed_scheme_version"])
    write_environment_manifest(manifests_dir / f"{env_meta['environment_id']}.json", env_meta)

    pilot_defaults = cfg["models"]["pilot_defaults"]
    xgb_cfg = _lookup_candidate(cfg["models"]["xgboost_candidates"], pilot_defaults["xgboost_candidate_id"])
    mlp_arch_cfg = _lookup_candidate(cfg["models"]["mlp_candidates"], pilot_defaults["mlp_candidate_id"])
    mlp_train_cfg = cfg["models"]["mlp_training"]
    rf_cfg = cfg["selection"]["rf_pilot"]
    eval_cfg = cfg["evaluation"]
    labels = tuple(int(x) for x in eval_cfg["labels"])
    zero_div = float(eval_cfg["macro_f1_zero_division"])
    threshold = float(mlp_train_cfg["threshold"])

    # Derive train and val noise streams ONLY; NEVER generate or access test noise in pilot.
    all_noise_seeds = derive_noise_seeds(dataset_name, repeat_seed, scheme_version=scheme)
    pilot_noise_seeds = {"train": all_noise_seeds["train"], "val": all_noise_seeds["val"]}
    train_pool = generate_split_noise_pool(tx_bundle.X_train.shape[0], tx_bundle.d0, pilot_noise_seeds["train"])
    val_pool = generate_split_noise_pool(tx_bundle.X_val.shape[0], tx_bundle.d0, pilot_noise_seeds["val"])

    pilot_cells: list[tuple[str, str]] = [
        ("N0", "xgboost"),
        ("N0", "mlp"),
        ("N100", "xgboost"),
        ("N100", "mlp"),
        ("N100", "rf_filter"),
        ("N100", "random_selection"),
    ]
    noise_cache: dict[str, Any] = {}
    unique_rows: dict[tuple[str, str], dict[str, Any]] = {}
    logical_rows: list[dict[str, Any]] = []

    for condition, model_id in pilot_cells:
        if condition not in noise_cache:
            noise_cache[condition] = inject_training_bundle_noise(
                tx_bundle,
                condition=condition,
                noise_seeds=pilot_noise_seeds,
                train_pool=train_pool,
                val_pool=val_pool,
            )
        noisy = noise_cache[condition]
        model_seed = derive_model_seed(dataset_name, repeat_seed, model_id, scheme_version=scheme)
        selector_name = model_id if model_id in ("rf_filter", "random_selection") else "none"
        k_eff = compute_k("E2", noisy.d0, float(cfg["selection"]["e1_keep_ratio"])) if selector_name != "none" else (noisy.d0 + noisy.dn)
        ext_cell_key = compute_ext_scientific_cell_key(
            study_block="a",
            dataset=dataset_name,
            dataset_snapshot_id=provenance["processed_snapshot_sha256"],
            parent_split_id=tx_bundle.split_id,
            subset_id="full_e2_cap",
            n_train=tx_bundle.n_train_used,
            experiment="E2",
            condition=condition,
            actual_dn=noisy.dn,
            model=model_id,
            selector=selector_name,
            k_effective=k_eff,
            repeat_seed=repeat_seed,
            config_id=config_id,
            noise_scheme_version=scheme,
        )
        ext_exec_key = compute_ext_execution_key(
            identity_key=ext_cell_key,
            study_block="a",
            phase="pilot_validation_only",
            git_commit=str(env_meta["git_commit"]),
            environment_id=str(env_meta["environment_id"]),
            device=device,
            cpu_threads=cpu_threads,
        )
        run_id = f"extA_{dataset_name}_E2_{model_id}_{condition}_seed{repeat_seed}_pilot"

        selector_seed: int | None = None
        selector_time = 0.0
        selected_features_path: str | None = None
        selected_indices = tuple(range(noisy.X_train.shape[1]))

        if model_id == "rf_filter":
            selector_seed = derive_selector_seed(
                dataset_name, repeat_seed, "E2", condition, "rf_filter", scheme_version=scheme
            )
            sel_res = rf_selector_fn(noisy.X_train, noisy.y_train, k=k_eff, rf_config=rf_cfg, seed=selector_seed)
            selector_time = sel_res.selector_time
            selected_indices = sel_res.selected_indices
            X_tr_model = apply_selected_features(noisy.X_train, selected_indices)
            X_va_model = apply_selected_features(noisy.X_val, selected_indices)
            diag = compute_selection_diagnostics(selected_indices, d0=noisy.d0, dn=noisy.dn)
            sel_json_path = sel_dir / f"{run_id}.json"
            write_selected_features_atomic(
                sel_json_path,
                {
                    "study_block": "a",
                    "run_id": run_id,
                    "experiment": "E2",
                    "dataset": dataset_name,
                    "condition": condition,
                    "selector": "rf_filter",
                    "selector_seed": selector_seed,
                    "d0": noisy.d0,
                    "dn": noisy.dn,
                    "k": k_eff,
                    "selected_indices": list(selected_indices),
                    "selected_feature_names": [noisy.feature_names[i] for i in selected_indices],
                    "rf_ranking_indices": list(sel_res.rf_ranking_indices or ()),
                    "rf_importances": list(sel_res.rf_importances or ()),
                    "selector_time": selector_time,
                    "diagnostics": diag,
                },
            )
            selected_features_path = str(sel_json_path)
        elif model_id == "random_selection":
            selector_seed = derive_selector_seed(
                dataset_name, repeat_seed, "E2", condition, "random_selection", scheme_version=scheme
            )
            sel_res = select_random_features(noisy.X_train.shape[1], k=k_eff, seed=selector_seed)
            selector_time = sel_res.selector_time
            selected_indices = sel_res.selected_indices
            X_tr_model = apply_selected_features(noisy.X_train, selected_indices)
            X_va_model = apply_selected_features(noisy.X_val, selected_indices)
            diag = compute_selection_diagnostics(selected_indices, d0=noisy.d0, dn=noisy.dn)
            sel_json_path = sel_dir / f"{run_id}.json"
            write_selected_features_atomic(
                sel_json_path,
                {
                    "study_block": "a",
                    "run_id": run_id,
                    "experiment": "E2",
                    "dataset": dataset_name,
                    "condition": condition,
                    "selector": "random_selection",
                    "selector_seed": selector_seed,
                    "d0": noisy.d0,
                    "dn": noisy.dn,
                    "k": k_eff,
                    "selected_indices": list(selected_indices),
                    "selected_feature_names": [noisy.feature_names[i] for i in selected_indices],
                    "selector_time": selector_time,
                    "diagnostics": diag,
                },
            )
            selected_features_path = str(sel_json_path)
        else:
            X_tr_model = noisy.X_train
            X_va_model = noisy.X_val
            diag = compute_selection_diagnostics(selected_indices, d0=noisy.d0, dn=noisy.dn)

        if model_id == "xgboost":
            fit_res = train_xgboost(
                X_tr_model,
                noisy.y_train,
                X_va_model,
                noisy.y_val,
                xgb_cfg=xgb_cfg,
                model_seed=model_seed,
                device=device,
                threshold=threshold,
                labels=labels,
                zero_division=zero_div,
            )
            candidate_id = xgb_cfg["candidate_id"]
        else:
            fit_res = train_mlp(
                X_tr_model,
                noisy.y_train,
                X_va_model,
                noisy.y_val,
                mlp_arch_cfg=mlp_arch_cfg,
                mlp_train_cfg=mlp_train_cfg,
                model_seed=model_seed,
                device=device,
                cpu_threads=cpu_threads,
                labels=labels,
                zero_division=zero_div,
                model_id=model_id,
            )
            candidate_id = mlp_arch_cfg["candidate_id"]

        total_fit_time = float(selector_time + fit_res.train_time)
        row: dict[str, Any] = {
            "run_id": run_id,
            "experiment": "E2",
            "dataset": dataset_name,
            "openml_id": tx_bundle.openml_id,
            "model": model_id,
            "condition": condition,
            "noise_ratio": cfg["noise"]["levels"][condition],
            "n_original_features": noisy.d0,
            "n_noise_features": noisy.dn,
            "n_selected_features": int(X_tr_model.shape[1]),
            "n_train": tx_bundle.n_train_used,
            "repeat_seed": int(repeat_seed),
            "split_seed": int(cfg["split"]["split_seed"]),
            "subsample_seed": int(cfg["split"]["subsample_seed"]),
            "noise_seed": "NA" if noisy.dn == 0 else f"tr={pilot_noise_seeds['train']};val={pilot_noise_seeds['val']}",
            "model_seed": model_seed,
            "selector_seed": selector_seed,
            "split_id": tx_bundle.split_id,
            "val_accuracy": fit_res.val_accuracy,
            "val_macro_f1": fit_res.val_macro_f1,
            "test_accuracy": None,
            "test_macro_f1": None,
            "test_roc_auc": None,
            "selector_time": float(selector_time),
            "train_time": float(fit_res.train_time),
            "total_fit_time": total_fit_time,
            "epochs_run": fit_res.epochs_run,
            "best_epoch": fit_res.best_epoch,
            "n_params": fit_res.n_params,
            "selected_original_count": diag["selected_original_count"],
            "selected_noise_count": diag["selected_noise_count"],
            "config_id": config_id,
            "git_commit": env_meta["git_commit"],
            "environment_id": env_meta["environment_id"],
            "device": device,
            "status": "success",
            "notes": f"ext_a_pilot_validation_only;candidate={candidate_id}",
        }
        sidecar_meta: dict[str, Any] = {
            "study": "extended",
            "study_block": "a",
            "phase": "pilot_validation_only",
            "scientific_cell_key": ext_cell_key,
            "execution_key": ext_exec_key,
            "candidate_id": candidate_id,
            "actual_noise_ratio": noisy.actual_noise_ratio,
            "noise_seed_train": pilot_noise_seeds["train"],
            "noise_seed_val": pilot_noise_seeds["val"],
            "noise_fingerprint_train": noisy.noise_fingerprint_train,
            "noise_fingerprint_val": noisy.noise_fingerprint_val,
            "val_roc_auc": fit_res.val_roc_auc,
            "val_loss": fit_res.val_loss,
            "diagnostics": diag,
            "selected_features_path": selected_features_path,
            "dataset_provenance": provenance,
            "git_dirty": env_meta["git_dirty"],
        }
        write_run_record_atomic(
            pilot_dir / f"{run_id}.csv",
            pilot_dir / f"{run_id}.meta.json",
            row,
            sidecar_meta,
            phase="pilot_validation_only",
        )

        unique_rows[(condition, model_id)] = {
            **row,
            "is_alias": False,
            "source_run_id": run_id,
            "phase": "pilot_validation_only",
            "val_roc_auc": fit_res.val_roc_auc,
            "val_loss": fit_res.val_loss,
            "original_retention": diag["original_retention"],
            "noise_rejection": diag["noise_rejection"],
            "expected_random_retention": diag["expected_random_retention"],
            "expected_random_rejection": diag["expected_random_rejection"],
        }
        logical_rows.append(unique_rows[(condition, model_id)])

    # Add logical E2/N0 identity aliases for rf_filter and random_selection (no extra fit).
    mlp_n0 = unique_rows[("N0", "mlp")]
    for alias_model in ("rf_filter", "random_selection"):
        alias_row = dict(mlp_n0)
        alias_row.update({
            "run_id": f"extA_{dataset_name}_E2_{alias_model}_N0_seed{repeat_seed}_alias",
            "model": alias_model,
            "selector_seed": None,
            "selector_time": 0.0,
            "total_fit_time": float(mlp_n0["train_time"]),
            "selected_original_count": tx_bundle.d0,
            "selected_noise_count": 0,
            "notes": f"ext_a_pilot_validation_only;identity_alias_of={mlp_n0['run_id']}",
            "is_alias": True,
            "source_run_id": mlp_n0["run_id"],
            "original_retention": 1.0,
            "noise_rejection": None,
            "expected_random_retention": 1.0,
            "expected_random_rejection": None,
        })
        logical_rows.append(alias_row)

    summary_path = pilot_dir / f"pilot_summary_{dataset_name}_seed{repeat_seed}.csv"
    write_pilot_summary_csv(summary_path, logical_rows)
    print(json.dumps({"pilot_summary": str(summary_path), "logical_rows": logical_rows}, indent=2, ensure_ascii=False))
    return logical_rows


def _resolve_block_a_selected_configs(
    cfg: dict[str, Any],
    dataset_name: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Extract and validate full effective XGBoost and MLP selected configs for a Block A dataset."""
    selected_all = cfg.get("models", {}).get("selected", {})
    if not isinstance(selected_all, dict) or dataset_name not in selected_all:
        raise ValueError(f"Missing selected hyperparameters for Block A dataset {dataset_name!r}.")
    ds_sel = selected_all[dataset_name]
    xgb_cfg = ds_sel.get("xgboost")
    mlp_cfg = ds_sel.get("mlp")
    if not isinstance(xgb_cfg, dict) or "n_estimators" not in xgb_cfg:
        raise ValueError(f"Dataset {dataset_name!r} selected.xgboost must be a full hyperparameter dict.")
    if not isinstance(mlp_cfg, dict) or "hidden_dims" not in mlp_cfg:
        raise ValueError(f"Dataset {dataset_name!r} selected.mlp must be a full hyperparameter dict.")
    return dict(xgb_cfg), dict(mlp_cfg)


def _load_block_a_final_dataset_context(
    dataset_name: str,
    cfg: dict[str, Any],
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Load preprocessed TrainingBundle and train-transformed HoldoutBundle strictly for authorized Block A final runs."""
    output_root = _assert_block_a(cfg)
    ds_cfg = cfg["datasets"][dataset_name]
    openml_id = int(ds_cfg["openml_id"])
    cache_dir = resolve_safe_extension_path(cfg["paths"]["data_cache"], "data/cache", repo_root=repo_root)
    manifests_dir = resolve_safe_extension_path(cfg["paths"]["manifests_dir"], output_root, repo_root=repo_root)
    split_path = manifests_dir / f"split_{dataset_name}.json"
    if not split_path.exists():
        raise FileNotFoundError(f"Missing Block A split manifest for {dataset_name!r}: {split_path}")

    dup_policy = get_dataset_policy(dataset_name, cfg, "duplicate_policy")
    if dup_policy == "pending_preflight":
        raise ValueError(f"Dataset {dataset_name!r} still has duplicate_policy='pending_preflight'.")
    sentinel_val = float(ds_cfg.get("sentinel_value", -999.0))

    X_df, y_series, openml_meta = fetch_openml_dataset(openml_id=openml_id, cache_dir=cache_dir)
    raw_snapshot_sha256 = compute_dataframe_snapshot_sha256(X_df, y_series)
    X_proc, y_proc, dedup_info = apply_duplicate_policy(X_df, y_series, dup_policy, sentinel_value=sentinel_val)
    processed_snapshot_sha256 = compute_dataframe_snapshot_sha256(X_proc, y_proc)

    split_manifest = json.loads(split_path.read_text(encoding="utf-8"))
    if split_manifest.get("processed_snapshot_sha256", split_manifest.get("snapshot_sha256")) != processed_snapshot_sha256:
        raise ValueError(f"Split manifest snapshot mismatch for {dataset_name!r}.")

    bundle = build_training_bundle(dataset_name, openml_id, X_proc, y_proc, split_manifest, cfg)
    holdout = build_holdout_bundle(dataset_name, openml_id, X_proc, y_proc, split_manifest, cfg)

    set_tr = set(bundle.row_ids_train.tolist())
    set_va = set(bundle.row_ids_val.tolist())
    set_te = set(holdout.row_ids_test.tolist())
    assert set_tr.isdisjoint(set_va) and set_tr.isdisjoint(set_te) and set_va.isdisjoint(set_te)

    tx_bundle, fitted_prep = preprocess_training_bundle(bundle, cfg)
    X_test_tx = transform_features(fitted_prep, holdout.X_test)
    provenance = {
        "dataset": dataset_name,
        "openml": openml_meta,
        "raw_snapshot_sha256": raw_snapshot_sha256,
        "processed_snapshot_sha256": processed_snapshot_sha256,
        "duplicate_policy": dup_policy,
        "n_rows_raw": dedup_info["n_rows_raw"],
        "n_rows_processed": dedup_info["n_rows_processed"],
        "n_rows_dropped": dedup_info["n_rows_dropped"],
        "split_id": bundle.split_id,
    }
    return {
        "tx_bundle": tx_bundle,
        "X_test_tx": X_test_tx,
        "y_test": holdout.y_test,
        "provenance": provenance,
        "dedup_info": dedup_info,
        "openml_meta": openml_meta,
    }


def run_block_a_final(
    cfg: dict[str, Any],
    freeze_manifest_path: Path,
    device: str,
    dataset: str | None = None,
    seed: int | None = None,
    run_all: bool = False,
    resume: bool = False,
    validation_mode: str = "live",
    dataset_context_loader_fn: Callable[..., dict[str, Any]] | None = None,
    rf_selector_fn: Callable[..., Any] = select_rf_features,
    repo_root: Path | None = None,
) -> list[dict[str, Any]]:
    """Execute authorized Block A final evaluation under fail-closed live block freeze validation."""
    output_root = _assert_block_a(cfg)
    if validation_mode != "live":
        raise ValueError("Historical manifest verification cannot authorize final execution; mode='live' is mandatory.")

    manifests_dir = resolve_safe_extension_path(cfg["paths"]["manifests_dir"], output_root, repo_root=repo_root)
    raw_dir = resolve_safe_extension_path(cfg["paths"]["raw_dir"], output_root, repo_root=repo_root)
    sel_dir = resolve_safe_extension_path(
        Path(cfg["paths"]["selected_features_dir"]) / "final",
        output_root,
        repo_root=repo_root,
    )
    resolve_safe_extension_path(cfg["paths"]["data_cache"], "data/cache", repo_root=repo_root)

    if not run_all and dataset is None and seed is None:
        raise ValueError("--final requires --all, --seed, or both --dataset and --seed.")
    if not freeze_manifest_path.exists():
        raise FileNotFoundError(f"Extension freeze manifest not found: {freeze_manifest_path}")
    try:
        raw_manifest = json.loads(freeze_manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in extension freeze manifest {freeze_manifest_path}: {exc}") from exc
    if not isinstance(raw_manifest, dict):
        raise ValueError("Extension freeze manifest root must be a JSON object.")
    if raw_manifest.get("manifest_kind") != "extension_block_freeze":
        raise ValueError(
            f"Refusing non-extension freeze manifest (got manifest_kind={raw_manifest.get('manifest_kind')!r})."
        )

    manifest_scope = raw_manifest.get("scope", {})
    if not isinstance(manifest_scope, dict):
        raise ValueError("Extension freeze manifest 'scope' must be a mapping.")
    req_datasets = [str(dataset)] if dataset is not None else [str(d) for d in manifest_scope.get("datasets", [])]
    req_seeds = [int(seed)] if seed is not None else [int(s) for s in manifest_scope.get("repeat_seeds", [])]
    if not req_datasets or not req_seeds:
        raise ValueError("Requested datasets and repeat_seeds cannot be empty for Block A final execution.")

    cpu_threads = int(cfg["execution"]["cpu_threads"])
    env_meta = collect_environment_metadata(device=device, cpu_threads=cpu_threads, repo_root=repo_root)
    expected_deps = collect_block_a_dependency_fingerprints(cfg, repo_root=repo_root)
    manifest = validate_extension_freeze_manifest(
        manifest_path=freeze_manifest_path,
        cfg=cfg,
        requested_block="a",
        requested_scope={
            "datasets": req_datasets,
            "repeat_seeds": req_seeds,
            "experiments": ["E1", "E2"],
            "conditions": list(cfg["noise"]["levels"].keys()),
            "models": list(cfg["models"]["canonical_ids"]),
        },
        env_meta=env_meta,
        mode="live",
        expected_dependency_fingerprints=expected_deps,
        repo_root=repo_root,
    )

    write_environment_manifest(manifests_dir / f"{env_meta['environment_id']}.json", env_meta)

    config_id = str(manifest["config_id"])
    scheme = str(cfg["seed_scheme_version"])
    mlp_train_cfg = cfg["models"]["mlp_training"]
    rf_cfg = cfg["selection"].get("rf_final", cfg["selection"]["rf_pilot"])
    eval_cfg = cfg["evaluation"]
    labels = tuple(int(x) for x in eval_cfg["labels"])
    zero_div = float(eval_cfg["macro_f1_zero_division"])
    threshold = float(mlp_train_cfg["threshold"])
    e1_ratio = float(cfg["selection"]["e1_keep_ratio"])

    loader = dataset_context_loader_fn or (
        lambda ds_name, c: _load_block_a_final_dataset_context(ds_name, c, repo_root=repo_root)
    )
    cells = enumerate_unique_cells(req_datasets, req_seeds)
    ds_contexts: dict[str, dict[str, Any]] = {}
    pool_cache: dict[tuple[str, int], dict[str, Any]] = {}
    results: list[dict[str, Any]] = []

    for cell in cells:
        ds = cell["dataset"]
        rep_seed = int(cell["repeat_seed"])
        exp = cell["experiment"]
        cond = cell["condition"]
        model_id = cell["model"]

        if ds not in ds_contexts:
            ds_contexts[ds] = loader(ds, cfg)
        ctx = ds_contexts[ds]
        tx_bundle = ctx["tx_bundle"]

        if (ds, rep_seed) not in pool_cache:
            n_seeds = derive_noise_seeds(ds, rep_seed, scheme_version=scheme)
            pool_cache[(ds, rep_seed)] = {
                "seeds": n_seeds,
                "train": generate_split_noise_pool(tx_bundle.X_train.shape[0], tx_bundle.d0, n_seeds["train"]),
                "val": generate_split_noise_pool(tx_bundle.X_val.shape[0], tx_bundle.d0, n_seeds["val"]),
                "test": generate_split_noise_pool(ctx["X_test_tx"].shape[0], tx_bundle.d0, n_seeds["test"]),
            }
        pools = pool_cache[(ds, rep_seed)]
        n_seeds = pools["seeds"]

        dn_expected = compute_actual_noise_ratio(tx_bundle.d0, 0)
        del dn_expected
        noisy = inject_training_bundle_noise(
            tx_bundle,
            condition=cond,
            noise_seeds={"train": n_seeds["train"], "val": n_seeds["val"]},
            train_pool=pools["train"],
            val_pool=pools["val"],
        )
        X_test_noisy, dn_test, fp_test = inject_noise_split(
            ctx["X_test_tx"],
            d0=tx_bundle.d0,
            condition=cond,
            noise_seed=n_seeds["test"],
            noise_pool=pools["test"],
        )
        assert dn_test == noisy.dn

        selector_name = model_id if model_id in ("rf_filter", "random_selection") else "none"
        k_eff = compute_k(exp, noisy.d0, e1_ratio) if selector_name != "none" else (noisy.d0 + noisy.dn)
        ds_snapshot = str(manifest["dependency_fingerprints"]["dataset_snapshots"][ds])
        cell_key = compute_ext_scientific_cell_key(
            study_block="a",
            dataset=ds,
            dataset_snapshot_id=ds_snapshot,
            parent_split_id=tx_bundle.split_id,
            subset_id="full_e2_cap",
            n_train=tx_bundle.n_train_used,
            experiment=exp,
            condition=cond,
            actual_dn=noisy.dn,
            model=model_id,
            selector=selector_name,
            k_effective=k_eff,
            repeat_seed=rep_seed,
            config_id=config_id,
            noise_scheme_version=scheme,
        )
        exec_key = compute_ext_execution_key(
            identity_key=cell_key,
            study_block="a",
            phase="final",
            git_commit=str(env_meta["git_commit"]),
            environment_id=str(env_meta["environment_id"]),
            device=device,
            cpu_threads=cpu_threads,
        )

        if resume:
            done_csv = find_completed_execution(raw_dir, exec_key, required_phase="final")
            if done_csv is not None:
                results.append({
                    "run_id": done_csv.stem,
                    "status": "skipped_resume",
                    "execution_key": exec_key,
                    "scientific_cell_key": cell_key,
                })
                continue

        stem_prefix = f"extA_{ds}_{exp}_{model_id}_{cond}_seed{rep_seed}__{exec_key}"
        attempt = next_attempt_id(raw_dir, stem_prefix)
        run_id = f"{stem_prefix}__a{attempt:02d}"
        csv_path = raw_dir / f"{run_id}.csv"
        sidecar_path = raw_dir / f"{run_id}.meta.json"
        error_path = raw_dir / f"{run_id}.error.txt"

        xgb_cfg, mlp_arch_cfg = _resolve_block_a_selected_configs(cfg, ds)
        if model_id == "xgboost":
            candidate_id = str(xgb_cfg["candidate_id"])
            eff_hash = compute_effective_model_config_hash("xgboost", xgb_cfg)
        else:
            candidate_id = str(mlp_arch_cfg["candidate_id"])
            eff_hash = compute_effective_model_config_hash("mlp", mlp_arch_cfg, mlp_train_cfg)

        model_seed = derive_model_seed(ds, rep_seed, model_id, scheme_version=scheme)
        selector_seed: int | None = None
        selector_time = 0.0
        selected_features_path: str | None = None
        selected_indices = tuple(range(noisy.X_train.shape[1]))

        base_row: dict[str, Any] = {
            "run_id": run_id,
            "experiment": exp,
            "dataset": ds,
            "openml_id": tx_bundle.openml_id,
            "model": model_id,
            "condition": cond,
            "noise_ratio": cfg["noise"]["levels"][cond],
            "n_original_features": noisy.d0,
            "n_noise_features": noisy.dn,
            "n_selected_features": None,
            "n_train": tx_bundle.n_train_used,
            "repeat_seed": rep_seed,
            "split_seed": int(cfg["split"]["split_seed"]),
            "subsample_seed": int(cfg["split"]["subsample_seed"]),
            "noise_seed": "NA" if noisy.dn == 0 else f"tr={n_seeds['train']};val={n_seeds['val']};te={n_seeds['test']}",
            "model_seed": model_seed,
            "selector_seed": None,
            "split_id": tx_bundle.split_id,
            "val_accuracy": None,
            "val_macro_f1": None,
            "test_accuracy": None,
            "test_macro_f1": None,
            "test_roc_auc": None,
            "selector_time": 0.0,
            "train_time": None,
            "total_fit_time": None,
            "epochs_run": None,
            "best_epoch": None,
            "n_params": None,
            "selected_original_count": None,
            "selected_noise_count": None,
            "config_id": config_id,
            "git_commit": env_meta["git_commit"],
            "environment_id": env_meta["environment_id"],
            "device": device,
            "status": "failed",
            "notes": f"ext_a_final;cell={cell_key};candidate={candidate_id}",
        }

        try:
            if model_id == "rf_filter":
                selector_seed = derive_selector_seed(ds, rep_seed, exp, cond, "rf_filter", scheme_version=scheme)
                sel_res = rf_selector_fn(noisy.X_train, noisy.y_train, k=k_eff, rf_config=rf_cfg, seed=selector_seed)
                selector_time = sel_res.selector_time
                selected_indices = sel_res.selected_indices
                assert list(selected_indices) == sorted(selected_indices)
                X_tr_m = apply_selected_features(noisy.X_train, selected_indices)
                X_va_m = apply_selected_features(noisy.X_val, selected_indices)
                X_te_m = apply_selected_features(X_test_noisy, selected_indices)
                diag = compute_selection_diagnostics(selected_indices, d0=noisy.d0, dn=noisy.dn)
                sel_json = sel_dir / f"{run_id}.json"
                write_selected_features_atomic(sel_json, {
                    "study": "extended",
                    "study_block": "a",
                    "run_id": run_id,
                    "experiment": exp,
                    "dataset": ds,
                    "condition": cond,
                    "selector": "rf_filter",
                    "selector_seed": selector_seed,
                    "d0": noisy.d0,
                    "dn": noisy.dn,
                    "k": k_eff,
                    "selected_indices": list(selected_indices),
                    "selected_feature_names": [noisy.feature_names[i] for i in selected_indices],
                    "rf_ranking_indices": list(sel_res.rf_ranking_indices or ()),
                    "rf_importances": list(sel_res.rf_importances or ()),
                    "selector_time": selector_time,
                    "diagnostics": diag,
                })
                selected_features_path = str(sel_json)
            elif model_id == "random_selection":
                selector_seed = derive_selector_seed(ds, rep_seed, exp, cond, "random_selection", scheme_version=scheme)
                sel_res = select_random_features(noisy.X_train.shape[1], k=k_eff, seed=selector_seed)
                selector_time = sel_res.selector_time
                selected_indices = sel_res.selected_indices
                assert list(selected_indices) == sorted(selected_indices)
                X_tr_m = apply_selected_features(noisy.X_train, selected_indices)
                X_va_m = apply_selected_features(noisy.X_val, selected_indices)
                X_te_m = apply_selected_features(X_test_noisy, selected_indices)
                diag = compute_selection_diagnostics(selected_indices, d0=noisy.d0, dn=noisy.dn)
                sel_json = sel_dir / f"{run_id}.json"
                write_selected_features_atomic(sel_json, {
                    "study": "extended",
                    "study_block": "a",
                    "run_id": run_id,
                    "experiment": exp,
                    "dataset": ds,
                    "condition": cond,
                    "selector": "random_selection",
                    "selector_seed": selector_seed,
                    "d0": noisy.d0,
                    "dn": noisy.dn,
                    "k": k_eff,
                    "selected_indices": list(selected_indices),
                    "selected_feature_names": [noisy.feature_names[i] for i in selected_indices],
                    "selector_time": selector_time,
                    "diagnostics": diag,
                })
                selected_features_path = str(sel_json)
            else:
                X_tr_m = noisy.X_train
                X_va_m = noisy.X_val
                X_te_m = X_test_noisy
                diag = compute_selection_diagnostics(selected_indices, d0=noisy.d0, dn=noisy.dn)

            if model_id == "xgboost":
                fit_res = train_xgboost(
                    X_tr_m,
                    noisy.y_train,
                    X_va_m,
                    noisy.y_val,
                    xgb_cfg=xgb_cfg,
                    model_seed=model_seed,
                    device=device,
                    threshold=threshold,
                    labels=labels,
                    zero_division=zero_div,
                )
                test_metrics = evaluate_model(
                    fit_res.model, X_te_m, ctx["y_test"], model_family="xgboost",
                    device=device, threshold=threshold, labels=labels, zero_division=zero_div,
                )
            else:
                fit_res = train_mlp(
                    X_tr_m,
                    noisy.y_train,
                    X_va_m,
                    noisy.y_val,
                    mlp_arch_cfg=mlp_arch_cfg,
                    mlp_train_cfg=mlp_train_cfg,
                    model_seed=model_seed,
                    device=device,
                    cpu_threads=cpu_threads,
                    labels=labels,
                    zero_division=zero_div,
                    model_id=model_id,
                )
                test_metrics = evaluate_model(
                    fit_res.model, X_te_m, ctx["y_test"], model_family="mlp",
                    device=device, threshold=threshold, labels=labels, zero_division=zero_div,
                )

            row = dict(base_row)
            row.update({
                "n_selected_features": int(X_tr_m.shape[1]),
                "selector_seed": selector_seed,
                "val_accuracy": fit_res.val_accuracy,
                "val_macro_f1": fit_res.val_macro_f1,
                "test_accuracy": float(test_metrics["accuracy"]),
                "test_macro_f1": float(test_metrics["macro_f1"]),
                "test_roc_auc": test_metrics["roc_auc"],
                "selector_time": float(selector_time),
                "train_time": float(fit_res.train_time),
                "total_fit_time": float(selector_time + fit_res.train_time),
                "epochs_run": fit_res.epochs_run,
                "best_epoch": fit_res.best_epoch,
                "n_params": fit_res.n_params,
                "selected_original_count": diag["selected_original_count"],
                "selected_noise_count": diag["selected_noise_count"],
                "status": "success",
            })
            sidecar_meta = {
                "study": "extended",
                "study_block": "a",
                "phase": "final",
                "status": "success",
                "scientific_cell_key": cell_key,
                "execution_key": exec_key,
                "attempt_id": attempt,
                "dataset_snapshot_id": ds_snapshot,
                "parent_split_id": tx_bundle.split_id,
                "subset_id": "full_e2_cap",
                "candidate_id": candidate_id,
                "effective_model_config_hash": eff_hash,
                "actual_noise_ratio": compute_actual_noise_ratio(noisy.d0, noisy.dn),
                "seed_stream_manifest": {"noise": n_seeds, "model_seed": model_seed, "selector_seed": selector_seed},
                "noise_fingerprint": {"train": noisy.noise_fingerprint_train, "val": noisy.noise_fingerprint_val, "test": fp_test},
                "val_roc_auc": fit_res.val_roc_auc,
                "val_loss": fit_res.val_loss,
                "diagnostics": diag,
                "selected_features_path": selected_features_path,
                "cpu_threads": cpu_threads,
                "freeze_manifest_config_sha256": manifest["config_sha256"],
                "freeze_manifest_config_id": manifest["config_id"],
                "freeze_manifest_git_commit": manifest["git_commit"],
            }
            write_run_record_atomic(csv_path, sidecar_path, row, sidecar_meta, phase="final")
            results.append(row)
        except Exception:
            tb = traceback.format_exc()
            sidecar_meta = {
                "study": "extended",
                "study_block": "a",
                "phase": "final",
                "status": "failed",
                "scientific_cell_key": cell_key,
                "execution_key": exec_key,
                "attempt_id": attempt,
                "dataset_snapshot_id": ds_snapshot,
                "parent_split_id": tx_bundle.split_id,
                "subset_id": "full_e2_cap",
                "candidate_id": candidate_id,
                "effective_model_config_hash": eff_hash,
                "selected_features_path": selected_features_path,
            }
            write_failed_run_atomic(csv_path, sidecar_path, error_path, base_row, sidecar_meta, tb, phase="final")
            results.append({**base_row, "status": "failed"})

    return results
