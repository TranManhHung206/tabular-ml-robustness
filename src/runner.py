"""Experiment orchestration: dry-run enumeration, pilot, clean tuning (A2), and guarded final runs."""

from __future__ import annotations

import json
import traceback
from pathlib import Path
from typing import Any, Callable

from src.config import (
    collect_environment_metadata,
    compute_config_sha256,
    compute_effective_model_config_hash,
    compute_execution_key,
    compute_scientific_cell_key,
    compute_tuning_identity_key,
    derive_model_seed,
    derive_noise_seeds,
    derive_selector_seed,
    validate_freeze_manifest,
)
from src.data import (
    apply_duplicate_policy,
    build_holdout_bundle,
    build_training_bundle,
    compute_dataframe_snapshot_sha256,
    fetch_openml_dataset,
    get_dataset_policy,
    load_training_bundle_for_dataset,
    validate_split_manifest,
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


def _lookup_candidate(candidates: list[dict[str, Any]], candidate_id: str) -> dict[str, Any]:
    for cand in candidates:
        if cand.get("candidate_id") == candidate_id:
            return dict(cand)
    raise KeyError(f"Candidate ID {candidate_id!r} not found in config.")


def get_tier_scope(cfg: dict[str, Any], tier: str) -> tuple[list[str], list[int]]:
    """Return (datasets, repeat_seeds) defined for tier1, tier2, or tier3."""
    all_datasets = list(cfg["datasets"].keys())
    all_seeds = [int(s) for s in cfg["seeds"]["repeat_seeds"]]
    if tier == "tier1":
        return all_datasets[:1], all_seeds[:1]
    if tier == "tier2":
        return all_datasets[:2], all_seeds
    if tier == "tier3":
        return all_datasets, all_seeds
    raise ValueError(f"Unknown tier {tier!r}; expected tier1, tier2, or tier3.")


def enumerate_unique_cells(
    datasets: list[str],
    repeat_seeds: list[int],
) -> list[dict[str, Any]]:
    """Enumerate exact unique predictor fits (16 per dataset/repeat; 0 raw aliases)."""
    cells: list[dict[str, Any]] = []
    for ds in datasets:
        for seed in repeat_seeds:
            # E2 N0: xgboost + mlp (rf_filter & random_selection are identity aliases of mlp)
            for model in ("xgboost", "mlp"):
                cells.append({"experiment": "E2", "dataset": ds, "condition": "N0", "model": model, "repeat_seed": int(seed)})
            # E2 noisy: all 4 models
            for cond in ("N25", "N50", "N100"):
                for model in ("xgboost", "mlp", "rf_filter", "random_selection"):
                    cells.append({"experiment": "E2", "dataset": ds, "condition": cond, "model": model, "repeat_seed": int(seed)})
            # E1 clean: rf_filter + random_selection (xgboost & mlp alias E2/N0)
            for model in ("rf_filter", "random_selection"):
                cells.append({"experiment": "E1", "dataset": ds, "condition": "N0", "model": model, "repeat_seed": int(seed)})
    return cells


def enumerate_expected_aliases(
    datasets: list[str],
    repeat_seeds: list[int],
) -> list[dict[str, Any]]:
    """Enumerate expected logical alias cells (4 per dataset/repeat)."""
    aliases: list[dict[str, Any]] = []
    for ds in datasets:
        for seed in repeat_seeds:
            s = int(seed)
            aliases.append({"experiment": "E2", "dataset": ds, "condition": "N0", "model": "rf_filter", "repeat_seed": s, "source_experiment": "E2", "source_condition": "N0", "source_model": "mlp"})
            aliases.append({"experiment": "E2", "dataset": ds, "condition": "N0", "model": "random_selection", "repeat_seed": s, "source_experiment": "E2", "source_condition": "N0", "source_model": "mlp"})
            aliases.append({"experiment": "E1", "dataset": ds, "condition": "N0", "model": "xgboost", "repeat_seed": s, "source_experiment": "E2", "source_condition": "N0", "source_model": "xgboost"})
            aliases.append({"experiment": "E1", "dataset": ds, "condition": "N0", "model": "mlp", "repeat_seed": s, "source_experiment": "E2", "source_condition": "N0", "source_model": "mlp"})
    return aliases


def summarize_matrix_counts(
    cfg: dict[str, Any],
    tier: str,
    datasets: list[str] | None = None,
    repeat_seeds: list[int] | None = None,
) -> dict[str, Any]:
    """Compute exact expected fit, RF selector, alias, logical row, and tuning counts."""
    tier_ds, tier_seeds = get_tier_scope(cfg, tier)
    ds_list = datasets if datasets is not None else tier_ds
    seed_list = repeat_seeds if repeat_seeds is not None else tier_seeds

    unique_cells = enumerate_unique_cells(ds_list, seed_list)
    alias_cells = enumerate_expected_aliases(ds_list, seed_list)
    rf_fits = sum(1 for c in unique_cells if c["model"] == "rf_filter")
    n_xgb_cands = len(cfg["models"]["xgboost_candidates"])
    n_mlp_cands = len(cfg["models"]["mlp_candidates"])
    max_tuning_fits = len(ds_list) * (n_xgb_cands + n_mlp_cands)

    return {
        "tier": tier,
        "datasets": ds_list,
        "repeat_seeds": seed_list,
        "unique_predictor_fits": len(unique_cells),
        "e2_unique_predictor_fits": sum(1 for c in unique_cells if c["experiment"] == "E2"),
        "e1_unique_predictor_fits": sum(1 for c in unique_cells if c["experiment"] == "E1"),
        "rf_selector_fits": rf_fits,
        "alias_rows": len(alias_cells),
        "logical_result_rows": len(unique_cells) + len(alias_cells),
        "max_clean_tuning_fits": max_tuning_fits,
        "total_expected_fits_incl_rf_and_max_tuning": len(unique_cells) + rf_fits + max_tuning_fits,
    }


def run_dry_run(
    cfg: dict[str, Any],
    tier: str,
    dataset: str | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Print exact matrix counts without downloading datasets or training models."""
    tier_ds, tier_seeds = get_tier_scope(cfg, tier)
    ds_list = [dataset] if dataset is not None else tier_ds
    seed_list = [int(seed)] if seed is not None else tier_seeds
    summary = summarize_matrix_counts(cfg, tier=tier, datasets=ds_list, repeat_seeds=seed_list)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def select_best_tuning_candidate(
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Select winning candidate using D12 tie-break: val_accuracy desc, val_macro_f1 desc, val_loss asc, candidate_index asc."""
    valid = [r for r in records if r.get("status") == "success"]
    if not valid:
        raise RuntimeError("No successful tuning candidates available to select.")
    ordered = sorted(
        valid,
        key=lambda r: (
            -float(r["val_accuracy"]),
            -float(r["val_macro_f1"]),
            float(r["val_loss"]),
            int(r["candidate_index"]),
        ),
    )
    return ordered[0]


def run_tuning(
    dataset_name: str,
    device: str,
    cfg: dict[str, Any],
    resume: bool = False,
) -> dict[str, Any]:
    """Run clean validation-only hyperparameter tuning (<=5 candidates per model, D10-D12, A2)."""
    bundle, provenance = load_training_bundle_for_dataset(dataset_name, cfg)
    tx_bundle, _ = preprocess_training_bundle(bundle, cfg)

    cpu_threads = int(cfg["execution"]["cpu_threads"])
    env_meta = collect_environment_metadata(device=device, cpu_threads=cpu_threads)
    config_id = f"cfg_{compute_config_sha256(cfg)[:12]}"
    scheme = str(cfg["seed_scheme_version"])
    tuning_seed = int(cfg["seeds"]["tuning_seed"])

    manifests_dir = Path(cfg["paths"]["manifests_dir"])
    tuning_dir = Path(cfg["paths"]["tuning_dir"])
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
            tune_identity = compute_tuning_identity_key(
                dataset=dataset_name,
                dataset_snapshot_id=provenance["processed_snapshot_sha256"],
                split_id=tx_bundle.split_id,
                model=model_id,
                candidate_id=cand_id,
                effective_model_config_hash=eff_hash,
                tuning_seed=tuning_seed,
                config_id=config_id,
            )
            exec_key = compute_execution_key(
                identity_key=tune_identity,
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

            stem_prefix = f"{dataset_name}_tune_{model_id}_{cand_id}_seed{tuning_seed}__{exec_key}"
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
                "notes": f"tuning_validation_only;candidate={cand_id}",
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
        "run_id", "dataset", "model", "candidate_id", "candidate_index",
        "effective_model_config_hash", "tuning_identity_key", "execution_key",
        "attempt_id", "val_accuracy", "val_macro_f1", "val_roc_auc", "val_loss",
        "train_time", "epochs_run", "best_epoch", "n_params", "status",
    ]
    write_csv_atomic(tuning_dir / f"tuning_summary_{dataset_name}.csv", csv_cols, all_records)
    print(json.dumps(summary_payload["recommended"], indent=2, ensure_ascii=False))
    return summary_payload


def run_pilot(
    dataset_name: str,
    repeat_seed: int,
    device: str,
    cfg: dict[str, Any],
    rf_selector_fn: Callable[..., Any] = select_rf_features,
    bundle_loader_fn: Callable[..., Any] = load_training_bundle_for_dataset,
) -> list[dict[str, Any]]:
    """Run Day-1 vertical slice pilot (E2, N0 & N100, 1 seed, validation-only: 6 fits + 1 RF fit)."""
    bundle, provenance = bundle_loader_fn(dataset_name, cfg)
    tx_bundle, _ = preprocess_training_bundle(bundle, cfg)

    cpu_threads = int(cfg["execution"]["cpu_threads"])
    env_meta = collect_environment_metadata(device=device, cpu_threads=cpu_threads)
    config_id = f"cfg_{compute_config_sha256(cfg)[:12]}"
    scheme = str(cfg["seed_scheme_version"])

    manifests_dir = Path(cfg["paths"]["manifests_dir"])
    pilot_dir = Path(cfg["paths"]["pilot_dir"])
    sel_dir = Path(cfg["paths"]["selected_features_dir"]) / "pilot"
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
        run_id = f"{dataset_name}_E2_{model_id}_{condition}_seed{repeat_seed}_pilot"

        selector_seed: int | None = None
        selector_time = 0.0
        selected_features_path: str | None = None
        selected_indices = tuple(range(noisy.X_train.shape[1]))

        if model_id == "rf_filter":
            selector_seed = derive_selector_seed(
                dataset_name, repeat_seed, "E2", condition, "rf_filter", scheme_version=scheme
            )
            k = compute_k("E2", noisy.d0, float(cfg["selection"]["e1_keep_ratio"]))
            sel_res = rf_selector_fn(noisy.X_train, noisy.y_train, k=k, rf_config=rf_cfg, seed=selector_seed)
            selector_time = sel_res.selector_time
            selected_indices = sel_res.selected_indices
            X_tr_model = apply_selected_features(noisy.X_train, selected_indices)
            X_va_model = apply_selected_features(noisy.X_val, selected_indices)
            diag = compute_selection_diagnostics(selected_indices, d0=noisy.d0, dn=noisy.dn)
            sel_payload = {
                "run_id": run_id,
                "experiment": "E2",
                "dataset": dataset_name,
                "condition": condition,
                "selector": "rf_filter",
                "selector_seed": selector_seed,
                "d0": noisy.d0,
                "dn": noisy.dn,
                "k": k,
                "selected_indices": list(selected_indices),
                "selected_feature_names": [noisy.feature_names[i] for i in selected_indices],
                "rf_ranking_indices": list(sel_res.rf_ranking_indices or ()),
                "rf_importances": list(sel_res.rf_importances or ()),
                "selector_time": selector_time,
                "diagnostics": diag,
            }
            sel_json_path = sel_dir / f"{run_id}.json"
            write_selected_features_atomic(sel_json_path, sel_payload)
            selected_features_path = str(sel_json_path)
        elif model_id == "random_selection":
            selector_seed = derive_selector_seed(
                dataset_name, repeat_seed, "E2", condition, "random_selection", scheme_version=scheme
            )
            k = compute_k("E2", noisy.d0, float(cfg["selection"]["e1_keep_ratio"]))
            sel_res = select_random_features(noisy.X_train.shape[1], k=k, seed=selector_seed)
            selector_time = sel_res.selector_time
            selected_indices = sel_res.selected_indices
            X_tr_model = apply_selected_features(noisy.X_train, selected_indices)
            X_va_model = apply_selected_features(noisy.X_val, selected_indices)
            diag = compute_selection_diagnostics(selected_indices, d0=noisy.d0, dn=noisy.dn)
            sel_payload = {
                "run_id": run_id,
                "experiment": "E2",
                "dataset": dataset_name,
                "condition": condition,
                "selector": "random_selection",
                "selector_seed": selector_seed,
                "d0": noisy.d0,
                "dn": noisy.dn,
                "k": k,
                "selected_indices": list(selected_indices),
                "selected_feature_names": [noisy.feature_names[i] for i in selected_indices],
                "selector_time": selector_time,
                "diagnostics": diag,
            }
            sel_json_path = sel_dir / f"{run_id}.json"
            write_selected_features_atomic(sel_json_path, sel_payload)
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
            "notes": f"pilot_validation_only;candidate={candidate_id}",
        }
        sidecar_meta: dict[str, Any] = {
            "phase": "pilot_validation_only",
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
        csv_path = pilot_dir / f"{run_id}.csv"
        sidecar_path = pilot_dir / f"{run_id}.meta.json"
        write_run_record_atomic(csv_path, sidecar_path, row, sidecar_meta, phase="pilot_validation_only")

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
            "run_id": f"{dataset_name}_E2_{alias_model}_N0_seed{repeat_seed}_alias",
            "model": alias_model,
            "selector_seed": None,
            "selector_time": 0.0,
            "total_fit_time": float(mlp_n0["train_time"]),
            "selected_original_count": tx_bundle.d0,
            "selected_noise_count": 0,
            "notes": f"pilot_validation_only;identity_alias_of={mlp_n0['run_id']}",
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


def _load_final_dataset_context(
    dataset_name: str,
    cfg: dict[str, Any],
    *,
    freeze_manifest: dict[str, Any] | None = None,
    verified_split_manifest: dict[str, Any] | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Load preprocessed TrainingBundle and train-transformed HoldoutBundle using verified split snapshot (F1)."""
    ds_map = {**cfg.get("datasets", {}), **cfg.get("fallbacks", {})}
    openml_id = int(ds_map[dataset_name]["openml_id"])
    cache_dir = Path(cfg["paths"]["data_cache"])
    manifests_dir = Path(cfg["paths"]["manifests_dir"])
    if repo_root is not None:
        if not cache_dir.is_absolute():
            cache_dir = Path(repo_root) / cache_dir
        if not manifests_dir.is_absolute():
            manifests_dir = Path(repo_root) / manifests_dir
    split_path = manifests_dir / f"split_{dataset_name}.json"

    dup_policy = get_dataset_policy(dataset_name, cfg, "duplicate_policy")
    if dup_policy == "pending_preflight":
        raise ValueError(
            f"Dataset {dataset_name!r} has duplicate_policy='pending_preflight'; resolve D6 before modeling."
        )
    sentinel_val = float(ds_map[dataset_name].get("sentinel_value", -999.0))
    X_df, y_series, openml_meta = fetch_openml_dataset(openml_id=openml_id, cache_dir=cache_dir)
    raw_snapshot_sha256 = compute_dataframe_snapshot_sha256(X_df, y_series)
    X_proc, y_proc, dedup_info = apply_duplicate_policy(
        X_df, y_series, dup_policy, sentinel_value=sentinel_val
    )
    processed_snapshot_sha256 = compute_dataframe_snapshot_sha256(X_proc, y_proc)

    expected_snapshot = (
        str(freeze_manifest.get("dataset_snapshots", {}).get(dataset_name))
        if freeze_manifest is not None
        else processed_snapshot_sha256
    )
    expected_split_id = (
        str(freeze_manifest.get("split_ids", {}).get(dataset_name))
        if freeze_manifest is not None
        else None
    )
    if processed_snapshot_sha256 != expected_snapshot:
        raise ValueError(
            f"Processed snapshot mismatch for {dataset_name!r}: live={processed_snapshot_sha256!r} != frozen={expected_snapshot!r}."
        )

    if verified_split_manifest is not None:
        split_manifest = verified_split_manifest
    else:
        with split_path.open("r", encoding="utf-8") as f:
            split_manifest = json.load(f)

    verified = validate_split_manifest(
        split_manifest,
        expected_dataset=dataset_name,
        expected_processed_snapshot_sha256=expected_snapshot,
        expected_split_id=expected_split_id,
        expected_n_rows=int(len(y_proc)),
        expected_original_row_ids=dedup_info["kept_original_row_ids"],
        require_snapshot_metadata=True,
        split_path_label=str(split_path),
    )

    bundle = build_training_bundle(
        dataset_name,
        openml_id,
        X_proc,
        y_proc,
        split_manifest,
        cfg,
        expected_original_row_ids=dedup_info["kept_original_row_ids"],
        expected_split_id=verified["split_id"],
        expected_processed_snapshot_sha256=expected_snapshot,
    )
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
    tx_bundle, fitted_prep = preprocess_training_bundle(bundle, cfg)
    holdout = build_holdout_bundle(
        dataset_name,
        openml_id,
        X_proc,
        y_proc,
        split_manifest,
        cfg,
        expected_original_row_ids=dedup_info["kept_original_row_ids"],
        expected_split_id=verified["split_id"],
        expected_processed_snapshot_sha256=expected_snapshot,
    )
    X_test_tx = transform_features(fitted_prep, holdout.X_test)
    return {
        "tx_bundle": tx_bundle,
        "X_test_tx": X_test_tx,
        "y_test": holdout.y_test,
        "provenance": provenance,
        "dedup_info": dedup_info,
        "openml_meta": openml_meta,
    }


def run_final(
    cfg: dict[str, Any],
    freeze_manifest_path: Path,
    device: str,
    dataset: str | None = None,
    seed: int | None = None,
    run_all: bool = False,
    resume: bool = False,
    repo_root: Path | None = None,
) -> list[dict[str, Any]]:
    """Execute authorized final evaluation cells under fail-closed freeze manifest validation."""
    cpu_threads = int(cfg["execution"]["cpu_threads"])
    env_meta = collect_environment_metadata(device=device, cpu_threads=cpu_threads, repo_root=repo_root)

    if not run_all and (dataset is None or seed is None):
        raise ValueError("--final requires either --all or both --dataset and --seed.")

    raw_manifest = json.loads(freeze_manifest_path.read_text(encoding="utf-8"))
    req_datasets = list(raw_manifest.get("approved_datasets", [])) if run_all else [str(dataset)]
    req_seeds = [int(s) for s in raw_manifest.get("approved_seeds", [])] if run_all else [int(seed)]

    verified_splits: dict[str, dict[str, Any]] = {}
    manifest = validate_freeze_manifest(
        manifest_path=freeze_manifest_path,
        cfg=cfg,
        requested_datasets=req_datasets,
        requested_seeds=req_seeds,
        env_meta=env_meta,
        repo_root=repo_root,
        out_verified_splits=verified_splits,
    )

    manifests_dir = Path(cfg["paths"]["manifests_dir"])
    raw_dir = Path(cfg["paths"]["raw_dir"])
    sel_dir = Path(cfg["paths"]["selected_features_dir"]) / "final"
    if repo_root is not None:
        if not manifests_dir.is_absolute():
            manifests_dir = Path(repo_root) / manifests_dir
        if not raw_dir.is_absolute():
            raw_dir = Path(repo_root) / raw_dir
        if not sel_dir.is_absolute():
            sel_dir = Path(repo_root) / sel_dir
    write_environment_manifest(manifests_dir / f"{env_meta['environment_id']}.json", env_meta)

    config_id = manifest["config_id"]
    scheme = str(cfg["seed_scheme_version"])
    mlp_train_cfg = cfg["models"]["mlp_training"]
    rf_cfg = cfg["selection"].get("rf_final", cfg["selection"]["rf_pilot"])
    eval_cfg = cfg["evaluation"]
    labels = tuple(int(x) for x in eval_cfg["labels"])
    zero_div = float(eval_cfg["macro_f1_zero_division"])
    threshold = float(mlp_train_cfg["threshold"])
    e1_ratio = float(cfg["selection"]["e1_keep_ratio"])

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
            ds_contexts[ds] = _load_final_dataset_context(
                ds,
                cfg,
                freeze_manifest=manifest,
                verified_split_manifest=verified_splits.get(ds),
                repo_root=repo_root,
            )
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

        cell_key = compute_scientific_cell_key(
            experiment=exp,
            dataset=ds,
            dataset_snapshot_id=manifest["dataset_snapshots"][ds],
            condition=cond,
            model=model_id,
            repeat_seed=rep_seed,
            split_id=tx_bundle.split_id,
            config_id=config_id,
        )
        exec_key = compute_execution_key(
            identity_key=cell_key,
            phase="final",
            git_commit=str(env_meta["git_commit"]),
            environment_id=str(env_meta["environment_id"]),
            device=device,
            cpu_threads=cpu_threads,
        )

        if resume:
            done_csv = find_completed_execution(raw_dir, exec_key, required_phase="final")
            if done_csv is not None:
                results.append({"run_id": done_csv.stem, "status": "skipped_resume", "execution_key": exec_key})
                continue

        stem_prefix = f"{ds}_{exp}_{model_id}_{cond}_seed{rep_seed}__{exec_key}"
        attempt = next_attempt_id(raw_dir, stem_prefix)
        run_id = f"{stem_prefix}__a{attempt:02d}"
        csv_path = raw_dir / f"{run_id}.csv"
        sidecar_path = raw_dir / f"{run_id}.meta.json"
        error_path = raw_dir / f"{run_id}.error.txt"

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

        model_seed = derive_model_seed(ds, rep_seed, model_id, scheme_version=scheme)
        selector_seed: int | None = None
        selector_time = 0.0
        selected_features_path: str | None = None
        selected_indices = tuple(range(noisy.X_train.shape[1]))

        selected_cfg = cfg["models"]["selected"][ds]
        xgb_cfg = dict(selected_cfg["xgboost"])
        mlp_arch_cfg = dict(selected_cfg["mlp"])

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
            "notes": f"final;cell={cell_key}",
        }

        try:
            if model_id == "rf_filter":
                selector_seed = derive_selector_seed(ds, rep_seed, exp, cond, "rf_filter", scheme_version=scheme)
                k = compute_k(exp, noisy.d0, e1_ratio)
                sel_res = select_rf_features(noisy.X_train, noisy.y_train, k=k, rf_config=rf_cfg, seed=selector_seed)
                selector_time = sel_res.selector_time
                selected_indices = sel_res.selected_indices
                X_tr_m = apply_selected_features(noisy.X_train, selected_indices)
                X_va_m = apply_selected_features(noisy.X_val, selected_indices)
                X_te_m = apply_selected_features(X_test_noisy, selected_indices)
                diag = compute_selection_diagnostics(selected_indices, d0=noisy.d0, dn=noisy.dn)
                sel_json = sel_dir / f"{run_id}.json"
                write_selected_features_atomic(sel_json, {
                    "run_id": run_id,
                    "experiment": exp,
                    "dataset": ds,
                    "condition": cond,
                    "selector": "rf_filter",
                    "selector_seed": selector_seed,
                    "d0": noisy.d0,
                    "dn": noisy.dn,
                    "k": k,
                    "selected_indices": list(selected_indices),
                    "rf_ranking_indices": list(sel_res.rf_ranking_indices or ()),
                    "rf_importances": list(sel_res.rf_importances or ()),
                    "selector_time": selector_time,
                    "diagnostics": diag,
                })
                selected_features_path = str(sel_json)
            elif model_id == "random_selection":
                selector_seed = derive_selector_seed(ds, rep_seed, exp, cond, "random_selection", scheme_version=scheme)
                k = compute_k(exp, noisy.d0, e1_ratio)
                sel_res = select_random_features(noisy.X_train.shape[1], k=k, seed=selector_seed)
                selector_time = sel_res.selector_time
                selected_indices = sel_res.selected_indices
                X_tr_m = apply_selected_features(noisy.X_train, selected_indices)
                X_va_m = apply_selected_features(noisy.X_val, selected_indices)
                X_te_m = apply_selected_features(X_test_noisy, selected_indices)
                diag = compute_selection_diagnostics(selected_indices, d0=noisy.d0, dn=noisy.dn)
                sel_json = sel_dir / f"{run_id}.json"
                write_selected_features_atomic(sel_json, {
                    "run_id": run_id,
                    "experiment": exp,
                    "dataset": ds,
                    "condition": cond,
                    "selector": "random_selection",
                    "selector_seed": selector_seed,
                    "d0": noisy.d0,
                    "dn": noisy.dn,
                    "k": k,
                    "selected_indices": list(selected_indices),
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
                "phase": "final",
                "status": "success",
                "scientific_cell_key": cell_key,
                "execution_key": exec_key,
                "attempt_id": attempt,
                "dataset_snapshot_id": manifest["dataset_snapshots"][ds],
                "actual_noise_ratio": compute_actual_noise_ratio(noisy.d0, noisy.dn),
                "seed_stream_manifest": {"noise": n_seeds, "model_seed": model_seed, "selector_seed": selector_seed},
                "noise_fingerprint": {"train": noisy.noise_fingerprint_train, "val": noisy.noise_fingerprint_val, "test": fp_test},
                "val_roc_auc": fit_res.val_roc_auc,
                "val_loss": fit_res.val_loss,
                "diagnostics": diag,
                "selected_features_path": selected_features_path,
                "cpu_threads": cpu_threads,
                "freeze_manifest_config_sha256": manifest["config_sha256"],
            }
            write_run_record_atomic(csv_path, sidecar_path, row, sidecar_meta, phase="final")
            results.append(row)
        except Exception:
            tb = traceback.format_exc()
            sidecar_meta = {
                "phase": "final",
                "status": "failed",
                "scientific_cell_key": cell_key,
                "execution_key": exec_key,
                "attempt_id": attempt,
                "dataset_snapshot_id": manifest["dataset_snapshots"][ds],
                "selected_features_path": selected_features_path,
            }
            write_failed_run_atomic(csv_path, sidecar_path, error_path, base_row, sidecar_meta, tb, phase="final")
            results.append({**base_row, "status": "failed"})

    return results
