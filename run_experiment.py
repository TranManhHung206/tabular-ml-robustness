"""CLI entrypoint for experiment preflight, Day-1 validation-only pilot (M4), and future M5+ modes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from src.config import (
    collect_environment_metadata,
    compute_config_sha256,
    derive_model_seed,
    derive_noise_seeds,
    derive_selector_seed,
    load_config,
)
from src.data import load_training_bundle_for_dataset, run_preflight
from src.feature_selection import (
    apply_selected_features,
    compute_k,
    select_random_features,
    select_rf_features,
)
from src.metrics import compute_selection_diagnostics
from src.noise import generate_split_noise_pool, inject_training_bundle_noise
from src.models import train_mlp, train_xgboost
from src.preprocessing import preprocess_training_bundle
from src.storage import (
    write_environment_manifest,
    write_pilot_summary_csv,
    write_run_record_atomic,
    write_selected_features_atomic,
)


def _lookup_candidate(candidates: list[dict[str, Any]], candidate_id: str) -> dict[str, Any]:
    for cand in candidates:
        if cand.get("candidate_id") == candidate_id:
            return dict(cand)
    raise KeyError(f"Candidate ID {candidate_id!r} not found in config.")


def run_pilot(
    dataset_name: str,
    repeat_seed: int,
    device: str,
    cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """Run Day-1 vertical slice pilot (E2, N0 & N100, 1 seed, validation-only: 6 fits + 1 RF fit)."""
    bundle, provenance = load_training_bundle_for_dataset(dataset_name, cfg)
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
            sel_res = select_rf_features(noisy.X_train, noisy.y_train, k=k, rf_config=rf_cfg, seed=selector_seed)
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


def build_parser() -> argparse.ArgumentParser:
    """Create the safe CLI parser with mutually exclusive execution modes."""
    parser = argparse.ArgumentParser(
        description="Controlled evaluation of RF-based feature selection for MLP robustness."
    )
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument("--preflight", action="store_true", help="Fetch & inspect dataset schema/duplicates only.")
    mode_group.add_argument("--pilot", action="store_true", help="Run validation-only Day-1 vertical slice pilot (M4).")
    mode_group.add_argument("--tune", action="store_true", help="Run clean validation-only hyperparameter tuning (M5).")
    mode_group.add_argument("--final", action="store_true", help="Run authorized final evaluation after freeze (M5+).")
    mode_group.add_argument("--dry-run", action="store_true", help="Print expected matrix and fit counts without running (M5).")

    parser.add_argument("--config", default="configs/experiment.yaml", help="Path to YAML config (relative to repo root).")
    parser.add_argument("--dataset", default=None, help="Target dataset name (e.g., pol, MiniBooNE, jannis).")
    parser.add_argument("--seed", type=int, default=None, help="Repeat seed (e.g., 42, 21, 84).")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"), help="Compute device.")
    parser.add_argument("--tier", default="tier3", choices=("tier1", "tier2", "tier3"), help="Target evaluation tier.")
    parser.add_argument("--freeze-manifest", default=None, help="Path to post-commit freeze manifest JSON (required for --final).")
    parser.add_argument("--all", action="store_true", help="Run all datasets/seeds approved in freeze manifest.")
    parser.add_argument("--resume", action="store_true", help="Skip already completed valid runs.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch CLI commands with fail-closed guards for final evaluation."""
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = load_config(Path(args.config))

    if args.final:
        print(
            "ERROR: --final is blocked in M0-M4. A committed frozen config, approved DECISIONS.md, "
            "and post-commit freeze manifest (M5+) plus explicit human authorization are required.",
            file=sys.stderr,
        )
        return 2

    if args.preflight:
        if not args.dataset:
            parser.error("--preflight requires --dataset <name>.")
        run_preflight(args.dataset, cfg)
        return 0

    if args.pilot:
        if not args.dataset or args.seed is None:
            parser.error("--pilot requires --dataset <name> and --seed <int>.")
        run_pilot(args.dataset, int(args.seed), str(args.device), cfg)
        return 0

    if args.tune or args.dry_run:
        print(
            "ERROR: --tune and --dry-run (M5) are not yet implemented in the M0-M4 scope.",
            file=sys.stderr,
        )
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
