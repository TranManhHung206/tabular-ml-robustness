"""Final result validator, alias expansion (P5), paired aggregation (P7), duplicate guard (A4), and figures (I5)."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.metrics import aggregate_mean_sd, compute_paired_deltas, compute_robustness_drops
from src.runner import enumerate_expected_aliases, enumerate_unique_cells
from src.storage import CANONICAL_CSV_COLUMNS, write_csv_atomic

MODEL_ORDER: tuple[str, ...] = ("xgboost", "mlp", "rf_filter", "random_selection")
MODEL_LABELS: dict[str, str] = {
    "xgboost": "XGBoost",
    "mlp": "MLP",
    "rf_filter": "RF-Filter MLP",
    "random_selection": "Random-Selection MLP",
}
NOISE_ORDER: tuple[str, ...] = ("N0", "N25", "N50", "N100")
NOISE_PCT: dict[str, float] = {"N0": 0.0, "N25": 25.0, "N50": 50.0, "N100": 100.0}
NON_BLOCKING_ISSUE_TYPES: frozenset[str] = frozenset({"non_final_excluded", "failed_or_incomplete_excluded"})


def _to_float_or_none(val: Any) -> float | None:
    if val is None or val == "" or val == "NA":
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _to_int_or_none(val: Any) -> int | None:
    if val is None or val == "" or val == "NA":
        return None
    return int(float(val))


def _load_validated_final_records(
    raw_dir: Path,
    manifest: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Read raw_dir records matching freeze manifest; quarantine invalid/non-final records."""
    accepted: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []

    approved_ds = set(manifest.get("approved_datasets", []))
    approved_seeds = set(int(s) for s in manifest.get("approved_seeds", []))
    approved_envs = set(manifest.get("approved_environments", []))
    manifest_cfg_id = manifest.get("config_id")
    manifest_git = manifest.get("git_commit")

    if not raw_dir.exists():
        return accepted, issues

    for csv_path in sorted(raw_dir.glob("*.csv")):
        meta_path = csv_path.with_name(csv_path.stem + ".meta.json")
        if not meta_path.exists():
            issues.append({"issue_type": "missing_sidecar", "file": str(csv_path), "detail": "Missing .meta.json"})
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception as exc:
            issues.append({"issue_type": "corrupt_sidecar", "file": str(meta_path), "detail": str(exc)})
            continue

        if meta.get("phase") != "final":
            issues.append({"issue_type": "non_final_excluded", "file": str(csv_path), "detail": f"phase={meta.get('phase')!r}"})
            continue

        with csv_path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        if len(rows) != 1 or tuple(rows[0].keys()) != CANONICAL_CSV_COLUMNS:
            issues.append({"issue_type": "invalid_csv_schema", "file": str(csv_path), "detail": f"rows={len(rows)}"})
            continue
        rec = rows[0]

        if rec.get("status") != "success":
            issues.append({"issue_type": "failed_or_incomplete_excluded", "file": str(csv_path), "detail": f"status={rec.get('status')}"})
            continue

        ds = rec["dataset"]
        rep_seed = int(rec["repeat_seed"])
        env_id = rec["environment_id"]
        if ds not in approved_ds or rep_seed not in approved_seeds:
            issues.append({"issue_type": "out_of_manifest_scope", "file": str(csv_path), "detail": f"{ds}/seed{rep_seed}"})
            continue
        if approved_envs and env_id not in approved_envs:
            issues.append({"issue_type": "unapproved_environment", "file": str(csv_path), "detail": f"env={env_id}"})
            continue
        if rec["config_id"] != manifest_cfg_id:
            issues.append({"issue_type": "config_mismatch", "file": str(csv_path), "detail": f"{rec['config_id']}!={manifest_cfg_id}"})
            continue
        if manifest.get("split_ids", {}).get(ds) != rec["split_id"]:
            issues.append({"issue_type": "split_id_mismatch", "file": str(csv_path), "detail": f"{rec['split_id']}"})
            continue
        if meta.get("dataset_snapshot_id") != manifest.get("dataset_snapshots", {}).get(ds):
            issues.append({"issue_type": "snapshot_mismatch", "file": str(csv_path), "detail": f"{meta.get('dataset_snapshot_id')}"})
            continue
        if manifest_git and rec["git_commit"] != manifest_git:
            issues.append({"issue_type": "git_commit_mismatch", "file": str(csv_path), "detail": f"{rec['git_commit']}!={manifest_git}"})
            continue

        val_acc = _to_float_or_none(rec["val_accuracy"])
        val_f1 = _to_float_or_none(rec["val_macro_f1"])
        test_acc = _to_float_or_none(rec["test_accuracy"])
        test_f1 = _to_float_or_none(rec["test_macro_f1"])
        test_auc = _to_float_or_none(rec["test_roc_auc"])
        if None in (val_acc, val_f1, test_acc, test_f1):
            issues.append({"issue_type": "missing_required_metrics", "file": str(csv_path), "detail": "Non-finite val/test metrics"})
            continue

        d0 = int(rec["n_original_features"])
        dn = int(rec["n_noise_features"])
        k = int(rec["n_selected_features"])
        sel_orig = int(rec["selected_original_count"])
        sel_noise = int(rec["selected_noise_count"])
        retention = sel_orig / d0
        rejection: float | None = ((dn - sel_noise) / dn) if dn > 0 else None
        exp_rand_ret = k / (d0 + dn)
        exp_rand_rej: float | None = (1.0 - exp_rand_ret) if dn > 0 else None

        accepted.append({
            "run_id": rec["run_id"],
            "scientific_cell_key": meta.get("scientific_cell_key"),
            "execution_key": meta.get("execution_key"),
            "attempt_id": meta.get("attempt_id", 1),
            "experiment": rec["experiment"],
            "dataset": ds,
            "openml_id": int(rec["openml_id"]),
            "model": rec["model"],
            "condition": rec["condition"],
            "noise_ratio": float(rec["noise_ratio"]),
            "actual_noise_ratio": float(meta.get("actual_noise_ratio", dn / d0)),
            "n_original_features": d0,
            "n_noise_features": dn,
            "n_selected_features": k,
            "n_train": int(rec["n_train"]),
            "repeat_seed": rep_seed,
            "split_id": rec["split_id"],
            "config_id": rec["config_id"],
            "git_commit": rec["git_commit"],
            "environment_id": env_id,
            "device": rec["device"],
            "cpu_threads": meta.get("cpu_threads", "unknown"),
            "val_accuracy": val_acc,
            "val_macro_f1": val_f1,
            "test_accuracy": test_acc,
            "test_macro_f1": test_f1,
            "test_roc_auc": test_auc,
            "selector_time": float(rec["selector_time"]),
            "train_time": float(rec["train_time"]),
            "total_fit_time": float(rec["total_fit_time"]),
            "epochs_run": _to_int_or_none(rec["epochs_run"]),
            "best_epoch": _to_int_or_none(rec["best_epoch"]),
            "n_params": _to_int_or_none(rec["n_params"]),
            "selected_original_count": sel_orig,
            "selected_noise_count": sel_noise,
            "original_retention": retention,
            "noise_rejection": rejection,
            "expected_random_retention": exp_rand_ret,
            "expected_random_rejection": exp_rand_rej,
            "is_alias": False,
            "source_run_id": rec["run_id"],
            "status": "success",
            "file_path": str(csv_path),
        })
    return accepted, issues


def _deduplicate_scientific_cells(
    records: list[dict[str, Any]],
    manifest: dict[str, Any],
    issues: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Detect same-env & cross-env duplicate executions (A4); never count duplicates as independent observations."""
    env_priority = {env: idx for idx, env in enumerate(manifest.get("approved_environments", []))}
    grouped: dict[tuple[str, str, str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        key = (rec["experiment"], rec["dataset"], rec["condition"], rec["model"], int(rec["repeat_seed"]))
        grouped[key].append(rec)

    deduped: list[dict[str, Any]] = []
    for cell_tuple, group in sorted(grouped.items()):
        if len(group) == 1:
            deduped.append(group[0])
            continue
        envs = {r["environment_id"] for r in group}
        issue_type = "cross_environment_duplicate" if len(envs) > 1 else "same_environment_duplicate"
        issues.append({
            "issue_type": issue_type,
            "file": ";".join(r["run_id"] for r in group),
            "detail": f"cell={cell_tuple}, count={len(group)}, envs={sorted(envs)} (kept 1 primary; excluded duplicates from n)",
        })
        ordered = sorted(
            group,
            key=lambda r: (env_priority.get(r["environment_id"], 999), str(r["run_id"])),
        )
        deduped.append(ordered[0])
    return deduped


def analyze_final_results(
    freeze_manifest_path: Path,
    raw_dir: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Validate final records, expand aliases, compute paired stats, export CSVs and Figures 1-3."""
    manifest = json.loads(freeze_manifest_path.read_text(encoding="utf-8"))
    datasets = list(manifest["approved_datasets"])
    repeat_seeds = [int(s) for s in manifest["approved_seeds"]]
    n_expected_repeats = len(repeat_seeds)

    raw_valid, issues = _load_validated_final_records(raw_dir, manifest)
    unique_records = _deduplicate_scientific_cells(raw_valid, manifest, issues)

    by_cell: dict[tuple[str, str, str, str, int], dict[str, Any]] = {
        (r["experiment"], r["dataset"], r["condition"], r["model"], int(r["repeat_seed"])): r
        for r in unique_records
    }

    # Check missing expected unique cells.
    for exp_cell in enumerate_unique_cells(datasets, repeat_seeds):
        key = (exp_cell["experiment"], exp_cell["dataset"], exp_cell["condition"], exp_cell["model"], int(exp_cell["repeat_seed"]))
        if key not in by_cell:
            issues.append({
                "issue_type": "missing_unique_cell",
                "file": "",
                "detail": f"{key}",
            })

    # Expand protocol aliases (P5, V6.2).
    logical_rows: list[dict[str, Any]] = list(unique_records)
    for alias_spec in enumerate_expected_aliases(datasets, repeat_seeds):
        src_key = (
            alias_spec["source_experiment"],
            alias_spec["dataset"],
            alias_spec["source_condition"],
            alias_spec["source_model"],
            int(alias_spec["repeat_seed"]),
        )
        src = by_cell.get(src_key)
        if src is None:
            issues.append({
                "issue_type": "missing_alias_source",
                "file": "",
                "detail": f"target=({alias_spec['experiment']},{alias_spec['dataset']},{alias_spec['condition']},{alias_spec['model']},{alias_spec['repeat_seed']}) missing source={src_key}",
            })
            continue
        alias_row = dict(src)
        alias_row.update({
            "run_id": f"{alias_spec['dataset']}_{alias_spec['experiment']}_{alias_spec['model']}_{alias_spec['condition']}_seed{alias_spec['repeat_seed']}__alias",
            "experiment": alias_spec["experiment"],
            "condition": alias_spec["condition"],
            "model": alias_spec["model"],
            "selector_time": 0.0,
            "total_fit_time": float(src["train_time"]),
            "selected_original_count": int(src["n_original_features"]),
            "selected_noise_count": 0,
            "original_retention": 1.0,
            "noise_rejection": None,
            "expected_random_retention": 1.0,
            "expected_random_rejection": None,
            "is_alias": True,
            "source_run_id": src["run_id"],
        })
        logical_rows.append(alias_row)

    logical_by_cell: dict[tuple[str, str, str, str, int], dict[str, Any]] = {
        (r["experiment"], r["dataset"], r["condition"], r["model"], int(r["repeat_seed"])): r
        for r in logical_rows
    }

    # Build E1 summary.
    summary_e1: list[dict[str, Any]] = []
    for ds in datasets:
        for model in MODEL_ORDER:
            matched = [
                logical_by_cell[("E1", ds, "N0", model, s)]
                for s in repeat_seeds
                if ("E1", ds, "N0", model, s) in logical_by_cell
            ]
            acc_agg = aggregate_mean_sd([r["test_accuracy"] for r in matched])
            f1_agg = aggregate_mean_sd([r["test_macro_f1"] for r in matched])
            auc_agg = aggregate_mean_sd([r["test_roc_auc"] for r in matched])
            summary_e1.append({
                "dataset": ds,
                "model": model,
                "n_valid": acc_agg["n"],
                "n_expected": n_expected_repeats,
                "test_accuracy_mean": acc_agg["mean"],
                "test_accuracy_sd": acc_agg["sd"],
                "test_macro_f1_mean": f1_agg["mean"],
                "test_macro_f1_sd": f1_agg["sd"],
                "test_roc_auc_mean": auc_agg["mean"],
                "test_roc_auc_sd": auc_agg["sd"],
            })

    # Build E2 summary (with E2/N0-matched drops) and paired Delta_RF / Delta_Ranking.
    summary_e2: list[dict[str, Any]] = []
    paired_rows: list[dict[str, Any]] = []

    for ds in datasets:
        for cond in NOISE_ORDER:
            for model in MODEL_ORDER:
                matched_accs: list[float] = []
                matched_f1s: list[float] = []
                abs_drops: list[float] = []
                rel_drops: list[float | None] = []
                for s in repeat_seeds:
                    cur = logical_by_cell.get(("E2", ds, cond, model, s))
                    if cur is None:
                        continue
                    matched_accs.append(float(cur["test_accuracy"]))
                    matched_f1s.append(float(cur["test_macro_f1"]))
                    if cond != "N0":
                        # Strictly match E2/N0 of the SAME model (alias for M3/M4), NEVER E1!
                        base = logical_by_cell.get(("E2", ds, "N0", model, s))
                        if base is not None and base["config_id"] == cur["config_id"] and base["split_id"] == cur["split_id"]:
                            ad, rd = compute_robustness_drops(base["test_accuracy"], cur["test_accuracy"])
                            abs_drops.append(ad)
                            rel_drops.append(rd)
                acc_agg = aggregate_mean_sd(matched_accs)
                f1_agg = aggregate_mean_sd(matched_f1s)
                ad_agg = (
                    aggregate_mean_sd(abs_drops)
                    if cond != "N0"
                    else {
                        "mean": 0.0 if acc_agg["n"] >= 1 else None,
                        "sd": 0.0 if acc_agg["n"] >= 2 else None,
                        "n": acc_agg["n"],
                    }
                )
                rd_agg = (
                    aggregate_mean_sd(rel_drops)
                    if cond != "N0"
                    else {
                        "mean": 0.0 if acc_agg["n"] >= 1 else None,
                        "sd": 0.0 if acc_agg["n"] >= 2 else None,
                        "n": acc_agg["n"],
                    }
                )
                summary_e2.append({
                    "dataset": ds,
                    "condition": cond,
                    "noise_ratio": NOISE_PCT[cond],
                    "model": model,
                    "n_valid": acc_agg["n"],
                    "n_expected": n_expected_repeats,
                    "test_accuracy_mean": acc_agg["mean"],
                    "test_accuracy_sd": acc_agg["sd"],
                    "test_macro_f1_mean": f1_agg["mean"],
                    "test_macro_f1_sd": f1_agg["sd"],
                    "abs_drop_pp_mean": ad_agg["mean"],
                    "abs_drop_pp_sd": ad_agg["sd"],
                    "rel_drop_pct_mean": rd_agg["mean"],
                    "rel_drop_pct_sd": rd_agg["sd"],
                })

            # Paired Delta_RF & Delta_Ranking for E2 condition (and E1/N0 below).
            d_rf_list: list[float] = []
            d_rank_list: list[float] = []
            for s in repeat_seeds:
                r_mlp = logical_by_cell.get(("E2", ds, cond, "mlp", s))
                r_rf = logical_by_cell.get(("E2", ds, cond, "rf_filter", s))
                r_rnd = logical_by_cell.get(("E2", ds, cond, "random_selection", s))
                if r_mlp and r_rf and r_rnd:
                    d_rf, d_rank = compute_paired_deltas(r_rf["test_accuracy"], r_mlp["test_accuracy"], r_rnd["test_accuracy"])
                    d_rf_list.append(d_rf)
                    d_rank_list.append(d_rank)
            drf_agg = aggregate_mean_sd(d_rf_list)
            drk_agg = aggregate_mean_sd(d_rank_list)
            paired_rows.append({
                "experiment": "E2",
                "dataset": ds,
                "condition": cond,
                "n_matched": drf_agg["n"],
                "n_expected": n_expected_repeats,
                "delta_rf_pp_mean": drf_agg["mean"],
                "delta_rf_pp_sd": drf_agg["sd"],
                "delta_ranking_pp_mean": drk_agg["mean"],
                "delta_ranking_pp_sd": drk_agg["sd"],
            })

        # Also paired comparisons for E1 clean pruning (kept separate from E2).
        e1_rf_list, e1_rk_list = [], []
        for s in repeat_seeds:
            r_mlp = logical_by_cell.get(("E1", ds, "N0", "mlp", s))
            r_rf = logical_by_cell.get(("E1", ds, "N0", "rf_filter", s))
            r_rnd = logical_by_cell.get(("E1", ds, "N0", "random_selection", s))
            if r_mlp and r_rf and r_rnd:
                d_rf, d_rank = compute_paired_deltas(r_rf["test_accuracy"], r_mlp["test_accuracy"], r_rnd["test_accuracy"])
                e1_rf_list.append(d_rf)
                e1_rk_list.append(d_rank)
        e1_drf = aggregate_mean_sd(e1_rf_list)
        e1_drk = aggregate_mean_sd(e1_rk_list)
        paired_rows.append({
            "experiment": "E1",
            "dataset": ds,
            "condition": "N0",
            "n_matched": e1_drf["n"],
            "n_expected": n_expected_repeats,
            "delta_rf_pp_mean": e1_drf["mean"],
            "delta_rf_pp_sd": e1_drf["sd"],
            "delta_ranking_pp_mean": e1_drk["mean"],
            "delta_ranking_pp_sd": e1_drk["sd"],
        })

    # Selector diagnostics and environment-grouped runtime (aliases excluded from compute totals!).
    diag_runtime_rows: list[dict[str, Any]] = []
    rt_groups: dict[tuple[str, str, str, str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in unique_records:
        key = (
            rec["experiment"],
            rec["dataset"],
            rec["condition"],
            rec["model"],
            rec["environment_id"],
            rec["device"],
            str(rec["cpu_threads"]),
        )
        rt_groups[key].append(rec)

    for (exp, ds, cond, model, env_id, dev, threads), grp in sorted(rt_groups.items()):
        ret_agg = aggregate_mean_sd([r["original_retention"] for r in grp])
        rej_agg = aggregate_mean_sd([r["noise_rejection"] for r in grp])
        sel_t_agg = aggregate_mean_sd([r["selector_time"] for r in grp])
        trn_t_agg = aggregate_mean_sd([r["train_time"] for r in grp])
        tot_t_agg = aggregate_mean_sd([r["total_fit_time"] for r in grp])
        diag_runtime_rows.append({
            "experiment": exp,
            "dataset": ds,
            "condition": cond,
            "model": model,
            "environment_id": env_id,
            "device": dev,
            "cpu_threads": threads,
            "n_unique_fits": len(grp),
            "retention_mean": ret_agg["mean"],
            "retention_sd": ret_agg["sd"],
            "rejection_mean": rej_agg["mean"],
            "rejection_sd": rej_agg["sd"],
            "expected_random_retention": grp[0]["expected_random_retention"],
            "expected_random_rejection": grp[0]["expected_random_rejection"],
            "selector_time_mean": sel_t_agg["mean"],
            "selector_time_sd": sel_t_agg["sd"],
            "train_time_mean": trn_t_agg["mean"],
            "train_time_sd": trn_t_agg["sd"],
            "total_fit_time_mean": tot_t_agg["mean"],
            "total_fit_time_sd": tot_t_agg["sd"],
        })

    summary_dir = out_dir / "summary"
    figures_dir = out_dir / "figures"

    logical_cols = [
        "run_id", "is_alias", "source_run_id", "experiment", "dataset", "openml_id",
        "model", "condition", "noise_ratio", "actual_noise_ratio",
        "n_original_features", "n_noise_features", "n_selected_features", "n_train",
        "repeat_seed", "split_id", "config_id", "git_commit", "environment_id", "device",
        "val_accuracy", "val_macro_f1", "test_accuracy", "test_macro_f1", "test_roc_auc",
        "selector_time", "train_time", "total_fit_time", "epochs_run", "best_epoch", "n_params",
        "selected_original_count", "selected_noise_count", "original_retention",
        "noise_rejection", "expected_random_retention", "expected_random_rejection",
    ]
    write_csv_atomic(summary_dir / "logical_results.csv", logical_cols, logical_rows)
    write_csv_atomic(
        summary_dir / "summary_e1.csv",
        ["dataset", "model", "n_valid", "n_expected", "test_accuracy_mean", "test_accuracy_sd", "test_macro_f1_mean", "test_macro_f1_sd", "test_roc_auc_mean", "test_roc_auc_sd"],
        summary_e1,
    )
    write_csv_atomic(
        summary_dir / "summary_e2.csv",
        ["dataset", "condition", "noise_ratio", "model", "n_valid", "n_expected", "test_accuracy_mean", "test_accuracy_sd", "test_macro_f1_mean", "test_macro_f1_sd", "abs_drop_pp_mean", "abs_drop_pp_sd", "rel_drop_pct_mean", "rel_drop_pct_sd"],
        summary_e2,
    )
    write_csv_atomic(
        summary_dir / "paired_comparisons.csv",
        ["experiment", "dataset", "condition", "n_matched", "n_expected", "delta_rf_pp_mean", "delta_rf_pp_sd", "delta_ranking_pp_mean", "delta_ranking_pp_sd"],
        paired_rows,
    )
    write_csv_atomic(
        summary_dir / "diagnostics_and_runtime.csv",
        ["experiment", "dataset", "condition", "model", "environment_id", "device", "cpu_threads", "n_unique_fits", "retention_mean", "retention_sd", "rejection_mean", "rejection_sd", "expected_random_retention", "expected_random_rejection", "selector_time_mean", "selector_time_sd", "train_time_mean", "train_time_sd", "total_fit_time_mean", "total_fit_time_sd"],
        diag_runtime_rows,
    )
    write_csv_atomic(
        summary_dir / "missing_and_conflicts_report.csv",
        ["issue_type", "file", "detail"],
        issues,
    )

    expected_unique_cells = enumerate_unique_cells(datasets, repeat_seeds)
    expected_alias_specs = enumerate_expected_aliases(datasets, repeat_seeds)
    n_expected_unique = len(expected_unique_cells)
    n_expected_aliases = len(expected_alias_specs)
    n_expected_logical = n_expected_unique + n_expected_aliases
    blocking_issues = [iss for iss in issues if iss.get("issue_type") not in NON_BLOCKING_ISSUE_TYPES]
    e1_complete = bool(summary_e1) and all(
        int(r["n_valid"]) == int(r["n_expected"]) and r["test_accuracy_mean"] is not None
        for r in summary_e1
    )
    e2_complete = bool(summary_e2) and all(
        int(r["n_valid"]) == int(r["n_expected"]) and r["test_accuracy_mean"] is not None
        for r in summary_e2
    )
    is_complete = (
        n_expected_unique > 0
        and len(unique_records) == n_expected_unique
        and len(logical_rows) == n_expected_logical
        and len(blocking_issues) == 0
        and e1_complete
        and e2_complete
    )
    audit_status = "FULL_MATRIX_PASS" if is_complete else "INCOMPLETE_OR_CONFLICTED_MATRIX"

    _plot_figure1_e1(
        summary_e1,
        datasets,
        figures_dir / "fig1_e1_clean_comparison.png",
        n_expected_repeats,
        is_complete=is_complete,
    )
    _plot_figure2_e2(
        summary_e2,
        datasets,
        figures_dir / "fig2_e2_noise_robustness.png",
        n_expected_repeats,
        is_complete=is_complete,
    )
    _plot_figure3_diagnostics(
        diag_runtime_rows,
        datasets,
        figures_dir / "fig3_selector_diagnostics.png",
        n_expected=n_expected_repeats,
        is_complete=is_complete,
    )

    total_compute_s = sum(float(r["total_fit_time"]) for r in logical_rows if not r["is_alias"])
    return {
        "audit_status": audit_status,
        "is_complete": is_complete,
        "n_unique_records": len(unique_records),
        "n_expected_unique": n_expected_unique,
        "n_logical_rows": len(logical_rows),
        "n_expected_logical": n_expected_logical,
        "n_alias_rows": sum(1 for r in logical_rows if r["is_alias"]),
        "n_expected_aliases": n_expected_aliases,
        "n_issues": len(issues),
        "n_blocking_issues": len(blocking_issues),
        "n_non_blocking_issues": len(issues) - len(blocking_issues),
        "total_compute_seconds_excl_aliases": total_compute_s,
        "summary_dir": str(summary_dir),
        "figures_dir": str(figures_dir),
    }


def _plot_figure1_e1(
    summary_e1: list[dict[str, Any]],
    datasets: list[str],
    out_path: Path,
    n_expected: int,
    is_complete: bool = True,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(max(6.5, 2.8 * len(datasets)), 4.6))
    x = np.arange(len(datasets))
    width = 0.19
    lookup = {(r["dataset"], r["model"]): r for r in summary_e1}

    for idx, model in enumerate(MODEL_ORDER):
        color = f"C{idx}"
        offset = (idx - 1.5) * width
        labeled = False
        for d_idx, ds in enumerate(datasets):
            row = lookup[(ds, model)]
            mean_val = row["test_accuracy_mean"]
            sd_val = row["test_accuracy_sd"]
            n_valid = int(row["n_valid"])
            n_exp = int(row["n_expected"])
            xpos = float(x[d_idx] + offset)

            if mean_val is None:
                ax.text(
                    xpos,
                    0.03,
                    f"NA\n(0/{n_exp})",
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                    color="#b00020",
                    fontweight="bold",
                )
                continue

            mean_f = float(mean_val)
            ax.bar(
                xpos,
                mean_f,
                width,
                color=color,
                label=MODEL_LABELS[model] if not labeled else None,
            )
            labeled = True
            if sd_val is not None:
                sd_f = float(sd_val)
                ax.errorbar([xpos], [mean_f], yerr=[sd_f], fmt="none", ecolor="black", capsize=3)
                if n_valid < n_exp:
                    ax.text(
                        xpos,
                        min(1.01, mean_f + sd_f + 0.02),
                        f"{n_valid}/{n_exp}",
                        ha="center",
                        va="bottom",
                        fontsize=6.5,
                        color="#8a5a00",
                    )
            else:
                ax.text(
                    xpos,
                    min(0.98, mean_f + 0.02),
                    f"{n_valid}/{n_exp}\nSD=NA",
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                    color="#8a5a00",
                )

        if not labeled:
            ax.bar([], [], width, color=color, label=MODEL_LABELS[model])

    ax.set_xticks(x)
    ax.set_xticklabels(datasets)
    ax.set_ylabel("Test Accuracy (0-1)")
    ax.set_ylim(0.0, 1.08)
    base_title = f"E1 Clean Feature Selection (k=ceil(0.7*d0) for RF/Random, max n={n_expected} repeats)"
    if is_complete:
        ax.set_title(base_title)
    else:
        ax.set_title(f"INCOMPLETE MATRIX — DIAGNOSTIC ONLY | {base_title}", color="#b00020", fontsize=9.5)
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_figure2_e2(
    summary_e2: list[dict[str, Any]],
    datasets: list[str],
    out_path: Path,
    n_expected: int,
    is_complete: bool = True,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(datasets), figsize=(max(8.2, 4.5 * len(datasets)), 4.3), sharey=True)
    if len(datasets) == 1:
        axes = [axes]
    lookup = {(r["dataset"], r["condition"], r["model"]): r for r in summary_e2}
    xs = [NOISE_PCT[c] for c in NOISE_ORDER]

    for ax, ds in zip(axes, datasets):
        missing_conds: list[str] = []
        partial_notes: list[str] = []
        for m_idx, model in enumerate(MODEL_ORDER):
            color = f"C{m_idx}"
            rows = [lookup[(ds, c, model)] for c in NOISE_ORDER]
            ys_plot = [float(r["test_accuracy_mean"]) if r["test_accuracy_mean"] is not None else np.nan for r in rows]
            if any(r["test_accuracy_mean"] is not None for r in rows):
                ax.plot(xs, ys_plot, marker="o", color=color, label=MODEL_LABELS[model])
            else:
                ax.plot([], [], marker="o", color=color, label=MODEL_LABELS[model])

            err_pts = [
                (xv, float(r["test_accuracy_mean"]), float(r["test_accuracy_sd"]))
                for xv, r in zip(xs, rows)
                if r["test_accuracy_mean"] is not None and r["test_accuracy_sd"] is not None
            ]
            if err_pts:
                ex, ey, ee = zip(*err_pts)
                ax.errorbar(ex, ey, yerr=ee, fmt="none", ecolor=color, capsize=3)

            for xv, c, r in zip(xs, NOISE_ORDER, rows):
                n_val = int(r["n_valid"])
                n_exp = int(r["n_expected"])
                if r["test_accuracy_mean"] is None:
                    missing_conds.append(f"{c}:{model}(0/{n_exp})")
                elif r["test_accuracy_sd"] is None or n_val < n_exp:
                    note = f"{n_val}/{n_exp}" if r["test_accuracy_sd"] is not None else f"{n_val}/{n_exp},SD=NA"
                    partial_notes.append(f"{c}:{model}({note})")
                    ax.annotate(
                        note,
                        (xv, float(r["test_accuracy_mean"])),
                        textcoords="offset points",
                        xytext=(0, 5),
                        ha="center",
                        fontsize=6,
                        color="#8a5a00",
                    )

        ds_title = f"{ds} (E2, k=d0, n<={n_expected})"
        if missing_conds or partial_notes:
            ds_title += " [INCOMPLETE]"
            if missing_conds:
                ax.text(
                    0.02,
                    0.03,
                    f"NA: {len(missing_conds)} cell(s) missing",
                    transform=ax.transAxes,
                    fontsize=7,
                    color="#b00020",
                    fontweight="bold",
                )
        ax.set_title(ds_title)
        ax.set_xlabel("Nominal Noise Added (% of d0)")
        ax.set_xticks(xs)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("Test Accuracy (0-1)")
    axes[-1].legend(loc="lower left", fontsize=8)
    base_sup = "E2 Noise Robustness Curves (mean ± sample SD; N0 MLP/RF/Random share identity baseline)"
    if is_complete:
        fig.suptitle(base_sup, fontsize=10)
    else:
        fig.suptitle(f"INCOMPLETE MATRIX — DIAGNOSTIC ONLY | {base_sup}", color="#b00020", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_figure3_diagnostics(
    diag_rows: list[dict[str, Any]],
    datasets: list[str],
    out_path: Path,
    n_expected: int | None = None,
    is_complete: bool = True,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(datasets), figsize=(max(8.2, 4.5 * len(datasets)), 4.3), sharey=True)
    if len(datasets) == 1:
        axes = [axes]

    noisy_conds = ("N25", "N50", "N100")
    xs = [NOISE_PCT[c] for c in noisy_conds]
    for ax, ds in zip(axes, datasets):
        missing_diag = 0
        for m_idx, (model, label, marker) in enumerate((("rf_filter", "RF Retention", "o"), ("random_selection", "Random Retention", "s"))):
            color = f"C{m_idx}"
            pts = [
                next((r for r in diag_rows if r["experiment"] == "E2" and r["dataset"] == ds and r["condition"] == c and r["model"] == model), None)
                for c in noisy_conds
            ]
            ys_plot = [
                float(p["retention_mean"]) if (p is not None and p["retention_mean"] is not None) else np.nan
                for p in pts
            ]
            if any(not math.isnan(v) for v in ys_plot):
                ax.plot(xs, ys_plot, marker=marker, color=color, label=label)
            else:
                ax.plot([], [], marker=marker, color=color, label=label)

            err_pts = [
                (xv, float(p["retention_mean"]), float(p["retention_sd"]))
                for xv, p in zip(xs, pts)
                if p is not None and p["retention_mean"] is not None and p["retention_sd"] is not None
            ]
            if err_pts:
                ex, ey, ee = zip(*err_pts)
                ax.errorbar(ex, ey, yerr=ee, fmt="none", ecolor=color, capsize=3)

            for xv, p in zip(xs, pts):
                if p is None or p["retention_mean"] is None:
                    missing_diag += 1
                elif p["retention_sd"] is None or (n_expected is not None and int(p["n_unique_fits"]) < n_expected):
                    note = f"{p['n_unique_fits']}/{n_expected}" if n_expected is not None else f"n={p['n_unique_fits']}"
                    if p["retention_sd"] is None:
                        note += ",SD=NA"
                    ax.annotate(
                        note,
                        (xv, float(p["retention_mean"])),
                        textcoords="offset points",
                        xytext=(0, 5),
                        ha="center",
                        fontsize=6,
                        color="#8a5a00",
                    )
        exp_pts = [
            next((r for r in diag_rows if r["experiment"] == "E2" and r["dataset"] == ds and r["condition"] == c and r["model"] == "random_selection"), None)
            for c in noisy_conds
        ]
        if all(p is not None for p in exp_pts):
            ax.plot(xs, [p["expected_random_retention"] for p in exp_pts], linestyle="--", color="gray", label="Expected Random")
        ds_title = f"{ds} (E2, k=d0)"
        if missing_diag > 0:
            ds_title += " [INCOMPLETE]"
            ax.text(0.02, 0.03, f"NA: {missing_diag} point(s) missing", transform=ax.transAxes, fontsize=7, color="#b00020", fontweight="bold")
        ax.set_title(ds_title)
        ax.set_xlabel("Nominal Noise Added (% of d0)")
        ax.set_xticks(xs)
        ax.set_ylim(0.0, 1.05)
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("Original Retention Rate (0-1)")
    handles, _ = axes[-1].get_legend_handles_labels()
    if handles:
        axes[-1].legend(loc="lower left", fontsize=8)
    base_sup = "E2 Selector Diagnostics (Original Feature Retention vs Expected Random)"
    if is_complete:
        fig.suptitle(base_sup, fontsize=10)
    else:
        fig.suptitle(f"INCOMPLETE MATRIX — DIAGNOSTIC ONLY | {base_sup}", color="#b00020", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def generate_pilot_validation_figure(pilot_summary_csv: Path, out_dir: Path) -> Path:
    """Create an isolated VALIDATION-ONLY pilot chart (never mixed into final figures)."""
    with pilot_summary_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    out_path = fig_dir / f"{pilot_summary_csv.stem}_validation_only.png"

    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    xs = [0.0, 100.0]
    for model in MODEL_ORDER:
        ys = []
        for cond in ("N0", "N100"):
            rec = next((r for r in rows if r["model"] == model and r["condition"] == cond), None)
            ys.append(float(rec["val_accuracy"]) if rec else np.nan)
        ax.plot(xs, ys, marker="o", label=MODEL_LABELS[model])
    ax.set_xticks(xs)
    ax.set_xticklabels(["N0 (0%)", "N100 (100%)"])
    ax.set_ylabel("Validation Accuracy (0-1)")
    ax.set_title("VALIDATION-ONLY — Pilot (pol, E2, seed=42, NOT FINAL EVIDENCE)")
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Analyze validated final results or generate isolated pilot chart.")
    parser.add_argument("--freeze-manifest", default=None, help="Path to freeze_manifest.json for final analysis.")
    parser.add_argument("--raw-dir", default="results/raw", help="Directory containing final raw CSV and sidecar JSONs.")
    parser.add_argument("--out-dir", default="results", help="Output root for summary/ and figures/.")
    parser.add_argument("--pilot-summary", default=None, help="Optional isolated VALIDATION-ONLY pilot summary CSV.")
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="Return exit code 0 even when final matrix is incomplete or conflicted (diagnostic partial workflows).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.pilot_summary:
        out_fig = generate_pilot_validation_figure(Path(args.pilot_summary), Path(args.out_dir))
        print(json.dumps({"pilot_validation_figure": str(out_fig)}, indent=2))
        return 0
    if not args.freeze_manifest:
        parser.error("Final analysis requires --freeze-manifest <path> (or use --pilot-summary for isolated pilot plot).")
    summary = analyze_final_results(Path(args.freeze_manifest), Path(args.raw_dir), Path(args.out_dir))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if (summary["is_complete"] or args.allow_incomplete) else 1


if __name__ == "__main__":
    raise SystemExit(main())
