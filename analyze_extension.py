"""Isolated Block A final result auditor, alias expander, statistical summarizer, and figure exporter (X2b.1)."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze_results import MODEL_LABELS, MODEL_ORDER, NOISE_ORDER, NOISE_PCT
from src.ext_config import (
    collect_block_a_dependency_fingerprints,
    load_extension_config,
    resolve_safe_extension_path,
    validate_extension_freeze_manifest,
)
from src.metrics import aggregate_mean_sd, compute_paired_deltas, compute_robustness_drops
from src.runner import enumerate_expected_aliases, enumerate_unique_cells
from src.storage import CANONICAL_CSV_COLUMNS, write_csv_atomic


def _to_float_or_none(val: Any) -> float | None:
    if val is None or val == "" or val == "NA":
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _to_int_or_none(val: Any) -> int | None:
    if val is None or val == "" or val == "NA":
        return None
    return int(float(val))


def _load_validated_block_a_final_records(
    raw_dir: Path,
    manifest: dict[str, Any],
    repo_root: Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """Read Block A raw_dir records matching historical freeze manifest; exclude failed/invalid/non-final rows."""
    accepted: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []
    failed_excluded = 0

    scope = manifest.get("scope", {})
    approved_ds = set(scope.get("datasets", []))
    approved_seeds = set(int(s) for s in scope.get("repeat_seeds", []))
    approved_envs = set(manifest.get("approved_environments", []))
    deps = manifest.get("dependency_fingerprints", {})
    manifest_cfg_id = manifest.get("config_id")
    manifest_git = manifest.get("git_commit")
    expected_snapshots = deps.get("dataset_snapshots", {})
    expected_splits = deps.get("split_ids", {})

    if not raw_dir.exists():
        return accepted, issues, failed_excluded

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

        if meta.get("study_block") != "a":
            issues.append({"issue_type": "wrong_study_block", "file": str(csv_path), "detail": f"study_block={meta.get('study_block')!r}"})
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
            failed_excluded += 1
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
        if expected_splits.get(ds) != rec["split_id"]:
            issues.append({"issue_type": "split_id_mismatch", "file": str(csv_path), "detail": f"{rec['split_id']}"})
            continue
        if meta.get("dataset_snapshot_id") != expected_snapshots.get(ds):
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

        sel_path_str = meta.get("selected_features_path")
        if rec["model"] in ("rf_filter", "random_selection"):
            if not sel_path_str:
                issues.append({"issue_type": "missing_selected_features_path", "file": str(csv_path), "detail": "No selected_features_path"})
                continue
            sel_path = Path(sel_path_str)
            if not sel_path.is_absolute() and repo_root is not None:
                sel_path = repo_root / sel_path
            if not sel_path.exists():
                issues.append({"issue_type": "missing_selected_features_file", "file": str(csv_path), "detail": str(sel_path)})
                continue
            try:
                sel_payload = json.loads(sel_path.read_text(encoding="utf-8"))
                indices = sel_payload.get("selected_indices", [])
                if indices != sorted(indices) or len(set(indices)) != len(indices):
                    issues.append({"issue_type": "invalid_selected_indices", "file": str(sel_path), "detail": "Not strictly sorted unique indices"})
                    continue
            except Exception as exc:
                issues.append({"issue_type": "corrupt_selected_features_file", "file": str(sel_path), "detail": str(exc)})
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
            "study": "extended",
            "study_block": "a",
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
            "selected_features_path": sel_path_str,
            "is_alias": False,
            "source_run_id": rec["run_id"],
            "status": "success",
            "file_path": str(csv_path),
        })
    return accepted, issues, failed_excluded


def _deduplicate_block_a_cells(
    records: list[dict[str, Any]],
    manifest: dict[str, Any],
    issues: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Deduplicate same-env and cross-env scientific cells so duplicates never inflate n."""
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
            "detail": f"cell={cell_tuple}, count={len(group)}, envs={sorted(envs)} (kept 1 primary; excluded duplicates)",
        })
        ordered = sorted(
            group,
            key=lambda r: (env_priority.get(r["environment_id"], 999), str(r["run_id"])),
        )
        deduped.append(ordered[0])
    return deduped


def _plot_block_a_figures(
    summary_e1: list[dict[str, Any]],
    summary_e2: list[dict[str, Any]],
    diag_rows: list[dict[str, Any]],
    datasets: list[str],
    figures_dir: Path,
    n_expected: int,
) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Figure 1: E1 Clean Comparison
    fig1, ax1 = plt.subplots(figsize=(max(6.5, 2.8 * len(datasets)), 4.5))
    x1 = np.arange(len(datasets))
    width = 0.19
    l1 = {(r["dataset"], r["model"]): r for r in summary_e1}
    for idx, model in enumerate(MODEL_ORDER):
        means = [l1[(ds, model)]["test_accuracy_mean"] or 0.0 for ds in datasets]
        sds = [l1[(ds, model)]["test_accuracy_sd"] or 0.0 for ds in datasets]
        ax1.bar(x1 + (idx - 1.5) * width, means, width, yerr=sds, capsize=3, label=MODEL_LABELS[model])
    ax1.set_xticks(x1)
    ax1.set_xticklabels(datasets)
    ax1.set_ylabel("Test Accuracy (0-1)")
    ax1.set_ylim(0.0, 1.05)
    ax1.set_title(f"Block A E1 Clean Feature Selection (max n={n_expected} repeats)")
    ax1.legend(loc="lower right", fontsize=8)
    ax1.grid(axis="y", alpha=0.3)
    fig1.tight_layout()
    fig1.savefig(figures_dir / "fig1_extA_e1_clean_comparison.png", dpi=150)
    plt.close(fig1)

    # Figure 2: E2 Robustness Curves
    fig2, axes2 = plt.subplots(1, len(datasets), figsize=(4.5 * len(datasets), 4.2), sharey=True)
    if len(datasets) == 1:
        axes2 = [axes2]
    l2 = {(r["dataset"], r["condition"], r["model"]): r for r in summary_e2}
    xs2 = [NOISE_PCT[c] for c in NOISE_ORDER]
    for ax, ds in zip(axes2, datasets):
        for model in MODEL_ORDER:
            ys = [l2[(ds, c, model)]["test_accuracy_mean"] for c in NOISE_ORDER]
            es = [l2[(ds, c, model)]["test_accuracy_sd"] or 0.0 for c in NOISE_ORDER]
            pts = [(xv, yv, ev) for xv, yv, ev in zip(xs2, ys, es) if yv is not None]
            if pts:
                vx, vy, ve = zip(*pts)
                ax.errorbar(vx, vy, yerr=ve, marker="o", capsize=3, label=MODEL_LABELS[model])
        ax.set_title(f"{ds} (Block A E2, k=d0)")
        ax.set_xlabel("Nominal Noise Added (% of d0)")
        ax.set_xticks(xs2)
        ax.grid(True, alpha=0.3)
    axes2[0].set_ylabel("Test Accuracy (0-1)")
    axes2[-1].legend(loc="lower left", fontsize=8)
    fig2.tight_layout()
    fig2.savefig(figures_dir / "fig2_extA_e2_noise_robustness.png", dpi=150)
    plt.close(fig2)

    # Figure 3: Selector Diagnostics
    fig3, axes3 = plt.subplots(1, len(datasets), figsize=(4.5 * len(datasets), 4.2), sharey=True)
    if len(datasets) == 1:
        axes3 = [axes3]
    noisy_conds = ("N25", "N50", "N100")
    xs3 = [NOISE_PCT[c] for c in noisy_conds]
    for ax, ds in zip(axes3, datasets):
        for model, label, marker in (("rf_filter", "RF Retention", "o"), ("random_selection", "Random Retention", "s")):
            pts = [
                next((r for r in diag_rows if r["experiment"] == "E2" and r["dataset"] == ds and r["condition"] == c and r["model"] == model), None)
                for c in noisy_conds
            ]
            if any(p is not None for p in pts):
                ys = [p["retention_mean"] if p else np.nan for p in pts]
                es = [(p["retention_sd"] or 0.0) if p else 0.0 for p in pts]
                ax.errorbar(xs3, ys, yerr=es, marker=marker, capsize=3, label=label)
        ax.set_title(f"{ds} (Block A Selector Diagnostics)")
        ax.set_xlabel("Nominal Noise Added (% of d0)")
        ax.set_xticks(xs3)
        ax.set_ylim(0.0, 1.05)
        ax.grid(True, alpha=0.3)
    axes3[0].set_ylabel("Original Retention Rate (0-1)")
    handles, _ = axes3[-1].get_legend_handles_labels()
    if handles:
        axes3[-1].legend(loc="lower left", fontsize=8)
    fig3.tight_layout()
    fig3.savefig(figures_dir / "fig3_extA_selector_diagnostics.png", dpi=150)
    plt.close(fig3)


def analyze_block_a_results(
    freeze_manifest_path: Path,
    cfg: dict[str, Any],
    raw_dir: str | Path | None = None,
    out_dir: str | Path | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Validate Block A final records against historical block freeze manifest, expand aliases, and export summaries."""
    if cfg.get("study") != "extended" or cfg.get("study_block") != "a":
        raise ValueError(f"Expected Block A extension config, got block={cfg.get('study_block')!r}.")
    output_root = str(cfg["paths"]["output_root"])

    safe_raw_dir = resolve_safe_extension_path(
        raw_dir if raw_dir is not None else cfg["paths"]["raw_dir"],
        output_root,
        repo_root=repo_root,
    )
    safe_out_dir = resolve_safe_extension_path(
        out_dir if out_dir is not None else output_root,
        output_root,
        repo_root=repo_root,
    )
    safe_summary_dir = resolve_safe_extension_path(safe_out_dir.relative_to((repo_root or Path.cwd()).resolve()) / "summary", output_root, repo_root=repo_root)
    safe_figures_dir = resolve_safe_extension_path(safe_out_dir.relative_to((repo_root or Path.cwd()).resolve()) / "figures", output_root, repo_root=repo_root)

    if not freeze_manifest_path.exists():
        raise FileNotFoundError(f"Extension freeze manifest not found: {freeze_manifest_path}")
    raw_manifest = json.loads(freeze_manifest_path.read_text(encoding="utf-8"))
    env_for_hist = {
        "environment_id": raw_manifest["approved_environments"][0]
        if isinstance(raw_manifest.get("approved_environments"), list) and raw_manifest["approved_environments"]
        else "__missing__"
    }
    expected_deps = collect_block_a_dependency_fingerprints(cfg, repo_root=repo_root)
    manifest = validate_extension_freeze_manifest(
        manifest_path=freeze_manifest_path,
        cfg=cfg,
        requested_block="a",
        requested_scope=raw_manifest.get("scope", {}),
        env_meta=env_for_hist,
        mode="historical",
        expected_dependency_fingerprints=expected_deps,
        repo_root=repo_root,
    )

    datasets = list(manifest["scope"]["datasets"])
    repeat_seeds = [int(s) for s in manifest["scope"]["repeat_seeds"]]
    n_expected_repeats = len(repeat_seeds)

    raw_valid, issues, failed_excluded = _load_validated_block_a_final_records(
        safe_raw_dir, manifest, repo_root=repo_root
    )
    unique_records = _deduplicate_block_a_cells(raw_valid, manifest, issues)
    by_cell = {
        (r["experiment"], r["dataset"], r["condition"], r["model"], int(r["repeat_seed"])): r
        for r in unique_records
    }

    for exp_cell in enumerate_unique_cells(datasets, repeat_seeds):
        key = (exp_cell["experiment"], exp_cell["dataset"], exp_cell["condition"], exp_cell["model"], int(exp_cell["repeat_seed"]))
        if key not in by_cell:
            issues.append({"issue_type": "missing_unique_cell", "file": "", "detail": str(key)})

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
            "run_id": f"extA_{alias_spec['dataset']}_{alias_spec['experiment']}_{alias_spec['model']}_{alias_spec['condition']}_seed{alias_spec['repeat_seed']}__alias",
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

    logical_by_cell = {
        (r["experiment"], r["dataset"], r["condition"], r["model"], int(r["repeat_seed"])): r
        for r in logical_rows
    }

    summary_e1: list[dict[str, Any]] = []
    for ds in datasets:
        for model in MODEL_ORDER:
            matched = [logical_by_cell[("E1", ds, "N0", model, s)] for s in repeat_seeds if ("E1", ds, "N0", model, s) in logical_by_cell]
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

    summary_e2: list[dict[str, Any]] = []
    paired_rows: list[dict[str, Any]] = []
    for ds in datasets:
        for cond in NOISE_ORDER:
            for model in MODEL_ORDER:
                matched_accs, matched_f1s, abs_drops, rel_drops = [], [], [], []
                for s in repeat_seeds:
                    cur = logical_by_cell.get(("E2", ds, cond, model, s))
                    if cur is None:
                        continue
                    matched_accs.append(float(cur["test_accuracy"]))
                    matched_f1s.append(float(cur["test_macro_f1"]))
                    if cond != "N0":
                        base = logical_by_cell.get(("E2", ds, "N0", model, s))
                        if base is not None and base["config_id"] == cur["config_id"] and base["split_id"] == cur["split_id"]:
                            ad, rd = compute_robustness_drops(base["test_accuracy"], cur["test_accuracy"])
                            abs_drops.append(ad)
                            rel_drops.append(rd)
                acc_agg = aggregate_mean_sd(matched_accs)
                f1_agg = aggregate_mean_sd(matched_f1s)
                ad_agg = aggregate_mean_sd(abs_drops) if cond != "N0" else {"mean": 0.0, "sd": 0.0 if acc_agg["n"] >= 2 else None, "n": acc_agg["n"]}
                rd_agg = aggregate_mean_sd(rel_drops) if cond != "N0" else {"mean": 0.0, "sd": 0.0 if acc_agg["n"] >= 2 else None, "n": acc_agg["n"]}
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

            d_rf_list, d_rk_list = [], []
            for s in repeat_seeds:
                r_mlp = logical_by_cell.get(("E2", ds, cond, "mlp", s))
                r_rf = logical_by_cell.get(("E2", ds, cond, "rf_filter", s))
                r_rnd = logical_by_cell.get(("E2", ds, cond, "random_selection", s))
                if r_mlp and r_rf and r_rnd:
                    d_rf, d_rk = compute_paired_deltas(r_rf["test_accuracy"], r_mlp["test_accuracy"], r_rnd["test_accuracy"])
                    d_rf_list.append(d_rf)
                    d_rk_list.append(d_rk)
            drf_agg = aggregate_mean_sd(d_rf_list)
            drk_agg = aggregate_mean_sd(d_rk_list)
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

        e1_rf_list, e1_rk_list = [], []
        for s in repeat_seeds:
            r_mlp = logical_by_cell.get(("E1", ds, "N0", "mlp", s))
            r_rf = logical_by_cell.get(("E1", ds, "N0", "rf_filter", s))
            r_rnd = logical_by_cell.get(("E1", ds, "N0", "random_selection", s))
            if r_mlp and r_rf and r_rnd:
                d_rf, d_rk = compute_paired_deltas(r_rf["test_accuracy"], r_mlp["test_accuracy"], r_rnd["test_accuracy"])
                e1_rf_list.append(d_rf)
                e1_rk_list.append(d_rk)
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

    diag_runtime_rows: list[dict[str, Any]] = []
    rt_groups: dict[tuple[str, str, str, str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in unique_records:
        key = (rec["experiment"], rec["dataset"], rec["condition"], rec["model"], rec["environment_id"], rec["device"], str(rec["cpu_threads"]))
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

    logical_cols = [
        "run_id", "is_alias", "source_run_id", "study", "study_block", "experiment", "dataset", "openml_id",
        "model", "condition", "noise_ratio", "actual_noise_ratio",
        "n_original_features", "n_noise_features", "n_selected_features", "n_train",
        "repeat_seed", "split_id", "config_id", "git_commit", "environment_id", "device",
        "val_accuracy", "val_macro_f1", "test_accuracy", "test_macro_f1", "test_roc_auc",
        "selector_time", "train_time", "total_fit_time", "epochs_run", "best_epoch", "n_params",
        "selected_original_count", "selected_noise_count", "original_retention",
        "noise_rejection", "expected_random_retention", "expected_random_rejection",
    ]
    write_csv_atomic(safe_summary_dir / "logical_results.csv", logical_cols, logical_rows)
    write_csv_atomic(
        safe_summary_dir / "summary_e1.csv",
        ["dataset", "model", "n_valid", "n_expected", "test_accuracy_mean", "test_accuracy_sd", "test_macro_f1_mean", "test_macro_f1_sd", "test_roc_auc_mean", "test_roc_auc_sd"],
        summary_e1,
    )
    write_csv_atomic(
        safe_summary_dir / "summary_e2.csv",
        ["dataset", "condition", "noise_ratio", "model", "n_valid", "n_expected", "test_accuracy_mean", "test_accuracy_sd", "test_macro_f1_mean", "test_macro_f1_sd", "abs_drop_pp_mean", "abs_drop_pp_sd", "rel_drop_pct_mean", "rel_drop_pct_sd"],
        summary_e2,
    )
    write_csv_atomic(
        safe_summary_dir / "paired_comparisons.csv",
        ["experiment", "dataset", "condition", "n_matched", "n_expected", "delta_rf_pp_mean", "delta_rf_pp_sd", "delta_ranking_pp_mean", "delta_ranking_pp_sd"],
        paired_rows,
    )
    write_csv_atomic(
        safe_summary_dir / "diagnostics_and_runtime.csv",
        ["experiment", "dataset", "condition", "model", "environment_id", "device", "cpu_threads", "n_unique_fits", "retention_mean", "retention_sd", "rejection_mean", "rejection_sd", "expected_random_retention", "expected_random_rejection", "selector_time_mean", "selector_time_sd", "train_time_mean", "train_time_sd", "total_fit_time_mean", "total_fit_time_sd"],
        diag_runtime_rows,
    )
    write_csv_atomic(
        safe_summary_dir / "missing_and_conflicts_report.csv",
        ["issue_type", "file", "detail"],
        issues,
    )

    _plot_block_a_figures(summary_e1, summary_e2, diag_runtime_rows, datasets, safe_figures_dir, n_expected_repeats)

    total_compute_s = sum(float(r["total_fit_time"]) for r in logical_rows if not r["is_alias"])
    n_rf_fits = sum(1 for r in unique_records if r["model"] == "rf_filter")
    n_sel_jsons = sum(1 for r in unique_records if r["model"] in ("rf_filter", "random_selection"))
    return {
        "study": "extended",
        "study_block": "a",
        "n_unique_records": len(unique_records),
        "n_rf_selector_fits": n_rf_fits,
        "n_selected_feature_jsons": n_sel_jsons,
        "n_alias_rows": sum(1 for r in logical_rows if r["is_alias"]),
        "n_logical_rows": len(logical_rows),
        "n_failed_records_excluded": failed_excluded,
        "n_issues": len(issues),
        "total_compute_seconds_excl_aliases": total_compute_s,
        "summary_dir": str(safe_summary_dir),
        "figures_dir": str(safe_figures_dir),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Isolated Extended Study Final Analyzer (read-only against core)."
    )
    parser.add_argument("--block", required=True, choices=("a", "e3", "e4"), help="Extension block ID.")
    parser.add_argument("--config", default=None, help="Block YAML config (defaults to configs/extension_<block>.yaml).")
    parser.add_argument("--freeze-manifest", required=True, help="Path to block-scoped freeze manifest JSON.")
    parser.add_argument("--raw-dir", default=None, help="Relative raw dir inside block output_root.")
    parser.add_argument("--out-dir", default=None, help="Relative output dir inside block output_root.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.block != "a":
        print(f"ERROR: Analyzer for block {args.block!r} is not implemented in X2b.1.", file=sys.stderr)
        return 2
    cfg_path = Path(args.config) if args.config else Path(f"configs/extension_{args.block}.yaml")
    cfg = load_extension_config(cfg_path)
    summary = analyze_block_a_results(
        freeze_manifest_path=Path(args.freeze_manifest),
        cfg=cfg,
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
