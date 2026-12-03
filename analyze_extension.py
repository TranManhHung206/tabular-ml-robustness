"""Isolated Block A final result auditor, alias expander, statistical summarizer, and figure exporter (X2b.1-R)."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze_results import MODEL_LABELS, MODEL_ORDER, NOISE_ORDER, NOISE_PCT
from src.config import (
    compute_effective_model_config_hash,
    derive_model_seed,
    derive_noise_seeds,
    derive_selector_seed,
)
from src.ext_analysis import analyze_integrated_study
from src.ext_config import (
    collect_block_a_dependency_fingerprints,
    compute_ext_execution_key,
    compute_ext_scientific_cell_key,
    load_extension_config,
    resolve_safe_extension_path,
    validate_extension_freeze_manifest,
    validate_selection_artifact_payload,
)
from src.ext_e3 import analyze_block_e3_results
from src.ext_e4 import analyze_block_e4_results
from src.feature_selection import compute_k
from src.metrics import aggregate_mean_sd, compute_paired_deltas, compute_robustness_drops
from src.noise import compute_actual_noise_ratio, compute_dn
from src.runner import enumerate_expected_aliases, enumerate_unique_cells
from src.storage import CANONICAL_CSV_COLUMNS, write_csv_atomic, write_json_atomic

NON_BLOCKING_ISSUE_TYPES: frozenset[str] = frozenset({
    "missing_unique_cell",
    "missing_alias_source",
    "failed_or_incomplete_excluded",
})


def _to_float_or_none(val: Any) -> float | None:
    if val is None or val == "" or val == "NA":
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _to_int_or_none(val: Any) -> int | None:
    if val is None or val == "" or val == "NA":
        return None
    return int(float(val))


def _is_in_unit_interval(val: float | None) -> bool:
    return val is not None and math.isfinite(val) and 0.0 <= val <= 1.0


def _is_portable_relative_str(path_str: str) -> bool:
    if not isinstance(path_str, str) or not path_str.strip():
        return False
    if path_str.startswith(("/", "\\", "~")) or ":" in path_str:
        return False
    if PureWindowsPath(path_str).is_absolute() or PurePosixPath(path_str).is_absolute():
        return False
    return ".." not in Path(path_str).parts


def _load_validated_block_a_final_records(
    raw_dir: Path,
    manifest: dict[str, Any],
    cfg: dict[str, Any],
    repo_root: Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int, set[tuple[str, str, str, str, int]]]:
    """Read Block A raw_dir records and strictly verify cells, identities, metrics, RF rankings, and provenance (F4, F5)."""
    accepted: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []
    failed_excluded = 0
    failed_cells_seen: set[tuple[str, str, str, str, int]] = set()

    scope = manifest.get("scope", {})
    approved_ds = [str(d) for d in scope.get("datasets", [])]
    approved_seeds = [int(s) for s in scope.get("repeat_seeds", [])]
    approved_ds_set = set(approved_ds)
    approved_seeds_set = set(approved_seeds)
    approved_envs = set(manifest.get("approved_environments", []))
    deps = manifest.get("dependency_fingerprints", {})

    manifest_cfg_id = str(manifest.get("config_id", ""))
    manifest_cfg_sha256 = str(manifest.get("config_sha256", ""))
    manifest_git = str(manifest.get("git_commit", ""))
    expected_snapshots = deps.get("dataset_snapshots", {})
    expected_splits = deps.get("split_ids", {})
    expected_counts = deps.get("split_counts", {})
    expected_n_features = deps.get("n_features", {})
    expected_model_hashes = deps.get("selected_model_config_hashes", {})

    expected_unique_cells = {
        (c["experiment"], c["dataset"], c["condition"], c["model"], int(c["repeat_seed"]))
        for c in enumerate_unique_cells(approved_ds, approved_seeds)
    }

    output_root = str(cfg["paths"]["output_root"])
    scheme = str(cfg["seed_scheme_version"])
    e1_ratio = float(cfg["selection"]["e1_keep_ratio"])
    expected_cpu_threads = int(cfg["execution"]["cpu_threads"])
    noise_levels = cfg["noise"]["levels"]
    selected_cfg_map = cfg["models"]["selected"]
    openml_ids = {ds: int(cfg["datasets"][ds]["openml_id"]) for ds in approved_ds}

    if not raw_dir.exists():
        return accepted, issues, failed_excluded, failed_cells_seen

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
        if not isinstance(meta, dict):
            issues.append({"issue_type": "corrupt_sidecar", "file": str(meta_path), "detail": "Sidecar is not a JSON object"})
            continue

        if meta.get("study") != "extended" or meta.get("study_block") != "a":
            issues.append({
                "issue_type": "wrong_study_block",
                "file": str(csv_path),
                "detail": f"study={meta.get('study')!r}, study_block={meta.get('study_block')!r}",
            })
            continue
        if meta.get("phase") != "final":
            issues.append({"issue_type": "non_final_excluded", "file": str(csv_path), "detail": f"phase={meta.get('phase')!r}"})
            continue

        try:
            with csv_path.open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
        except Exception as exc:
            issues.append({"issue_type": "corrupt_csv", "file": str(csv_path), "detail": str(exc)})
            continue
        if len(rows) != 1 or tuple(rows[0].keys()) != CANONICAL_CSV_COLUMNS:
            issues.append({"issue_type": "invalid_csv_schema", "file": str(csv_path), "detail": f"rows={len(rows)}"})
            continue
        rec = rows[0]

        if rec.get("run_id") != csv_path.stem:
            issues.append({"issue_type": "run_id_filename_mismatch", "file": str(csv_path), "detail": f"run_id={rec.get('run_id')!r}"})
            continue

        exp = rec["experiment"]
        ds = rec["dataset"]
        cond = rec["condition"]
        model = rec["model"]
        rep_seed = _to_int_or_none(rec.get("repeat_seed"))

        if rec.get("status") != "success":
            failed_excluded += 1
            if rep_seed is not None and (exp, ds, cond, model, rep_seed) in expected_unique_cells:
                failed_cells_seen.add((exp, ds, cond, model, rep_seed))
            issues.append({"issue_type": "failed_or_incomplete_excluded", "file": str(csv_path), "detail": f"status={rec.get('status')}"})
            continue

        if rep_seed is None or ds not in approved_ds_set or rep_seed not in approved_seeds_set:
            issues.append({"issue_type": "out_of_manifest_scope", "file": str(csv_path), "detail": f"{ds}/seed{rep_seed}"})
            continue

        cell_tuple = (exp, ds, cond, model, rep_seed)
        if cell_tuple not in expected_unique_cells:
            issues.append({"issue_type": "unexpected_experimental_cell", "file": str(csv_path), "detail": str(cell_tuple)})
            continue

        env_id = rec["environment_id"]
        if approved_envs and env_id not in approved_envs:
            issues.append({"issue_type": "unapproved_environment", "file": str(csv_path), "detail": f"env={env_id}"})
            continue
        if rec["config_id"] != manifest_cfg_id:
            issues.append({"issue_type": "config_mismatch", "file": str(csv_path), "detail": f"{rec['config_id']}!={manifest_cfg_id}"})
            continue
        if meta.get("freeze_manifest_config_sha256") != manifest_cfg_sha256:
            issues.append({"issue_type": "freeze_config_sha_mismatch", "file": str(csv_path), "detail": str(meta.get("freeze_manifest_config_sha256"))})
            continue
        if expected_splits.get(ds) != rec["split_id"] or meta.get("parent_split_id") != rec["split_id"]:
            issues.append({"issue_type": "split_id_mismatch", "file": str(csv_path), "detail": f"{rec['split_id']}"})
            continue
        if meta.get("dataset_snapshot_id") != expected_snapshots.get(ds):
            issues.append({"issue_type": "snapshot_mismatch", "file": str(csv_path), "detail": f"{meta.get('dataset_snapshot_id')}"})
            continue
        if manifest_git and rec["git_commit"] != manifest_git:
            issues.append({"issue_type": "git_commit_mismatch", "file": str(csv_path), "detail": f"{rec['git_commit']}!={manifest_git}"})
            continue

        # Validate openml_id, d0, dn, k, n_train, noise_ratio
        openml_id_val = _to_int_or_none(rec.get("openml_id"))
        d0 = _to_int_or_none(rec.get("n_original_features"))
        dn = _to_int_or_none(rec.get("n_noise_features"))
        k = _to_int_or_none(rec.get("n_selected_features"))
        n_train = _to_int_or_none(rec.get("n_train"))
        noise_ratio_val = _to_float_or_none(rec.get("noise_ratio"))
        actual_noise_ratio_val = _to_float_or_none(meta.get("actual_noise_ratio"))

        exp_d0 = int(expected_n_features[ds])
        exp_dn = compute_dn(exp_d0, cond)
        selector_name = model if model in ("rf_filter", "random_selection") else "none"
        exp_k = compute_k(exp, exp_d0, e1_ratio) if selector_name != "none" else (exp_d0 + exp_dn)
        exp_n_train = int(expected_counts[ds]["n_train_used"])

        if (
            openml_id_val != openml_ids[ds]
            or d0 != exp_d0
            or dn != exp_dn
            or k != exp_k
            or n_train != exp_n_train
            or noise_ratio_val is None
            or abs(noise_ratio_val - float(noise_levels[cond])) > 1e-9
            or actual_noise_ratio_val is None
            or abs(actual_noise_ratio_val - compute_actual_noise_ratio(exp_d0, exp_dn)) > 1e-9
        ):
            issues.append({
                "issue_type": "dimension_or_noise_ratio_mismatch",
                "file": str(csv_path),
                "detail": f"got (d0={d0},dn={dn},k={k},n_train={n_train}) vs expected ({exp_d0},{exp_dn},{exp_k},{exp_n_train})",
            })
            continue

        # Effective model hash & candidate consistency
        model_family = "xgboost" if model == "xgboost" else "mlp"
        exp_cand_id = str(selected_cfg_map[ds][model_family]["candidate_id"])
        exp_model_hash = str(expected_model_hashes[ds][model_family])
        if meta.get("candidate_id") != exp_cand_id or meta.get("effective_model_config_hash") != exp_model_hash:
            issues.append({
                "issue_type": "model_config_hash_mismatch",
                "file": str(csv_path),
                "detail": f"cand={meta.get('candidate_id')!r}, hash={meta.get('effective_model_config_hash')!r}",
            })
            continue

        # Scientific & execution key consistency
        cpu_threads_val = _to_int_or_none(meta.get("cpu_threads"))
        if cpu_threads_val != expected_cpu_threads:
            issues.append({"issue_type": "cpu_threads_mismatch", "file": str(csv_path), "detail": f"cpu_threads={cpu_threads_val}"})
            continue
        expected_cell_key = compute_ext_scientific_cell_key(
            study_block="a",
            dataset=ds,
            dataset_snapshot_id=str(expected_snapshots[ds]),
            parent_split_id=str(expected_splits[ds]),
            subset_id="full_e2_cap",
            n_train=exp_n_train,
            experiment=exp,
            condition=cond,
            actual_dn=exp_dn,
            model=model,
            selector=selector_name,
            k_effective=exp_k,
            repeat_seed=rep_seed,
            config_id=manifest_cfg_id,
            noise_scheme_version=scheme,
        )
        expected_exec_key = compute_ext_execution_key(
            identity_key=expected_cell_key,
            study_block="a",
            phase="final",
            git_commit=manifest_git,
            environment_id=env_id,
            device=str(rec["device"]),
            cpu_threads=cpu_threads_val,
        )
        if meta.get("scientific_cell_key") != expected_cell_key or meta.get("execution_key") != expected_exec_key:
            issues.append({
                "issue_type": "identity_key_mismatch",
                "file": str(csv_path),
                "detail": f"cell={meta.get('scientific_cell_key')!r} (exp {expected_cell_key!r}), exec={meta.get('execution_key')!r} (exp {expected_exec_key!r})",
            })
            continue
        expected_prefix = f"extA_{ds}_{exp}_{model}_{cond}_seed{rep_seed}__{expected_exec_key}__a"
        if not rec["run_id"].startswith(expected_prefix):
            issues.append({"issue_type": "run_id_key_mismatch", "file": str(csv_path), "detail": f"run_id={rec['run_id']}"})
            continue

        # Metrics & timing validity
        val_acc = _to_float_or_none(rec["val_accuracy"])
        val_f1 = _to_float_or_none(rec["val_macro_f1"])
        test_acc = _to_float_or_none(rec["test_accuracy"])
        test_f1 = _to_float_or_none(rec["test_macro_f1"])
        test_auc = _to_float_or_none(rec["test_roc_auc"])
        sel_t = _to_float_or_none(rec["selector_time"])
        trn_t = _to_float_or_none(rec["train_time"])
        tot_t = _to_float_or_none(rec["total_fit_time"])
        if not (_is_in_unit_interval(val_acc) and _is_in_unit_interval(val_f1) and _is_in_unit_interval(test_acc) and _is_in_unit_interval(test_f1)):
            issues.append({"issue_type": "invalid_metric_range", "file": str(csv_path), "detail": "Val/test accuracy or F1 out of [0,1] or non-finite"})
            continue
        if rec.get("test_roc_auc") not in (None, "", "NA") and not _is_in_unit_interval(test_auc):
            issues.append({"issue_type": "invalid_roc_auc_range", "file": str(csv_path), "detail": f"test_roc_auc={rec.get('test_roc_auc')!r}"})
            continue
        if sel_t is None or trn_t is None or tot_t is None or sel_t < 0.0 or trn_t < 0.0 or tot_t < 0.0 or abs(tot_t - (sel_t + trn_t)) > 1e-4:
            issues.append({"issue_type": "invalid_timing_fields", "file": str(csv_path), "detail": f"sel={sel_t}, trn={trn_t}, tot={tot_t}"})
            continue

        # Deterministic seed & noise fingerprint checks
        exp_model_seed = derive_model_seed(ds, rep_seed, model, scheme_version=scheme)
        if _to_int_or_none(rec.get("model_seed")) != exp_model_seed:
            issues.append({"issue_type": "model_seed_mismatch", "file": str(csv_path), "detail": f"{rec.get('model_seed')}!={exp_model_seed}"})
            continue
        exp_noise_seeds = derive_noise_seeds(ds, rep_seed, scheme_version=scheme)
        noise_fp = meta.get("noise_fingerprint")
        seed_manifest = meta.get("seed_stream_manifest", {})
        if not isinstance(noise_fp, dict) or set(noise_fp.keys()) != {"train", "val", "test"}:
            issues.append({"issue_type": "missing_noise_fingerprint", "file": str(csv_path), "detail": str(noise_fp)})
            continue
        if exp_dn == 0:
            if any(noise_fp.get(sp) != "none_N0" for sp in ("train", "val", "test")):
                issues.append({"issue_type": "invalid_n0_noise_fingerprint", "file": str(csv_path), "detail": str(noise_fp)})
                continue
        else:
            if any(not isinstance(noise_fp.get(sp), str) or len(noise_fp[sp]) != 16 for sp in ("train", "val", "test")):
                issues.append({"issue_type": "invalid_noise_fingerprint", "file": str(csv_path), "detail": str(noise_fp)})
                continue
            if seed_manifest.get("noise") != exp_noise_seeds:
                issues.append({"issue_type": "noise_seed_manifest_mismatch", "file": str(csv_path), "detail": str(seed_manifest.get("noise"))})
                continue

        # Selected features & selection diagnostics audit (F4, F5)
        sel_orig = _to_int_or_none(rec.get("selected_original_count"))
        sel_noise = _to_int_or_none(rec.get("selected_noise_count"))
        sel_path_str = meta.get("selected_features_path")
        if selector_name != "none":
            exp_sel_seed = derive_selector_seed(ds, rep_seed, exp, cond, model, scheme_version=scheme)
            if _to_int_or_none(rec.get("selector_seed")) != exp_sel_seed:
                issues.append({"issue_type": "selector_seed_mismatch", "file": str(csv_path), "detail": f"{rec.get('selector_seed')}!={exp_sel_seed}"})
                continue
            if not isinstance(sel_path_str, str) or not _is_portable_relative_str(sel_path_str):
                issues.append({"issue_type": "unsafe_selected_features_path", "file": str(csv_path), "detail": f"Must be portable relative path, got {sel_path_str!r}"})
                continue
            try:
                sel_path = resolve_safe_extension_path(sel_path_str, output_root, repo_root=repo_root)
            except ValueError as exc:
                issues.append({"issue_type": "unsafe_selected_features_path", "file": str(csv_path), "detail": str(exc)})
                continue
            if not sel_path.exists():
                issues.append({"issue_type": "missing_selected_features_file", "file": str(csv_path), "detail": str(sel_path_str)})
                continue
            try:
                sel_payload = json.loads(sel_path.read_text(encoding="utf-8"))
            except Exception as exc:
                issues.append({"issue_type": "corrupt_selected_features_file", "file": str(sel_path), "detail": str(exc)})
                continue
            sel_errors = validate_selection_artifact_payload(
                sel_payload,
                expected_run_id=rec["run_id"],
                expected_experiment=exp,
                expected_dataset=ds,
                expected_condition=cond,
                expected_selector=model,
                expected_selector_seed=exp_sel_seed,
                expected_d0=exp_d0,
                expected_dn=exp_dn,
                expected_k=exp_k,
            )
            if sel_errors:
                issues.append({"issue_type": "invalid_selected_features_artifact", "file": str(sel_path_str), "detail": "; ".join(sel_errors)})
                continue
            diag = sel_payload["diagnostics"]
            if sel_orig != diag["selected_original_count"] or sel_noise != diag["selected_noise_count"]:
                issues.append({
                    "issue_type": "csv_vs_selection_diagnostics_mismatch",
                    "file": str(csv_path),
                    "detail": f"csv=({sel_orig},{sel_noise}) vs sel=({diag['selected_original_count']},{diag['selected_noise_count']})",
                })
                continue
        else:
            if _to_int_or_none(rec.get("selector_seed")) is not None or sel_path_str is not None:
                issues.append({"issue_type": "unexpected_selector_metadata", "file": str(csv_path), "detail": f"selector_seed={rec.get('selector_seed')!r}"})
                continue
            if sel_orig != exp_d0 or sel_noise != exp_dn:
                issues.append({"issue_type": "non_selector_feature_counts_mismatch", "file": str(csv_path), "detail": f"({sel_orig},{sel_noise}) != ({exp_d0},{exp_dn})"})
                continue

        retention = sel_orig / exp_d0
        rejection: float | None = ((exp_dn - sel_noise) / exp_dn) if exp_dn > 0 else None
        exp_rand_ret = exp_k / (exp_d0 + exp_dn)
        exp_rand_rej: float | None = (1.0 - exp_rand_ret) if exp_dn > 0 else None

        accepted.append({
            "run_id": rec["run_id"],
            "study": "extended",
            "study_block": "a",
            "scientific_cell_key": expected_cell_key,
            "execution_key": expected_exec_key,
            "attempt_id": meta.get("attempt_id", 1),
            "experiment": exp,
            "dataset": ds,
            "openml_id": openml_id_val,
            "model": model,
            "condition": cond,
            "noise_ratio": noise_ratio_val,
            "actual_noise_ratio": actual_noise_ratio_val,
            "noise_fingerprint": dict(noise_fp),
            "model_seed": exp_model_seed,
            "n_original_features": exp_d0,
            "n_noise_features": exp_dn,
            "n_selected_features": exp_k,
            "n_train": exp_n_train,
            "repeat_seed": rep_seed,
            "split_id": rec["split_id"],
            "config_id": rec["config_id"],
            "git_commit": rec["git_commit"],
            "environment_id": env_id,
            "device": rec["device"],
            "cpu_threads": cpu_threads_val,
            "val_accuracy": val_acc,
            "val_macro_f1": val_f1,
            "test_accuracy": test_acc,
            "test_macro_f1": test_f1,
            "test_roc_auc": test_auc,
            "selector_time": sel_t,
            "train_time": trn_t,
            "total_fit_time": tot_t,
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
    return accepted, issues, failed_excluded, failed_cells_seen


def _deduplicate_and_audit_cross_records(
    records: list[dict[str, Any]],
    manifest: dict[str, Any],
    issues: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Quarantine conflicting duplicate/noise records and verify cross-variant invariants (F4)."""
    env_priority = {env: idx for idx, env in enumerate(manifest.get("approved_environments", []))}
    grouped: dict[tuple[str, str, str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        key = (rec["experiment"], rec["dataset"], rec["condition"], rec["model"], int(rec["repeat_seed"]))
        grouped[key].append(rec)

    conflicting_excluded = 0
    deduped: list[dict[str, Any]] = []
    for cell_tuple, group in sorted(grouped.items()):
        if len(group) == 1:
            deduped.append(group[0])
            continue
        envs = {r["environment_id"] for r in group}
        signatures = {
            (
                r["test_accuracy"],
                r["test_macro_f1"],
                r["val_accuracy"],
                r["val_macro_f1"],
                r["scientific_cell_key"],
                r["selected_original_count"],
                r["selected_noise_count"],
            )
            for r in group
        }
        if len(signatures) > 1:
            conflicting_excluded += len(group)
            issues.append({
                "issue_type": "conflicting_duplicate_records",
                "file": ";".join(r["run_id"] for r in group),
                "detail": f"cell={cell_tuple}, count={len(group)}, envs={sorted(envs)} (quarantined ENTIRE conflicting cell)",
            })
            continue
        issue_type = "cross_environment_duplicate" if len(envs) > 1 else "same_environment_duplicate"
        issues.append({
            "issue_type": issue_type,
            "file": ";".join(r["run_id"] for r in group),
            "detail": f"cell={cell_tuple}, count={len(group)}, envs={sorted(envs)} (identical values; kept 1 primary)",
        })
        ordered = sorted(
            group,
            key=lambda r: (env_priority.get(r["environment_id"], 999), str(r["run_id"])),
        )
        deduped.append(ordered[0])

    # Cross-record check 1: Shared MLP family model_seed per (dataset, repeat_seed)
    mlp_seeds: dict[tuple[str, int], set[int]] = defaultdict(set)
    for rec in deduped:
        if rec["model"] in ("mlp", "rf_filter", "random_selection"):
            mlp_seeds[(rec["dataset"], int(rec["repeat_seed"]))].add(int(rec["model_seed"]))
    for (ds, rep_seed), seeds_set in sorted(mlp_seeds.items()):
        if len(seeds_set) > 1:
            issues.append({
                "issue_type": "shared_mlp_family_seed_violation",
                "file": "",
                "detail": f"dataset={ds}, repeat_seed={rep_seed}, model_seeds={sorted(seeds_set)}",
            })

    # Cross-record check 2: Shared noise fingerprints across model variants per (dataset, condition, repeat_seed)
    fp_groups: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for rec in deduped:
        fp_groups[(rec["dataset"], rec["condition"], int(rec["repeat_seed"]))].append(rec)

    clean_records: list[dict[str, Any]] = []
    for (ds, cond, rep_seed), grp in sorted(fp_groups.items()):
        fps = {json.dumps(r["noise_fingerprint"], sort_keys=True) for r in grp}
        if len(fps) > 1:
            conflicting_excluded += len(grp)
            issues.append({
                "issue_type": "noise_fingerprint_mismatch",
                "file": ";".join(r["run_id"] for r in grp),
                "detail": f"(ds={ds}, cond={cond}, seed={rep_seed}) has mismatched noise_fingerprint across models (quarantined)",
            })
            continue
        clean_records.extend(grp)

    return clean_records, conflicting_excluded


def _plot_block_a_figures(
    summary_e1: list[dict[str, Any]],
    summary_e2: list[dict[str, Any]],
    diag_rows: list[dict[str, Any]],
    datasets: list[str],
    figures_dir: Path,
    n_expected: int,
) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)

    fig1, ax1 = plt.subplots(figsize=(max(6.5, 2.8 * len(datasets)), 4.5))
    x1 = np.arange(len(datasets))
    width = 0.19
    l1 = {(r["dataset"], r["model"]): r for r in summary_e1}
    for idx, model in enumerate(MODEL_ORDER):
        color = f"C{idx}"
        labeled = False
        for d_idx, ds in enumerate(datasets):
            row = l1[(ds, model)]
            m_val = row["test_accuracy_mean"]
            sd_val = row["test_accuracy_sd"]
            xpos = float(x1[d_idx] + (idx - 1.5) * width)
            if m_val is None:
                ax1.text(xpos, 0.03, "NA", ha="center", va="bottom", fontsize=7, color="#b00020")
                continue
            m_f = float(m_val)
            ax1.bar(xpos, m_f, width, color=color, label=MODEL_LABELS[model] if not labeled else None)
            labeled = True
            if sd_val is not None:
                ax1.errorbar([xpos], [m_f], yerr=[float(sd_val)], fmt="none", ecolor="black", capsize=3)
        if not labeled:
            ax1.bar([], [], width, color=color, label=MODEL_LABELS[model])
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

    fig2, axes2 = plt.subplots(1, len(datasets), figsize=(4.5 * len(datasets), 4.2), sharey=True)
    if len(datasets) == 1:
        axes2 = [axes2]
    l2 = {(r["dataset"], r["condition"], r["model"]): r for r in summary_e2}
    xs2 = [NOISE_PCT[c] for c in NOISE_ORDER]
    for ax, ds in zip(axes2, datasets):
        for m_idx, model in enumerate(MODEL_ORDER):
            color = f"C{m_idx}"
            rows = [l2[(ds, c, model)] for c in NOISE_ORDER]
            ys = [float(r["test_accuracy_mean"]) if r["test_accuracy_mean"] is not None else np.nan for r in rows]
            if any(r["test_accuracy_mean"] is not None for r in rows):
                ax.plot(xs2, ys, marker="o", color=color, label=MODEL_LABELS[model])
            else:
                ax.plot([], [], marker="o", color=color, label=MODEL_LABELS[model])
            err_pts = [
                (xv, float(r["test_accuracy_mean"]), float(r["test_accuracy_sd"]))
                for xv, r in zip(xs2, rows)
                if r["test_accuracy_mean"] is not None and r["test_accuracy_sd"] is not None
            ]
            if err_pts:
                vx, vy, ve = zip(*err_pts)
                ax.errorbar(vx, vy, yerr=ve, fmt="none", ecolor=color, capsize=3)
        ax.set_title(f"{ds} (Block A E2, k=d0)")
        ax.set_xlabel("Nominal Noise Added (% of d0)")
        ax.set_xticks(xs2)
        ax.grid(True, alpha=0.3)
    axes2[0].set_ylabel("Test Accuracy (0-1)")
    axes2[-1].legend(loc="lower left", fontsize=8)
    fig2.tight_layout()
    fig2.savefig(figures_dir / "fig2_extA_e2_noise_robustness.png", dpi=150)
    plt.close(fig2)

    fig3, axes3 = plt.subplots(1, len(datasets), figsize=(4.5 * len(datasets), 4.2), sharey=True)
    if len(datasets) == 1:
        axes3 = [axes3]
    noisy_conds = ("N25", "N50", "N100")
    xs3 = [NOISE_PCT[c] for c in noisy_conds]
    for ax, ds in zip(axes3, datasets):
        for m_idx, (model, label, marker) in enumerate((("rf_filter", "RF Retention", "o"), ("random_selection", "Random Retention", "s"))):
            color = f"C{m_idx}"
            pts = [
                next((r for r in diag_rows if r["experiment"] == "E2" and r["dataset"] == ds and r["condition"] == c and r["model"] == model), None)
                for c in noisy_conds
            ]
            if any(p is not None and p["retention_mean"] is not None for p in pts):
                ys = [float(p["retention_mean"]) if (p and p["retention_mean"] is not None) else np.nan for p in pts]
                ax.plot(xs3, ys, marker=marker, color=color, label=label)
                err_pts = [
                    (xv, float(p["retention_mean"]), float(p["retention_sd"]))
                    for xv, p in zip(xs3, pts)
                    if p is not None and p["retention_mean"] is not None and p["retention_sd"] is not None
                ]
                if err_pts:
                    ex, ey, ee = zip(*err_pts)
                    ax.errorbar(ex, ey, yerr=ee, fmt="none", ecolor=color, capsize=3)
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
    """Validate Block A final records against historical block freeze manifest, enforce strict audit, and export summaries (F4, F5)."""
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
    root = (repo_root or Path.cwd()).resolve()
    safe_summary_dir = resolve_safe_extension_path((safe_out_dir.relative_to(root) / "summary").as_posix(), output_root, repo_root=repo_root)
    safe_figures_dir = resolve_safe_extension_path((safe_out_dir.relative_to(root) / "figures").as_posix(), output_root, repo_root=repo_root)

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

    raw_valid, issues, failed_excluded, failed_cells_seen = _load_validated_block_a_final_records(
        safe_raw_dir, manifest, cfg, repo_root=repo_root
    )
    unique_records, conflicting_excluded = _deduplicate_and_audit_cross_records(raw_valid, manifest, issues)
    by_cell = {
        (r["experiment"], r["dataset"], r["condition"], r["model"], int(r["repeat_seed"])): r
        for r in unique_records
    }

    expected_unique_list = enumerate_unique_cells(datasets, repeat_seeds)
    n_missing_unique = 0
    for exp_cell in expected_unique_list:
        key = (exp_cell["experiment"], exp_cell["dataset"], exp_cell["condition"], exp_cell["model"], int(exp_cell["repeat_seed"]))
        if key not in by_cell:
            n_missing_unique += 1
            issues.append({"issue_type": "missing_unique_cell", "file": "", "detail": str(key)})

    unresolved_failed_cells = sum(1 for c in failed_cells_seen if c not in by_cell)

    expected_aliases = enumerate_expected_aliases(datasets, repeat_seeds)
    logical_rows: list[dict[str, Any]] = list(unique_records)
    for alias_spec in expected_aliases:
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
            "selected_features_path": None,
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
    n_alias_rows = sum(1 for r in logical_rows if r["is_alias"])

    blocking_issues = [i for i in issues if i["issue_type"] not in NON_BLOCKING_ISSUE_TYPES]
    n_blocking_issues = len(blocking_issues)
    is_complete = (
        len(unique_records) == len(expected_unique_list)
        and n_alias_rows == len(expected_aliases)
        and n_missing_unique == 0
    )
    matrix_completeness = "COMPLETE" if is_complete else "PARTIAL"
    if n_blocking_issues > 0 or unresolved_failed_cells > 0:
        audit_status = "FAIL_CONFLICTS_OR_INVALID"
    elif is_complete:
        audit_status = "FULL_MATRIX_PASS"
    elif unique_records:
        audit_status = "PARTIAL_BATCH_VALID"
    else:
        audit_status = "EMPTY"

    summary_payload = {
        "study": "extended",
        "study_block": "a",
        "config_id": manifest["config_id"],
        "matrix_completeness": matrix_completeness,
        "audit_status": audit_status,
        "expected_unique_records": len(expected_unique_list),
        "n_unique_records": len(unique_records),
        "n_rf_selector_fits": n_rf_fits,
        "n_selected_feature_jsons": n_sel_jsons,
        "n_alias_rows": n_alias_rows,
        "n_logical_rows": len(logical_rows),
        "n_missing_unique_cells": n_missing_unique,
        "n_failed_records_excluded": failed_excluded,
        "n_unresolved_failed_cells": unresolved_failed_cells,
        "n_conflicting_records_excluded": conflicting_excluded,
        "n_blocking_issues": n_blocking_issues,
        "n_issues": len(issues),
        "total_compute_seconds_excl_aliases": total_compute_s,
        "summary_dir": str(safe_summary_dir),
        "figures_dir": str(safe_figures_dir),
    }
    write_json_atomic(safe_summary_dir / "audit_summary.json", summary_payload)
    return summary_payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Isolated Extended Study Final Analyzer (read-only against core)."
    )
    parser.add_argument("--block", required=True, choices=("a", "e3", "e4", "integrated"), help="Extension block ID.")
    parser.add_argument("--config", default=None, help="Block YAML config (defaults to configs/extension_<block>.yaml).")
    parser.add_argument("--freeze-manifest", default=None, help="Path to block-scoped freeze manifest JSON (required for a/e3/e4).")
    parser.add_argument("--core-manifest", default="results/manifests/freeze_manifest.json", help="Core freeze manifest (integrated block).")
    parser.add_argument("--a-manifest", default="results/extended/a/manifests/freeze_manifest_a.json", help="Block A freeze manifest (integrated block).")
    parser.add_argument("--e3-manifest", default="results/extended/e3/manifests/freeze_manifest_e3.json", help="Block E3 freeze manifest (integrated block).")
    parser.add_argument("--e4-manifest", default="results/extended/e4/manifests/freeze_manifest_e4.json", help="Block E4 freeze manifest (integrated block).")
    parser.add_argument("--raw-dir", default=None, help="Relative raw dir inside block output_root.")
    parser.add_argument("--out-dir", default=None, help="Relative output dir inside block output_root.")
    parser.add_argument("--figures-dir", default=None, help="Relative figures dir inside block output_root (Block E3/integrated).")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.block == "integrated":
        summary = analyze_integrated_study(
            core_manifest_path=args.core_manifest,
            a_manifest_path=args.a_manifest,
            e3_manifest_path=args.e3_manifest,
            e4_manifest_path=args.e4_manifest,
            out_dir=args.out_dir,
            figures_dir=args.figures_dir,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0 if summary.get("audit_status") == "FULL_INTEGRATED_PASS" else 1

    if not args.freeze_manifest:
        parser.error(f"--freeze-manifest is required for --block {args.block}.")

    cfg_path = Path(args.config) if args.config else Path(f"configs/extension_{args.block}.yaml")
    cfg = load_extension_config(cfg_path)
    extra_kwargs: dict[str, Any] = {}
    if args.block == "a":
        analyzer_fn = analyze_block_a_results
    elif args.block == "e3":
        analyzer_fn = analyze_block_e3_results
        if args.figures_dir is not None:
            extra_kwargs["figures_dir"] = args.figures_dir
    else:
        analyzer_fn = analyze_block_e4_results
    summary = analyzer_fn(
        freeze_manifest_path=Path(args.freeze_manifest),
        cfg=cfg,
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        **extra_kwargs,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
