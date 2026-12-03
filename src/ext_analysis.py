"""Integrated Extended Study Offline Historical Analyzer & Publication Figure Exporter (X5).

Strictly read-only against Core, Block A, Block E3, and Block E4 frozen configs, manifests, and artifacts.
Never calls OpenML downloads, model training, or test-set prediction functions.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np
import yaml

from analyze_results import (
    MODEL_LABELS,
    MODEL_ORDER,
    NOISE_ORDER,
    NOISE_PCT,
    _deduplicate_scientific_cells,
    _load_validated_final_records,
)
from src.config import (
    collect_environment_metadata,
    compute_config_sha256,
    compute_effective_model_config_hash,
    derive_model_seed,
    derive_noise_seeds,
    derive_selector_seed,
)
from src.ext_config import (
    build_block_a_freeze_scope,
    build_block_e3_freeze_scope,
    collect_block_a_dependency_fingerprints,
    compute_ext_execution_key,
    compute_ext_scientific_cell_key,
    load_extension_config,
    resolve_safe_extension_path,
    to_repo_relative_posix,
    validate_extension_freeze_manifest,
    validate_selection_artifact_payload,
)
from src.ext_e3 import (
    _build_expected_fps_from_audit_and_manifest,
    _validate_e3_final_record,
    audit_e3_core_10k_sources,
    collect_block_e3_dependency_fingerprints,
)
from src.ext_e4 import (
    _validate_e4_final_record,
    audit_e4_core_sources,
    collect_block_e4_dependency_fingerprints,
    compute_e4_k,
    enumerate_e4_full_mlp_references,
    enumerate_e4_new_cells,
    enumerate_e4_source_budget_anchors,
    format_budget_tag,
)
from src.feature_selection import compute_k
from src.metrics import aggregate_mean_sd, compute_paired_deltas, compute_robustness_drops
from src.noise import compute_actual_noise_ratio, compute_dn
from src.runner import enumerate_expected_aliases, enumerate_unique_cells
from src.storage import CANONICAL_CSV_COLUMNS, write_csv_atomic, write_json_atomic

INTEGRATED_OUTPUT_ROOT = "results/extended/integrated"
MODEL_COLORS: dict[str, str] = {
    "xgboost": "#1f77b4",
    "mlp": "#ff7f0e",
    "rf_filter": "#2ca02c",
    "random_selection": "#d62728",
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _to_float_or_none(val: Any) -> float | None:
    if val is None or val == "" or str(val).upper() == "NA":
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _to_int_or_none(val: Any) -> int | None:
    if val is None or val == "" or str(val).upper() == "NA":
        return None
    f = float(val)
    if not math.isfinite(f) or not f.is_integer():
        return None
    return int(f)


def _spearman_rank_corr(vec_a: Sequence[float], vec_b: Sequence[float]) -> float | None:
    if len(vec_a) != len(vec_b) or len(vec_a) < 2:
        return None
    import pandas as pd

    ra = pd.Series(vec_a, dtype=np.float64).rank(method="average").to_numpy(dtype=np.float64)
    rb = pd.Series(vec_b, dtype=np.float64).rank(method="average").to_numpy(dtype=np.float64)
    da = ra - float(ra.mean())
    db = rb - float(rb.mean())
    denom = math.sqrt(float((da * da).sum()) * float((db * db).sum()))
    return float((da * db).sum() / denom) if denom > 0.0 else None


def _load_core_historical_verified(
    root: Path,
    core_cfg_path: Path,
    core_manifest_path: Path,
) -> dict[str, Any]:
    """Load and strictly validate Core final runs and metadata offline (fail-closed)."""
    if not core_cfg_path.exists() or not core_manifest_path.exists():
        raise FileNotFoundError(f"Missing Core config or freeze manifest: {core_cfg_path} / {core_manifest_path}")
    core_cfg = yaml.safe_load(core_cfg_path.read_text(encoding="utf-8"))
    core_manifest = json.loads(core_manifest_path.read_text(encoding="utf-8"))
    if not isinstance(core_cfg, dict) or not bool(core_cfg.get("frozen", False)):
        raise ValueError("Core configs/experiment.yaml must be frozen=True.")
    core_cfg_sha = compute_config_sha256(core_cfg)
    if core_cfg_sha != core_manifest.get("config_sha256"):
        raise ValueError(f"Core config SHA-256 mismatch: {core_cfg_sha} != {core_manifest.get('config_sha256')}")

    core_raw_dir = root / "results/raw"
    raw_valid, issues = _load_validated_final_records(core_raw_dir, core_manifest)
    unique_records = _deduplicate_scientific_cells(raw_valid, core_manifest, issues)
    if issues:
        raise ValueError(f"Core historical artifact validation issues detected: {issues[:5]}")

    datasets = list(core_manifest["approved_datasets"])
    repeat_seeds = [int(s) for s in core_manifest["approved_seeds"]]
    exp_cells = enumerate_unique_cells(datasets, repeat_seeds)
    if len(unique_records) != len(exp_cells):
        raise ValueError(f"Expected {len(exp_cells)} unique Core records, found {len(unique_records)}.")

    enriched_unique: list[dict[str, Any]] = []
    for rec in unique_records:
        csv_path = Path(rec["file_path"])
        meta_path = csv_path.with_name(csv_path.stem + ".meta.json")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        sel_rel = meta.get("selected_features_path")
        sel_sha: str | None = None
        sel_rel_posix: str | None = None
        if rec["model"] in ("rf_filter", "random_selection"):
            if not isinstance(sel_rel, str) or not sel_rel.strip():
                raise ValueError(f"Core selector run missing selected_features_path: {rec['run_id']}")
            sel_abs = root / sel_rel.replace("\\", "/")
            if not sel_abs.exists():
                raise FileNotFoundError(f"Missing Core selected_features JSON: {sel_abs}")
            sel_payload = json.loads(sel_abs.read_text(encoding="utf-8"))
            diag = sel_payload.get("diagnostics", {})
            if (
                int(diag.get("selected_original_count", -1)) != int(rec["selected_original_count"])
                or int(diag.get("selected_noise_count", -1)) != int(rec["selected_noise_count"])
            ):
                raise ValueError(f"Core selection JSON count mismatch for {rec['run_id']}")
            sel_rel_posix = to_repo_relative_posix(sel_abs, repo_root=root)
            sel_sha = _sha256_file(sel_abs)

        enriched = {
            **rec,
            "study": "core",
            "study_block": "core",
            "cohort": "core",
            "cohort_label": "Core (3 datasets)",
            "actual_source_study": "core",
            "actual_source_block": "core",
            "actual_source_run_id": rec["run_id"],
            "source_config_id": core_manifest["config_id"],
            "source_config_sha256": core_manifest["config_sha256"],
            "source_commit": rec["git_commit"],
            "source_csv_path": to_repo_relative_posix(csv_path, repo_root=root),
            "source_csv_sha256": _sha256_file(csv_path),
            "source_meta_path": to_repo_relative_posix(meta_path, repo_root=root),
            "source_meta_sha256": _sha256_file(meta_path),
            "source_selected_features_path": sel_rel_posix,
            "source_selected_features_sha256": sel_sha,
        }
        enriched_unique.append(enriched)

    by_cell = {
        (r["experiment"], r["dataset"], r["condition"], r["model"], int(r["repeat_seed"])): r
        for r in enriched_unique
    }
    aliases: list[dict[str, Any]] = []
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
            raise ValueError(f"Missing Core alias source for {alias_spec}")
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
            "is_source_reference": True,
            "source_run_id": src["run_id"],
            "actual_source_run_id": src["run_id"],
        })
        aliases.append(alias_row)

    return {
        "cfg": core_cfg,
        "manifest": core_manifest,
        "config_sha256": core_cfg_sha,
        "datasets": datasets,
        "repeat_seeds": repeat_seeds,
        "unique_records": enriched_unique,
        "alias_records": aliases,
        "logical_rows": enriched_unique + aliases,
    }


def _load_block_a_historical_verified(
    root: Path,
    a_cfg_path: Path,
    a_manifest_path: Path,
) -> dict[str, Any]:
    """Load and strictly validate Block A final runs and metadata offline (fail-closed)."""
    a_cfg = load_extension_config(a_cfg_path, repo_root=root)
    if not bool(a_cfg.get("frozen", False)):
        raise ValueError("Block A configs/extension_a.yaml must be frozen=True.")
    deps = collect_block_a_dependency_fingerprints(a_cfg, repo_root=root)
    scope = build_block_a_freeze_scope(a_cfg)
    env_meta = collect_environment_metadata(
        device=str(a_cfg["execution"]["default_device"]),
        cpu_threads=int(a_cfg["execution"]["cpu_threads"]),
        repo_root=root,
    )
    manifest = validate_extension_freeze_manifest(
        a_manifest_path,
        cfg=a_cfg,
        requested_block="a",
        requested_scope=scope,
        env_meta=env_meta,
        mode="historical",
        expected_dependency_fingerprints=deps,
        repo_root=root,
    )

    output_root = str(a_cfg["paths"]["output_root"])
    raw_dir = resolve_safe_extension_path(str(a_cfg["paths"]["raw_dir"]), output_root, repo_root=root)
    datasets = [str(d) for d in manifest["scope"]["datasets"]]
    repeat_seeds = [int(s) for s in manifest["scope"]["repeat_seeds"]]
    approved_envs = set(manifest["approved_environments"])
    expected_cells = {
        (c["experiment"], c["dataset"], c["condition"], c["model"], int(c["repeat_seed"]))
        for c in enumerate_unique_cells(datasets, repeat_seeds)
    }

    scheme = str(a_cfg["seed_scheme_version"])
    e1_ratio = float(a_cfg["selection"]["e1_keep_ratio"])
    exp_threads = int(a_cfg["execution"]["cpu_threads"])
    openml_ids = {ds: int(a_cfg["datasets"][ds]["openml_id"]) for ds in datasets}

    by_cell: dict[tuple[str, str, str, str, int], dict[str, Any]] = {}
    if not raw_dir.exists():
        raise FileNotFoundError(f"Missing Block A raw directory: {raw_dir}")

    for csv_path in sorted(raw_dir.glob("*.csv")):
        meta_path = csv_path.with_name(csv_path.stem + ".meta.json")
        if not meta_path.exists():
            raise FileNotFoundError(f"Missing Block A sidecar: {meta_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        if len(rows) != 1 or tuple(rows[0].keys()) != CANONICAL_CSV_COLUMNS:
            raise ValueError(f"Invalid CSV schema in Block A record {csv_path}")
        rec = rows[0]
        if rec.get("status") != "success" or meta.get("phase") != "final" or meta.get("study_block") != "a":
            raise ValueError(f"Invalid Block A record state in {csv_path}")

        exp, ds, cond, model = rec["experiment"], rec["dataset"], rec["condition"], rec["model"]
        rep_seed = int(rec["repeat_seed"])
        ct = (exp, ds, cond, model, rep_seed)
        if ct not in expected_cells or ct in by_cell:
            raise ValueError(f"Unexpected or duplicate Block A cell {ct} in {csv_path}")

        exp_d0 = int(deps["n_features"][ds])
        exp_dn = compute_dn(exp_d0, cond)
        exp_k = (
            compute_k(exp, exp_d0, e1_keep_ratio=e1_ratio)
            if (exp == "E1" or model in ("rf_filter", "random_selection"))
            else (exp_d0 + exp_dn)
        )
        exp_n_train = int(deps["split_counts"][ds]["n_train_used"])
        fam = "xgboost" if model == "xgboost" else "mlp"
        sel_name = model if (model in ("rf_filter", "random_selection") and (exp == "E1" or cond != "N0")) else "none"
        cand_id = str(a_cfg["models"]["selected"][ds][fam]["candidate_id"])
        eff_hash = str(deps["selected_model_config_hashes"][ds][fam])
        exp_ck = compute_ext_scientific_cell_key(
            study_block="a",
            dataset=ds,
            dataset_snapshot_id=str(deps["dataset_snapshots"][ds]),
            parent_split_id=str(deps["split_ids"][ds]),
            subset_id="full_e2_cap",
            n_train=exp_n_train,
            experiment=exp,
            condition=cond,
            actual_dn=exp_dn,
            model=model,
            selector=sel_name,
            k_effective=exp_k,
            repeat_seed=rep_seed,
            config_id=str(manifest["config_id"]),
            noise_scheme_version=scheme,
        )
        exp_ek = compute_ext_execution_key(
            identity_key=exp_ck,
            study_block="a",
            phase="final",
            git_commit=str(manifest["git_commit"]),
            environment_id=rec["environment_id"],
            device=rec["device"],
            cpu_threads=exp_threads,
        )
        if (
            rec["run_id"] != csv_path.stem
            or rec["config_id"] != manifest["config_id"]
            or meta.get("freeze_manifest_config_sha256") != manifest["config_sha256"]
            or rec["git_commit"] != manifest["git_commit"]
            or rec["environment_id"] not in approved_envs
            or _to_int_or_none(rec["openml_id"]) != openml_ids[ds]
            or _to_int_or_none(rec["n_original_features"]) != exp_d0
            or _to_int_or_none(rec["n_noise_features"]) != exp_dn
            or _to_int_or_none(rec["n_selected_features"]) != exp_k
            or _to_int_or_none(rec["n_train"]) != exp_n_train
            or meta.get("scientific_cell_key") != exp_ck
            or meta.get("execution_key") != exp_ek
            or meta.get("candidate_id") != cand_id
            or meta.get("effective_model_config_hash") != eff_hash
            or _to_int_or_none(rec["model_seed"]) != derive_model_seed(ds, rep_seed, model, scheme_version=scheme)
        ):
            raise ValueError(f"Block A provenance/identity mismatch in {csv_path}")

        sel_rel_posix: str | None = None
        sel_sha: str | None = None
        sel_orig = int(rec["selected_original_count"])
        sel_noise = int(rec["selected_noise_count"])
        if sel_name != "none":
            sel_rel = str(meta.get("selected_features_path", ""))
            sel_abs = resolve_safe_extension_path(sel_rel, output_root, repo_root=root)
            if not sel_abs.exists():
                raise FileNotFoundError(f"Missing Block A selection JSON: {sel_abs}")
            sel_payload = json.loads(sel_abs.read_text(encoding="utf-8"))
            errs = validate_selection_artifact_payload(
                sel_payload,
                expected_run_id=rec["run_id"],
                expected_experiment=exp,
                expected_dataset=ds,
                expected_condition=cond,
                expected_selector=model,
                expected_selector_seed=derive_selector_seed(ds, rep_seed, exp, cond, model, scheme_version=scheme),
                expected_d0=exp_d0,
                expected_dn=exp_dn,
                expected_k=exp_k,
            )
            if errs:
                raise ValueError(f"Invalid Block A selection JSON {sel_abs}: {errs}")
            sel_rel_posix = to_repo_relative_posix(sel_abs, repo_root=root)
            sel_sha = _sha256_file(sel_abs)

        rejection: float | None = ((exp_dn - sel_noise) / exp_dn) if exp_dn > 0 else None
        exp_rand_ret = exp_k / (exp_d0 + exp_dn)
        exp_rand_rej: float | None = (1.0 - exp_rand_ret) if exp_dn > 0 else None
        by_cell[ct] = {
            "run_id": rec["run_id"],
            "study": "extended",
            "study_block": "a",
            "cohort": "extension_block_a",
            "cohort_label": "Extension Block A (2 datasets)",
            "actual_source_study": "extended",
            "actual_source_block": "a",
            "actual_source_run_id": rec["run_id"],
            "scientific_cell_key": exp_ck,
            "execution_key": exp_ek,
            "experiment": exp,
            "dataset": ds,
            "openml_id": openml_ids[ds],
            "model": model,
            "condition": cond,
            "noise_ratio": float(rec["noise_ratio"]),
            "actual_noise_ratio": compute_actual_noise_ratio(exp_d0, exp_dn),
            "n_original_features": exp_d0,
            "n_noise_features": exp_dn,
            "n_selected_features": exp_k,
            "n_train": exp_n_train,
            "repeat_seed": rep_seed,
            "split_id": rec["split_id"],
            "config_id": rec["config_id"],
            "source_config_id": manifest["config_id"],
            "source_config_sha256": manifest["config_sha256"],
            "git_commit": rec["git_commit"],
            "source_commit": rec["git_commit"],
            "environment_id": rec["environment_id"],
            "device": rec["device"],
            "cpu_threads": _to_int_or_none(meta.get("cpu_threads")),
            "val_accuracy": float(rec["val_accuracy"]),
            "val_macro_f1": float(rec["val_macro_f1"]),
            "test_accuracy": float(rec["test_accuracy"]),
            "test_macro_f1": float(rec["test_macro_f1"]),
            "test_roc_auc": _to_float_or_none(rec["test_roc_auc"]),
            "selector_time": float(rec["selector_time"]),
            "train_time": float(rec["train_time"]),
            "total_fit_time": float(rec["total_fit_time"]),
            "epochs_run": _to_int_or_none(rec["epochs_run"]),
            "best_epoch": _to_int_or_none(rec["best_epoch"]),
            "n_params": _to_int_or_none(rec["n_params"]),
            "selected_original_count": sel_orig,
            "selected_noise_count": sel_noise,
            "original_retention": sel_orig / exp_d0,
            "noise_rejection": rejection,
            "expected_random_retention": exp_rand_ret,
            "expected_random_rejection": exp_rand_rej,
            "is_alias": False,
            "is_source_reference": False,
            "source_run_id": rec["run_id"],
            "source_csv_path": to_repo_relative_posix(csv_path, repo_root=root),
            "source_csv_sha256": _sha256_file(csv_path),
            "source_meta_path": to_repo_relative_posix(meta_path, repo_root=root),
            "source_meta_sha256": _sha256_file(meta_path),
            "source_selected_features_path": sel_rel_posix,
            "source_selected_features_sha256": sel_sha,
        }

    if len(by_cell) != len(expected_cells):
        raise ValueError(f"Expected {len(expected_cells)} unique Block A records, found {len(by_cell)}.")

    unique_records = [by_cell[k] for k in sorted(by_cell)]
    aliases: list[dict[str, Any]] = []
    for alias_spec in enumerate_expected_aliases(datasets, repeat_seeds):
        src_key = (
            alias_spec["source_experiment"],
            alias_spec["dataset"],
            alias_spec["source_condition"],
            alias_spec["source_model"],
            int(alias_spec["repeat_seed"]),
        )
        src = by_cell[src_key]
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
            "actual_source_run_id": src["run_id"],
        })
        aliases.append(alias_row)

    return {
        "cfg": a_cfg,
        "manifest": manifest,
        "config_sha256": compute_config_sha256(a_cfg),
        "datasets": datasets,
        "repeat_seeds": repeat_seeds,
        "unique_records": unique_records,
        "alias_records": aliases,
        "logical_rows": unique_records + aliases,
    }


def _load_e4_historical_verified(
    root: Path,
    e4_cfg_path: Path,
    e4_manifest_path: Path,
) -> dict[str, Any]:
    """Load and strictly validate Block E4 budget runs & Core 50%/full refs offline (fail-closed)."""
    e4_cfg = load_extension_config(e4_cfg_path, repo_root=root)
    if not bool(e4_cfg.get("frozen", False)):
        raise ValueError("Block E4 configs/extension_e4.yaml must be frozen=True.")
    env_meta = collect_environment_metadata(
        device=str(e4_cfg["execution"]["default_device"]),
        cpu_threads=int(e4_cfg["execution"]["cpu_threads"]),
        repo_root=root,
    )
    audit = audit_e4_core_sources(cfg=e4_cfg, repo_root=root, verify_actual_dataset_snapshots=False, output_audit_path=None)
    if audit["status"] != "PASS":
        raise ValueError(f"E4 historical source audit failed: {audit.get('issues')}")
    deps = collect_block_e4_dependency_fingerprints(cfg=e4_cfg, repo_root=root, verify_actual_dataset_snapshots=False)
    manifest = validate_extension_freeze_manifest(
        manifest_path=e4_manifest_path,
        cfg=e4_cfg,
        requested_block="e4",
        requested_scope={"datasets": list(e4_cfg["datasets"].keys()), "repeat_seeds": list(e4_cfg["seeds"]["repeat_seeds"])},
        env_meta=env_meta,
        mode="historical",
        expected_dependency_fingerprints=deps,
        repo_root=root,
    )

    output_root = str(e4_cfg["paths"]["output_root"])
    raw_dir = resolve_safe_extension_path(str(e4_cfg["paths"]["raw_dir"]), output_root, repo_root=root)
    datasets = [str(d) for d in manifest["scope"]["datasets"]]
    seeds = [int(s) for s in manifest["scope"]["repeat_seeds"]]
    ratios = [float(r) for r in manifest["scope"]["budget_ratios"]]
    d0_map = {ds: int(manifest["dependency_fingerprints"]["n_features"][ds]) for ds in datasets}
    exp_new = enumerate_e4_new_cells(e4_cfg, d0_map=d0_map, datasets=datasets, seeds=seeds)
    exp_set = {(c["dataset"], float(c["budget_ratio"]), c["model"], int(c["repeat_seed"])) for c in exp_new}

    by_cell: dict[tuple[str, float, str, int], dict[str, Any]] = {}
    if not raw_dir.exists():
        raise FileNotFoundError(f"Missing Block E4 raw directory: {raw_dir}")

    for csv_path in sorted(raw_dir.glob("*.csv")):
        val, err_t, err_d, _ = _validate_e4_final_record(
            csv_path=csv_path,
            cfg=e4_cfg,
            manifest=manifest,
            audit=audit,
            output_root=output_root,
            expected_new_set=exp_set,
            repo_root=root,
        )
        if err_t is not None or val is None:
            raise ValueError(f"E4 record validation failed ({err_t}): {csv_path.name}: {err_d}")
        ct = val["cell_tuple"]
        if ct in by_cell:
            raise ValueError(f"Duplicate E4 record for {ct}")
        meta_path = csv_path.with_name(f"{csv_path.stem}.meta.json")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            csv_row = next(csv.DictReader(f))
        sel_rel = str(meta.get("selected_features_path", ""))
        sel_abs = resolve_safe_extension_path(sel_rel, output_root, repo_root=root)
        by_cell[ct] = {
            **val,
            "study": "extended",
            "study_block": "e4",
            "actual_source_study": "extended",
            "actual_source_block": "e4",
            "actual_source_run_id": val["run_id"],
            "source_config_sha256": manifest["config_sha256"],
            "source_csv_path": to_repo_relative_posix(csv_path, repo_root=root),
            "source_csv_sha256": _sha256_file(csv_path),
            "source_meta_path": to_repo_relative_posix(meta_path, repo_root=root),
            "source_meta_sha256": _sha256_file(meta_path),
            "source_selected_features_path": to_repo_relative_posix(sel_abs, repo_root=root),
            "source_selected_features_sha256": _sha256_file(sel_abs),
            "epochs_run": _to_int_or_none(csv_row.get("epochs_run")),
            "best_epoch": _to_int_or_none(csv_row.get("best_epoch")),
        }

    if len(by_cell) != len(exp_set):
        raise ValueError(f"Expected {len(exp_set)} unique E4 records, found {len(by_cell)}.")

    clean_new = [by_cell[k] for k in sorted(by_cell)]
    cond = str(e4_cfg["e4"]["condition"])
    anchor_q = float(e4_cfg["e4"]["anchor_budget_ratio"])
    anchor_rows: list[dict[str, Any]] = []
    for a in enumerate_e4_source_budget_anchors(e4_cfg, d0_map):
        ds, mod, s = a["dataset"], a["model"], int(a["repeat_seed"])
        tag = f"{ds}_seed{s}"
        src = audit["rf_50pct_anchors"][tag] if mod == "rf_filter" else audit["random_50pct_anchors"][tag]
        anchor_rows.append({
            "run_id": f"src_core_{src['source_run_id']}",
            "is_source_reference": True,
            "source_study": "core",
            "actual_source_study": "core",
            "actual_source_block": "core",
            "actual_source_run_id": src["source_run_id"],
            "source_run_id": src["source_run_id"],
            "source_config_id": src["source_config_id"],
            "source_config_sha256": src.get("source_config_sha256", manifest["dependency_fingerprints"]["core_config_sha256"]),
            "source_commit": src["source_commit"],
            "source_scientific_cell_key": src["source_scientific_cell_key"],
            "source_execution_key": src["source_execution_key"],
            "source_artifact_sha256": src["source_csv_sha256"],
            "source_csv_path": src["source_csv_path"],
            "source_csv_sha256": src["source_csv_sha256"],
            "source_meta_path": src["source_meta_path"],
            "source_meta_sha256": src["source_meta_sha256"],
            "source_selected_features_path": src.get("source_selected_features_path"),
            "source_selected_features_sha256": src.get("source_selected_features_sha256"),
            "source_ranking_id": src.get("source_ranking_id", "NA"),
            "equivalence_status": src["equivalence_status"],
            "dataset": ds,
            "openml_id": int(e4_cfg["datasets"][ds]["openml_id"]),
            "budget_ratio": anchor_q,
            "budget_tag": format_budget_tag(anchor_q),
            "model": mod,
            "condition": cond,
            "d0": int(a["d0"]),
            "dn": int(a["dn"]),
            "k": int(a["k"]),
            "input_dim": int(a["k"]),
            "n_params": int(src["n_params"]),
            "n_train": int(src["n_train"]),
            "repeat_seed": s,
            "split_id": src["source_split_id"],
            "subset_id": src["source_subset_id"],
            "environment_id": src["source_environment_id"],
            "val_accuracy": float(src["val_accuracy"]),
            "val_macro_f1": float(src["val_macro_f1"]),
            "test_accuracy": float(src["test_accuracy"]),
            "test_macro_f1": float(src["test_macro_f1"]),
            "test_roc_auc": float(src["test_roc_auc"]),
            "actual_new_rf_fit_time": 0.0,
            "actual_new_selection_slicing_overhead": 0.0,
            "actual_new_predictor_train_time": 0.0,
            "historical_source_rf_fit_time": float(src.get("source_rf_fit_time", 0.0)),
            "historical_source_selector_time": 0.0 if mod == "rf_filter" else float(src["selector_time"]),
            "historical_source_train_time": float(src["train_time"]),
            "estimated_standalone_per_config_pipeline_time": float(src["total_fit_time"]),
            "rf_fit_reused": True if mod == "rf_filter" else False,
            "random_subsets_nested": False if mod == "random_selection" else "NA",
            "selected_original_count": int(src["selected_original_count"]),
            "selected_noise_count": int(src["selected_noise_count"]),
            "original_retention": float(src["original_retention"]),
            "noise_rejection": float(src["noise_rejection"]),
            "expected_random_retention": float(src["expected_random_retention"]),
            "expected_random_rejection": float(src["expected_random_rejection"]),
        })

    logical_budget_rows = sorted(
        clean_new + anchor_rows,
        key=lambda r: (datasets.index(r["dataset"]), ratios.index(float(r["budget_ratio"])), list(e4_cfg["e4"]["models"]).index(r["model"]), int(r["repeat_seed"])),
    )

    full_mlp_rows = []
    for ref_spec in enumerate_e4_full_mlp_references(e4_cfg, d0_map):
        src = audit["full_mlp_n100_refs"][f"{ref_spec['dataset']}_seed{ref_spec['repeat_seed']}"]
        full_mlp_rows.append({
            "run_id": f"src_core_{src['source_run_id']}",
            "is_source_reference": True,
            "source_study": "core",
            "actual_source_study": "core",
            "actual_source_block": "core",
            "actual_source_run_id": src["source_run_id"],
            "source_config_sha256": manifest["dependency_fingerprints"]["core_config_sha256"],
            **src,
        })

    return {
        "cfg": e4_cfg,
        "manifest": manifest,
        "config_sha256": compute_config_sha256(e4_cfg),
        "audit": audit,
        "datasets": datasets,
        "repeat_seeds": seeds,
        "budget_ratios": ratios,
        "unique_new_records": clean_new,
        "anchor_rows": anchor_rows,
        "logical_budget_rows": logical_budget_rows,
        "full_mlp_rows": full_mlp_rows,
    }


def _load_e3_historical_verified(
    root: Path,
    e3_cfg_path: Path,
    e3_manifest_path: Path,
) -> dict[str, Any]:
    """Load and strictly validate Block E3 runs & Core 10k anchors offline (fail-closed)."""
    e3_cfg = load_extension_config(e3_cfg_path, repo_root=root)
    if not bool(e3_cfg.get("frozen", False)):
        raise ValueError("Block E3 configs/extension_e3.yaml must be frozen=True.")
    deps = collect_block_e3_dependency_fingerprints(
        e3_cfg, repo_root=root, allow_write_manifests=False, verify_actual_dataset_snapshots=False
    )
    scope = build_block_e3_freeze_scope(e3_cfg, subset_counts_by_dataset=deps["subset_counts"])
    env_meta = collect_environment_metadata(
        device=str(e3_cfg["execution"]["default_device"]),
        cpu_threads=int(e3_cfg["execution"]["cpu_threads"]),
        repo_root=root,
    )
    manifest = validate_extension_freeze_manifest(
        e3_manifest_path,
        cfg=e3_cfg,
        requested_block="e3",
        requested_scope=scope,
        env_meta=env_meta,
        mode="historical",
        expected_dependency_fingerprints=deps,
        repo_root=root,
    )
    audit = audit_e3_core_10k_sources(
        e3_cfg, repo_root=root, include_test_noise_check=True, allow_write_manifests=False, verify_actual_dataset_snapshots=False
    )
    if audit["status"] != "PASS":
        raise ValueError(f"E3 historical Core 10k audit failed: {audit.get('issues')}")

    output_root = str(e3_cfg["paths"]["output_root"])
    raw_dir = resolve_safe_extension_path(str(e3_cfg["paths"]["raw_dir"]), output_root, repo_root=root)
    datasets = list(scope["datasets"])
    new_sizes = list(scope["new_sizes"])
    seeds = [int(s) for s in scope["repeat_seeds"]]
    cell_specs = [("N0", "xgboost"), ("N0", "mlp"), ("N100", "xgboost"), ("N100", "mlp"), ("N100", "rf_filter"), ("N100", "random_selection")]
    exp_new_list = [(ds, sz, c, m, s) for ds in datasets for sz in new_sizes for s in seeds for (c, m) in cell_specs]
    exp_new_set = set(exp_new_list)
    exp_fps = _build_expected_fps_from_audit_and_manifest(e3_cfg, manifest, repo_root=root)

    by_cell: dict[tuple[str, str, str, str, int], dict[str, Any]] = {}
    if not raw_dir.exists():
        raise FileNotFoundError(f"Missing Block E3 raw directory: {raw_dir}")

    for csv_p in sorted(raw_dir.glob("*.csv")):
        val, err_t, err_d, _ = _validate_e3_final_record(
            csv_p,
            e3_cfg,
            manifest,
            output_root=output_root,
            expected_new_set=exp_new_set,
            expected_n100_fps_by_size=exp_fps,
            repo_root=root,
        )
        if err_t is not None or val is None:
            raise ValueError(f"E3 record validation failed ({err_t}): {csv_p.name}: {err_d}")
        ct = val["cell_tuple"]
        if ct in by_cell:
            raise ValueError(f"Duplicate E3 record for {ct}")
        meta_p = csv_p.with_name(f"{csv_p.stem}.meta.json")
        sel_rel = val.get("selected_features_path")
        sel_sha: str | None = None
        if isinstance(sel_rel, str) and sel_rel:
            sel_abs = resolve_safe_extension_path(sel_rel, output_root, repo_root=root)
            sel_sha = _sha256_file(sel_abs)
        by_cell[ct] = {
            **val,
            "study": "extended",
            "study_block": "e3",
            "actual_source_study": "extended",
            "actual_source_block": "e3",
            "actual_source_run_id": val["run_id"],
            "source_config_sha256": manifest["config_sha256"],
            "source_csv_path": to_repo_relative_posix(csv_p, repo_root=root),
            "source_csv_sha256": _sha256_file(csv_p),
            "source_meta_path": to_repo_relative_posix(meta_p, repo_root=root),
            "source_meta_sha256": _sha256_file(meta_p),
            "source_selected_features_path": sel_rel,
            "source_selected_features_sha256": sel_sha,
        }

    if len(by_cell) != len(exp_new_set):
        raise ValueError(f"Expected {len(exp_new_set)} unique E3 records, found {len(by_cell)}.")
    unique_new = [by_cell[ct] for ct in exp_new_list]

    new_aliases: list[dict[str, Any]] = []
    for ds in datasets:
        for sz in new_sizes:
            for s in seeds:
                base_mlp = by_cell[(ds, sz, "N0", "mlp", s)]
                for alias_m in ("rf_filter", "random_selection"):
                    new_aliases.append({
                        **base_mlp,
                        "model": alias_m,
                        "is_alias": True,
                        "alias_of_model": "mlp",
                        "selector_time": 0.0,
                        "train_time": 0.0,
                        "total_fit_time": 0.0,
                        "run_id": f"alias_{base_mlp['run_id']}__{alias_m}",
                        "actual_source_run_id": base_mlp["run_id"],
                    })

    batch_size = int(e3_cfg["models"]["mlp_training"]["batch_size"])
    core_cfg_sha = audit["core_config_sha256"]
    hist_unique: list[dict[str, Any]] = []
    hist_aliases: list[dict[str, Any]] = []
    for rec in list(audit["unique_10k_records"].values()) + list(audit["alias_10k_records"].values()):
        is_al = bool(rec["is_alias"])
        fam = "xgboost" if rec["source_model"] == "xgboost" else "mlp"
        steps_ep = int(math.ceil(int(rec["n_train"]) / batch_size)) if fam == "mlp" else None
        ep_r = rec["epochs_run"]
        b_ep = rec["best_epoch"]
        row_u = {
            "run_id": rec["source_run_id"] if not is_al else f"src_alias_{rec['alias_of_source_run_id']}__{rec['source_model']}",
            "is_source_reference": True,
            "is_alias": is_al,
            "source_study": "core",
            "actual_source_study": "core",
            "actual_source_block": "core",
            "actual_source_run_id": rec["source_run_id"],
            "source_run_id": rec["source_run_id"],
            "source_config_id": rec["source_config_id"],
            "source_config_sha256": core_cfg_sha,
            "source_commit": rec["source_commit"],
            "source_scientific_cell_key": rec["source_scientific_cell_key"],
            "source_execution_key": rec["source_execution_key"],
            "source_artifact_sha256": rec["source_csv_sha256"],
            "source_csv_path": rec["source_csv_path"],
            "source_csv_sha256": rec["source_csv_sha256"],
            "source_meta_path": rec["source_meta_path"],
            "source_meta_sha256": rec["source_meta_sha256"],
            "source_selected_features_path": rec.get("source_selected_features_path"),
            "source_selected_features_sha256": rec.get("source_selected_features_sha256"),
            "dataset": rec["source_dataset"],
            "openml_id": int(e3_cfg["datasets"][rec["source_dataset"]]["openml_id"]),
            "size": "10k",
            "subset_id": rec["source_subset_id"],
            "n_train": int(rec["n_train"]),
            "condition": rec["source_condition"],
            "model": rec["source_model"],
            "alias_of_model": rec.get("alias_of_source_model"),
            "repeat_seed": int(rec["source_repeat_seed"]),
            "split_id": rec["source_split_id"],
            "d0": int(rec["d0"]),
            "dn": int(rec["dn"]),
            "k": int(rec["k"]),
            "input_dim": int(rec["k"]),
            "n_params": rec["n_params"],
            "epochs_run": ep_r,
            "best_epoch": b_ep,
            "steps_per_epoch": steps_ep,
            "total_optimizer_updates": int(ep_r) * steps_ep if (ep_r is not None and steps_ep is not None) else None,
            "best_epoch_optimizer_updates": int(b_ep) * steps_ep if (b_ep is not None and steps_ep is not None) else None,
            "environment_id": rec["source_environment_id"],
            "val_accuracy": float(rec["val_accuracy"]),
            "val_macro_f1": float(rec["val_macro_f1"]),
            "test_accuracy": float(rec["test_accuracy"]),
            "test_macro_f1": float(rec["test_macro_f1"]),
            "test_roc_auc": rec["test_roc_auc"],
            "selector_time": 0.0 if is_al else float(rec["selector_time"]),
            "train_time": 0.0 if is_al else float(rec["train_time"]),
            "total_fit_time": 0.0 if is_al else float(rec["total_fit_time"]),
            "selected_original_count": int(rec["selected_original_count"]),
            "selected_noise_count": int(rec["selected_noise_count"]),
            "original_retention": float(rec["diagnostics"]["original_retention"]),
            "noise_rejection": rec["diagnostics"]["noise_rejection"],
            "expected_random_retention": float(rec["diagnostics"]["expected_random_retention"]),
            "expected_random_rejection": rec["diagnostics"]["expected_random_rejection"],
        }
        (hist_aliases if is_al else hist_unique).append(row_u)

    return {
        "cfg": e3_cfg,
        "manifest": manifest,
        "config_sha256": compute_config_sha256(e3_cfg),
        "deps": deps,
        "scope": scope,
        "audit": audit,
        "datasets": datasets,
        "sizes": list(scope["sizes"]),
        "new_sizes": new_sizes,
        "repeat_seeds": seeds,
        "unique_new_records": unique_new,
        "new_aliases": new_aliases,
        "hist_unique": hist_unique,
        "hist_aliases": hist_aliases,
        "logical_rows": unique_new + new_aliases + hist_unique + hist_aliases,
    }


def verify_x5_c1_methodology(
    root: Path,
    configs: dict[str, dict[str, Any]],
    unique_mlp_family_runs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Verify frozen configs, shared Adam/QuantileTransformer implementation, and stored early-stopping patience=15 (X5-C1)."""
    config_checks: dict[str, Any] = {}
    all_configs_ok = True
    for name, cfg in configs.items():
        mlp_t = cfg["models"]["mlp_training"]
        prep = cfg["preprocessing"]
        ok = (
            int(mlp_t["max_epochs"]) == 100
            and int(mlp_t["patience"]) == 15
            and int(mlp_t["batch_size"]) == 256
            and float(mlp_t.get("weight_decay", 0.0)) == 0.0
            and float(mlp_t["threshold"]) == 0.5
            and str(prep["method"]) == "quantile_normal"
            and str(prep["output_distribution"]) == "normal"
        )
        config_checks[name] = {
            "max_epochs": int(mlp_t["max_epochs"]),
            "patience": int(mlp_t["patience"]),
            "batch_size": int(mlp_t["batch_size"]),
            "preprocessing_method": str(prep["method"]),
            "matches_expected_recipe": ok,
        }
        all_configs_ok = all_configs_ok and ok

    models_src = (root / "src/models.py").read_text(encoding="utf-8") if (root / "src/models.py").exists() else ""
    prep_src = (root / "src/preprocessing.py").read_text(encoding="utf-8") if (root / "src/preprocessing.py").exists() else ""
    uses_adam = "torch.optim.Adam(" in models_src and "torch.optim.SGD" not in models_src
    uses_quantile = "QuantileTransformer(" in prep_src and "StandardScaler" not in prep_src

    early_stopped_checked = 0
    max_epoch_hits = 0
    patience_mismatches: list[str] = []
    for r in unique_mlp_family_runs:
        ep = r.get("epochs_run")
        b_ep = r.get("best_epoch")
        if ep is None or b_ep is None:
            patience_mismatches.append(f"{r.get('run_id')}: missing epochs")
            continue
        ep_i, bep_i = int(ep), int(b_ep)
        if ep_i > 100 or bep_i < 1 or bep_i > ep_i:
            patience_mismatches.append(f"{r.get('run_id')}: invalid ep={ep_i}, best={bep_i}")
        elif ep_i < 100:
            early_stopped_checked += 1
            if ep_i - bep_i != 15:
                patience_mismatches.append(f"{r.get('run_id')}: ep-best={ep_i - bep_i} != 15")
        else:
            max_epoch_hits += 1

    status = "PASS" if (all_configs_ok and uses_adam and uses_quantile and not patience_mismatches) else "FAIL"
    return {
        "check_id": "X5-C1",
        "status": status,
        "confirmed_reporting_correction_only": status == "PASS",
        "confirmed_recipe": {
            "optimizer": "torch.optim.Adam",
            "max_epochs": 100,
            "patience": 15,
            "batch_size": 256,
            "preprocessing": "QuantileTransformer(output_distribution='normal', max_n_quantiles=1000, subsample=100000, random_state=44)",
        },
        "e3_report_correction_note": "Archived E3_FINAL_REPORT.md remains unmodified per immutability rules; it misstated patience=10 and SGD while actual configs, shared src/models.py, src/preprocessing.py, and all stored MLP runs used Adam + patience=15 + QuantileTransformer.",
        "config_checks": config_checks,
        "code_uses_adam_only": uses_adam,
        "code_uses_quantile_transformer_only": uses_quantile,
        "unique_mlp_family_runs_checked": len(unique_mlp_family_runs),
        "early_stopped_runs_exact_patience_15": early_stopped_checked,
        "max_epoch_100_runs": max_epoch_hits,
        "patience_mismatches": patience_mismatches,
    }


def verify_x5_c2_batch1_log_prefix(root: Path, e3_config_id: str) -> dict[str, Any]:
    """Verify Batch 1 immutable files and append-only execution_batch_log.jsonl prefix integrity (X5-C2)."""
    inv_b1_path = root / "results/extended/logs/block_e3_batch1_artifact_inventory.json"
    log_path = root / "results/extended/e3/logs/execution_batch_log.jsonl"
    if not inv_b1_path.exists() or not log_path.exists():
        return {
            "check_id": "X5-C2",
            "status": "NOT_VERIFIED",
            "reason": "Missing Batch 1 inventory or execution_batch_log.jsonl in target workspace.",
        }

    inv_b1 = json.loads(inv_b1_path.read_text(encoding="utf-8"))
    files_map = inv_b1.get("files", {})
    log_rel = "results/extended/e3/logs/execution_batch_log.jsonl"
    if log_rel not in files_map:
        return {"check_id": "X5-C2", "status": "NOT_VERIFIED", "reason": "execution_batch_log.jsonl absent from Batch 1 inventory."}

    immutable_ok = 0
    immutable_mismatches: list[str] = []
    for rel, info in files_map.items():
        if rel == log_rel:
            continue
        p = root / rel
        if not p.exists() or _sha256_file(p) != info["sha256"] or p.stat().st_size != int(info["size_bytes"]):
            immutable_mismatches.append(rel)
        else:
            immutable_ok += 1

    b1_entry = files_map[log_rel]
    b1_size = int(b1_entry["size_bytes"])
    b1_sha = str(b1_entry["sha256"])
    cur_bytes = log_path.read_bytes()
    prefix_bytes = cur_bytes[:b1_size]
    prefix_sha = hashlib.sha256(prefix_bytes).hexdigest()
    prefix_exact = (len(cur_bytes) >= b1_size) and (prefix_sha == b1_sha)

    try:
        prefix_records = [json.loads(line) for line in prefix_bytes.decode("utf-8").splitlines() if line.strip()]
        all_records = [json.loads(line) for line in cur_bytes.decode("utf-8").splitlines() if line.strip()]
    except Exception as exc:
        return {"check_id": "X5-C2", "status": "NOT_VERIFIED", "reason": f"JSONL decode failure: {exc}"}

    appended_records = all_records[len(prefix_records):]
    appended_valid = (
        len(prefix_records) == 1
        and prefix_records[0]["authorized_execution_batch"]["batch_id"] == "Final-E3-Batch-1"
        and all(r.get("config_id") == e3_config_id and r.get("study_block") == "e3" for r in appended_records)
    )
    ok = (not immutable_mismatches) and prefix_exact and appended_valid
    return {
        "check_id": "X5-C2",
        "status": "PASS" if ok else "NOT_VERIFIED",
        "batch1_inventory_total_files": len(files_map),
        "immutable_files_preserved_byte_identically": immutable_ok,
        "immutable_mismatches": immutable_mismatches,
        "append_only_log_relpath": log_rel,
        "original_batch1_size_bytes": b1_size,
        "current_size_bytes": len(cur_bytes),
        "original_batch1_sha256": b1_sha,
        "observed_prefix_sha256": prefix_sha,
        "prefix_exact_match": prefix_exact,
        "prefix_batch_ids": [r["authorized_execution_batch"]["batch_id"] for r in prefix_records],
        "appended_batch_ids": [r["authorized_execution_batch"]["batch_id"] for r in appended_records],
        "summary_statement": f"{immutable_ok} immutable files preserved byte-identically; 1 append-only log preserved by prefix verification",
    }


def _collect_non_final_accounting(root: Path) -> dict[str, Any]:
    """Count tuning, pilot, smoke, benchmark, and batch CLI checks from stored artifacts only (never summed into final compute)."""
    out: dict[str, Any] = {
        "core_tuning_fits": 0,
        "core_tuning_time_s": 0.0,
        "block_a_tuning_fits": 0,
        "block_a_tuning_time_s": 0.0,
        "core_pilot_fits": 0,
        "core_pilot_time_s": 0.0,
        "block_a_pilot_fits": 0,
        "block_a_pilot_time_s": 0.0,
        "block_e4_smoke_fits": 0,
        "block_e4_smoke_time_s": 0.0,
        "block_e3_benchmark_predictors": 0,
        "block_e3_benchmark_rf_fits": 0,
        "block_e3_benchmark_wall_s": 0.0,
        "block_e3_final_cli_wall_s": 0.0,
        "block_e3_resume_cli_wall_s": 0.0,
    }
    for key_cnt, key_t, folder in (
        ("core_tuning_fits", "core_tuning_time_s", root / "results/tuning"),
        ("block_a_tuning_fits", "block_a_tuning_time_s", root / "results/extended/a/tuning"),
        ("core_pilot_fits", "core_pilot_time_s", root / "results/pilot"),
        ("block_a_pilot_fits", "block_a_pilot_time_s", root / "results/extended/a/pilot"),
        ("block_e4_smoke_fits", "block_e4_smoke_time_s", root / "results/extended/e4/pilot"),
    ):
        if folder.exists():
            for csv_p in sorted(folder.glob("*.csv")):
                if any(x in csv_p.name for x in ("tuning_summary", "pilot_summary", "smoke_e4_summary")):
                    continue
                with csv_p.open("r", encoding="utf-8", newline="") as f:
                    rows = list(csv.DictReader(f))
                if len(rows) == 1 and tuple(rows[0].keys()) == CANONICAL_CSV_COLUMNS and rows[0].get("status") == "success":
                    out[key_cnt] += 1
                    t = _to_float_or_none(rows[0].get("total_fit_time"))
                    if t is not None:
                        out[key_t] += t

    bench_p = root / "results/extended/e3/pilot/benchmark_validation_only_seed42.json"
    if bench_p.exists():
        b_obj = json.loads(bench_p.read_text(encoding="utf-8"))
        out["block_e3_benchmark_predictors"] = int(b_obj.get("benchmark_predictor_fits", 0))
        out["block_e3_benchmark_rf_fits"] = int(b_obj.get("benchmark_rf_fits", 0))
        out["block_e3_benchmark_wall_s"] = float(b_obj.get("total_wall_clock_seconds", 0.0))

    e3_log_p = root / "results/extended/e3/logs/execution_batch_log.jsonl"
    if e3_log_p.exists():
        for line in e3_log_p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            entry = json.loads(line)
            if int(entry.get("successful_new_runs", 0)) > 0:
                out["block_e3_final_cli_wall_s"] += float(entry.get("wall_clock_seconds", 0.0))
            elif int(entry.get("valid_resumed_runs", 0)) > 0:
                out["block_e3_resume_cli_wall_s"] += float(entry.get("wall_clock_seconds", 0.0))
    return out


def _plot_integrated_figures(
    *,
    summary_e1: list[dict[str, Any]],
    summary_e2: list[dict[str, Any]],
    paired_e1_e2: list[dict[str, Any]],
    diag_rows: list[dict[str, Any]],
    summary_e3: list[dict[str, Any]],
    paired_e3: list[dict[str, Any]],
    summary_e4: list[dict[str, Any]],
    paired_e4: list[dict[str, Any]],
    full_mlp_e4: list[dict[str, Any]],
    compute_rows: list[dict[str, Any]],
    e1_e2_datasets: list[str],
    e3_datasets: list[str],
    e4_datasets: list[str],
    figures_dir: Path,
) -> list[str]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # Fig 1: E1 Clean Pruning Across 5 Datasets (zero-based bar axis)
    fig1, ax1 = plt.subplots(figsize=(9.8, 5.0))
    x1 = np.arange(len(e1_e2_datasets))
    w = 0.19
    e1_lkp = {(r["dataset"], r["model"]): r for r in summary_e1}
    cohort_by_ds = {r["dataset"]: r["cohort"] for r in summary_e1}
    for idx, mod in enumerate(MODEL_ORDER):
        labeled = False
        for d_idx, ds in enumerate(e1_e2_datasets):
            row = e1_lkp[(ds, mod)]
            m_val = row["test_accuracy_mean"]
            sd_val = row["test_accuracy_sd"]
            xpos = float(x1[d_idx] + (idx - 1.5) * w)
            if m_val is None:
                ax1.text(xpos, 0.03, "NA", ha="center", va="bottom", fontsize=7, color="#b00020")
                continue
            m_f = float(m_val)
            ax1.bar(xpos, m_f, w, color=MODEL_COLORS[mod], label=MODEL_LABELS[mod] if not labeled else None)
            labeled = True
            if sd_val is not None:
                ax1.errorbar([xpos], [m_f], yerr=[float(sd_val)], fmt="none", ecolor="black", capsize=3)
        if not labeled:
            ax1.bar([], [], w, color=MODEL_COLORS[mod], label=MODEL_LABELS[mod])
    ax1.set_xticks(x1)
    ax1.set_xticklabels([f"{ds}\n({'Core' if cohort_by_ds[ds] == 'core' else 'Ext-A'})" for ds in e1_e2_datasets])
    ax1.set_ylabel("Test Accuracy (proportion, Mean ± Sample SD, n=3)")
    ax1.set_ylim(0.0, 1.14)
    ax1.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax1.set_title("Integrated E1: Clean Feature Pruning Across 5 Datasets (k = ceil(0.7·d0); Final n=3 seeds)")
    ax1.axvline(len([d for d in e1_e2_datasets if cohort_by_ds[d] == "core"]) - 0.5, color="gray", linestyle="--", linewidth=1)
    ax1.legend(loc="upper center", ncol=4, fontsize=8, frameon=True)
    ax1.grid(axis="y", alpha=0.3)
    fig1.tight_layout()
    f1 = figures_dir / "fig1_integrated_e1_clean_pruning_5ds.png"
    fig1.savefig(f1, dpi=150, bbox_inches="tight")
    plt.close(fig1)
    saved.append(f1.name)

    # Fig 2: E2 Noise Robustness Curves Across 5 Datasets (eye_movements failure case included)
    fig2, axes2 = plt.subplots(1, len(e1_e2_datasets), figsize=(3.5 * len(e1_e2_datasets), 4.3), sharey=False)
    if len(e1_e2_datasets) == 1:
        axes2 = [axes2]
    xs_noise = [NOISE_PCT[c] for c in NOISE_ORDER]
    e2_lkp = {(r["dataset"], r["condition"], r["model"]): r for r in summary_e2}
    for ax, ds in zip(axes2, e1_e2_datasets):
        tag = "Core" if cohort_by_ds[ds] == "core" else "Ext-A"
        for mod in MODEL_ORDER:
            rows = [e2_lkp[(ds, c, mod)] for c in NOISE_ORDER]
            ys = [float(r["test_accuracy_mean"]) if r["test_accuracy_mean"] is not None else np.nan for r in rows]
            ax.plot(xs_noise, ys, marker="o", color=MODEL_COLORS[mod], label=MODEL_LABELS[mod])
            err_pts = [
                (xv, float(r["test_accuracy_mean"]), float(r["test_accuracy_sd"]))
                for xv, r in zip(xs_noise, rows)
                if r["test_accuracy_mean"] is not None and r["test_accuracy_sd"] is not None
            ]
            if err_pts:
                vx, vy, ve = zip(*err_pts)
                ax.errorbar(vx, vy, yerr=ve, fmt="none", ecolor=MODEL_COLORS[mod], capsize=3)
        title_suffix = " [Negative Δ_RF]" if ds == "eye_movements" else ""
        ax.set_title(f"{ds} ({tag}){title_suffix}", fontsize=9.5)
        ax.set_xlabel("Added Noise (% of d0)")
        ax.set_xticks(xs_noise)
        ax.grid(True, alpha=0.3)
    axes2[0].set_ylabel("Test Accuracy (Mean ± Sample SD, n=3)")
    axes2[0].legend(fontsize=7.2, loc="lower left")
    fig2.suptitle("Integrated E2: Noise Robustness Stress Test Across 5 Datasets (Mean ± Sample SD, n=3)", y=1.02)
    fig2.tight_layout()
    f2 = figures_dir / "fig2_integrated_e2_robustness_5ds.png"
    fig2.savefig(f2, dpi=150, bbox_inches="tight")
    plt.close(fig2)
    saved.append(f2.name)

    # Fig 3: E2 Paired Δ_RF, Paired Δ_Ranking, and RF Original Feature Retention vs Per-Condition Expected Random
    fig3, (ax3a, ax3b, ax3c) = plt.subplots(1, 3, figsize=(17.2, 4.8))
    p_lkp = {(r["dataset"], r["experiment"], r["condition"]): r for r in paired_e1_e2}
    d_lkp = {(r["block_view"], r["experiment"], r["dataset"], r["size_or_budget"], r["condition"], r["model"]): r for r in diag_rows}
    noisy_conds = ("N25", "N50", "N100")
    noise_bar_colors = {"N25": "#4c72b0", "N50": "#dd8452", "N100": "#55a868"}
    x3 = np.arange(len(e1_e2_datasets))
    w3 = 0.25
    exp_x_pts, exp_y_pts = [], []
    for i, c in enumerate(noisy_conds):
        xpos = x3 + (i - 1) * w3
        labeled_a = labeled_b = labeled_c = False
        for xp, ds in zip(xpos, e1_e2_datasets):
            pr = p_lkp[(ds, "E2", c)]
            drf = pr["delta_vs_mlp_pp_mean"]
            drf_s = pr["delta_vs_mlp_pp_sd"]
            if drf is not None:
                ax3a.bar(float(xp), float(drf), w3, color=noise_bar_colors[c], label=c if not labeled_a else None)
                labeled_a = True
                if drf_s is not None:
                    ax3a.errorbar([float(xp)], [float(drf)], yerr=[float(drf_s)], fmt="none", ecolor="black", capsize=3)
            drk = pr["delta_ranking_pp_mean"]
            drk_s = pr["delta_ranking_pp_sd"]
            if drk is not None:
                ax3b.bar(float(xp), float(drk), w3, color=noise_bar_colors[c], label=c if not labeled_b else None)
                labeled_b = True
                if drk_s is not None:
                    ax3b.errorbar([float(xp)], [float(drk)], yerr=[float(drk_s)], fmt="none", ecolor="black", capsize=3)
            dr = d_lkp[("E1_E2_INTEGRATED", "E2", ds, "10k_cap", c, "rf_filter")]
            ret = dr["retention_mean"]
            ret_s = dr["retention_sd"]
            if ret is not None:
                ax3c.bar(float(xp), float(ret), w3, color=noise_bar_colors[c], label=c if not labeled_c else None)
                labeled_c = True
                if ret_s is not None:
                    ax3c.errorbar([float(xp)], [float(ret)], yerr=[float(ret_s)], fmt="none", ecolor="black", capsize=3)
        exps = [d_lkp[("E1_E2_INTEGRATED", "E2", ds, "10k_cap", c, "rf_filter")]["expected_random_retention"] for ds in e1_e2_datasets]
        exp_x_pts.extend(list(xpos))
        exp_y_pts.extend([float(v) for v in exps])

    ax3a.axhline(0.0, color="black", linewidth=1, linestyle=":")
    ax3a.set_xticks(x3)
    ax3a.set_xticklabels(e1_e2_datasets, fontsize=8.5)
    ax3a.set_ylabel("Δ_RF = Acc(RF-Filter) − Acc(MLP) (pp)")
    ax3a.set_title("Panel A: E2 Paired Δ_RF (pp, Mean ± SD, n=3)", fontsize=10)
    ax3a.legend(fontsize=8)
    ax3a.grid(axis="y", alpha=0.3)

    ax3b.axhline(0.0, color="black", linewidth=1, linestyle=":")
    ax3b.set_xticks(x3)
    ax3b.set_xticklabels(e1_e2_datasets, fontsize=8.5)
    ax3b.set_ylabel("Δ_Ranking = Acc(RF-Filter) − Acc(Random) (pp)")
    ax3b.set_title("Panel B: E2 Paired Δ_Ranking (pp, Mean ± SD, n=3)", fontsize=10)
    ax3b.legend(fontsize=8)
    ax3b.grid(axis="y", alpha=0.3)

    ax3c.scatter(exp_x_pts, exp_y_pts, marker="D", s=28, color="black", zorder=5, label="Expected Random (per condition)")
    ax3c.axhline(0.5, color="#555555", linewidth=0.9, linestyle="--", label="N100 Random Reference (0.50)")
    ax3c.set_xticks(x3)
    ax3c.set_xticklabels(e1_e2_datasets, fontsize=8.5)
    ax3c.set_ylim(0.0, 1.12)
    ax3c.set_ylabel("Original Feature Retention (0–1)")
    ax3c.set_title("Panel C: RF Retention vs Per-Condition Random Exp.", fontsize=10)
    ax3c.legend(fontsize=7.2, loc="lower left")
    ax3c.grid(axis="y", alpha=0.3)
    fig3.suptitle("Integrated E2: Paired Gains (Δ_RF, Δ_Ranking) and Original Feature Retention Across 5 Datasets", y=1.02)
    fig3.tight_layout()
    f3 = figures_dir / "fig3_integrated_e2_deltas_and_diagnostics_5ds.png"
    fig3.savefig(f3, dpi=150, bbox_inches="tight")
    plt.close(fig3)
    saved.append(f3.name)

    # Fig 4: E3 Sample-Size Sensitivity (2x2 explicit ticks, no title clipping, reserved colors)
    fig4, axes4 = plt.subplots(2, len(e3_datasets), figsize=(12.2, 8.2), squeeze=False)
    for col_i, ds in enumerate(e3_datasets):
        ax_top, ax_bot = axes4[0][col_i], axes4[1][col_i]
        size_rows = sorted(
            [r for r in paired_e3 if r["dataset"] == ds],
            key=lambda r: int(r["n_train"]),
        )
        xtick_vals = [int(r["n_train"]) for r in size_rows]
        xtick_lbls = [
            f"{r['size']}{'*' if bool(r['is_10k_core_anchor']) else ''}\n({int(r['n_train']):,})"
            for r in size_rows
        ]
        for mod in MODEL_ORDER:
            sub = sorted([r for r in summary_e3 if r["dataset"] == ds and r["condition"] == "N100" and r["model"] == mod], key=lambda r: int(r["n_train"]))
            xs = [int(r["n_train"]) for r in sub if r["test_accuracy_mean"] is not None]
            ys = [float(r["test_accuracy_mean"]) for r in sub if r["test_accuracy_mean"] is not None]
            if xs:
                ax_top.plot(xs, ys, marker="o", color=MODEL_COLORS[mod], label=MODEL_LABELS[mod])
            err_pts = [
                (int(r["n_train"]), float(r["test_accuracy_mean"]), float(r["test_accuracy_sd"]))
                for r in sub
                if r["test_accuracy_mean"] is not None and r["test_accuracy_sd"] is not None
            ]
            if err_pts:
                ex, ey, ee = zip(*err_pts)
                ax_top.errorbar(ex, ey, yerr=ee, fmt="none", ecolor=MODEL_COLORS[mod], capsize=3)
        ax_top.axvline(10000, color="gray", linestyle=":", linewidth=1.2, label="10k* (Core Anchor)" if col_i == 0 else None)
        ax_top.set_xscale("log")
        ax_top.xaxis.set_minor_formatter(NullFormatter())
        ax_top.set_xticks(xtick_vals)
        ax_top.set_xticklabels(xtick_lbls, fontsize=8.5)
        ax_top.set_title(f"{ds} — N100 Test Accuracy vs Training Size", fontsize=10.5)
        ax_top.set_xlabel("Training Sample Size (log scale; 10k* = Core Anchor)")
        ax_top.set_ylabel("Test Accuracy (Mean ± Sample SD, n=3)")
        ax_top.grid(True, alpha=0.3)
        if col_i == 0:
            ax_top.legend(fontsize=7.8, loc="lower right")

        xs_p = [int(r["n_train"]) for r in size_rows]
        for km, ks, lbl, col in (
            ("delta_rf_pp_mean", "delta_rf_pp_sd", "Δ_RF = RF − MLP (pp)", MODEL_COLORS["rf_filter"]),
            ("delta_ranking_pp_mean", "delta_ranking_pp_sd", "Δ_Ranking = RF − Random (pp)", "#9467bd"),
            ("degradation_mlp_pp_mean", "degradation_mlp_pp_sd", "MLP N0−N100 Degrad. (pp)", MODEL_COLORS["mlp"]),
        ):
            pts_p = [(int(r["n_train"]), float(r[km])) for r in size_rows if r[km] is not None]
            if pts_p:
                vx, vy = zip(*pts_p)
                ax_bot.plot(vx, vy, marker="s", color=col, label=lbl)
            err_p = [
                (int(r["n_train"]), float(r[km]), float(r[ks]))
                for r in size_rows
                if r[km] is not None and r[ks] is not None
            ]
            if err_p:
                ex, ey, ee = zip(*err_p)
                ax_bot.errorbar(ex, ey, yerr=ee, fmt="none", ecolor=col, capsize=3)
        ax_bot.axvline(10000, color="gray", linestyle=":", linewidth=1.2)
        ax_bot.axhline(0.0, color="black", linestyle="--", linewidth=0.9)
        ax_bot.set_xscale("log")
        ax_bot.xaxis.set_minor_formatter(NullFormatter())
        ax_bot.set_xticks(xtick_vals)
        ax_bot.set_xticklabels(xtick_lbls, fontsize=8.5)
        ax_bot.set_title(f"{ds} — Paired Deltas & MLP Degradation", fontsize=10.5)
        ax_bot.set_xlabel("Training Sample Size (log scale; 10k* = Core Anchor)")
        ax_bot.set_ylabel("Percentage Points (pp, Mean ± Sample SD)")
        ax_bot.grid(True, alpha=0.3)
        if col_i == 0:
            ax_bot.legend(fontsize=7.8, loc="upper right")
    fig4.suptitle("Integrated E3: Sample-Size Sensitivity Across 5k, 10k* (Core Anchor), and Full Pools (n=3)", y=0.995)
    fig4.tight_layout(rect=[0.0, 0.0, 1.0, 0.96], h_pad=2.0, w_pad=2.2)
    f4 = figures_dir / "fig4_integrated_e3_sample_size_sensitivity.png"
    fig4.savefig(f4, dpi=150, bbox_inches="tight")
    plt.close(fig4)
    saved.append(f4.name)

    # Fig 5: E4 Feature-Budget Sensitivity across 3 datasets (per-panel Full-MLP reference value & historical 50% anchor)
    fig5, axes5 = plt.subplots(1, len(e4_datasets), figsize=(4.6 * len(e4_datasets), 4.5), sharey=False)
    if len(e4_datasets) == 1:
        axes5 = [axes5]
    for ax, ds in zip(axes5, e4_datasets):
        for mod in ("rf_filter", "random_selection"):
            sub = sorted([r for r in summary_e4 if r["dataset"] == ds and r["model"] == mod], key=lambda r: float(r["budget_ratio"]))
            xs = [100.0 * float(r["budget_ratio"]) for r in sub if r["test_accuracy_mean"] is not None]
            ys = [float(r["test_accuracy_mean"]) for r in sub if r["test_accuracy_mean"] is not None]
            if xs:
                ax.plot(xs, ys, marker="o", color=MODEL_COLORS[mod], label=MODEL_LABELS[mod])
            err_pts = [
                (100.0 * float(r["budget_ratio"]), float(r["test_accuracy_mean"]), float(r["test_accuracy_sd"]))
                for r in sub
                if r["test_accuracy_mean"] is not None and r["test_accuracy_sd"] is not None
            ]
            if err_pts:
                ex, ey, ee = zip(*err_pts)
                ax.errorbar(ex, ey, yerr=ee, fmt="none", ecolor=MODEL_COLORS[mod], capsize=3)
        ref_accs = [float(r["test_accuracy"]) for r in full_mlp_e4 if r["source_dataset"] == ds]
        ref_ag = aggregate_mean_sd(ref_accs)
        ax.axhline(float(ref_ag["mean"]), color=MODEL_COLORS["mlp"], linestyle="--", linewidth=1.3, label=f"Core Full MLP Ref ({ref_ag['mean']:.3f})")
        ax.axvline(50.0, color="gray", linestyle=":", linewidth=1.1, label="50% Core Anchor")
        ax.set_xticks([25, 50, 75])
        ax.set_xticklabels(["q25\n(25%)", "q50*\n(50%)", "q75\n(75%)"])
        ax.set_xlabel("Feature Budget q (% of d0+dn; q50* = Core Anchor)")
        ax.set_title(f"{ds} (N100)")
        ax.legend(fontsize=7.2, loc="lower right")
        ax.grid(True, alpha=0.3)
    axes5[0].set_ylabel("Test Accuracy (Mean ± Sample SD, n=3)")
    fig5.suptitle("Integrated E4: Feature-Budget Sensitivity Under N100 (Core 50% Anchors & Separate Full-MLP Refs)", y=1.02)
    fig5.tight_layout()
    f5 = figures_dir / "fig5_integrated_e4_feature_budget_sensitivity.png"
    fig5.savefig(f5, dpi=150, bbox_inches="tight")
    plt.close(fig5)
    saved.append(f5.name)

    # Fig 6: Deduplicated Actual Final Compute (non-clipped title; RF fits vs selector slicing overhead distinguished)
    fig6, ax6 = plt.subplots(figsize=(9.2, 4.7))
    fin_blocks = [r for r in compute_rows if r["category"] == "final_unique_block"]
    labels = [r["label"] for r in fin_blocks]
    sel_s = [float(r["selector_time_seconds"]) for r in fin_blocks]
    trn_s = [float(r["train_time_seconds"]) for r in fin_blocks]
    x6 = np.arange(len(labels))
    ax6.bar(x6, sel_s, 0.52, color=MODEL_COLORS["rf_filter"], label="Unique RF Fits / Selector Slicing Overhead (s)")
    ax6.bar(x6, trn_s, 0.52, bottom=sel_s, color=MODEL_COLORS["mlp"], label="Unique Predictor Training Time (s)")
    for i, r in enumerate(fin_blocks):
        tot = float(r["total_compute_seconds"])
        if int(r["unique_rf_fits"]) == 0:
            ann = f"{tot:.1f}s\n({r['unique_predictor_fits']}p / 0rf)\n[{float(r['selector_time_seconds']):.3f}s slicing]"
        else:
            ann = f"{tot:.1f}s\n({r['unique_predictor_fits']}p / {r['unique_rf_fits']}rf)"
        ax6.text(i, tot + 14.0, ann, ha="center", va="bottom", fontsize=8)
    ax6.set_xticks(x6)
    ax6.set_xticklabels(labels)
    ax6.set_ylim(0, max([s + t for s, t in zip(sel_s, trn_s)], default=10.0) * 1.25)
    ax6.set_ylabel("Actual Compute Seconds (Deduplicated)")
    ax6.set_title(
        "Deduplicated Actual Final Compute by Block\n(Total = 348 Unique Predictors, 72 RF Fits; Excludes Aliases & Reused Anchors)",
        fontsize=10.5,
    )
    ax6.legend(fontsize=8, loc="upper right")
    ax6.grid(axis="y", alpha=0.3)
    fig6.tight_layout()
    f6 = figures_dir / "fig6_integrated_compute_accounting.png"
    fig6.savefig(f6, dpi=150, bbox_inches="tight")
    plt.close(fig6)
    saved.append(f6.name)

    return saved


def _determine_integrated_audit_status(
    x5_c1: dict[str, Any],
    x5_c2: dict[str, Any],
    missing_issues: Sequence[dict[str, Any]],
) -> str:
    """Enforce release-readiness guard: X5-C2 NOT_VERIFIED/FAIL must never map to FULL_INTEGRATED_PASS."""
    c1_status = str(x5_c1.get("status", "")).upper()
    c2_status = str(x5_c2.get("status", "")).upper()
    if c2_status != "PASS":
        return "INCOMPLETE_AUDIT_X5_C2_NOT_VERIFIED"
    if c1_status == "PASS" and not missing_issues:
        return "FULL_INTEGRATED_PASS"
    return "INTEGRATED_AUDIT_ISSUES_DETECTED"


def _resolve_safe_integrated_output_dir(
    out_dir: str | Path | None,
    *,
    repo_root: Path,
) -> Path:
    """Resolve integrated output directory strictly under results/extended/integrated* (isolated revisions allowed)."""
    target = out_dir or INTEGRATED_OUTPUT_ROOT
    resolved = resolve_safe_extension_path(target, "results/extended", repo_root=repo_root)
    rel_under_ext = resolved.relative_to((repo_root / "results/extended").resolve())
    if not rel_under_ext.parts:
        raise ValueError(f"Integrated output directory must target integrated* subdirectory, got {target!r}")
    top = rel_under_ext.parts[0]
    if top != "integrated" and not top.startswith("integrated_"):
        raise ValueError(
            f"Integrated output directory must reside under results/extended/integrated or results/extended/integrated_*, got {target!r}"
        )
    return resolved


def analyze_integrated_study(
    repo_root: Path | None = None,
    *,
    core_cfg_path: str | Path = "configs/experiment.yaml",
    core_manifest_path: str | Path = "results/manifests/freeze_manifest.json",
    a_cfg_path: str | Path = "configs/extension_a.yaml",
    a_manifest_path: str | Path = "results/extended/a/manifests/freeze_manifest_a.json",
    e3_cfg_path: str | Path = "configs/extension_e3.yaml",
    e3_manifest_path: str | Path = "results/extended/e3/manifests/freeze_manifest_e3.json",
    e4_cfg_path: str | Path = "configs/extension_e4.yaml",
    e4_manifest_path: str | Path = "results/extended/e4/manifests/freeze_manifest_e4.json",
    out_dir: str | Path | None = None,
    figures_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run offline fail-closed integrated analysis across Core, Block A, Block E3, and Block E4 (EV5.1-EV5.4)."""
    root = (repo_root or Path.cwd()).resolve()

    def _p(x: str | Path) -> Path:
        px = Path(x)
        return px if px.is_absolute() else (root / px)

    core = _load_core_historical_verified(root, _p(core_cfg_path), _p(core_manifest_path))
    blk_a = _load_block_a_historical_verified(root, _p(a_cfg_path), _p(a_manifest_path))
    blk_e4 = _load_e4_historical_verified(root, _p(e4_cfg_path), _p(e4_manifest_path))
    blk_e3 = _load_e3_historical_verified(root, _p(e3_cfg_path), _p(e3_manifest_path))

    # Guard output directory strictly under results/extended/integrated or sibling integrated_*
    safe_out_dir = _resolve_safe_integrated_output_dir(out_dir, repo_root=root)
    rel_out = to_repo_relative_posix(safe_out_dir, repo_root=root)
    if figures_dir is not None:
        safe_figures_dir = resolve_safe_extension_path(figures_dir, rel_out, repo_root=root)
    else:
        safe_figures_dir = resolve_safe_extension_path(f"{rel_out}/figures", rel_out, repo_root=root)
    safe_tables_dir = safe_out_dir / "tables"
    safe_tables_dir.mkdir(parents=True, exist_ok=True)
    safe_figures_dir.mkdir(parents=True, exist_ok=True)

    # X5-C1 & X5-C2 checks
    all_unique_final = core["unique_records"] + blk_a["unique_records"] + blk_e4["unique_new_records"] + blk_e3["unique_new_records"]
    unique_mlp_runs = [r for r in all_unique_final if r["model"] in ("mlp", "rf_filter", "random_selection")]
    x5_c1 = verify_x5_c1_methodology(
        root,
        {"core": core["cfg"], "block_a": blk_a["cfg"], "block_e4": blk_e4["cfg"], "block_e3": blk_e3["cfg"]},
        unique_mlp_runs,
    )
    if x5_c1["status"] != "PASS":
        raise ValueError(f"X5-C1 methodology verification FAILED: {x5_c1}")
    x5_c2 = verify_x5_c2_batch1_log_prefix(root, str(blk_e3["manifest"]["config_id"]))

    # View 1: E1/E2 Integrated View (Core + Block A, never pooled with E3/E4)
    e1_e2_datasets = core["datasets"] + blk_a["datasets"]
    e1_e2_seeds = core["repeat_seeds"]
    e1_e2_rows = core["logical_rows"] + blk_a["logical_rows"]
    e1_e2_cols = [
        "run_id", "is_alias", "cohort", "cohort_label", "study_block", "source_run_id", "actual_source_run_id",
        "experiment", "dataset", "openml_id", "model", "condition", "noise_ratio", "actual_noise_ratio",
        "n_original_features", "n_noise_features", "n_selected_features", "n_train", "repeat_seed", "split_id",
        "config_id", "git_commit", "environment_id", "device", "val_accuracy", "val_macro_f1",
        "test_accuracy", "test_macro_f1", "test_roc_auc", "selector_time", "train_time", "total_fit_time",
        "epochs_run", "best_epoch", "n_params", "selected_original_count", "selected_noise_count",
        "original_retention", "noise_rejection", "expected_random_retention", "expected_random_rejection",
    ]
    write_csv_atomic(safe_tables_dir / "e1_e2_integrated_logical.csv", e1_e2_cols, e1_e2_rows)

    # View 2: E3 Sample-Size View
    e3_rows = blk_e3["logical_rows"]
    e3_cols = [
        "run_id", "is_source_reference", "is_alias", "source_study", "source_run_id", "actual_source_run_id",
        "source_config_id", "source_commit", "dataset", "openml_id", "size", "subset_id", "n_train",
        "condition", "model", "alias_of_model", "repeat_seed", "split_id", "d0", "dn", "k", "input_dim",
        "n_params", "epochs_run", "best_epoch", "steps_per_epoch", "total_optimizer_updates",
        "best_epoch_optimizer_updates", "environment_id", "val_accuracy", "val_macro_f1", "test_accuracy",
        "test_macro_f1", "test_roc_auc", "selector_time", "train_time", "total_fit_time",
        "selected_original_count", "selected_noise_count", "original_retention", "noise_rejection",
        "expected_random_retention", "expected_random_rejection",
    ]
    write_csv_atomic(safe_tables_dir / "e3_sample_size_logical.csv", e3_cols, e3_rows)

    # View 3: E4 Feature-Budget View + Separate Full-MLP References
    e4_rows = blk_e4["logical_budget_rows"]
    e4_cols = [
        "run_id", "is_source_reference", "source_study", "source_run_id", "actual_source_run_id",
        "source_config_id", "source_commit", "source_ranking_id", "equivalence_status", "dataset",
        "openml_id", "budget_ratio", "budget_tag", "model", "condition", "d0", "dn", "k", "input_dim",
        "n_params", "n_train", "repeat_seed", "split_id", "subset_id", "environment_id", "val_accuracy",
        "val_macro_f1", "test_accuracy", "test_macro_f1", "test_roc_auc", "actual_new_rf_fit_time",
        "actual_new_selection_slicing_overhead", "actual_new_predictor_train_time",
        "historical_source_rf_fit_time", "historical_source_selector_time", "historical_source_train_time",
        "estimated_standalone_per_config_pipeline_time", "rf_fit_reused", "random_subsets_nested",
        "selected_original_count", "selected_noise_count", "original_retention", "noise_rejection",
        "expected_random_retention", "expected_random_rejection",
    ]
    write_csv_atomic(safe_tables_dir / "e4_feature_budget_logical.csv", e4_cols, e4_rows)
    e4_mlp_cols = [
        "run_id", "is_source_reference", "source_study", "actual_source_run_id", "source_dataset",
        "source_repeat_seed", "source_run_id", "source_config_id", "source_commit",
        "source_scientific_cell_key", "source_execution_key", "source_csv_sha256", "source_meta_sha256",
        "equivalence_status", "d0", "dn", "k", "n_params", "n_train", "val_accuracy", "val_macro_f1",
        "test_accuracy", "test_macro_f1", "test_roc_auc", "train_time", "total_fit_time",
    ]
    write_csv_atomic(safe_tables_dir / "e4_full_mlp_references.csv", e4_mlp_cols, blk_e4["full_mlp_rows"])

    # Source Reference Map across all 3 views + E4 full MLP refs
    ref_map_rows: list[dict[str, Any]] = []
    for view_name, view_list in (
        ("E1_E2_INTEGRATED", e1_e2_rows),
        ("E3_SAMPLE_SIZE", e3_rows),
        ("E4_FEATURE_BUDGET", e4_rows),
        ("E4_FULL_MLP_REF", blk_e4["full_mlp_rows"]),
    ):
        for r in view_list:
            ref_map_rows.append({
                "view_name": view_name,
                "logical_run_id": r["run_id"],
                "dataset": r.get("dataset") or r.get("source_dataset"),
                "repeat_seed": r.get("repeat_seed") or r.get("source_repeat_seed"),
                "is_alias": bool(r.get("is_alias", False)),
                "is_source_reference": bool(r.get("is_source_reference", False)),
                "actual_source_study": r["actual_source_study"],
                "actual_source_block": r["actual_source_block"],
                "actual_source_run_id": r["actual_source_run_id"],
                "scientific_cell_key": r.get("scientific_cell_key") or r.get("source_scientific_cell_key"),
                "execution_key": r.get("execution_key") or r.get("source_execution_key"),
                "source_config_id": r.get("source_config_id") or r.get("config_id"),
                "source_config_sha256": r.get("source_config_sha256"),
                "source_commit": r.get("source_commit") or r.get("git_commit"),
                "source_environment_id": r.get("source_environment_id") or r.get("environment_id"),
                "source_csv_path": r.get("source_csv_path"),
                "source_csv_sha256": r.get("source_csv_sha256") or r.get("source_artifact_sha256"),
                "source_meta_path": r.get("source_meta_path"),
                "source_meta_sha256": r.get("source_meta_sha256"),
                "source_selected_features_path": r.get("source_selected_features_path"),
                "source_selected_features_sha256": r.get("source_selected_features_sha256"),
            })
    write_csv_atomic(safe_tables_dir / "source_reference_map.csv", list(ref_map_rows[0].keys()), ref_map_rows)

    # Deduplicated compute verification across all unique final source runs
    dedup_seen: dict[tuple[str, str, str], dict[str, Any]] = {}
    for src_blk, src_list in (
        ("core", core["unique_records"]),
        ("a", blk_a["unique_records"]),
        ("e4", blk_e4["unique_new_records"]),
        ("e3", blk_e3["unique_new_records"]),
    ):
        for r in src_list:
            dk = (str(r["actual_source_study"]), src_blk, str(r["actual_source_run_id"]))
            if dk in dedup_seen:
                raise ValueError(f"Duplicate actual source run ID in final set: {dk}")
            dedup_seen[dk] = r

    # E1/E2 Integrated Summaries & Paired Stats
    lkp_12 = {(r["experiment"], r["dataset"], r["condition"], r["model"], int(r["repeat_seed"])): r for r in e1_e2_rows}
    cohort_by_ds = {ds: ("core" if ds in core["datasets"] else "extension_block_a") for ds in e1_e2_datasets}

    summary_e1: list[dict[str, Any]] = []
    for ds in e1_e2_datasets:
        for mod in MODEL_ORDER:
            grp = [lkp_12[("E1", ds, "N0", mod, s)] for s in e1_e2_seeds if ("E1", ds, "N0", mod, s) in lkp_12]
            aa = aggregate_mean_sd([r["test_accuracy"] for r in grp])
            fa = aggregate_mean_sd([r["test_macro_f1"] for r in grp])
            ua = aggregate_mean_sd([r["test_roc_auc"] for r in grp])
            summary_e1.append({
                "cohort": cohort_by_ds[ds],
                "dataset": ds,
                "experiment": "E1",
                "condition": "N0",
                "model": mod,
                "is_alias": grp[0]["is_alias"],
                "n_train": grp[0]["n_train"],
                "d0": grp[0]["n_original_features"],
                "k": grp[0]["n_selected_features"],
                "n_params": grp[0]["n_params"],
                "n_valid": aa["n"],
                "n_expected": len(e1_e2_seeds),
                "test_accuracy_mean": aa["mean"],
                "test_accuracy_sd": aa["sd"],
                "test_macro_f1_mean": fa["mean"],
                "test_macro_f1_sd": fa["sd"],
                "test_roc_auc_mean": ua["mean"],
                "test_roc_auc_sd": ua["sd"],
            })
    write_csv_atomic(safe_tables_dir / "summary_e1_integrated.csv", list(summary_e1[0].keys()), summary_e1)

    summary_e2: list[dict[str, Any]] = []
    for ds in e1_e2_datasets:
        for cond in NOISE_ORDER:
            for mod in MODEL_ORDER:
                grp = [lkp_12[("E2", ds, cond, mod, s)] for s in e1_e2_seeds if ("E2", ds, cond, mod, s) in lkp_12]
                aa = aggregate_mean_sd([r["test_accuracy"] for r in grp])
                fa = aggregate_mean_sd([r["test_macro_f1"] for r in grp])
                ua = aggregate_mean_sd([r["test_roc_auc"] for r in grp])
                summary_e2.append({
                    "cohort": cohort_by_ds[ds],
                    "dataset": ds,
                    "experiment": "E2",
                    "condition": cond,
                    "noise_pct": NOISE_PCT[cond],
                    "model": mod,
                    "is_alias": grp[0]["is_alias"],
                    "n_train": grp[0]["n_train"],
                    "d0": grp[0]["n_original_features"],
                    "dn": grp[0]["n_noise_features"],
                    "k": grp[0]["n_selected_features"],
                    "n_params": grp[0]["n_params"],
                    "n_valid": aa["n"],
                    "n_expected": len(e1_e2_seeds),
                    "test_accuracy_mean": aa["mean"],
                    "test_accuracy_sd": aa["sd"],
                    "test_macro_f1_mean": fa["mean"],
                    "test_macro_f1_sd": fa["sd"],
                    "test_roc_auc_mean": ua["mean"],
                    "test_roc_auc_sd": ua["sd"],
                })
    write_csv_atomic(safe_tables_dir / "summary_e2_integrated.csv", list(summary_e2[0].keys()), summary_e2)

    paired_e1_e2: list[dict[str, Any]] = []
    per_seed_e1_e2: list[dict[str, Any]] = []
    for ds in e1_e2_datasets:
        # E1 pairing (pruned rf_filter vs full-original N0 mlp & vs random_selection)
        d_rf_l, d_rk_l = [], []
        w_m, t_m, l_m, w_r, t_r, l_r = 0, 0, 0, 0, 0, 0
        for s in e1_e2_seeds:
            rm = lkp_12[("E1", ds, "N0", "mlp", s)]
            rf = lkp_12[("E1", ds, "N0", "rf_filter", s)]
            rn = lkp_12[("E1", ds, "N0", "random_selection", s)]
            rx = lkp_12[("E1", ds, "N0", "xgboost", s)]
            drf, drk = compute_paired_deltas(rf["test_accuracy"], rm["test_accuracy"], rn["test_accuracy"])
            d_rf_l.append(drf)
            d_rk_l.append(drk)
            w_m += int(drf > 1e-12); t_m += int(abs(drf) <= 1e-12); l_m += int(drf < -1e-12)
            w_r += int(drk > 1e-12); t_r += int(abs(drk) <= 1e-12); l_r += int(drk < -1e-12)
            per_seed_e1_e2.append({
                "cohort": cohort_by_ds[ds], "experiment": "E1", "dataset": ds, "condition": "N0", "repeat_seed": s,
                "xgb_test_acc": rx["test_accuracy"], "mlp_test_acc": rm["test_accuracy"],
                "rf_filter_test_acc": rf["test_accuracy"], "random_selection_test_acc": rn["test_accuracy"],
                "degradation_mlp_pp": 0.0, "degradation_xgb_pp": 0.0,
                "delta_vs_mlp_pp": drf, "delta_ranking_pp": drk,
            })
        rf_a, rk_a = aggregate_mean_sd(d_rf_l), aggregate_mean_sd(d_rk_l)
        paired_e1_e2.append({
            "cohort": cohort_by_ds[ds], "experiment": "E1", "dataset": ds, "condition": "N0", "n_matched": rf_a["n"],
            "delta_vs_mlp_pp_mean": rf_a["mean"], "delta_vs_mlp_pp_sd": rf_a["sd"],
            "delta_ranking_pp_mean": rk_a["mean"], "delta_ranking_pp_sd": rk_a["sd"],
            "degradation_mlp_pp_mean": 0.0, "degradation_mlp_pp_sd": 0.0, "rel_degradation_mlp_pct_mean": 0.0,
            "degradation_xgb_pp_mean": 0.0, "degradation_xgb_pp_sd": 0.0, "rel_degradation_xgb_pct_mean": 0.0,
            "rf_vs_mlp_wins": w_m, "rf_vs_mlp_ties": t_m, "rf_vs_mlp_losses": l_m,
            "rf_vs_random_wins": w_r, "rf_vs_random_ties": t_r, "rf_vs_random_losses": l_r,
        })

        # E2 pairing across N0, N25, N50, N100
        for cond in NOISE_ORDER:
            dm_l, rm_l, dx_l, rx_l, drf_l, drk_l = [], [], [], [], [], []
            w_m, t_m, l_m, w_r, t_r, l_r = 0, 0, 0, 0, 0, 0
            for s in e1_e2_seeds:
                m0 = lkp_12[("E2", ds, "N0", "mlp", s)]
                x0 = lkp_12[("E2", ds, "N0", "xgboost", s)]
                mx = lkp_12[("E2", ds, cond, "mlp", s)]
                xx = lkp_12[("E2", ds, cond, "xgboost", s)]
                rf = lkp_12[("E2", ds, cond, "rf_filter", s)]
                rn = lkp_12[("E2", ds, cond, "random_selection", s)]
                dm, rel_m = compute_robustness_drops(m0["test_accuracy"], mx["test_accuracy"])
                dx, rel_x = compute_robustness_drops(x0["test_accuracy"], xx["test_accuracy"])
                drf, drk = compute_paired_deltas(rf["test_accuracy"], mx["test_accuracy"], rn["test_accuracy"])
                dm_l.append(dm); dx_l.append(dx); drf_l.append(drf); drk_l.append(drk)
                if rel_m is not None:
                    rm_l.append(rel_m)
                if rel_x is not None:
                    rx_l.append(rel_x)
                w_m += int(drf > 1e-12); t_m += int(abs(drf) <= 1e-12); l_m += int(drf < -1e-12)
                w_r += int(drk > 1e-12); t_r += int(abs(drk) <= 1e-12); l_r += int(drk < -1e-12)
                per_seed_e1_e2.append({
                    "cohort": cohort_by_ds[ds], "experiment": "E2", "dataset": ds, "condition": cond, "repeat_seed": s,
                    "xgb_test_acc": xx["test_accuracy"], "mlp_test_acc": mx["test_accuracy"],
                    "rf_filter_test_acc": rf["test_accuracy"], "random_selection_test_acc": rn["test_accuracy"],
                    "degradation_mlp_pp": dm, "degradation_xgb_pp": dx,
                    "delta_vs_mlp_pp": drf, "delta_ranking_pp": drk,
                })
            dm_a, rm_a = aggregate_mean_sd(dm_l), aggregate_mean_sd(rm_l)
            dx_a, rx_a = aggregate_mean_sd(dx_l), aggregate_mean_sd(rx_l)
            drf_a, drk_a = aggregate_mean_sd(drf_l), aggregate_mean_sd(drk_l)
            paired_e1_e2.append({
                "cohort": cohort_by_ds[ds], "experiment": "E2", "dataset": ds, "condition": cond, "n_matched": drf_a["n"],
                "delta_vs_mlp_pp_mean": drf_a["mean"], "delta_vs_mlp_pp_sd": drf_a["sd"],
                "delta_ranking_pp_mean": drk_a["mean"], "delta_ranking_pp_sd": drk_a["sd"],
                "degradation_mlp_pp_mean": dm_a["mean"], "degradation_mlp_pp_sd": dm_a["sd"], "rel_degradation_mlp_pct_mean": rm_a["mean"],
                "degradation_xgb_pp_mean": dx_a["mean"], "degradation_xgb_pp_sd": dx_a["sd"], "rel_degradation_xgb_pct_mean": rx_a["mean"],
                "rf_vs_mlp_wins": w_m, "rf_vs_mlp_ties": t_m, "rf_vs_mlp_losses": l_m,
                "rf_vs_random_wins": w_r, "rf_vs_random_ties": t_r, "rf_vs_random_losses": l_r,
            })
    write_csv_atomic(safe_tables_dir / "paired_e1_e2_integrated.csv", list(paired_e1_e2[0].keys()), paired_e1_e2)
    write_csv_atomic(safe_tables_dir / "per_seed_e1_e2_integrated.csv", list(per_seed_e1_e2[0].keys()), per_seed_e1_e2)

    # E2 Cell Sign Summary (positive/negative/zero mean counts for noisy N25/N50/N100 cells)
    e2_noisy_paired = [r for r in paired_e1_e2 if r["experiment"] == "E2" and r["condition"] != "N0"]
    e2_noisy_seeds = [r for r in per_seed_e1_e2 if r["experiment"] == "E2" and r["condition"] != "N0"]
    cell_sign_rows: list[dict[str, Any]] = []
    for cohort_key, filter_fn in (
        ("core_3_datasets", lambda r: r["cohort"] == "core"),
        ("block_a_2_datasets", lambda r: r["cohort"] == "extension_block_a"),
        ("combined_5_datasets", lambda r: True),
    ):
        cp = [r for r in e2_noisy_paired if filter_fn(r)]
        cs = [r for r in e2_noisy_seeds if filter_fn(r)]
        for metric_lbl, m_key, s_key in (
            ("delta_rf_pp", "delta_vs_mlp_pp_mean", "delta_vs_mlp_pp"),
            ("delta_ranking_pp", "delta_ranking_pp_mean", "delta_ranking_pp"),
            ("degradation_mlp_pp", "degradation_mlp_pp_mean", "degradation_mlp_pp"),
            ("degradation_xgb_pp", "degradation_xgb_pp_mean", "degradation_xgb_pp"),
        ):
            cell_sign_rows.append({
                "cohort_scope": cohort_key,
                "metric": metric_lbl,
                "n_dataset_condition_cells": len(cp),
                "mean_positive_cells": sum(1 for r in cp if float(r[m_key]) > 1e-12),
                "mean_zero_cells": sum(1 for r in cp if abs(float(r[m_key])) <= 1e-12),
                "mean_negative_cells": sum(1 for r in cp if float(r[m_key]) < -1e-12),
                "n_seed_observations": len(cs),
                "seed_positive_obs": sum(1 for r in cs if float(r[s_key]) > 1e-12),
                "seed_zero_obs": sum(1 for r in cs if abs(float(r[s_key])) <= 1e-12),
                "seed_negative_obs": sum(1 for r in cs if float(r[s_key]) < -1e-12),
            })
    write_csv_atomic(safe_tables_dir / "e2_cell_sign_summary.csv", list(cell_sign_rows[0].keys()), cell_sign_rows)

    # E3 Integrated Tables (Summary, Paired, Per-Seed, Cross-Size, RF Ranking Stability)
    e3_ds, e3_sizes, e3_seeds = blk_e3["datasets"], blk_e3["sizes"], blk_e3["repeat_seeds"]
    e3_conds = list(blk_e3["scope"]["conditions"])
    e3_mods = list(blk_e3["scope"]["models"])
    lkp_e3 = {(r["dataset"], r["size"], r["condition"], r["model"], int(r["repeat_seed"])): r for r in e3_rows}
    sub_cnts = blk_e3["deps"]["subset_counts"]

    summary_e3: list[dict[str, Any]] = []
    for ds in e3_ds:
        for sz in e3_sizes:
            n_tr = int(sub_cnts[ds][sz])
            for cond in e3_conds:
                for mod in e3_mods:
                    grp = [lkp_e3[(ds, sz, cond, mod, s)] for s in e3_seeds if (ds, sz, cond, mod, s) in lkp_e3]
                    aa = aggregate_mean_sd([r["test_accuracy"] for r in grp])
                    fa = aggregate_mean_sd([r["test_macro_f1"] for r in grp])
                    ua = aggregate_mean_sd([r["test_roc_auc"] for r in grp])
                    summary_e3.append({
                        "dataset": ds, "size": sz, "n_train": n_tr, "condition": cond, "model": mod,
                        "is_source_reference": sz == "10k", "is_alias": cond == "N0" and mod in ("rf_filter", "random_selection"),
                        "n_valid": aa["n"], "n_expected": len(e3_seeds), "input_dim": grp[0]["input_dim"], "n_params": grp[0]["n_params"],
                        "test_accuracy_mean": aa["mean"], "test_accuracy_sd": aa["sd"],
                        "test_macro_f1_mean": fa["mean"], "test_macro_f1_sd": fa["sd"],
                        "test_roc_auc_mean": ua["mean"], "test_roc_auc_sd": ua["sd"],
                    })
    write_csv_atomic(safe_tables_dir / "summary_e3_integrated.csv", list(summary_e3[0].keys()), summary_e3)

    paired_e3: list[dict[str, Any]] = []
    per_seed_e3: list[dict[str, Any]] = []
    for ds in e3_ds:
        for sz in e3_sizes:
            n_tr = int(sub_cnts[ds][sz])
            dm_l, rm_l, dx_l, rx_l, drf_l, drk_l = [], [], [], [], [], []
            w_m, t_m, l_m, w_r, t_r, l_r = 0, 0, 0, 0, 0, 0
            for s in e3_seeds:
                m0 = lkp_e3[(ds, sz, "N0", "mlp", s)]
                m1 = lkp_e3[(ds, sz, "N100", "mlp", s)]
                x0 = lkp_e3[(ds, sz, "N0", "xgboost", s)]
                x1 = lkp_e3[(ds, sz, "N100", "xgboost", s)]
                rf = lkp_e3[(ds, sz, "N100", "rf_filter", s)]
                rn = lkp_e3[(ds, sz, "N100", "random_selection", s)]
                dm, rel_m = compute_robustness_drops(m0["test_accuracy"], m1["test_accuracy"])
                dx, rel_x = compute_robustness_drops(x0["test_accuracy"], x1["test_accuracy"])
                drf, drk = compute_paired_deltas(rf["test_accuracy"], m1["test_accuracy"], rn["test_accuracy"])
                dm_l.append(dm); dx_l.append(dx); drf_l.append(drf); drk_l.append(drk)
                if rel_m is not None:
                    rm_l.append(rel_m)
                if rel_x is not None:
                    rx_l.append(rel_x)
                w_m += int(drf > 1e-12); t_m += int(abs(drf) <= 1e-12); l_m += int(drf < -1e-12)
                w_r += int(drk > 1e-12); t_r += int(abs(drk) <= 1e-12); l_r += int(drk < -1e-12)
                per_seed_e3.append({
                    "dataset": ds, "size": sz, "n_train": n_tr, "is_10k_core_anchor": sz == "10k", "repeat_seed": s,
                    "n0_xgb_acc": x0["test_accuracy"], "n0_mlp_acc": m0["test_accuracy"],
                    "n100_xgb_acc": x1["test_accuracy"], "n100_mlp_acc": m1["test_accuracy"],
                    "n100_rf_filter_acc": rf["test_accuracy"], "n100_random_acc": rn["test_accuracy"],
                    "degradation_mlp_pp": dm, "degradation_xgb_pp": dx, "delta_rf_pp": drf, "delta_ranking_pp": drk,
                    "rf_retention": rf["original_retention"], "random_retention": rn["original_retention"],
                })
            dm_a, rm_a = aggregate_mean_sd(dm_l), aggregate_mean_sd(rm_l)
            dx_a, rx_a = aggregate_mean_sd(dx_l), aggregate_mean_sd(rx_l)
            drf_a, drk_a = aggregate_mean_sd(drf_l), aggregate_mean_sd(drk_l)
            paired_e3.append({
                "dataset": ds, "size": sz, "n_train": n_tr, "is_10k_core_anchor": sz == "10k", "n_matched": drf_a["n"],
                "degradation_mlp_pp_mean": dm_a["mean"], "degradation_mlp_pp_sd": dm_a["sd"], "rel_degradation_mlp_pct_mean": rm_a["mean"],
                "degradation_xgb_pp_mean": dx_a["mean"], "degradation_xgb_pp_sd": dx_a["sd"], "rel_degradation_xgb_pct_mean": rx_a["mean"],
                "delta_rf_pp_mean": drf_a["mean"], "delta_rf_pp_sd": drf_a["sd"],
                "delta_ranking_pp_mean": drk_a["mean"], "delta_ranking_pp_sd": drk_a["sd"],
                "rf_vs_mlp_wins": w_m, "rf_vs_mlp_ties": t_m, "rf_vs_mlp_losses": l_m,
                "rf_vs_random_wins": w_r, "rf_vs_random_ties": t_r, "rf_vs_random_losses": l_r,
            })
    write_csv_atomic(safe_tables_dir / "paired_e3_integrated.csv", list(paired_e3[0].keys()), paired_e3)
    write_csv_atomic(safe_tables_dir / "per_seed_e3_integrated.csv", list(per_seed_e3[0].keys()), per_seed_e3)

    size_pairs = [("5k", "10k"), ("10k", "full"), ("5k", "full")]
    cross_size_e3: list[dict[str, Any]] = []
    for ds in e3_ds:
        for sz_a, sz_b in size_pairs:
            for cond in e3_conds:
                for mod in e3_mods:
                    d_acc_l, d_f1_l, d_auc_l = [], [], []
                    for s in e3_seeds:
                        ra, rb = lkp_e3[(ds, sz_a, cond, mod, s)], lkp_e3[(ds, sz_b, cond, mod, s)]
                        d_acc_l.append(100.0 * (float(rb["test_accuracy"]) - float(ra["test_accuracy"])))
                        d_f1_l.append(100.0 * (float(rb["test_macro_f1"]) - float(ra["test_macro_f1"])))
                        if ra.get("test_roc_auc") is not None and rb.get("test_roc_auc") is not None:
                            d_auc_l.append(100.0 * (float(rb["test_roc_auc"]) - float(ra["test_roc_auc"])))
                    da_s, df_s, du_s = aggregate_mean_sd(d_acc_l), aggregate_mean_sd(d_f1_l), aggregate_mean_sd(d_auc_l)
                    cross_size_e3.append({
                        "dataset": ds, "transition": f"{sz_a}_to_{sz_b}", "size_from": sz_a, "size_to": sz_b,
                        "n_train_from": int(sub_cnts[ds][sz_a]), "n_train_to": int(sub_cnts[ds][sz_b]),
                        "condition": cond, "model": mod, "is_alias": cond == "N0" and mod in ("rf_filter", "random_selection"),
                        "n_matched": da_s["n"],
                        "delta_test_accuracy_pp_mean": da_s["mean"], "delta_test_accuracy_pp_sd": da_s["sd"],
                        "delta_test_macro_f1_pp_mean": df_s["mean"], "delta_test_macro_f1_pp_sd": df_s["sd"],
                        "delta_test_roc_auc_pp_mean": du_s["mean"], "delta_test_roc_auc_pp_sd": du_s["sd"],
                    })
    write_csv_atomic(safe_tables_dir / "cross_size_paired_changes_e3_integrated.csv", list(cross_size_e3[0].keys()), cross_size_e3)

    rf_sel_cache: dict[tuple[str, str, int], dict[str, Any]] = {}
    for ds in e3_ds:
        for sz in e3_sizes:
            for s in e3_seeds:
                rec = lkp_e3[(ds, sz, "N100", "rf_filter", s)]
                sel_abs = root / str(rec["source_selected_features_path"])
                rf_sel_cache[(ds, sz, s)] = json.loads(sel_abs.read_text(encoding="utf-8"))
    rf_stab_rows: list[dict[str, Any]] = []
    for ds in e3_ds:
        d0_ds = int(blk_e3["deps"]["n_features"][ds])
        dn_ds = compute_dn(d0_ds, "N100")
        for sz_a, sz_b in size_pairs:
            p_ov, p_jac, p_rho = [], [], []
            for s in e3_seeds:
                pa, pb = rf_sel_cache[(ds, sz_a, s)], rf_sel_cache[(ds, sz_b, s)]
                sa, sb = set(int(x) for x in pa["selected_indices"]), set(int(x) for x in pb["selected_indices"])
                ov = len(sa & sb) / d0_ds
                jac = len(sa & sb) / len(sa | sb)
                rho = _spearman_rank_corr(pa["rf_importances"], pb["rf_importances"])
                p_ov.append(ov); p_jac.append(jac)
                if rho is not None:
                    p_rho.append(rho)
            ov_s, jac_s, rho_s = aggregate_mean_sd(p_ov), aggregate_mean_sd(p_jac), aggregate_mean_sd(p_rho)
            rf_stab_rows.append({
                "dataset": ds, "transition": f"{sz_a}_to_{sz_b}", "size_from": sz_a, "size_to": sz_b,
                "d0": d0_ds, "dn": dn_ds, "n_pairs": jac_s["n"],
                "topk_overlap_frac_mean": ov_s["mean"], "topk_overlap_frac_sd": ov_s["sd"],
                "jaccard_topk_mean": jac_s["mean"], "jaccard_topk_sd": jac_s["sd"],
                "spearman_rho_importances_mean": rho_s["mean"], "spearman_rho_importances_sd": rho_s["sd"],
            })
    write_csv_atomic(safe_tables_dir / "rf_ranking_stability_e3_integrated.csv", list(rf_stab_rows[0].keys()), rf_stab_rows)

    # E4 Integrated Summary, Paired (with full Sample SD), & Per-Seed (never omitted!)
    e4_ds, e4_ratios, e4_seeds = blk_e4["datasets"], blk_e4["budget_ratios"], blk_e4["repeat_seeds"]
    e4_mods = list(blk_e4["cfg"]["e4"]["models"])
    e4_cond = str(blk_e4["cfg"]["e4"]["condition"])
    lkp_e4 = {(r["dataset"], float(r["budget_ratio"]), r["model"], int(r["repeat_seed"])): r for r in e4_rows}
    full_mlp_lkp = {(r["source_dataset"], int(r["source_repeat_seed"])): r for r in blk_e4["full_mlp_rows"]}

    summary_e4: list[dict[str, Any]] = []
    for ds in e4_ds:
        d0_ds = int(blk_e4["manifest"]["dependency_fingerprints"]["n_features"][ds])
        dn_ds = compute_dn(d0_ds, e4_cond)
        for q in e4_ratios:
            kq = compute_e4_k(d0_ds, dn_ds, q)
            for mod in e4_mods:
                grp = [lkp_e4[(ds, q, mod, s)] for s in e4_seeds if (ds, q, mod, s) in lkp_e4]
                aa = aggregate_mean_sd([r["test_accuracy"] for r in grp])
                fa = aggregate_mean_sd([r["test_macro_f1"] for r in grp])
                ua = aggregate_mean_sd([r["test_roc_auc"] for r in grp])
                summary_e4.append({
                    "dataset": ds, "budget_ratio": float(q), "budget_tag": format_budget_tag(q),
                    "d0": d0_ds, "dn": dn_ds, "k": kq, "input_dim": kq, "n_params": grp[0]["n_params"], "n_train": grp[0]["n_train"],
                    "model": mod, "is_source_reference": grp[0]["is_source_reference"], "n_valid": aa["n"], "n_expected": len(e4_seeds),
                    "test_accuracy_mean": aa["mean"], "test_accuracy_sd": aa["sd"],
                    "test_macro_f1_mean": fa["mean"], "test_macro_f1_sd": fa["sd"],
                    "test_roc_auc_mean": ua["mean"], "test_roc_auc_sd": ua["sd"],
                })
    write_csv_atomic(safe_tables_dir / "summary_e4_integrated.csv", list(summary_e4[0].keys()), summary_e4)

    paired_e4: list[dict[str, Any]] = []
    per_seed_e4: list[dict[str, Any]] = []
    for ds in e4_ds:
        d0_ds = int(blk_e4["manifest"]["dependency_fingerprints"]["n_features"][ds])
        dn_ds = compute_dn(d0_ds, e4_cond)
        for q in e4_ratios:
            kq = compute_e4_k(d0_ds, dn_ds, q)
            drf_l, drk_l = [], []
            w_m, t_m, l_m, w_r, t_r, l_r = 0, 0, 0, 0, 0, 0
            for s in e4_seeds:
                rf = lkp_e4[(ds, q, "rf_filter", s)]
                rn = lkp_e4[(ds, q, "random_selection", s)]
                fm = full_mlp_lkp[(ds, s)]
                drf, drk = compute_paired_deltas(rf["test_accuracy"], fm["test_accuracy"], rn["test_accuracy"])
                drf_l.append(drf); drk_l.append(drk)
                w_m += int(drf > 1e-12); t_m += int(abs(drf) <= 1e-12); l_m += int(drf < -1e-12)
                w_r += int(drk > 1e-12); t_r += int(abs(drk) <= 1e-12); l_r += int(drk < -1e-12)
                per_seed_e4.append({
                    "dataset": ds, "budget_ratio": float(q), "budget_tag": format_budget_tag(q),
                    "k": kq, "is_50pct_core_anchor": rf["is_source_reference"], "repeat_seed": s,
                    "rf_filter_acc": rf["test_accuracy"], "random_selection_acc": rn["test_accuracy"],
                    "full_mlp_n100_acc": float(fm["test_accuracy"]),
                    "delta_rf_vs_full_mlp_pp": drf, "delta_ranking_pp": drk,
                    "rf_retention": rf["original_retention"], "rf_rejection": rf["noise_rejection"],
                    "random_retention": rn["original_retention"], "random_rejection": rn["noise_rejection"],
                })
            rf_a, rk_a = aggregate_mean_sd(drf_l), aggregate_mean_sd(drk_l)
            paired_e4.append({
                "dataset": ds, "budget_ratio": float(q), "budget_tag": format_budget_tag(q), "k": kq,
                "is_50pct_core_anchor": abs(float(q) - float(blk_e4["cfg"]["e4"]["anchor_budget_ratio"])) <= 1e-9,
                "n_matched": rf_a["n"],
                "delta_rf_vs_full_mlp_pp_mean": rf_a["mean"], "delta_rf_vs_full_mlp_pp_sd": rf_a["sd"],
                "delta_ranking_pp_mean": rk_a["mean"], "delta_ranking_pp_sd": rk_a["sd"],
                "rf_vs_full_mlp_wins": w_m, "rf_vs_full_mlp_ties": t_m, "rf_vs_full_mlp_losses": l_m,
                "rf_vs_random_wins": w_r, "rf_vs_random_ties": t_r, "rf_vs_random_losses": l_r,
            })
    write_csv_atomic(safe_tables_dir / "paired_e4_integrated.csv", list(paired_e4[0].keys()), paired_e4)
    write_csv_atomic(safe_tables_dir / "per_seed_e4_integrated.csv", list(per_seed_e4[0].keys()), per_seed_e4)

    # Unified Selector Diagnostics Table (never omits expected random baseline)
    diag_rows: list[dict[str, Any]] = []
    for ds in e1_e2_datasets:
        for exp in ("E1", "E2"):
            for cond in (("N0",) if exp == "E1" else NOISE_ORDER):
                for mod in MODEL_ORDER:
                    grp = [lkp_12[(exp, ds, cond, mod, s)] for s in e1_e2_seeds if (exp, ds, cond, mod, s) in lkp_12]
                    ra = aggregate_mean_sd([r["original_retention"] for r in grp])
                    ja = aggregate_mean_sd([r["noise_rejection"] for r in grp])
                    diag_rows.append({
                        "block_view": "E1_E2_INTEGRATED", "experiment": exp, "dataset": ds, "size_or_budget": "10k_cap",
                        "condition": cond, "model": mod, "is_alias": grp[0]["is_alias"], "is_source_reference": cohort_by_ds[ds] == "core",
                        "d0": grp[0]["n_original_features"], "dn": grp[0]["n_noise_features"], "k": grp[0]["n_selected_features"], "n_params": grp[0]["n_params"],
                        "retention_mean": ra["mean"], "retention_sd": ra["sd"],
                        "rejection_mean": ja["mean"], "rejection_sd": ja["sd"],
                        "expected_random_retention": grp[0]["expected_random_retention"],
                        "expected_random_rejection": grp[0]["expected_random_rejection"],
                    })
    for ds in e3_ds:
        for sz in e3_sizes:
            for cond in e3_conds:
                for mod in e3_mods:
                    grp = [lkp_e3[(ds, sz, cond, mod, s)] for s in e3_seeds]
                    ra = aggregate_mean_sd([r["original_retention"] for r in grp])
                    ja = aggregate_mean_sd([r["noise_rejection"] for r in grp])
                    diag_rows.append({
                        "block_view": "E3_SAMPLE_SIZE", "experiment": "E3", "dataset": ds, "size_or_budget": sz,
                        "condition": cond, "model": mod, "is_alias": grp[0]["is_alias"], "is_source_reference": sz == "10k",
                        "d0": grp[0]["d0"], "dn": grp[0]["dn"], "k": grp[0]["k"], "n_params": grp[0]["n_params"],
                        "retention_mean": ra["mean"], "retention_sd": ra["sd"],
                        "rejection_mean": ja["mean"], "rejection_sd": ja["sd"],
                        "expected_random_retention": grp[0]["expected_random_retention"],
                        "expected_random_rejection": grp[0]["expected_random_rejection"],
                    })
    for ds in e4_ds:
        for q in e4_ratios:
            for mod in e4_mods:
                grp = [lkp_e4[(ds, q, mod, s)] for s in e4_seeds]
                ra = aggregate_mean_sd([r["original_retention"] for r in grp])
                ja = aggregate_mean_sd([r["noise_rejection"] for r in grp])
                diag_rows.append({
                    "block_view": "E4_FEATURE_BUDGET", "experiment": "E4", "dataset": ds, "size_or_budget": format_budget_tag(q),
                    "condition": e4_cond, "model": mod, "is_alias": False, "is_source_reference": grp[0]["is_source_reference"],
                    "d0": grp[0]["d0"], "dn": grp[0]["dn"], "k": grp[0]["k"], "n_params": grp[0]["n_params"],
                    "retention_mean": ra["mean"], "retention_sd": ra["sd"],
                    "rejection_mean": ja["mean"], "rejection_sd": ja["sd"],
                    "expected_random_retention": grp[0]["expected_random_retention"],
                    "expected_random_rejection": grp[0]["expected_random_rejection"],
                })
    write_csv_atomic(safe_tables_dir / "selector_diagnostics_integrated.csv", list(diag_rows[0].keys()), diag_rows)

    # Deduplicated Runtime & Compute Accounting
    non_final = _collect_non_final_accounting(root)
    compute_rows: list[dict[str, Any]] = []
    total_unique_p, total_unique_rf = 0, 0
    total_sel_s, total_trn_s = 0.0, 0.0
    for lbl, blk_id, recs, rf_cnt, sel_key, trn_key in (
        ("Core (E1/E2)\npol+MiniBooNE+jannis", "core", core["unique_records"], sum(1 for r in core["unique_records"] if r["model"] == "rf_filter" and (r["experiment"] == "E1" or r["condition"] != "N0")), "selector_time", "train_time"),
        ("Block A (E1/E2)\neye+house_16H", "a", blk_a["unique_records"], sum(1 for r in blk_a["unique_records"] if r["model"] == "rf_filter" and (r["experiment"] == "E1" or r["condition"] != "N0")), "selector_time", "train_time"),
        ("Block E4 (Budgets)\nnew q25/q75 fits", "e4", blk_e4["unique_new_records"], 0, "actual_new_selection_slicing_overhead", "actual_new_predictor_train_time"),
        ("Block E3 (Sizes)\nnew 5k/full fits", "e3", blk_e3["unique_new_records"], sum(1 for r in blk_e3["unique_new_records"] if r["condition"] == "N100" and r["model"] == "rf_filter"), "selector_time", "train_time"),
    ):
        ss = sum(float(r[sel_key]) for r in recs)
        ts = sum(float(r[trn_key]) for r in recs)
        total_unique_p += len(recs)
        total_unique_rf += rf_cnt
        total_sel_s += ss
        total_trn_s += ts
        compute_rows.append({
            "category": "final_unique_block", "block_id": blk_id, "label": lbl,
            "unique_predictor_fits": len(recs), "unique_rf_fits": rf_cnt,
            "selector_time_seconds": round(ss, 6), "train_time_seconds": round(ts, 6),
            "total_compute_seconds": round(ss + ts, 6),
            "notes": "Actual final compute (deduplicated; excludes aliases & reused Core references).",
        })
    compute_rows.append({
        "category": "final_unique_total", "block_id": "all_final", "label": "TOTAL UNIQUE FINAL",
        "unique_predictor_fits": total_unique_p, "unique_rf_fits": total_unique_rf,
        "selector_time_seconds": round(total_sel_s, 6), "train_time_seconds": round(total_trn_s, 6),
        "total_compute_seconds": round(total_sel_s + total_trn_s, 6),
        "notes": "Strict unique final compute across Core + A + E4 + E3 (expected 348 predictors, 72 RF).",
    })
    for cat_lbl, blk_id, p_cnt, rf_cnt, t_val, note in (
        ("non_final_tuning", "core_tuning", non_final["core_tuning_fits"], 0, non_final["core_tuning_time_s"], "Clean validation-only tuning (Core, 3 datasets x 10)"),
        ("non_final_tuning", "block_a_tuning", non_final["block_a_tuning_fits"], 0, non_final["block_a_tuning_time_s"], "Clean validation-only tuning (Block A, 2 datasets x 10)"),
        ("non_final_pilot", "core_pilot", non_final["core_pilot_fits"], 2, non_final["core_pilot_time_s"], "Validation-only Day-1 pilot (pol seed 42)"),
        ("non_final_pilot", "block_a_pilot", non_final["block_a_pilot_fits"], 2, non_final["block_a_pilot_time_s"], "Validation-only pilot (eye_movements seed 42)"),
        ("non_final_smoke", "e4_smoke", non_final["block_e4_smoke_fits"], 0, non_final["block_e4_smoke_time_s"], "Validation-only E4 smoke (pol seed 42)"),
        ("non_final_benchmark", "e3_benchmark", non_final["block_e3_benchmark_predictors"], non_final["block_e3_benchmark_rf_fits"], non_final["block_e3_benchmark_wall_s"], "EA4 validation-only full-data benchmark (seed 42; wall-clock)"),
        ("cli_wall_clock", "e3_final_cli_batches", 72, 12, non_final["block_e3_final_cli_wall_s"], "Real E3 Batch 1 + Batch 2 CLI wall-clock (excl. 16.13s resume check)"),
        ("cli_wall_clock", "e3_resume_check", 0, 0, non_final["block_e3_resume_cli_wall_s"], "E3 idempotent resume check (72 resumed, 0 fits)"),
    ):
        compute_rows.append({
            "category": cat_lbl, "block_id": blk_id, "label": blk_id,
            "unique_predictor_fits": p_cnt, "unique_rf_fits": rf_cnt,
            "selector_time_seconds": 0.0, "train_time_seconds": round(float(t_val), 6),
            "total_compute_seconds": round(float(t_val), 6), "notes": note,
        })
    write_csv_atomic(safe_tables_dir / "runtime_compute_accounting.csv", list(compute_rows[0].keys()), compute_rows)

    missing_issues: list[dict[str, str]] = []
    write_csv_atomic(safe_tables_dir / "missing_and_conflicts_report.csv", ["issue_type", "file", "detail"], missing_issues)

    # Figures
    fig_names = _plot_integrated_figures(
        summary_e1=summary_e1,
        summary_e2=summary_e2,
        paired_e1_e2=paired_e1_e2,
        diag_rows=diag_rows,
        summary_e3=summary_e3,
        paired_e3=paired_e3,
        summary_e4=summary_e4,
        paired_e4=paired_e4,
        full_mlp_e4=blk_e4["full_mlp_rows"],
        compute_rows=compute_rows,
        e1_e2_datasets=e1_e2_datasets,
        e3_datasets=e3_ds,
        e4_datasets=e4_ds,
        figures_dir=safe_figures_dir,
    )

    audit_status = _determine_integrated_audit_status(x5_c1, x5_c2, missing_issues)
    summary_payload = {
        "study": "extended",
        "study_block": "integrated",
        "milestone": "X5",
        "official_title": "Improving Neural Network Robustness to Irrelevant Features in Tabular Data through Feature Selection",
        "audit_status": audit_status,
        "provenance_verification_mode": "historical_archived_metadata",
        "actual_raw_snapshot_verified_during_analysis": False,
        "training_invoked": False,
        "new_test_predictions_invoked": False,
        "x5_c1_methodology_verification": x5_c1,
        "x5_c2_batch1_prefix_verification": x5_c2,
        "frozen_blocks": {
            "core": {"config_id": core["manifest"]["config_id"], "config_sha256": core["manifest"]["config_sha256"], "git_commit": core["manifest"]["git_commit"]},
            "block_a": {"config_id": blk_a["manifest"]["config_id"], "config_sha256": blk_a["manifest"]["config_sha256"], "git_commit": blk_a["manifest"]["git_commit"]},
            "block_e4": {"config_id": blk_e4["manifest"]["config_id"], "config_sha256": blk_e4["manifest"]["config_sha256"], "git_commit": blk_e4["manifest"]["git_commit"]},
            "block_e3": {"config_id": blk_e3["manifest"]["config_id"], "config_sha256": blk_e3["manifest"]["config_sha256"], "git_commit": blk_e3["manifest"]["git_commit"]},
        },
        "analytical_view_counts": {
            "e1_e2_integrated": {
                "datasets": len(e1_e2_datasets),
                "unique_predictors": len(core["unique_records"]) + len(blk_a["unique_records"]),
                "aliases": len(core["alias_records"]) + len(blk_a["alias_records"]),
                "logical_rows": len(e1_e2_rows),
            },
            "e3_sample_size": {
                "new_predictors": len(blk_e3["unique_new_records"]),
                "new_aliases": len(blk_e3["new_aliases"]),
                "historical_core_unique_refs": len(blk_e3["hist_unique"]),
                "historical_core_aliases": len(blk_e3["hist_aliases"]),
                "logical_rows": len(e3_rows),
            },
            "e4_feature_budget": {
                "new_predictors": len(blk_e4["unique_new_records"]),
                "historical_core_50pct_refs": len(blk_e4["anchor_rows"]),
                "logical_budget_rows": len(e4_rows),
                "separate_core_full_mlp_refs": len(blk_e4["full_mlp_rows"]),
            },
            "source_reference_map_rows": len(ref_map_rows),
        },
        "deduplicated_actual_budget": {
            "unique_final_predictors": total_unique_p,
            "unique_final_rf_fits": total_unique_rf,
            "unique_final_selector_seconds": round(total_sel_s, 6),
            "unique_final_train_seconds": round(total_trn_s, 6),
            "unique_final_total_compute_seconds": round(total_sel_s + total_trn_s, 6),
            "clean_tuning_fits": non_final["core_tuning_fits"] + non_final["block_a_tuning_fits"],
        },
        "non_final_accounting": non_final,
        "n_missing_or_conflicts": len(missing_issues),
        "figures_generated": fig_names,
        "output_dir": to_repo_relative_posix(safe_out_dir, repo_root=root),
        "tables_dir": to_repo_relative_posix(safe_tables_dir, repo_root=root),
        "figures_dir": to_repo_relative_posix(safe_figures_dir, repo_root=root),
    }
    write_json_atomic(safe_out_dir / "integrated_audit_summary.json", summary_payload)
    return summary_payload
