"""Extended Study Block E3 (Training Sample Size Sensitivity): full-pool audit, nested subsets, noise bridge, 10k audit, benchmark, final runner, and analyzer."""

from __future__ import annotations

import copy
import csv
import gc
import hashlib
import json
import math
import sys
import threading
import time
import traceback
import tracemalloc
from collections import defaultdict
from ctypes import POINTER, Structure, WinDLL, byref, sizeof, wintypes
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Callable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

from src.config import (
    collect_environment_metadata,
    compute_canonical_hash,
    compute_config_sha256,
    compute_effective_model_config_hash,
    compute_execution_key,
    compute_scientific_cell_key,
    derive_model_seed,
    derive_noise_seeds,
    derive_selector_seed,
)
from src.data import (
    TrainingBundle,
    apply_duplicate_policy,
    build_holdout_bundle,
    compute_dataframe_snapshot_sha256,
    encode_binary_target,
    fetch_openml_dataset,
)
from src.ext_config import (
    build_block_e3_freeze_scope,
    compute_ext_execution_key,
    compute_ext_scientific_cell_key,
    compute_subset_id,
    derive_e3_extra_noise_seed,
    resolve_safe_extension_path,
    to_repo_relative_posix,
    validate_extension_freeze_manifest,
    verify_split_manifest_integrity,
)
from src.feature_selection import apply_selected_features, select_random_features, select_rf_features
from src.metrics import aggregate_mean_sd, compute_selection_diagnostics
from src.models import evaluate_model, train_mlp, train_xgboost
from src.noise import (
    compute_actual_noise_ratio,
    compute_dn,
    generate_split_noise_pool,
    inject_noise_split,
    inject_training_bundle_noise,
)
from src.preprocessing import preprocess_training_bundle, transform_features
from src.storage import (
    CANONICAL_CSV_COLUMNS,
    next_attempt_id,
    write_csv_atomic,
    write_environment_manifest,
    write_failed_run_atomic,
    write_json_atomic,
    write_run_record_atomic,
    write_selected_features_atomic,
)

E3_NON_BLOCKING_ISSUE_TYPES: frozenset[str] = frozenset({
    "missing_unique_cell",
    "failed_or_incomplete_excluded",
})


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _to_int_or_none(val: Any) -> int | None:
    if val is None or val == "" or str(val).upper() == "NA":
        return None
    if isinstance(val, bool):
        return None
    try:
        f = float(val)
        if not math.isfinite(f) or not f.is_integer():
            return None
        return int(f)
    except (TypeError, ValueError):
        return None


def _to_float_or_none(val: Any) -> float | None:
    if val is None or val == "" or str(val).upper() == "NA":
        return None
    if isinstance(val, bool):
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _is_portable_rel_str(path_val: Any) -> bool:
    if not isinstance(path_val, str) or not path_val.strip():
        return False
    if path_val.startswith(("/", "\\", "~")) or ":" in path_val:
        return False
    if PureWindowsPath(path_val).is_absolute() or PurePosixPath(path_val).is_absolute():
        return False
    return ".." not in Path(path_val).parts


def _assert_block_e3(cfg: dict[str, Any]) -> str:
    if cfg.get("study") != "extended" or cfg.get("study_block") != "e3":
        raise ValueError(f"Expected Block E3 config, got study_block={cfg.get('study_block')!r}.")
    return str(cfg["paths"]["output_root"])


def get_e3_dataset_policy(dataset_name: str, cfg: dict[str, Any], policy_key: str) -> str:
    """Resolve explicit dataset policy for Block E3 (no fallback to pending_preflight)."""
    ds_cfg = cfg.get("datasets", {}).get(dataset_name, {})
    if policy_key in ds_cfg:
        val = str(ds_cfg[policy_key])
    else:
        val = str(cfg.get("split", {}).get(policy_key, "pending_preflight"))
    if val == "pending_preflight":
        raise ValueError(f"Block E3 dataset {dataset_name!r} has unresolved {policy_key}='pending_preflight'.")
    return val


def expected_mlp_n_params(input_dim: int, hidden_dims: Sequence[int]) -> int:
    """Compute exact trainable scalar parameter count of TabularMLP."""
    total = 0
    prev = int(input_dim)
    for h in hidden_dims:
        h_int = int(h)
        total += (prev + 1) * h_int
        prev = h_int
    total += (prev + 1) * 1
    return int(total)


def _model_family(model_id: str) -> str:
    return "xgboost" if model_id == "xgboost" else "mlp"


def _selected_arch_key(model_id: str) -> str:
    return "xgboost" if model_id == "xgboost" else "mlp"


def _resolve_core_paths(cfg: dict[str, Any], root: Path) -> dict[str, Path]:
    core_ref = cfg["core_reference"]
    return {
        "core_cfg": root / str(core_ref["core_config_path"]),
        "core_freeze_manifest": root / str(core_ref["core_freeze_manifest"]),
        "core_raw_dir": root / str(core_ref["core_raw_dir"]),
        "core_selected_dir": root / str(core_ref["core_selected_features_dir"]),
        "core_manifests_dir": root / str(core_ref["core_manifests_dir"]),
    }


def _load_verified_core_config_and_manifest(
    cfg: dict[str, Any],
    root: Path,
) -> tuple[dict[str, Any], str, dict[str, Any], str]:
    """Load and verify immutable Core config and Core freeze manifest strictly (fail-closed)."""
    paths = _resolve_core_paths(cfg, root)
    expected_core_sha = str(cfg["core_reference"]["expected_core_config_sha256"])
    core_cfg_path = paths["core_cfg"]
    if not core_cfg_path.exists():
        raise FileNotFoundError(f"Core config missing: {core_cfg_path}")
    with core_cfg_path.open("r", encoding="utf-8") as f:
        core_cfg = yaml.safe_load(f)
    if not isinstance(core_cfg, dict):
        raise ValueError(f"Invalid Core config YAML: {core_cfg_path}")
    actual_core_sha = compute_config_sha256(core_cfg)
    if actual_core_sha != expected_core_sha:
        raise ValueError(f"Core config SHA mismatch: expected={expected_core_sha}, actual={actual_core_sha}.")

    core_fm_path = paths["core_freeze_manifest"]
    if not core_fm_path.exists():
        raise FileNotFoundError(f"Core freeze manifest missing: {core_fm_path}")
    core_fm = json.loads(core_fm_path.read_text(encoding="utf-8"))
    if not isinstance(core_fm, dict):
        raise ValueError(f"Invalid Core freeze manifest JSON: {core_fm_path}")
    if core_fm.get("manifest_kind") not in (None, "core"):
        raise ValueError(f"Unexpected core manifest_kind={core_fm.get('manifest_kind')!r}.")
    if core_fm.get("config_sha256") != actual_core_sha or not core_fm.get("config_id"):
        raise ValueError("Core freeze manifest config_sha256 / config_id mismatch.")
    core_fm_sha = _sha256_file(core_fm_path)
    return core_cfg, actual_core_sha, core_fm, core_fm_sha


def _load_processed_dataset_frame(
    ds: str,
    cfg: dict[str, Any],
    root: Path,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, np.ndarray, str, str, dict[str, Any]]:
    """Fetch OpenML snapshot from local cache, apply approved D6 policy, encode target."""
    ds_cfg = cfg["datasets"][ds]
    oid = int(ds_cfg["openml_id"])
    cache_dir = resolve_safe_extension_path(cfg["paths"]["data_cache"], "data/cache", repo_root=root)
    X_raw, y_raw, _ = fetch_openml_dataset(openml_id=oid, cache_dir=cache_dir)
    raw_sha = compute_dataframe_snapshot_sha256(X_raw, y_raw)

    dup_pol = get_e3_dataset_policy(ds, cfg, "duplicate_policy")
    sentinel_val = float(ds_cfg.get("sentinel_value", -999.0))
    X_proc, y_proc, _ = apply_duplicate_policy(X_raw, y_raw, dup_pol, sentinel_value=sentinel_val)
    proc_sha = compute_dataframe_snapshot_sha256(X_proc, y_proc)
    y_bin, target_mapping = encode_binary_target(y_proc)
    return X_raw, y_raw, X_proc, y_bin, raw_sha, proc_sha, target_mapping


def _read_single_csv_row(csv_path: Path) -> tuple[dict[str, str] | None, str | None]:
    try:
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames or []
            if tuple(fieldnames) != CANONICAL_CSV_COLUMNS:
                return None, f"Unexpected CSV columns in {csv_path.name}"
            rows = list(reader)
        if len(rows) != 1:
            return None, f"Expected 1 CSV row in {csv_path.name}, found {len(rows)}"
        return rows[0], None
    except Exception as exc:
        return None, str(exc)


def _canonical_int_list_sha256(vals: Sequence[int]) -> str:
    payload = [int(v) for v in vals]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode("utf-8")).hexdigest()


def _class_counts_dict(y_arr: np.ndarray, indices: Sequence[int]) -> tuple[dict[str, int], float]:
    ys = y_arr[np.asarray(indices, dtype=np.int64)]
    c0 = int((ys == 0).sum())
    c1 = int((ys == 1).sum())
    pos_rate = float(c1 / len(ys)) if len(ys) > 0 else 0.0
    return {"0": c0, "1": c1}, pos_rate


# ---------------------------------------------------------------------------
# 1. Full Training-Pool Integrity Audit
# ---------------------------------------------------------------------------


def audit_e3_full_pool_integrity(
    cfg: dict[str, Any],
    repo_root: Path | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Audit full train_full (incl. Core unused rows), val, and test integrity without holdout leakage into modeling."""
    output_root = _assert_block_e3(cfg)
    root = (repo_root or Path.cwd()).resolve()
    issues: list[dict[str, Any]] = []
    ds_reports: dict[str, Any] = {}

    try:
        _, _, _, core_fm_sha = _load_verified_core_config_and_manifest(cfg, root)
    except Exception as exc:
        report = {
            "audit_gate": "E3_FULL_POOL_INTEGRITY",
            "status": "FAIL",
            "issues": [{"issue": "core_provenance_error", "detail": str(exc)}],
            "datasets": {},
        }
        if output_path is not None:
            safe_out = resolve_safe_extension_path(output_path, output_root, repo_root=root) if not output_path.is_absolute() else output_path
            write_json_atomic(safe_out, report)
        return report

    core_manifests = _resolve_core_paths(cfg, root)["core_manifests_dir"]

    for ds, ds_cfg in cfg.get("datasets", {}).items():
        oid = int(ds_cfg["openml_id"])
        dup_pol = get_e3_dataset_policy(ds, cfg, "duplicate_policy")
        try:
            _, _, X_proc, y_bin, raw_sha, proc_sha, target_mapping = _load_processed_dataset_frame(ds, cfg, root)
        except Exception as exc:
            issues.append({"dataset": ds, "issue": "dataset_load_failed", "detail": str(exc)})
            continue

        sp_path = core_manifests / f"split_{ds}.json"
        pf_path = core_manifests / f"preflight_{ds}.json"
        if not sp_path.exists() or not pf_path.exists():
            issues.append({"dataset": ds, "issue": "missing_core_manifests", "detail": f"{sp_path} / {pf_path}"})
            continue

        sp_obj = json.loads(sp_path.read_text(encoding="utf-8"))
        pf_obj = json.loads(pf_path.read_text(encoding="utf-8"))
        try:
            sp_ver = verify_split_manifest_integrity(sp_obj, split_path=sp_path)
        except Exception as exc:
            issues.append({"dataset": ds, "issue": "invalid_core_split_manifest", "detail": str(exc)})
            continue

        if int(sp_obj.get("openml_id", -1)) != oid or int(pf_obj.get("openml", {}).get("openml_id", -1)) != oid:
            issues.append({"dataset": ds, "issue": "openml_id_mismatch", "detail": str(oid)})
        if str(sp_obj.get("raw_snapshot_sha256")) != raw_sha or str(pf_obj.get("raw_snapshot_sha256")) != raw_sha:
            issues.append({"dataset": ds, "issue": "raw_snapshot_sha256_mismatch", "detail": raw_sha})
        sp_proc = str(sp_obj.get("processed_snapshot_sha256", sp_obj.get("snapshot_sha256", "")))
        if sp_proc != proc_sha or str(pf_obj.get("processed_snapshot_sha256")) != proc_sha:
            issues.append({"dataset": ds, "issue": "processed_snapshot_sha256_mismatch", "detail": proc_sha})

        sp_dup = str(sp_obj.get("duplicate_policy", ""))
        if sp_dup != dup_pol:
            if ds == "jannis" and dup_pol == "none" and sp_dup == "pending_preflight" and int(sp_obj.get("n_rows_dropped", 0)) == 0 and raw_sha == proc_sha:
                pass  # E4-F6 restricted historical equivalence for jannis only
            else:
                issues.append({"dataset": ds, "issue": "duplicate_policy_mismatch", "detail": f"cfg={dup_pol}, split={sp_dup}"})

        n_total_proc = int(len(X_proc))
        if int(sp_ver["counts"]["n_total"]) != n_total_proc:
            issues.append({"dataset": ds, "issue": "n_total_mismatch", "detail": f"{sp_ver['counts']['n_total']} != {n_total_proc}"})

        tf_idx = [int(i) for i in sp_obj["train_full_indices"]]
        tu_idx = [int(i) for i in sp_obj["train_used_indices"]]
        va_idx = [int(i) for i in sp_obj["val_indices"]]
        te_idx = [int(i) for i in sp_obj["test_indices"]]
        tu_set = set(tu_idx)
        td_idx = [i for i in tf_idx if i not in tu_set]

        non_numeric_cols = [str(c) for c in X_proc.columns if not pd.api.types.is_numeric_dtype(X_proc[c])]
        if non_numeric_cols:
            issues.append({"dataset": ds, "issue": "non_numeric_columns", "detail": str(non_numeric_cols)})

        arr_all = X_proc.to_numpy(dtype=np.float64)
        nan_tf = int(np.isnan(arr_all[tf_idx]).sum())
        inf_tf = int((~np.isfinite(arr_all[tf_idx])).sum())
        nan_va = int(np.isnan(arr_all[va_idx]).sum())
        inf_va = int((~np.isfinite(arr_all[va_idx])).sum())
        nan_te = int(np.isnan(arr_all[te_idx]).sum())
        inf_te = int((~np.isfinite(arr_all[te_idx])).sum())
        const_tf = [str(X_proc.columns[j]) for j in range(X_proc.shape[1]) if float(np.nanstd(arr_all[tf_idx, j])) == 0.0]
        const_tu = [str(X_proc.columns[j]) for j in range(X_proc.shape[1]) if float(np.nanstd(arr_all[tu_idx, j])) == 0.0]

        if nan_tf + inf_tf + nan_va + inf_va + nan_te + inf_te > 0:
            issues.append({"dataset": ds, "issue": "non_finite_values", "detail": f"tf={nan_tf+inf_tf}, va={nan_va+inf_va}, te={nan_te+inf_te}"})
        if const_tf or const_tu:
            issues.append({"dataset": ds, "issue": "constant_columns", "detail": f"tf={const_tf}, tu={const_tu}"})

        # Exact feature-vector hash check within train_full and across train_full / val / test
        def _row_bytes(idxs: Sequence[int]) -> list[bytes]:
            sub = np.ascontiguousarray(arr_all[idxs], dtype=np.float64)
            return [sub[i].tobytes() for i in range(len(idxs))]

        h_tf = _row_bytes(tf_idx)
        h_va = _row_bytes(va_idx)
        h_te = _row_bytes(te_idx)

        tf_labels_by_feat: dict[bytes, set[int]] = defaultdict(set)
        for h, pos in zip(h_tf, tf_idx):
            tf_labels_by_feat[h].add(int(y_bin[pos]))
        n_tf_exact_feat_dup_extra = len(h_tf) - len(set(h_tf))
        n_tf_conflicting_feat_groups = sum(1 for lbls in tf_labels_by_feat.values() if len(lbls) > 1)

        all_labels_by_feat: dict[bytes, set[int]] = defaultdict(set)
        for hs, idxs in ((h_tf, tf_idx), (h_va, va_idx), (h_te, te_idx)):
            for h, pos in zip(hs, idxs):
                all_labels_by_feat[h].add(int(y_bin[pos]))

        set_tf, set_va, set_te = set(h_tf), set(h_va), set(h_te)
        ov_tf_va = set_tf & set_va
        ov_tf_te = set_tf & set_te
        ov_va_te = set_va & set_te
        xy_tf = {(h, int(y_bin[pos])) for h, pos in zip(h_tf, tf_idx)}
        xy_va = {(h, int(y_bin[pos])) for h, pos in zip(h_va, va_idx)}
        xy_te = {(h, int(y_bin[pos])) for h, pos in zip(h_te, te_idx)}
        cross_conflicting = sum(1 for h in (ov_tf_va | ov_tf_te | ov_va_te) if len(all_labels_by_feat[h]) > 1)

        if (
            n_tf_exact_feat_dup_extra > 0
            or n_tf_conflicting_feat_groups > 0
            or len(ov_tf_va) > 0
            or len(ov_tf_te) > 0
            or len(ov_va_te) > 0
            or cross_conflicting > 0
        ):
            issues.append({
                "dataset": ds,
                "issue": "unexpected_feature_duplicates_or_cross_split_overlap",
                "detail": (
                    f"tf_extra={n_tf_exact_feat_dup_extra}, tf_conflict={n_tf_conflicting_feat_groups}, "
                    f"ov_tf_va={len(ov_tf_va)}, ov_tf_te={len(ov_tf_te)}, ov_va_te={len(ov_va_te)}, "
                    f"cross_conflicting={cross_conflicting}"
                ),
            })

        tf_counts, tf_pos = _class_counts_dict(y_bin, tf_idx)
        tu_counts, tu_pos = _class_counts_dict(y_bin, tu_idx)
        td_counts, td_pos = _class_counts_dict(y_bin, td_idx)
        va_counts, _ = _class_counts_dict(y_bin, va_idx)
        te_counts, _ = _class_counts_dict(y_bin, te_idx)

        ds_reports[ds] = {
            "openml_id": oid,
            "duplicate_policy": dup_pol,
            "core_split_duplicate_policy": sp_dup,
            "core_freeze_manifest_sha256": core_fm_sha,
            "split_id": sp_ver["split_id"],
            "split_manifest_sha256": sp_ver["split_manifest_sha256"],
            "split_content_sha256": sp_ver["split_content_sha256"],
            "preflight_manifest_sha256": _sha256_file(pf_path),
            "raw_snapshot_sha256": raw_sha,
            "processed_snapshot_sha256": proc_sha,
            "d0": int(X_proc.shape[1]),
            "target_mapping": target_mapping,
            "counts": {
                "n_total": n_total_proc,
                "n_train_full": len(tf_idx),
                "n_train_used_10k": len(tu_idx),
                "n_train_discarded_extra": len(td_idx),
                "n_val": len(va_idx),
                "n_test": len(te_idx),
            },
            "class_distributions": {
                "train_full": {"counts": tf_counts, "positive_rate": tf_pos},
                "train_used_10k": {"counts": tu_counts, "positive_rate": tu_pos},
                "train_discarded_extra": {"counts": td_counts, "positive_rate": td_pos},
                "val": {"counts": va_counts},
                "test": {"counts": te_counts},
            },
            "integrity_checks": {
                "non_numeric_columns": non_numeric_cols,
                "nan_counts": {"train_full": nan_tf, "val": nan_va, "test": nan_te},
                "inf_counts": {"train_full": inf_tf, "val": inf_va, "test": inf_te},
                "constant_columns_train_full": const_tf,
                "constant_columns_train_used": const_tu,
                "train_full_exact_feature_duplicates_extra": n_tf_exact_feat_dup_extra,
                "train_full_conflicting_label_groups": n_tf_conflicting_feat_groups,
                "cross_split_feature_overlaps": {
                    "train_full_vs_val": len(ov_tf_va),
                    "train_full_vs_test": len(ov_tf_te),
                    "val_vs_test": len(ov_va_te),
                },
                "cross_split_exact_xy_overlaps": {
                    "train_full_vs_val": len(xy_tf & xy_va),
                    "train_full_vs_test": len(xy_tf & xy_te),
                },
                "cross_split_conflicting_label_groups": cross_conflicting,
            },
        }

    status = "PASS" if (not issues and len(ds_reports) == len(cfg.get("datasets", {}))) else "FAIL"
    report = {
        "audit_gate": "E3_FULL_POOL_INTEGRITY",
        "study": "extended",
        "study_block": "e3",
        "status": status,
        "holdout_rows_used_in_modeling": False,
        "datasets": ds_reports,
        "issues": issues,
    }
    if output_path is not None:
        safe_out = resolve_safe_extension_path(output_path, output_root, repo_root=root) if not output_path.is_absolute() else output_path
        write_json_atomic(safe_out, report)
    return report


# ---------------------------------------------------------------------------
# 2. Nested Training Subset Manifests
# ---------------------------------------------------------------------------


def verify_e3_subset_manifest(
    subset_manifest: dict[str, Any],
    core_split_manifest: dict[str, Any],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Strictly verify nested S5 subset S10 subset Sfull invariants, ordering, hashes, and fixed holdouts."""
    sp_ver = verify_split_manifest_integrity(core_split_manifest)
    ds = str(subset_manifest.get("dataset", ""))
    if str(subset_manifest.get("parent_split_id")) != sp_ver["split_id"]:
        raise ValueError(f"{ds}: parent_split_id mismatch {subset_manifest.get('parent_split_id')!r} != {sp_ver['split_id']!r}.")

    tf_pos = [int(i) for i in core_split_manifest["train_full_indices"]]
    tu_pos = [int(i) for i in core_split_manifest["train_used_indices"]]
    tf_orig = [int(i) for i in core_split_manifest["train_full_original_row_ids"]]
    tu_orig = [int(i) for i in core_split_manifest["train_used_original_row_ids"]]
    va_pos = [int(i) for i in core_split_manifest["val_indices"]]
    te_pos = [int(i) for i in core_split_manifest["test_indices"]]
    va_orig = [int(i) for i in core_split_manifest["val_original_row_ids"]]
    te_orig = [int(i) for i in core_split_manifest["test_original_row_ids"]]

    pos_to_orig = {p: o for p, o in zip(tf_pos, tf_orig)}
    val_set = set(va_pos)
    test_set = set(te_pos)
    val_orig_set = set(va_orig)
    test_orig_set = set(te_orig)

    fixed_ho = subset_manifest.get("fixed_holdouts", {})
    if (
        fixed_ho.get("val_indices") != va_pos
        or fixed_ho.get("val_original_row_ids") != va_orig
        or fixed_ho.get("val_ordered_row_ids_sha256") != _canonical_int_list_sha256(va_orig)
        or fixed_ho.get("test_indices") != te_pos
        or fixed_ho.get("test_original_row_ids") != te_orig
        or fixed_ho.get("test_ordered_row_ids_sha256") != _canonical_int_list_sha256(te_orig)
    ):
        raise ValueError(f"{ds}: fixed_holdouts do not match canonical Core val/test splits.")

    sizes_cfg = cfg["e3"]["sizes"]
    expected_labels = [str(s["label"]) for s in sizes_cfg]
    subsets = subset_manifest.get("subsets", {})
    if list(subsets.keys()) != expected_labels and set(subsets.keys()) != set(expected_labels):
        raise ValueError(f"{ds}: subset labels {list(subsets.keys())} != expected {expected_labels}.")

    seen_subset_ids: set[str] = set()
    by_label_pos: dict[str, list[int]] = {}
    by_label_orig: dict[str, list[int]] = {}

    for s_cfg in sizes_cfg:
        lbl = str(s_cfg["label"])
        entry = subsets.get(lbl)
        if not isinstance(entry, dict):
            raise ValueError(f"{ds}: missing subset entry {lbl!r}.")
        pos_list = entry.get("train_indices")
        orig_list = entry.get("train_original_row_ids")
        if not isinstance(pos_list, list) or not isinstance(orig_list, list) or len(pos_list) != len(orig_list) or len(pos_list) == 0:
            raise ValueError(f"{ds}/{lbl}: invalid train_indices / train_original_row_ids.")
        if not all(isinstance(v, int) and not isinstance(v, bool) for v in pos_list) or any(pos_list[i] >= pos_list[i + 1] for i in range(len(pos_list) - 1)):
            raise ValueError(f"{ds}/{lbl}: train_indices must be strictly increasing integers.")
        if not all(isinstance(v, int) and not isinstance(v, bool) for v in orig_list) or any(orig_list[i] >= orig_list[i + 1] for i in range(len(orig_list) - 1)):
            raise ValueError(f"{ds}/{lbl}: train_original_row_ids must be strictly increasing integers.")
        if [pos_to_orig.get(p) for p in pos_list] != orig_list:
            raise ValueError(f"{ds}/{lbl}: train_indices -> original_row_ids mapping mismatch.")
        if int(entry.get("n_train", -1)) != len(pos_list):
            raise ValueError(f"{ds}/{lbl}: n_train mismatch.")
        if s_cfg["train_cap"] is not None and len(pos_list) != min(int(s_cfg["train_cap"]), len(tf_pos)):
            raise ValueError(f"{ds}/{lbl}: length {len(pos_list)} != expected cap {s_cfg['train_cap']}.")
        if s_cfg.get("is_anchor", False) and (pos_list != tu_pos or orig_list != tu_orig):
            raise ValueError(f"{ds}/{lbl}: anchor subset does not match Core train_used.")
        if lbl == "full" and (pos_list != tf_pos or orig_list != tf_orig):
            raise ValueError(f"{ds}/{lbl}: full subset does not match Core train_full.")
        if not set(pos_list).isdisjoint(val_set) or not set(pos_list).isdisjoint(test_set):
            raise ValueError(f"{ds}/{lbl}: holdout positions leaked into training subset.")
        if not set(orig_list).isdisjoint(val_orig_set) or not set(orig_list).isdisjoint(test_orig_set):
            raise ValueError(f"{ds}/{lbl}: holdout original_row_ids leaked into training subset.")

        exp_sub_id = compute_subset_id(orig_list)
        if entry.get("subset_id") != exp_sub_id:
            raise ValueError(f"{ds}/{lbl}: subset_id mismatch {entry.get('subset_id')!r} != {exp_sub_id!r}.")
        if exp_sub_id in seen_subset_ids:
            raise ValueError(f"{ds}/{lbl}: duplicate subset_id {exp_sub_id!r}.")
        seen_subset_ids.add(exp_sub_id)

        if entry.get("ordered_positions_sha256") != _canonical_int_list_sha256(pos_list):
            raise ValueError(f"{ds}/{lbl}: ordered_positions_sha256 mismatch.")
        if entry.get("ordered_row_ids_sha256") != _canonical_int_list_sha256(orig_list):
            raise ValueError(f"{ds}/{lbl}: ordered_row_ids_sha256 mismatch.")

        counts = entry.get("class_counts", {})
        if int(counts.get("0", -1)) + int(counts.get("1", -1)) != len(pos_list):
            raise ValueError(f"{ds}/{lbl}: class_counts sum mismatch.")

        by_label_pos[lbl] = pos_list
        by_label_orig[lbl] = orig_list

    # Strict nesting S5 < S10 < Sfull across ordered caps
    ordered_labels = expected_labels
    for i in range(len(ordered_labels) - 1):
        small, big = ordered_labels[i], ordered_labels[i + 1]
        if not set(by_label_pos[small]).issubset(set(by_label_pos[big])) or len(by_label_pos[small]) >= len(by_label_pos[big]):
            raise ValueError(f"{ds}: nesting violated between {small!r} ({len(by_label_pos[small])}) and {big!r} ({len(by_label_pos[big])}).")
        if not set(by_label_orig[small]).issubset(set(by_label_orig[big])):
            raise ValueError(f"{ds}: original row ID nesting violated between {small!r} and {big!r}.")

    return {"status": "PASS", "dataset": ds, "subset_ids": {k: subsets[k]["subset_id"] for k in ordered_labels}}


def build_e3_subset_manifests(
    cfg: dict[str, Any],
    repo_root: Path | None = None,
    write_files: bool = True,
) -> dict[str, dict[str, Any]]:
    """Build and strictly verify nested S5 subset S10 subset Sfull manifests anchored on Core train_used."""
    output_root = _assert_block_e3(cfg)
    root = (repo_root or Path.cwd()).resolve()
    core_manifests = _resolve_core_paths(cfg, root)["core_manifests_dir"]
    sub_seed = int(cfg["e3"]["subset_subsample_seed"])
    sizes_cfg = cfg["e3"]["sizes"]
    manifests_out: dict[str, dict[str, Any]] = {}

    for ds in cfg.get("datasets", {}):
        _, _, X_proc, y_bin, raw_sha, proc_sha, _ = _load_processed_dataset_frame(ds, cfg, root)
        sp_path = core_manifests / f"split_{ds}.json"
        sp_obj = json.loads(sp_path.read_text(encoding="utf-8"))
        sp_ver = verify_split_manifest_integrity(sp_obj, split_path=sp_path)

        tf_pos = [int(i) for i in sp_obj["train_full_indices"]]
        tu_pos = [int(i) for i in sp_obj["train_used_indices"]]
        tf_orig = [int(i) for i in sp_obj["train_full_original_row_ids"]]
        tu_orig = [int(i) for i in sp_obj["train_used_original_row_ids"]]
        va_pos = [int(i) for i in sp_obj["val_indices"]]
        te_pos = [int(i) for i in sp_obj["test_indices"]]
        va_orig = [int(i) for i in sp_obj["val_original_row_ids"]]
        te_orig = [int(i) for i in sp_obj["test_original_row_ids"]]
        pos_to_orig = {p: o for p, o in zip(tf_pos, tf_orig)}

        subsets_payload: dict[str, Any] = {}
        for s_cfg in sizes_cfg:
            lbl = str(s_cfg["label"])
            cap = s_cfg["train_cap"]
            is_anchor = bool(s_cfg.get("is_anchor", False))
            if is_anchor:
                sel_pos = list(tu_pos)
                algo = "exact_core_train_used_anchor"
                seed_used = int(sp_obj["subsample_seed"])
            elif cap is None:
                sel_pos = list(tf_pos)
                algo = "exact_core_train_full_partition"
                seed_used = int(sp_obj["split_seed"])
            else:
                cap_int = int(cap)
                if cap_int >= len(tu_pos):
                    raise ValueError(f"{ds}/{lbl}: smaller subset cap {cap_int} must be strictly < anchor {len(tu_pos)}.")
                picked, _ = train_test_split(
                    np.asarray(tu_pos, dtype=np.int64),
                    train_size=cap_int,
                    stratify=y_bin[np.asarray(tu_pos, dtype=np.int64)],
                    random_state=sub_seed,
                )
                sel_pos = np.sort(picked).tolist()
                algo = "stratified_subsample_from_S10"
                seed_used = sub_seed

            sel_orig = [pos_to_orig[p] for p in sel_pos]
            c_counts, pos_rate = _class_counts_dict(y_bin, sel_pos)
            subsets_payload[lbl] = {
                "size_label": lbl,
                "is_anchor": is_anchor,
                "n_train": len(sel_pos),
                "subset_id": compute_subset_id(sel_orig),
                "train_indices": sel_pos,
                "train_original_row_ids": sel_orig,
                "ordered_positions_sha256": _canonical_int_list_sha256(sel_pos),
                "ordered_row_ids_sha256": _canonical_int_list_sha256(sel_orig),
                "class_counts": c_counts,
                "positive_rate": pos_rate,
                "subsample_algorithm": algo,
                "subsample_seed": seed_used,
            }

        manifest = {
            "manifest_kind": "e3_nested_subsets",
            "study": "extended",
            "study_block": "e3",
            "dataset": ds,
            "openml_id": int(cfg["datasets"][ds]["openml_id"]),
            "d0": int(X_proc.shape[1]),
            "parent_split_id": sp_ver["split_id"],
            "raw_snapshot_sha256": raw_sha,
            "processed_snapshot_sha256": proc_sha,
            "fixed_holdouts": {
                "val_indices": va_pos,
                "val_original_row_ids": va_orig,
                "val_ordered_row_ids_sha256": _canonical_int_list_sha256(va_orig),
                "n_val": len(va_pos),
                "test_indices": te_pos,
                "test_original_row_ids": te_orig,
                "test_ordered_row_ids_sha256": _canonical_int_list_sha256(te_orig),
                "n_test": len(te_pos),
            },
            "subsets": subsets_payload,
        }
        verify_e3_subset_manifest(manifest, sp_obj, cfg)
        if write_files:
            out_p = resolve_safe_extension_path(
                f"{cfg['paths']['manifests_dir']}/subsets_{ds}.json",
                output_root,
                repo_root=root,
            )
            write_json_atomic(out_p, manifest)
        manifests_out[ds] = manifest

    return manifests_out


# ---------------------------------------------------------------------------
# 3. Row-Aligned Noise Bridge (EA3 / EP3.2)
# ---------------------------------------------------------------------------


def _noise_pool_fingerprint(pool: np.ndarray) -> str:
    arr = np.ascontiguousarray(pool, dtype=np.float64)
    return hashlib.sha256(arr.tobytes()).hexdigest()[:16]


def build_e3_noise_bridge(
    dataset: str,
    repeat_seed: int,
    d0: int,
    subset_manifest: dict[str, Any],
    *,
    include_test: bool = False,
    expected_core_fp: dict[str, str] | None = None,
    extra_domain: str = "E3_train_extra_v1",
    scheme_version: str = "v1",
) -> dict[str, Any]:
    """Build row-aligned N100 IID N(0,1) noise pools across 5k/10k/full and verify byte-exact shared rows.

    Never reads target labels. Never generates test noise unless include_test=True.
    """
    subsets = subset_manifest["subsets"]
    s5_orig = [int(x) for x in subsets["5k"]["train_original_row_ids"]]
    s10_orig = [int(x) for x in subsets["10k"]["train_original_row_ids"]]
    sfull_orig = [int(x) for x in subsets["full"]["train_original_row_ids"]]

    s10_set = set(s10_orig)
    extra_orig = [rid for rid in sfull_orig if rid not in s10_set]

    core_nseeds = derive_noise_seeds(dataset, int(repeat_seed), scheme_version=scheme_version)
    extra_seed = derive_e3_extra_noise_seed(dataset, int(repeat_seed), domain=extra_domain, scheme_version=scheme_version)
    if extra_seed in set(core_nseeds.values()):
        raise AssertionError(f"Noise seed collision for {(dataset, repeat_seed)}: extra={extra_seed}")

    # 1. Exact Core 10k N100 train pool (ordered by s10_orig)
    pool_10k = generate_split_noise_pool(len(s10_orig), d0, core_nseeds["train"])
    fp_10k = _noise_pool_fingerprint(pool_10k)
    if expected_core_fp is not None and expected_core_fp.get("train") != fp_10k:
        raise ValueError(
            f"{dataset}/seed{repeat_seed}: Core 10k train noise fingerprint mismatch: expected={expected_core_fp.get('train')!r}, got={fp_10k!r}."
        )

    map_10k = {rid: pool_10k[i] for i, rid in enumerate(s10_orig)}

    # 2. Extra rows (train_full \ S10) in canonical ascending original row ID order
    if extra_orig:
        pool_extra = generate_split_noise_pool(len(extra_orig), d0, extra_seed)
        fp_extra = _noise_pool_fingerprint(pool_extra)
        map_extra = {rid: pool_extra[i] for i, rid in enumerate(extra_orig)}
    else:
        pool_extra = np.empty((0, d0), dtype=np.float64)
        fp_extra = "empty"
        map_extra = {}

    # 3. Assemble 5k from S10 map and Full from (S10 + extra) in exact sfull_orig canonical order
    pool_5k = np.ascontiguousarray(np.vstack([map_10k[rid] for rid in s5_orig]), dtype=np.float64)
    pool_full = np.ascontiguousarray(
        np.vstack([map_10k[rid] if rid in map_10k else map_extra[rid] for rid in sfull_orig]),
        dtype=np.float64,
    )
    fp_5k = _noise_pool_fingerprint(pool_5k)
    fp_full = _noise_pool_fingerprint(pool_full)

    # 4. Byte-exact equality checks on shared original row IDs
    pos_5k_in_5k = {rid: i for i, rid in enumerate(s5_orig)}
    pos_10k = {rid: i for i, rid in enumerate(s10_orig)}
    pos_full = {rid: i for i, rid in enumerate(sfull_orig)}
    pos_extra = {rid: i for i, rid in enumerate(extra_orig)}

    shared_5_10 = all(
        pool_5k[pos_5k_in_5k[rid]].tobytes() == pool_10k[pos_10k[rid]].tobytes()
        for rid in s5_orig
    )
    shared_5_full = all(
        pool_5k[pos_5k_in_5k[rid]].tobytes() == pool_full[pos_full[rid]].tobytes()
        for rid in s5_orig
    )
    shared_10_full = all(
        pool_10k[pos_10k[rid]].tobytes() == pool_full[pos_full[rid]].tobytes()
        for rid in s10_orig
    )
    shared_extra_full = all(
        pool_extra[pos_extra[rid]].tobytes() == pool_full[pos_full[rid]].tobytes()
        for rid in extra_orig
    )
    if not (shared_5_10 and shared_5_full and shared_10_full and shared_extra_full):
        raise ValueError(f"{dataset}/seed{repeat_seed}: Shared-row noise vector byte-exact equality failed.")

    # 5. Core validation noise pool (fixed val split order)
    n_val = int(subset_manifest["fixed_holdouts"]["n_val"])
    pool_val = generate_split_noise_pool(n_val, d0, core_nseeds["val"])
    fp_val = _noise_pool_fingerprint(pool_val)
    if expected_core_fp is not None and expected_core_fp.get("val") != fp_val:
        raise ValueError(
            f"{dataset}/seed{repeat_seed}: Core val noise fingerprint mismatch: expected={expected_core_fp.get('val')!r}, got={fp_val!r}."
        )

    # 6. Test noise ONLY when explicitly authorized (include_test=True)
    pool_test: np.ndarray | None = None
    fp_test: str | None = None
    if include_test:
        n_test = int(subset_manifest["fixed_holdouts"]["n_test"])
        pool_test = generate_split_noise_pool(n_test, d0, core_nseeds["test"])
        fp_test = _noise_pool_fingerprint(pool_test)
        if expected_core_fp is not None and expected_core_fp.get("test") != fp_test:
            raise ValueError(
                f"{dataset}/seed{repeat_seed}: Core test noise fingerprint mismatch: expected={expected_core_fp.get('test')!r}, got={fp_test!r}."
            )

    return {
        "dataset": dataset,
        "repeat_seed": int(repeat_seed),
        "d0": int(d0),
        "scheme_version": scheme_version,
        "extra_domain": extra_domain,
        "noise_seeds": {
            "train": int(core_nseeds["train"]),
            "val": int(core_nseeds["val"]),
            "test": int(core_nseeds["test"]),
            "train_extra": int(extra_seed),
        },
        "pools_by_size": {
            "5k": pool_5k,
            "10k": pool_10k,
            "full": pool_full,
        },
        "pool_val": pool_val,
        "pool_test": pool_test,
        "fingerprints": {
            "train_5k": fp_5k,
            "train_10k": fp_10k,
            "train_full": fp_full,
            "train_extra": fp_extra,
            "val": fp_val,
            "test_actual": fp_test,
            "expected_core_test": expected_core_fp.get("test") if expected_core_fp else None,
        },
        "shared_row_equality": {
            "s5_vs_s10_byte_exact": shared_5_10,
            "s5_vs_sfull_byte_exact": shared_5_full,
            "s10_vs_sfull_byte_exact": shared_10_full,
            "extra_vs_sfull_byte_exact": shared_extra_full,
            "n_shared_5k": len(s5_orig),
            "n_shared_10k": len(s10_orig),
            "n_extra": len(extra_orig),
        },
        "test_noise_generated": bool(include_test),
    }


def verify_e3_noise_bridge_all(
    cfg: dict[str, Any],
    subset_manifests: dict[str, dict[str, Any]],
    *,
    expected_core_fps: dict[str, dict[str, str]] | None = None,
    include_test: bool = False,
    repo_root: Path | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Verify row-aligned noise bridge across all E3 (dataset, repeat_seed) pairs."""
    output_root = _assert_block_e3(cfg)
    root = (repo_root or Path.cwd()).resolve()
    extra_domain = str(cfg["e3"].get("extra_noise_domain", "E3_train_extra_v1"))
    scheme = str(cfg.get("seed_scheme_version", "v1"))
    entries: dict[str, Any] = {}
    issues: list[dict[str, Any]] = []

    for ds, sub_m in subset_manifests.items():
        d0 = int(sub_m["d0"])
        for rep_seed in [int(s) for s in cfg["seeds"]["repeat_seeds"]]:
            tag = f"{ds}_seed{rep_seed}"
            exp_fp = expected_core_fps.get(tag) if expected_core_fps else None
            try:
                nb = build_e3_noise_bridge(
                    dataset=ds,
                    repeat_seed=rep_seed,
                    d0=d0,
                    subset_manifest=sub_m,
                    include_test=include_test,
                    expected_core_fp=exp_fp,
                    extra_domain=extra_domain,
                    scheme_version=scheme,
                )
                entries[tag] = {
                    "dataset": ds,
                    "repeat_seed": rep_seed,
                    "d0": d0,
                    "scheme_version": nb["scheme_version"],
                    "extra_domain": nb["extra_domain"],
                    "noise_seeds": nb["noise_seeds"],
                    "fingerprints": nb["fingerprints"],
                    "shared_row_equality": nb["shared_row_equality"],
                    "test_noise_generated": nb["test_noise_generated"],
                }
            except Exception as exc:
                issues.append({"cell": tag, "issue": "noise_bridge_error", "detail": str(exc)})

    report = {
        "audit_gate": "E3_ROW_ALIGNED_NOISE_BRIDGE",
        "study": "extended",
        "study_block": "e3",
        "status": "PASS" if not issues else "FAIL",
        "include_test_noise": bool(include_test),
        "test_noise_generated_any": any(v["test_noise_generated"] for v in entries.values()),
        "entries": entries,
        "issues": issues,
    }
    if output_path is not None:
        safe_out = resolve_safe_extension_path(output_path, output_root, repo_root=root) if not output_path.is_absolute() else output_path
        write_json_atomic(safe_out, report)
    return report


# ---------------------------------------------------------------------------
# 4. Strict Core 10k Source-Equivalence Audit
# ---------------------------------------------------------------------------


def _audit_core_selection_file(
    *,
    sel_rel: str,
    root: Path,
    run_id: str,
    ds: str,
    model_id: str,
    sel_seed: int,
    d0: int,
    dn: int,
) -> tuple[dict[str, Any] | None, str | None]:
    if not _is_portable_rel_str(str(sel_rel).replace("\\", "/")):
        return None, f"Non-portable Core selected_features_path: {sel_rel!r}"
    sel_abs = root / str(sel_rel).replace("\\", "/")
    if not sel_abs.exists():
        return None, f"Missing Core selected_features file: {sel_abs}"
    payload = json.loads(sel_abs.read_text(encoding="utf-8"))
    n_total = d0 + dn
    indices = payload.get("selected_indices")
    if (
        payload.get("run_id") != run_id
        or payload.get("experiment") != "E2"
        or payload.get("dataset") != ds
        or payload.get("condition") != "N100"
        or payload.get("selector") != model_id
        or _to_int_or_none(payload.get("selector_seed")) != int(sel_seed)
        or _to_int_or_none(payload.get("d0")) != d0
        or _to_int_or_none(payload.get("dn")) != dn
        or _to_int_or_none(payload.get("k")) != d0
        or not isinstance(indices, list)
        or len(indices) != d0
        or len(set(indices)) != d0
        or indices != sorted(indices)
        or indices[0] < 0
        or indices[-1] >= n_total
    ):
        return None, f"Core selected_features metadata/indices invalid for {run_id}"

    diag = compute_selection_diagnostics(indices, d0=d0, dn=dn)
    if payload.get("diagnostics") != diag:
        return None, f"Core selected_features diagnostics mismatch for {run_id}"

    if model_id == "rf_filter":
        rk = payload.get("rf_ranking_indices")
        imp = payload.get("rf_importances")
        if (
            not isinstance(rk, list)
            or len(rk) != n_total
            or sorted(rk) != list(range(n_total))
            or not isinstance(imp, list)
            or len(imp) != n_total
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) and float(v) >= 0.0 for v in imp)
        ):
            return None, f"Core RF ranking/importances invalid for {run_id}"
        imp_arr = np.asarray(imp, dtype=np.float64)
        idx_arr = np.arange(n_total, dtype=np.int64)
        if np.lexsort((idx_arr, -imp_arr)).tolist() != rk or sorted(rk[:d0]) != indices:
            return None, f"Core RF ranking tie-break or top-k mismatch for {run_id}"
    elif model_id == "random_selection":
        re_rand = select_random_features(n_features=n_total, k=d0, seed=int(sel_seed))
        if list(re_rand.selected_indices) != indices:
            return None, f"Core Random Selection not bit-for-bit reproducible for {run_id}"

    return {"payload": payload, "sha256": _sha256_file(sel_abs), "path": to_repo_relative_posix(sel_abs, repo_root=root)}, None


def _verify_s5_deterministic_against_y(
    sub_m: dict[str, Any],
    sp_obj: dict[str, Any],
    y_bin: np.ndarray,
    cfg: dict[str, Any],
) -> None:
    """Recompute S5 stratified subsample in memory from S10 + subset_subsample_seed and verify exact match & counts."""
    sub_seed = int(cfg["e3"]["subset_subsample_seed"])
    tu_pos = [int(i) for i in sp_obj["train_used_indices"]]
    for s_cfg in cfg["e3"]["sizes"]:
        lbl = str(s_cfg["label"])
        entry = sub_m["subsets"][lbl]
        sel_pos = [int(i) for i in entry["train_indices"]]
        exp_counts, exp_pos = _class_counts_dict(y_bin, sel_pos)
        if entry.get("class_counts") != exp_counts or abs(float(entry.get("positive_rate", -1.0)) - exp_pos) > 1e-12:
            raise ValueError(f"{sub_m.get('dataset')}/{lbl}: actual y_bin class_counts mismatch.")
        if not s_cfg.get("is_anchor", False) and s_cfg.get("train_cap") is not None:
            cap_int = min(int(s_cfg["train_cap"]), len(sp_obj["train_full_indices"]))
            picked, _ = train_test_split(
                np.asarray(tu_pos, dtype=np.int64),
                train_size=cap_int,
                stratify=y_bin[np.asarray(tu_pos, dtype=np.int64)],
                random_state=sub_seed,
            )
            if np.sort(picked).tolist() != sel_pos:
                raise ValueError(f"{sub_m.get('dataset')}/{lbl}: non-deterministic S5 subsample mismatch.")


def _load_and_verify_archived_full_pool(
    cfg: dict[str, Any],
    root: Path,
    manifests_out_dir: Path,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Load and verify full-pool integrity offline from archived manifests without fetching OpenML frames (E3-F3)."""
    fp_path = manifests_out_dir / "full_pool_integrity_audit.json"
    if not fp_path.exists():
        raise FileNotFoundError(f"Missing archived full-pool integrity audit: {fp_path}")
    fp_audit = json.loads(fp_path.read_text(encoding="utf-8"))
    if fp_audit.get("status") != "PASS":
        raise ValueError(f"Archived full_pool_integrity_audit status is {fp_audit.get('status')!r}, expected 'PASS'.")

    core_manifests = _resolve_core_paths(cfg, root)["core_manifests_dir"]
    sp_objs: dict[str, dict[str, Any]] = {}
    for ds, ds_cfg in cfg.get("datasets", {}).items():
        oid = int(ds_cfg["openml_id"])
        dup_pol = get_e3_dataset_policy(ds, cfg, "duplicate_policy")
        fp_ds = fp_audit.get("datasets", {}).get(ds)
        if not isinstance(fp_ds, dict):
            raise ValueError(f"Archived full_pool_integrity_audit missing dataset {ds!r}.")
        sp_path = core_manifests / f"split_{ds}.json"
        pf_path = core_manifests / f"preflight_{ds}.json"
        if not sp_path.exists() or not pf_path.exists():
            raise FileNotFoundError(f"Missing Core manifests for {ds}: {sp_path} / {pf_path}")
        sp_obj = json.loads(sp_path.read_text(encoding="utf-8"))
        pf_obj = json.loads(pf_path.read_text(encoding="utf-8"))
        sp_ver = verify_split_manifest_integrity(sp_obj, split_path=sp_path)

        sp_proc = str(sp_obj.get("processed_snapshot_sha256", sp_obj.get("snapshot_sha256", "")))
        sp_dup = str(sp_obj.get("duplicate_policy", ""))
        dup_ok = (sp_dup == dup_pol) or (
            ds == "jannis" and dup_pol == "none" and sp_dup == "pending_preflight" and int(sp_obj.get("n_rows_dropped", 0)) == 0
        )
        if (
            not dup_ok
            or int(fp_ds.get("openml_id", -1)) != oid
            or int(sp_obj.get("openml_id", -1)) != oid
            or int(pf_obj.get("openml", {}).get("openml_id", -1)) != oid
            or fp_ds.get("split_id") != sp_ver["split_id"]
            or fp_ds.get("split_manifest_sha256") != sp_ver["split_manifest_sha256"]
            or fp_ds.get("split_content_sha256") != sp_ver["split_content_sha256"]
            or fp_ds.get("preflight_manifest_sha256") != _sha256_file(pf_path)
            or fp_ds.get("raw_snapshot_sha256") != str(sp_obj.get("raw_snapshot_sha256"))
            or fp_ds.get("raw_snapshot_sha256") != str(pf_obj.get("raw_snapshot_sha256"))
            or fp_ds.get("processed_snapshot_sha256") != sp_proc
            or fp_ds.get("processed_snapshot_sha256") != str(pf_obj.get("processed_snapshot_sha256"))
            or int(fp_ds.get("counts", {}).get("n_total", -1)) != int(sp_ver["counts"]["n_total"])
            or int(fp_ds.get("counts", {}).get("n_train_full", -1)) != len(sp_obj["train_full_indices"])
            or int(fp_ds.get("counts", {}).get("n_train_used_10k", -1)) != len(sp_obj["train_used_indices"])
        ):
            raise ValueError(f"Offline archived full-pool / split / preflight mismatch for {ds!r}.")
        sp_objs[ds] = sp_obj
    return fp_audit, sp_objs


def _load_and_verify_existing_subsets(
    cfg: dict[str, Any],
    root: Path,
    manifests_out_dir: Path,
    fp_audit: dict[str, Any],
    sp_objs: dict[str, dict[str, Any]],
    *,
    verify_actual_dataset_snapshots: bool,
) -> dict[str, dict[str, Any]]:
    """Load existing subsets_<ds>.json files and strictly verify integrity without writing (E3-F2)."""
    out: dict[str, dict[str, Any]] = {}
    for ds in cfg.get("datasets", {}):
        sub_path = manifests_out_dir / f"subsets_{ds}.json"
        if not sub_path.exists():
            raise FileNotFoundError(f"Missing pre-freeze subsets manifest: {sub_path}")
        sub_m = json.loads(sub_path.read_text(encoding="utf-8"))
        sp_obj = sp_objs[ds]
        fp_ds = fp_audit["datasets"][ds]
        verify_e3_subset_manifest(sub_m, sp_obj, cfg)
        if (
            sub_m.get("raw_snapshot_sha256") != fp_ds["raw_snapshot_sha256"]
            or sub_m.get("processed_snapshot_sha256") != fp_ds["processed_snapshot_sha256"]
            or int(sub_m.get("d0", -1)) != int(fp_ds["d0"])
        ):
            raise ValueError(f"{ds}: existing subsets_{ds}.json snapshot/d0 mismatch against full-pool audit.")
        if verify_actual_dataset_snapshots:
            _, _, _, y_bin, _, proc_sha, _ = _load_processed_dataset_frame(ds, cfg, root)
            if proc_sha != fp_ds["processed_snapshot_sha256"]:
                raise ValueError(f"{ds}: live processed snapshot mismatch during subset check.")
            _verify_s5_deterministic_against_y(sub_m, sp_obj, y_bin, cfg)
        out[ds] = sub_m
    return out


def audit_e3_core_10k_sources(
    cfg: dict[str, Any],
    repo_root: Path | None = None,
    *,
    include_test_noise_check: bool = False,
    output_dir: Path | None = None,
    allow_write_manifests: bool = False,
    verify_actual_dataset_snapshots: bool = True,
) -> dict[str, Any]:
    """Audit full-pool integrity, nested subsets, row-aligned noise bridge, and all 48 logical Core 10k E2 refs (fail-closed)."""
    if allow_write_manifests and bool(cfg.get("frozen", False)):
        raise ValueError("Refusing allow_write_manifests=True when E3 config is frozen (E3-F2 immutability guard).")
    output_root = _assert_block_e3(cfg)
    root = (repo_root or Path.cwd()).resolve()
    manifests_out_dir = (
        output_dir
        if output_dir is not None
        else resolve_safe_extension_path(cfg["paths"]["manifests_dir"], output_root, repo_root=root)
    )

    issues: list[dict[str, Any]] = []
    try:
        core_cfg, core_sha, core_fm, core_fm_sha = _load_verified_core_config_and_manifest(cfg, root)
    except Exception as exc:
        report = {
            "audit_gate": "E3_CORE_10K_SOURCE_EQUIVALENCE",
            "status": "FAIL",
            "bit_exact_training_reproducibility_claimed": False,
            "issues": [{"issue": "core_load_failed", "detail": str(exc)}],
        }
        if allow_write_manifests:
            write_json_atomic(manifests_out_dir / "core_10k_source_equivalence_audit.json", report)
        return report

    # Verify XGB, MLP, RF, Preprocessing, Training recipes match Core config cleanly
    for rec_key in ("preprocessing", "noise"):
        if cfg.get(rec_key) != core_cfg.get(rec_key):
            # Allow N0/N100 subset of core noise.levels
            if rec_key == "noise":
                for nk, nv in cfg["noise"]["levels"].items():
                    if core_cfg["noise"]["levels"].get(nk) != nv:
                        issues.append({"issue": "noise_recipe_mismatch", "detail": f"{nk}: {nv}"})
                if cfg["noise"]["distribution"] != core_cfg["noise"]["distribution"]:
                    issues.append({"issue": "noise_distribution_mismatch", "detail": str(cfg["noise"]["distribution"])})
            else:
                issues.append({"issue": "preprocessing_recipe_mismatch", "detail": f"cfg != core for {rec_key}"})
    core_rf_cfg = core_cfg["selection"].get("rf_final", core_cfg["selection"].get("rf_pilot"))
    if cfg["selection"]["rf_final"] != core_rf_cfg:
        issues.append({"issue": "rf_final_recipe_mismatch", "detail": "rf_final != core"})
    if cfg["models"]["mlp_training"] != core_cfg["models"]["mlp_training"]:
        issues.append({"issue": "mlp_training_recipe_mismatch", "detail": "mlp_training != core"})

    core_paths = _resolve_core_paths(cfg, root)
    core_manifests = core_paths["core_manifests_dir"]

    if allow_write_manifests:
        if not verify_actual_dataset_snapshots:
            raise ValueError("allow_write_manifests=True requires verify_actual_dataset_snapshots=True.")
        fp_audit = audit_e3_full_pool_integrity(cfg, repo_root=root, output_path=manifests_out_dir / "full_pool_integrity_audit.json")
        if fp_audit["status"] != "PASS":
            issues.extend([{"issue": f"full_pool:{it['issue']}", "detail": str(it.get("detail", ""))} for it in fp_audit["issues"]])
            report = {
                "audit_gate": "E3_CORE_10K_SOURCE_EQUIVALENCE",
                "status": "FAIL",
                "bit_exact_training_reproducibility_claimed": False,
                "full_pool_integrity_status": fp_audit["status"],
                "issues": issues,
            }
            write_json_atomic(manifests_out_dir / "core_10k_source_equivalence_audit.json", report)
            return report
        subset_manifests = build_e3_subset_manifests(cfg, repo_root=root, write_files=True)
    else:
        try:
            if verify_actual_dataset_snapshots:
                fp_audit = audit_e3_full_pool_integrity(cfg, repo_root=root, output_path=None)
                if fp_audit["status"] != "PASS":
                    issues.extend([{"issue": f"full_pool:{it['issue']}", "detail": str(it.get("detail", ""))} for it in fp_audit["issues"]])
                    return {
                        "audit_gate": "E3_CORE_10K_SOURCE_EQUIVALENCE",
                        "status": "FAIL",
                        "bit_exact_training_reproducibility_claimed": False,
                        "full_pool_integrity_status": fp_audit["status"],
                        "issues": issues,
                    }
                archived_fp, sp_objs = _load_and_verify_archived_full_pool(cfg, root, manifests_out_dir)
                for ds in cfg.get("datasets", {}):
                    if archived_fp["datasets"].get(ds) != fp_audit["datasets"].get(ds):
                        raise ValueError(f"Archived full_pool_integrity_audit.json disagrees with live audit for {ds!r}.")
            else:
                fp_audit, sp_objs = _load_and_verify_archived_full_pool(cfg, root, manifests_out_dir)
            subset_manifests = _load_and_verify_existing_subsets(
                cfg,
                root,
                manifests_out_dir,
                fp_audit,
                sp_objs,
                verify_actual_dataset_snapshots=verify_actual_dataset_snapshots,
            )
            if not (manifests_out_dir / "core_10k_source_equivalence_audit.json").exists():
                raise FileNotFoundError(f"Missing pre-freeze audit artifact: {manifests_out_dir / 'core_10k_source_equivalence_audit.json'}")
        except Exception as exc:
            return {
                "audit_gate": "E3_CORE_10K_SOURCE_EQUIVALENCE",
                "status": "FAIL",
                "bit_exact_training_reproducibility_claimed": False,
                "full_pool_integrity_status": "FAIL",
                "issues": [*issues, {"issue": "readonly_manifest_verification_failed", "detail": str(exc)}],
            }

    core_raw_dir = core_paths["core_raw_dir"]
    core_cfg_id = str(core_fm["config_id"])
    core_git = str(core_fm["git_commit"])
    core_approved_envs = set(core_fm.get("approved_environments", []))
    core_mlp_tcfg = core_cfg["models"]["mlp_training"]
    scheme = str(cfg.get("seed_scheme_version", "v1"))

    unique_records: dict[str, dict[str, Any]] = {}
    alias_records: dict[str, dict[str, Any]] = {}
    expected_n100_fps: dict[str, dict[str, str]] = {}
    ds_provenance: dict[str, Any] = {}

    for ds in cfg["datasets"]:
        fp_ds = fp_audit["datasets"][ds]
        sub_m = subset_manifests[ds]
        d0 = int(fp_ds["d0"])
        s10_entry = sub_m["subsets"]["10k"]
        n_10k = int(s10_entry["n_train"])
        snap_sha = str(fp_ds["processed_snapshot_sha256"])
        split_id = str(fp_ds["split_id"])

        core_sel_xgb = core_cfg["models"]["selected"][ds]["xgboost"]
        core_sel_mlp = core_cfg["models"]["selected"][ds]["mlp"]
        e3_sel_xgb = cfg["models"]["selected"][ds]["xgboost"]
        e3_sel_mlp = cfg["models"]["selected"][ds]["mlp"]
        if core_sel_xgb != e3_sel_xgb:
            issues.append({"dataset": ds, "issue": "xgb_selected_config_mismatch", "detail": "cfg != core"})
        if core_sel_mlp != e3_sel_mlp:
            issues.append({"dataset": ds, "issue": "mlp_selected_config_mismatch", "detail": "cfg != core"})

        eff_xgb_hash = compute_effective_model_config_hash("xgboost", e3_sel_xgb, None)
        eff_mlp_hash = compute_effective_model_config_hash("mlp", e3_sel_mlp, core_mlp_tcfg)

        ds_provenance[ds] = {
            **fp_ds,
            "subsets_manifest_path": to_repo_relative_posix(manifests_out_dir / f"subsets_{ds}.json", repo_root=root),
            "subsets_manifest_sha256": _sha256_file(manifests_out_dir / f"subsets_{ds}.json"),
            "subset_ids": {k: v["subset_id"] for k, v in sub_m["subsets"].items()},
            "subset_counts": {k: int(v["n_train"]) for k, v in sub_m["subsets"].items()},
            "subset_row_hashes": {k: v["ordered_row_ids_sha256"] for k, v in sub_m["subsets"].items()},
            "effective_xgb_config_hash": eff_xgb_hash,
            "effective_mlp_config_hash": eff_mlp_hash,
            "xgb_candidate_id": str(e3_sel_xgb["candidate_id"]),
            "mlp_candidate_id": str(e3_sel_mlp["candidate_id"]),
        }

        for rep_seed in [int(s) for s in cfg["seeds"]["repeat_seeds"]]:
            exp_nseeds = derive_noise_seeds(ds, rep_seed, scheme_version=scheme)

            # 6 unique Core E2 records per (ds, seed): N0:{xgboost, mlp}, N100:{xgboost, mlp, rf_filter, random_selection}
            cell_specs = [
                ("N0", "xgboost"),
                ("N0", "mlp"),
                ("N100", "xgboost"),
                ("N100", "mlp"),
                ("N100", "rf_filter"),
                ("N100", "random_selection"),
            ]
            for cond, model_id in cell_specs:
                cell_tag = f"{ds}_{cond}_{model_id}_seed{rep_seed}"
                dn = compute_dn(d0, cond)
                k_exp = d0 if (cond == "N0" or model_id in ("rf_filter", "random_selection")) else d0 + dn
                matches = sorted(core_raw_dir.glob(f"{ds}_E2_{model_id}_{cond}_seed{rep_seed}__*.csv"))
                if len(matches) != 1:
                    issues.append({"cell": cell_tag, "issue": "core_csv_count", "detail": f"expected 1, found {len(matches)}"})
                    continue

                csv_path = matches[0]
                meta_path = csv_path.with_name(f"{csv_path.stem}.meta.json")
                if not meta_path.exists():
                    issues.append({"cell": cell_tag, "issue": "missing_core_meta", "detail": meta_path.name})
                    continue
                rec, csv_err = _read_single_csv_row(csv_path)
                if csv_err or rec is None:
                    issues.append({"cell": cell_tag, "issue": "invalid_core_csv", "detail": csv_err})
                    continue
                meta = json.loads(meta_path.read_text(encoding="utf-8"))

                exp_ck = compute_scientific_cell_key(
                    experiment="E2",
                    dataset=ds,
                    dataset_snapshot_id=snap_sha,
                    condition=cond,
                    model=model_id,
                    repeat_seed=rep_seed,
                    split_id=split_id,
                    config_id=core_cfg_id,
                )
                cpu_t = _to_int_or_none(meta.get("cpu_threads"))
                exp_ek = compute_execution_key(
                    identity_key=exp_ck,
                    phase="final",
                    git_commit=core_git,
                    environment_id=rec["environment_id"],
                    device=rec["device"],
                    cpu_threads=cpu_t if cpu_t is not None else -1,
                )
                exp_mseed = derive_model_seed(ds, rep_seed, model_id, scheme_version=scheme)
                exp_sseed = (
                    derive_selector_seed(ds, rep_seed, "E2", cond, model_id, scheme_version=scheme)
                    if (cond == "N100" and model_id in ("rf_filter", "random_selection"))
                    else None
                )
                exp_nseed_str = (
                    f"tr={int(exp_nseeds['train'])};val={int(exp_nseeds['val'])};te={int(exp_nseeds['test'])}"
                    if cond == "N100"
                    else "NA"
                )

                bad_fields: list[str] = []
                if rec["run_id"] != csv_path.stem:
                    bad_fields.append("run_id!=stem")
                if rec["status"] != "success" or meta.get("status") != "success" or meta.get("phase") != "final":
                    bad_fields.append("status/phase")
                if rec["config_id"] != core_cfg_id or meta.get("freeze_manifest_config_sha256") != core_sha or rec["git_commit"] != core_git:
                    bad_fields.append("config/git")
                if rec["environment_id"] not in core_approved_envs or cpu_t != int(cfg["execution"]["cpu_threads"]):
                    bad_fields.append("env/threads")
                if meta.get("scientific_cell_key") != exp_ck or meta.get("execution_key") != exp_ek:
                    bad_fields.append("keys")
                if (
                    _to_int_or_none(rec["openml_id"]) != int(cfg["datasets"][ds]["openml_id"])
                    or rec["split_id"] != split_id
                    or meta.get("dataset_snapshot_id") != snap_sha
                    or _to_int_or_none(rec["n_train"]) != n_10k
                    or _to_int_or_none(rec["n_original_features"]) != d0
                    or _to_int_or_none(rec["n_noise_features"]) != dn
                    or _to_int_or_none(rec["n_selected_features"]) != k_exp
                ):
                    bad_fields.append("dims/split/snap")
                if (
                    _to_int_or_none(rec["model_seed"]) != exp_mseed
                    or _to_int_or_none(rec["selector_seed"]) != exp_sseed
                    or rec["noise_seed"] != exp_nseed_str
                    or _to_int_or_none(rec["split_seed"]) != int(core_cfg["split"]["split_seed"])
                    or _to_int_or_none(rec["subsample_seed"]) != int(core_cfg["split"]["subsample_seed"])
                ):
                    bad_fields.append("seeds")

                exp_n_params = (
                    expected_mlp_n_params(k_exp, e3_sel_mlp["hidden_dims"])
                    if _model_family(model_id) == "mlp"
                    else None
                )
                if _to_int_or_none(rec.get("n_params")) != exp_n_params:
                    bad_fields.append(f"n_params({rec.get('n_params')}!={exp_n_params})")

                sm_exp = {
                    "noise": {k: int(v) for k, v in exp_nseeds.items()},
                    "model_seed": int(exp_mseed),
                    "selector_seed": int(exp_sseed) if exp_sseed is not None else None,
                }
                if meta.get("seed_stream_manifest") != sm_exp:
                    bad_fields.append("seed_stream_manifest")

                nfp = meta.get("noise_fingerprint")
                if cond == "N0":
                    if nfp != {"train": "none_N0", "val": "none_N0", "test": "none_N0"}:
                        bad_fields.append("N0_noise_fp")
                else:
                    if not isinstance(nfp, dict) or set(nfp.keys()) != {"train", "val", "test"}:
                        bad_fields.append("N100_noise_fp_shape")
                    else:
                        fp_tag = f"{ds}_seed{rep_seed}"
                        if fp_tag in expected_n100_fps and expected_n100_fps[fp_tag] != nfp:
                            bad_fields.append("N100_cross_model_fp_mismatch")
                        else:
                            expected_n100_fps[fp_tag] = dict(nfp)

                sel_info: dict[str, Any] | None = None
                if cond == "N100" and model_id in ("rf_filter", "random_selection"):
                    sel_info, sel_err = _audit_core_selection_file(
                        sel_rel=str(meta.get("selected_features_path", "")),
                        root=root,
                        run_id=rec["run_id"],
                        ds=ds,
                        model_id=model_id,
                        sel_seed=int(exp_sseed),
                        d0=d0,
                        dn=dn,
                    )
                    if sel_err:
                        bad_fields.append(sel_err)

                if bad_fields:
                    issues.append({"cell": cell_tag, "issue": "core_record_validation_failed", "detail": "; ".join(bad_fields)})
                    continue

                entry = {
                    "source_study": "core",
                    "is_source_reference": True,
                    "is_alias": False,
                    "source_dataset": ds,
                    "source_size": "10k",
                    "source_experiment": "E2",
                    "source_condition": cond,
                    "source_model": model_id,
                    "source_repeat_seed": rep_seed,
                    "source_run_id": rec["run_id"],
                    "source_config_id": core_cfg_id,
                    "source_config_sha256": core_sha,
                    "source_commit": core_git,
                    "source_environment_id": rec["environment_id"],
                    "source_scientific_cell_key": exp_ck,
                    "source_execution_key": exp_ek,
                    "source_split_id": split_id,
                    "source_subset_id": s10_entry["subset_id"],
                    "source_dataset_snapshot_id": snap_sha,
                    "source_noise_fingerprint": dict(nfp),
                    "source_csv_path": to_repo_relative_posix(csv_path, repo_root=root),
                    "source_csv_sha256": _sha256_file(csv_path),
                    "source_meta_path": to_repo_relative_posix(meta_path, repo_root=root),
                    "source_meta_sha256": _sha256_file(meta_path),
                    "source_selected_features_path": sel_info["path"] if sel_info else None,
                    "source_selected_features_sha256": sel_info["sha256"] if sel_info else None,
                    "d0": d0,
                    "dn": dn,
                    "k": k_exp,
                    "n_train": n_10k,
                    "n_params": exp_n_params,
                    "epochs_run": _to_int_or_none(rec.get("epochs_run")),
                    "best_epoch": _to_int_or_none(rec.get("best_epoch")),
                    "val_accuracy": float(rec["val_accuracy"]),
                    "val_macro_f1": float(rec["val_macro_f1"]),
                    "test_accuracy": float(rec["test_accuracy"]),
                    "test_macro_f1": float(rec["test_macro_f1"]),
                    "test_roc_auc": _to_float_or_none(rec.get("test_roc_auc")),
                    "selector_time": float(rec["selector_time"]),
                    "train_time": float(rec["train_time"]),
                    "total_fit_time": float(rec["total_fit_time"]),
                    "selected_original_count": int(rec["selected_original_count"]),
                    "selected_noise_count": int(rec["selected_noise_count"]),
                    "diagnostics": meta["diagnostics"],
                    "candidate_id": e3_sel_xgb["candidate_id"] if model_id == "xgboost" else e3_sel_mlp["candidate_id"],
                    "effective_model_config_hash": eff_xgb_hash if model_id == "xgboost" else eff_mlp_hash,
                    "equivalence_status": "VERIFIED_EQUIVALENT",
                }
                unique_records[cell_tag] = entry

            # 2 N0 identity aliases per (ds, seed) aliasing N0 mlp
            mlp_n0_key = f"{ds}_N0_mlp_seed{rep_seed}"
            mlp_n0_entry = unique_records.get(mlp_n0_key)
            if mlp_n0_entry is not None:
                for alias_model in ("rf_filter", "random_selection"):
                    a_tag = f"{ds}_N0_{alias_model}_seed{rep_seed}"
                    alias_records[a_tag] = {
                        **mlp_n0_entry,
                        "is_alias": True,
                        "source_model": alias_model,
                        "alias_of_source_model": "mlp",
                        "alias_of_source_run_id": mlp_n0_entry["source_run_id"],
                        "equivalence_status": "VERIFIED_EQUIVALENT_N0_ALIAS",
                    }

    # Verify row-aligned noise bridge & match against Core N100 expected train/val (and test if authorized) fingerprints
    nb_path = manifests_out_dir / "noise_bridge_verification.json"
    nb_report = verify_e3_noise_bridge_all(
        cfg,
        subset_manifests,
        expected_core_fps=expected_n100_fps,
        include_test=include_test_noise_check,
        repo_root=root,
        output_path=(nb_path if allow_write_manifests else None),
    )
    if nb_report["status"] != "PASS":
        issues.extend([{"issue": f"noise_bridge:{it['issue']}", "detail": str(it.get("detail", ""))} for it in nb_report["issues"]])
    elif not allow_write_manifests:
        if not nb_path.exists():
            issues.append({"issue": "missing_pre_freeze_noise_bridge", "detail": str(nb_path)})
        else:
            archived_nb = json.loads(nb_path.read_text(encoding="utf-8"))
            if archived_nb.get("status") != "PASS" or archived_nb.get("test_noise_generated_any") is not False:
                issues.append({"issue": "invalid_pre_freeze_noise_bridge_header", "detail": f"status={archived_nb.get('status')!r}, test={archived_nb.get('test_noise_generated_any')!r}"})
            elif set(archived_nb.get("entries", {}).keys()) != set(nb_report["entries"].keys()):
                issues.append({"issue": "pre_freeze_noise_bridge_keys_mismatch", "detail": str(sorted(archived_nb.get("entries", {}).keys()))})
            else:
                for tag, cur_e in nb_report["entries"].items():
                    arc_e = archived_nb["entries"][tag]
                    if (
                        arc_e.get("noise_seeds") != cur_e.get("noise_seeds")
                        or arc_e.get("shared_row_equality") != cur_e.get("shared_row_equality")
                        or any(arc_e.get("fingerprints", {}).get(k) != cur_e["fingerprints"][k] for k in ("train_5k", "train_10k", "train_full", "train_extra", "val"))
                    ):
                        issues.append({"issue": "pre_freeze_noise_bridge_tampered", "detail": tag})

    status = (
        "PASS"
        if (
            not issues
            and len(unique_records) == 36
            and len(alias_records) == 12
            and nb_report["status"] == "PASS"
        )
        else "FAIL"
    )
    report = {
        "audit_gate": "E3_CORE_10K_SOURCE_EQUIVALENCE",
        "study": "extended",
        "study_block": "e3",
        "status": status,
        "bit_exact_training_reproducibility_claimed": False,
        "manifests_written": bool(allow_write_manifests),
        "verify_actual_dataset_snapshots": bool(verify_actual_dataset_snapshots),
        "core_config_sha256": core_sha,
        "core_freeze_manifest_sha256": core_fm_sha,
        "core_git_commit": core_git,
        "core_config_id": core_cfg_id,
        "verified_counts": {
            "unique_10k_source_records": f"{len(unique_records)}/36",
            "n0_alias_10k_references": f"{len(alias_records)}/12",
            "total_logical_10k_references": f"{len(unique_records) + len(alias_records)}/48",
        },
        "full_pool_integrity_status": fp_audit["status"],
        "noise_bridge_status": nb_report["status"],
        "dataset_provenance": ds_provenance,
        "unique_10k_records": unique_records,
        "alias_10k_records": alias_records,
        "issues": issues,
        "fallback_recommendation": (
            {"extra_unique_predictor_fits": 36, "extra_rf_selector_fits": 6, "note": "Requires separate Technical Lead approval"}
            if status != "PASS"
            else None
        ),
    }
    if allow_write_manifests:
        write_json_atomic(manifests_out_dir / "core_10k_source_equivalence_audit.json", report)
    return report


# ---------------------------------------------------------------------------
# 5. Dependency Fingerprints & Proposed Freeze Preview
# ---------------------------------------------------------------------------


def collect_block_e3_dependency_fingerprints(
    cfg: dict[str, Any],
    repo_root: Path | None = None,
    *,
    allow_write_manifests: bool = False,
    verify_actual_dataset_snapshots: bool = True,
) -> dict[str, Any]:
    """Collect complete E3 freeze dependency fingerprints across Core, splits, subsets, noise bridge, and 36 10k anchors (F1/E4-F1/E3-F2)."""
    root = (repo_root or Path.cwd()).resolve()
    audit = audit_e3_core_10k_sources(
        cfg,
        repo_root=root,
        include_test_noise_check=False,
        allow_write_manifests=allow_write_manifests,
        verify_actual_dataset_snapshots=verify_actual_dataset_snapshots,
    )
    if audit["status"] != "PASS":
        raise ValueError(f"E3 source audit failed: {audit.get('issues')}")

    ds_prov = audit["audit_ds_prov"] if "audit_ds_prov" in audit else audit["dataset_provenance"]
    anchor_hashes: dict[str, dict[str, str]] = {}
    for cell_tag, rec in sorted(audit["unique_10k_records"].items()):
        anchor_hashes[cell_tag] = {
            "run_id": rec["source_run_id"],
            "csv": rec["source_csv_sha256"],
            "meta": rec["source_meta_sha256"],
        }
        if rec.get("source_selected_features_sha256") is not None:
            anchor_hashes[cell_tag]["selected"] = rec["source_selected_features_sha256"]

    nb_path = resolve_safe_extension_path(cfg["paths"]["manifests_dir"], _assert_block_e3(cfg), repo_root=root) / "noise_bridge_verification.json"
    if not nb_path.exists():
        raise FileNotFoundError(f"Missing pre-freeze noise bridge verification manifest: {nb_path}")
    nb_sha = _sha256_file(nb_path)

    provenance_bundle = {
        "core_config_sha256": audit["core_config_sha256"],
        "core_freeze_manifest_sha256": audit["core_freeze_manifest_sha256"],
        "core_git_commit": audit["core_git_commit"],
        "dataset_provenance": ds_prov,
        "noise_bridge_manifest_sha256": nb_sha,
        "anchor_hashes": anchor_hashes,
    }
    return {
        "core_config_sha256": audit["core_config_sha256"],
        "core_freeze_manifest_sha256": audit["core_freeze_manifest_sha256"],
        "core_config_id": audit["core_config_id"],
        "core_git_commit": audit["core_git_commit"],
        "dataset_snapshots": {ds: v["processed_snapshot_sha256"] for ds, v in ds_prov.items()},
        "raw_snapshots": {ds: v["raw_snapshot_sha256"] for ds, v in ds_prov.items()},
        "preflight_manifest_sha256": {ds: v["preflight_manifest_sha256"] for ds, v in ds_prov.items()},
        "split_ids": {ds: v["split_id"] for ds, v in ds_prov.items()},
        "split_manifest_sha256": {ds: v["split_manifest_sha256"] for ds, v in ds_prov.items()},
        "split_content_sha256": {ds: v["split_content_sha256"] for ds, v in ds_prov.items()},
        "subsets_manifest_sha256": {ds: v["subsets_manifest_sha256"] for ds, v in ds_prov.items()},
        "subset_ids": {ds: v["subset_ids"] for ds, v in ds_prov.items()},
        "subset_counts": {ds: v["subset_counts"] for ds, v in ds_prov.items()},
        "subset_row_hashes": {ds: v["subset_row_hashes"] for ds, v in ds_prov.items()},
        "noise_bridge_manifest_sha256": nb_sha,
        "n_features": {ds: v["d0"] for ds, v in ds_prov.items()},
        "duplicate_policies": {ds: v["duplicate_policy"] for ds, v in ds_prov.items()},
        "selected_model_config_hashes": {
            ds: {
                "xgboost": v["effective_xgb_config_hash"],
                "mlp": v["effective_mlp_config_hash"],
            }
            for ds, v in ds_prov.items()
        },
        "source_10k_anchor_hashes": anchor_hashes,
        "source_provenance_sha256": compute_canonical_hash(provenance_bundle, length=64),
    }


def build_proposed_freeze_e3_preview(
    cfg: dict[str, Any],
    repo_root: Path | None = None,
    out_path: Path | None = None,
) -> Path:
    """Write non-authoritative Freeze-E3 proposal preview JSON while keeping configs/extension_e3.yaml unfrozen."""
    output_root = _assert_block_e3(cfg)
    root = (repo_root or Path.cwd()).resolve()
    deps = collect_block_e3_dependency_fingerprints(cfg, repo_root=root)
    scope = build_block_e3_freeze_scope(cfg, subset_counts_by_dataset=deps["subset_counts"])
    env_meta = collect_environment_metadata(device=str(cfg["execution"]["default_device"]), cpu_threads=int(cfg["execution"]["cpu_threads"]))

    unfrozen_sha = compute_config_sha256(cfg)
    hyp_cfg = copy.deepcopy(cfg)
    hyp_cfg["frozen"] = True
    hyp_cfg["execution"]["approved_environments"] = [env_meta["environment_id"]]
    hyp_frozen_sha = compute_config_sha256(hyp_cfg)

    preview = {
        "manifest_kind": "extension_block_freeze_proposal_preview",
        "authoritative_freeze": False,
        "study": "extended",
        "study_block": "e3",
        "config_frozen_flag_current": bool(cfg.get("frozen", False)),
        "unfrozen_proposal_config_id": f"extcfg_e3_{unfrozen_sha[:12]}",
        "unfrozen_proposal_config_sha256": unfrozen_sha,
        "hypothetical_frozen_config_id_with_approved_env": f"extcfg_e3_{hyp_frozen_sha[:12]}",
        "hypothetical_frozen_config_sha256_with_approved_env": hyp_frozen_sha,
        "proposed_approved_environment": env_meta["environment_id"],
        "environment_snapshot": env_meta,
        "scope": scope,
        "dependency_fingerprints": deps,
        "decisions_approval_ref": "PENDING",
        "approved_by_human": "PENDING",
    }
    target = out_path or Path(f"{cfg['paths']['manifests_dir']}/proposed_freeze_e3_preview.json")
    safe_out = resolve_safe_extension_path(target, output_root, repo_root=root)
    write_json_atomic(safe_out, preview)
    return safe_out


# ---------------------------------------------------------------------------
# 6. Process RAM Sampler & Validation-Only Full-Data Benchmark (EA4)
# ---------------------------------------------------------------------------


class _ProcessMemoryCountersEx(Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", wintypes.ULONG if False else wintypes.WPARAM),  # WPARAM is pointer-sized c_size_t on 64-bit Windows
        ("WorkingSetSize", wintypes.WPARAM),
        ("QuotaPeakPagedPoolUsage", wintypes.WPARAM),
        ("QuotaPagedPoolUsage", wintypes.WPARAM),
        ("QuotaPeakNonPagedPoolUsage", wintypes.WPARAM),
        ("QuotaNonPagedPoolUsage", wintypes.WPARAM),
        ("PagefileUsage", wintypes.WPARAM),
        ("PeakPagefileUsage", wintypes.WPARAM),
        ("PrivateUsage", wintypes.WPARAM),
    ]


def _query_process_memory_bytes() -> tuple[int | None, int | None, str]:
    """Query current working set and OS cumulative peak working set (bytes) using Win32 PSAPI or POSIX resource."""
    if sys.platform == "win32":
        try:
            k32 = WinDLL("kernel32", use_last_error=True)
            psapi = WinDLL("psapi", use_last_error=True)
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, POINTER(_ProcessMemoryCountersEx), wintypes.DWORD]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            pmc = _ProcessMemoryCountersEx()
            pmc.cb = sizeof(pmc)
            ok = psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), byref(pmc), pmc.cb)
            if ok:
                return (
                    int(pmc.WorkingSetSize),
                    int(pmc.PeakWorkingSetSize),
                    "win32_psapi_GetProcessMemoryInfo_25ms_sampler+tracemalloc",
                )
        except Exception:
            pass
    try:
        import resource

        ru = resource.getrusage(resource.RUSAGE_SELF)
        rss = int(ru.ru_maxrss * 1024)
        return rss, rss, "posix_resource_ru_maxrss+tracemalloc"
    except Exception:
        return None, None, "tracemalloc_only"


class _IntervalRamSampler:
    """Measure per-config sampled WorkingSet peak, OS cumulative peak, and tracemalloc peak."""

    def __init__(self, interval_sec: float = 0.025) -> None:
        self.interval_sec = float(interval_sec)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.baseline_bytes: int | None = None
        self.interval_peak_ws_bytes: int | None = None
        self.os_cum_peak_ws_bytes: int | None = None
        self.method: str = "unknown"
        self.tracemalloc_peak_bytes: int = 0

    def _sample_once(self) -> None:
        cur, cum, method = _query_process_memory_bytes()
        self.method = method
        if cur is not None:
            self.interval_peak_ws_bytes = cur if self.interval_peak_ws_bytes is None else max(self.interval_peak_ws_bytes, cur)
        if cum is not None:
            self.os_cum_peak_ws_bytes = cum if self.os_cum_peak_ws_bytes is None else max(self.os_cum_peak_ws_bytes, cum)

    def _run(self) -> None:
        while not self._stop.wait(self.interval_sec):
            self._sample_once()

    def __enter__(self) -> "_IntervalRamSampler":
        gc.collect()
        cur, cum, method = _query_process_memory_bytes()
        self.method = method
        self.baseline_bytes = cur
        self.interval_peak_ws_bytes = cur
        self.os_cum_peak_ws_bytes = cum
        tracemalloc.start()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self._sample_once()
        _, peak_tm = tracemalloc.get_traced_memory()
        self.tracemalloc_peak_bytes = int(peak_tm)
        tracemalloc.stop()

    def summary(self) -> dict[str, Any]:
        mib = 1024.0 * 1024.0
        base_mb = (self.baseline_bytes / mib) if self.baseline_bytes is not None else None
        peak_ws_mb = (self.interval_peak_ws_bytes / mib) if self.interval_peak_ws_bytes is not None else None
        os_peak_mb = (self.os_cum_peak_ws_bytes / mib) if self.os_cum_peak_ws_bytes is not None else None
        delta_mb = (peak_ws_mb - base_mb) if (peak_ws_mb is not None and base_mb is not None) else None
        return {
            "baseline_process_ram_mb": round(base_mb, 3) if base_mb is not None else None,
            "peak_process_ram_mb": round(peak_ws_mb, 3) if peak_ws_mb is not None else None,
            "os_cumulative_peak_ram_mb": round(os_peak_mb, 3) if os_peak_mb is not None else None,
            "ram_delta_mb": round(delta_mb, 3) if delta_mb is not None else None,
            "tracemalloc_peak_mb": round(self.tracemalloc_peak_bytes / mib, 3),
            "ram_measurement_method": self.method,
        }


def _build_training_bundle_for_subset(
    *,
    dataset_name: str,
    openml_id: int,
    X_proc: pd.DataFrame,
    y_bin: np.ndarray,
    target_mapping: dict[Any, int],
    processed_snapshot_sha256: str,
    subset_manifest: dict[str, Any],
    size_label: str,
) -> TrainingBundle:
    """Build TrainingBundle containing train_size and val ONLY (never touches test split)."""
    X_arr = X_proc.to_numpy(dtype=np.float64)
    sub_entry = subset_manifest["subsets"][size_label]
    train_idx = np.asarray(sub_entry["train_indices"], dtype=np.int64)
    train_orig = np.asarray(sub_entry["train_original_row_ids"], dtype=np.int64)
    val_idx = np.asarray(subset_manifest["fixed_holdouts"]["val_indices"], dtype=np.int64)
    val_orig = np.asarray(subset_manifest["fixed_holdouts"]["val_original_row_ids"], dtype=np.int64)
    n_train_full = int(subset_manifest["subsets"]["full"]["n_train"])
    return TrainingBundle(
        dataset=dataset_name,
        openml_id=int(openml_id),
        snapshot_sha256=processed_snapshot_sha256,
        split_id=str(subset_manifest["parent_split_id"]),
        feature_names=tuple(str(c) for c in X_proc.columns),
        d0=int(X_arr.shape[1]),
        X_train=X_arr[train_idx],
        y_train=y_bin[train_idx],
        row_ids_train=train_orig,
        X_val=X_arr[val_idx],
        y_val=y_bin[val_idx],
        row_ids_val=val_orig,
        n_train_full=n_train_full,
        n_train_used=int(len(train_idx)),
        target_mapping=target_mapping,
    )


def run_block_e3_benchmark(
    cfg: dict[str, Any],
    *,
    device: str = "cpu",
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Run ONLY the 4 approved EA4 validation-only full-data benchmarks (seed=42, zero test noise/evaluation)."""
    output_root = _assert_block_e3(cfg)
    root = (repo_root or Path.cwd()).resolve()
    if device != "cpu":
        raise ValueError(f"Approved EA4 benchmark requires Local CPU ('cpu'), got {device!r}.")

    env_meta = collect_environment_metadata(device="cpu", cpu_threads=int(cfg["execution"]["cpu_threads"]))
    audit = audit_e3_core_10k_sources(cfg, repo_root=root, include_test_noise_check=False)
    if audit["status"] != "PASS":
        raise ValueError(f"Benchmark blocked: Core 10k source audit failed: {audit.get('issues')}")

    bench_specs = list(cfg["e3"].get("benchmark_validation_only_runs", []))
    expected_specs = [
        {"dataset": "MiniBooNE", "size": "full", "condition": "N0", "model": "mlp", "repeat_seed": 42},
        {"dataset": "MiniBooNE", "size": "full", "condition": "N100", "model": "mlp", "repeat_seed": 42},
        {"dataset": "MiniBooNE", "size": "full", "condition": "N100", "model": "rf_filter", "repeat_seed": 42},
        {"dataset": "jannis", "size": "full", "condition": "N100", "model": "rf_filter", "repeat_seed": 42},
    ]
    if bench_specs != expected_specs:
        raise ValueError(f"Benchmark specs mismatch approved EA4 configs: {bench_specs!r}")

    manifests_dir = resolve_safe_extension_path(cfg["paths"]["manifests_dir"], output_root, repo_root=root)
    pilot_dir = resolve_safe_extension_path(cfg["paths"]["pilot_dir"], output_root, repo_root=root)
    pilot_dir.mkdir(parents=True, exist_ok=True)

    scheme = str(cfg.get("seed_scheme_version", "v1"))
    extra_domain = str(cfg["e3"].get("extra_noise_domain", "E3_train_extra_v1"))
    sel_exp_sem = str(cfg["e3"].get("selector_seed_experiment_semantic", "E2"))
    mlp_tcfg = cfg["models"]["mlp_training"]
    batch_size = int(mlp_tcfg["batch_size"])
    cpu_threads = int(cfg["execution"]["cpu_threads"])

    rows: list[dict[str, Any]] = []
    cached_ds: str | None = None
    tx_bundle: Any = None
    sub_m: dict[str, Any] | None = None
    noise_bridge: dict[str, Any] | None = None

    for spec in bench_specs:
        ds = str(spec["dataset"])
        size_lbl = str(spec["size"])
        cond = str(spec["condition"])
        model_id = str(spec["model"])
        rep_seed = int(spec["repeat_seed"])

        if cached_ds != ds:
            tx_bundle = None
            noise_bridge = None
            sub_m = None
            gc.collect()

            sub_m = json.loads((manifests_dir / f"subsets_{ds}.json").read_text(encoding="utf-8"))
            _, _, X_proc, y_bin, _, proc_sha, target_mapping = _load_processed_dataset_frame(ds, cfg, root)
            bundle = _build_training_bundle_for_subset(
                dataset_name=ds,
                openml_id=int(cfg["datasets"][ds]["openml_id"]),
                X_proc=X_proc,
                y_bin=y_bin,
                target_mapping=target_mapping,
                processed_snapshot_sha256=proc_sha,
                subset_manifest=sub_m,
                size_label=size_lbl,
            )
            tx_bundle, _ = preprocess_training_bundle(bundle, cfg)
            core_fp = audit["unique_10k_records"][f"{ds}_N100_mlp_seed{rep_seed}"]["source_noise_fingerprint"]
            noise_bridge = build_e3_noise_bridge(
                dataset=ds,
                repeat_seed=rep_seed,
                d0=tx_bundle.d0,
                subset_manifest=sub_m,
                include_test=False,
                expected_core_fp=core_fp,
                extra_domain=extra_domain,
                scheme_version=scheme,
            )
            del X_proc, y_bin, bundle
            gc.collect()
            cached_ds = ds

        assert tx_bundle is not None and sub_m is not None and noise_bridge is not None
        d0 = tx_bundle.d0
        dn = compute_dn(d0, cond)
        model_seed = derive_model_seed(ds, rep_seed, model_id, scheme_version=scheme)
        mlp_arch = cfg["models"]["selected"][ds]["mlp"]

        with _IntervalRamSampler(interval_sec=0.025) as ram_mon:
            t_wall0 = time.perf_counter()
            if cond == "N0":
                X_tr_in, y_tr_in = tx_bundle.X_train, tx_bundle.y_train
                X_va_in, y_va_in = tx_bundle.X_val, tx_bundle.y_val
                sel_time = 0.0
                diag = compute_selection_diagnostics(list(range(d0)), d0=d0, dn=0)
                rf_n_jobs = None
            else:
                noisy = inject_training_bundle_noise(
                    tx_bundle,
                    cond,
                    {"train": noise_bridge["noise_seeds"]["train"], "val": noise_bridge["noise_seeds"]["val"]},
                    train_pool=noise_bridge["pools_by_size"][size_lbl],
                    val_pool=noise_bridge["pool_val"],
                )
                if model_id == "rf_filter":
                    sel_seed = derive_selector_seed(ds, rep_seed, sel_exp_sem, cond, model_id, scheme_version=scheme)
                    sel_res = select_rf_features(noisy.X_train, noisy.y_train, d0, cfg["selection"]["rf_final"], sel_seed)
                    idx = list(sel_res.selected_indices)
                    X_tr_in = apply_selected_features(noisy.X_train, idx)
                    X_va_in = apply_selected_features(noisy.X_val, idx)
                    y_tr_in, y_va_in = noisy.y_train, noisy.y_val
                    sel_time = float(sel_res.selector_time)
                    diag = compute_selection_diagnostics(idx, d0=d0, dn=dn)
                    rf_n_jobs = int(cfg["selection"]["rf_final"]["n_jobs"])
                else:
                    X_tr_in, y_tr_in = noisy.X_train, noisy.y_train
                    X_va_in, y_va_in = noisy.X_val, noisy.y_val
                    sel_time = 0.0
                    diag = compute_selection_diagnostics(list(range(d0 + dn)), d0=d0, dn=dn)
                    rf_n_jobs = None

            fit = train_mlp(
                X_tr_in,
                y_tr_in,
                X_va_in,
                y_va_in,
                mlp_arch_cfg=mlp_arch,
                mlp_train_cfg=mlp_tcfg,
                model_seed=model_seed,
                device=device,
                cpu_threads=cpu_threads,
                labels=cfg["evaluation"]["labels"],
                zero_division=float(cfg["evaluation"]["macro_f1_zero_division"]),
                model_id=model_id,
            )
            wall_clock_s = time.perf_counter() - t_wall0

        ram_stats = ram_mon.summary()
        n_train = int(tx_bundle.n_train_used)
        steps_per_epoch = int(math.ceil(n_train / batch_size))
        total_updates = int(fit.epochs_run) * steps_per_epoch if fit.epochs_run is not None else None
        best_updates = int(fit.best_epoch) * steps_per_epoch if fit.best_epoch is not None else None

        rows.append({
            "dataset": ds,
            "size": size_lbl,
            "subset_id": sub_m["subsets"][size_lbl]["subset_id"],
            "n_train": n_train,
            "n_val": int(tx_bundle.X_val.shape[0]),
            "condition": cond,
            "model": model_id,
            "repeat_seed": rep_seed,
            "environment_id": env_meta["environment_id"],
            "device": device,
            "cpu_threads": cpu_threads,
            "rf_n_jobs": rf_n_jobs,
            "d0": d0,
            "dn": dn,
            "input_dim": int(X_tr_in.shape[1]),
            "n_params": int(fit.n_params),
            "batch_size": batch_size,
            "drop_last": False,
            "steps_per_epoch": steps_per_epoch,
            "epochs_run": int(fit.epochs_run),
            "best_epoch": int(fit.best_epoch),
            "total_optimizer_updates": total_updates,
            "best_epoch_optimizer_updates": best_updates,
            "selector_time_seconds": float(sel_time),
            "train_time_seconds": float(fit.train_time),
            "total_fit_time_seconds": float(sel_time + fit.train_time),
            "wall_clock_seconds": float(wall_clock_s),
            "val_accuracy": float(fit.val_accuracy),
            "val_macro_f1": float(fit.val_macro_f1),
            "val_roc_auc": fit.val_roc_auc,
            "val_loss": float(fit.val_loss),
            "test_accuracy": "NA",
            "test_macro_f1": "NA",
            "test_roc_auc": "NA",
            "test_noise_generated": False,
            "test_evaluation_called": False,
            "diagnostics": diag,
            **ram_stats,
        })
        del fit, X_tr_in, X_va_in
        gc.collect()

    # Conservative final runtime projection from observed full-data seed 42 runs
    total_bench_wall = sum(r["wall_clock_seconds"] for r in rows)
    mb_rf_row = next(r for r in rows if r["dataset"] == "MiniBooNE" and r["model"] == "rf_filter")
    mb_mlp_n100_row = next(r for r in rows if r["dataset"] == "MiniBooNE" and r["condition"] == "N100" and r["model"] == "mlp")
    jn_rf_row = next(r for r in rows if r["dataset"] == "jannis" and r["model"] == "rf_filter")
    est_full_mlp_all_seeds = 3 * (
        next(r for r in rows if r["dataset"] == "MiniBooNE" and r["condition"] == "N0")["train_time_seconds"]
        + 3.0 * mb_mlp_n100_row["train_time_seconds"]
        + mb_rf_row["selector_time_seconds"]
        + 4.0 * jn_rf_row["total_fit_time_seconds"]
        + 60.0  # approx XGB + 5k overhead allowance per seed
    )

    out_payload = {
        "benchmark_gate": "EA4_VALIDATION_ONLY_FULL_DATA_BENCHMARK",
        "study": "extended",
        "study_block": "e3",
        "environment": env_meta,
        "test_noise_generated": False,
        "test_evaluation_called": False,
        "benchmark_predictor_fits": len(rows),
        "benchmark_rf_fits": sum(1 for r in rows if r["model"] == "rf_filter"),
        "total_wall_clock_seconds": float(total_bench_wall),
        "max_peak_process_ram_mb": max((r["peak_process_ram_mb"] for r in rows if r["peak_process_ram_mb"] is not None), default=None),
        "max_os_cumulative_peak_ram_mb": max((r["os_cumulative_peak_ram_mb"] for r in rows if r["os_cumulative_peak_ram_mb"] is not None), default=None),
        "runs": rows,
        "final_matrix_runtime_projection": {
            "matrix_counts": {"new_predictors": 72, "new_rf_fits": 12, "new_5k_predictors": 36, "new_full_predictors": 36},
            "rough_upper_bound_seconds": round(float(est_full_mlp_all_seeds), 1),
            "note": "Indicative projection from seed=42 MLP/RF full-data timings; actual XGBoost hist and 5k runs will be benchmarked/timed directly only if Final-E3 is authorized.",
        },
    }
    write_json_atomic(pilot_dir / "benchmark_validation_only_seed42.json", out_payload)
    csv_cols = [k for k in rows[0].keys() if k != "diagnostics"]
    csv_rows = [{k: v for k, v in r.items() if k != "diagnostics"} for r in rows]
    write_csv_atomic(pilot_dir / "benchmark_validation_only_seed42.csv", csv_cols, csv_rows)
    return out_payload


# ---------------------------------------------------------------------------
# 7. Final E3 Selection Payload Validator & Shared Record Validator (F4/F5/E4-F2/E4-F3)
# ---------------------------------------------------------------------------


def validate_e3_selection_artifact_payload(
    sel_payload: Any,
    *,
    expected_run_id: str,
    expected_dataset: str,
    expected_size_label: str,
    expected_subset_id: str,
    expected_n_train: int,
    expected_selector: str,
    expected_selector_seed: int,
    expected_d0: int,
    expected_dn: int,
) -> list[str]:
    """Validate E3 N100 selected-feature JSON structure, ordering, diagnostics, RF tie-break, and Random bit-exactness."""
    errors: list[str] = []
    if not isinstance(sel_payload, dict):
        return ["Selection payload is not a JSON object."]
    for key, exp in (
        ("study", "extended"),
        ("study_block", "e3"),
        ("phase", "final"),
        ("run_id", expected_run_id),
        ("dataset", expected_dataset),
        ("size", expected_size_label),
        ("subset_id", expected_subset_id),
        ("condition", "N100"),
        ("selector", expected_selector),
    ):
        if sel_payload.get(key) != exp:
            errors.append(f"{key}={sel_payload.get(key)!r} != {exp!r}")
    for key, exp in (
        ("n_train", expected_n_train),
        ("selector_seed", expected_selector_seed),
        ("d0", expected_d0),
        ("dn", expected_dn),
        ("k", expected_d0),
    ):
        v = sel_payload.get(key)
        if not isinstance(v, int) or isinstance(v, bool) or v != int(exp):
            errors.append(f"{key}={v!r} != {exp!r}")

    n_total = int(expected_d0) + int(expected_dn)
    indices = sel_payload.get("selected_indices")
    if (
        not isinstance(indices, list)
        or not all(isinstance(i, int) and not isinstance(i, bool) for i in indices)
        or len(indices) != int(expected_d0)
        or len(set(indices)) != int(expected_d0)
        or indices != sorted(indices)
        or (indices and (indices[0] < 0 or indices[-1] >= n_total))
    ):
        errors.append("Invalid selected_indices.")
        return errors

    exp_diag = compute_selection_diagnostics(indices, d0=int(expected_d0), dn=int(expected_dn))
    if sel_payload.get("diagnostics") != exp_diag:
        errors.append("diagnostics mismatch.")

    if expected_selector == "rf_filter":
        rk = sel_payload.get("rf_ranking_indices")
        imp = sel_payload.get("rf_importances")
        if (
            not isinstance(rk, list)
            or len(rk) != n_total
            or sorted(rk) != list(range(n_total))
            or not isinstance(imp, list)
            or len(imp) != n_total
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) and float(v) >= 0.0 for v in imp)
        ):
            errors.append("Invalid rf_ranking_indices / rf_importances.")
        else:
            imp_arr = np.asarray(imp, dtype=np.float64)
            idx_arr = np.arange(n_total, dtype=np.int64)
            if np.lexsort((idx_arr, -imp_arr)).tolist() != rk or sorted(rk[: int(expected_d0)]) != indices:
                errors.append("RF ranking tie-break or top-k mismatch.")
    elif expected_selector == "random_selection":
        re_rand = select_random_features(n_features=n_total, k=int(expected_d0), seed=int(expected_selector_seed))
        if list(re_rand.selected_indices) != indices:
            errors.append("Random Selection not bit-for-bit reproducible.")

    return errors


def _validate_e3_final_record(
    csv_path: Path,
    cfg: dict[str, Any],
    manifest: dict[str, Any],
    *,
    output_root: str,
    expected_new_set: set[tuple[str, str, str, str, int]],
    expected_n100_fps_by_size: dict[tuple[str, str, int], dict[str, str]],
    repo_root: Path | None = None,
) -> tuple[dict[str, Any] | None, str | None, str | None, tuple[str, str, str, str, int] | None]:
    """Validate one E3 final CSV/sidecar/selection trio strictly (shared by analyzer and resume)."""
    meta_path = csv_path.with_name(csv_path.stem + ".meta.json")
    if not meta_path.exists():
        return None, "missing_sidecar", "Missing .meta.json", None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return None, "corrupt_sidecar", str(exc), None
    if not isinstance(meta, dict):
        return None, "corrupt_sidecar", "Sidecar is not a JSON object", None
    if meta.get("study") != "extended" or meta.get("study_block") != "e3" or meta.get("phase") != "final":
        return None, "wrong_study_block_or_phase", f"{meta.get('study')}/{meta.get('study_block')}/{meta.get('phase')}", None

    rec, row_err = _read_single_csv_row(csv_path)
    if row_err or rec is None:
        return None, "invalid_csv", row_err or "CSV read failed", None
    if rec.get("run_id") != csv_path.stem:
        return None, "run_id_filename_mismatch", f"{rec.get('run_id')!r} != {csv_path.stem!r}", None

    ds = rec["dataset"]
    size_lbl = str(meta.get("size_label", ""))
    cond = rec["condition"]
    model_id = rec["model"]
    rep_seed = _to_int_or_none(rec.get("repeat_seed"))
    cell_t = (ds, size_lbl, cond, model_id, rep_seed) if rep_seed is not None else None

    if rec.get("status") != "success" or meta.get("status") != "success":
        failed_ct = cell_t if (cell_t is not None and cell_t in expected_new_set) else None
        return None, "failed_or_incomplete_excluded", f"csv={rec.get('status')!r}, meta={meta.get('status')!r}", failed_ct

    if rec["experiment"] != "E3" or cell_t is None or cell_t not in expected_new_set:
        return None, "unexpected_experimental_cell", f"{ds}/{size_lbl}/{cond}/{model_id}/seed{rep_seed}", None

    deps = manifest.get("dependency_fingerprints", {})
    d0 = int(deps["n_features"][ds])
    dn = compute_dn(d0, cond)
    k_exp = d0 if (cond == "N0" or model_id in ("rf_filter", "random_selection")) else d0 + dn
    subset_id = str(deps["subset_ids"][ds][size_lbl])
    n_train_exp = int(deps["subset_counts"][ds][size_lbl])
    split_id_exp = str(deps["split_ids"][ds])
    ds_snap_exp = str(deps["dataset_snapshots"][ds])
    raw_snap_exp = str(deps["raw_snapshots"][ds])
    scheme = str(cfg["seed_scheme_version"])
    sel_exp_sem = str(cfg["e3"].get("selector_seed_experiment_semantic", "E2"))
    expected_cpu_threads = int(cfg["execution"]["cpu_threads"])
    approved_envs = set(manifest.get("approved_environments", []))
    fam = _model_family(model_id)
    sel_cfg_dict = cfg["models"]["selected"][ds][fam]
    cand_exp = str(sel_cfg_dict["candidate_id"])
    eff_hash_exp = str(deps["selected_model_config_hashes"][ds][fam])
    exp_n_params = expected_mlp_n_params(k_exp, sel_cfg_dict["hidden_dims"]) if fam == "mlp" else None
    exp_mseed = derive_model_seed(ds, rep_seed, model_id, scheme_version=scheme)
    exp_sseed = (
        derive_selector_seed(ds, rep_seed, sel_exp_sem, cond, model_id, scheme_version=scheme)
        if (cond == "N100" and model_id in ("rf_filter", "random_selection"))
        else None
    )
    exp_nseeds = derive_noise_seeds(ds, rep_seed, scheme_version=scheme)
    exp_extra_nseed = derive_e3_extra_noise_seed(ds, rep_seed, domain=str(cfg["e3"].get("extra_noise_domain", "E3_train_extra_v1")), scheme_version=scheme)
    exp_nseed_col = int(exp_nseeds["train"]) if cond == "N100" else None

    cell_key = compute_ext_scientific_cell_key(
        study_block="e3",
        dataset=ds,
        dataset_snapshot_id=ds_snap_exp,
        parent_split_id=split_id_exp,
        subset_id=subset_id,
        n_train=n_train_exp,
        experiment="E3",
        condition=cond,
        actual_dn=dn,
        model=model_id,
        selector=model_id if (cond == "N100" and model_id in ("rf_filter", "random_selection")) else "none",
        k_effective=k_exp,
        repeat_seed=rep_seed,
        config_id=str(manifest["config_id"]),
        noise_scheme_version=scheme,
    )
    exec_key = compute_ext_execution_key(
        identity_key=cell_key,
        study_block="e3",
        phase="final",
        git_commit=str(manifest["git_commit"]),
        environment_id=rec["environment_id"],
        device=rec["device"],
        cpu_threads=expected_cpu_threads,
    )

    nr_val = _to_float_or_none(rec.get("noise_ratio"))
    anr_val = _to_float_or_none(meta.get("actual_noise_ratio"))
    if (
        _to_int_or_none(rec["openml_id"]) != int(cfg["datasets"][ds]["openml_id"])
        or rec["split_id"] != split_id_exp
        or meta.get("parent_split_id") != split_id_exp
        or meta.get("subset_id") != subset_id
        or meta.get("dataset_snapshot_id") != ds_snap_exp
        or meta.get("raw_snapshot_id") != raw_snap_exp
        or _to_int_or_none(rec["n_train"]) != n_train_exp
        or _to_int_or_none(meta.get("n_train")) != n_train_exp
        or _to_int_or_none(rec["n_original_features"]) != d0
        or _to_int_or_none(rec["n_noise_features"]) != dn
        or _to_int_or_none(rec["n_selected_features"]) != k_exp
        or _to_int_or_none(meta.get("input_dim")) != k_exp
        or _to_int_or_none(rec.get("n_params")) != exp_n_params
        or _to_int_or_none(meta.get("n_params")) != exp_n_params
        or nr_val is None
        or abs(nr_val - float(cfg["noise"]["levels"][cond])) > 1e-9
        or anr_val is None
        or abs(anr_val - compute_actual_noise_ratio(d0, dn)) > 1e-9
    ):
        return None, "dimension_split_or_subset_mismatch", f"{ds}/{size_lbl}/{cond}/{model_id}/seed{rep_seed}", None

    if (
        rec["config_id"] != manifest["config_id"]
        or meta.get("freeze_manifest_config_id") != manifest["config_id"]
        or meta.get("freeze_manifest_config_sha256") != manifest["config_sha256"]
        or rec["git_commit"] != manifest["git_commit"]
        or meta.get("freeze_manifest_git_commit") != manifest["git_commit"]
        or rec["environment_id"] not in approved_envs
        or _to_int_or_none(meta.get("cpu_threads")) != expected_cpu_threads
        or meta.get("candidate_id") != cand_exp
        or meta.get("effective_model_config_hash") != eff_hash_exp
        or meta.get("scientific_cell_key") != cell_key
        or meta.get("execution_key") != exec_key
        or _to_int_or_none(rec["model_seed"]) != exp_mseed
        or _to_int_or_none(rec.get("selector_seed")) != exp_sseed
        or _to_int_or_none(rec.get("noise_seed")) != exp_nseed_col
        or _to_int_or_none(rec["split_seed"]) != int(cfg["split"]["split_seed"])
        or _to_int_or_none(rec["subsample_seed"]) != int(cfg["split"]["subsample_seed"])
    ):
        return None, "provenance_or_identity_mismatch", f"cell={cell_key}", None

    exp_seed_manifest = {
        "noise": {k: int(v) for k, v in exp_nseeds.items()},
        "train_extra_noise_seed": int(exp_extra_nseed),
        "model_seed": int(exp_mseed),
        "selector_seed": int(exp_sseed) if exp_sseed is not None else None,
    }
    exp_nfp = (
        {"train": "none_N0", "val": "none_N0", "test": "none_N0"}
        if cond == "N0"
        else expected_n100_fps_by_size[(ds, size_lbl, rep_seed)]
    )
    if meta.get("seed_stream_manifest") != exp_seed_manifest or meta.get("noise_fingerprint") != exp_nfp:
        return None, "noise_or_seed_stream_mismatch", f"{ds}/{size_lbl}/{cond}/seed{rep_seed}", None

    # Validate metrics + val_loss + runtime + optimizer/boosting diagnostics
    metrics_vals: dict[str, float | None] = {}
    for m_col in ("val_accuracy", "val_macro_f1", "test_accuracy", "test_macro_f1"):
        mv = _to_float_or_none(rec.get(m_col))
        if mv is None or not (0.0 <= mv <= 1.0):
            return None, "invalid_metrics", f"{m_col}={rec.get(m_col)!r}", None
        metrics_vals[m_col] = mv
    for opt_src, opt_key, val_raw in (("csv", "test_roc_auc", rec.get("test_roc_auc")), ("meta", "val_roc_auc", meta.get("val_roc_auc"))):
        if val_raw not in (None, "", "NA"):
            ov = _to_float_or_none(val_raw)
            if ov is None or not (0.0 <= ov <= 1.0):
                return None, "invalid_optional_roc_auc", f"{opt_src}:{opt_key}={val_raw!r}", None
            if opt_key == "test_roc_auc":
                metrics_vals["test_roc_auc"] = ov
        elif opt_key == "test_roc_auc":
            metrics_vals["test_roc_auc"] = None

    val_loss = _to_float_or_none(meta.get("val_loss"))
    if val_loss is None or val_loss < 0.0:
        return None, "invalid_val_loss", str(meta.get("val_loss")), None

    sel_t = _to_float_or_none(rec.get("selector_time"))
    trn_t = _to_float_or_none(rec.get("train_time"))
    tot_t = _to_float_or_none(rec.get("total_fit_time"))
    if sel_t is None or sel_t < 0.0 or trn_t is None or trn_t < 0.0 or tot_t is None or tot_t < 0.0 or abs(tot_t - (sel_t + trn_t)) > 1e-6:
        return None, "invalid_runtime_fields", f"sel={sel_t}, trn={trn_t}, tot={tot_t}", None

    # Validate MLP optimizer updates vs XGBoost diagnostics cleanly
    batch_size = int(cfg["models"]["mlp_training"]["batch_size"])
    epochs_run = _to_int_or_none(rec.get("epochs_run"))
    best_epoch = _to_int_or_none(rec.get("best_epoch"))
    steps_per_ep = _to_int_or_none(meta.get("steps_per_epoch"))
    tot_updates = _to_int_or_none(meta.get("total_optimizer_updates"))
    best_updates = _to_int_or_none(meta.get("best_epoch_optimizer_updates"))
    if fam == "mlp":
        exp_steps = int(math.ceil(n_train_exp / batch_size))
        if (
            epochs_run is None
            or best_epoch is None
            or epochs_run <= 0
            or best_epoch <= 0
            or best_epoch > epochs_run
            or steps_per_ep != exp_steps
            or tot_updates != epochs_run * exp_steps
            or best_updates != best_epoch * exp_steps
        ):
            return None, "invalid_mlp_optimizer_diagnostics", f"ep={epochs_run}, best={best_epoch}, steps={steps_per_ep}", None
    else:
        if epochs_run is not None or best_epoch is not None or steps_per_ep is not None or tot_updates is not None:
            return None, "invalid_xgboost_diagnostics", "Expected None epochs/optimizer_updates for xgboost", None

    # Validate selection JSON for N100 RF / Random; else expect None selected_features_path
    if cond == "N100" and model_id in ("rf_filter", "random_selection"):
        sel_rel = meta.get("selected_features_path")
        if not _is_portable_rel_str(sel_rel):
            return None, "non_portable_selection_path", str(sel_rel), None
        try:
            sel_abs = resolve_safe_extension_path(str(sel_rel), output_root, repo_root=repo_root)
        except ValueError as exc:
            return None, "unsafe_selection_path", str(exc), None
        if not sel_abs.exists():
            return None, "missing_selection_json", str(sel_rel), None
        try:
            sel_payload = json.loads(sel_abs.read_text(encoding="utf-8"))
        except Exception as exc:
            return None, "corrupt_selection_json", str(exc), None
        sel_errs = validate_e3_selection_artifact_payload(
            sel_payload,
            expected_run_id=rec["run_id"],
            expected_dataset=ds,
            expected_size_label=size_lbl,
            expected_subset_id=subset_id,
            expected_n_train=n_train_exp,
            expected_selector=model_id,
            expected_selector_seed=int(exp_sseed),
            expected_d0=d0,
            expected_dn=dn,
        )
        if sel_errs:
            return None, "invalid_selection_json", "; ".join(sel_errs), None
        diag = sel_payload["diagnostics"]
    else:
        if meta.get("selected_features_path") is not None:
            return None, "unexpected_selection_path", str(meta.get("selected_features_path")), None
        diag = compute_selection_diagnostics(list(range(k_exp)), d0=d0, dn=dn)

    if (
        _to_int_or_none(rec["selected_original_count"]) != int(diag["selected_original_count"])
        or _to_int_or_none(rec["selected_noise_count"]) != int(diag["selected_noise_count"])
        or meta.get("diagnostics") != diag
    ):
        return None, "selection_diagnostics_mismatch", "CSV/meta/selection diagnostics mismatch", None

    return {
        "csv_row": rec,
        "cell_tuple": cell_t,
        "run_id": rec["run_id"],
        "is_source_reference": False,
        "is_alias": False,
        "source_study": "extended_e3",
        "source_run_id": rec["run_id"],
        "source_config_id": rec["config_id"],
        "source_commit": rec["git_commit"],
        "source_scientific_cell_key": cell_key,
        "source_execution_key": exec_key,
        "source_artifact_sha256": _sha256_file(csv_path),
        "dataset": ds,
        "openml_id": int(rec["openml_id"]),
        "size": size_lbl,
        "subset_id": subset_id,
        "n_train": n_train_exp,
        "condition": cond,
        "model": model_id,
        "alias_of_model": None,
        "repeat_seed": rep_seed,
        "split_id": split_id_exp,
        "d0": d0,
        "dn": dn,
        "k": k_exp,
        "input_dim": k_exp,
        "n_params": exp_n_params,
        "epochs_run": epochs_run,
        "best_epoch": best_epoch,
        "steps_per_epoch": steps_per_ep,
        "total_optimizer_updates": tot_updates,
        "best_epoch_optimizer_updates": best_updates,
        "environment_id": rec["environment_id"],
        "val_accuracy": float(metrics_vals["val_accuracy"]),
        "val_macro_f1": float(metrics_vals["val_macro_f1"]),
        "test_accuracy": float(metrics_vals["test_accuracy"]),
        "test_macro_f1": float(metrics_vals["test_macro_f1"]),
        "test_roc_auc": metrics_vals.get("test_roc_auc"),
        "selector_time": float(sel_t),
        "train_time": float(trn_t),
        "total_fit_time": float(tot_t),
        "selected_original_count": int(diag["selected_original_count"]),
        "selected_noise_count": int(diag["selected_noise_count"]),
        "original_retention": float(diag["original_retention"]),
        "noise_rejection": diag["noise_rejection"],
        "expected_random_retention": float(diag["expected_random_retention"]),
        "expected_random_rejection": diag["expected_random_rejection"],
        "selected_features_path": meta.get("selected_features_path"),
        "runtime_telemetry": meta.get("runtime_telemetry"),
    }, None, None, None


def _build_expected_fps_from_audit_and_manifest(
    cfg: dict[str, Any],
    manifest: dict[str, Any],
    repo_root: Path,
) -> dict[tuple[str, str, int], dict[str, str]]:
    """Recompute exact expected (dataset, size, seed) train/val/test N100 noise fingerprints from frozen subsets + noise bridge."""
    root = repo_root.resolve()
    manifests_dir = resolve_safe_extension_path(cfg["paths"]["manifests_dir"], _assert_block_e3(cfg), repo_root=root)
    scheme = str(cfg["seed_scheme_version"])
    extra_domain = str(cfg["e3"].get("extra_noise_domain", "E3_train_extra_v1"))
    out: dict[tuple[str, str, int], dict[str, str]] = {}
    for ds in cfg["datasets"]:
        sub_m = json.loads((manifests_dir / f"subsets_{ds}.json").read_text(encoding="utf-8"))
        d0 = int(sub_m["d0"])
        for rep_seed in [int(s) for s in cfg["seeds"]["repeat_seeds"]]:
            nb = build_e3_noise_bridge(
                dataset=ds,
                repeat_seed=rep_seed,
                d0=d0,
                subset_manifest=sub_m,
                include_test=True,
                extra_domain=extra_domain,
                scheme_version=scheme,
            )
            for size_lbl in ("5k", "10k", "full"):
                out[(ds, size_lbl, rep_seed)] = {
                    "train": str(nb["fingerprints"][f"train_{size_lbl}"]),
                    "val": str(nb["fingerprints"]["val"]),
                    "test": str(nb["fingerprints"]["test_actual"]),
                }
    return out


def find_valid_block_e3_completed_execution(
    raw_dir: Path,
    output_root: str,
    *,
    cfg: dict[str, Any],
    manifest: dict[str, Any],
    execution_key: str,
    scientific_cell_key: str,
    target_cell: tuple[str, str, str, str, int],
    expected_n100_fps_by_size: dict[tuple[str, str, int], dict[str, str]],
    repo_root: Path | None = None,
) -> Path | None:
    """Return path to latest strictly valid completed E3 attempt matching keys and F4/F5/E4-F3 invariants."""
    for csv_path in sorted(raw_dir.glob(f"*__{execution_key}__a*.csv"), reverse=True):
        validated, _, _, _ = _validate_e3_final_record(
            csv_path,
            cfg,
            manifest,
            output_root=output_root,
            expected_new_set={target_cell},
            expected_n100_fps_by_size=expected_n100_fps_by_size,
            repo_root=repo_root,
        )
        if validated is not None and validated["source_execution_key"] == execution_key and validated["source_scientific_cell_key"] == scientific_cell_key:
            return csv_path
    return None


def _select_e3_target_cells(
    cfg: dict[str, Any],
    *,
    dataset: str | None = None,
    size: str | None = None,
    seed: int | None = None,
    seeds: Sequence[int] | None = None,
    run_all: bool = False,
) -> tuple[list[tuple[str, str, str, str, int]], list[str], list[int]]:
    all_ds = list(cfg["datasets"].keys())
    all_new_sizes = [str(s["label"]) for s in cfg["e3"]["sizes"] if not s.get("is_anchor", False)]
    all_seeds = [int(s) for s in cfg["seeds"]["repeat_seeds"]]

    if seed is not None and seeds is not None:
        raise ValueError("Specify either --seed or --seeds, not both (E3-F1).")
    if run_all and (seed is not None or seeds is not None):
        raise ValueError("Do not combine --all with --seed or --seeds (E3-F1).")

    req_ds = [dataset] if dataset is not None else all_ds
    req_sizes = [size] if size is not None else all_new_sizes
    if seeds is not None:
        raw_seeds = [int(s) for s in seeds]
        if not raw_seeds:
            raise ValueError("--seeds cannot be empty (E3-F1).")
        if len(set(raw_seeds)) != len(raw_seeds):
            raise ValueError(f"Duplicate seeds in --seeds are not allowed: {raw_seeds} (E3-F1).")
        req_seeds = raw_seeds
    elif seed is not None:
        req_seeds = [int(seed)]
    elif run_all:
        req_seeds = list(all_seeds)
    else:
        raise ValueError("Explicit seed scope required: specify --seed, --seeds, or --all (E3-F1).")

    for d in req_ds:
        if d not in all_ds:
            raise ValueError(f"Unknown E3 dataset {d!r}; expected {all_ds}.")
    for sz in req_sizes:
        if sz not in all_new_sizes:
            raise ValueError(f"Size {sz!r} is not an E3 new size; expected {all_new_sizes}.")
    for s in req_seeds:
        if s not in all_seeds:
            raise ValueError(f"Seed {s!r} not in {all_seeds}.")

    cell_specs = [
        ("N0", "xgboost"),
        ("N0", "mlp"),
        ("N100", "xgboost"),
        ("N100", "mlp"),
        ("N100", "rf_filter"),
        ("N100", "random_selection"),
    ]
    cells = [(d, sz, c, m, s) for d in req_ds for sz in req_sizes for s in req_seeds for (c, m) in cell_specs]
    return cells, req_ds, req_seeds


def verify_e3_final_test_noise_bridge(
    cfg: dict[str, Any],
    manifest: dict[str, Any],
    *,
    repo_root: Path | None = None,
) -> dict[tuple[str, str, int], dict[str, str]]:
    """Verify E3 test-noise fingerprints against stored Core N100 sidecars across all 6 (dataset, seed) pairs BEFORE predictions (E3-F2).

    Writes post-authorization report ONLY to results/extended/e3/manifests/noise_bridge_final_verification.json,
    preserving pre-freeze noise_bridge_verification.json byte-for-byte.
    """
    output_root = _assert_block_e3(cfg)
    root = (repo_root or Path.cwd()).resolve()
    manifests_dir = resolve_safe_extension_path(cfg["paths"]["manifests_dir"], output_root, repo_root=root)
    pre_nb_path = manifests_dir / "noise_bridge_verification.json"
    if not pre_nb_path.exists():
        raise FileNotFoundError(f"Missing pre-freeze noise bridge verification manifest: {pre_nb_path}")
    pre_nb_sha = _sha256_file(pre_nb_path)

    core_raw_dir = _resolve_core_paths(cfg, root)["core_raw_dir"]
    scheme = str(cfg["seed_scheme_version"])
    extra_domain = str(cfg["e3"].get("extra_noise_domain", "E3_train_extra_v1"))

    entries: dict[str, Any] = {}
    issues: list[dict[str, str]] = []
    out: dict[tuple[str, str, int], dict[str, str]] = {}

    for ds in cfg["datasets"]:
        sub_m = json.loads((manifests_dir / f"subsets_{ds}.json").read_text(encoding="utf-8"))
        d0 = int(sub_m["d0"])
        for rep_seed in [int(s) for s in cfg["seeds"]["repeat_seeds"]]:
            tag = f"{ds}_seed{rep_seed}"
            sidecar_fps: dict[str, dict[str, str]] = {}
            for model_id in ("xgboost", "mlp", "rf_filter", "random_selection"):
                matches = sorted(core_raw_dir.glob(f"{ds}_E2_{model_id}_N100_seed{rep_seed}__*.csv"))
                if len(matches) != 1:
                    issues.append({"pair": tag, "issue": f"core_n100_csv_count:{model_id}={len(matches)}"})
                    continue
                meta_p = matches[0].with_name(f"{matches[0].stem}.meta.json")
                if not meta_p.exists():
                    issues.append({"pair": tag, "issue": f"missing_core_meta:{meta_p.name}"})
                    continue
                meta_obj = json.loads(meta_p.read_text(encoding="utf-8"))
                nfp = meta_obj.get("noise_fingerprint")
                if not isinstance(nfp, dict) or set(nfp.keys()) != {"train", "val", "test"}:
                    issues.append({"pair": tag, "issue": f"invalid_core_nfp:{model_id}"})
                    continue
                sidecar_fps[model_id] = {k: str(v) for k, v in nfp.items()}

            distinct_fps = {json.dumps(v, sort_keys=True) for v in sidecar_fps.values()}
            if len(sidecar_fps) != 4 or len(distinct_fps) != 1:
                issues.append({"pair": tag, "issue": "inconsistent_core_n100_sidecar_fps"})
                continue

            core_fp = next(iter(sidecar_fps.values()))
            try:
                nb = build_e3_noise_bridge(
                    dataset=ds,
                    repeat_seed=rep_seed,
                    d0=d0,
                    subset_manifest=sub_m,
                    include_test=True,
                    expected_core_fp=core_fp,
                    extra_domain=extra_domain,
                    scheme_version=scheme,
                )
            except Exception as exc:
                issues.append({"pair": tag, "issue": f"noise_bridge_test_mismatch:{exc}"})
                continue

            test_match = nb["fingerprints"]["test_actual"] == core_fp["test"]
            train10_match = nb["fingerprints"]["train_10k"] == core_fp["train"]
            val_match = nb["fingerprints"]["val"] == core_fp["val"]
            if not (test_match and train10_match and val_match):
                issues.append({"pair": tag, "issue": "test_train10k_or_val_fp_mismatch"})
                continue

            entries[tag] = {
                "dataset": ds,
                "repeat_seed": rep_seed,
                "core_n100_sidecar_models_checked": sorted(sidecar_fps.keys()),
                "core_test_sidecar_fp": core_fp["test"],
                "e3_test_fp": nb["fingerprints"]["test_actual"],
                "core_train10k_sidecar_fp": core_fp["train"],
                "e3_train10k_fp": nb["fingerprints"]["train_10k"],
                "core_val_sidecar_fp": core_fp["val"],
                "e3_val_fp": nb["fingerprints"]["val"],
                "test_noise_match": True,
                "train10k_noise_match": True,
                "val_noise_match": True,
            }
            for size_lbl in ("5k", "10k", "full"):
                out[(ds, size_lbl, rep_seed)] = {
                    "train": str(nb["fingerprints"][f"train_{size_lbl}"]),
                    "val": str(nb["fingerprints"]["val"]),
                    "test": str(nb["fingerprints"]["test_actual"]),
                }

    final_report = {
        "audit_gate": "E3_FINAL_TEST_NOISE_BRIDGE",
        "study": "extended",
        "study_block": "e3",
        "config_id": manifest["config_id"],
        "config_sha256": manifest["config_sha256"],
        "git_commit": manifest["git_commit"],
        "pre_freeze_noise_bridge_path": to_repo_relative_posix(pre_nb_path, repo_root=root),
        "pre_freeze_noise_bridge_sha256": pre_nb_sha,
        "test_noise_generated_any": True,
        "core_test_noise_match_count": f"{len(entries)}/6",
        "status": "PASS" if (not issues and len(entries) == 6) else "FAIL",
        "entries": entries,
        "issues": issues,
    }
    write_json_atomic(manifests_dir / "noise_bridge_final_verification.json", final_report)
    if final_report["status"] != "PASS":
        raise ValueError(f"E3 final test-noise verification against Core sidecars FAILED: {issues}")
    return out


def run_block_e3_final(
    cfg: dict[str, Any],
    freeze_manifest_path: Path,
    *,
    device: str = "cpu",
    dataset: str | None = None,
    size: str | None = None,
    seed: int | None = None,
    seeds: Sequence[int] | None = None,
    run_all: bool = False,
    resume: bool = False,
    validation_mode: str = "live",
    batch_id: str | None = None,
    batch_auth_ref: str | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Run authorized Block E3 final matrix (strictly fail-closed against frozen manifest & Core audit)."""
    t_batch0 = time.perf_counter()
    if validation_mode != "live":
        raise ValueError(f"Final E3 execution requires validation_mode='live', got {validation_mode!r} (E3-F1 fail-closed).")
    output_root = _assert_block_e3(cfg)
    cells, req_ds, req_seeds = _select_e3_target_cells(cfg, dataset=dataset, size=size, seed=seed, seeds=seeds, run_all=run_all)

    root = (repo_root or Path.cwd()).resolve()
    deps = collect_block_e3_dependency_fingerprints(
        cfg,
        repo_root=root,
        allow_write_manifests=False,
        verify_actual_dataset_snapshots=True,
    )
    scope = build_block_e3_freeze_scope(cfg, subset_counts_by_dataset=deps["subset_counts"])
    env_meta = collect_environment_metadata(device=device, cpu_threads=int(cfg["execution"]["cpu_threads"]))

    manifest = validate_extension_freeze_manifest(
        freeze_manifest_path,
        cfg=cfg,
        requested_block="e3",
        requested_scope=scope,
        env_meta=env_meta,
        mode=validation_mode,
        expected_dependency_fingerprints=deps,
        repo_root=root,
    )

    manifests_dir = resolve_safe_extension_path(cfg["paths"]["manifests_dir"], output_root, repo_root=root)
    raw_dir = resolve_safe_extension_path(cfg["paths"]["raw_dir"], output_root, repo_root=root)
    sel_dir = resolve_safe_extension_path(f"{cfg['paths']['selected_features_dir']}/final", output_root, repo_root=root)
    logs_dir = resolve_safe_extension_path(cfg["paths"]["logs_dir"], output_root, repo_root=root)
    raw_dir.mkdir(parents=True, exist_ok=True)
    sel_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    write_environment_manifest(manifests_dir / "environment_manifest.json", env_meta)

    exp_fps_by_size = verify_e3_final_test_noise_bridge(cfg, manifest, repo_root=root)
    scheme = str(cfg["seed_scheme_version"])
    extra_domain = str(cfg["e3"].get("extra_noise_domain", "E3_train_extra_v1"))
    sel_exp_sem = str(cfg["e3"].get("selector_seed_experiment_semantic", "E2"))
    mlp_tcfg = cfg["models"]["mlp_training"]
    batch_size = int(mlp_tcfg["batch_size"])
    cpu_threads = int(cfg["execution"]["cpu_threads"])
    eval_labels = list(cfg["evaluation"]["labels"])
    zero_div = float(cfg["evaluation"]["macro_f1_zero_division"])
    threshold = float(mlp_tcfg["threshold"])

    ds_frames: dict[str, dict[str, Any]] = {}
    prep_cache: dict[tuple[str, str], dict[str, Any]] = {}
    noise_cache: dict[tuple[str, int], dict[str, Any]] = {}

    successful_new = 0
    resumed_cnt = 0
    new_rf_fits = 0
    failed_details: list[dict[str, Any]] = []

    for ds, size_lbl, cond, model_id, rep_seed in cells:
        d0 = int(deps["n_features"][ds])
        dn = compute_dn(d0, cond)
        k_eff = d0 if (cond == "N0" or model_id in ("rf_filter", "random_selection")) else d0 + dn
        subset_id = str(deps["subset_ids"][ds][size_lbl])
        n_train_exp = int(deps["subset_counts"][ds][size_lbl])
        split_id_exp = str(deps["split_ids"][ds])
        ds_snap_exp = str(deps["dataset_snapshots"][ds])
        raw_snap_exp = str(deps["raw_snapshots"][ds])

        cell_key = compute_ext_scientific_cell_key(
            study_block="e3",
            dataset=ds,
            dataset_snapshot_id=ds_snap_exp,
            parent_split_id=split_id_exp,
            subset_id=subset_id,
            n_train=n_train_exp,
            experiment="E3",
            condition=cond,
            actual_dn=dn,
            model=model_id,
            selector=model_id if (cond == "N100" and model_id in ("rf_filter", "random_selection")) else "none",
            k_effective=k_eff,
            repeat_seed=rep_seed,
            config_id=str(manifest["config_id"]),
            noise_scheme_version=scheme,
        )
        exec_key = compute_ext_execution_key(
            identity_key=cell_key,
            study_block="e3",
            phase="final",
            git_commit=str(manifest["git_commit"]),
            environment_id=env_meta["environment_id"],
            device=device,
            cpu_threads=cpu_threads,
        )

        if resume:
            found = find_valid_block_e3_completed_execution(
                raw_dir,
                output_root,
                cfg=cfg,
                manifest=manifest,
                execution_key=exec_key,
                scientific_cell_key=cell_key,
                target_cell=(ds, size_lbl, cond, model_id, rep_seed),
                expected_n100_fps_by_size=exp_fps_by_size,
                repo_root=root,
            )
            if found is not None:
                resumed_cnt += 1
                continue

        run_prefix = f"extE3_{ds}_E3_{size_lbl}_{model_id}_{cond}_seed{rep_seed}"
        attempt_id = next_attempt_id(raw_dir, f"{run_prefix}__{exec_key}")
        run_id = f"{run_prefix}__{exec_key}__a{attempt_id:02d}"
        csv_p = resolve_safe_extension_path(f"{cfg['paths']['raw_dir']}/{run_id}.csv", output_root, repo_root=root)
        meta_p = resolve_safe_extension_path(f"{cfg['paths']['raw_dir']}/{run_id}.meta.json", output_root, repo_root=root)
        err_p = resolve_safe_extension_path(f"{cfg['paths']['raw_dir']}/{run_id}.error.txt", output_root, repo_root=root)

        try:
            if ds not in ds_frames:
                _, _, X_proc, y_bin, raw_sha, proc_sha, target_mapping = _load_processed_dataset_frame(ds, cfg, root)
                if proc_sha != ds_snap_exp or raw_sha != raw_snap_exp:
                    raise ValueError(f"Runtime snapshot mismatch for {ds!r}")
                sub_m = json.loads((manifests_dir / f"subsets_{ds}.json").read_text(encoding="utf-8"))
                core_sp_path = _resolve_core_paths(cfg, root)["core_manifests_dir"] / f"split_{ds}.json"
                core_sp_obj = json.loads(core_sp_path.read_text(encoding="utf-8"))
                verify_split_manifest_integrity(
                    core_sp_obj,
                    split_path=core_sp_path,
                    expected_dataset=ds,
                    expected_processed_snapshot_sha256=proc_sha,
                    expected_split_id=split_id_exp,
                )
                if (
                    core_sp_obj["test_indices"] != sub_m["fixed_holdouts"]["test_indices"]
                    or core_sp_obj["test_original_row_ids"] != sub_m["fixed_holdouts"]["test_original_row_ids"]
                ):
                    raise ValueError(f"E3 subset holdout mismatch against verified Core split manifest for {ds!r}.")
                ds_frames[ds] = {
                    "X_proc": X_proc,
                    "y_bin": y_bin,
                    "proc_sha": proc_sha,
                    "target_mapping": target_mapping,
                    "sub_m": sub_m,
                    "core_split": core_sp_obj,
                }

            df_ctx = ds_frames[ds]
            sub_m = df_ctx["sub_m"]
            if (ds, size_lbl) not in prep_cache:
                bundle = _build_training_bundle_for_subset(
                    dataset_name=ds,
                    openml_id=int(cfg["datasets"][ds]["openml_id"]),
                    X_proc=df_ctx["X_proc"],
                    y_bin=df_ctx["y_bin"],
                    target_mapping=df_ctx["target_mapping"],
                    processed_snapshot_sha256=df_ctx["proc_sha"],
                    subset_manifest=sub_m,
                    size_label=size_lbl,
                )
                holdout = build_holdout_bundle(
                    ds,
                    int(cfg["datasets"][ds]["openml_id"]),
                    df_ctx["X_proc"],
                    pd.Series(df_ctx["y_bin"]),
                    df_ctx["core_split"],
                    cfg,
                    expected_split_id=split_id_exp,
                    expected_processed_snapshot_sha256=df_ctx["proc_sha"],
                )
                tx_b, fitted_prep = preprocess_training_bundle(bundle, cfg)
                X_test_tx = transform_features(fitted_prep, holdout.X_test)
                prep_cache[(ds, size_lbl)] = {
                    "tx_bundle": tx_b,
                    "X_test_tx": X_test_tx,
                    "y_test": holdout.y_test,
                }

            p_ctx = prep_cache[(ds, size_lbl)]
            tx_b = p_ctx["tx_bundle"]

            if (ds, rep_seed) not in noise_cache:
                noise_cache[(ds, rep_seed)] = build_e3_noise_bridge(
                    dataset=ds,
                    repeat_seed=rep_seed,
                    d0=d0,
                    subset_manifest=sub_m,
                    include_test=True,
                    extra_domain=extra_domain,
                    scheme_version=scheme,
                )
            nb = noise_cache[(ds, rep_seed)]

            m_seed = derive_model_seed(ds, rep_seed, model_id, scheme_version=scheme)
            s_seed = (
                derive_selector_seed(ds, rep_seed, sel_exp_sem, cond, model_id, scheme_version=scheme)
                if (cond == "N100" and model_id in ("rf_filter", "random_selection"))
                else None
            )
            fam = _model_family(model_id)
            sel_arch = cfg["models"]["selected"][ds][fam]
            cand_id = str(sel_arch["candidate_id"])
            eff_hash = str(deps["selected_model_config_hashes"][ds][fam])

            sel_rel_str: str | None = None
            t_cell0 = time.perf_counter()
            rss_before_b, _, ram_method = _query_process_memory_bytes()
            if cond == "N0":
                X_tr_in, y_tr_in = tx_b.X_train, tx_b.y_train
                X_va_in, y_va_in = tx_b.X_val, tx_b.y_val
                X_te_in, y_te_in = p_ctx["X_test_tx"], p_ctx["y_test"]
                sel_time = 0.0
                diag = compute_selection_diagnostics(list(range(d0)), d0=d0, dn=0)
                nfp_meta = {"train": "none_N0", "val": "none_N0", "test": "none_N0"}
                nseed_csv: int | str = "NA"
            else:
                noisy = inject_training_bundle_noise(
                    tx_b,
                    cond,
                    {"train": nb["noise_seeds"]["train"], "val": nb["noise_seeds"]["val"]},
                    train_pool=nb["pools_by_size"][size_lbl],
                    val_pool=nb["pool_val"],
                )
                X_te_noisy, _, fp_te = inject_noise_split(
                    p_ctx["X_test_tx"],
                    d0=d0,
                    condition=cond,
                    noise_seed=nb["noise_seeds"]["test"],
                    noise_pool=nb["pool_test"],
                )
                nfp_meta = {
                    "train": noisy.noise_fingerprint_train,
                    "val": noisy.noise_fingerprint_val,
                    "test": fp_te,
                }
                if nfp_meta != exp_fps_by_size[(ds, size_lbl, rep_seed)]:
                    raise ValueError(f"Runtime noise fingerprint mismatch on {(ds, size_lbl, rep_seed)}")
                nseed_csv = int(nb["noise_seeds"]["train"])
                y_tr_in, y_va_in, y_te_in = noisy.y_train, noisy.y_val, p_ctx["y_test"]

                if model_id == "rf_filter":
                    sel_res = select_rf_features(noisy.X_train, y_tr_in, d0, cfg["selection"]["rf_final"], int(s_seed))
                    new_rf_fits += 1
                    idx = list(sel_res.selected_indices)
                    sel_time = float(sel_res.selector_time)
                    diag = compute_selection_diagnostics(idx, d0=d0, dn=dn)
                    sel_payload = {
                        "study": "extended",
                        "study_block": "e3",
                        "phase": "final",
                        "run_id": run_id,
                        "dataset": ds,
                        "size": size_lbl,
                        "subset_id": subset_id,
                        "n_train": n_train_exp,
                        "condition": cond,
                        "selector": model_id,
                        "selector_seed": int(s_seed),
                        "d0": d0,
                        "dn": dn,
                        "k": d0,
                        "selected_indices": idx,
                        "selected_feature_names": [noisy.feature_names[i] for i in idx],
                        "selector_time": sel_time,
                        "rf_ranking_indices": list(sel_res.rf_ranking_indices or []),
                        "rf_importances": list(sel_res.rf_importances or []),
                        "diagnostics": diag,
                    }
                    sel_file = resolve_safe_extension_path(
                        f"{cfg['paths']['selected_features_dir']}/final/{run_id}.json",
                        output_root,
                        repo_root=root,
                    )
                    write_selected_features_atomic(sel_file, sel_payload)
                    sel_rel_str = to_repo_relative_posix(sel_file, repo_root=root)
                    X_tr_in = apply_selected_features(noisy.X_train, idx)
                    X_va_in = apply_selected_features(noisy.X_val, idx)
                    X_te_in = apply_selected_features(X_te_noisy, idx)
                elif model_id == "random_selection":
                    sel_res = select_random_features(n_features=d0 + dn, k=d0, seed=int(s_seed))
                    idx = list(sel_res.selected_indices)
                    sel_time = float(sel_res.selector_time)
                    diag = compute_selection_diagnostics(idx, d0=d0, dn=dn)
                    sel_payload = {
                        "study": "extended",
                        "study_block": "e3",
                        "phase": "final",
                        "run_id": run_id,
                        "dataset": ds,
                        "size": size_lbl,
                        "subset_id": subset_id,
                        "n_train": n_train_exp,
                        "condition": cond,
                        "selector": model_id,
                        "selector_seed": int(s_seed),
                        "d0": d0,
                        "dn": dn,
                        "k": d0,
                        "selected_indices": idx,
                        "selected_feature_names": [noisy.feature_names[i] for i in idx],
                        "selector_time": sel_time,
                        "diagnostics": diag,
                    }
                    sel_file = resolve_safe_extension_path(
                        f"{cfg['paths']['selected_features_dir']}/final/{run_id}.json",
                        output_root,
                        repo_root=root,
                    )
                    write_selected_features_atomic(sel_file, sel_payload)
                    sel_rel_str = to_repo_relative_posix(sel_file, repo_root=root)
                    X_tr_in = apply_selected_features(noisy.X_train, idx)
                    X_va_in = apply_selected_features(noisy.X_val, idx)
                    X_te_in = apply_selected_features(X_te_noisy, idx)
                else:
                    sel_time = 0.0
                    diag = compute_selection_diagnostics(list(range(d0 + dn)), d0=d0, dn=dn)
                    X_tr_in, X_va_in, X_te_in = noisy.X_train, noisy.X_val, X_te_noisy

            if fam == "xgboost":
                fit = train_xgboost(
                    X_tr_in,
                    y_tr_in,
                    X_va_in,
                    y_va_in,
                    xgb_cfg=sel_arch,
                    model_seed=m_seed,
                    device=device,
                    threshold=threshold,
                    labels=eval_labels,
                    zero_division=zero_div,
                )
                steps_per_ep = None
                tot_updates = None
                best_updates = None
            else:
                fit = train_mlp(
                    X_tr_in,
                    y_tr_in,
                    X_va_in,
                    y_va_in,
                    mlp_arch_cfg=sel_arch,
                    mlp_train_cfg=mlp_tcfg,
                    model_seed=m_seed,
                    device=device,
                    cpu_threads=cpu_threads,
                    labels=eval_labels,
                    zero_division=zero_div,
                    model_id=model_id,
                )
                steps_per_ep = int(math.ceil(n_train_exp / batch_size))
                tot_updates = int(fit.epochs_run) * steps_per_ep if fit.epochs_run is not None else None
                best_updates = int(fit.best_epoch) * steps_per_ep if fit.best_epoch is not None else None

            te_m = evaluate_model(
                fit.model,
                X_te_in,
                y_te_in,
                model_family=fam,
                device=device,
                threshold=threshold,
                labels=eval_labels,
                zero_division=zero_div,
            )
            t_cell_wall = time.perf_counter() - t_cell0
            rss_after_b, os_peak_after_b, ram_method_after = _query_process_memory_bytes()
            mib = 1024.0 * 1024.0
            runtime_telemetry = {
                "cell_wall_clock_seconds": round(float(t_cell_wall), 6),
                "process_rss_before_mb": round(rss_before_b / mib, 3) if rss_before_b is not None else None,
                "process_rss_after_mb": round(rss_after_b / mib, 3) if rss_after_b is not None else None,
                "os_cumulative_peak_ram_mb": round(os_peak_after_b / mib, 3) if os_peak_after_b is not None else None,
                "ram_measurement_method": ram_method_after or ram_method,
            }

            csv_row = {
                "run_id": run_id,
                "experiment": "E3",
                "dataset": ds,
                "openml_id": int(cfg["datasets"][ds]["openml_id"]),
                "model": model_id,
                "condition": cond,
                "noise_ratio": float(cfg["noise"]["levels"][cond]),
                "n_original_features": d0,
                "n_noise_features": dn,
                "n_selected_features": k_eff,
                "n_train": n_train_exp,
                "repeat_seed": rep_seed,
                "split_seed": int(cfg["split"]["split_seed"]),
                "subsample_seed": int(cfg["split"]["subsample_seed"]),
                "noise_seed": nseed_csv,
                "model_seed": m_seed,
                "selector_seed": int(s_seed) if s_seed is not None else "NA",
                "split_id": split_id_exp,
                "val_accuracy": float(fit.val_accuracy),
                "val_macro_f1": float(fit.val_macro_f1),
                "test_accuracy": float(te_m["accuracy"]),
                "test_macro_f1": float(te_m["macro_f1"]),
                "test_roc_auc": float(te_m["roc_auc"]) if te_m["roc_auc"] is not None else "NA",
                "selector_time": float(sel_time),
                "train_time": float(fit.train_time),
                "total_fit_time": float(sel_time + fit.train_time),
                "epochs_run": int(fit.epochs_run) if fit.epochs_run is not None else "NA",
                "best_epoch": int(fit.best_epoch) if fit.best_epoch is not None else "NA",
                "n_params": int(fit.n_params) if fit.n_params is not None else "NA",
                "selected_original_count": int(diag["selected_original_count"]),
                "selected_noise_count": int(diag["selected_noise_count"]),
                "config_id": str(manifest["config_id"]),
                "git_commit": str(manifest["git_commit"]),
                "environment_id": env_meta["environment_id"],
                "device": device,
                "status": "success",
                "notes": f"final;study=extended;block=e3;size={size_lbl};subset_id={subset_id};cell={cell_key}",
            }
            meta = {
                "study": "extended",
                "study_block": "e3",
                "phase": "final",
                "status": "success",
                "size_label": size_lbl,
                "subset_id": subset_id,
                "n_train": n_train_exp,
                "parent_split_id": split_id_exp,
                "dataset_snapshot_id": ds_snap_exp,
                "raw_snapshot_id": raw_snap_exp,
                "scientific_cell_key": cell_key,
                "execution_key": exec_key,
                "attempt_id": attempt_id,
                "input_dim": k_eff,
                "n_params": int(fit.n_params) if fit.n_params is not None else None,
                "batch_size": batch_size if fam == "mlp" else None,
                "drop_last": False if fam == "mlp" else None,
                "steps_per_epoch": steps_per_ep,
                "total_optimizer_updates": tot_updates,
                "best_epoch_optimizer_updates": best_updates,
                "boosting_diagnostics": (
                    {"n_estimators": int(sel_arch["n_estimators"]), "max_depth": int(sel_arch["max_depth"]), "learning_rate": float(sel_arch["learning_rate"])}
                    if fam == "xgboost"
                    else None
                ),
                "candidate_id": cand_id,
                "effective_model_config_hash": eff_hash,
                "actual_noise_ratio": compute_actual_noise_ratio(d0, dn),
                "seed_stream_manifest": {
                    "noise": {k: int(v) for k, v in nb["noise_seeds"].items() if k in ("train", "val", "test")},
                    "train_extra_noise_seed": int(nb["noise_seeds"]["train_extra"]),
                    "model_seed": int(m_seed),
                    "selector_seed": int(s_seed) if s_seed is not None else None,
                },
                "noise_fingerprint": nfp_meta,
                "val_roc_auc": fit.val_roc_auc,
                "val_loss": float(fit.val_loss),
                "diagnostics": diag,
                "selected_features_path": sel_rel_str,
                "runtime_telemetry": runtime_telemetry,
                "cpu_threads": cpu_threads,
                "freeze_manifest_config_id": manifest["config_id"],
                "freeze_manifest_config_sha256": manifest["config_sha256"],
                "freeze_manifest_git_commit": manifest["git_commit"],
            }
            write_run_record_atomic(csv_p, meta_p, csv_row, meta, phase="final")
            successful_new += 1
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
            failed_row = {col: "" for col in CANONICAL_CSV_COLUMNS}
            failed_row.update({
                "run_id": run_id,
                "experiment": "E3",
                "dataset": ds,
                "openml_id": int(cfg["datasets"][ds]["openml_id"]),
                "model": model_id,
                "condition": cond,
                "n_train": n_train_exp,
                "repeat_seed": rep_seed,
                "config_id": str(manifest["config_id"]),
                "git_commit": str(manifest["git_commit"]),
                "environment_id": env_meta["environment_id"],
                "device": device,
                "status": "failed",
                "notes": f"failed;size={size_lbl};subset_id={subset_id}",
            })
            failed_meta = {
                "study": "extended",
                "study_block": "e3",
                "phase": "final",
                "status": "failed",
                "size_label": size_lbl,
                "subset_id": subset_id,
                "scientific_cell_key": cell_key,
                "execution_key": exec_key,
                "attempt_id": attempt_id,
                "error": str(exc),
            }
            write_failed_run_atomic(csv_p, meta_p, err_p, failed_row, failed_meta, err_msg, phase="final")
            failed_details.append({"cell": f"{ds}/{size_lbl}/{cond}/{model_id}/seed{rep_seed}", "error": str(exc)})

    wall_s = time.perf_counter() - t_batch0
    req_sizes = [sz for sz in scope["new_sizes"] if any(c[1] == sz for c in cells)]
    batch_complete = (len(failed_details) == 0) and (successful_new + resumed_cnt == len(cells))
    batch_log = {
        "study": "extended",
        "study_block": "e3",
        "config_id": manifest["config_id"],
        "git_commit": manifest["git_commit"],
        "environment_id": env_meta["environment_id"],
        "frozen_scientific_scope": scope,
        "authorized_execution_batch": {
            "batch_id": batch_id or f"E3_{'_'.join(req_ds)}_{'_'.join(req_sizes)}_{','.join(map(str, req_seeds))}",
            "batch_auth_ref": batch_auth_ref or "unspecified",
            "requested_datasets": req_ds,
            "requested_sizes": req_sizes,
            "requested_seeds": req_seeds,
            "run_all": bool(run_all),
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "authorization_contract_note": "Operational authorization contract: freeze manifest fixes E3 scope while batch parameters restrict executed subset.",
        },
        "expected_cells": len(cells),
        "successful_new_runs": successful_new,
        "valid_resumed_runs": resumed_cnt,
        "failed_or_incomplete_cells": len(failed_details),
        "failed_cell_details": failed_details,
        "batch_complete": batch_complete,
        "new_rf_fits": new_rf_fits,
        "wall_clock_seconds": float(wall_s),
    }
    log_path = logs_dir / "execution_batch_log.jsonl"
    with log_path.open("a", encoding="utf-8") as lf:
        lf.write(json.dumps(batch_log, separators=(",", ":")) + "\n")
    return {"batch_complete": batch_complete, "summary": batch_log}


# ---------------------------------------------------------------------------
# 8. Strict Block E3 Historical Analyzer & Figures
# ---------------------------------------------------------------------------


def _plot_e3_figures(
    summary_rows: list[dict[str, Any]],
    paired_rows: list[dict[str, Any]],
    diag_rows: list[dict[str, Any]],
    figures_dir: Path,
) -> list[str]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    colors = {
        "xgboost": "#1f77b4",
        "mlp": "#ff7f0e",
        "rf_filter": "#2ca02c",
        "random_selection": "#d62728",
    }
    datasets = sorted({r["dataset"] for r in summary_rows})

    # Fig 1: Accuracy vs Training Size (N0 vs N100)
    fig, axes = plt.subplots(len(datasets), 2, figsize=(11, 4.2 * max(1, len(datasets))), squeeze=False)
    for row_i, ds in enumerate(datasets):
        for col_i, cond in enumerate(("N0", "N100")):
            ax = axes[row_i][col_i]
            for mod in ("xgboost", "mlp", "rf_filter", "random_selection"):
                sub = [r for r in summary_rows if r["dataset"] == ds and r["condition"] == cond and r["model"] == mod]
                sub.sort(key=lambda r: int(r["n_train"]))
                if not sub:
                    continue
                xs = [int(r["n_train"]) for r in sub]
                ys = [float(r["test_accuracy_mean"]) for r in sub]
                es = [float(r["test_accuracy_sd"]) if r["test_accuracy_sd"] is not None else 0.0 for r in sub]
                ls = "--" if (cond == "N0" and mod in ("rf_filter", "random_selection")) else "-"
                ax.errorbar(xs, ys, yerr=es, marker="o", linestyle=ls, color=colors[mod], label=f"{mod} (n={sub[0]['n_valid']}, SD)", capsize=3)
            ax.set_xscale("log")
            ax.set_title(f"{ds} — {cond} (sample SD)")
            ax.set_xlabel("Training sample size n_train (log scale)")
            ax.set_ylabel("Test Accuracy")
            ax.grid(True, alpha=0.3)
            if row_i == 0 and col_i == 0:
                ax.legend(fontsize=7)
    fig.tight_layout()
    f1 = figures_dir / "fig1_extE3_accuracy_vs_size.png"
    fig.savefig(f1, dpi=150)
    plt.close(fig)
    saved.append(f1.name)

    # Fig 2: Paired Degradation & RF / Ranking Deltas vs Size
    fig, axes = plt.subplots(1, max(1, len(datasets)), figsize=(5.5 * max(1, len(datasets)), 4.2), squeeze=False)
    for idx_ds, ds in enumerate(datasets):
        ax = axes[0][idx_ds]
        sub = [r for r in paired_rows if r["dataset"] == ds]
        sub.sort(key=lambda r: int(r["n_train"]))
        for key_m, key_s, lbl, col in (
            ("delta_rf_pp_mean", "delta_rf_pp_sd", "Delta_RF (pp)", "#2ca02c"),
            ("delta_ranking_pp_mean", "delta_ranking_pp_sd", "Delta_Ranking (pp)", "#1f77b4"),
            ("degradation_mlp_pp_mean", "degradation_mlp_pp_sd", "MLP N0-N100 (pp)", "#ff7f0e"),
        ):
            valid_sub = [r for r in sub if r.get(key_m) is not None]
            if not valid_sub:
                continue
            xs = [int(r["n_train"]) for r in valid_sub]
            ys = [float(r[key_m]) for r in valid_sub]
            es = [float(r[key_s]) if r[key_s] is not None else 0.0 for r in valid_sub]
            ax.errorbar(xs, ys, yerr=es, marker="s", color=col, label=lbl, capsize=3)
        ax.axhline(0.0, color="black", linestyle=":", linewidth=1)
        ax.set_xscale("log")
        ax.set_title(f"{ds}: Paired Deltas (n=3, SD)")
        ax.set_xlabel("n_train (log scale)")
        ax.set_ylabel("Percentage Points (pp)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    f2 = figures_dir / "fig2_extE3_degradation_and_deltas_vs_size.png"
    fig.savefig(f2, dpi=150)
    plt.close(fig)
    saved.append(f2.name)

    # Fig 3: Compute (Train Time + RF Time) & Optimizer Updates vs Size (N100)
    fig, axes = plt.subplots(1, max(1, len(datasets)), figsize=(5.5 * max(1, len(datasets)), 4.2), squeeze=False)
    for idx_ds, ds in enumerate(datasets):
        ax = axes[0][idx_ds]
        for mod in ("xgboost", "mlp", "rf_filter", "random_selection"):
            sub = [r for r in diag_rows if r["dataset"] == ds and r["condition"] == "N100" and r["model"] == mod and r.get("total_fit_time_mean") is not None]
            sub.sort(key=lambda r: int(r["n_train"]))
            if not sub:
                continue
            xs = [int(r["n_train"]) for r in sub]
            ys = [float(r["total_fit_time_mean"]) for r in sub]
            ax.plot(xs, ys, marker="o", color=colors[mod], label=f"{mod} fit time (s)")
        ax.set_xscale("log")
        ax.set_title(f"{ds} N100 Compute vs n_train")
        ax.set_xlabel("n_train (log scale)")
        ax.set_ylabel("Mean Total Fit Time (s)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    f3 = figures_dir / "fig3_extE3_compute_and_updates_vs_size.png"
    fig.savefig(f3, dpi=150)
    plt.close(fig)
    saved.append(f3.name)

    return saved


def _spearman_rank_corr(vec_a: Sequence[float], vec_b: Sequence[float]) -> float | None:
    if len(vec_a) != len(vec_b) or len(vec_a) < 2:
        return None
    ra = pd.Series(vec_a, dtype=np.float64).rank(method="average").to_numpy(dtype=np.float64)
    rb = pd.Series(vec_b, dtype=np.float64).rank(method="average").to_numpy(dtype=np.float64)
    da = ra - float(ra.mean())
    db = rb - float(rb.mean())
    denom = math.sqrt(float((da * da).sum()) * float((db * db).sum()))
    if denom <= 0.0:
        return None
    return float((da * db).sum() / denom)


def analyze_block_e3_results(
    freeze_manifest_path: Path,
    *,
    cfg: dict[str, Any] | None = None,
    raw_dir: str | None = None,
    out_dir: str | None = None,
    figures_dir: str | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Perform strict fail-closed Block E3 audit offline from archived manifests and export summary, cross-size, stability, and figure artifacts."""
    root = (repo_root or Path.cwd()).resolve()
    e3_cfg = cfg if cfg is not None else load_extension_config(root / "configs/extension_e3.yaml", repo_root=root)
    output_root = _assert_block_e3(e3_cfg)

    deps = collect_block_e3_dependency_fingerprints(
        e3_cfg,
        repo_root=root,
        allow_write_manifests=False,
        verify_actual_dataset_snapshots=False,
    )
    scope = build_block_e3_freeze_scope(e3_cfg, subset_counts_by_dataset=deps["subset_counts"])
    env_meta = collect_environment_metadata(device=str(e3_cfg["execution"]["default_device"]), cpu_threads=int(e3_cfg["execution"]["cpu_threads"]))
    manifest = validate_extension_freeze_manifest(
        freeze_manifest_path,
        cfg=e3_cfg,
        requested_block="e3",
        requested_scope=scope,
        env_meta=env_meta,
        mode="historical",
        expected_dependency_fingerprints=deps,
        repo_root=root,
    )

    audit = audit_e3_core_10k_sources(
        e3_cfg,
        repo_root=root,
        include_test_noise_check=True,
        allow_write_manifests=False,
        verify_actual_dataset_snapshots=False,
    )
    if audit["status"] != "PASS":
        raise ValueError(f"E3 analysis aborted: Core 10k / noise bridge verification failed: {audit.get('issues')}")

    raw_rel = raw_dir or str(e3_cfg["paths"]["raw_dir"])
    safe_raw_dir = resolve_safe_extension_path(raw_rel, output_root, repo_root=root)
    summary_rel = out_dir or str(e3_cfg["paths"]["summary_dir"])
    safe_summary_dir = resolve_safe_extension_path(summary_rel, output_root, repo_root=root)
    if figures_dir is not None:
        safe_figures_dir = resolve_safe_extension_path(figures_dir, output_root, repo_root=root)
    elif out_dir is not None:
        safe_figures_dir = resolve_safe_extension_path(f"{summary_rel.rstrip('/\\\\')}/figures", output_root, repo_root=root)
    else:
        safe_figures_dir = resolve_safe_extension_path(str(e3_cfg["paths"]["figures_dir"]), output_root, repo_root=root)
    safe_summary_dir.mkdir(parents=True, exist_ok=True)
    safe_figures_dir.mkdir(parents=True, exist_ok=True)

    datasets = list(scope["datasets"])
    new_sizes = list(scope["new_sizes"])
    seeds = [int(s) for s in scope["repeat_seeds"]]
    cell_specs = [("N0", "xgboost"), ("N0", "mlp"), ("N100", "xgboost"), ("N100", "mlp"), ("N100", "rf_filter"), ("N100", "random_selection")]
    expected_new_list = [(ds, sz, c, m, s) for ds in datasets for sz in new_sizes for s in seeds for (c, m) in cell_specs]
    expected_new_set = set(expected_new_list)
    exp_fps_by_size = _build_expected_fps_from_audit_and_manifest(e3_cfg, manifest, repo_root=root)
    for ds in datasets:
        for rep_seed in seeds:
            core_n100_fp = audit["unique_10k_records"][f"{ds}_N100_mlp_seed{rep_seed}"]["source_noise_fingerprint"]
            if exp_fps_by_size[(ds, "10k", rep_seed)] != core_n100_fp:
                raise ValueError(f"Offline noise fingerprint mismatch vs Core sidecar for {ds}/seed{rep_seed}.")

    issues: list[dict[str, str]] = []
    valid_by_cell: dict[tuple[str, str, str, str, int], list[dict[str, Any]]] = defaultdict(list)
    failed_cells: set[tuple[str, str, str, str, int]] = set()
    failed_excluded = 0

    for csv_p in sorted(safe_raw_dir.glob("*.csv")) if safe_raw_dir.exists() else []:
        val, err_type, err_detail, failed_ct = _validate_e3_final_record(
            csv_p,
            e3_cfg,
            manifest,
            output_root=output_root,
            expected_new_set=expected_new_set,
            expected_n100_fps_by_size=exp_fps_by_size,
            repo_root=root,
        )
        if err_type is not None:
            issues.append({"issue_type": err_type, "file": csv_p.name, "detail": err_detail or ""})
            if err_type == "failed_or_incomplete_excluded":
                failed_excluded += 1
                if failed_ct is not None:
                    failed_cells.add(failed_ct)
            continue
        assert val is not None
        valid_by_cell[val["cell_tuple"]].append(val)

    unique_new_records: list[dict[str, Any]] = []
    n_missing_new = 0
    conflicting_excluded = 0
    for cell_t in expected_new_list:
        cands = valid_by_cell.get(cell_t, [])
        if not cands:
            n_missing_new += 1
            issues.append({"issue_type": "missing_unique_cell", "file": f"{cell_t}", "detail": "No valid E3 final record"})
            continue
        if len(cands) > 1:
            key_pairs = {(c["source_execution_key"], c["source_scientific_cell_key"]) for c in cands}
            if len(key_pairs) > 1 or any(abs(c["test_accuracy"] - cands[0]["test_accuracy"]) > 1e-12 for c in cands):
                conflicting_excluded += len(cands)
                issues.append({"issue_type": "conflicting_duplicate_attempts", "file": cands[-1]["run_id"], "detail": f"Conflicting records for {cell_t}"})
                continue
        cands.sort(key=lambda r: r["run_id"])
        unique_new_records.append(cands[-1])

    # Build 24 new N0 identity aliases
    new_by_key = {r["cell_tuple"]: r for r in unique_new_records}
    new_alias_rows: list[dict[str, Any]] = []
    for ds in datasets:
        for sz in new_sizes:
            for s in seeds:
                base_mlp = new_by_key.get((ds, sz, "N0", "mlp", s))
                if base_mlp is None:
                    continue
                for alias_m in ("rf_filter", "random_selection"):
                    new_alias_rows.append({
                        **base_mlp,
                        "model": alias_m,
                        "is_alias": True,
                        "alias_of_model": "mlp",
                        "selector_time": 0.0,
                        "train_time": 0.0,
                        "total_fit_time": 0.0,
                        "run_id": f"alias_{base_mlp['run_id']}__{alias_m}",
                    })

    # Convert 36 unique + 12 alias Core 10k records into unified logical schema (zero fake raw CSVs, zero new runtime)
    batch_size = int(e3_cfg["models"]["mlp_training"]["batch_size"])
    hist_unique_rows: list[dict[str, Any]] = []
    hist_alias_rows: list[dict[str, Any]] = []
    for rec in list(audit["unique_10k_records"].values()) + list(audit["alias_10k_records"].values()):
        is_al = bool(rec["is_alias"])
        fam = _model_family(rec["source_model"])
        steps_ep = int(math.ceil(int(rec["n_train"]) / batch_size)) if fam == "mlp" else None
        ep_r = rec["epochs_run"]
        b_ep = rec["best_epoch"]
        row_u = {
            "run_id": rec["source_run_id"] if not is_al else f"src_alias_{rec['alias_of_source_run_id']}__{rec['source_model']}",
            "is_source_reference": True,
            "is_alias": is_al,
            "source_study": "core",
            "source_run_id": rec["source_run_id"],
            "source_config_id": rec["source_config_id"],
            "source_commit": rec["source_commit"],
            "source_scientific_cell_key": rec["source_scientific_cell_key"],
            "source_execution_key": rec["source_execution_key"],
            "source_artifact_sha256": rec["source_csv_sha256"],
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
        (hist_alias_rows if is_al else hist_unique_rows).append(row_u)

    logical_rows = unique_new_records + new_alias_rows + hist_unique_rows + hist_alias_rows

    # Timing strictly separates NEW E3 compute from HISTORICAL Core 10k compute, NEVER summing alias rows
    actual_new_sel_s = sum(float(r["selector_time"]) for r in unique_new_records)
    actual_new_trn_s = sum(float(r["train_time"]) for r in unique_new_records)
    hist_src_sel_s = sum(float(r["selector_time"]) for r in hist_unique_rows)
    hist_src_trn_s = sum(float(r["train_time"]) for r in hist_unique_rows)

    # Aggregated tables
    all_sizes = list(scope["sizes"])
    summary_rows: list[dict[str, Any]] = []
    for ds in datasets:
        for sz in all_sizes:
            n_tr = int(deps["subset_counts"][ds][sz])
            for cond in scope["conditions"]:
                for mod in scope["models"]:
                    grp = [r for r in logical_rows if r["dataset"] == ds and r["size"] == sz and r["condition"] == cond and r["model"] == mod]
                    if not grp:
                        continue
                    acc_a = aggregate_mean_sd([r["test_accuracy"] for r in grp])
                    f1_a = aggregate_mean_sd([r["test_macro_f1"] for r in grp])
                    auc_a = aggregate_mean_sd([r["test_roc_auc"] for r in grp if r["test_roc_auc"] is not None])
                    summary_rows.append({
                        "dataset": ds,
                        "size": sz,
                        "n_train": n_tr,
                        "condition": cond,
                        "model": mod,
                        "is_source_reference": sz == "10k",
                        "is_alias": cond == "N0" and mod in ("rf_filter", "random_selection"),
                        "n_valid": acc_a["n"],
                        "n_expected": len(seeds),
                        "input_dim": grp[0]["input_dim"],
                        "n_params": grp[0]["n_params"],
                        "test_accuracy_mean": acc_a["mean"],
                        "test_accuracy_sd": acc_a["sd"],
                        "test_macro_f1_mean": f1_a["mean"],
                        "test_macro_f1_sd": f1_a["sd"],
                        "test_roc_auc_mean": auc_a["mean"],
                        "test_roc_auc_sd": auc_a["sd"],
                    })

    by_key = {(r["dataset"], r["size"], r["condition"], r["model"], int(r["repeat_seed"])): r for r in logical_rows}
    paired_rows: list[dict[str, Any]] = []
    for ds in datasets:
        for sz in all_sizes:
            n_tr = int(deps["subset_counts"][ds][sz])
            d_mlp, r_mlp, d_xgb, r_xgb, d_rf, d_rk = [], [], [], [], [], []
            for s in seeds:
                m_n0 = by_key.get((ds, sz, "N0", "mlp", s))
                m_n1 = by_key.get((ds, sz, "N100", "mlp", s))
                x_n0 = by_key.get((ds, sz, "N0", "xgboost", s))
                x_n1 = by_key.get((ds, sz, "N100", "xgboost", s))
                rf_n1 = by_key.get((ds, sz, "N100", "rf_filter", s))
                rn_n1 = by_key.get((ds, sz, "N100", "random_selection", s))
                if m_n0 and m_n1:
                    d_m = 100.0 * (float(m_n0["test_accuracy"]) - float(m_n1["test_accuracy"]))
                    d_mlp.append(d_m)
                    if float(m_n0["test_accuracy"]) > 0.0:
                        r_mlp.append(100.0 * (float(m_n0["test_accuracy"]) - float(m_n1["test_accuracy"])) / float(m_n0["test_accuracy"]))
                if x_n0 and x_n1:
                    d_x = 100.0 * (float(x_n0["test_accuracy"]) - float(x_n1["test_accuracy"]))
                    d_xgb.append(d_x)
                    if float(x_n0["test_accuracy"]) > 0.0:
                        r_xgb.append(100.0 * (float(x_n0["test_accuracy"]) - float(x_n1["test_accuracy"])) / float(x_n0["test_accuracy"]))
                if rf_n1 and m_n1:
                    d_rf.append(100.0 * (float(rf_n1["test_accuracy"]) - float(m_n1["test_accuracy"])))
                if rf_n1 and rn_n1:
                    d_rk.append(100.0 * (float(rf_n1["test_accuracy"]) - float(rn_n1["test_accuracy"])))
            dm_a, rm_a = aggregate_mean_sd(d_mlp), aggregate_mean_sd(r_mlp)
            dx_a, rx_a = aggregate_mean_sd(d_xgb), aggregate_mean_sd(r_xgb)
            drf_a, drk_a = aggregate_mean_sd(d_rf), aggregate_mean_sd(d_rk)
            paired_rows.append({
                "dataset": ds,
                "size": sz,
                "n_train": n_tr,
                "n_matched": drf_a["n"],
                "degradation_mlp_pp_mean": dm_a["mean"],
                "degradation_mlp_pp_sd": dm_a["sd"],
                "rel_degradation_mlp_pct_mean": rm_a["mean"],
                "degradation_xgb_pp_mean": dx_a["mean"],
                "degradation_xgb_pp_sd": dx_a["sd"],
                "rel_degradation_xgb_pct_mean": rx_a["mean"],
                "delta_rf_pp_mean": drf_a["mean"],
                "delta_rf_pp_sd": drf_a["sd"],
                "delta_ranking_pp_mean": drk_a["mean"],
                "delta_ranking_pp_sd": drk_a["sd"],
            })

    diag_rows: list[dict[str, Any]] = []
    for ds in datasets:
        for sz in all_sizes:
            n_tr = int(deps["subset_counts"][ds][sz])
            for cond in scope["conditions"]:
                for mod in scope["models"]:
                    grp = [r for r in logical_rows if r["dataset"] == ds and r["size"] == sz and r["condition"] == cond and r["model"] == mod]
                    if not grp:
                        continue
                    ret_a = aggregate_mean_sd([r["original_retention"] for r in grp])
                    rej_a = aggregate_mean_sd([r["noise_rejection"] for r in grp if r["noise_rejection"] is not None])
                    ep_a = aggregate_mean_sd([r["epochs_run"] for r in grp if r["epochs_run"] is not None])
                    bep_a = aggregate_mean_sd([r["best_epoch"] for r in grp if r["best_epoch"] is not None])
                    upd_a = aggregate_mean_sd([r["total_optimizer_updates"] for r in grp if r["total_optimizer_updates"] is not None])
                    st_a = aggregate_mean_sd([r["selector_time"] for r in grp])
                    tt_a = aggregate_mean_sd([r["train_time"] for r in grp])
                    ft_a = aggregate_mean_sd([r["total_fit_time"] for r in grp])
                    diag_rows.append({
                        "dataset": ds,
                        "size": sz,
                        "n_train": n_tr,
                        "condition": cond,
                        "model": mod,
                        "source_study": grp[0]["source_study"],
                        "is_alias": grp[0]["is_alias"],
                        "n_records": len(grp),
                        "retention_mean": ret_a["mean"],
                        "retention_sd": ret_a["sd"],
                        "rejection_mean": rej_a["mean"],
                        "rejection_sd": rej_a["sd"],
                        "epochs_run_mean": ep_a["mean"],
                        "best_epoch_mean": bep_a["mean"],
                        "steps_per_epoch": grp[0]["steps_per_epoch"],
                        "total_optimizer_updates_mean": upd_a["mean"],
                        "selector_time_mean": st_a["mean"],
                        "train_time_mean": tt_a["mean"],
                        "total_fit_time_mean": ft_a["mean"],
                    })

    # Cross-size paired changes per matched seed (5k->10k, 10k->full, 5k->full) (E3-F3)
    size_pairs = [("5k", "10k"), ("10k", "full"), ("5k", "full")]
    cross_size_rows: list[dict[str, Any]] = []
    for ds in datasets:
        for sz_a, sz_b in size_pairs:
            n_a = int(deps["subset_counts"][ds][sz_a])
            n_b = int(deps["subset_counts"][ds][sz_b])
            for cond in scope["conditions"]:
                for mod in scope["models"]:
                    is_al = cond == "N0" and mod in ("rf_filter", "random_selection")
                    acc_a_l, acc_b_l, d_acc_l, d_f1_l, d_auc_l = [], [], [], [], []
                    for s in seeds:
                        ra = by_key.get((ds, sz_a, cond, mod, s))
                        rb = by_key.get((ds, sz_b, cond, mod, s))
                        if ra is None or rb is None:
                            continue
                        acc_a_l.append(float(ra["test_accuracy"]))
                        acc_b_l.append(float(rb["test_accuracy"]))
                        d_acc_l.append(100.0 * (float(rb["test_accuracy"]) - float(ra["test_accuracy"])))
                        d_f1_l.append(100.0 * (float(rb["test_macro_f1"]) - float(ra["test_macro_f1"])))
                        if ra.get("test_roc_auc") is not None and rb.get("test_roc_auc") is not None:
                            d_auc_l.append(100.0 * (float(rb["test_roc_auc"]) - float(ra["test_roc_auc"])))
                    if not d_acc_l:
                        continue
                    aa_s, ab_s = aggregate_mean_sd(acc_a_l), aggregate_mean_sd(acc_b_l)
                    da_s, df_s, du_s = aggregate_mean_sd(d_acc_l), aggregate_mean_sd(d_f1_l), aggregate_mean_sd(d_auc_l)
                    cross_size_rows.append({
                        "dataset": ds,
                        "transition": f"{sz_a}_to_{sz_b}",
                        "size_from": sz_a,
                        "size_to": sz_b,
                        "n_train_from": n_a,
                        "n_train_to": n_b,
                        "condition": cond,
                        "model": mod,
                        "is_alias": is_al,
                        "n_matched": da_s["n"],
                        "test_accuracy_from_mean": aa_s["mean"],
                        "test_accuracy_to_mean": ab_s["mean"],
                        "delta_test_accuracy_pp_mean": da_s["mean"],
                        "delta_test_accuracy_pp_sd": da_s["sd"],
                        "delta_test_macro_f1_pp_mean": df_s["mean"],
                        "delta_test_macro_f1_pp_sd": df_s["sd"],
                        "delta_test_roc_auc_pp_mean": du_s["mean"],
                        "delta_test_roc_auc_pp_sd": du_s["sd"],
                    })

    # RF ranking & top-k selection stability across sample sizes per matched (dataset, seed) (E3-F3)
    rf_sel_cache: dict[tuple[str, str, int], dict[str, Any]] = {}
    for ds in datasets:
        for s in seeds:
            c_rec = audit["unique_10k_records"].get(f"{ds}_N100_rf_filter_seed{s}")
            if c_rec and c_rec.get("source_selected_features_path"):
                p10 = root / str(c_rec["source_selected_features_path"])
                if p10.exists():
                    rf_sel_cache[(ds, "10k", s)] = json.loads(p10.read_text(encoding="utf-8"))
            for sz in new_sizes:
                n_rec = new_by_key.get((ds, sz, "N100", "rf_filter", s))
                if n_rec and n_rec.get("selected_features_path"):
                    pn = resolve_safe_extension_path(str(n_rec["selected_features_path"]), output_root, repo_root=root)
                    if pn.exists():
                        rf_sel_cache[(ds, sz, s)] = json.loads(pn.read_text(encoding="utf-8"))

    rf_stability_rows: list[dict[str, Any]] = []
    for ds in datasets:
        d0_ds = int(deps["n_features"][ds])
        dn_ds = compute_dn(d0_ds, "N100")
        for sz_a, sz_b in size_pairs:
            pair_jacc, pair_ov, pair_rho = [], [], []
            pair_ret_a, pair_ret_b, pair_rej_a, pair_rej_b = [], [], [], []
            for s in seeds:
                pa = rf_sel_cache.get((ds, sz_a, s))
                pb = rf_sel_cache.get((ds, sz_b, s))
                if pa is None or pb is None:
                    continue
                sa = set(int(x) for x in pa["selected_indices"])
                sb = set(int(x) for x in pb["selected_indices"])
                inter = len(sa & sb)
                union = len(sa | sb)
                jacc = (inter / union) if union > 0 else 0.0
                ov_frac = (inter / d0_ds) if d0_ds > 0 else 0.0
                rho = _spearman_rank_corr(pa["rf_importances"], pb["rf_importances"])
                ret_a = float(pa["diagnostics"]["original_retention"])
                ret_b = float(pb["diagnostics"]["original_retention"])
                rej_a = float(pa["diagnostics"]["noise_rejection"])
                rej_b = float(pb["diagnostics"]["noise_rejection"])
                pair_jacc.append(jacc)
                pair_ov.append(ov_frac)
                if rho is not None:
                    pair_rho.append(rho)
                pair_ret_a.append(ret_a)
                pair_ret_b.append(ret_b)
                pair_rej_a.append(rej_a)
                pair_rej_b.append(rej_b)
                rf_stability_rows.append({
                    "row_type": "per_seed",
                    "dataset": ds,
                    "transition": f"{sz_a}_to_{sz_b}",
                    "size_from": sz_a,
                    "size_to": sz_b,
                    "repeat_seed": str(s),
                    "n_pairs": 1,
                    "d0": d0_ds,
                    "dn": dn_ds,
                    "topk_overlap_frac_mean": ov_frac,
                    "topk_overlap_frac_sd": None,
                    "jaccard_topk_mean": jacc,
                    "jaccard_topk_sd": None,
                    "spearman_rho_importances_mean": rho,
                    "spearman_rho_importances_sd": None,
                    "original_retention_from_mean": ret_a,
                    "original_retention_to_mean": ret_b,
                    "noise_rejection_from_mean": rej_a,
                    "noise_rejection_to_mean": rej_b,
                })
            if pair_jacc:
                ov_s, jac_s, rho_s = aggregate_mean_sd(pair_ov), aggregate_mean_sd(pair_jacc), aggregate_mean_sd(pair_rho)
                ra_s, rb_s = aggregate_mean_sd(pair_ret_a), aggregate_mean_sd(pair_ret_b)
                ja_s, jb_s = aggregate_mean_sd(pair_rej_a), aggregate_mean_sd(pair_rej_b)
                rf_stability_rows.append({
                    "row_type": "summary_mean_sd",
                    "dataset": ds,
                    "transition": f"{sz_a}_to_{sz_b}",
                    "size_from": sz_a,
                    "size_to": sz_b,
                    "repeat_seed": "ALL",
                    "n_pairs": jac_s["n"],
                    "d0": d0_ds,
                    "dn": dn_ds,
                    "topk_overlap_frac_mean": ov_s["mean"],
                    "topk_overlap_frac_sd": ov_s["sd"],
                    "jaccard_topk_mean": jac_s["mean"],
                    "jaccard_topk_sd": jac_s["sd"],
                    "spearman_rho_importances_mean": rho_s["mean"],
                    "spearman_rho_importances_sd": rho_s["sd"],
                    "original_retention_from_mean": ra_s["mean"],
                    "original_retention_to_mean": rb_s["mean"],
                    "noise_rejection_from_mean": ja_s["mean"],
                    "noise_rejection_to_mean": jb_s["mean"],
                })

    logical_cols = [
        "run_id", "is_source_reference", "is_alias", "source_study", "source_run_id", "source_config_id", "source_commit",
        "source_scientific_cell_key", "source_execution_key", "source_artifact_sha256", "dataset", "openml_id", "size",
        "subset_id", "n_train", "condition", "model", "alias_of_model", "repeat_seed", "split_id", "d0", "dn", "k",
        "input_dim", "n_params", "epochs_run", "best_epoch", "steps_per_epoch", "total_optimizer_updates",
        "best_epoch_optimizer_updates", "environment_id", "val_accuracy", "val_macro_f1", "test_accuracy",
        "test_macro_f1", "test_roc_auc", "selector_time", "train_time", "total_fit_time", "selected_original_count",
        "selected_noise_count", "original_retention", "noise_rejection", "expected_random_retention",
        "expected_random_rejection",
    ]
    write_csv_atomic(safe_summary_dir / "logical_e3_results.csv", logical_cols, logical_rows)
    if summary_rows:
        write_csv_atomic(safe_summary_dir / "summary_e3.csv", list(summary_rows[0].keys()), summary_rows)
    if paired_rows:
        write_csv_atomic(safe_summary_dir / "paired_degradation_and_deltas_e3.csv", list(paired_rows[0].keys()), paired_rows)
    if diag_rows:
        write_csv_atomic(safe_summary_dir / "diagnostics_and_runtime_e3.csv", list(diag_rows[0].keys()), diag_rows)
    if cross_size_rows:
        write_csv_atomic(safe_summary_dir / "cross_size_paired_changes_e3.csv", list(cross_size_rows[0].keys()), cross_size_rows)
    if rf_stability_rows:
        write_csv_atomic(safe_summary_dir / "rf_ranking_stability_e3.csv", list(rf_stability_rows[0].keys()), rf_stability_rows)
    write_csv_atomic(safe_summary_dir / "missing_and_conflicts_report.csv", ["issue_type", "file", "detail"], issues)

    if summary_rows and paired_rows and diag_rows:
        _plot_e3_figures(summary_rows, paired_rows, diag_rows, safe_figures_dir)

    blocking_issues = [it for it in issues if it["issue_type"] not in E3_NON_BLOCKING_ISSUE_TYPES]
    unresolved_failed = len(failed_cells - {r["cell_tuple"] for r in unique_new_records})
    is_complete = (
        len(unique_new_records) == 72
        and len(new_alias_rows) == 24
        and len(hist_unique_rows) == 36
        and len(hist_alias_rows) == 12
        and len(logical_rows) == 144
        and n_missing_new == 0
    )
    if blocking_issues or conflicting_excluded > 0 or unresolved_failed > 0:
        audit_status = "FAIL_CONFLICTS_OR_INVALID"
    elif is_complete:
        audit_status = "FULL_MATRIX_PASS"
    elif unique_new_records:
        audit_status = "PARTIAL_BATCH_VALID"
    else:
        audit_status = "EMPTY"

    summary_payload = {
        "study": "extended",
        "study_block": "e3",
        "config_id": manifest["config_id"],
        "provenance_verification_mode": "historical_archived_metadata",
        "actual_raw_snapshot_verified_during_analysis": False,
        "matrix_completeness": "COMPLETE" if is_complete else "PARTIAL",
        "audit_status": audit_status,
        "expected_new_records": 72,
        "n_new_unique_records": len(unique_new_records),
        "n_new_rf_selector_fits": sum(1 for r in unique_new_records if r["condition"] == "N100" and r["model"] == "rf_filter"),
        "n_new_selected_feature_jsons": sum(1 for r in unique_new_records if r["condition"] == "N100" and r["model"] in ("rf_filter", "random_selection")),
        "n_new_alias_rows": len(new_alias_rows),
        "n_source_core_unique_references": len(hist_unique_rows),
        "n_source_core_alias_references": len(hist_alias_rows),
        "n_logical_rows": len(logical_rows),
        "n_missing_new_cells": n_missing_new,
        "n_failed_records_excluded": failed_excluded,
        "n_unresolved_failed_cells": unresolved_failed,
        "n_conflicting_records_excluded": conflicting_excluded,
        "n_blocking_issues": len(blocking_issues),
        "n_issues": len(issues),
        "timing_summary": {
            "actual_new_e3_compute_seconds_excl_aliases": {
                "selector_seconds": actual_new_sel_s,
                "train_seconds": actual_new_trn_s,
                "total_seconds": actual_new_sel_s + actual_new_trn_s,
            },
            "historical_core_10k_compute_seconds_excl_aliases": {
                "selector_seconds": hist_src_sel_s,
                "train_seconds": hist_src_trn_s,
                "total_seconds": hist_src_sel_s + hist_src_trn_s,
            },
        },
        "summary_dir": str(safe_summary_dir),
        "figures_dir": str(safe_figures_dir),
    }
    write_json_atomic(safe_summary_dir / "audit_summary.json", summary_payload)
    return summary_payload
