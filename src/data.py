"""Dataset loading, preflight inspection (A5), fixed stratified splits (D5), and bundle isolation."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

from src.config import collect_environment_metadata

_NAN_SENTINEL = object()


@dataclass
class TrainingBundle:
    """Train/validation data bundle with zero holdout test attributes by construction."""

    dataset: str
    openml_id: int
    snapshot_sha256: str
    split_id: str
    feature_names: tuple[str, ...]
    d0: int
    X_train: np.ndarray
    y_train: np.ndarray
    row_ids_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    row_ids_val: np.ndarray
    n_train_full: int
    n_train_used: int
    target_mapping: dict[str, int]


@dataclass
class HoldoutBundle:
    """Isolated test holdout bundle accessed only during authorized final evaluation."""

    dataset: str
    openml_id: int
    snapshot_sha256: str
    split_id: str
    feature_names: tuple[str, ...]
    X_test: np.ndarray
    y_test: np.ndarray
    row_ids_test: np.ndarray


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON atomically via temp file + replace on the same filesystem."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    tmp_path.replace(path)


def fetch_openml_dataset(
    openml_id: int,
    cache_dir: Path,
) -> tuple[pd.DataFrame, pd.Series, dict[str, Any]]:
    """Fetch a dataset by OpenML ID using sklearn.datasets.fetch_openml (D2)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Use liac-arff first to avoid pandas 3 + sklearn ARFF parser TypeError on bool/int categories
    # (which also triggers cache deletion/redownload in sklearn); falls back to auto if needed.
    try:
        bunch = fetch_openml(
            data_id=int(openml_id),
            as_frame=True,
            parser="liac-arff",
            data_home=str(cache_dir),
        )
    except Exception:
        bunch = fetch_openml(
            data_id=int(openml_id),
            as_frame=True,
            parser="auto",
            data_home=str(cache_dir),
        )
    X_df = bunch.data
    if not isinstance(X_df, pd.DataFrame):
        X_df = pd.DataFrame(X_df)

    y_obj = bunch.target
    if isinstance(y_obj, pd.DataFrame):
        if y_obj.shape[1] != 1:
            raise ValueError(f"Expected single target column for OpenML ID {openml_id}, got shape {y_obj.shape}.")
        y_series = y_obj.iloc[:, 0]
    elif isinstance(y_obj, pd.Series):
        y_series = y_obj
    else:
        y_series = pd.Series(y_obj, name="target")

    details = dict(getattr(bunch, "details", {}) or {})
    meta = {
        "openml_id": int(openml_id),
        "openml_name": details.get("name"),
        "openml_version": details.get("version"),
        "openml_url": details.get("url"),
        "target_name": str(y_series.name) if y_series.name is not None else "target",
    }
    return X_df.reset_index(drop=True), y_series.reset_index(drop=True), meta


def compute_dataframe_snapshot_sha256(X_df: pd.DataFrame, y_series: pd.Series) -> str:
    """Compute deterministic SHA-256 fingerprint of feature names, dtypes, values, and target."""
    h = hashlib.sha256()
    header = {
        "columns": [str(c) for c in X_df.columns],
        "dtypes": [str(dt) for dt in X_df.dtypes],
        "target_name": str(y_series.name),
        "target_dtype": str(y_series.dtype),
        "shape": [int(X_df.shape[0]), int(X_df.shape[1])],
    }
    h.update(json.dumps(header, sort_keys=True).encode("utf-8"))
    for col in X_df.columns:
        arr = X_df[col].to_numpy()
        if arr.dtype.kind in ("i", "u", "f", "b"):
            h.update(np.ascontiguousarray(arr).tobytes())
        else:
            h.update("\x1f".join("<NA>" if pd.isna(v) else str(v) for v in arr).encode("utf-8"))
    y_arr = y_series.to_numpy()
    if y_arr.dtype.kind in ("i", "u", "f", "b"):
        h.update(np.ascontiguousarray(y_arr).tobytes())
    else:
        h.update("\x1f".join("<NA>" if pd.isna(v) else str(v) for v in y_arr).encode("utf-8"))
    return h.hexdigest()


def encode_binary_target(y_series: pd.Series) -> tuple[np.ndarray, dict[str, int]]:
    """Validate binary target and encode deterministically to {0, 1}."""
    if y_series.isna().any():
        n_null = int(y_series.isna().sum())
        raise ValueError(f"Target contains {n_null} missing value(s); cannot encode safely.")

    raw_values = y_series.tolist()
    str_values = [str(v) for v in raw_values]
    unique_raw = list(dict.fromkeys(raw_values))
    if len(unique_raw) != 2:
        raise ValueError(f"Expected binary target (2 classes), found {len(unique_raw)}: {unique_raw[:10]}")

    # Prefer natural 0/1 mapping if values represent {0, 1} numerically or as strings.
    parsed_nums: dict[str, float] = {}
    all_numeric_01 = True
    for v in unique_raw:
        try:
            num = float(v)
        except (TypeError, ValueError):
            all_numeric_01 = False
            break
        if num not in (0.0, 1.0):
            all_numeric_01 = False
            break
        parsed_nums[str(v)] = num

    if all_numeric_01 and set(parsed_nums.values()) == {0.0, 1.0}:
        mapping = {k: int(num) for k, num in parsed_nums.items()}
    else:
        sorted_labels = sorted({str(v) for v in unique_raw})
        mapping = {sorted_labels[0]: 0, sorted_labels[1]: 1}

    y_encoded = np.asarray([mapping[s] for s in str_values], dtype=np.int64)
    return y_encoded, mapping


def get_dataset_policy(dataset_name: str, cfg: dict[str, Any], policy_key: str) -> str:
    """Resolve dataset-specific policy (D6) with fallback to global split policy."""
    ds_map = {**cfg.get("datasets", {}), **cfg.get("fallbacks", {})}
    ds_cfg = ds_map.get(dataset_name, {})
    if policy_key in ds_cfg:
        return str(ds_cfg[policy_key])
    return str(cfg["split"].get(policy_key, "pending_preflight"))


def create_fixed_splits(
    y: np.ndarray,
    original_row_ids: np.ndarray | None = None,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    train_cap: int = 10000,
    split_seed: int = 42,
    subsample_seed: int = 43,
) -> dict[str, Any]:
    """Create fixed two-stage stratified 70/15/15 splits and stratified train cap subsample (D5)."""
    if abs((train_frac + val_frac + test_frac) - 1.0) > 1e-9:
        raise ValueError("Split fractions must sum to 1.0.")
    n_total = int(len(y))
    if original_row_ids is None:
        original_row_ids = np.arange(n_total, dtype=np.int64)
    else:
        original_row_ids = np.asarray(original_row_ids, dtype=np.int64)
        if len(original_row_ids) != n_total or len(np.unique(original_row_ids)) != n_total:
            raise ValueError("original_row_ids must be unique and match length of y.")

    positions = np.arange(n_total, dtype=np.int64)
    pos_train_full, pos_temp = train_test_split(
        positions,
        test_size=(val_frac + test_frac),
        stratify=y,
        random_state=int(split_seed),
    )
    rel_test_size = test_frac / (val_frac + test_frac)
    pos_val, pos_test = train_test_split(
        pos_temp,
        test_size=rel_test_size,
        stratify=y[pos_temp],
        random_state=int(split_seed),
    )

    if len(pos_train_full) > int(train_cap):
        pos_train_used, pos_train_discarded = train_test_split(
            pos_train_full,
            train_size=int(train_cap),
            stratify=y[pos_train_full],
            random_state=int(subsample_seed),
        )
    else:
        pos_train_used = pos_train_full.copy()
        pos_train_discarded = np.empty(0, dtype=np.int64)

    train_full_pos = np.sort(pos_train_full)
    train_used_pos = np.sort(pos_train_used)
    train_discarded_pos = np.sort(pos_train_discarded)
    val_pos = np.sort(pos_val)
    test_pos = np.sort(pos_test)

    # Explicit structural assertions (V1.2, V1.3).
    set_tf = set(train_full_pos.tolist())
    set_tu = set(train_used_pos.tolist())
    set_td = set(train_discarded_pos.tolist())
    set_val = set(val_pos.tolist())
    set_test = set(test_pos.tolist())
    assert set_tf.isdisjoint(set_val) and set_tf.isdisjoint(set_test) and set_val.isdisjoint(set_test)
    assert (set_tf | set_val | set_test) == set(positions.tolist())
    assert set_tu.issubset(set_tf) and set_td == (set_tf - set_tu)
    assert set_td.isdisjoint(set_val) and set_td.isdisjoint(set_test)
    assert len(train_used_pos) <= int(train_cap)

    train_full_orig = original_row_ids[train_full_pos]
    train_used_orig = original_row_ids[train_used_pos]
    train_discarded_orig = original_row_ids[train_discarded_pos]
    val_orig = original_row_ids[val_pos]
    test_orig = original_row_ids[test_pos]

    split_core = {
        "split_seed": int(split_seed),
        "subsample_seed": int(subsample_seed),
        "train_cap": int(train_cap),
        "train_frac": float(train_frac),
        "val_frac": float(val_frac),
        "test_frac": float(test_frac),
        "train_full_indices": train_full_pos.tolist(),
        "train_used_indices": train_used_pos.tolist(),
        "val_indices": val_pos.tolist(),
        "test_indices": test_pos.tolist(),
        "train_full_original_row_ids": train_full_orig.tolist(),
        "train_used_original_row_ids": train_used_orig.tolist(),
        "val_original_row_ids": val_orig.tolist(),
        "test_original_row_ids": test_orig.tolist(),
    }
    split_digest = hashlib.sha256(
        json.dumps(split_core, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:12]
    return {
        "split_id": f"split_{split_digest}",
        "counts": {
            "n_total": n_total,
            "n_train_full": len(train_full_pos),
            "n_train_used": len(train_used_pos),
            "n_train_discarded": len(train_discarded_pos),
            "n_val": len(val_pos),
            "n_test": len(test_pos),
        },
        **split_core,
        "train_discarded_indices": train_discarded_pos.tolist(),
        "train_discarded_original_row_ids": train_discarded_orig.tolist(),
    }


def _canonical_cell_value(val: Any) -> Any:
    """Normalize NaN/missing values to a single hashable sentinel for exact row grouping."""
    if pd.isna(val):
        return _NAN_SENTINEL
    if isinstance(val, (np.floating, float)):
        return float(val)
    if isinstance(val, (np.integer, int)):
        return int(val)
    return str(val)


def analyze_duplicates(
    X_df: pd.DataFrame,
    y_series: pd.Series,
    split_manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Analyze exact (X, y), feature-only X, conflicting-label, and cross-split duplicates (A5)."""
    n_rows = int(len(X_df))
    feat_key_to_id: dict[tuple[Any, ...], int] = {}
    row_feat_ids = np.empty(n_rows, dtype=np.int64)
    feat_groups: dict[int, list[int]] = defaultdict(list)
    exact_groups: dict[tuple[int, Any], list[int]] = defaultdict(list)
    row_y_canon: list[Any] = [_canonical_cell_value(v) for v in y_series.tolist()]

    # Convert column-wise once to Python objects for fast exact tuple hashing without NaN mismatch.
    col_lists = [[_canonical_cell_value(v) for v in X_df[c].tolist()] for c in X_df.columns]
    for i in range(n_rows):
        feat_tuple = tuple(col[i] for col in col_lists)
        fid = feat_key_to_id.get(feat_tuple)
        if fid is None:
            fid = len(feat_key_to_id)
            feat_key_to_id[feat_tuple] = fid
        row_feat_ids[i] = fid
        feat_groups[fid].append(i)
        exact_groups[(fid, row_y_canon[i])].append(i)

    dup_feat_groups = [idxs for idxs in feat_groups.values() if len(idxs) > 1]
    dup_exact_groups = [idxs for idxs in exact_groups.values() if len(idxs) > 1]
    conflicting_groups = [
        idxs for idxs in dup_feat_groups if len({row_y_canon[i] for i in idxs}) > 1
    ]

    result: dict[str, Any] = {
        "n_rows": n_rows,
        "n_unique_feature_vectors": len(feat_groups),
        "n_unique_exact_rows": len(exact_groups),
        "exact_duplicates": {
            "n_groups": len(dup_exact_groups),
            "n_extra_rows": sum(len(g) - 1 for g in dup_exact_groups),
            "n_involved_rows": sum(len(g) for g in dup_exact_groups),
        },
        "feature_duplicates": {
            "n_groups": len(dup_feat_groups),
            "n_extra_rows": sum(len(g) - 1 for g in dup_feat_groups),
            "n_involved_rows": sum(len(g) for g in dup_feat_groups),
        },
        "conflicting_label_duplicates": {
            "n_groups": len(conflicting_groups),
            "n_involved_rows": sum(len(g) for g in conflicting_groups),
        },
        "cross_split": None,
    }

    if split_manifest is not None:
        split_arrays = {
            "train_full": np.asarray(split_manifest["train_full_indices"], dtype=np.int64),
            "train_used": np.asarray(split_manifest["train_used_indices"], dtype=np.int64),
            "val": np.asarray(split_manifest["val_indices"], dtype=np.int64),
            "test": np.asarray(split_manifest["test_indices"], dtype=np.int64),
        }
        split_feat_sets = {k: set(row_feat_ids[idx].tolist()) for k, idx in split_arrays.items()}
        split_exact_sets = {
            k: {(int(row_feat_ids[i]), row_y_canon[i]) for i in idx.tolist()}
            for k, idx in split_arrays.items()
        }

        cross_split: dict[str, Any] = {}
        pairs = (
            ("train_full", "val"),
            ("train_full", "test"),
            ("train_used", "val"),
            ("train_used", "test"),
            ("val", "test"),
        )
        for a, b in pairs:
            shared_feat = split_feat_sets[a] & split_feat_sets[b]
            shared_exact = split_exact_sets[a] & split_exact_sets[b]
            a_feat_rows = sum(1 for i in split_arrays[a].tolist() if int(row_feat_ids[i]) in shared_feat)
            b_feat_rows = sum(1 for i in split_arrays[b].tolist() if int(row_feat_ids[i]) in shared_feat)
            a_exact_rows = sum(
                1 for i in split_arrays[a].tolist() if (int(row_feat_ids[i]), row_y_canon[i]) in shared_exact
            )
            b_exact_rows = sum(
                1 for i in split_arrays[b].tolist() if (int(row_feat_ids[i]), row_y_canon[i]) in shared_exact
            )
            cross_split[f"{a}_vs_{b}"] = {
                "n_shared_feature_vectors": len(shared_feat),
                f"n_{a}_rows_matching_feature": a_feat_rows,
                f"n_{b}_rows_matching_feature": b_feat_rows,
                "n_shared_exact_rows": len(shared_exact),
                f"n_{a}_rows_matching_exact": a_exact_rows,
                f"n_{b}_rows_matching_exact": b_exact_rows,
            }
        result["cross_split"] = cross_split

    return result


def apply_duplicate_policy(
    X_df: pd.DataFrame,
    y_series: pd.Series,
    duplicate_policy: str,
    sentinel_value: float = -999.0,
) -> tuple[pd.DataFrame, pd.Series, dict[str, Any]]:
    """Apply approved data-integrity policy deterministically without altering raw data or cache (D6).

    Never removes columns, missing values, or partial-sentinel rows automatically.
    """
    n_raw = int(len(X_df))
    if duplicate_policy in ("pending_preflight", "keep_all"):
        return X_df.copy(), y_series.copy(), {
            "duplicate_policy": duplicate_policy,
            "n_rows_raw": n_raw,
            "n_rows_processed": n_raw,
            "n_rows_dropped": 0,
            "kept_original_row_ids": list(range(n_raw)),
            "dropped_original_row_ids": [],
        }

    if duplicate_policy == "none":
        raw_dups = analyze_duplicates(X_df, y_series, split_manifest=None)
        if (
            raw_dups["feature_duplicates"]["n_extra_rows"] > 0
            or raw_dups["conflicting_label_duplicates"]["n_groups"] > 0
        ):
            raise ValueError(
                "Dataset has duplicates while duplicate_policy='none'; resolve D6 before modeling."
            )
        return X_df.copy(), y_series.copy(), {
            "duplicate_policy": duplicate_policy,
            "n_rows_raw": n_raw,
            "n_rows_processed": n_raw,
            "n_rows_dropped": 0,
            "kept_original_row_ids": list(range(n_raw)),
            "dropped_original_row_ids": [],
        }

    if duplicate_policy == "drop_all_sentinel_rows_before_split":
        # Strictly label-independent: mask depends ONLY on original feature values X_df.
        arr = X_df.to_numpy(dtype=np.float64, copy=False)
        sval = float(sentinel_value)
        all_sentinel_mask = (arr == sval).all(axis=1)
        partial_sentinel_mask = (arr == sval).any(axis=1) & (~all_sentinel_mask)
        kept_ids = np.flatnonzero(~all_sentinel_mask).astype(np.int64).tolist()
        dropped_ids = np.flatnonzero(all_sentinel_mask).astype(np.int64).tolist()
        X_proc = X_df.iloc[kept_ids].reset_index(drop=True)
        y_proc = y_series.iloc[kept_ids].reset_index(drop=True)
        return X_proc, y_proc, {
            "duplicate_policy": duplicate_policy,
            "sentinel_value": sval,
            "n_rows_raw": n_raw,
            "n_rows_processed": len(kept_ids),
            "n_rows_dropped": len(dropped_ids),
            "n_all_sentinel_rows": len(dropped_ids),
            "n_partial_sentinel_rows": int(partial_sentinel_mask.sum()),
            "kept_original_row_ids": kept_ids,
            "dropped_original_row_ids": dropped_ids,
        }

    if duplicate_policy != "deduplicate_exact_before_split":
        raise ValueError(f"Unsupported duplicate_policy: {duplicate_policy!r}")

    col_lists = [[_canonical_cell_value(v) for v in X_df[c].tolist()] for c in X_df.columns]
    y_canon = [_canonical_cell_value(v) for v in y_series.tolist()]
    feat_labels: dict[tuple[Any, ...], set[Any]] = defaultdict(set)
    row_keys: list[tuple[tuple[Any, ...], Any]] = []
    for i in range(n_raw):
        ft = tuple(col[i] for col in col_lists)
        feat_labels[ft].add(y_canon[i])
        row_keys.append((ft, y_canon[i]))

    n_conflicting = sum(1 for labels in feat_labels.values() if len(labels) > 1)
    if n_conflicting > 0:
        raise ValueError(
            f"Refusing automatic deduplication: detected {n_conflicting} feature vector group(s) with conflicting labels."
        )

    seen_exact: set[tuple[tuple[Any, ...], Any]] = set()
    kept_ids: list[int] = []
    dropped_ids: list[int] = []
    for i, key in enumerate(row_keys):
        if key not in seen_exact:
            seen_exact.add(key)
            kept_ids.append(i)
        else:
            dropped_ids.append(i)

    X_proc = X_df.iloc[kept_ids].reset_index(drop=True)
    y_proc = y_series.iloc[kept_ids].reset_index(drop=True)
    return X_proc, y_proc, {
        "duplicate_policy": duplicate_policy,
        "n_rows_raw": n_raw,
        "n_rows_processed": len(kept_ids),
        "n_rows_dropped": len(dropped_ids),
        "kept_original_row_ids": kept_ids,
        "dropped_original_row_ids": dropped_ids,
    }


def inspect_dataset(
    dataset_name: str,
    X_df: pd.DataFrame,
    y_series: pd.Series,
    openml_meta: dict[str, Any],
    cfg: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Run full preflight diagnostics, applying only approved dataset policies (A5, D6)."""
    raw_snapshot_sha256 = compute_dataframe_snapshot_sha256(X_df, y_series)
    raw_dup_report = analyze_duplicates(X_df, y_series, split_manifest=None)

    duplicate_policy = get_dataset_policy(dataset_name, cfg, "duplicate_policy")
    ds_map = {**cfg.get("datasets", {}), **cfg.get("fallbacks", {})}
    sentinel_val = float(ds_map.get(dataset_name, {}).get("sentinel_value", -999.0))
    X_proc, y_proc, dedup_info = apply_duplicate_policy(
        X_df, y_series, duplicate_policy, sentinel_value=sentinel_val
    )
    processed_snapshot_sha256 = compute_dataframe_snapshot_sha256(X_proc, y_proc)

    feature_names = [str(c) for c in X_proc.columns]
    dtypes = {str(c): str(dt) for c, dt in X_proc.dtypes.items()}
    non_numeric_cols = [
        str(c) for c in X_proc.columns if not pd.api.types.is_numeric_dtype(X_proc[c])
    ]
    missing_per_col = {str(c): int(X_proc[c].isna().sum()) for c in X_proc.columns if int(X_proc[c].isna().sum()) > 0}
    total_missing_features = int(sum(missing_per_col.values()))

    non_finite_per_col: dict[str, int] = {}
    for c in X_proc.columns:
        if pd.api.types.is_numeric_dtype(X_proc[c]):
            vals = X_proc[c].to_numpy(dtype=np.float64, copy=False)
            n_inf = int(np.isinf(vals).sum())
            if n_inf > 0:
                non_finite_per_col[str(c)] = n_inf
    total_non_finite = int(sum(non_finite_per_col.values()))

    constant_cols = [str(c) for c in X_proc.columns if int(X_proc[c].nunique(dropna=False)) <= 1]

    target_missing = int(y_proc.isna().sum())
    raw_class_counts = {str(k): int(v) for k, v in y_series.value_counts(dropna=False).items()}
    processed_class_counts = {str(k): int(v) for k, v in y_proc.value_counts(dropna=False).items()}

    is_binary = False
    target_mapping: dict[str, int] | None = None
    split_manifest: dict[str, Any] | None = None
    class_balance_by_split: dict[str, dict[str, int]] | None = None
    target_error: str | None = None

    try:
        y_encoded, target_mapping = encode_binary_target(y_proc)
        is_binary = True
        split_cfg = cfg["split"]
        split_manifest = create_fixed_splits(
            y=y_encoded,
            original_row_ids=np.asarray(dedup_info["kept_original_row_ids"], dtype=np.int64),
            train_frac=float(split_cfg["train_frac"]),
            val_frac=float(split_cfg["val_frac"]),
            test_frac=float(split_cfg["test_frac"]),
            train_cap=int(split_cfg["train_cap"]),
            split_seed=int(split_cfg["split_seed"]),
            subsample_seed=int(split_cfg["subsample_seed"]),
        )
        class_balance_by_split = {}
        for split_key, idx_key in (
            ("train_full", "train_full_indices"),
            ("train_used", "train_used_indices"),
            ("val", "val_indices"),
            ("test", "test_indices"),
        ):
            vals, cnts = np.unique(y_encoded[split_manifest[idx_key]], return_counts=True)
            class_balance_by_split[split_key] = {str(int(k)): int(v) for k, v in zip(vals, cnts)}
    except ValueError as exc:
        target_error = str(exc)

    dup_report = analyze_duplicates(X_proc, y_proc, split_manifest=split_manifest)

    integrity_flags: list[str] = []
    if not is_binary:
        integrity_flags.append(f"non_binary_or_invalid_target: {target_error}")
    if target_missing > 0:
        integrity_flags.append(f"missing_target_values: {target_missing}")
    if non_numeric_cols:
        integrity_flags.append(f"non_numeric_columns: {non_numeric_cols}")
    if total_missing_features > 0:
        integrity_flags.append(f"missing_feature_values: {total_missing_features}")
    if total_non_finite > 0:
        integrity_flags.append(f"non_finite_feature_values: {total_non_finite}")
    if constant_cols:
        integrity_flags.append(f"constant_columns: {constant_cols}")
    if dup_report["exact_duplicates"]["n_extra_rows"] > 0:
        integrity_flags.append(
            f"exact_duplicates_extra_rows: {dup_report['exact_duplicates']['n_extra_rows']}"
        )
    if dup_report["conflicting_label_duplicates"]["n_groups"] > 0:
        integrity_flags.append(
            f"conflicting_label_duplicate_groups: {dup_report['conflicting_label_duplicates']['n_groups']}"
        )
    if dup_report["cross_split"] is not None:
        cross_tf_val = dup_report["cross_split"]["train_full_vs_val"]["n_shared_feature_vectors"]
        cross_tf_test = dup_report["cross_split"]["train_full_vs_test"]["n_shared_feature_vectors"]
        cross_val_test = dup_report["cross_split"]["val_vs_test"]["n_shared_feature_vectors"]
        if cross_tf_val > 0 or cross_tf_test > 0 or cross_val_test > 0:
            integrity_flags.append(
                "cross_split_feature_duplicates: "
                f"train_full_vs_val={cross_tf_val}, train_full_vs_test={cross_tf_test}, val_vs_test={cross_val_test}"
            )

    dedup_summary = {
        "duplicate_policy": dedup_info["duplicate_policy"],
        "n_rows_raw": dedup_info["n_rows_raw"],
        "n_rows_processed": dedup_info["n_rows_processed"],
        "n_rows_dropped": dedup_info["n_rows_dropped"],
        "dropped_original_row_ids": dedup_info["dropped_original_row_ids"],
    }
    if "sentinel_value" in dedup_info:
        dedup_summary["sentinel_value"] = dedup_info["sentinel_value"]
        dedup_summary["n_all_sentinel_rows"] = dedup_info["n_all_sentinel_rows"]
        dedup_summary["n_partial_sentinel_rows"] = dedup_info["n_partial_sentinel_rows"]

    report = {
        "dataset": dataset_name,
        "openml": openml_meta,
        "raw_snapshot_sha256": raw_snapshot_sha256,
        "processed_snapshot_sha256": processed_snapshot_sha256,
        "snapshot_sha256": processed_snapshot_sha256,
        "n_samples_raw": int(X_df.shape[0]),
        "n_samples": int(X_proc.shape[0]),
        "n_features": int(X_proc.shape[1]),
        "feature_names": feature_names,
        "dtypes": dtypes,
        "non_numeric_columns": non_numeric_cols,
        "missing_values_total": total_missing_features,
        "missing_values_per_column": missing_per_col,
        "non_finite_total": total_non_finite,
        "non_finite_per_column": non_finite_per_col,
        "constant_columns": constant_cols,
        "target": {
            "name": openml_meta.get("target_name", str(y_series.name)),
            "is_binary": is_binary,
            "missing_count": target_missing,
            "raw_class_counts": raw_class_counts,
            "processed_class_counts": processed_class_counts,
            "target_mapping": target_mapping,
            "error": target_error,
        },
        "deduplication": dedup_summary,
        "raw_duplicates": raw_dup_report,
        "splits": {
            "split_id": split_manifest["split_id"] if split_manifest else None,
            "counts": split_manifest["counts"] if split_manifest else None,
            "class_balance_by_split": class_balance_by_split,
        },
        "duplicates": dup_report,
        "integrity_flags": integrity_flags,
        "requires_d6_decision": len(integrity_flags) > 0,
    }
    return report, split_manifest


def _validate_feature_frame_for_modeling(
    X_df: pd.DataFrame,
    cfg: dict[str, Any],
    dataset_name: str | None = None,
) -> np.ndarray:
    """Enforce numeric, non-inf, and D6 missing/constant policies before array conversion."""
    non_numeric = [str(c) for c in X_df.columns if not pd.api.types.is_numeric_dtype(X_df[c])]
    if non_numeric:
        raise ValueError(f"Non-numeric feature columns are not supported: {non_numeric}")

    X = X_df.to_numpy(dtype=np.float64, copy=True)
    if X.ndim != 2 or X.shape[1] == 0:
        raise ValueError(f"Expected 2D non-empty feature matrix, got shape {X.shape}")
    if np.isinf(X).any():
        raise ValueError("Feature matrix contains +/-inf values.")
    missing_policy = (
        get_dataset_policy(dataset_name, cfg, "missing_policy")
        if dataset_name is not None
        else str(cfg["split"].get("missing_policy", "pending_preflight"))
    )
    if np.isnan(X).any() and missing_policy != "median_impute":
        raise ValueError(
            "Feature matrix contains NaNs while missing_policy is not approved for imputation."
        )
    return X


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_strict_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def validate_split_manifest(
    split_manifest: dict[str, Any],
    *,
    expected_dataset: str | None = None,
    expected_processed_snapshot_sha256: str | None = None,
    expected_split_id: str | None = None,
    expected_n_rows: int | None = None,
    expected_original_row_ids: Sequence[int] | None = None,
    require_snapshot_metadata: bool = False,
    split_path_label: str = "split_manifest",
) -> dict[str, Any]:
    """Validate canonical split_id, index schema/bounds/disjointness/partition, complements, counts, and row IDs (F1)."""
    if not isinstance(split_manifest, dict):
        raise ValueError(f"{split_path_label}: split manifest must be a JSON object.")

    required_keys = (
        "split_id",
        "counts",
        "split_seed",
        "subsample_seed",
        "train_cap",
        "train_frac",
        "val_frac",
        "test_frac",
        "train_full_indices",
        "train_used_indices",
        "train_discarded_indices",
        "val_indices",
        "test_indices",
        "train_full_original_row_ids",
        "train_used_original_row_ids",
        "train_discarded_original_row_ids",
        "val_original_row_ids",
        "test_original_row_ids",
    )
    missing = [k for k in required_keys if k not in split_manifest]
    if missing:
        raise ValueError(f"{split_path_label}: missing required split fields {missing}.")

    split_id_decl = split_manifest.get("split_id")
    if not isinstance(split_id_decl, str) or not split_id_decl.strip():
        raise ValueError(f"{split_path_label}: split_id must be a non-empty string.")

    for key in ("split_seed", "subsample_seed", "train_cap"):
        if not _is_strict_int(split_manifest[key]):
            raise ValueError(f"{split_path_label}: {key!r} must be an integer, got {split_manifest[key]!r}.")
    train_cap = int(split_manifest["train_cap"])
    if train_cap <= 0:
        raise ValueError(f"{split_path_label}: train_cap must be positive, got {train_cap}.")

    for key in ("train_frac", "val_frac", "test_frac"):
        val = split_manifest[key]
        if not _is_strict_number(val) or float(val) <= 0.0:
            raise ValueError(f"{split_path_label}: {key!r} must be a positive finite number, got {val!r}.")
    frac_sum = (
        float(split_manifest["train_frac"])
        + float(split_manifest["val_frac"])
        + float(split_manifest["test_frac"])
    )
    if not math.isclose(frac_sum, 1.0, abs_tol=1e-9):
        raise ValueError(f"{split_path_label}: split fractions must sum to 1.0, got {frac_sum}.")

    ds_val = split_manifest.get("dataset")
    if require_snapshot_metadata or expected_dataset is not None or "dataset" in split_manifest:
        if not isinstance(ds_val, str) or not ds_val.strip():
            raise ValueError(f"{split_path_label}: 'dataset' must be a non-empty string.")
        if expected_dataset is not None and ds_val != expected_dataset:
            raise ValueError(
                f"{split_path_label}: dataset mismatch: manifest={ds_val!r} != expected={expected_dataset!r}."
            )

    snap_val = split_manifest.get("processed_snapshot_sha256", split_manifest.get("snapshot_sha256"))
    if require_snapshot_metadata or expected_processed_snapshot_sha256 is not None:
        if not isinstance(snap_val, str) or not snap_val.strip():
            raise ValueError(f"{split_path_label}: missing processed_snapshot_sha256.")
        if expected_processed_snapshot_sha256 is not None and snap_val != expected_processed_snapshot_sha256:
            raise ValueError(
                f"{split_path_label}: processed_snapshot_sha256 mismatch: manifest={snap_val!r} != expected={expected_processed_snapshot_sha256!r}."
            )

    counts = split_manifest.get("counts")
    if not isinstance(counts, dict):
        raise ValueError(f"{split_path_label}: 'counts' must be a mapping.")
    required_count_keys = ("n_total", "n_train_full", "n_train_used", "n_train_discarded", "n_val", "n_test")
    for ck in required_count_keys:
        if ck not in counts or not _is_strict_int(counts[ck]) or int(counts[ck]) < 0:
            raise ValueError(f"{split_path_label}: counts[{ck!r}] must be a non-negative integer, got {counts.get(ck)!r}.")

    n_total = int(counts["n_total"])
    if n_total <= 0:
        raise ValueError(f"{split_path_label}: counts['n_total'] must be positive, got {n_total}.")
    if "n_rows_processed" in split_manifest:
        nrp = split_manifest["n_rows_processed"]
        if not _is_strict_int(nrp) or int(nrp) != n_total:
            raise ValueError(
                f"{split_path_label}: n_rows_processed={nrp!r} does not match counts['n_total']={n_total}."
            )
    if expected_n_rows is not None and n_total != int(expected_n_rows):
        raise ValueError(
            f"{split_path_label}: n_total={n_total} does not match dataset row count={int(expected_n_rows)}."
        )

    index_keys = (
        "train_full_indices",
        "train_used_indices",
        "train_discarded_indices",
        "val_indices",
        "test_indices",
    )
    for key in index_keys:
        arr = split_manifest[key]
        if not isinstance(arr, list):
            raise ValueError(f"{split_path_label}: {key!r} must be a list of integers.")
        for pos_i, val in enumerate(arr):
            if not _is_strict_int(val):
                raise ValueError(f"{split_path_label}: {key!r}[{pos_i}] must be a strict int, got {val!r}.")
            if val < 0 or val >= n_total:
                raise ValueError(
                    f"{split_path_label}: {key!r}[{pos_i}]={val} out of bounds [0, {n_total})."
                )
        if len(set(arr)) != len(arr):
            raise ValueError(f"{split_path_label}: {key!r} contains duplicate indices.")
        if any(arr[i] >= arr[i + 1] for i in range(len(arr) - 1)):
            raise ValueError(f"{split_path_label}: {key!r} must be strictly increasing.")

    tf_idx = split_manifest["train_full_indices"]
    tu_idx = split_manifest["train_used_indices"]
    td_idx = split_manifest["train_discarded_indices"]
    va_idx = split_manifest["val_indices"]
    te_idx = split_manifest["test_indices"]

    if not tf_idx or not tu_idx or not va_idx or not te_idx:
        raise ValueError(f"{split_path_label}: train_full, train_used, val, and test splits must be non-empty.")
    if len(tu_idx) > train_cap:
        raise ValueError(f"{split_path_label}: len(train_used_indices)={len(tu_idx)} exceeds train_cap={train_cap}.")

    set_tf = set(tf_idx)
    set_tu = set(tu_idx)
    set_td = set(td_idx)
    set_va = set(va_idx)
    set_te = set(te_idx)

    if not set_tf.isdisjoint(set_va):
        raise ValueError(f"{split_path_label}: overlap detected between train_full_indices and val_indices.")
    if not set_tf.isdisjoint(set_te):
        raise ValueError(f"{split_path_label}: overlap detected between train_full_indices and test_indices.")
    if not set_va.isdisjoint(set_te):
        raise ValueError(f"{split_path_label}: overlap detected between val_indices and test_indices.")

    union_all = set_tf | set_va | set_te
    if len(tf_idx) + len(va_idx) + len(te_idx) != n_total or union_all != set(range(n_total)):
        raise ValueError(
            f"{split_path_label}: train_full/val/test indices do not form an exact partition of [0, {n_total})."
        )

    if not set_tu.issubset(set_tf):
        raise ValueError(f"{split_path_label}: train_used_indices is not a subset of train_full_indices.")
    if not set_tu.isdisjoint(set_td) or set_td != (set_tf - set_tu):
        raise ValueError(
            f"{split_path_label}: train_discarded_indices does not match exact complement train_full \\ train_used."
        )

    expected_counts = {
        "n_total": n_total,
        "n_train_full": len(tf_idx),
        "n_train_used": len(tu_idx),
        "n_train_discarded": len(td_idx),
        "n_val": len(va_idx),
        "n_test": len(te_idx),
    }
    for ck, cv in expected_counts.items():
        if int(counts[ck]) != cv:
            raise ValueError(f"{split_path_label}: counts[{ck!r}]={counts[ck]} != expected {cv}.")

    pair_keys = (
        ("train_full_indices", "train_full_original_row_ids"),
        ("train_used_indices", "train_used_original_row_ids"),
        ("train_discarded_indices", "train_discarded_original_row_ids"),
        ("val_indices", "val_original_row_ids"),
        ("test_indices", "test_original_row_ids"),
    )
    for idx_key, orig_key in pair_keys:
        orig_arr = split_manifest[orig_key]
        if not isinstance(orig_arr, list):
            raise ValueError(f"{split_path_label}: {orig_key!r} must be a list of integers.")
        if len(orig_arr) != len(split_manifest[idx_key]):
            raise ValueError(
                f"{split_path_label}: length mismatch between {idx_key!r} ({len(split_manifest[idx_key])}) and {orig_key!r} ({len(orig_arr)})."
            )
        for pos_i, val in enumerate(orig_arr):
            if not _is_strict_int(val) or val < 0:
                raise ValueError(
                    f"{split_path_label}: {orig_key!r}[{pos_i}] must be a non-negative strict int, got {val!r}."
                )
        if len(set(orig_arr)) != len(orig_arr):
            raise ValueError(f"{split_path_label}: {orig_key!r} contains duplicate original row IDs.")

    tf_orig = split_manifest["train_full_original_row_ids"]
    tu_orig = split_manifest["train_used_original_row_ids"]
    td_orig = split_manifest["train_discarded_original_row_ids"]
    va_orig = split_manifest["val_original_row_ids"]
    te_orig = split_manifest["test_original_row_ids"]

    set_tf_orig, set_va_orig, set_te_orig = set(tf_orig), set(va_orig), set(te_orig)
    if not (set_tf_orig.isdisjoint(set_va_orig) and set_tf_orig.isdisjoint(set_te_orig) and set_va_orig.isdisjoint(set_te_orig)):
        raise ValueError(f"{split_path_label}: original_row_ids across train_full/val/test overlap.")

    pos_to_orig = {p: o for p, o in zip(tf_idx, tf_orig)}
    if [pos_to_orig[p] for p in tu_idx] != tu_orig:
        raise ValueError(f"{split_path_label}: train_used_original_row_ids does not align with train_full mapping.")
    if [pos_to_orig[p] for p in td_idx] != td_orig:
        raise ValueError(f"{split_path_label}: train_discarded_original_row_ids does not align with train_full mapping.")

    if expected_original_row_ids is not None:
        exp_orig_list = [int(v) for v in expected_original_row_ids]
        if len(exp_orig_list) != n_total:
            raise ValueError(
                f"{split_path_label}: live original_row_ids length ({len(exp_orig_list)}) != n_total ({n_total})."
            )
        for idx_key, orig_key in pair_keys:
            actual_slice = [exp_orig_list[p] for p in split_manifest[idx_key]]
            if actual_slice != split_manifest[orig_key]:
                raise ValueError(
                    f"{split_path_label}: live dataset {orig_key!r} mismatch against manifest."
                )

    split_core = {
        "split_seed": int(split_manifest["split_seed"]),
        "subsample_seed": int(split_manifest["subsample_seed"]),
        "train_cap": train_cap,
        "train_frac": float(split_manifest["train_frac"]),
        "val_frac": float(split_manifest["val_frac"]),
        "test_frac": float(split_manifest["test_frac"]),
        "train_full_indices": tf_idx,
        "train_used_indices": tu_idx,
        "val_indices": va_idx,
        "test_indices": te_idx,
        "train_full_original_row_ids": tf_orig,
        "train_used_original_row_ids": tu_orig,
        "val_original_row_ids": va_orig,
        "test_original_row_ids": te_orig,
    }
    split_digest = hashlib.sha256(
        json.dumps(split_core, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:12]
    recomputed_split_id = f"split_{split_digest}"
    if split_id_decl != recomputed_split_id:
        raise ValueError(
            f"{split_path_label}: canonical split_id mismatch: declared={split_id_decl!r}, recomputed={recomputed_split_id!r}."
        )
    if expected_split_id is not None and recomputed_split_id != expected_split_id:
        raise ValueError(
            f"{split_path_label}: split_id mismatch against frozen manifest: recomputed={recomputed_split_id!r}, expected={expected_split_id!r}."
        )

    return {
        "split_id": recomputed_split_id,
        "split_core": split_core,
        "counts": expected_counts,
        "n_rows_processed": n_total,
    }


def build_training_bundle(
    dataset_name: str,
    openml_id: int,
    X_df: pd.DataFrame,
    y_series: pd.Series,
    split_manifest: dict[str, Any],
    cfg: dict[str, Any],
    *,
    expected_original_row_ids: Sequence[int] | None = None,
    expected_split_id: str | None = None,
    expected_processed_snapshot_sha256: str | None = None,
) -> TrainingBundle:
    """Build TrainingBundle containing train subsample and validation only (no holdout test)."""
    X = _validate_feature_frame_for_modeling(X_df, cfg, dataset_name=dataset_name)
    y, target_mapping = encode_binary_target(y_series)
    snapshot_sha256 = compute_dataframe_snapshot_sha256(X_df, y_series)

    verified = validate_split_manifest(
        split_manifest,
        expected_dataset=dataset_name if "dataset" in split_manifest else None,
        expected_processed_snapshot_sha256=expected_processed_snapshot_sha256,
        expected_split_id=expected_split_id,
        expected_n_rows=int(len(y)),
        expected_original_row_ids=expected_original_row_ids,
        split_path_label=f"build_training_bundle({dataset_name})",
    )

    train_idx = np.asarray(split_manifest["train_used_indices"], dtype=np.int64)
    val_idx = np.asarray(split_manifest["val_indices"], dtype=np.int64)
    train_orig = np.asarray(split_manifest["train_used_original_row_ids"], dtype=np.int64)
    val_orig = np.asarray(split_manifest["val_original_row_ids"], dtype=np.int64)
    return TrainingBundle(
        dataset=dataset_name,
        openml_id=int(openml_id),
        snapshot_sha256=snapshot_sha256,
        split_id=verified["split_id"],
        feature_names=tuple(str(c) for c in X_df.columns),
        d0=int(X.shape[1]),
        X_train=X[train_idx],
        y_train=y[train_idx],
        row_ids_train=train_orig,
        X_val=X[val_idx],
        y_val=y[val_idx],
        row_ids_val=val_orig,
        n_train_full=int(verified["counts"]["n_train_full"]),
        n_train_used=int(len(train_idx)),
        target_mapping=target_mapping,
    )


def build_holdout_bundle(
    dataset_name: str,
    openml_id: int,
    X_df: pd.DataFrame,
    y_series: pd.Series,
    split_manifest: dict[str, Any],
    cfg: dict[str, Any],
    *,
    expected_original_row_ids: Sequence[int] | None = None,
    expected_split_id: str | None = None,
    expected_processed_snapshot_sha256: str | None = None,
) -> HoldoutBundle:
    """Build HoldoutBundle containing test split only (restricted to authorized final runs)."""
    X = _validate_feature_frame_for_modeling(X_df, cfg, dataset_name=dataset_name)
    y, _ = encode_binary_target(y_series)
    snapshot_sha256 = compute_dataframe_snapshot_sha256(X_df, y_series)

    verified = validate_split_manifest(
        split_manifest,
        expected_dataset=dataset_name if "dataset" in split_manifest else None,
        expected_processed_snapshot_sha256=expected_processed_snapshot_sha256,
        expected_split_id=expected_split_id,
        expected_n_rows=int(len(y)),
        expected_original_row_ids=expected_original_row_ids,
        split_path_label=f"build_holdout_bundle({dataset_name})",
    )

    test_idx = np.asarray(split_manifest["test_indices"], dtype=np.int64)
    test_orig = np.asarray(split_manifest["test_original_row_ids"], dtype=np.int64)
    return HoldoutBundle(
        dataset=dataset_name,
        openml_id=int(openml_id),
        snapshot_sha256=snapshot_sha256,
        split_id=verified["split_id"],
        feature_names=tuple(str(c) for c in X_df.columns),
        X_test=X[test_idx],
        y_test=y[test_idx],
        row_ids_test=test_orig,
    )


def load_training_bundle_for_dataset(
    dataset_name: str,
    cfg: dict[str, Any],
    *,
    verified_split_manifest: dict[str, Any] | None = None,
    expected_split_id: str | None = None,
    expected_processed_snapshot_sha256: str | None = None,
) -> tuple[TrainingBundle, dict[str, Any]]:
    """Load cached dataset, apply approved duplicate policy, verify split manifest, and return TrainingBundle ONLY."""
    ds_map = {**cfg.get("datasets", {}), **cfg.get("fallbacks", {})}
    if dataset_name not in ds_map:
        raise KeyError(f"Unknown dataset {dataset_name!r}; available: {sorted(ds_map.keys())}")

    duplicate_policy = get_dataset_policy(dataset_name, cfg, "duplicate_policy")
    if duplicate_policy == "pending_preflight":
        raise ValueError(
            f"Dataset {dataset_name!r} has duplicate_policy='pending_preflight'; resolve D6 before modeling."
        )

    openml_id = int(ds_map[dataset_name]["openml_id"])
    cache_dir = Path(cfg["paths"]["data_cache"])
    manifests_dir = Path(cfg["paths"]["manifests_dir"])
    split_path = manifests_dir / f"split_{dataset_name}.json"

    X_df, y_series, openml_meta = fetch_openml_dataset(openml_id=openml_id, cache_dir=cache_dir)
    raw_snapshot_sha256 = compute_dataframe_snapshot_sha256(X_df, y_series)
    sentinel_val = float(ds_map[dataset_name].get("sentinel_value", -999.0))
    X_proc, y_proc, dedup_info = apply_duplicate_policy(
        X_df, y_series, duplicate_policy, sentinel_value=sentinel_val
    )
    processed_snapshot_sha256 = compute_dataframe_snapshot_sha256(X_proc, y_proc)
    if (
        expected_processed_snapshot_sha256 is not None
        and processed_snapshot_sha256 != expected_processed_snapshot_sha256
    ):
        raise ValueError(
            f"Live dataset snapshot mismatch for {dataset_name!r}: actual={processed_snapshot_sha256!r} != expected={expected_processed_snapshot_sha256!r}."
        )

    if verified_split_manifest is not None:
        split_manifest = copy.deepcopy(verified_split_manifest)
        split_label = str(split_path)
    elif split_path.exists():
        with split_path.open("r", encoding="utf-8") as f:
            split_manifest = json.load(f)
        split_label = str(split_path)
    else:
        y_encoded, _ = encode_binary_target(y_proc)
        split_cfg = cfg["split"]
        split_manifest = create_fixed_splits(
            y=y_encoded,
            original_row_ids=np.asarray(dedup_info["kept_original_row_ids"], dtype=np.int64),
            train_frac=float(split_cfg["train_frac"]),
            val_frac=float(split_cfg["val_frac"]),
            test_frac=float(split_cfg["test_frac"]),
            train_cap=int(split_cfg["train_cap"]),
            split_seed=int(split_cfg["split_seed"]),
            subsample_seed=int(split_cfg["subsample_seed"]),
        )
        split_label = f"generated_split({dataset_name})"

    validate_split_manifest(
        split_manifest,
        expected_dataset=dataset_name if "dataset" in split_manifest else None,
        expected_processed_snapshot_sha256=(
            processed_snapshot_sha256
            if (verified_split_manifest is not None or split_path.exists())
            else None
        ),
        expected_split_id=expected_split_id,
        expected_n_rows=int(len(y_proc)),
        expected_original_row_ids=dedup_info["kept_original_row_ids"],
        split_path_label=split_label,
    )

    bundle = build_training_bundle(
        dataset_name=dataset_name,
        openml_id=openml_id,
        X_df=X_proc,
        y_series=y_proc,
        split_manifest=split_manifest,
        cfg=cfg,
        expected_original_row_ids=dedup_info["kept_original_row_ids"],
        expected_split_id=expected_split_id,
        expected_processed_snapshot_sha256=(
            processed_snapshot_sha256
            if (verified_split_manifest is not None or split_path.exists())
            else None
        ),
    )
    provenance = {
        "dataset": dataset_name,
        "openml": openml_meta,
        "raw_snapshot_sha256": raw_snapshot_sha256,
        "processed_snapshot_sha256": processed_snapshot_sha256,
        "duplicate_policy": duplicate_policy,
        "n_rows_raw": dedup_info["n_rows_raw"],
        "n_rows_processed": dedup_info["n_rows_processed"],
        "n_rows_dropped": dedup_info["n_rows_dropped"],
        "split_id": bundle.split_id,
    }
    return bundle, provenance


def run_preflight(dataset_name: str, cfg: dict[str, Any]) -> dict[str, Any]:
    """Download dataset via fetch_openml, inspect integrity (A5), and save preflight/split manifests."""
    ds_map = {**cfg.get("datasets", {}), **cfg.get("fallbacks", {})}
    if dataset_name not in ds_map:
        raise KeyError(f"Unknown dataset {dataset_name!r}; available: {sorted(ds_map.keys())}")

    openml_id = int(ds_map[dataset_name]["openml_id"])
    cache_dir = Path(cfg["paths"]["data_cache"])
    manifests_dir = Path(cfg["paths"]["manifests_dir"])

    X_df, y_series, openml_meta = fetch_openml_dataset(openml_id=openml_id, cache_dir=cache_dir)
    report, split_manifest = inspect_dataset(
        dataset_name=dataset_name,
        X_df=X_df,
        y_series=y_series,
        openml_meta=openml_meta,
        cfg=cfg,
    )
    report["environment"] = collect_environment_metadata(
        device=cfg["execution"]["default_device"],
        cpu_threads=int(cfg["execution"]["cpu_threads"]),
    )

    preflight_path = manifests_dir / f"preflight_{dataset_name}.json"
    _atomic_write_json(preflight_path, report)

    if split_manifest is not None:
        split_path = manifests_dir / f"split_{dataset_name}.json"
        _atomic_write_json(
            split_path,
            {
                "dataset": dataset_name,
                "openml_id": openml_id,
                "raw_snapshot_sha256": report["raw_snapshot_sha256"],
                "processed_snapshot_sha256": report["processed_snapshot_sha256"],
                "snapshot_sha256": report["processed_snapshot_sha256"],
                "duplicate_policy": report["deduplication"]["duplicate_policy"],
                "n_rows_raw": report["deduplication"]["n_rows_raw"],
                "n_rows_processed": report["deduplication"]["n_rows_processed"],
                "n_rows_dropped": report["deduplication"]["n_rows_dropped"],
                **split_manifest,
            },
        )

    print(json.dumps({
        "dataset": report["dataset"],
        "openml_id": openml_id,
        "openml_version": openml_meta.get("openml_version"),
        "raw_snapshot_sha256": report["raw_snapshot_sha256"],
        "processed_snapshot_sha256": report["processed_snapshot_sha256"],
        "deduplication": report["deduplication"],
        "n_samples_raw": report["n_samples_raw"],
        "n_samples": report["n_samples"],
        "n_features": report["n_features"],
        "target": report["target"],
        "splits": report["splits"],
        "duplicates": report["duplicates"],
        "integrity_flags": report["integrity_flags"],
        "preflight_manifest": str(preflight_path),
    }, indent=2, ensure_ascii=False))
    return report
