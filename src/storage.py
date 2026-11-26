"""Minimal atomic CSV/JSON artifact writers for pre-pilot and pilot validation-only runs (A6)."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

CANONICAL_CSV_COLUMNS: tuple[str, ...] = (
    "run_id",
    "experiment",
    "dataset",
    "openml_id",
    "model",
    "condition",
    "noise_ratio",
    "n_original_features",
    "n_noise_features",
    "n_selected_features",
    "n_train",
    "repeat_seed",
    "split_seed",
    "subsample_seed",
    "noise_seed",
    "model_seed",
    "selector_seed",
    "split_id",
    "val_accuracy",
    "val_macro_f1",
    "test_accuracy",
    "test_macro_f1",
    "test_roc_auc",
    "selector_time",
    "train_time",
    "total_fit_time",
    "epochs_run",
    "best_epoch",
    "n_params",
    "selected_original_count",
    "selected_noise_count",
    "config_id",
    "git_commit",
    "environment_id",
    "device",
    "status",
    "notes",
)

PILOT_SUMMARY_EXTRA_COLUMNS: tuple[str, ...] = (
    "is_alias",
    "source_run_id",
    "phase",
    "val_roc_auc",
    "val_loss",
    "original_retention",
    "noise_rejection",
    "expected_random_retention",
    "expected_random_rejection",
)


def _serialize_csv_value(val: Any) -> str:
    if val is None:
        return "NA"
    if isinstance(val, bool):
        return "true" if val else "false"
    return str(val)


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    """Write UTF-8 JSON atomically via temp file + fsync + replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    tmp_path.replace(path)


def write_csv_atomic(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    """Write UTF-8 CSV atomically via temp file + fsync + replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with tmp_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _serialize_csv_value(row.get(k)) for k in fieldnames})
        f.flush()
        os.fsync(f.fileno())
    tmp_path.replace(path)


def write_run_record_atomic(
    csv_path: Path,
    sidecar_path: Path,
    row: Mapping[str, Any],
    sidecar_meta: Mapping[str, Any],
    phase: str,
) -> None:
    """Persist one run record and JSON sidecar atomically with pilot/tuning test-isolation guard."""
    if phase in ("pilot", "tuning", "pilot_validation_only"):
        for test_col in ("test_accuracy", "test_macro_f1", "test_roc_auc"):
            if row.get(test_col) is not None:
                raise AssertionError(
                    f"Anti-leakage violation: {test_col} must be None/NA in phase {phase!r}."
                )

    missing_cols = [c for c in CANONICAL_CSV_COLUMNS if c not in row]
    if missing_cols:
        raise ValueError(f"Run record missing canonical CSV columns: {missing_cols}")

    write_json_atomic(sidecar_path, sidecar_meta)
    write_csv_atomic(csv_path, CANONICAL_CSV_COLUMNS, [row])


def write_selected_features_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    """Persist selected feature indices, RF ranking/importances, and diagnostics."""
    write_json_atomic(path, payload)


def write_environment_manifest(path: Path, env_meta: Mapping[str, Any]) -> None:
    """Persist environment metadata JSON referenced by environment_id."""
    write_json_atomic(path, env_meta)


def write_pilot_summary_csv(path: Path, logical_rows: Sequence[Mapping[str, Any]]) -> None:
    """Persist validation-only pilot summary including logical E2/N0 identity aliases."""
    fieldnames = CANONICAL_CSV_COLUMNS + PILOT_SUMMARY_EXTRA_COLUMNS
    write_csv_atomic(path, fieldnames, logical_rows)
