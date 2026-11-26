"""Atomic CSV/JSON artifact writers, schema validation, and execution-key resume/retry (M4-M5)."""

from __future__ import annotations

import csv
import json
import math
import os
import re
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
    """Persist one run record and JSON sidecar atomically with phase-aware test guards."""
    if phase in ("pilot", "tuning", "pilot_validation_only"):
        for test_col in ("test_accuracy", "test_macro_f1", "test_roc_auc"):
            if row.get(test_col) is not None:
                raise AssertionError(
                    f"Anti-leakage violation: {test_col} must be None/NA in phase {phase!r}."
                )
    elif phase == "final" and row.get("status") == "success":
        for req_col in ("val_accuracy", "val_macro_f1", "test_accuracy", "test_macro_f1"):
            val = row.get(req_col)
            if val is None or not math.isfinite(float(val)):
                raise ValueError(f"Final success record missing finite {req_col}: {val!r}")

    missing_cols = [c for c in CANONICAL_CSV_COLUMNS if c not in row]
    if missing_cols:
        raise ValueError(f"Run record missing canonical CSV columns: {missing_cols}")

    write_json_atomic(sidecar_path, sidecar_meta)
    write_csv_atomic(csv_path, CANONICAL_CSV_COLUMNS, [row])


def write_failed_run_atomic(
    csv_path: Path,
    sidecar_path: Path,
    error_path: Path,
    row: Mapping[str, Any],
    sidecar_meta: Mapping[str, Any],
    traceback_text: str,
    phase: str,
) -> None:
    """Persist failed run attempt, sidecar metadata, and traceback without overwriting prior attempts."""
    error_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_err = error_path.with_name(f"{error_path.name}.tmp.{os.getpid()}")
    with tmp_err.open("w", encoding="utf-8") as f:
        f.write(traceback_text)
        f.flush()
        os.fsync(f.fileno())
    tmp_err.replace(error_path)

    failed_row = dict(row)
    failed_row["status"] = "failed"
    failed_meta = dict(sidecar_meta)
    failed_meta["status"] = "failed"
    failed_meta["error_path"] = str(error_path)
    write_run_record_atomic(csv_path, sidecar_path, failed_row, failed_meta, phase=phase)


def next_attempt_id(directory: Path, stem_prefix: str) -> int:
    """Return the next monotonically increasing attempt number (1-based) without overwriting prior files."""
    if not directory.exists():
        return 1
    pattern = re.compile(rf"^{re.escape(stem_prefix)}__a(\d+)\.(?:csv|meta\.json)$")
    max_attempt = 0
    for item in directory.iterdir():
        m = pattern.match(item.name)
        if m:
            max_attempt = max(max_attempt, int(m.group(1)))
    return max_attempt + 1


def _is_finite_float_str(val: str | None) -> bool:
    if val is None or val == "" or val == "NA":
        return False
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def find_completed_execution(
    directory: Path,
    execution_key: str,
    required_phase: str,
) -> Path | None:
    """Locate a complete, schema-valid successful run matching exact execution_key and phase."""
    if not directory.exists():
        return None
    for meta_path in sorted(directory.glob("*.meta.json")):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if meta.get("execution_key") != execution_key or meta.get("phase") != required_phase:
            continue
        csv_path = meta_path.with_name(meta_path.name[: -len(".meta.json")] + ".csv")
        if not csv_path.exists():
            continue
        try:
            with csv_path.open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
        except Exception:
            continue
        if len(rows) != 1:
            continue
        rec = rows[0]
        if tuple(rec.keys()) != CANONICAL_CSV_COLUMNS or rec.get("status") != "success":
            continue
        if not (_is_finite_float_str(rec.get("val_accuracy")) and _is_finite_float_str(rec.get("val_macro_f1"))):
            continue
        if required_phase == "final":
            if not (_is_finite_float_str(rec.get("test_accuracy")) and _is_finite_float_str(rec.get("test_macro_f1"))):
                continue
        elif required_phase in ("pilot", "tuning", "pilot_validation_only"):
            if any(rec.get(c) != "NA" for c in ("test_accuracy", "test_macro_f1", "test_roc_auc")):
                continue
        sel_path_str = meta.get("selected_features_path")
        if sel_path_str:
            sel_path = Path(sel_path_str)
            if not sel_path.exists():
                continue
            try:
                json.loads(sel_path.read_text(encoding="utf-8"))
            except Exception:
                continue
        return csv_path
    return None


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
