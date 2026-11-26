"""Tests for M4 vertical slice pilot (V4.1-V4.3): 6 unique fits, 1 RF fit, zero test access."""

from __future__ import annotations

import copy
import csv
import json
from pathlib import Path

import pytest

import run_experiment
from src.data import build_training_bundle, create_fixed_splits, encode_binary_target
from src.feature_selection import select_rf_features
from src.storage import CANONICAL_CSV_COLUMNS


def test_v41_v42_v43_pilot_vertical_slice_counts_and_isolation(
    monkeypatch, tmp_path: Path, synthetic_binary_df, repo_config
) -> None:
    X_df, y_series = synthetic_binary_df
    y, _ = encode_binary_target(y_series)
    manifest = create_fixed_splits(y, train_cap=10000)
    bundle = build_training_bundle("synth_pol", 999, X_df, y_series, manifest, repo_config)

    cfg = copy.deepcopy(repo_config)
    cfg["selection"]["rf_pilot"]["n_estimators"] = 10
    cfg["models"]["mlp_training"]["max_epochs"] = 5
    cfg["models"]["mlp_training"]["patience"] = 3
    cfg["models"]["xgboost_candidates"][1]["n_estimators"] = 10
    cfg["paths"] = {
        "data_cache": str(tmp_path / "cache"),
        "manifests_dir": str(tmp_path / "results" / "manifests"),
        "pilot_dir": str(tmp_path / "results" / "pilot"),
        "tuning_dir": str(tmp_path / "results" / "tuning"),
        "raw_dir": str(tmp_path / "results" / "raw"),
        "selected_features_dir": str(tmp_path / "results" / "selected_features"),
        "summary_dir": str(tmp_path / "results" / "summary"),
        "figures_dir": str(tmp_path / "results" / "figures"),
    }

    rf_calls = 0
    orig_rf = select_rf_features

    def spy_rf(*args, **kwargs):
        nonlocal rf_calls
        rf_calls += 1
        return orig_rf(*args, **kwargs)

    def forbid_holdout(*args, **kwargs):
        raise AssertionError("Holdout test bundle must NEVER be loaded during pilot!")

    monkeypatch.setattr(run_experiment, "select_rf_features", spy_rf)
    monkeypatch.setattr(run_experiment, "load_training_bundle_for_dataset", lambda name, c: (bundle, {"dataset": name}))
    import src.data as data_mod
    monkeypatch.setattr(data_mod, "build_holdout_bundle", forbid_holdout)

    logical_rows = run_experiment.run_pilot("synth_pol", repeat_seed=42, device="cpu", cfg=cfg)

    # Exactly 1 RF fit (at N100) and 6 unique raw CSVs + 2 logical E2/N0 aliases = 8 logical rows.
    assert rf_calls == 1
    pilot_dir = Path(cfg["paths"]["pilot_dir"])
    raw_csvs = sorted(pilot_dir.glob("*_pilot.csv"))
    assert len(raw_csvs) == 6
    assert len(logical_rows) == 8

    # Verify schema, NA test columns, and timing invariants on every raw CSV.
    for csv_file in raw_csvs:
        with csv_file.open("r", encoding="utf-8", newline="") as f:
            reader = list(csv.DictReader(f))
        assert len(reader) == 1
        rec = reader[0]
        assert tuple(rec.keys()) == CANONICAL_CSV_COLUMNS
        assert rec["test_accuracy"] == "NA"
        assert rec["test_macro_f1"] == "NA"
        assert rec["test_roc_auc"] == "NA"
        assert rec["status"] == "success"
        sel_t = float(rec["selector_time"])
        trn_t = float(rec["train_time"])
        tot_t = float(rec["total_fit_time"])
        assert tot_t == pytest.approx(sel_t + trn_t, rel=1e-6, abs=1e-9)

    # Verify N0 identity aliases inherit E2/N0 MLP and do not run RF.
    aliases = [r for r in logical_rows if r["is_alias"] is True]
    assert len(aliases) == 2
    assert {r["model"] for r in aliases} == {"rf_filter", "random_selection"}
    mlp_n0 = [r for r in logical_rows if r["condition"] == "N0" and r["model"] == "mlp"][0]
    for a in aliases:
        assert a["source_run_id"] == mlp_n0["run_id"]
        assert a["selector_time"] == 0.0
        assert a["selected_original_count"] == 26
        assert a["selected_noise_count"] == 0
        assert a["noise_rejection"] is None

    # Verify selected_features artifacts for N100 RF and Random.
    sel_files = sorted((Path(cfg["paths"]["selected_features_dir"]) / "pilot").glob("*.json"))
    assert len(sel_files) == 2
    for sf in sel_files:
        payload = json.loads(sf.read_text(encoding="utf-8"))
        assert payload["k"] == 26
        assert len(payload["selected_indices"]) == 26
