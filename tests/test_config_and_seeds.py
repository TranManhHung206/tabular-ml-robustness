"""Tests for M0 configuration validation, SHA-256 seed derivation (A3), and CLI skeleton."""

from __future__ import annotations

import copy
import subprocess
import sys
from pathlib import Path

import pytest

from src.config import (
    collect_environment_metadata,
    derive_model_seed,
    derive_noise_seeds,
    derive_seed,
    derive_selector_seed,
    validate_config,
)


def test_repo_config_loads_valid_and_unfrozen(repo_config: dict) -> None:
    assert repo_config["frozen"] is False
    assert repo_config["seed_scheme_version"] == "v1"
    assert repo_config["models"]["canonical_ids"] == ["xgboost", "mlp", "rf_filter", "random_selection"]
    assert len(repo_config["models"]["xgboost_candidates"]) == 5
    assert len(repo_config["models"]["mlp_candidates"]) == 5


def test_validate_config_rejects_absolute_path_and_bad_splits(repo_config: dict) -> None:
    bad_path_cfg = copy.deepcopy(repo_config)
    bad_path_cfg["paths"]["raw_dir"] = "D:\\abs\\raw"
    with pytest.raises(ValueError, match="relative"):
        validate_config(bad_path_cfg)

    bad_split_cfg = copy.deepcopy(repo_config)
    bad_split_cfg["split"]["test_frac"] = 0.25
    with pytest.raises(ValueError, match="sum to 1.0"):
        validate_config(bad_split_cfg)


def test_validate_config_rejects_too_many_or_duplicate_candidates(repo_config: dict) -> None:
    too_many = copy.deepcopy(repo_config)
    extra = copy.deepcopy(too_many["models"]["mlp_candidates"][0])
    extra["candidate_id"] = "mlp_c6"
    too_many["models"]["mlp_candidates"].append(extra)
    with pytest.raises(ValueError, match="between 1 and 5"):
        validate_config(too_many)

    dup_id = copy.deepcopy(repo_config)
    dup_id["models"]["xgboost_candidates"][1]["candidate_id"] = "xgb_c1"
    with pytest.raises(ValueError, match="Duplicate candidate_id"):
        validate_config(dup_id)


def test_amendment_a3_model_seed_sharing_and_independence() -> None:
    mlp_seed = derive_model_seed("pol", 42, "mlp")
    rf_mlp_seed = derive_model_seed("pol", 42, "rf_filter")
    rnd_mlp_seed = derive_model_seed("pol", 42, "random_selection")
    xgb_seed = derive_model_seed("pol", 42, "xgboost")

    assert mlp_seed == rf_mlp_seed == rnd_mlp_seed
    assert xgb_seed != mlp_seed
    assert mlp_seed != derive_model_seed("pol", 21, "mlp")
    assert mlp_seed != derive_model_seed("MiniBooNE", 42, "mlp")


def test_noise_and_selector_seed_streams_are_deterministic_and_distinct() -> None:
    n1 = derive_noise_seeds("pol", 42)
    n2 = derive_noise_seeds("pol", 42)
    assert n1 == n2
    assert len({n1["train"], n1["val"], n1["test"]}) == 3
    assert n1 != derive_noise_seeds("pol", 21)

    s_e2_n100_rf = derive_selector_seed("pol", 42, "E2", "N100", "rf_filter")
    s_e2_n50_rf = derive_selector_seed("pol", 42, "E2", "N50", "rf_filter")
    s_e2_n100_rnd = derive_selector_seed("pol", 42, "E2", "N100", "random_selection")
    assert s_e2_n100_rf == derive_selector_seed("pol", 42, "E2", "N100", "rf_filter")
    assert len({s_e2_n100_rf, s_e2_n50_rf, s_e2_n100_rnd}) == 3
    assert derive_seed("a", 1) == derive_seed("a", 1)


def test_collect_environment_metadata_and_cli_guards() -> None:
    meta = collect_environment_metadata(device="cpu", cpu_threads=4, repo_root=Path("."))
    assert meta["environment_id"].startswith("env_")
    assert meta["device"] == "cpu"
    assert "git_commit" in meta

    help_proc = subprocess.run(
        [sys.executable, "run_experiment.py", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0
    assert "--preflight" in help_proc.stdout
    assert "--final" in help_proc.stdout

    final_proc = subprocess.run(
        [sys.executable, "run_experiment.py", "--final"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert final_proc.returncode == 2
