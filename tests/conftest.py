"""Shared deterministic synthetic fixtures for invariant and anti-leakage tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.config import load_config


@pytest.fixture(scope="session")
def repo_config() -> dict[str, Any]:
    """Load the repository's real YAML configuration for schema/contract tests."""
    return load_config(Path("configs/experiment.yaml"))


@pytest.fixture()
def synthetic_binary_df() -> tuple[pd.DataFrame, pd.Series]:
    """Deterministic binary tabular dataset (n=400, d0=26) mimicking pol dimensions."""
    rng = np.random.default_rng(12345)
    n_samples = 400
    n_features = 26
    X = rng.normal(loc=0.0, scale=1.0, size=(n_samples, n_features))
    signal = 1.8 * X[:, 0] - 1.2 * X[:, 1] + 0.8 * (X[:, 2] * X[:, 3]) + rng.normal(0, 0.4, size=n_samples)
    y = (signal > 0.0).astype(np.int64)
    cols = [f"f_{i:02d}" for i in range(n_features)]
    X_df = pd.DataFrame(X, columns=cols)
    y_series = pd.Series(y, name="target")
    return X_df, y_series
