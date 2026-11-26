"""Train-only preprocessing using QuantileTransformer (normal) and optional train-only imputation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import QuantileTransformer

from src.data import TrainingBundle


@dataclass
class FittedPreprocessor:
    """Container holding train-fitted preprocessing objects and validated feature metadata."""

    transformer: QuantileTransformer
    imputer: SimpleImputer | None
    feature_names: tuple[str, ...]
    d0: int
    n_train_fitted: int
    n_quantiles: int
    random_state: int


def _validate_numeric_2d(
    X: np.ndarray,
    expected_cols: int | None = None,
    allow_nan: bool = False,
) -> np.ndarray:
    """Validate 2D finite numeric numpy array contract (V1.5)."""
    arr = np.asarray(X)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array, got ndim={arr.ndim} with shape={arr.shape}.")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"Array must be non-empty in both dimensions, got shape={arr.shape}.")
    if not np.issubdtype(arr.dtype, np.number):
        raise ValueError(f"Expected numeric array dtype, got {arr.dtype}.")
    arr_f64 = arr.astype(np.float64, copy=False)
    if expected_cols is not None and arr_f64.shape[1] != expected_cols:
        raise ValueError(f"Expected {expected_cols} columns, got {arr_f64.shape[1]}.")
    if np.isinf(arr_f64).any():
        raise ValueError("Input features contain +/-inf values.")
    if not allow_nan and np.isnan(arr_f64).any():
        raise ValueError("Input features contain NaN values without an approved imputer.")
    return arr_f64


def fit_preprocessor(
    X_train: np.ndarray,
    feature_names: list[str] | tuple[str, ...],
    cfg: dict[str, Any],
) -> FittedPreprocessor:
    """Fit imputer (only if approved) and QuantileTransformer strictly on training subsample (D7)."""
    missing_policy = cfg["split"].get("missing_policy", "pending_preflight")
    allow_nan = missing_policy == "median_impute"
    X_arr = _validate_numeric_2d(X_train, expected_cols=len(feature_names), allow_nan=allow_nan)

    imputer: SimpleImputer | None = None
    X_clean = X_arr
    if allow_nan:
        imputer = SimpleImputer(strategy="median")
        X_clean = imputer.fit_transform(X_arr)
        if np.isnan(X_clean).any():
            raise ValueError("Imputed training matrix still contains NaN values (all-NaN column).")

    prep_cfg = cfg["preprocessing"]
    max_q = int(prep_cfg["max_n_quantiles"])
    n_quantiles = min(max_q, int(X_clean.shape[0]))
    subsample = int(prep_cfg["subsample"])
    random_state = int(prep_cfg["random_state"])
    output_dist = str(prep_cfg["output_distribution"])

    transformer = QuantileTransformer(
        n_quantiles=n_quantiles,
        output_distribution=output_dist,
        subsample=subsample,
        random_state=random_state,
    )
    X_tx = transformer.fit_transform(X_clean)
    if not np.isfinite(X_tx).all() or X_tx.shape != X_clean.shape:
        raise ValueError("Fitted QuantileTransformer produced invalid output shape or non-finite values.")

    return FittedPreprocessor(
        transformer=transformer,
        imputer=imputer,
        feature_names=tuple(feature_names),
        d0=int(X_clean.shape[1]),
        n_train_fitted=int(X_clean.shape[0]),
        n_quantiles=n_quantiles,
        random_state=random_state,
    )


def transform_features(preprocessor: FittedPreprocessor, X: np.ndarray) -> np.ndarray:
    """Transform validation or test features using train-fitted objects only (never refit)."""
    allow_nan = preprocessor.imputer is not None
    X_arr = _validate_numeric_2d(X, expected_cols=preprocessor.d0, allow_nan=allow_nan)
    X_clean = preprocessor.imputer.transform(X_arr) if preprocessor.imputer is not None else X_arr
    X_tx = preprocessor.transformer.transform(X_clean)
    if not np.isfinite(X_tx).all() or X_tx.shape != X_arr.shape:
        raise ValueError("Transformed features contain non-finite values or unexpected shape.")
    return X_tx.astype(np.float64, copy=False)


def preprocess_training_bundle(
    bundle: TrainingBundle,
    cfg: dict[str, Any],
) -> tuple[TrainingBundle, FittedPreprocessor]:
    """Fit preprocessing on TrainingBundle.X_train only and transform X_train and X_val."""
    if not isinstance(bundle, TrainingBundle):
        raise TypeError("preprocess_training_bundle accepts TrainingBundle only (never HoldoutBundle).")

    preprocessor = fit_preprocessor(bundle.X_train, bundle.feature_names, cfg)
    X_train_tx = transform_features(preprocessor, bundle.X_train)
    X_val_tx = transform_features(preprocessor, bundle.X_val)

    transformed_bundle = TrainingBundle(
        dataset=bundle.dataset,
        openml_id=bundle.openml_id,
        snapshot_sha256=bundle.snapshot_sha256,
        split_id=bundle.split_id,
        feature_names=bundle.feature_names,
        d0=preprocessor.d0,
        X_train=X_train_tx,
        y_train=bundle.y_train,
        row_ids_train=bundle.row_ids_train,
        X_val=X_val_tx,
        y_val=bundle.y_val,
        row_ids_val=bundle.row_ids_val,
        n_train_full=bundle.n_train_full,
        n_train_used=bundle.n_train_used,
        target_mapping=bundle.target_mapping,
    )
    return transformed_bundle, preprocessor
