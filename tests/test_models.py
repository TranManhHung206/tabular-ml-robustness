"""Tests for M3 unified PyTorch MLP, checkpoint restore, eval mode, early stopping, and XGBoost (V3.1, V3.2, V3.4)."""

from __future__ import annotations

import numpy as np
import pytest

import src.models as models_mod
from src.config import derive_model_seed
from src.models import TabularMLP, evaluate_model, predict_proba_mlp, train_mlp, train_xgboost


def _make_separable_arrays(n_train: int = 180, n_val: int = 80, d: int = 20, seed: int = 10):
    rng = np.random.default_rng(seed)
    X_tr = rng.normal(size=(n_train, d))
    y_tr = (1.5 * X_tr[:, 0] - 1.2 * X_tr[:, 1] + 0.2 * rng.normal(size=n_train) > 0.0).astype(np.int64)
    X_va = rng.normal(size=(n_val, d))
    y_va = (1.5 * X_va[:, 0] - 1.2 * X_va[:, 1] + 0.2 * rng.normal(size=n_val) > 0.0).astype(np.int64)
    return X_tr, y_tr, X_va, y_va


def test_v31_shared_mlp_variants_fresh_init_and_eval_mode_dropout() -> None:
    X_tr, y_tr, X_va, y_va = _make_separable_arrays(d=52)
    arch = {"hidden_dims": [64, 32], "lr": 0.002, "dropout": 0.5}
    train_cfg = {"threshold": 0.5, "max_epochs": 8, "patience": 4, "batch_size": 64, "weight_decay": 0.0}

    shared_seed = derive_model_seed("pol", 42, "mlp")
    assert shared_seed == derive_model_seed("pol", 42, "rf_filter")
    assert shared_seed == derive_model_seed("pol", 42, "random_selection")

    res_full = train_mlp(X_tr, y_tr, X_va, y_va, arch, train_cfg, shared_seed, model_id="mlp")
    res_sub = train_mlp(X_tr[:, :26], y_tr, X_va[:, :26], y_va, arch, train_cfg, shared_seed, model_id="rf_filter")

    assert isinstance(res_full.model, TabularMLP)
    assert isinstance(res_sub.model, TabularMLP)
    assert res_full.model is not res_sub.model
    assert res_full.n_params > res_sub.n_params

    # In eval() mode, dropout=0.5 must be inactive -> deterministic repeated predictions.
    p1 = predict_proba_mlp(res_full.model, X_va)
    p2 = predict_proba_mlp(res_full.model, X_va)
    np.testing.assert_array_equal(p1, p2)
    assert np.isfinite(p1).all() and (p1 >= 0.0).all() and (p1 <= 1.0).all()


def test_v31_v32_best_checkpoint_restore_and_early_stopping(monkeypatch) -> None:
    X_tr, y_tr, X_va, y_va = _make_separable_arrays(n_train=160, n_val=60, d=12, seed=99)
    # Deliberately overfit with high LR and 0 dropout on noisy labels to trigger val_loss worsening.
    rng = np.random.default_rng(7)
    y_tr_noisy = y_tr.copy()
    flip = rng.choice(len(y_tr_noisy), size=40, replace=False)
    y_tr_noisy[flip] = 1 - y_tr_noisy[flip]

    arch = {"hidden_dims": [128, 64], "lr": 0.05, "dropout": 0.0}
    train_cfg = {"threshold": 0.5, "max_epochs": 40, "patience": 3, "batch_size": 32, "weight_decay": 0.0}

    recorded_losses: list[float] = []
    orig_bce = models_mod.nn.BCEWithLogitsLoss

    class SpyBCE(orig_bce):
        def forward(self, input, target):
            out = super().forward(input, target)
            if not input.requires_grad:
                recorded_losses.append(float(out.item()))
            return out

    monkeypatch.setattr(models_mod.nn, "BCEWithLogitsLoss", SpyBCE)

    res = train_mlp(X_tr, y_tr_noisy, X_va, y_va, arch, train_cfg, model_seed=42)
    assert 1 <= res.best_epoch <= res.epochs_run
    assert res.epochs_run < 40  # early stopping engaged
    assert res.best_epoch < res.epochs_run  # stopped after best_epoch
    assert res.val_loss == pytest.approx(min(recorded_losses), rel=1e-6)

    # Confirm restored model weights reproduce best_val_loss rather than degraded later epoch loss.
    restored_probs = predict_proba_mlp(res.model, X_va)
    eps = 1e-7
    p_clip = np.clip(restored_probs, eps, 1.0 - eps)
    restored_bce = float(-np.mean(y_va * np.log(p_clip) + (1 - y_va) * np.log(1.0 - p_clip)))
    assert restored_bce == pytest.approx(res.val_loss, abs=1e-4)


def test_v32_v34_cpu_smoke_fit_and_no_test_calls(monkeypatch) -> None:
    X_tr, y_tr, X_va, y_va = _make_separable_arrays(n_train=150, n_val=60, d=16, seed=21)
    eval_inputs: list[np.ndarray] = []
    orig_eval = evaluate_model

    def spy_eval(model, X, y, model_family, **kwargs):
        eval_inputs.append(np.asarray(X))
        return orig_eval(model, X, y, model_family, **kwargs)

    monkeypatch.setattr(models_mod, "evaluate_model", spy_eval)

    mlp_res = train_mlp(
        X_tr,
        y_tr,
        X_va,
        y_va,
        {"hidden_dims": [32], "lr": 0.005, "dropout": 0.0},
        {"threshold": 0.5, "max_epochs": 10, "patience": 4, "batch_size": 64, "weight_decay": 0.0},
        model_seed=42,
        device="cpu",
        cpu_threads=2,
    )
    xgb_res = train_xgboost(
        X_tr,
        y_tr,
        X_va,
        y_va,
        {"n_estimators": 20, "max_depth": 3, "learning_rate": 0.1, "tree_method": "hist", "n_jobs": 2},
        model_seed=42,
        device="cpu",
    )

    # Only validation split X_va was evaluated (never any held-out test array).
    assert len(eval_inputs) == 1
    np.testing.assert_array_equal(eval_inputs[0], X_va.astype(np.float32))

    for res in (mlp_res, xgb_res):
        assert 0.0 <= res.val_accuracy <= 1.0
        assert 0.0 <= res.val_macro_f1 <= 1.0
        assert np.isfinite(res.val_loss)
        assert res.train_time >= 0.0
