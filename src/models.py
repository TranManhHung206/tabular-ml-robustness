"""Unified PyTorch MLP (shared across M2/M3/M4) and XGBoost classifier wrappers."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
import xgboost as xgb
from sklearn.metrics import log_loss
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.metrics import compute_predictive_metrics


class TabularMLP(nn.Module):
    """Feed-forward MLP with 1-2 hidden layers, ReLU, optional Dropout, and single binary logit."""

    def __init__(self, input_dim: int, hidden_dims: Sequence[int], dropout: float = 0.0) -> None:
        super().__init__()
        if input_dim <= 0:
            raise ValueError(f"input_dim must be positive, got {input_dim}.")
        if not (1 <= len(hidden_dims) <= 2):
            raise ValueError(f"Protocol supports 1-2 hidden layers, got {list(hidden_dims)}.")

        layers: list[nn.Module] = []
        prev_dim = int(input_dim)
        for h in hidden_dims:
            h_int = int(h)
            if h_int <= 0:
                raise ValueError(f"Hidden layer size must be positive, got {h_int}.")
            layers.append(nn.Linear(prev_dim, h_int))
            layers.append(nn.ReLU())
            if float(dropout) > 0.0:
                layers.append(nn.Dropout(p=float(dropout)))
            prev_dim = h_int
        layers.append(nn.Linear(prev_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


@dataclass
class ModelFitResult:
    """Validation-only model training result (never computes test metrics)."""

    model_id: str
    model: Any
    val_accuracy: float
    val_macro_f1: float
    val_roc_auc: float | None
    val_loss: float
    train_time: float
    epochs_run: int | None
    best_epoch: int | None
    n_params: int | None
    model_seed: int
    device: str


def count_trainable_params(model: nn.Module) -> int:
    """Count total trainable scalar parameters in a PyTorch module."""
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def predict_proba_mlp(
    model: TabularMLP,
    X: np.ndarray,
    device: str = "cpu",
    batch_size: int = 2048,
) -> np.ndarray:
    """Compute binary class-1 probabilities in eval mode with no_grad."""
    X_arr = np.asarray(X, dtype=np.float32)
    if X_arr.ndim != 2:
        raise ValueError(f"Expected 2D array, got {X_arr.shape}.")
    torch_device = torch.device(device)
    model.eval()
    probs: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, X_arr.shape[0], batch_size):
            xb = torch.from_numpy(X_arr[start : start + batch_size]).to(torch_device)
            logits = model(xb)
            p = torch.sigmoid(logits).detach().cpu().numpy().astype(np.float64)
            probs.append(p)
    out = np.concatenate(probs, axis=0)
    if not np.isfinite(out).all():
        raise ValueError("MLP predicted non-finite probabilities.")
    return np.clip(out, 0.0, 1.0)


def evaluate_model(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    model_family: str,
    device: str = "cpu",
    threshold: float = 0.5,
    labels: Sequence[int] = (0, 1),
    zero_division: float = 0.0,
) -> dict[str, float | None]:
    """Evaluate a fitted model on an array split (kept separate from fit)."""
    if model_family == "xgboost":
        probs = np.asarray(model.predict_proba(np.asarray(X, dtype=np.float64))[:, 1], dtype=np.float64)
    elif model_family == "mlp":
        probs = predict_proba_mlp(model, X, device=device)
    else:
        raise ValueError(f"Unknown model_family {model_family!r}.")
    return compute_predictive_metrics(
        y_true=y,
        y_prob=probs,
        threshold=threshold,
        labels=labels,
        zero_division=zero_division,
    )


def _sync_cuda_if_needed(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def train_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    mlp_arch_cfg: dict[str, Any],
    mlp_train_cfg: dict[str, Any],
    model_seed: int,
    device: str = "cpu",
    cpu_threads: int = 4,
    labels: Sequence[int] = (0, 1),
    zero_division: float = 0.0,
    model_id: str = "mlp",
) -> ModelFitResult:
    """Train a fresh TabularMLP with BCEWithLogitsLoss, early stopping on val_loss, and best restore."""
    X_tr = np.asarray(X_train, dtype=np.float32)
    y_tr = np.asarray(y_train, dtype=np.float32)
    X_va = np.asarray(X_val, dtype=np.float32)
    y_va = np.asarray(y_val, dtype=np.float32)
    if X_tr.ndim != 2 or X_va.ndim != 2 or X_tr.shape[1] != X_va.shape[1]:
        raise ValueError(f"Feature shape mismatch: X_train={X_tr.shape}, X_val={X_va.shape}.")

    if device == "cpu":
        torch.set_num_threads(int(cpu_threads))
    elif device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested for train_mlp, but torch.cuda.is_available() is False.")

    seed_int = int(model_seed)
    torch.manual_seed(seed_int)
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_int)

    torch_device = torch.device(device)
    model = TabularMLP(
        input_dim=X_tr.shape[1],
        hidden_dims=mlp_arch_cfg["hidden_dims"],
        dropout=float(mlp_arch_cfg.get("dropout", 0.0)),
    ).to(torch_device)
    n_params = count_trainable_params(model)

    batch_size = int(mlp_train_cfg["batch_size"])
    max_epochs = int(mlp_train_cfg["max_epochs"])
    patience = int(mlp_train_cfg["patience"])
    threshold = float(mlp_train_cfg["threshold"])
    weight_decay = float(mlp_train_cfg.get("weight_decay", 0.0))
    lr = float(mlp_arch_cfg["lr"])

    loader_gen = torch.Generator()
    loader_gen.manual_seed(seed_int)
    train_ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=loader_gen)

    X_val_t = torch.from_numpy(X_va).to(torch_device)
    y_val_t = torch.from_numpy(y_va).to(torch_device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    epochs_no_improve = 0
    epochs_run = 0

    _sync_cuda_if_needed(device)
    t0 = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        epochs_run = epoch
        model.train()
        for xb, yb in train_loader:
            xb_d = xb.to(torch_device)
            yb_d = yb.to(torch_device)
            optimizer.zero_grad()
            logits = model(xb_d)
            loss = criterion(logits, yb_d)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch}.")
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_t)
            val_loss = float(criterion(val_logits, y_val_t).item())
        if not np.isfinite(val_loss):
            raise RuntimeError(f"Non-finite validation loss at epoch {epoch}.")

        if val_loss < best_val_loss - 1e-12:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= patience:
            break

    model.load_state_dict(best_state)
    model.eval()
    _sync_cuda_if_needed(device)
    train_time = time.perf_counter() - t0

    val_metrics = evaluate_model(
        model=model,
        X=X_va,
        y=y_val,
        model_family="mlp",
        device=device,
        threshold=threshold,
        labels=labels,
        zero_division=zero_division,
    )
    return ModelFitResult(
        model_id=model_id,
        model=model,
        val_accuracy=float(val_metrics["accuracy"]),
        val_macro_f1=float(val_metrics["macro_f1"]),
        val_roc_auc=val_metrics["roc_auc"],
        val_loss=float(best_val_loss),
        train_time=float(train_time),
        epochs_run=int(epochs_run),
        best_epoch=int(best_epoch),
        n_params=int(n_params),
        model_seed=seed_int,
        device=device,
    )


def train_xgboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    xgb_cfg: dict[str, Any],
    model_seed: int,
    device: str = "cpu",
    threshold: float = 0.5,
    labels: Sequence[int] = (0, 1),
    zero_division: float = 0.0,
) -> ModelFitResult:
    """Train XGBoost binary classifier on training split and evaluate validation split only."""
    X_tr = np.asarray(X_train, dtype=np.float64)
    y_tr = np.asarray(y_train, dtype=np.int64)
    X_va = np.asarray(X_val, dtype=np.float64)
    y_va = np.asarray(y_val, dtype=np.int64)

    params: dict[str, Any] = {
        "n_estimators": int(xgb_cfg["n_estimators"]),
        "max_depth": int(xgb_cfg["max_depth"]),
        "learning_rate": float(xgb_cfg["learning_rate"]),
        "tree_method": str(xgb_cfg.get("tree_method", "hist")),
        "eval_metric": str(xgb_cfg.get("eval_metric", "logloss")),
        "n_jobs": int(xgb_cfg.get("n_jobs", 4)),
        "random_state": int(model_seed),
        "device": "cuda" if device.startswith("cuda") else "cpu",
    }
    if "subsample" in xgb_cfg:
        params["subsample"] = float(xgb_cfg["subsample"])
    if "colsample_bytree" in xgb_cfg:
        params["colsample_bytree"] = float(xgb_cfg["colsample_bytree"])

    clf = xgb.XGBClassifier(**params)
    t0 = time.perf_counter()
    clf.fit(X_tr, y_tr)
    train_time = time.perf_counter() - t0

    val_prob = np.asarray(clf.predict_proba(X_va)[:, 1], dtype=np.float64)
    val_metrics = compute_predictive_metrics(
        y_true=y_va,
        y_prob=val_prob,
        threshold=threshold,
        labels=labels,
        zero_division=zero_division,
    )
    val_loss = float(log_loss(y_va, np.clip(val_prob, 1e-15, 1.0 - 1e-15), labels=list(labels)))

    return ModelFitResult(
        model_id="xgboost",
        model=clf,
        val_accuracy=float(val_metrics["accuracy"]),
        val_macro_f1=float(val_metrics["macro_f1"]),
        val_roc_auc=val_metrics["roc_auc"],
        val_loss=val_loss,
        train_time=float(train_time),
        epochs_run=None,
        best_epoch=None,
        n_params=None,
        model_seed=int(model_seed),
        device=device,
    )
