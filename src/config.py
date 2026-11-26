"""Configuration loading, validation, deterministic seed derivation, and environment metadata."""

from __future__ import annotations

import ctypes
import hashlib
import importlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import yaml

CANONICAL_MODELS: tuple[str, ...] = ("xgboost", "mlp", "rf_filter", "random_selection")
MLP_FAMILY_MODELS: frozenset[str] = frozenset({"mlp", "rf_filter", "random_selection"})
VALID_EXPERIMENTS: frozenset[str] = frozenset({"E1", "E2"})
VALID_CONDITIONS: frozenset[str] = frozenset({"N0", "N25", "N50", "N100"})
VALID_NOISE_SPLITS: frozenset[str] = frozenset({"train", "val", "test"})
VALID_SELECTORS: frozenset[str] = frozenset({"rf_filter", "random_selection"})
REQUIRED_TOP_KEYS: tuple[str, ...] = (
    "frozen",
    "protocol_version",
    "seed_scheme_version",
    "datasets",
    "split",
    "preprocessing",
    "noise",
    "selection",
    "seeds",
    "models",
    "evaluation",
    "paths",
    "execution",
)


def _is_relative_repo_path(path_value: str) -> bool:
    """Reject Windows/POSIX absolute paths, drive letters, UNC paths, and parent escapes."""
    if not isinstance(path_value, str) or not path_value.strip():
        return False
    if path_value.startswith(("/", "\\", "~")):
        return False
    if PureWindowsPath(path_value).is_absolute() or PurePosixPath(path_value).is_absolute():
        return False
    if len(path_value) >= 2 and path_value[1] == ":":
        return False
    if ".." in Path(path_value).parts:
        return False
    return True


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load YAML experiment configuration using UTF-8 encoding and validate its contract."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError("Configuration root must be a YAML mapping.")
    validate_config(cfg)
    return cfg


def validate_config(cfg: dict[str, Any]) -> None:
    """Validate protocol invariants, relative paths, and tuning candidate structure."""
    missing = [key for key in REQUIRED_TOP_KEYS if key not in cfg]
    if missing:
        raise ValueError(f"Missing required config keys: {missing}")

    if not isinstance(cfg["frozen"], bool):
        raise ValueError("'frozen' must be a boolean.")

    split = cfg["split"]
    frac_sum = float(split["train_frac"]) + float(split["val_frac"]) + float(split["test_frac"])
    if abs(frac_sum - 1.0) > 1e-9:
        raise ValueError(f"Split fractions must sum to 1.0, got {frac_sum}")
    if int(split["train_cap"]) <= 0:
        raise ValueError("'split.train_cap' must be positive.")

    noise_levels = cfg["noise"].get("levels", {})
    if set(noise_levels.keys()) != set(VALID_CONDITIONS):
        raise ValueError(f"Noise levels must match {sorted(VALID_CONDITIONS)}, got {list(noise_levels.keys())}")

    models = cfg["models"]
    if tuple(models.get("canonical_ids", [])) != CANONICAL_MODELS:
        raise ValueError(f"'models.canonical_ids' must equal {list(CANONICAL_MODELS)}")

    for grid_key in ("xgboost_candidates", "mlp_candidates"):
        candidates = models.get(grid_key, [])
        if not isinstance(candidates, list) or not (1 <= len(candidates) <= 5):
            raise ValueError(f"'{grid_key}' must contain between 1 and 5 candidates.")
        seen_ids: set[str] = set()
        for idx, cand in enumerate(candidates):
            cid = cand.get("candidate_id") if isinstance(cand, dict) else None
            if not isinstance(cid, str) or not cid.strip():
                raise ValueError(f"Candidate #{idx} in '{grid_key}' requires a non-empty 'candidate_id'.")
            if cid in seen_ids:
                raise ValueError(f"Duplicate candidate_id '{cid}' in '{grid_key}'.")
            seen_ids.add(cid)

    repeat_seeds = cfg["seeds"].get("repeat_seeds", [])
    if not repeat_seeds or len(repeat_seeds) != len(set(repeat_seeds)):
        raise ValueError("'seeds.repeat_seeds' must be a non-empty list of unique integers.")
    if cfg["seeds"].get("model_seed_scope") != "dataset_repeat_family":
        raise ValueError("'seeds.model_seed_scope' must be 'dataset_repeat_family' per Amendment A3.")

    for path_key, path_val in cfg["paths"].items():
        if not _is_relative_repo_path(path_val):
            raise ValueError(f"Path '{path_key}' must be relative to repo root, got: {path_val!r}")


def derive_seed(*parts: str | int, scheme_version: str = "v1") -> int:
    """Derive a deterministic 31-bit non-negative integer seed via SHA-256 (never Python hash())."""
    payload = "|".join([scheme_version, *(str(p) for p in parts)]).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:4], "big") % (2**31 - 1)


def derive_noise_seeds(
    dataset: str,
    repeat_seed: int,
    scheme_version: str = "v1",
) -> dict[str, int]:
    """Derive independent deterministic noise RNG seeds per split (train/val/test)."""
    return {
        split_name: derive_seed(dataset, int(repeat_seed), "noise", split_name, scheme_version=scheme_version)
        for split_name in ("train", "val", "test")
    }


def derive_model_seed(
    dataset: str,
    repeat_seed: int,
    model_id: str,
    scheme_version: str = "v1",
) -> int:
    """Derive model seed strictly from (dataset, repeat_seed, model_family) per Amendment A3.

    M2 ('mlp'), M3 ('rf_filter'), and M4 ('random_selection') share the 'mlp' family seed
    within the same (dataset, repeat_seed), independent of experiment and noise condition.
    """
    if model_id == "xgboost":
        model_family = "xgboost"
    elif model_id in MLP_FAMILY_MODELS:
        model_family = "mlp"
    else:
        raise ValueError(f"Unknown model_id {model_id!r}; expected one of {CANONICAL_MODELS}")
    return derive_seed(dataset, int(repeat_seed), "model", model_family, scheme_version=scheme_version)


def derive_selector_seed(
    dataset: str,
    repeat_seed: int,
    experiment: str,
    condition: str,
    selector_id: str,
    scheme_version: str = "v1",
) -> int:
    """Derive deterministic selector RNG seed per (dataset, repeat_seed, experiment, condition, selector)."""
    if experiment not in VALID_EXPERIMENTS:
        raise ValueError(f"Invalid experiment {experiment!r}; expected E1 or E2.")
    if condition not in VALID_CONDITIONS:
        raise ValueError(f"Invalid condition {condition!r}; expected one of {sorted(VALID_CONDITIONS)}.")
    if selector_id not in VALID_SELECTORS:
        raise ValueError(f"Invalid selector_id {selector_id!r}; expected one of {sorted(VALID_SELECTORS)}.")
    return derive_seed(
        dataset,
        int(repeat_seed),
        "selector",
        experiment,
        condition,
        selector_id,
        scheme_version=scheme_version,
    )


def compute_config_sha256(cfg: dict[str, Any]) -> str:
    """Compute canonical SHA-256 digest of a validated configuration mapping."""
    canonical = json.dumps(cfg, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _get_total_ram_gb() -> float | None:
    """Best-effort physical RAM query without requiring extra third-party dependencies."""
    if sys.platform == "win32":
        try:
            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(stat.ullTotalPhys / (1024**3), 2)
        except Exception:
            return None
    if hasattr(os, "sysconf"):
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            return round((pages * page_size) / (1024**3), 2)
        except Exception:
            return None
    return None


def _get_git_state(repo_root: Path | None = None) -> dict[str, Any]:
    """Read current Git HEAD commit and dirty flag gracefully (handles unborn HEAD)."""
    cwd = str(repo_root or Path.cwd())
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
        )
        commit = head.stdout.strip() if head.returncode == 0 else "unborn"
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
        )
        dirty = bool(status.stdout.strip()) if status.returncode == 0 else True
        return {"git_commit": commit, "git_dirty": dirty}
    except Exception:
        return {"git_commit": "unavailable", "git_dirty": True}


def collect_environment_metadata(
    device: str = "cpu",
    cpu_threads: int | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Capture hardware, OS, Python, package versions, and Git state for provenance."""
    pkg_versions: dict[str, str | None] = {}
    for mod_name in ("numpy", "pandas", "sklearn", "scipy", "xgboost", "torch", "yaml", "matplotlib", "seaborn", "pytest"):
        try:
            mod = importlib.import_module(mod_name)
            pkg_versions[mod_name] = getattr(mod, "__version__", "installed")
        except ImportError:
            pkg_versions[mod_name] = None

    cuda_available = False
    cuda_device_name: str | None = None
    if pkg_versions.get("torch") is not None:
        torch = importlib.import_module("torch")
        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            cuda_device_name = torch.cuda.get_device_name(0)

    git_state = _get_git_state(repo_root=repo_root)
    env_core = {
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "machine": platform.machine(),
        "cpu_logical_count": os.cpu_count(),
        "ram_gb": _get_total_ram_gb(),
        "device": device,
        "cpu_threads": cpu_threads,
        "cuda_available": cuda_available,
        "cuda_device_name": cuda_device_name,
        "packages": pkg_versions,
    }
    env_digest = hashlib.sha256(
        json.dumps(env_core, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:12]
    return {
        "environment_id": f"env_{env_digest}",
        **env_core,
        **git_state,
    }
