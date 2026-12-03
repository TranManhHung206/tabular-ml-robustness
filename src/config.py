"""Configuration loading, validation, deterministic seed derivation, and environment metadata."""

from __future__ import annotations

import copy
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


def compute_canonical_hash(payload: dict[str, Any], length: int = 12) -> str:
    """Compute deterministic truncated SHA-256 hex digest over canonical JSON."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:length]


def compute_effective_model_config_hash(
    model_id: str,
    model_cfg: dict[str, Any],
    mlp_train_cfg: dict[str, Any] | None = None,
) -> str:
    """Hash effective model hyperparameters (excluding transient label fields)."""
    effective_params = {k: v for k, v in model_cfg.items() if k != "candidate_id"}
    payload: dict[str, Any] = {
        "model_id": model_id,
        "params": effective_params,
    }
    if mlp_train_cfg is not None:
        payload["mlp_training"] = dict(mlp_train_cfg)
    return compute_canonical_hash(payload, length=12)


def compute_scientific_cell_key(
    experiment: str,
    dataset: str,
    dataset_snapshot_id: str,
    condition: str,
    model: str,
    repeat_seed: int,
    split_id: str,
    config_id: str,
) -> str:
    """Compute Level-1 scientific cell identity key (independent of environment/phase)."""
    payload = {
        "experiment": experiment,
        "dataset": dataset,
        "dataset_snapshot_id": dataset_snapshot_id,
        "condition": condition,
        "model": model,
        "repeat_seed": int(repeat_seed),
        "split_id": split_id,
        "config_id": config_id,
    }
    return f"cell_{compute_canonical_hash(payload, length=12)}"


def compute_tuning_identity_key(
    dataset: str,
    dataset_snapshot_id: str,
    split_id: str,
    model: str,
    candidate_id: str,
    effective_model_config_hash: str,
    tuning_seed: int,
    config_id: str,
) -> str:
    """Compute collision-free tuning candidate identity key (Amendment A2)."""
    payload = {
        "phase": "tuning",
        "dataset": dataset,
        "dataset_snapshot_id": dataset_snapshot_id,
        "split_id": split_id,
        "model": model,
        "candidate_id": candidate_id,
        "effective_model_config_hash": effective_model_config_hash,
        "tuning_seed": int(tuning_seed),
        "config_id": config_id,
    }
    return f"tune_{compute_canonical_hash(payload, length=12)}"


def compute_execution_key(
    identity_key: str,
    phase: str,
    git_commit: str,
    environment_id: str,
    device: str,
    cpu_threads: int,
) -> str:
    """Compute Level-2 execution identity key including phase, commit, environment, and threads."""
    payload = {
        "identity_key": identity_key,
        "phase": phase,
        "git_commit": git_commit,
        "environment_id": environment_id,
        "device": device,
        "cpu_threads": int(cpu_threads),
    }
    return f"exec_{compute_canonical_hash(payload, length=12)}"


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


def generate_freeze_manifest(
    cfg: dict[str, Any],
    approved_tier: str,
    approved_datasets: list[str],
    approved_seeds: list[int],
    approved_environments: list[str],
    decisions_approval_ref: str,
    approved_by_human: str,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Build post-commit freeze manifest referencing clean committed Git HEAD (A1, A4)."""
    if not cfg.get("frozen", False):
        raise ValueError("Cannot generate freeze manifest when cfg['frozen'] is False.")
    if not approved_by_human.strip() or approved_by_human.strip().upper() in ("PENDING", "TODO", "AUTO"):
        raise ValueError("approved_by_human must name the Technical Lead authorizing the freeze.")
    if not decisions_approval_ref.strip() or decisions_approval_ref.strip().upper() == "PENDING":
        raise ValueError("decisions_approval_ref must point to an approved entry in DECISIONS.md.")
    if not approved_environments:
        raise ValueError("approved_environments must contain at least one environment_id (A4).")

    git_state = _get_git_state(repo_root=repo_root)
    if git_state["git_commit"] in ("unborn", "unavailable"):
        raise ValueError(f"Cannot freeze without a committed Git HEAD (got {git_state['git_commit']!r}).")
    if git_state["git_dirty"]:
        raise ValueError(
            "Tracked Git tree is dirty. Commit code, DECISIONS.md, and frozen config BEFORE creating freeze manifest (A1)."
        )

    manifests_dir = Path(cfg["paths"]["manifests_dir"])
    if repo_root is not None and not manifests_dir.is_absolute():
        manifests_dir = Path(repo_root) / manifests_dir

    from src.data import validate_split_manifest

    dataset_snapshots: dict[str, str] = {}
    split_ids: dict[str, str] = {}
    selected_models = cfg["models"].get("selected", {})
    for ds in approved_datasets:
        if ds not in selected_models or "xgboost" not in selected_models[ds] or "mlp" not in selected_models[ds]:
            raise ValueError(f"Frozen config missing selected xgboost/mlp hyperparameters for dataset {ds!r}.")
        split_path = manifests_dir / f"split_{ds}.json"
        if not split_path.exists():
            raise FileNotFoundError(f"Missing split manifest for {ds!r}: {split_path}")
        with split_path.open("r", encoding="utf-8") as f:
            sp = json.load(f)
        verified_sp = validate_split_manifest(
            sp,
            expected_dataset=ds,
            require_snapshot_metadata=True,
            split_path_label=str(split_path),
        )
        dataset_snapshots[ds] = str(sp.get("processed_snapshot_sha256", sp.get("snapshot_sha256")))
        split_ids[ds] = str(verified_sp["split_id"])

    config_sha256 = compute_config_sha256(cfg)
    return {
        "manifest_version": "1.0",
        "config_id": f"cfg_{config_sha256[:12]}",
        "config_sha256": config_sha256,
        "approved_tier": approved_tier,
        "approved_datasets": list(approved_datasets),
        "approved_seeds": [int(s) for s in approved_seeds],
        "approved_environments": list(approved_environments),
        "dataset_snapshots": dataset_snapshots,
        "split_ids": split_ids,
        "git_commit": git_state["git_commit"],
        "decisions_approval_ref": decisions_approval_ref,
        "approved_by_human": approved_by_human,
    }


def validate_freeze_manifest(
    manifest_path: Path,
    cfg: dict[str, Any],
    requested_datasets: list[str],
    requested_seeds: list[int],
    env_meta: dict[str, Any],
    repo_root: Path | None = None,
    out_verified_splits: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Fail-closed validation of freeze manifest, clean source tree, config, splits, and environment (A1, A4, F1)."""
    from src.data import validate_split_manifest

    if not manifest_path.exists():
        raise FileNotFoundError(f"Freeze manifest not found: {manifest_path}")
    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    if not cfg.get("frozen", False):
        raise ValueError("Configuration has frozen=False; final evaluation is blocked.")

    expected_sha = compute_config_sha256(cfg)
    if manifest.get("config_sha256") != expected_sha:
        raise ValueError("Freeze manifest config_sha256 does not match current config.")

    approver = str(manifest.get("approved_by_human", "")).strip()
    ref = str(manifest.get("decisions_approval_ref", "")).strip()
    if not approver or approver.upper() in ("PENDING", "TODO", "AUTO") or not ref or ref.upper() == "PENDING":
        raise ValueError("Freeze manifest lacks valid human approval metadata.")

    git_state = _get_git_state(repo_root=repo_root)
    if git_state["git_dirty"]:
        raise ValueError("Tracked working tree is dirty; final evaluation refuses dirty source tree (A1).")
    if manifest.get("git_commit") != git_state["git_commit"]:
        raise ValueError(
            f"Git commit mismatch: manifest={manifest.get('git_commit')}, HEAD={git_state['git_commit']}."
        )

    approved_envs = set(manifest.get("approved_environments", []))
    if env_meta.get("environment_id") not in approved_envs:
        raise ValueError(
            f"Current environment {env_meta.get('environment_id')!r} is not in manifest approved_environments {sorted(approved_envs)} (A4)."
        )

    approved_ds = set(manifest.get("approved_datasets", []))
    unknown_ds = [d for d in requested_datasets if d not in approved_ds]
    if unknown_ds:
        raise ValueError(f"Requested datasets {unknown_ds} outside approved_datasets {sorted(approved_ds)}.")

    approved_seeds = set(int(s) for s in manifest.get("approved_seeds", []))
    unknown_seeds = [int(s) for s in requested_seeds if int(s) not in approved_seeds]
    if unknown_seeds:
        raise ValueError(f"Requested seeds {unknown_seeds} outside approved_seeds {sorted(approved_seeds)}.")

    manifests_dir = Path(cfg["paths"]["manifests_dir"])
    if repo_root is not None and not manifests_dir.is_absolute():
        manifests_dir = Path(repo_root) / manifests_dir
    for ds in requested_datasets:
        split_path = manifests_dir / f"split_{ds}.json"
        if not split_path.exists():
            raise FileNotFoundError(f"Missing split manifest for approved dataset {ds!r}: {split_path}")
        with split_path.open("r", encoding="utf-8") as f:
            sp = json.load(f)
        expected_snap = manifest.get("dataset_snapshots", {}).get(ds)
        expected_sid = manifest.get("split_ids", {}).get(ds)
        snap = str(sp.get("processed_snapshot_sha256", sp.get("snapshot_sha256")))
        if expected_snap != snap:
            raise ValueError(f"Dataset snapshot mismatch for {ds!r} against freeze manifest.")
        if expected_sid != str(sp.get("split_id")):
            raise ValueError(f"Split ID mismatch for {ds!r} against freeze manifest.")
        validate_split_manifest(
            sp,
            expected_dataset=ds,
            expected_processed_snapshot_sha256=str(expected_snap) if expected_snap is not None else None,
            expected_split_id=str(expected_sid) if expected_sid is not None else None,
            require_snapshot_metadata=True,
            split_path_label=str(split_path),
        )
        if out_verified_splits is not None:
            out_verified_splits[ds] = copy.deepcopy(sp)

    return manifest
