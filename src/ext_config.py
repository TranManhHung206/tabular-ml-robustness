"""Extension configuration contracts (EA1), path isolation (EV1.1), identities (EV1.3), block freeze (EV1.5), and core SHA-256 inventory (EA6)."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import numpy as np
import yaml

from src.config import (
    _get_git_state,
    compute_canonical_hash,
    compute_config_sha256,
    compute_effective_model_config_hash,
    derive_noise_seeds,
    derive_seed,
)
from src.metrics import compute_selection_diagnostics

VALID_EXTENSION_BLOCKS: frozenset[str] = frozenset({"a", "e3", "e4"})
FORBIDDEN_CORE_TARGETS: tuple[str, ...] = (
    "configs/experiment.yaml",
    "DECISIONS.md",
    "results/manifests",
    "results/raw",
    "results/tuning",
    "results/pilot",
    "results/summary",
    "results/figures",
    "results/selected_features",
    "results/handoff",
    "results/logs",
)
DEFAULT_EXTERNAL_CORE_BACKUP_FILENAME = "CS114_ML_Experiment_Handoff_Tier3_cfg_9a46b8673984.zip"
_AUTO_EXTERNAL_BACKUP: Any = object()


def resolve_default_external_core_backup(repo_root: Path | None = None) -> Path | None:
    """Resolve optional sibling/env core backup ZIP path without hardcoding personal host paths."""
    env_override = os.environ.get("CS114_CORE_BACKUP_ZIP", "").strip()
    if env_override:
        return Path(env_override)
    root = (repo_root or Path.cwd()).resolve()
    candidate = root.parent / f"{root.name}_core_backup" / DEFAULT_EXTERNAL_CORE_BACKUP_FILENAME
    return candidate if candidate.exists() else None


def _has_reparse_or_link(path: Path) -> bool:
    """Check whether an existing path component is a symlink or Windows junction."""
    if path.is_symlink():
        return True
    is_junction = getattr(os.path, "isjunction", None)
    if is_junction is not None and is_junction(path):
        return True
    return False


def _is_relative_clean_string(path_value: str) -> bool:
    if not isinstance(path_value, str) or not path_value.strip():
        return False
    if path_value.startswith(("/", "\\", "~")):
        return False
    if PureWindowsPath(path_value).is_absolute() or PurePosixPath(path_value).is_absolute():
        return False
    if ":" in path_value:
        return False
    if ".." in Path(path_value).parts:
        return False
    return True


def resolve_safe_extension_path(
    target_path: str | Path,
    allowed_root: str | Path,
    repo_root: Path | None = None,
) -> Path:
    """Resolve and guard an extension output path against core overwrites, traversal, symlinks, and junctions (EV1.1)."""
    root = (repo_root or Path.cwd()).resolve()
    target_str = str(target_path)
    allowed_str = str(allowed_root)

    if not _is_relative_clean_string(target_str):
        raise ValueError(f"Unsafe extension target path (must be relative without '..' or drive): {target_str!r}")
    if not _is_relative_clean_string(allowed_str):
        raise ValueError(f"Unsafe allowed_root path: {allowed_str!r}")

    target_rel = Path(target_str)
    allowed_rel = Path(allowed_str)

    # Check every existing ancestor and target for symlinks/junctions BEFORE resolving (works even if leaf does not exist).
    for base_rel in (allowed_rel, target_rel):
        cur = root
        for part in base_rel.parts:
            cur = cur / part
            if cur.exists() or cur.is_symlink():
                if _has_reparse_or_link(cur):
                    raise ValueError(f"Refusing symlink/junction in extension path hierarchy: {cur}")

    resolved_root = root.resolve()
    resolved_allowed = (root / allowed_rel).resolve()
    try:
        resolved_allowed.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError(f"Allowed root escapes repository root: {resolved_allowed}") from exc

    # Explicitly reject core files/directories before containment check.
    for core_rel in FORBIDDEN_CORE_TARGETS:
        core_abs = (root / core_rel).resolve()
        candidate_abs = (root / target_rel).resolve()
        if candidate_abs == core_abs:
            raise ValueError(f"Refusing write target pointing at immutable core artifact path: {target_str!r}")
        try:
            candidate_abs.relative_to(core_abs)
            raise ValueError(f"Refusing write target inside immutable core directory {core_rel!r}: {target_str!r}")
        except ValueError as rel_exc:
            if "Refusing write target" in str(rel_exc):
                raise

    resolved_target = (root / target_rel).resolve()
    try:
        resolved_target.relative_to(resolved_allowed)
    except ValueError as exc:
        raise ValueError(
            f"Extension target path {target_str!r} escapes allowed root {allowed_str!r} -> {resolved_target}"
        ) from exc

    return resolved_target


def validate_extension_config(cfg: dict[str, Any], repo_root: Path | None = None) -> None:
    """Validate isolated extension block configuration contract (EA1, EV1.1)."""
    if not isinstance(cfg, dict):
        raise ValueError("Extension config root must be a YAML mapping.")
    if cfg.get("study") != "extended":
        raise ValueError(f"Extension config requires study='extended', got {cfg.get('study')!r}.")
    block = cfg.get("study_block")
    if block not in VALID_EXTENSION_BLOCKS:
        raise ValueError(f"Invalid study_block {block!r}; expected one of {sorted(VALID_EXTENSION_BLOCKS)}.")
    if not isinstance(cfg.get("frozen"), bool):
        raise ValueError("Extension config 'frozen' must be a boolean.")

    core_ref = cfg.get("core_reference")
    if not isinstance(core_ref, dict) or not core_ref.get("expected_core_config_sha256"):
        raise ValueError("Extension config missing 'core_reference.expected_core_config_sha256'.")

    paths = cfg.get("paths")
    if not isinstance(paths, dict) or "output_root" not in paths:
        raise ValueError("Extension config missing 'paths.output_root'.")

    expected_block_root = f"results/extended/{block}"
    output_root = str(paths["output_root"])
    if Path(output_root).as_posix() != expected_block_root:
        raise ValueError(f"Block {block!r} output_root must equal {expected_block_root!r}, got {output_root!r}.")

    # Guard every path except read-only data_cache (which must still be relative & symlink-safe inside data/cache).
    for key, val in paths.items():
        if not _is_relative_clean_string(str(val)):
            raise ValueError(f"Extension path {key!r} must be relative without '..': {val!r}")
        if key == "data_cache":
            resolve_safe_extension_path(val, "data/cache", repo_root=repo_root)
        else:
            resolve_safe_extension_path(val, expected_block_root, repo_root=repo_root)

    if int(cfg.get("execution", {}).get("cpu_threads", 0)) <= 0:
        raise ValueError("'execution.cpu_threads' must be positive.")


def load_extension_config(config_path: str | Path, repo_root: Path | None = None) -> dict[str, Any]:
    """Load and validate an isolated extension block YAML config."""
    path = Path(config_path)
    if repo_root is not None and not path.is_absolute():
        path = repo_root / path
    if not path.exists():
        raise FileNotFoundError(f"Extension config not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    validate_extension_config(cfg, repo_root=repo_root)
    return cfg


def derive_e3_extra_noise_seed(
    dataset: str,
    repeat_seed: int,
    domain: str = "E3_train_extra_v1",
    scheme_version: str = "v1",
) -> int:
    """Derive deterministic domain-separated noise RNG seed for E3 extra rows (train_full \\ S10)."""
    extra_seed = derive_seed(dataset, int(repeat_seed), "noise", domain, scheme_version=scheme_version)
    core_seeds = derive_noise_seeds(dataset, int(repeat_seed), scheme_version=scheme_version)
    if extra_seed in set(core_seeds.values()):
        raise AssertionError(
            f"Domain-separated seed collision between {domain!r} and core split noise seeds for {(dataset, repeat_seed)}."
        )
    return extra_seed


def compute_ext_scientific_cell_key(
    study_block: str,
    dataset: str,
    dataset_snapshot_id: str,
    parent_split_id: str,
    subset_id: str,
    n_train: int,
    experiment: str,
    condition: str,
    actual_dn: int,
    model: str,
    selector: str,
    k_effective: int,
    repeat_seed: int,
    config_id: str,
    noise_scheme_version: str = "v1",
) -> str:
    """Compute collision-free Level-1 scientific identity key for Extended Study (EV1.3)."""
    payload = {
        "study": "extended",
        "study_block": study_block,
        "dataset": dataset,
        "dataset_snapshot_id": dataset_snapshot_id,
        "parent_split_id": parent_split_id,
        "subset_id": subset_id,
        "n_train": int(n_train),
        "experiment": experiment,
        "condition": condition,
        "actual_dn": int(actual_dn),
        "model": model,
        "selector": selector,
        "k_effective": int(k_effective),
        "repeat_seed": int(repeat_seed),
        "config_id": config_id,
        "noise_scheme_version": noise_scheme_version,
    }
    return f"extcell_{compute_canonical_hash(payload, length=12)}"


def compute_ext_tuning_identity_key(
    study_block: str,
    dataset: str,
    dataset_snapshot_id: str,
    parent_split_id: str,
    model: str,
    candidate_id: str,
    effective_model_config_hash: str,
    tuning_seed: int,
    config_id: str,
) -> str:
    """Compute collision-free tuning candidate key for Extended Study (EV1.3)."""
    payload = {
        "study": "extended",
        "phase": "tuning",
        "study_block": study_block,
        "dataset": dataset,
        "dataset_snapshot_id": dataset_snapshot_id,
        "parent_split_id": parent_split_id,
        "model": model,
        "candidate_id": candidate_id,
        "effective_model_config_hash": effective_model_config_hash,
        "tuning_seed": int(tuning_seed),
        "config_id": config_id,
    }
    return f"exttune_{compute_canonical_hash(payload, length=12)}"


def compute_ext_execution_key(
    identity_key: str,
    study_block: str,
    phase: str,
    git_commit: str,
    environment_id: str,
    device: str,
    cpu_threads: int,
) -> str:
    """Compute collision-free Level-2 execution identity key for Extended Study (EV1.3)."""
    payload = {
        "study": "extended",
        "study_block": study_block,
        "identity_key": identity_key,
        "phase": phase,
        "git_commit": git_commit,
        "environment_id": environment_id,
        "device": device,
        "cpu_threads": int(cpu_threads),
    }
    return f"extexec_{compute_canonical_hash(payload, length=12)}"


def generate_extension_freeze_manifest(
    cfg: dict[str, Any],
    approved_environments: list[str],
    decisions_approval_ref: str,
    approved_by_human: str,
    dependency_fingerprints: dict[str, Any],
    scope_payload: dict[str, Any],
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Build post-commit block-scoped freeze manifest for Extended Study (EA1, EV1.5)."""
    validate_extension_config(cfg, repo_root=repo_root)
    block = str(cfg["study_block"])
    if not cfg.get("frozen", False):
        raise ValueError(f"Cannot freeze extension block {block!r} when cfg['frozen'] is False.")
    if block == "a":
        selected = cfg.get("models", {}).get("selected", {})
        for ds in cfg.get("datasets", {}):
            ds_sel = selected.get(ds) if isinstance(selected, dict) else None
            if (
                not isinstance(ds_sel, dict)
                or not isinstance(ds_sel.get("xgboost"), dict)
                or not ds_sel["xgboost"]
                or not isinstance(ds_sel.get("mlp"), dict)
                or not ds_sel["mlp"]
            ):
                raise ValueError(
                    f"Block 'a' freeze requires non-empty selected xgboost/mlp hyperparameter dicts for {ds!r}."
                )
    if not approved_by_human.strip() or approved_by_human.strip().upper() in ("PENDING", "TODO", "AUTO"):
        raise ValueError("approved_by_human must name the Technical Lead authorizing this block freeze.")
    if not decisions_approval_ref.strip() or decisions_approval_ref.strip().upper() == "PENDING":
        raise ValueError("decisions_approval_ref must point to an approved entry in docs/EXTENSION_DECISIONS.md.")
    if not approved_environments:
        raise ValueError("approved_environments must contain at least one environment_id.")
    if not isinstance(dependency_fingerprints, dict) or not dependency_fingerprints:
        raise ValueError("dependency_fingerprints cannot be empty.")
    if not isinstance(scope_payload, dict) or not scope_payload:
        raise ValueError("scope_payload cannot be empty.")

    git_state = _get_git_state(repo_root=repo_root)
    if git_state["git_commit"] in ("unborn", "unavailable"):
        raise ValueError(f"Cannot freeze without committed Git HEAD (got {git_state['git_commit']!r}).")
    if git_state["git_dirty"]:
        raise ValueError(
            "Tracked/untracked Git tree is dirty. Commit approved extension files BEFORE generating block freeze manifest."
        )

    config_sha256 = compute_config_sha256(cfg)
    return {
        "manifest_kind": "extension_block_freeze",
        "manifest_version": "1.0",
        "study": "extended",
        "study_block": block,
        "config_id": f"extcfg_{block}_{config_sha256[:12]}",
        "config_sha256": config_sha256,
        "approved_environments": list(approved_environments),
        "scope": scope_payload,
        "dependency_fingerprints": dependency_fingerprints,
        "core_expected_config_sha256": cfg["core_reference"]["expected_core_config_sha256"],
        "git_commit": git_state["git_commit"],
        "decisions_approval_ref": decisions_approval_ref,
        "approved_by_human": approved_by_human,
    }


def validate_extension_freeze_manifest(
    manifest_path: Path,
    cfg: dict[str, Any],
    requested_block: str,
    requested_scope: dict[str, Any],
    env_meta: dict[str, Any],
    mode: str = "live",
    expected_dependency_fingerprints: dict[str, Any] | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Validate block-scoped extension freeze manifest in 'live' execution or 'historical' verification mode (EA1, EV1.5)."""
    if mode not in ("live", "historical"):
        raise ValueError(f"Invalid validation mode {mode!r}; expected 'live' or 'historical'.")
    validate_extension_config(cfg, repo_root=repo_root)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Extension freeze manifest not found: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in extension freeze manifest {manifest_path}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ValueError("Invalid extension freeze manifest JSON structure.")

    if manifest.get("manifest_kind") != "extension_block_freeze":
        raise ValueError(
            f"Refusing non-extension freeze manifest (got manifest_kind={manifest.get('manifest_kind')!r}). Core manifest cannot authorize extension."
        )
    if manifest.get("study_block") != requested_block or cfg.get("study_block") != requested_block:
        raise ValueError(
            f"Block freeze scope mismatch: manifest={manifest.get('study_block')!r}, cfg={cfg.get('study_block')!r}, requested={requested_block!r}."
        )

    expected_sha = compute_config_sha256(cfg)
    if manifest.get("config_sha256") != expected_sha:
        raise ValueError("Extension freeze manifest config_sha256 does not match loaded block config.")

    approver = str(manifest.get("approved_by_human", "")).strip()
    ref = str(manifest.get("decisions_approval_ref", "")).strip()
    if not approver or approver.upper() in ("PENDING", "TODO", "AUTO") or not ref or ref.upper() == "PENDING":
        raise ValueError("Extension freeze manifest lacks valid human approval metadata.")

    manifest_scope = manifest.get("scope", {})
    for key, req_vals in requested_scope.items():
        if key not in manifest_scope:
            raise ValueError(f"Extension manifest scope missing required key {key!r}.")
        allowed_vals = manifest_scope[key]
        if isinstance(req_vals, (list, tuple, set)):
            if isinstance(allowed_vals, (list, tuple, set)):
                missing = [v for v in req_vals if v not in allowed_vals]
                if missing:
                    raise ValueError(f"Requested {key}={missing} outside approved manifest scope {allowed_vals}.")
            elif req_vals != allowed_vals:
                raise ValueError(f"Requested {key}={req_vals} != approved {allowed_vals}.")
        elif req_vals != allowed_vals:
            raise ValueError(f"Requested {key}={req_vals} != approved {allowed_vals}.")

    if expected_dependency_fingerprints is not None:
        manifest_deps = manifest.get("dependency_fingerprints", {})
        for dep_k, dep_v in expected_dependency_fingerprints.items():
            if manifest_deps.get(dep_k) != dep_v:
                raise ValueError(
                    f"Dependency fingerprint mismatch for {dep_k!r}: expected={dep_v!r}, manifest={manifest_deps.get(dep_k)!r}."
                )

    approved_envs = set(manifest.get("approved_environments", []))
    if not approved_envs:
        raise ValueError("Extension freeze manifest lacks non-empty approved_environments.")

    if mode == "live":
        if env_meta.get("environment_id") not in approved_envs:
            raise ValueError(
                f"Environment {env_meta.get('environment_id')!r} not in approved_environments {sorted(approved_envs)}."
            )
        if not cfg.get("frozen", False):
            raise ValueError(f"Extension block {requested_block!r} has frozen=False; live final execution is blocked.")
        git_state = _get_git_state(repo_root=repo_root)
        if git_state["git_dirty"]:
            raise ValueError("Git working tree is dirty; live final execution refuses uncommitted state.")
        if manifest.get("git_commit") != git_state["git_commit"]:
            raise ValueError(
                f"Live HEAD commit mismatch: manifest={manifest.get('git_commit')}, HEAD={git_state['git_commit']}."
            )

    return manifest


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


CORE_INVENTORY_DIRS: tuple[tuple[str, str], ...] = (
    ("core_raw", "results/raw"),
    ("core_selected_features", "results/selected_features"),
    ("core_manifests", "results/manifests"),
    ("core_tuning", "results/tuning"),
    ("core_pilot", "results/pilot"),
    ("core_summary", "results/summary"),
    ("core_figures", "results/figures"),
    ("core_logs", "results/logs"),
    ("core_handoff", "results/handoff"),
)

CORE_INVENTORY_DIRS_V1_0: tuple[str, ...] = (
    "results/raw",
    "results/selected_features",
    "results/manifests",
    "results/tuning",
    "results/summary",
    "results/figures",
    "results/logs",
    "results/handoff",
)


def build_core_artifact_inventory(
    repo_root: Path | None = None,
    external_backup_path: Path | None | Any = _AUTO_EXTERNAL_BACKUP,
    tracked_dirs: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Compute SHA-256 inventory across all immutable core artifact categories (EA6, EV1.1)."""
    root = (repo_root or Path.cwd()).resolve()
    entries: dict[str, dict[str, Any]] = {}
    dir_filter = set(tracked_dirs) if tracked_dirs is not None else {d for _, d in CORE_INVENTORY_DIRS}

    for cat, rel_file in (
        ("core_config_decisions", "configs/experiment.yaml"),
        ("core_config_decisions", "DECISIONS.md"),
    ):
        fp = root / rel_file
        if fp.exists():
            entries[rel_file] = {
                "category": cat,
                "size_bytes": fp.stat().st_size,
                "sha256": _sha256_file(fp),
            }

    for cat, rel_dir in CORE_INVENTORY_DIRS:
        if rel_dir not in dir_filter:
            continue
        dir_path = root / rel_dir
        if not dir_path.exists():
            continue
        for fp in sorted(dir_path.rglob("*")):
            if fp.is_file():
                rel_key = fp.relative_to(root).as_posix()
                entries[rel_key] = {
                    "category": cat,
                    "size_bytes": fp.stat().st_size,
                    "sha256": _sha256_file(fp),
                }

    resolved_ext: Path | None = (
        resolve_default_external_core_backup(repo_root=root)
        if external_backup_path is _AUTO_EXTERNAL_BACKUP
        else external_backup_path
    )
    external_entry: dict[str, Any] | None = None
    if resolved_ext is not None and resolved_ext.exists():
        external_entry = {
            "path": str(resolved_ext),
            "size_bytes": resolved_ext.stat().st_size,
            "sha256": _sha256_file(resolved_ext),
        }

    version = "1.0" if tracked_dirs == CORE_INVENTORY_DIRS_V1_0 else "1.1"
    return {
        "inventory_version": version,
        "tracked_dirs": sorted(dir_filter),
        "core_file_count": len(entries),
        "files": entries,
        "external_backup": external_entry,
    }


def verify_core_artifact_inventory(
    baseline_path: Path,
    repo_root: Path | None = None,
    external_backup_path: Path | None | Any = _AUTO_EXTERNAL_BACKUP,
) -> dict[str, Any]:
    """Compare live core files & external backup against baseline SHA-256 inventory (EA6, EV1.1)."""
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    if external_backup_path is _AUTO_EXTERNAL_BACKUP:
        ext_arg = resolve_default_external_core_backup(repo_root=repo_root)
        if ext_arg is None and baseline.get("external_backup"):
            ext_arg = Path(baseline["external_backup"]["path"])
    else:
        ext_arg = external_backup_path

    tracked_dirs_raw = baseline.get("tracked_dirs")
    if tracked_dirs_raw is not None:
        tracked_dirs = tuple(str(d) for d in tracked_dirs_raw)
    elif baseline.get("inventory_version") == "1.0":
        tracked_dirs = CORE_INVENTORY_DIRS_V1_0
    else:
        tracked_dirs = None

    current = build_core_artifact_inventory(
        repo_root=repo_root,
        external_backup_path=ext_arg,
        tracked_dirs=tracked_dirs,
    )
    base_files = baseline.get("files", {})
    cur_files = current.get("files", {})

    missing = sorted(k for k in base_files if k not in cur_files)
    added = sorted(k for k in cur_files if k not in base_files)
    modified = sorted(
        k
        for k in base_files
        if k in cur_files and base_files[k]["sha256"] != cur_files[k]["sha256"]
    )

    ext_mismatch = False
    base_ext = baseline.get("external_backup")
    cur_ext = current.get("external_backup")
    if base_ext is not None:
        if cur_ext is None or base_ext["sha256"] != cur_ext["sha256"]:
            ext_mismatch = True

    ok = not missing and not added and not modified and not ext_mismatch
    return {
        "status": "PASS" if ok else "FAIL",
        "inventory_version": baseline.get("inventory_version", "1.0"),
        "baseline_count": len(base_files),
        "current_count": len(cur_files),
        "modified": modified,
        "missing": missing,
        "added_core_files": added,
        "external_backup_ok": not ext_mismatch,
    }


def summarize_extension_block_matrix(cfg: dict[str, Any]) -> dict[str, Any]:
    """Compute exact dry-run fit, RF, alias, source-reference, and fallback budgets per extension block."""
    block = str(cfg["study_block"])
    seeds = [int(s) for s in cfg["seeds"]["repeat_seeds"]]
    n_repeats = len(seeds)

    if block == "a":
        datasets = list(cfg["datasets"].keys())
        n_ds = len(datasets)
        unique_predictors = n_ds * n_repeats * 16
        rf_fits = n_ds * n_repeats * 4
        aliases = n_ds * n_repeats * 4
        max_tuning = n_ds * (
            len(cfg["models"]["xgboost_candidates"]) + len(cfg["models"]["mlp_candidates"])
        )
        return {
            "study": "extended",
            "study_block": "a",
            "datasets": datasets,
            "repeat_seeds": seeds,
            "unique_new_predictor_fits": unique_predictors,
            "new_rf_selector_fits": rf_fits,
            "new_alias_rows": aliases,
            "source_core_references": 0,
            "logical_result_rows_block": unique_predictors + aliases,
            "max_clean_tuning_fits": max_tuning,
            "integrated_e1_e2_5ds_logical_rows": 180 + unique_predictors + aliases,
        }

    if block == "e3":
        datasets = list(cfg["datasets"].keys())
        n_ds = len(datasets)
        sizes = [str(s["label"]) for s in cfg["e3"]["sizes"]]
        new_sizes = [str(s["label"]) for s in cfg["e3"]["sizes"] if not s.get("is_anchor", False)]
        # Each (dataset, new_size, repeat): N0 (xgboost, mlp) + N100 (4 models) = 6 unique fits + 1 RF + 2 N0 aliases
        unique_predictors = n_ds * len(new_sizes) * n_repeats * 6
        rf_fits = n_ds * len(new_sizes) * n_repeats * 1
        new_aliases = n_ds * len(new_sizes) * n_repeats * 2
        anchor_unique = n_ds * 1 * n_repeats * 6
        anchor_aliases = n_ds * 1 * n_repeats * 2
        anchor_refs = anchor_unique + anchor_aliases  # 6 unique + 2 N0 aliases from core 10k E2 N0/N100
        return {
            "study": "extended",
            "study_block": "e3",
            "datasets": datasets,
            "sizes": sizes,
            "new_sizes": new_sizes,
            "repeat_seeds": seeds,
            "unique_new_predictor_fits": unique_predictors,
            "new_rf_selector_fits": rf_fits,
            "new_selected_feature_json": n_ds * len(new_sizes) * n_repeats * 2,
            "new_alias_rows": new_aliases,
            "source_core_unique_references": anchor_unique,
            "source_core_alias_references": anchor_aliases,
            "source_core_references": anchor_refs,
            "logical_result_rows_e3_view": unique_predictors + new_aliases + anchor_refs,
            "new_tuning_fits": 0,
            "benchmark_validation_only_runs": len(cfg["e3"].get("benchmark_validation_only_runs", [])),
            "fallback_if_10k_anchor_fails": {
                "extra_unique_predictor_fits": n_ds * n_repeats * 6,
                "extra_rf_selector_fits": n_ds * n_repeats * 1,
            },
        }

    if block == "e4":
        datasets = list(cfg["datasets"].keys())
        n_ds = len(datasets)
        ratios = [float(r) for r in cfg["e4"]["budget_ratios"]]
        anchor_ratio = float(cfg["e4"]["anchor_budget_ratio"])
        new_ratios = [r for r in ratios if abs(r - anchor_ratio) > 1e-9]
        unique_predictors = n_ds * len(new_ratios) * n_repeats * 2  # rf_filter + random_selection
        anchor_refs = n_ds * n_repeats * 2  # 50% RF + Random from core E2/N100
        mlp_refs = n_ds * n_repeats * 1  # unpruned MLP reference displayed separately
        return {
            "study": "extended",
            "study_block": "e4",
            "datasets": datasets,
            "budget_ratios": ratios,
            "new_budget_ratios": new_ratios,
            "repeat_seeds": seeds,
            "unique_new_predictor_fits": unique_predictors,
            "new_rf_selector_fits": 0,
            "new_selected_feature_json": unique_predictors,
            "source_core_budget_references": anchor_refs,
            "source_core_mlp_references_separate": mlp_refs,
            "logical_budget_rows_e4_view": unique_predictors + anchor_refs,
            "fallback_if_rf_ranking_invalid": {
                "max_extra_rf_selector_fits": n_ds * n_repeats,
                "max_extra_50pct_predictors_if_anchor_invalid": n_ds * n_repeats * 2,
            },
        }

    raise ValueError(f"Unsupported extension block: {block!r}")


def build_block_a_freeze_scope(cfg: dict[str, Any]) -> dict[str, Any]:
    """Build exact approved Block A freeze scope and matrix counts."""
    if cfg.get("study") != "extended" or cfg.get("study_block") != "a":
        raise ValueError(f"Expected Block A config, got study_block={cfg.get('study_block')!r}.")
    summary = summarize_extension_block_matrix(cfg)
    datasets = list(summary["datasets"])
    repeat_seeds = [int(s) for s in summary["repeat_seeds"]]
    # 8 selected-feature JSONs per dataset-repeat: E1 (2) + E2 N25/N50/N100 (6)
    expected_sel_jsons = len(datasets) * len(repeat_seeds) * 8
    return {
        "datasets": datasets,
        "experiments": ["E1", "E2"],
        "conditions": list(cfg["noise"]["levels"].keys()),
        "models": list(cfg["models"]["canonical_ids"]),
        "repeat_seeds": repeat_seeds,
        "expected_unique_predictor_fits": int(summary["unique_new_predictor_fits"]),
        "expected_rf_selector_fits": int(summary["new_rf_selector_fits"]),
        "expected_selected_feature_jsons": expected_sel_jsons,
        "expected_alias_rows": int(summary["new_alias_rows"]),
        "expected_logical_rows": int(summary["logical_result_rows_block"]),
    }


def compute_subset_id(train_used_original_row_ids: list[int] | tuple[int, ...] | np.ndarray) -> str:
    """Compute canonical subset_id from ordered original training row IDs."""
    ordered = [int(x) for x in train_used_original_row_ids]
    return f"sub_{compute_canonical_hash(ordered, length=12)}"


def build_block_e4_freeze_scope(
    cfg: dict[str, Any],
    d0_map: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Build exact approved Block E4 freeze scope, per-dataset feature budgets, and matrix counts."""
    if cfg.get("study") != "extended" or cfg.get("study_block") != "e4":
        raise ValueError(f"Expected Block E4 config, got study_block={cfg.get('study_block')!r}.")
    summary = summarize_extension_block_matrix(cfg)
    datasets = list(summary["datasets"])
    repeat_seeds = [int(s) for s in summary["repeat_seeds"]]
    budget_ratios = [float(r) for r in summary["budget_ratios"]]
    new_budget_ratios = [float(r) for r in summary["new_budget_ratios"]]
    anchor_ratio = float(cfg["e4"]["anchor_budget_ratio"])
    expected_k_by_dataset: dict[str, dict[str, int]] = {}
    if d0_map is not None:
        for ds in datasets:
            d0 = int(d0_map[ds])
            total_dim = 2 * d0
            expected_k_by_dataset[ds] = {
                f"q{int(round(r * 100)):02d}": min(total_dim, max(1, int(math.ceil(r * total_dim))))
                for r in budget_ratios
            }
    scope: dict[str, Any] = {
        "datasets": datasets,
        "condition": str(cfg["e4"]["condition"]),
        "budget_ratios": budget_ratios,
        "new_budget_ratios": new_budget_ratios,
        "anchor_budget_ratio": anchor_ratio,
        "models": list(cfg["e4"]["models"]),
        "repeat_seeds": repeat_seeds,
        "expected_new_unique_predictor_fits": int(summary["unique_new_predictor_fits"]),
        "expected_new_rf_selector_fits": int(summary["new_rf_selector_fits"]),
        "expected_new_selected_feature_jsons": int(summary["new_selected_feature_json"]),
        "expected_source_core_50pct_anchors": int(summary["source_core_budget_references"]),
        "expected_logical_budget_rows": int(summary["logical_budget_rows_e4_view"]),
        "expected_source_core_full_mlp_references": int(summary["source_core_mlp_references_separate"]),
    }
    if expected_k_by_dataset:
        scope["expected_k_by_dataset"] = expected_k_by_dataset
    return scope


def build_block_e3_freeze_scope(
    cfg: dict[str, Any],
    subset_counts_by_dataset: dict[str, dict[str, int]] | None = None,
) -> dict[str, Any]:
    """Build exact approved Block E3 freeze scope, subset sizes, and matrix counts."""
    if cfg.get("study") != "extended" or cfg.get("study_block") != "e3":
        raise ValueError(f"Expected Block E3 config, got study_block={cfg.get('study_block')!r}.")
    summary = summarize_extension_block_matrix(cfg)
    anchor_sizes = [str(s["label"]) for s in cfg["e3"]["sizes"] if s.get("is_anchor", False)]
    if len(anchor_sizes) != 1:
        raise ValueError(f"Block E3 requires exactly one anchor size, got {anchor_sizes}.")
    scope: dict[str, Any] = {
        "datasets": list(summary["datasets"]),
        "sizes": list(summary["sizes"]),
        "new_sizes": list(summary["new_sizes"]),
        "anchor_size": anchor_sizes[0],
        "conditions": list(cfg["e3"]["conditions"]),
        "models": list(cfg["models"]["canonical_ids"]),
        "repeat_seeds": [int(s) for s in summary["repeat_seeds"]],
        "expected_new_unique_predictor_fits": int(summary["unique_new_predictor_fits"]),
        "expected_new_rf_selector_fits": int(summary["new_rf_selector_fits"]),
        "expected_new_selected_feature_jsons": int(summary["new_selected_feature_json"]),
        "expected_new_alias_rows": int(summary["new_alias_rows"]),
        "expected_source_core_unique_references": int(summary["source_core_unique_references"]),
        "expected_source_core_alias_references": int(summary["source_core_alias_references"]),
        "expected_source_core_logical_references": int(summary["source_core_references"]),
        "expected_logical_rows": int(summary["logical_result_rows_e3_view"]),
        "expected_new_tuning_fits": int(summary["new_tuning_fits"]),
    }
    if subset_counts_by_dataset is not None:
        scope["expected_n_train_by_dataset_size"] = {
            ds: {sz: int(cnt) for sz, cnt in sz_map.items()}
            for ds, sz_map in subset_counts_by_dataset.items()
        }
    return scope


def to_repo_relative_posix(path: Path, repo_root: Path | None = None) -> str:
    """Convert an isolated output path inside repo_root into a portable repository-relative POSIX string (F5)."""
    root = (repo_root or Path.cwd()).resolve()
    rel = path.resolve().relative_to(root).as_posix()
    if not _is_relative_clean_string(rel):
        raise ValueError(f"Non-portable relative path derived from {path!r}: {rel!r}")
    return rel


def _is_strictly_increasing_int_list(vals: Any) -> bool:
    return (
        isinstance(vals, list)
        and all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in vals)
        and all(vals[i] < vals[i + 1] for i in range(len(vals) - 1))
    )


def verify_split_manifest_integrity(
    split_manifest: dict[str, Any],
    split_path: Path | None = None,
) -> dict[str, Any]:
    """Verify canonical split_id, ordered disjoint indices/row IDs, counts, and SHA-256 digests (F1)."""
    if not isinstance(split_manifest, dict):
        raise ValueError("Split manifest must be a JSON object.")

    required_core_keys = (
        "split_seed",
        "subsample_seed",
        "train_cap",
        "train_frac",
        "val_frac",
        "test_frac",
        "train_full_indices",
        "train_used_indices",
        "val_indices",
        "test_indices",
        "train_full_original_row_ids",
        "train_used_original_row_ids",
        "val_original_row_ids",
        "test_original_row_ids",
    )
    missing = [k for k in required_core_keys if k not in split_manifest]
    if missing:
        raise ValueError(f"Split manifest missing canonical keys: {missing}")

    split_core = {
        "split_seed": int(split_manifest["split_seed"]),
        "subsample_seed": int(split_manifest["subsample_seed"]),
        "train_cap": int(split_manifest["train_cap"]),
        "train_frac": float(split_manifest["train_frac"]),
        "val_frac": float(split_manifest["val_frac"]),
        "test_frac": float(split_manifest["test_frac"]),
        "train_full_indices": split_manifest["train_full_indices"],
        "train_used_indices": split_manifest["train_used_indices"],
        "val_indices": split_manifest["val_indices"],
        "test_indices": split_manifest["test_indices"],
        "train_full_original_row_ids": split_manifest["train_full_original_row_ids"],
        "train_used_original_row_ids": split_manifest["train_used_original_row_ids"],
        "val_original_row_ids": split_manifest["val_original_row_ids"],
        "test_original_row_ids": split_manifest["test_original_row_ids"],
    }

    for key in required_core_keys[6:]:
        if not _is_strictly_increasing_int_list(split_core[key]):
            raise ValueError(f"Split manifest {key!r} must be strictly increasing non-negative integers.")

    for idx_key, orig_key in (
        ("train_full_indices", "train_full_original_row_ids"),
        ("train_used_indices", "train_used_original_row_ids"),
        ("val_indices", "val_original_row_ids"),
        ("test_indices", "test_original_row_ids"),
    ):
        if len(split_core[idx_key]) != len(split_core[orig_key]):
            raise ValueError(f"Split manifest length mismatch between {idx_key!r} and {orig_key!r}.")

    tf_idx, tu_idx = split_core["train_full_indices"], split_core["train_used_indices"]
    va_idx, te_idx = split_core["val_indices"], split_core["test_indices"]
    tf_orig, tu_orig = split_core["train_full_original_row_ids"], split_core["train_used_original_row_ids"]
    va_orig, te_orig = split_core["val_original_row_ids"], split_core["test_original_row_ids"]

    set_tf_idx, set_tu_idx, set_va_idx, set_te_idx = set(tf_idx), set(tu_idx), set(va_idx), set(te_idx)
    if not (set_tf_idx.isdisjoint(set_va_idx) and set_tf_idx.isdisjoint(set_te_idx) and set_va_idx.isdisjoint(set_te_idx)):
        raise ValueError("Split manifest positions across train_full/val/test overlap.")
    if not set_tu_idx.issubset(set_tf_idx):
        raise ValueError("Split manifest train_used_indices is not a subset of train_full_indices.")

    n_total = len(tf_idx) + len(va_idx) + len(te_idx)
    if (set_tf_idx | set_va_idx | set_te_idx) != set(range(n_total)):
        raise ValueError("Split manifest indices do not form an exact partition of [0, n_total).")

    set_tf_orig, set_tu_orig, set_va_orig, set_te_orig = set(tf_orig), set(tu_orig), set(va_orig), set(te_orig)
    if not (set_tf_orig.isdisjoint(set_va_orig) and set_tf_orig.isdisjoint(set_te_orig) and set_va_orig.isdisjoint(set_te_orig)):
        raise ValueError("Split manifest original row IDs across train_full/val/test overlap.")
    if not set_tu_orig.issubset(set_tf_orig):
        raise ValueError("Split manifest train_used_original_row_ids is not a subset of train_full_original_row_ids.")
    pos_to_orig = {p: o for p, o in zip(tf_idx, tf_orig)}
    if [pos_to_orig[p] for p in tu_idx] != tu_orig:
        raise ValueError("Split manifest train_used original row IDs do not align with train_full mapping.")

    expected_split_id = f"split_{compute_canonical_hash(split_core, length=12)}"
    if str(split_manifest.get("split_id")) != expected_split_id:
        raise ValueError(
            f"Split manifest canonical split_id mismatch: declared={split_manifest.get('split_id')!r}, computed={expected_split_id!r}."
        )

    counts = split_manifest.get("counts")
    if not isinstance(counts, dict):
        raise ValueError("Split manifest missing 'counts' mapping.")
    expected_counts = {
        "n_total": n_total,
        "n_train_full": len(tf_idx),
        "n_train_used": len(tu_idx),
        "n_train_discarded": len(tf_idx) - len(tu_idx),
        "n_val": len(va_idx),
        "n_test": len(te_idx),
    }
    for ck, cv in expected_counts.items():
        if int(counts.get(ck, -1)) != cv:
            raise ValueError(f"Split manifest counts[{ck!r}]={counts.get(ck)!r} != expected {cv}.")
    if "n_rows_processed" in split_manifest and int(split_manifest["n_rows_processed"]) != n_total:
        raise ValueError(
            f"Split manifest n_rows_processed={split_manifest['n_rows_processed']!r} != n_total={n_total}."
        )

    content_payload = {
        "split_core": split_core,
        "counts": expected_counts,
        "raw_snapshot_sha256": str(split_manifest.get("raw_snapshot_sha256", "")),
        "processed_snapshot_sha256": str(
            split_manifest.get("processed_snapshot_sha256", split_manifest.get("snapshot_sha256", ""))
        ),
        "duplicate_policy": str(split_manifest.get("duplicate_policy", "")),
    }
    canonical_content = json.dumps(content_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    split_content_sha256 = hashlib.sha256(canonical_content.encode("utf-8")).hexdigest()
    split_manifest_sha256 = _sha256_file(split_path) if split_path is not None else None
    return {
        "split_id": expected_split_id,
        "split_manifest_sha256": split_manifest_sha256,
        "split_content_sha256": split_content_sha256,
        "counts": expected_counts,
    }


def validate_selection_artifact_payload(
    sel_payload: Any,
    *,
    expected_run_id: str,
    expected_experiment: str,
    expected_dataset: str,
    expected_condition: str,
    expected_selector: str,
    expected_selector_seed: int,
    expected_d0: int,
    expected_dn: int,
    expected_k: int,
) -> list[str]:
    """Verify selected-feature JSON structure, bounds, ordering, diagnostics, and full RF ranking/tie-break (F4, F5)."""
    errors: list[str] = []
    if not isinstance(sel_payload, dict):
        return ["Selection artifact root must be a JSON object."]

    for field, exp in (
        ("study_block", "a"),
        ("run_id", expected_run_id),
        ("experiment", expected_experiment),
        ("dataset", expected_dataset),
        ("condition", expected_condition),
        ("selector", expected_selector),
    ):
        if sel_payload.get(field) != exp:
            errors.append(f"{field}={sel_payload.get(field)!r} != {exp!r}")

    for field, exp in (
        ("selector_seed", expected_selector_seed),
        ("d0", expected_d0),
        ("dn", expected_dn),
        ("k", expected_k),
    ):
        raw_v = sel_payload.get(field)
        if not isinstance(raw_v, int) or isinstance(raw_v, bool) or raw_v != int(exp):
            errors.append(f"{field}={raw_v!r} != {exp!r}")

    n_total = int(expected_d0) + int(expected_dn)
    indices = sel_payload.get("selected_indices")
    if (
        not isinstance(indices, list)
        or not all(isinstance(i, int) and not isinstance(i, bool) for i in indices)
        or len(indices) != int(expected_k)
        or len(set(indices)) != len(indices)
        or indices != sorted(indices)
        or (indices and (indices[0] < 0 or indices[-1] >= n_total))
    ):
        errors.append("Invalid selected_indices (must be sorted unique in-bounds ints of exact cardinality k).")
        return errors

    expected_diag = compute_selection_diagnostics(indices, d0=int(expected_d0), dn=int(expected_dn))
    stored_diag = sel_payload.get("diagnostics")
    if not isinstance(stored_diag, dict):
        errors.append("Missing or non-object diagnostics mapping.")
    else:
        for ik in ("selected_original_count", "selected_noise_count"):
            if stored_diag.get(ik) != expected_diag[ik]:
                errors.append(f"diagnostics[{ik!r}]={stored_diag.get(ik)!r} != {expected_diag[ik]!r}")
        for fk in (
            "original_retention",
            "noise_rejection",
            "expected_random_retention",
            "expected_random_rejection",
        ):
            ev = expected_diag[fk]
            sv = stored_diag.get(fk)
            if ev is None:
                if sv is not None:
                    errors.append(f"diagnostics[{fk!r}]={sv!r} expected None")
            elif not isinstance(sv, (int, float)) or isinstance(sv, bool) or not math.isfinite(float(sv)) or abs(float(sv) - float(ev)) > 1e-9:
                errors.append(f"diagnostics[{fk!r}]={sv!r} != {ev!r}")

    if expected_selector == "rf_filter":
        ranking = sel_payload.get("rf_ranking_indices")
        importances = sel_payload.get("rf_importances")
        if (
            not isinstance(ranking, list)
            or not all(isinstance(i, int) and not isinstance(i, bool) for i in ranking)
            or len(ranking) != n_total
            or sorted(ranking) != list(range(n_total))
        ):
            errors.append("Invalid rf_ranking_indices (must be an exact full permutation of 0..d0+dn-1).")
        elif (
            not isinstance(importances, list)
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) and float(v) >= 0.0 for v in importances)
            or len(importances) != n_total
        ):
            errors.append("Invalid rf_importances (must contain n_total finite non-negative floats).")
        else:
            imp_arr = np.asarray(importances, dtype=np.float64)
            idx_arr = np.arange(n_total, dtype=np.int64)
            expected_ranking = np.lexsort((idx_arr, -imp_arr)).tolist()
            if ranking != expected_ranking:
                errors.append("rf_ranking_indices violates descending-importance + ascending-index tie-break.")
            if sorted(ranking[: int(expected_k)]) != indices:
                errors.append("selected_indices does not equal sorted Top-k prefix of rf_ranking_indices.")

    return errors


def collect_block_a_dependency_fingerprints(
    cfg: dict[str, Any],
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Collect strict post-D6 snapshot/split/preflight/core/selected-model dependency fingerprints (F1, F2)."""
    if cfg.get("study") != "extended" or cfg.get("study_block") != "a":
        raise ValueError(f"Expected Block A config, got study_block={cfg.get('study_block')!r}.")

    root = (repo_root or Path.cwd()).resolve()
    output_root = str(cfg["paths"]["output_root"])
    manifests_dir = resolve_safe_extension_path(cfg["paths"]["manifests_dir"], output_root, repo_root=root)

    core_ref = cfg["core_reference"]
    expected_core_sha = str(core_ref["expected_core_config_sha256"])
    core_cfg_path = root / str(core_ref["core_config_path"])
    if not core_cfg_path.exists():
        raise FileNotFoundError(f"Immutable core config not found (fail-closed): {core_cfg_path}")
    with core_cfg_path.open("r", encoding="utf-8") as f:
        core_cfg = yaml.safe_load(f)
    if not isinstance(core_cfg, dict):
        raise ValueError(f"Invalid YAML root in immutable core config: {core_cfg_path}")
    actual_core_sha = compute_config_sha256(core_cfg)
    if actual_core_sha != expected_core_sha:
        raise ValueError(
            f"Immutable core config SHA-256 mismatch: expected={expected_core_sha}, actual={actual_core_sha}."
        )

    selected = cfg.get("models", {}).get("selected", {})
    mlp_train_cfg = cfg["models"]["mlp_training"]
    selected_hashes: dict[str, dict[str, str]] = {}
    dataset_snapshots: dict[str, str] = {}
    raw_snapshots: dict[str, str] = {}
    split_ids: dict[str, str] = {}
    split_manifest_sha256: dict[str, str] = {}
    split_content_sha256: dict[str, str] = {}
    split_counts: dict[str, dict[str, int]] = {}
    n_features: dict[str, int] = {}
    duplicate_policies: dict[str, str] = {}

    for ds, ds_cfg in cfg.get("datasets", {}).items():
        ds_sel = selected.get(ds) if isinstance(selected, dict) else None
        if (
            not isinstance(ds_sel, dict)
            or not isinstance(ds_sel.get("xgboost"), dict)
            or "n_estimators" not in ds_sel["xgboost"]
            or not isinstance(ds_sel.get("mlp"), dict)
            or "hidden_dims" not in ds_sel["mlp"]
        ):
            raise ValueError(
                f"Block A config missing full effective selected xgboost/mlp hyperparameters for {ds!r}."
            )
        selected_hashes[ds] = {
            "xgboost": compute_effective_model_config_hash("xgboost", ds_sel["xgboost"]),
            "mlp": compute_effective_model_config_hash("mlp", ds_sel["mlp"], mlp_train_cfg),
        }

        split_path = manifests_dir / f"split_{ds}.json"
        if not split_path.exists():
            raise FileNotFoundError(f"Missing Block A split manifest for {ds!r}: {split_path}")
        sp = json.loads(split_path.read_text(encoding="utf-8"))
        sp_check = verify_split_manifest_integrity(sp, split_path=split_path)

        preflight_path = manifests_dir / f"preflight_{ds}.json"
        if not preflight_path.exists():
            raise FileNotFoundError(f"Missing Block A preflight manifest for {ds!r}: {preflight_path}")
        pf = json.loads(preflight_path.read_text(encoding="utf-8"))

        proc_sha = str(sp.get("processed_snapshot_sha256", sp.get("snapshot_sha256", "")))
        raw_sha = str(sp.get("raw_snapshot_sha256", ""))
        if not proc_sha or not raw_sha:
            raise ValueError(f"Split manifest for {ds!r} missing raw or processed snapshot SHA-256.")
        if pf.get("processed_snapshot_sha256") != proc_sha or pf.get("raw_snapshot_sha256") != raw_sha:
            raise ValueError(f"Preflight vs split snapshot SHA-256 mismatch for {ds!r}.")
        if (pf.get("splits") or {}).get("split_id") != sp_check["split_id"]:
            raise ValueError(f"Preflight vs split canonical split_id mismatch for {ds!r}.")
        dup_pol = str(sp.get("duplicate_policy", ""))
        if dup_pol != str(ds_cfg.get("duplicate_policy", "")):
            raise ValueError(
                f"Duplicate policy mismatch for {ds!r}: split={dup_pol!r} vs config={ds_cfg.get('duplicate_policy')!r}."
            )

        dataset_snapshots[ds] = proc_sha
        raw_snapshots[ds] = raw_sha
        split_ids[ds] = str(sp_check["split_id"])
        split_manifest_sha256[ds] = str(sp_check["split_manifest_sha256"])
        split_content_sha256[ds] = str(sp_check["split_content_sha256"])
        split_counts[ds] = dict(sp_check["counts"])
        n_features[ds] = int(pf["n_features"])
        duplicate_policies[ds] = dup_pol

    return {
        "core_config_sha256": actual_core_sha,
        "dataset_snapshots": dataset_snapshots,
        "raw_snapshots": raw_snapshots,
        "split_ids": split_ids,
        "split_manifest_sha256": split_manifest_sha256,
        "split_content_sha256": split_content_sha256,
        "split_counts": split_counts,
        "n_features": n_features,
        "duplicate_policies": duplicate_policies,
        "selected_model_config_hashes": selected_hashes,
    }


DEFAULT_EXTERNAL_BLOCK_A_BACKUP_FILENAME = "CS114_ML_Extension_BlockA_Handoff_extcfg_a_98b1bcf43bca.zip"

BLOCK_A_INVENTORY_DIRS: tuple[tuple[str, str], ...] = (
    ("block_a_raw", "results/extended/a/raw"),
    ("block_a_selected_features", "results/extended/a/selected_features"),
    ("block_a_tuning", "results/extended/a/tuning"),
    ("block_a_pilot", "results/extended/a/pilot"),
    ("block_a_manifests", "results/extended/a/manifests"),
    ("block_a_logs", "results/extended/a/logs"),
    ("block_a_summary", "results/extended/a/summary"),
    ("block_a_figures", "results/extended/a/figures"),
    ("block_a_handoff", "results/extended/a/handoff"),
)


def resolve_default_external_block_a_backup(repo_root: Path | None = None) -> Path | None:
    """Resolve optional sibling/env Block A external backup ZIP path without hardcoding host paths."""
    env_override = os.environ.get("CS114_BLOCK_A_BACKUP_ZIP", "").strip()
    if env_override:
        return Path(env_override)
    root = (repo_root or Path.cwd()).resolve()
    candidate = root.parent / f"{root.name}_extension_backup" / DEFAULT_EXTERNAL_BLOCK_A_BACKUP_FILENAME
    return candidate if candidate.exists() else None


def build_block_a_artifact_inventory(
    repo_root: Path | None = None,
    external_backup_path: Path | None | Any = _AUTO_EXTERNAL_BACKUP,
) -> dict[str, Any]:
    """Compute immutable SHA-256 inventory across configs/extension_a.yaml, all Block A outputs, and external backup."""
    root = (repo_root or Path.cwd()).resolve()
    entries: dict[str, dict[str, Any]] = {}

    cfg_path = root / "configs" / "extension_a.yaml"
    if cfg_path.exists():
        entries["configs/extension_a.yaml"] = {
            "category": "block_a_config",
            "size_bytes": cfg_path.stat().st_size,
            "sha256": _sha256_file(cfg_path),
        }

    for cat, rel_dir in BLOCK_A_INVENTORY_DIRS:
        dir_path = root / rel_dir
        if not dir_path.exists():
            continue
        for fp in sorted(dir_path.rglob("*")):
            if fp.is_file():
                rel_key = fp.relative_to(root).as_posix()
                entries[rel_key] = {
                    "category": cat,
                    "size_bytes": fp.stat().st_size,
                    "sha256": _sha256_file(fp),
                }

    resolved_ext: Path | None = (
        resolve_default_external_block_a_backup(repo_root=root)
        if external_backup_path is _AUTO_EXTERNAL_BACKUP
        else external_backup_path
    )
    external_entry: dict[str, Any] | None = None
    if resolved_ext is not None and resolved_ext.exists():
        external_entry = {
            "path": str(resolved_ext),
            "size_bytes": resolved_ext.stat().st_size,
            "sha256": _sha256_file(resolved_ext),
        }

    return {
        "inventory_version": "1.0",
        "study": "extended",
        "study_block": "a",
        "tracked_dirs": [d for _, d in BLOCK_A_INVENTORY_DIRS],
        "block_a_file_count": len(entries),
        "files": entries,
        "external_backup": external_entry,
    }


def verify_block_a_artifact_inventory(
    baseline_path: Path,
    repo_root: Path | None = None,
    external_backup_path: Path | None | Any = _AUTO_EXTERNAL_BACKUP,
) -> dict[str, Any]:
    """Verify read-only Block A artifacts and external backup against saved SHA-256 inventory."""
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    if external_backup_path is _AUTO_EXTERNAL_BACKUP:
        ext_arg = resolve_default_external_block_a_backup(repo_root=repo_root)
        if ext_arg is None and baseline.get("external_backup"):
            ext_arg = Path(baseline["external_backup"]["path"])
    else:
        ext_arg = external_backup_path

    current = build_block_a_artifact_inventory(
        repo_root=repo_root,
        external_backup_path=ext_arg,
    )
    base_files = baseline.get("files", {})
    cur_files = current.get("files", {})

    missing = sorted(k for k in base_files if k not in cur_files)
    added = sorted(k for k in cur_files if k not in base_files)
    modified = sorted(
        k
        for k in base_files
        if k in cur_files and base_files[k]["sha256"] != cur_files[k]["sha256"]
    )

    ext_mismatch = False
    base_ext = baseline.get("external_backup")
    cur_ext = current.get("external_backup")
    if base_ext is not None:
        if cur_ext is None or base_ext["sha256"] != cur_ext["sha256"]:
            ext_mismatch = True

    ok = not missing and not added and not modified and not ext_mismatch
    return {
        "status": "PASS" if ok else "FAIL",
        "inventory_version": baseline.get("inventory_version", "1.0"),
        "study_block": "a",
        "baseline_count": len(base_files),
        "current_count": len(cur_files),
        "modified": modified,
        "missing": missing,
        "added_block_a_files": added,
        "external_backup_ok": not ext_mismatch,
    }


BLOCK_E4_INVENTORY_DIRS: tuple[tuple[str, str], ...] = (
    ("block_e4_raw", "results/extended/e4/raw"),
    ("block_e4_selected_features", "results/extended/e4/selected_features"),
    ("block_e4_pilot", "results/extended/e4/pilot"),
    ("block_e4_manifests", "results/extended/e4/manifests"),
    ("block_e4_logs", "results/extended/e4/logs"),
    ("block_e4_summary", "results/extended/e4/summary"),
    ("block_e4_figures", "results/extended/e4/figures"),
    ("block_e4_handoff", "results/extended/e4/handoff"),
)


def resolve_default_external_block_e4_backup(
    config_id: str | None = None,
    repo_root: Path | None = None,
) -> Path | None:
    """Resolve optional sibling/env Block E4 external backup ZIP path without hardcoding host paths."""
    env_override = os.environ.get("CS114_BLOCK_E4_BACKUP_ZIP", "").strip()
    if env_override:
        return Path(env_override)
    root = (repo_root or Path.cwd()).resolve()
    ext_dir = root.parent / f"{root.name}_extension_backup"
    if not ext_dir.exists():
        return None
    if config_id:
        exact = ext_dir / f"CS114_ML_Extension_E4_Handoff_{config_id}.zip"
        return exact if exact.exists() else None
    matches = sorted(ext_dir.glob("CS114_ML_Extension_E4_Handoff_*.zip"))
    return matches[0] if len(matches) == 1 else None


def build_block_e4_artifact_inventory(
    repo_root: Path | None = None,
    external_backup_path: Path | None | Any = _AUTO_EXTERNAL_BACKUP,
) -> dict[str, Any]:
    """Compute immutable SHA-256 inventory across configs/extension_e4.yaml, all Block E4 outputs, and external backup."""
    root = (repo_root or Path.cwd()).resolve()
    entries: dict[str, dict[str, Any]] = {}

    cfg_path = root / "configs" / "extension_e4.yaml"
    config_id: str | None = None
    if cfg_path.exists():
        cfg_obj = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if isinstance(cfg_obj, dict):
            config_id = f"extcfg_e4_{compute_config_sha256(cfg_obj)[:12]}"
        entries["configs/extension_e4.yaml"] = {
            "category": "block_e4_config",
            "size_bytes": cfg_path.stat().st_size,
            "sha256": _sha256_file(cfg_path),
        }

    for cat, rel_dir in BLOCK_E4_INVENTORY_DIRS:
        dir_path = root / rel_dir
        if not dir_path.exists():
            continue
        for fp in sorted(dir_path.rglob("*")):
            if fp.is_file():
                rel_key = fp.relative_to(root).as_posix()
                entries[rel_key] = {
                    "category": cat,
                    "size_bytes": fp.stat().st_size,
                    "sha256": _sha256_file(fp),
                }

    resolved_ext: Path | None = (
        resolve_default_external_block_e4_backup(config_id=config_id, repo_root=root)
        if external_backup_path is _AUTO_EXTERNAL_BACKUP
        else external_backup_path
    )
    external_entry: dict[str, Any] | None = None
    if resolved_ext is not None and resolved_ext.exists():
        external_entry = {
            "path": str(resolved_ext),
            "size_bytes": resolved_ext.stat().st_size,
            "sha256": _sha256_file(resolved_ext),
        }

    return {
        "inventory_version": "1.0",
        "study": "extended",
        "study_block": "e4",
        "config_id": config_id,
        "tracked_dirs": [d for _, d in BLOCK_E4_INVENTORY_DIRS],
        "block_e4_file_count": len(entries),
        "files": entries,
        "external_backup": external_entry,
    }


def verify_block_e4_artifact_inventory(
    baseline_path: Path,
    repo_root: Path | None = None,
    external_backup_path: Path | None | Any = _AUTO_EXTERNAL_BACKUP,
) -> dict[str, Any]:
    """Verify read-only Block E4 artifacts and external backup against saved SHA-256 inventory."""
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    if external_backup_path is _AUTO_EXTERNAL_BACKUP:
        ext_arg = resolve_default_external_block_e4_backup(config_id=baseline.get("config_id"), repo_root=repo_root)
        if ext_arg is None and baseline.get("external_backup"):
            ext_arg = Path(baseline["external_backup"]["path"])
    else:
        ext_arg = external_backup_path

    current = build_block_e4_artifact_inventory(
        repo_root=repo_root,
        external_backup_path=ext_arg,
    )
    base_files = baseline.get("files", {})
    cur_files = current.get("files", {})

    missing = sorted(k for k in base_files if k not in cur_files)
    added = sorted(k for k in cur_files if k not in base_files)
    modified = sorted(
        k
        for k in base_files
        if k in cur_files and base_files[k]["sha256"] != cur_files[k]["sha256"]
    )

    ext_mismatch = False
    base_ext = baseline.get("external_backup")
    cur_ext = current.get("external_backup")
    if base_ext is not None:
        if cur_ext is None or base_ext["sha256"] != cur_ext["sha256"]:
            ext_mismatch = True

    ok = not missing and not added and not modified and not ext_mismatch
    return {
        "status": "PASS" if ok else "FAIL",
        "inventory_version": baseline.get("inventory_version", "1.0"),
        "study_block": "e4",
        "baseline_count": len(base_files),
        "current_count": len(cur_files),
        "modified": modified,
        "missing": missing,
        "added_block_e4_files": added,
        "external_backup_ok": not ext_mismatch,
    }


BLOCK_E3_INVENTORY_DIRS: tuple[tuple[str, str], ...] = (
    ("block_e3_raw", "results/extended/e3/raw"),
    ("block_e3_selected_features", "results/extended/e3/selected_features"),
    ("block_e3_pilot", "results/extended/e3/pilot"),
    ("block_e3_manifests", "results/extended/e3/manifests"),
    ("block_e3_logs", "results/extended/e3/logs"),
    ("block_e3_summary", "results/extended/e3/summary"),
    ("block_e3_figures", "results/extended/e3/figures"),
    ("block_e3_handoff", "results/extended/e3/handoff"),
)


def resolve_default_external_block_e3_backup(
    config_id: str | None = None,
    repo_root: Path | None = None,
) -> Path | None:
    """Resolve optional sibling/env Block E3 external backup ZIP path without hardcoding host paths."""
    env_override = os.environ.get("CS114_BLOCK_E3_BACKUP_ZIP", "").strip()
    if env_override:
        return Path(env_override)
    root = (repo_root or Path.cwd()).resolve()
    ext_dir = root.parent / f"{root.name}_extension_backup"
    if not ext_dir.exists():
        return None
    if config_id:
        exact = ext_dir / f"CS114_ML_Extension_E3_Handoff_{config_id}.zip"
        return exact if exact.exists() else None
    matches = sorted(ext_dir.glob("CS114_ML_Extension_E3_Handoff_*.zip"))
    return matches[0] if len(matches) == 1 else None


def build_block_e3_artifact_inventory(
    repo_root: Path | None = None,
    external_backup_path: Path | None | Any = _AUTO_EXTERNAL_BACKUP,
) -> dict[str, Any]:
    """Compute immutable SHA-256 inventory across configs/extension_e3.yaml, all Block E3 outputs, and external backup."""
    root = (repo_root or Path.cwd()).resolve()
    entries: dict[str, dict[str, Any]] = {}

    cfg_path = root / "configs" / "extension_e3.yaml"
    config_id: str | None = None
    if cfg_path.exists():
        cfg_obj = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if isinstance(cfg_obj, dict):
            config_id = f"extcfg_e3_{compute_config_sha256(cfg_obj)[:12]}"
        entries["configs/extension_e3.yaml"] = {
            "category": "block_e3_config",
            "size_bytes": cfg_path.stat().st_size,
            "sha256": _sha256_file(cfg_path),
        }

    for cat, rel_dir in BLOCK_E3_INVENTORY_DIRS:
        dir_path = root / rel_dir
        if not dir_path.exists():
            continue
        for fp in sorted(dir_path.rglob("*")):
            if fp.is_file():
                rel_key = fp.relative_to(root).as_posix()
                entries[rel_key] = {
                    "category": cat,
                    "size_bytes": fp.stat().st_size,
                    "sha256": _sha256_file(fp),
                }

    resolved_ext: Path | None = (
        resolve_default_external_block_e3_backup(config_id=config_id, repo_root=root)
        if external_backup_path is _AUTO_EXTERNAL_BACKUP
        else external_backup_path
    )
    external_entry: dict[str, Any] | None = None
    if resolved_ext is not None and resolved_ext.exists():
        external_entry = {
            "path": str(resolved_ext),
            "size_bytes": resolved_ext.stat().st_size,
            "sha256": _sha256_file(resolved_ext),
        }

    return {
        "inventory_version": "1.0",
        "study": "extended",
        "study_block": "e3",
        "config_id": config_id,
        "tracked_dirs": [d for _, d in BLOCK_E3_INVENTORY_DIRS],
        "block_e3_file_count": len(entries),
        "files": entries,
        "external_backup": external_entry,
    }


def verify_block_e3_artifact_inventory(
    baseline_path: Path,
    repo_root: Path | None = None,
    external_backup_path: Path | None | Any = _AUTO_EXTERNAL_BACKUP,
) -> dict[str, Any]:
    """Verify read-only Block E3 artifacts and external backup against saved SHA-256 inventory."""
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    if external_backup_path is _AUTO_EXTERNAL_BACKUP:
        ext_arg = resolve_default_external_block_e3_backup(config_id=baseline.get("config_id"), repo_root=repo_root)
        if ext_arg is None and baseline.get("external_backup"):
            ext_arg = Path(baseline["external_backup"]["path"])
    else:
        ext_arg = external_backup_path

    current = build_block_e3_artifact_inventory(
        repo_root=repo_root,
        external_backup_path=ext_arg,
    )
    base_files = baseline.get("files", {})
    cur_files = current.get("files", {})

    missing = sorted(k for k in base_files if k not in cur_files)
    added = sorted(k for k in cur_files if k not in base_files)
    modified = sorted(
        k
        for k in base_files
        if k in cur_files and base_files[k]["sha256"] != cur_files[k]["sha256"]
    )

    ext_mismatch = False
    base_ext = baseline.get("external_backup")
    cur_ext = current.get("external_backup")
    if base_ext is not None:
        if cur_ext is None or base_ext["sha256"] != cur_ext["sha256"]:
            ext_mismatch = True

    ok = not missing and not added and not modified and not ext_mismatch
    return {
        "status": "PASS" if ok else "FAIL",
        "inventory_version": baseline.get("inventory_version", "1.0"),
        "study_block": "e3",
        "baseline_count": len(base_files),
        "current_count": len(cur_files),
        "modified": modified,
        "missing": missing,
        "added_block_e3_files": added,
        "external_backup_ok": not ext_mismatch,
    }


INTEGRATED_INVENTORY_DIRS: tuple[tuple[str, str], ...] = (
    ("integrated_outputs", "results/extended/integrated"),
)


def resolve_default_external_integrated_backup(
    repo_root: Path | None = None,
    *,
    filename: str = "CS114_ML_Extension_Integrated_Handoff_X5.zip",
) -> Path | None:
    """Resolve optional sibling/env integrated X5 external backup ZIP path without hardcoding host paths."""
    env_override = os.environ.get("CS114_INTEGRATED_BACKUP_ZIP", "").strip()
    if env_override:
        return Path(env_override)
    root = (repo_root or Path.cwd()).resolve()
    ext_dir = root.parent / f"{root.name}_extension_backup"
    if not ext_dir.exists():
        return None
    exact = ext_dir / filename
    if exact.exists():
        return exact
    if filename == "CS114_ML_Extension_Integrated_Handoff_X5.zip":
        matches = sorted(ext_dir.glob("CS114_ML_Extension_Integrated_Handoff_*.zip"))
        return matches[0] if len(matches) == 1 else None
    return None


def build_integrated_artifact_inventory(
    repo_root: Path | None = None,
    external_backup_path: Path | None | Any = _AUTO_EXTERNAL_BACKUP,
    *,
    tracked_rel_dir: str = "results/extended/integrated",
    study_block_label: str = "integrated",
    backup_filename: str = "CS114_ML_Extension_Integrated_Handoff_X5.zip",
) -> dict[str, Any]:
    """Compute immutable SHA-256 inventory across an integrated X5 output dir and its external backup."""
    root = (repo_root or Path.cwd()).resolve()
    safe_dir = resolve_safe_extension_path(tracked_rel_dir, "results/extended", repo_root=root)
    rel_clean = to_repo_relative_posix(safe_dir, repo_root=root)
    entries: dict[str, dict[str, Any]] = {}

    if safe_dir.exists():
        for fp in sorted(safe_dir.rglob("*")):
            if fp.is_file():
                rel_key = fp.relative_to(root).as_posix()
                entries[rel_key] = {
                    "category": "integrated_outputs",
                    "size_bytes": fp.stat().st_size,
                    "sha256": _sha256_file(fp),
                }

    resolved_ext: Path | None = (
        resolve_default_external_integrated_backup(repo_root=root, filename=backup_filename)
        if external_backup_path is _AUTO_EXTERNAL_BACKUP
        else external_backup_path
    )
    external_entry: dict[str, Any] | None = None
    if resolved_ext is not None and resolved_ext.exists():
        external_entry = {
            "path": str(resolved_ext),
            "size_bytes": resolved_ext.stat().st_size,
            "sha256": _sha256_file(resolved_ext),
        }

    return {
        "inventory_version": "1.0",
        "study": "extended",
        "study_block": study_block_label,
        "tracked_dirs": [rel_clean],
        "integrated_file_count": len(entries),
        "files": entries,
        "external_backup": external_entry,
    }


def verify_integrated_artifact_inventory(
    baseline_path: Path,
    repo_root: Path | None = None,
    external_backup_path: Path | None | Any = _AUTO_EXTERNAL_BACKUP,
) -> dict[str, Any]:
    """Verify read-only integrated X5 artifacts and external backup against saved SHA-256 inventory."""
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    tracked_dirs = baseline.get("tracked_dirs") or ["results/extended/integrated"]
    tracked_rel_dir = str(tracked_dirs[0])
    study_block_label = str(baseline.get("study_block", "integrated"))
    base_ext = baseline.get("external_backup")
    backup_filename = (
        Path(base_ext["path"]).name
        if isinstance(base_ext, dict) and base_ext.get("path")
        else "CS114_ML_Extension_Integrated_Handoff_X5.zip"
    )
    if external_backup_path is _AUTO_EXTERNAL_BACKUP:
        ext_arg = resolve_default_external_integrated_backup(repo_root=repo_root, filename=backup_filename)
        if ext_arg is None and isinstance(base_ext, dict) and base_ext.get("path"):
            ext_arg = Path(base_ext["path"])
    else:
        ext_arg = external_backup_path

    current = build_integrated_artifact_inventory(
        repo_root=repo_root,
        external_backup_path=ext_arg,
        tracked_rel_dir=tracked_rel_dir,
        study_block_label=study_block_label,
        backup_filename=backup_filename,
    )
    base_files = baseline.get("files", {})
    cur_files = current.get("files", {})

    missing = sorted(k for k in base_files if k not in cur_files)
    added = sorted(k for k in cur_files if k not in base_files)
    modified = sorted(
        k
        for k in base_files
        if k in cur_files and base_files[k]["sha256"] != cur_files[k]["sha256"]
    )

    ext_mismatch = False
    base_ext = baseline.get("external_backup")
    cur_ext = current.get("external_backup")
    if base_ext is not None:
        if cur_ext is None or base_ext["sha256"] != cur_ext["sha256"]:
            ext_mismatch = True

    ok = not missing and not added and not modified and not ext_mismatch
    return {
        "status": "PASS" if ok else "FAIL",
        "inventory_version": baseline.get("inventory_version", "1.0"),
        "study_block": "integrated",
        "baseline_count": len(base_files),
        "current_count": len(cur_files),
        "modified": modified,
        "missing": missing,
        "added_integrated_files": added,
        "external_backup_ok": not ext_mismatch,
    }
