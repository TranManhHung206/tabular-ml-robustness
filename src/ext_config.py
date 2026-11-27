"""Extension configuration contracts (EA1), path isolation (EV1.1), identities (EV1.3), block freeze (EV1.5), and core SHA-256 inventory (EA6)."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import yaml

from src.config import (
    _get_git_state,
    compute_canonical_hash,
    compute_config_sha256,
    compute_effective_model_config_hash,
    derive_noise_seeds,
    derive_seed,
)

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
    if env_meta.get("environment_id") not in approved_envs:
        raise ValueError(
            f"Environment {env_meta.get('environment_id')!r} not in approved_environments {sorted(approved_envs)}."
        )

    if mode == "live":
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
        anchor_refs = n_ds * 1 * n_repeats * 8  # 6 unique + 2 N0 aliases from core 10k E2 N0/N100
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
            "source_core_references": anchor_refs,
            "logical_result_rows_e3_view": unique_predictors + new_aliases + anchor_refs,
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


def collect_block_a_dependency_fingerprints(
    cfg: dict[str, Any],
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Collect post-D6 snapshot/split/core/selected-model dependency fingerprints for Block A (EA1, EV1.5)."""
    if cfg.get("study") != "extended" or cfg.get("study_block") != "a":
        raise ValueError(f"Expected Block A config, got study_block={cfg.get('study_block')!r}.")

    root = (repo_root or Path.cwd()).resolve()
    output_root = str(cfg["paths"]["output_root"])
    manifests_dir = resolve_safe_extension_path(cfg["paths"]["manifests_dir"], output_root, repo_root=root)

    selected = cfg.get("models", {}).get("selected", {})
    mlp_train_cfg = cfg["models"]["mlp_training"]
    selected_hashes: dict[str, dict[str, str]] = {}
    dataset_snapshots: dict[str, str] = {}
    raw_snapshots: dict[str, str] = {}
    split_ids: dict[str, str] = {}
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
        dataset_snapshots[ds] = str(sp.get("processed_snapshot_sha256", sp.get("snapshot_sha256")))
        raw_snapshots[ds] = str(sp.get("raw_snapshot_sha256", ""))
        split_ids[ds] = str(sp["split_id"])
        duplicate_policies[ds] = str(sp.get("duplicate_policy", ds_cfg.get("duplicate_policy", "")))

    core_ref = cfg["core_reference"]
    expected_core_sha = str(core_ref["expected_core_config_sha256"])
    core_cfg_path = root / str(core_ref["core_config_path"])
    if core_cfg_path.exists():
        with core_cfg_path.open("r", encoding="utf-8") as f:
            core_cfg = yaml.safe_load(f)
        actual_core_sha = compute_config_sha256(core_cfg)
        if actual_core_sha != expected_core_sha:
            raise ValueError(
                f"Immutable core config SHA-256 mismatch: expected={expected_core_sha}, actual={actual_core_sha}."
            )
    else:
        actual_core_sha = expected_core_sha

    return {
        "core_config_sha256": actual_core_sha,
        "dataset_snapshots": dataset_snapshots,
        "raw_snapshots": raw_snapshots,
        "split_ids": split_ids,
        "duplicate_policies": duplicate_policies,
        "selected_model_config_hashes": selected_hashes,
    }
