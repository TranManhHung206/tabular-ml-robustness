# Changelog

All notable changes to this repository are documented in this file.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

> **Release Summary:** Version `2.0.0` integrates the immutable Core Study (`v1.0.0-core` at `13870772a8331aa8de53a7eae66f5e69f9083d40`), Extended Study (`Block A`, `Block E4`, `Block E3`, `X5 Rev1`), and X6 regression hardening on `main` (`2be060a47626118ae6d983f6683bdc0c02a79529`) following Technical Lead PR #1 merge acceptance, post-merge verification, and `v2.0.0` release authorization.

---

## [2.0.0] — 2026-12-03

*Note: X6 fixes (`F1` split integrity validation and `F2` analyzer completeness/reporting) are forward-looking validation and reporting hardenings. Independent X6.1 historical impact assessment confirmed `0` triggering conditions in all archived Core and Extension splits and summaries; historical training runs, metrics, freeze manifests, and archive SHA-256 digests were **not** altered or re-executed.*

### Added
- **Block A (`eye_movements`, `house_16H`, `extcfg_a_98b1bcf43bca`):** Expanded E1/E2 evaluation to two additional OpenML tabular datasets (`96` unique final predictor fits, `24` RF selector fits, `24` aliases, `120` logical rows; `20` clean validation-only tuning fits), preserving negative `eye_movements` counterexample results.
- **Block E4 (`extcfg_e4_997e70624a3a`):** Post-hoc feature-budget sensitivity analysis under `N100` (`q25`, `q50*` Core anchor, `q75`; `36` new predictor fits, `0` new RF fits, `54` logical budget rows + `9` separate Core full-MLP references).
- **Block E3 (`extcfg_e3_6188a6387f22`):** Post-hoc sample-size sensitivity analysis on `MiniBooNE` and `jannis` (`5k`, `10k*` Core anchor, `full` under `N0/N100`; `72` new predictor fits, `12` new RF fits, `24` new aliases, `48` historical Core references, `144` logical rows; `EA4` 4-config validation-only benchmark).
- **Integrated Offline Analysis (`X5 Rev1`):** Added `analyze_extension.py --block integrated` and `src/ext_analysis.py` producing 3 strictly isolated analytical views (`E1/E2` 300 rows, `E3` 144 rows, `E4` 54+9 rows), `source_reference_map.csv` (`507` refs -> `348` deduplicated final predictors, `72` RF fits, `2,459.02s`), 21 CSV tables, 6 figures, non-circular `INTERNAL_CONTENT_MANIFEST.json` / `ARCHIVE_DEPENDENCIES.json`, and `X5-C1` / `X5-C2` fail-closed audit guards.
- **Artifact Provenance & Inventory Safeguards:** Added SHA-256 inventory tracking across Core (`v1.0`/`v1.1`), Block A, Block E4, Block E3 (incl. Batch 1 prefix verification), Original X5, and X5 Rev1, plus root `.gitattributes` enforcing LF line endings on `/configs/*.yaml` and `/DECISIONS.md`.
- **X6 Regression Suite (`tests/test_core_x6_regressions.py`):** Added 14 F1 split-corruption/leakage tests and multi-scenario F2 completeness/plotting/exit-code regression tests.
- **X6 Release Documentation & Pilot Supplement:** Added [docs/X6_FINAL_ACCEPTANCE_REPORT.md](docs/X6_FINAL_ACCEPTANCE_REPORT.md), [docs/release/SHA256SUMS.txt](docs/release/SHA256SUMS.txt), [docs/release/RESTORATION_GUIDE.md](docs/release/RESTORATION_GUIDE.md), and supplemental `CS114_ML_Core_Pilot_Supplement_v1.1.zip` (packaging the 14 existing `results/pilot/` files from Core `v1.1` without altering Core `v1.0` archive hashes); updated [docs/EXTENSION_DECISIONS.md](docs/EXTENSION_DECISIONS.md) and [README.md](README.md).

### Changed (CLI Behavior)
- **Strict Final Completeness Gate in `analyze_results.py`:** Final matrix analysis (`--freeze-manifest`) now returns exit code `1` whenever the approved matrix is incomplete or has unresolved blocking conflicts (`audit_status = "INCOMPLETE_OR_CONFLICTED_MATRIX"`), while still writing full diagnostic CSVs and figures. Pass `--allow-incomplete` for intentional diagnostic partial workflows; `--pilot-summary` continues returning exit code `0`.
- **Clean-Tree CLI Test Isolation (`tests/test_extension_a_x2b1.py`):** Isolated `--generate-freeze-manifest` guard test with an unfrozen temporary YAML and `--out` under `tmp_path` so running `pytest` on a clean tree never touches `results/extended/a/manifests/freeze_manifest_a.json`.

### Fixed
- **Core Split Manifest Integrity Hardening (`F1`, HIGH):**
  - Added canonical `validate_split_manifest` helper in [src/data.py](src/data.py) verifying canonical `split_id` recomputation, strict non-bool integer arrays, strictly increasing unique indices, pairwise disjointness, exact partition coverage, `train_used` subset & `train_discarded` complement, aligned `original_row_ids`, `counts` consistency, and live dataset row/ID matching when live frames are loaded (remaining offline-compatible when data frames are absent).
  - Wired `validate_split_manifest` into `build_training_bundle`, `build_holdout_bundle`, `load_training_bundle_for_dataset` ([src/data.py](src/data.py)), `generate_freeze_manifest` and `validate_freeze_manifest` ([src/config.py](src/config.py)), and delegated from `verify_split_manifest_integrity` ([src/ext_config.py](src/ext_config.py)).
  - Hardened `_load_final_dataset_context` and `run_final` ([src/runner.py](src/runner.py)) to reuse the exact validated in-memory split snapshot (eliminating TOCTOU disk re-reads and redundant dataset fetches) and updated `run_block_e3_final` ([src/ext_e3.py](src/ext_e3.py)) to pass the full verified Core split manifest into `build_holdout_bundle`.
- **Core Analyzer Completeness & Reporting Hardening (`F2`, MEDIUM):**
  - Eliminated `or 0.0` zero-imputation bugs in [analyze_results.py](analyze_results.py) (Figures 1–3 and empty `E2/N0` drop fields) and in shared/extension plotting helpers ([analyze_extension.py](analyze_extension.py), [src/ext_analysis.py](src/ext_analysis.py), [src/ext_e4.py](src/ext_e4.py)).
  - Missing cells (`n_valid=0`) render as `"NA (0/N)"` without bars/points, undefined SD (`n_valid=1`) omits error bars and annotates `"SD=NA"`, genuine `0.0` Accuracy and `0.0` SD remain distinct from `NA`, and incomplete diagnostic plots are explicitly prefixed with `"INCOMPLETE MATRIX — DIAGNOSTIC ONLY"`.
  - Added `FULL_MATRIX_PASS` completeness gate returning non-zero exit code (`1`) on unresolved missing cells, missing alias sources, or duplicate/schema conflicts while still writing full diagnostic CSVs/figures and preserving `--pilot-summary` and explicit `--allow-incomplete` workflows.
- **Legacy Test Fixture Update:** Updated one incomplete stub `split_pol.json` in [tests/test_matrix_freeze_resume.py](tests/test_matrix_freeze_resume.py) to a valid `create_fixed_splits` manifest (with malformed/stub manifest rejection explicitly covered in [tests/test_core_x6_regressions.py](tests/test_core_x6_regressions.py)).

---

## [1.0.0-core] — Core Study Frozen Checkpoint (`13870772a8331aa8de53a7eae66f5e69f9083d40`)

- Immutable Core Study baseline (`configs/experiment.yaml`, `cfg_9a46b8673984`) covering `pol`, `MiniBooNE`, and `jannis` across E1 and E2 (`N0/N25/N50/N100`) for `xgboost`, `mlp`, `rf_filter`, and `random_selection` (`144` unique final predictor fits, `36` RF selector fits, `36` logical aliases, `180` logical rows; `30` clean tuning fits).
- Tag `v1.0.0-core` and Core checkpoint commit `13870772a8331aa8de53a7eae66f5e69f9083d40` remain untouched and preserved as `main`'s first-parent baseline.
