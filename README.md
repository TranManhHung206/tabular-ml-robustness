# Improving Neural Network Robustness to Irrelevant Features in Tabular Data through Feature Selection

Controlled empirical PoC extending **Finding 2** of Grinsztajn, Oyallon & Varoquaux (*Why do tree-based models still outperform deep learning on typical tabular data?*, NeurIPS 2022). Evaluates whether Random Forest (MDI) feature selection (`rf_filter`) improves MLP robustness under nested IID Gaussian noise compared against full-feature `xgboost`, full-feature `mlp`, and a matched-`k` `random_selection` control.

---

## 1. Repository Structure

```text
ML_experiment/
├── configs/experiment.yaml          # Protocol, dataset policies, candidate grids & pre-freeze config
├── data/README.md                   # OpenML dataset IDs & local cache policy (data/cache/ gitignored)
├── docs/                            # Protocol, spec, verification checklist, project & implementation plans
├── notebooks/kaggle_runner.ipynb    # Thin fallback runner (NOT RUN; Local CPU is primary per D14)
├── results/                         # Gitignored generated outputs (manifests, pilot, tuning, raw, summary, figures)
├── src/
│   ├── config.py                    # YAML validation, SHA-256 seed derivation (A3), keys & freeze manifest (A1/A4)
│   ├── data.py                      # OpenML fetch, preflight duplicate/sentinel audit (A5), fixed 70/15/15 splits
│   ├── preprocessing.py             # Train-only QuantileTransformer(output_distribution="normal")
│   ├── noise.py                     # Independent per-split N100 noise pools & nested N0/N25/N50/N100 injection
│   ├── feature_selection.py         # Train-only RF MDI Top-k & label-free Random matched-k selectors
│   ├── models.py                    # Unified PyTorch TabularMLP (shared M2/M3/M4) & XGBoost wrapper
│   ├── metrics.py                   # Accuracy, Macro-F1, ROC-AUC, paired drops/deltas, selector diagnostics
│   ├── storage.py                   # Atomic CSV/JSON writers, schema guards, execution-key resume/retry
│   └── runner.py                    # Dry-run enumerator, pilot, clean tuning (A2) & guarded final runner
├── tests/                           # Scientific invariant, anti-leakage spy & analyzer tests (V0-V6)
├── run_experiment.py                # Main CLI entrypoint
├── analyze_results.py               # Post-final validator, alias expansion, duplicate check (A4) & Figures 1-3
├── DECISIONS.md                     # Approved & pending technical/scientific decisions log
└── requirements.txt                 # Pinned Python 3.12.9 dependencies (CPU PyTorch)
```

---

## 2. Environment Setup (Local CPU Primary — D14)

- **Python:** `3.12.9` isolated virtual environment (`.venv`)
- **Primary Compute:** Local CPU (`cpu_threads=4`, RF `300 trees, n_jobs=4`, CPU PyTorch `2.15.0+cpu`)

```powershell
# 1. Create and activate virtual environment (Python 3.12.9)
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install pinned dependencies (CPU PyTorch index included in requirements.txt)
python -m pip install -r requirements.txt
python -m pip check
```

---

## 3. Dataset Policies & Experimental Design Summary

| Dataset | OpenML ID (ver.) | Raw Rows | Processed Rows | `d0` | `n_train_used` | Approved D6 Integrity Policy |
|---|---:|---:|---:|---:|---:|---|
| `pol` | `44122` (v10) | `10,082` | `10,052` | `26` | `7,036` | `deduplicate_exact_before_split` (drops 30 exact `(X, y)` extra rows) |
| `MiniBooNE` | `44128` (v6) | `72,998` | `72,825` | `50` | `10,000` | `drop_all_sentinel_rows_before_split` (`invalid_mask = (X == -999.0).all(axis=1)`, label-independent, drops 173 all-sentinel vectors) |
| `jannis` | `45021` (v9) | `57,580` | `57,580` | `54` | `10,000` | `none` (0 duplicates, 0 missing, 0 constant columns) |

- **Splits & Preprocessing:** Stratified `70/15/15` split (`split_seed=42`), stratified training cap `10,000` (`subsample_seed=43`), `QuantileTransformer(output_distribution="normal", n_quantiles=min(1000, n_train), subsample=100000, random_state=44)` fitted **strictly on the training subsample**.
- **Experiments:**
  - **E1 (Clean Feature Selection):** `N0` only, `k = ceil(0.7 * d0)` for `rf_filter` & `random_selection`; `xgboost` & `mlp` alias `E2/N0`.
  - **E2 (Noise Robustness Stress Test):** `N0, N25, N50, N100` nested Gaussian `N(0,1)` columns (`dn = 0, ceil(0.25*d0), ceil(0.5*d0), d0`), fixed budget `k = d0` at all levels; `E2/N0` `rf_filter` & `random_selection` alias `E2/N0` `mlp`.
- **Tier 3 Budget:** `3 datasets × 3 repeat seeds [42, 21, 84]` → **144 unique predictor fits**, **36 RF selector fits**, **36 alias rows** = **180 logical result rows** (plus `30` clean validation-only tuning candidates outside final tables).

---

## 4. CLI Workflow & Commands

### A. Verification & Dry-Run
```bash
python -m pytest -q
python run_experiment.py --config configs/experiment.yaml --tier tier3 --dry-run
```

### B. Preflight, Pilot & Clean Tuning (Validation-Only)
```bash
# Dataset preflight & split manifest generation
python run_experiment.py --config configs/experiment.yaml --dataset pol --preflight
python run_experiment.py --config configs/experiment.yaml --dataset MiniBooNE --preflight
python run_experiment.py --config configs/experiment.yaml --dataset jannis --preflight

# Day-1 vertical slice pilot (pol, E2 N0/N100, seed 42, validation-only)
python run_experiment.py --config configs/experiment.yaml --dataset pol --seed 42 --device cpu --pilot

# Isolated validation-only pilot plot (never mixed into final figures)
python analyze_results.py --pilot-summary results/pilot/pilot_summary_pol_seed42.csv --out-dir results/pilot

# Clean validation-only hyperparameter tuning (<=5 candidates/model/dataset)
python run_experiment.py --config configs/experiment.yaml --dataset pol --device cpu --tune --resume
python run_experiment.py --config configs/experiment.yaml --dataset MiniBooNE --device cpu --tune --resume
python run_experiment.py --config configs/experiment.yaml --dataset jannis --device cpu --tune --resume
```

### C. Freeze Procedure (Human-Authorized Gate Only — Amendment A1)
1. Technical Lead reviews tuning results, fills `models.selected`, sets `frozen: true`, updates `execution.approved_environments`, and records `FREEZE` approval in `DECISIONS.md`.
2. **Commit** tracked source, `DECISIONS.md`, and frozen `configs/experiment.yaml` to Git **before** generating the manifest:
   ```bash
   git add configs/experiment.yaml DECISIONS.md
   git commit -m "Freeze Tier 3 protocol and selected hyperparameters"
   ```
3. Generate the post-commit gitignored freeze manifest referencing that commit:
   ```bash
   python run_experiment.py --config configs/experiment.yaml --generate-freeze-manifest --approved-by "<TECHNICAL_LEAD>" --decisions-ref "DECISIONS.md#FREEZE"
   ```

### D. Authorized Final Evaluation & Resume (After Freeze Only)
`--final` fails closed if `--freeze-manifest` is missing, `frozen: false`, the tracked Git tree is dirty, `git_commit` mismatches, or `environment_id` is unapproved.
```bash
# Batch 1: Seed 42 across approved Tier 3 datasets
python run_experiment.py --config configs/experiment.yaml --freeze-manifest results/manifests/freeze_manifest.json --dataset pol --seed 42 --device cpu --final --resume
python run_experiment.py --config configs/experiment.yaml --freeze-manifest results/manifests/freeze_manifest.json --dataset MiniBooNE --seed 42 --device cpu --final --resume
python run_experiment.py --config configs/experiment.yaml --freeze-manifest results/manifests/freeze_manifest.json --dataset jannis --seed 42 --device cpu --final --resume

# Batch 2: Remaining repeats (21, 84) or full approved Tier 3 matrix with resume
python run_experiment.py --config configs/experiment.yaml --freeze-manifest results/manifests/freeze_manifest.json --all --device cpu --final --resume
```

### E. Final Analysis & Figures
```bash
python analyze_results.py --freeze-manifest results/manifests/freeze_manifest.json --raw-dir results/raw --out-dir results
```
Outputs under `results/summary/` (`logical_results.csv`, `summary_e1.csv`, `summary_e2.csv`, `paired_comparisons.csv`, `diagnostics_and_runtime.csv`, `missing_and_conflicts_report.csv`) and `results/figures/` (`fig1_e1_clean_comparison.png`, `fig2_e2_noise_robustness.png`, `fig3_selector_diagnostics.png`).

---

## 5. Artifact Export & Handoff for Content Leads

Because `results/` and `data/cache/` are gitignored (Amendment **A1**), export a clean handoff bundle after final analysis:
- `configs/experiment.yaml` (frozen snapshot) and `DECISIONS.md`
- `results/manifests/` (`freeze_manifest.json`, `preflight_*.json`, `split_*.json`, `env_*.json`)
- `results/raw/` and `results/selected_features/final/` (full run provenance)
- `results/summary/*.csv` and `results/figures/*.png`

---

## 6. Known Limitations

- **Oracle-informed `k` in E2:** Keeping `k = d0` fixes dimensionality across noise levels without knowing which columns are noise, but assumes `d0` is known from the synthetic design.
- **MDI feature importance bias:** `RandomForestClassifier.feature_importances_` can favor continuous/high-cardinality features (including continuous Gaussian noise).
- **Fixed split + 3 repeat seeds:** Repeats vary noise/model/selection RNG streams on one fixed 70/15/15 split; `mean ± sample SD (ddof=1)` is descriptive only and not a statistical significance test.
- **Kaggle thin runner:** Provided as a fallback in [notebooks/kaggle_runner.ipynb](notebooks/kaggle_runner.ipynb) (**NOT RUN**; Local CPU is the approved primary environment per `D14`).

---

## 7. Extended Study Summary (branch `research/extended-study`)

The `research/extended-study` branch adds three strictly isolated empirical blocks on top of the immutable Core Study (`cfg_9a46b8673984`, tag `v1.0.0-core` at `13870772a8331aa8de53a7eae66f5e69f9083d40`), bringing the complete project to **348 unique final predictor fits**, **72 unique final RF selector fits**, and **50 clean validation-only tuning fits**:

| Block | Config File & ID | Frozen Commit | Scope | Unique Final Predictors | Unique RF Fits |
|---|---|---|---|---:|---:|
| **Core** | `configs/experiment.yaml` (`cfg_9a46b8673984`) | `13870772a8331aa8de53a7eae66f5e69f9083d40` | `pol`, `MiniBooNE`, `jannis` (`E1/E2`, `10k_cap`) | 144 | 36 |
| **Block A** | `configs/extension_a.yaml` (`extcfg_a_98b1bcf43bca`) | `b8acb26ec67c8ea48769afd5d1cf64ac0704e4c0` | `eye_movements`, `house_16H` (`E1/E2`, `full_e2_cap`) | 96 | 24 |
| **Block E4** | `configs/extension_e4.yaml` (`extcfg_e4_997e70624a3a`) | `ef9aa47b4fe6968103d2c07ec0176aafc430b87b` | `pol`, `MiniBooNE`, `jannis` (`N100`, budgets `q25/q50*/q75`) | 36 | 0 |
| **Block E3** | `configs/extension_e3.yaml` (`extcfg_e3_6188a6387f22`) | `ba30588c91cd9ad330aef5c031601a2112aca093` | `MiniBooNE`, `jannis` (`5k/10k*/full` × `N0/N100`) | 72 | 12 |

### Offline Integrated Analysis & Verification (`X5`)

Run the strictly offline read-only integrated analyzer (zero training, zero new test predictions, zero OpenML fetches):

```powershell
.\.venv\Scripts\python.exe analyze_extension.py --block integrated
```

Outputs are generated in `results/extended/integrated/`:
- **Research Team Handoff Docs:** `EXTENSION_FINAL_REPORT.md`, `RESEARCH_FINDINGS.md`, `METHODOLOGY_REFERENCE.md`, `FIGURE_AND_TABLE_GUIDE.md`, `ARTIFACT_INDEX.md`, `REPRODUCIBILITY_GUIDE.md`.
- **Tables (`21` CSVs under `results/extended/integrated/tables/`):** Strictly separated analytical views (`E1/E2` `300` rows, `E3` `144` rows, `E4` `54` budget + `9` full-MLP references), `source_reference_map.csv` (`507` rows), `runtime_compute_accounting.csv`, and `missing_and_conflicts_report.csv`.
- **Figures (`6` PNGs under `results/extended/integrated/figures/`):** Cross-block publication figures for 5-dataset E1/E2, E3 sample-size scaling, E4 budget trade-offs, and deduplicated compute accounting.
- **Methodology & Inventory Guards:** `integrated_audit_summary.json` records `X5-C1` (all `264` MLP-family runs verified as `Adam`, `patience=15`, `QuantileTransformer`), `X5-C2` (`68` immutable Batch 1 files + prefix-verified `execution_batch_log.jsonl`), and `results/extended/logs/integrated_artifact_inventory.json`. See `docs/EXTENSION_DECISIONS.md` for all approved extension decisions (`EA1`–`EA6`, `X1`–`X5`).
