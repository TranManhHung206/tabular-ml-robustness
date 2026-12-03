# Improving Neural Network Robustness to Irrelevant Features in Tabular Data through Feature Selection

Controlled empirical study examining **Finding 2** (sensitivity of neural networks vs. tree-based models to uninformative features) from Grinsztajn, Oyallon & Varoquaux (*Why do tree-based models still outperform deep learning on typical tabular data?*, NeurIPS 2022). Evaluates whether combining nested IID Gaussian noise injection with Random Forest (MDI) feature selection (`rf_filter`) improves MLP robustness compared against full-feature `xgboost`, full-feature `mlp`, and a matched-`k` `random_selection` control under a unified, anti-leakage protocol.

> **Research Contribution Positioning:** Random Forest feature selection and Gaussian noise perturbation are both used in the original NeurIPS 2022 paper and are **not** claimed as novel algorithms. Our contribution is packaging clean pruning, nested noise stress-testing, matched-`k` dimensional controls, retention/rejection diagnostics, dataset expansion (5 datasets), post-hoc sample-size/feature-budget sensitivity analyses, and deduplicated compute accounting into one controlled experimental pipeline. This study is **not** an exact replication of Grinsztajn et al. (2022), and raw Accuracy metrics here must **not** be compared numerically against their Normalized Test Score.

---

## 1. Study Scope Summary (Core + Extended Study)

The repository integrates the immutable Core Study (`v1.0.0-core` checkpoint at commit `13870772a8331aa8de53a7eae66f5e69f9083d40`, preserved by tag) together with all Extended Study empirical blocks (**Block A**, **Block E4**, **Block E3**), the **X5 Rev1** offline integrated synthesis, and **X6** Core regression hardening into one unified codebase (**348 unique final predictor fits**, **72 unique final RF selector fits**, and **50 clean validation-only tuning fits**; **2,459.02s** deduplicated final CPU compute):

| Block | Config File & ID | Frozen Git Commit | Scope | Unique Final Predictors | Unique RF Fits | Status |
|---|---|---|---|---:|---:|---|
| **Core (`v1.0.0-core`)** | `configs/experiment.yaml` (`cfg_9a46b8673984`) | `13870772a8331aa8de53a7eae66f5e69f9083d40` (`v1.0.0-core`) | `pol`, `MiniBooNE`, `jannis` (`E1/E2`, `10k_cap`, 3 seeds) | 144 | 36 | Immutable & Archived |
| **Block A** | `configs/extension_a.yaml` (`extcfg_a_98b1bcf43bca`) | `b8acb26ec67c8ea48769afd5d1cf64ac0704e4c0` | `eye_movements`, `house_16H` (`E1/E2`, full E2 cap, 3 seeds) | 96 | 24 | Complete & Archived |
| **Block E4** | `configs/extension_e4.yaml` (`extcfg_e4_997e70624a3a`) | `ef9aa47b4fe6968103d2c07ec0176aafc430b87b` | `pol`, `MiniBooNE`, `jannis` (`N100`, budgets `q25/q50*/q75`, post-hoc) | 36 | 0 | Complete & Archived |
| **Block E3** | `configs/extension_e3.yaml` (`extcfg_e3_6188a6387f22`) | `ba30588c91cd9ad330aef5c031601a2112aca093` | `MiniBooNE`, `jannis` (`5k/10k*/full` × `N0/N100`, post-hoc) | 72 | 12 | Complete & Archived |

- **Key Integrated Empirical Findings (`X5 Rev1`, verified from stored artifacts):**
  - **Core E2 (`pol`, `MiniBooNE`, `jannis`):** `rf_filter` achieved positive mean $\Delta_{\text{RF}}$ (`Acc(RF-Filter) - Acc(MLP)`) in **9/9** noisy cells and **26/27** seed-level observations, and positive $\Delta_{\text{Ranking}}$ (`Acc(RF-Filter) - Acc(Random)`) in **9/9** cells (**26/27** seeds).
  - **5-Dataset Generalization (`Core + Block A`):** Improvement does **not** hold uniformly across all datasets. `eye_movements` is an important negative counterexample ($\Delta_{\text{RF}} = -3.47\text{ pp}$ at `N100`, $-4.35\text{ pp}$ at `N50`, $-3.06\text{ pp}$ in `E1`), showing that RF MDI pruning can harm neural performance depending on data structure even alongside `house_16H` gains ($+0.77\text{ pp}$ at `N100`). Across 5 datasets (`15` noisy cells), `rf_filter` beat `mlp` in **13/15** mean cells (**36/45** seeds) and beat `random_selection` in **12/15** mean cells (**35/45** seeds). Moreover, improving `mlp` rarely closed the gap to full-feature `xgboost`.
  - **Post-Hoc E3 & E4 Sensitivity:** Sample-size (`5k/10k*/full`) and feature-budget (`q25/q50*/q75`) effects are dataset-dependent; no optimal deployment budget is claimed from test metrics, and `E3` sample-size trends are confounded with total gradient optimizer updates (`epochs_run * steps_per_epoch`).

---

## 2. Repository Structure

```text
ML_experiment/
├── configs/
│   ├── experiment.yaml              # Immutable Core protocol & selected hyperparameters (v1.0.0-core)
│   ├── extension_a.yaml             # Frozen Block A config (eye_movements, house_16H)
│   ├── extension_e3.yaml            # Frozen Block E3 config (sample-size sensitivity)
│   └── extension_e4.yaml            # Frozen Block E4 config (feature-budget sensitivity)
├── data/README.md                   # OpenML dataset IDs & cache policy (data/cache/ is gitignored)
├── .gitattributes                   # Enforces LF line endings on /configs/*.yaml and /DECISIONS.md (X5-C2/raw-SHA256 contract)
├── docs/                            # Core/Extension protocols, specs, decisions, X6_FINAL_ACCEPTANCE_REPORT.md & release/ (SHA256SUMS.txt, RESTORATION_GUIDE.md)
├── notebooks/kaggle_runner.ipynb    # Thin fallback runner (NOT RUN; Local CPU is primary per D14)
├── results/                         # Gitignored artifacts & handoff archives (NOT included in git clone)
├── src/
│   ├── config.py                    # Core YAML validation, SHA-256 seeds, freeze manifest guards (A1/A4/F1)
│   ├── data.py                      # OpenML fetch, D6 policies, fixed 70/15/15 splits & validate_split_manifest (F1)
│   ├── preprocessing.py             # Train-only QuantileTransformer(output_distribution="normal")
│   ├── noise.py                     # Independent per-split N100 noise pools & nested N0/N25/N50/N100 injection
│   ├── feature_selection.py         # Train-only RF MDI Top-k & label-free Random matched-k selectors
│   ├── models.py                    # Unified PyTorch TabularMLP (Adam, patience=15) & XGBoost wrapper
│   ├── metrics.py                   # Accuracy, Macro-F1, ROC-AUC, paired drops/deltas, selector diagnostics
│   ├── storage.py                   # Atomic CSV/JSON writers, schema guards, execution-key resume/retry
│   ├── runner.py                    # Core dry-run, pilot, clean tuning (A2) & fail-closed final runner (F1)
│   ├── ext_config.py                # Extension contracts (EA1), path isolation, block freeze & SHA-256 inventories
│   ├── ext_runner.py                # Block A orchestration & strict audit
│   ├── ext_e4.py                    # Block E4 prefix slicing & strict audit
│   ├── ext_e3.py                    # Block E3 nested subsets, row-aligned noise bridge & audit
│   └── ext_analysis.py              # Strictly offline integrated E1/E2/E3/E4 analyzer & X5-C1/C2 guards
├── tests/                           # Core & Extension regression suite (incl. X6 F1/F2 tests)
├── run_experiment.py                # Core CLI entrypoint
├── analyze_results.py               # Core post-final validator, completeness gate (F2) & Figures 1-3
├── run_extension.py                 # Extension CLI entrypoint (preflight, tune, pilot, benchmark, freeze, final)
├── analyze_extension.py             # Block A/E3/E4 & offline `--block integrated` analyzer
├── CHANGELOG.md                     # Release candidate history (Core + Extended + X6 hardening)
├── DECISIONS.md                     # Immutable Core decisions log (v1.0.0-core)
└── requirements.txt                 # Pinned Python 3.12.9 CPU dependencies
```

---

## 3. Environment Setup (Local CPU Primary — `env_f058bef6e78e`)

- **Python:** `3.12.9` isolated virtual environment (`.venv`)
- **Primary Compute:** Local CPU (`cpu_threads=4`, RF `300 trees, n_jobs=4`, CPU PyTorch `2.15.0+cpu`, XGBoost `3.4.1`, scikit-learn `1.9.1`)

```powershell
# 1. Create and activate virtual environment (Python 3.12.9)
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install pinned dependencies and verify environment
python -m pip install -r requirements.txt
python -m pip check
```

---

## 4. Dataset Policies & Experimental Design

| Cohort | Dataset | OpenML ID (ver.) | Raw Rows | Processed Rows | `d0` | `n_train_used` | Approved D6 Integrity Policy |
|---|---|---|---:|---:|---:|---:|---|
| Core | `pol` | `44122` (v10) | `10,082` | `10,052` | `26` | `7,036` | `deduplicate_exact_before_split` (-30 exact rows) |
| Core | `MiniBooNE` | `44128` (v6) | `72,998` | `72,825` | `50` | `10,000` (5k/full in E3) | `drop_all_sentinel_rows_before_split` (-173 all-`-999` rows) |
| Core | `jannis` | `45021` (v9) | `57,580` | `57,580` | `54` | `10,000` (5k/full in E3) | `none` |
| Block A | `eye_movements` | `44130` (v7) | `7,608` | `7,608` | `20` | `5,325` | `none` |
| Block A | `house_16H` | `44123` (v10) | `13,488` | `13,487` | `16` | `9,440` | `deduplicate_exact_before_split` (-1 exact row) |

---

## 5. Verification, Offline Analysis & Frozen Reproducibility Workflows

> [!IMPORTANT]
> **Gitignored Artifacts Warning:** `results/` and `data/cache/` are intentionally gitignored. A fresh `git clone` contains **source code, configs, tests, and documentation only** — it does **not** automatically populate historical raw runs, split manifests, or cached OpenML datasets.
>
> To **verify or reproduce offline analyses** from archived bundles on a fresh clone, obtain all **6 proposed release archives** (`Core`, `Block A`, `Block E4`, `Block E3`, `X5 Rev1`, and `CS114_ML_Core_Pilot_Supplement_v1.1.zip`), verify checksums against [`docs/release/SHA256SUMS.txt`](docs/release/SHA256SUMS.txt), and safely extract the `results/` subtree following [`docs/release/RESTORATION_GUIDE.md`](docs/release/RESTORATION_GUIDE.md). Root [`.gitattributes`](.gitattributes) automatically preserves LF line endings for `/configs/*.yaml` and `/DECISIONS.md` even on Windows (`core.autocrlf=true`).

### A. Offline Verification Commands (No Training / No OpenML Downloads)

```powershell
# 1. Run full regression suite (Core + Extended + X6 F1/F2 hardening)
.\.venv\Scripts\python.exe -m pytest -q

# 2. Verify dry-run matrix counts (144 Core, 96 Block A, 72 E3, 36 E4 new predictors)
.\.venv\Scripts\python.exe run_experiment.py --config configs/experiment.yaml --tier tier3 --dry-run
.\.venv\Scripts\python.exe run_extension.py --config configs/extension_a.yaml --block a --dry-run
.\.venv\Scripts\python.exe run_extension.py --config configs/extension_e3.yaml --block e3 --dry-run
.\.venv\Scripts\python.exe run_extension.py --config configs/extension_e4.yaml --block e4 --dry-run

# 3. Offline Core verification into isolated directory (returns exit code 0 iff FULL_MATRIX_PASS)
.\.venv\Scripts\python.exe analyze_results.py --freeze-manifest results/manifests/freeze_manifest.json --raw-dir results/raw --out-dir results/x6_verify_core

# 4. Offline Integrated analysis into isolated directory (strictly read-only; enforces X5-C1 & X5-C2)
.\.venv\Scripts\python.exe analyze_extension.py --block integrated --out-dir results/extended/integrated_x6_verify

# 5. Re-verify immutable Core & Block SHA-256 inventories
.\.venv\Scripts\python.exe run_extension.py --config configs/extension_a.yaml --block a --verify-core-inventory results/extended/logs/core_inventory_baseline.json
```

### B. Live Execution Guard & Historical Frozen Commits

> [!WARNING]
> **Do NOT run `--final` live on the latest branch `HEAD` using historical freeze manifests.** Live `--final` enforces fail-closed Git commit matching (`manifest["git_commit"] == HEAD`), clean tracked trees, `environment_id` matching (`env_f058bef6e78e`), and full split manifest integrity (`validate_split_manifest`). Historical final runs were executed at their exact frozen commits (`13870772` for Core, `b8acb26e` for Block A, `ef9aa47b` for Block E4, `ba30588c` for Block E3). To re-run live under an existing freeze manifest, you must check out the corresponding frozen commit and match the approved environment; otherwise generate a new branch freeze manifest after clean preflight/tuning.

Core CLI workflows (`--preflight`, `--pilot`, `--tune --resume`, `--generate-freeze-manifest`, `--final`) remain in [run_experiment.py](run_experiment.py) and [run_extension.py](run_extension.py). Post-X6 analyzer [analyze_results.py](analyze_results.py) preserves missing cells/SDs as `NA` (no `0.0` imputation) and requires completeness by default (use `--allow-incomplete` only for diagnostic partial batches; `--pilot-summary` continues returning exit code `0`).

---

## 6. Known Limitations

- **Oracle-informed `k` in E2:** Fixing `k = d0` controls retained dimensionality without revealing which columns are noise, but assumes `d0` is known from synthetic noise construction.
- **MDI importance bias:** `RandomForestClassifier.feature_importances_` can favor continuous/high-cardinality features (including continuous Gaussian noise), contributing to dataset-dependent failure modes such as `eye_movements`.
- **Single fixed split + 3 repeat seeds:** Repeats vary noise/model/selection RNG streams on one fixed `70/15/15` split; `mean ± sample SD (ddof=1)` is descriptive only and does **not** establish statistical significance.
- **Post-hoc E3/E4 confounding:** Reusing Core holdouts and keeping fixed `max_epochs=100, batch_size=256` means E3 training-size trends vary total gradient updates simultaneously; no causal or optimal budget claims are warranted.
- **Verification scope & operational controls (X6):** Archive/metadata audits confirm absence of triggering F1/F2 defects in stored artifacts but do not independently re-verify bit-exact historical training trajectories; Windows junction checks in tests rely on mocked helpers; batch authorization manifests act as operational audit controls rather than cryptographic signatures.
- **Kaggle thin runner:** [notebooks/kaggle_runner.ipynb](notebooks/kaggle_runner.ipynb) is provided as a fallback only (**NOT RUN**; Local CPU `env_f058bef6e78e` is the sole executed environment).
