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

### Research Questions & Post-Hoc Extensions

Consistent with [`docs/EXPERIMENT_PROTOCOL.md`](docs/EXPERIMENT_PROTOCOL.md), `E1`/`E2` experiments address four core research questions:

- **RQ1 (Noise Sensitivity Baseline):** How does neural (`mlp`) test accuracy degrade relative to `xgboost` as synthetic IID Gaussian noise features increase (`N0` → `N25` → `N50` → `N100`)?
- **RQ2 (RF-Filter Effectiveness):** How does train-only Random Forest MDI feature selection (`rf_filter`) affect MLP performance on clean data (`E1`, `k = ceil(0.7 * d0)`) and reduce noise-induced accuracy degradation (`E2`, `k = d0`) compared with unpruned `mlp`?
- **RQ3 (RF-Filter vs. Matched-`k` Random Selection):** Does supervised `rf_filter` ranking outperform a label-free matched-`k` `random_selection` control under identical data splits and noise pools?
- **RQ4 (Selector Diagnostics & Computational Cost):** How effectively does RF-based feature selection retain original features and reject synthetic noise, and what additional computational cost does it introduce?

In addition to `E1`/`E2` across five datasets, two **post-hoc sensitivity analyses** (designed after inspecting Core test results) examine boundary conditions on Core datasets:

- **Block E3 (Sample-Size Sensitivity):** Evaluates `MiniBooNE` and `jannis` across nested training subsets (`5k` ⊂ `10k*` Core anchor ⊂ `full` training pool) under `N0` and `N100`.
- **Block E4 (Feature-Budget Sensitivity):** Evaluates `pol`, `MiniBooNE`, and `jannis` under `N100` across retention ratios `q ∈ {0.25, 0.50*, 0.75}` (`k = ceil(q * (d0 + dn))`) sliced from saved Core RF rankings.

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
├── analyze_results.py               # Core post-final validator, completeness gate (F2) & Figures 1-3
├── CHANGELOG.md                     # Release history (Core v1.0.0-core + v2.0.0 Integrated + X6)
├── CITATION.cff                     # Machine-readable citation metadata (CFF 1.2.0)
├── DECISIONS.md                     # Immutable Core decisions log (v1.0.0-core)
├── LICENSE                          # MIT License (original team software & associated docs)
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
> To **verify or reproduce offline analyses** from archived bundles on a fresh clone, obtain all **6 release archives** (`Core`, `Block A`, `Block E4`, `Block E3`, `X5 Rev1`, and `CS114_ML_Core_Pilot_Supplement_v1.1.zip`), verify checksums against [`docs/release/SHA256SUMS.txt`](docs/release/SHA256SUMS.txt), and safely extract the `results/` subtree following [`docs/release/RESTORATION_GUIDE.md`](docs/release/RESTORATION_GUIDE.md). Root [`.gitattributes`](.gitattributes) automatically preserves LF line endings for `/configs/*.yaml` and `/DECISIONS.md` even on Windows (`core.autocrlf=true`).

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

---

## 7. Release Archives & Historical Documentation Note

- **Integrated Release (`v2.0.0`):** [GitHub Release v2.0.0](https://github.com/TranManhHung206/tabular-ml-robustness/releases/tag/v2.0.0) hosts the six approved experiment/handoff archives (`Core`, `Block A`, `Block E4`, `Block E3`, `X5 Rev1`, and `CS114_ML_Core_Pilot_Supplement_v1.1.zip`) alongside [`docs/release/SHA256SUMS.txt`](docs/release/SHA256SUMS.txt), [`docs/release/RESTORATION_GUIDE.md`](docs/release/RESTORATION_GUIDE.md), and [`docs/X6_FINAL_ACCEPTANCE_REPORT.md`](docs/X6_FINAL_ACCEPTANCE_REPORT.md).
- **Immutable Core Baseline (`v1.0.0-core`):** [GitHub Release v1.0.0-core](https://github.com/TranManhHung206/tabular-ml-robustness/releases/tag/v1.0.0-core) preserves the frozen Tier 3 Core Study checkpoint (`13870772a8331aa8de53a7eae66f5e69f9083d40`).
- **Offline Restoration:** Follow [`docs/release/RESTORATION_GUIDE.md`](docs/release/RESTORATION_GUIDE.md) and [`docs/release/SHA256SUMS.txt`](docs/release/SHA256SUMS.txt) to verify SHA-256 digests, safely extract only the `results/` subtree, and reproduce all `6/6` Core and `21/21` Integrated summary tables offline.
- **Historical Archive Clarification (`X5-C1` & `X5 Rev1`):** The six release archives are preserved strictly as immutable historical snapshots. Certain block-level historical reports inside those archives contain wording later corrected in [`docs/EXTENSION_DECISIONS.md`](docs/EXTENSION_DECISIONS.md) (`X5-C1`) and `X5 Rev1` — specifically, `results/extended/e3/summary/E3_FINAL_REPORT.md` inside the E3 and X5 Rev1 archives misstates `patience=10`/`SGD`, whereas all `264/264` stored MLP-family runs actually used `torch.optim.Adam` and `patience=15`. Readers should consult the frozen YAML configurations (`configs/*.yaml`), raw `.meta.json` run records, and the consolidated `X5 Rev1` documentation for authoritative experimental settings.

---

## 8. Dataset Sources & Upstream Benchmark Attribution

This repository provides an **independent implementation** built directly on `scikit-learn`, `xgboost`, and `PyTorch` (`0` source files copied from the upstream benchmark repository). Raw OpenML datasets are **not** bundled in Git or release archives; live execution fetches them via `sklearn.datasets.fetch_openml` under each dataset's upstream terms:

- **Upstream Benchmark Reference:** Grinsztajn, Oyallon & Varoquaux (NeurIPS 2022), [`LeoGrin/tabular-benchmark`](https://github.com/LeoGrin/tabular-benchmark) (note: the upstream GitHub repository does not declare a `LICENSE` file; benchmark datasets are also distributed via OpenML and Hugging Face `inria-soda/tabular-benchmark`).
- **OpenML Dataset Attribution & License Metadata:**
  - **`MiniBooNE` (OpenML `44128` v6):** UCI MiniBooNE particle physics dataset (Roe et al., *Nucl. Instrum. Meth. A543*, 2005); transformed by Leo Grin. OpenML license metadata: **`CC0`**.
  - **`pol` (OpenML `44122` v10):** Binarized tabular classification dataset transformed by Leo Grin. OpenML license metadata uses legacy tag **`Public`** (full upstream license text `NOT_VERIFIED`).
  - **`jannis` (OpenML `45021` v9):** ChaLearn AutoML Challenge dataset (originally OpenML `41168`); transformed by Leo Grin. OpenML license metadata uses legacy tag **`Public`** (full upstream license text `NOT_VERIFIED`).
  - **`eye_movements` (OpenML `44130` v7):** Salojärvi et al. (*Inferring Relevance from Eye Movements: Feature Extraction*, Helsinki University of Technology Report A82 / NIPS 2005 Workshop); transformed by Leo Grin. OpenML license metadata uses legacy tag **`Public`** (full upstream license text `NOT_VERIFIED`).
  - **`house_16H` (OpenML `44123` v10):** Binarized 1990 US Census dataset (DELVE / Luis Torgo collection); transformed by Leo Grin. OpenML license metadata uses legacy tag **`Public`** (full upstream license text `NOT_VERIFIED`).

> *Note: Not all five datasets carry an explicit permissive SPDX license; only `MiniBooNE` specifies `CC0` in OpenML metadata, while the remaining four use OpenML's legacy `"Public"` metadata label without a verified upstream license document.*

---

## 9. Authors & Contributions

1. **Manh Hung Tran** ([@TranManhHung206](https://github.com/TranManhHung206)) — **Technical Lead**  
   Research design, literature review, experimental methodology, software implementation, experiment execution, data and artifact management, result analysis, reproducibility verification, research documentation, visualization, presentation preparation, project coordination, and repository and release management.
2. **Quang Hung Huynh** ([@QuangHungHuynh53](https://github.com/QuangHungHuynh53)) — **Research & Content Contributor**  
   Literature review, research content development, code review, reproducibility verification, writing and editing, presentation design, and presentation preparation.
3. **Minh Huan Trinh** ([@huanminhIT](https://github.com/huanminhIT)) — **Research & Content Contributor**  
   Literature review, research content development, writing and editing, presentation design, and presentation preparation.

---

## 10. AI Usage Disclosure

AI coding-agent assistance was used alongside human research and engineering direction to propose research and design options, implement and debug code, develop regression tests, automate experiment workflows, draft documentation, and assist with literature and result-analysis organization where supported by stored evidence. The project team retains authority over all research decisions, protocol freezes, approvals, result interpretations, and scientific conclusions. Executed quantitative metrics come strictly from archived local CPU runs (`env_f058bef6e78e`), distinct from AI-assisted interpretive text; not every individual decision, edit, or line of code is claimed to have undergone separate manual review. Safeguards include agent role rules, human approval gates, frozen YAML configurations, `84` passing regression tests, SHA-256 inventories, and offline restoration audits. This study does **not** evaluate AI coding-agent effectiveness. See [`docs/AI_USAGE_DISCLOSURE.md`](docs/AI_USAGE_DISCLOSURE.md) for full details.

---

## 11. License & Scope

- **Original Software & Associated Documentation:** Licensed under the **MIT License** (see [`LICENSE`](LICENSE), `Copyright (c) 2026 Manh Hung Tran, Quang Hung Huynh, Minh Huan Trinh`). This license applies to original software and associated documentation owned and authorized for licensing by the authors, including the corresponding original software at the frozen **`v2.0.0`** checkpoint (the existing `v2.0.0` Git tag remains unchanged).
- **Exclusions:** The MIT License does **not** apply to third-party OpenML datasets, third-party Python dependencies in [`requirements.txt`](requirements.txt), upstream `LeoGrin/tabular-benchmark` materials, third-party figures, or any content outside the team's licensing authority. Blanket MIT or CC BY coverage is **not** applied automatically to historical research artifacts in release archives where separate usage rights have not been established.

---

## 12. How to Cite

### Citing This Study
See [`CITATION.cff`](CITATION.cff) or cite the frozen [`v2.0.0`](https://github.com/TranManhHung206/tabular-ml-robustness/releases/tag/v2.0.0) release:

```bibtex
@misc{tran2026tabularrobustness,
  title        = {Improving Neural Network Robustness to Irrelevant Features in Tabular Data through Feature Selection},
  author       = {Tran, Manh Hung and Huynh, Quang Hung and Trinh, Minh Huan},
  year         = {2026},
  version      = {2.0.0},
  howpublished = {\url{https://github.com/TranManhHung206/tabular-ml-robustness/releases/tag/v2.0.0}},
  note         = {Frozen release v2.0.0 (2026-12-03)}
}
```

### Citing the Original Benchmark Paper
```bibtex
@inproceedings{grinsztajn2022tree,
  title     = {Why do tree-based models still outperform deep learning on typical tabular data?},
  author    = {Grinsztajn, L{\'e}o and Oyallon, Edouard and Varoquaux, Ga{\"e}l},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS), Datasets and Benchmarks Track},
  volume    = {35},
  pages     = {507--520},
  year      = {2022}
}
```
