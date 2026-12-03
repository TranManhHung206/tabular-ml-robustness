# EXTENSION_IMPLEMENTATION_PLAN.md — Kế hoạch Triển khai Extended Study (X0 Analysis & Planning)

**Đề tài chính thức:** *Improving Neural Network Robustness to Irrelevant Features in Tabular Data through Feature Selection*  
**Phạm vi:** Post-hoc follow-up trên branch `research/extended-study` gồm **Block A** (Dataset Expansion: `eye_movements`, `house_16H`), **Block B / E3** (Training Sample Size Sensitivity: `5,000`, `10,000`, `full`), và **Block C / E4** (Feature Budget Sensitivity: `25%`, `50%`, `75%` trên `N100`).  
**Trạng thái hiện tại:** `AMENDED & APPROVED FOR X1 ONLY` — Đã cập nhật theo Review Amendments **EA1–EA6** và Approved Decisions **ED1–ED6** (27/11/2026). Không sửa `configs/experiment.yaml`, `DECISIONS.md`, `src/preprocessing.py` (chờ kết quả preflight A), và các core artifacts.

---

## 0. Review Amendments Applied (EA1–EA6, Approved 2026-11-27)

- **EA1 — Independent Block Freeze Lifecycle:** Tách cấu hình thành 3 file độc lập `configs/extension_a.yaml`, `configs/extension_e3.yaml`, `configs/extension_e4.yaml` (giữ `configs/experiment.yaml` byte-identical). Mỗi block có config hash, exact matrix scope, frozen commit, dependency fingerprints và freeze manifest riêng (`results/extended/{block}/manifests/freeze_manifest_{block}.json`). Phân biệt rõ **live execution verification** (`HEAD == manifest.git_commit` + clean tracked tree) với **historical artifact verification** (đối chiếu artifacts theo historical manifest tương ứng, không ép `historical git_commit == live HEAD` hay vô hiệu hóa live commit guard).
- **EA2 — Conditional Preprocessing Fix:** **Chưa sửa `src/preprocessing.py` trong X1.** Chạy preflight Block A trước; nếu 2 dataset mới đều `none` về missing-value handling thì giữ nguyên `src/preprocessing.py`. Nếu phát hiện dataset cần missing policy riêng, kiểm tra hỗ trợ thực tế và ưu tiên adapter ở tầng extension hoặc xin duyệt riêng kèm regression test.
- **EA3 — E3 Scientific Invariants:** Bổ sung audit data-integrity trên toàn bộ `train_full` (gồm cả `train_discarded`), kiểm tra duplicate feature vectors xuyên `train_full`/`val`/`test`, giữ nguyên `E2/N100` selector seed semantics cho mọi sample size, bảo đảm `random_selection` cho cùng `selected_indices` giữa các sizes khi `(seed, d, k)` bất biến, refit `rf_filter` trên từng subset mới, pilot/benchmark chỉ sinh train/val noise (tuyệt đối không tạo/truy cập test noise/metrics), chỉ xác minh actual test-noise fingerprints sau final authorization, và kiểm tra equivalence đầy đủ của 10k anchors trước khi reuse.
- **EA4 — Full-Data Benchmark (`X3` Gate, chưa chạy tại X1):** Validation-only benchmark gồm đúng 4 cấu hình trên seed `42`, Local CPU (`cpu_threads=4`, RF `n_jobs=4`), approved hyperparameters: (1) `MiniBooNE full, N0 MLP`, (2) `MiniBooNE full, N100 MLP`, (3) `MiniBooNE full, N100 RF-Filter MLP`, (4) `jannis full, N100 RF-Filter MLP`. Đo `wall_clock`, `selector_time`, `train_time`, `peak_memory`, `epochs_run`, `best_epoch`, và `optimizer_updates`. Không retune hoặc sửa scientific config dựa trên benchmark.
- **EA5 — E4 Reuse & Timing Semantics:** Trước freeze E4 phải kiểm chứng đầy đủ source provenance, effective hyperparameters, ordered row IDs, preprocessing recipe, noise fingerprints, selector seed/config, `selected_indices` và artifact hashes. Không khẳng định bit-exact training equivalence chỉ từ metadata matching; nêu rõ Random subsets giữa các budgets `25/50/75%` không được đảm bảo lồng nhau; tách 4 thành phần chi phí: (i) `actual_new_rf_fit_time` (`0.0` khi reuse), (ii) `actual_selection_overhead` (slicing/random draw), (iii) `historical_source_rf_fit_time` (tra từ source, không double-count), (iv) `estimated_standalone_end_to_end_time`.
- **EA6 — Complete Core Artifact Preservation:** Mở rộng core SHA-256 inventory thành 7 nhóm đầy đủ (frozen config/decisions, raw CSVs+sidecars, selected_features JSONs+rankings, preflight/split/freeze/env manifests, tuning artifacts, summary CSVs/figures/logs, original handoff ZIP + external backup ZIP) và kiểm tra **trước và sau mỗi block** (`X1`, `X2`, `X4`, `X3`, `X5`).

---

## 1. Đánh giá Trạng thái Repository, Git/Environment & Bảo toàn Core (`EV0.1`)

### 1.1. Trạng thái Git & Branch (Kiểm chứng chỉ đọc)
- **Current branch (`git branch --show-current`):** `research/extended-study`
- **Current `HEAD` (`git rev-parse HEAD`):** `13870772a8331aa8de53a7eae66f5e69f9083d40`
- **Core immutable refs:** `main` = `13870772a8331aa8de53a7eae66f5e69f9083d40`, `v1.0.0-core^{commit}` = `13870772a8331aa8de53a7eae66f5e69f9083d40`
- **Tracked working tree:** **Sạch** (0 file tracked bị sửa đổi).
- **Untracked Extension Kit files hiện có (6 files):** `EXTENSION_BOOTSTRAP_PROMPT.md`, `EXTENSION_KIT_README.md`, `docs/EXTENDED_STUDY_PLAN.md`, `docs/EXTENSION_AGENT_RULES.md`, `docs/EXTENSION_PROTOCOL.md`, `docs/EXTENSION_VERIFICATION_CHECKLIST.md` (cộng với kế hoạch này `docs/EXTENSION_IMPLEMENTATION_PLAN.md`).
- **Hệ quả kỹ thuật:** Vì còn untracked files trên branch, `collect_environment_metadata()` hiện báo `git_dirty: True`, sẽ chặn `validate_freeze_manifest` cho đến khi các tài liệu extension được commit hợp lệ sau phê duyệt.

### 1.2. Môi trường Thực thi Hiện tại
- **Verified `environment_id`:** `env_f058bef6e78e`
- **Hardware & OS:** Windows 11 (`AMD64`, `16` logical CPUs, `15.69 GB` RAM), Local CPU (`cpu_threads=4`, RF `n_jobs=4`, `cuda_available=false`).
- **Runtime stack (`.venv` Python `3.12.9`):** `numpy 2.5.5`, `pandas 3.1.1`, `scikit-learn 1.9.1`, `scipy 1.18.1`, `xgboost 3.4.1`, `torch 2.15.0+cpu`, `PyYAML 6.0.4`, `matplotlib 3.11.2`, `seaborn 0.13.2`, `pytest 9.2.0`.

### 1.3. Kiểm toán Bảo toàn & Khả năng Tái sử dụng Artifacts Core (Read-Only)
1. **Core config & manifest bất biến:**
   - `configs/experiment.yaml`: byte SHA-256 = `9d1ac8f5a3d8fad7d78cdcede13f3026f8dfc70804b05cabf2eb4935f989f0c8`, canonical `config_sha256` = `9a46b8673984b49863f7b6ebc4e46913d7e57ac212694700fd534de2f65df525` (`cfg_9a46b8673984`).
   - `results/manifests/freeze_manifest.json`: `946` bytes, SHA-256 = `808f90136f0131f28ccbb918f5c911e0ea766119d2b9420025d5ea888e72c2e3`.
   - Core Handoff ZIP (`results/handoff/CS114_ML_Experiment_Handoff_Tier3_cfg_9a46b8673984.zip`) và External Backup (`d:\CS114_ML\ML_experiment_core_backup\CS114_ML_Experiment_Handoff_Tier3_cfg_9a46b8673984.zip`): cả hai tồn tại, `1,821,150` bytes, SHA-256 = `b80eda48f6c0b81b6432e80e33faa577e4daf11cf6a47916949f4200729f9924`.
2. **Cache OpenML cục bộ (`data/cache/`):**
   - Hiện chỉ có `44122` (`pol`), `44128` (`MiniBooNE`), `45021` (`jannis`).
   - `44130` (`eye_movements`) và `44123` (`house_16H`) **CHƯA được tải / CHƯA có trong cache**.
3. **Split manifests core (`results/manifests/split_{pol,MiniBooNE,jannis}.json`) — E3 Nested Subset Feasibility:**
   - Cả 3 manifest lưu đầy đủ `train_full_indices`, `train_used_indices`, `train_discarded_indices`, `val_indices`, `test_indices` và các mảng `*_original_row_ids` tương ứng, tất cả đã được **sort tăng dần**.
   - Xác minh `train_used ∪ train_discarded == train_full` (disjoint hoàn toàn) cả trên vị trí processed và `original_row_ids`:
     - `pol` (`split_2bee03994f2d`): `n_train_full = 7,036 = n_train_used`, `val = 1,508`, `test = 1,508`.
     - `MiniBooNE` (`split_4b3419ea9aea`): `n_train_full = 50,977` (`10,000 used + 40,977 discarded`), `val = 10,924`, `test = 10,924`.
     - `jannis` (`split_1ac1dba4e0fa`): `n_train_full = 40,306` (`10,000 used + 30,306 discarded`), `val = 8,637`, `test = 8,637`.
4. **E3 10k Anchor Sources (`MiniBooNE` & `jannis`, `N0`/`N100`):**
   - **`36/36` unique core records** hiện diện trong `results/raw/` với `n_train == 10000`, khớp 100% `cfg_9a46b8673984`, commit `13870772a8331aa8de53a7eae66f5e69f9083d40`, và `env_f058bef6e78e` (+ `12` N0 identity aliases = `48` logical source rows).
5. **E4 Ranking, Random & MLP Anchor Reuse (`pol`, `MiniBooNE`, `jannis` × `[42, 21, 84]`):**
   - **`9/9` RF Rankings verified:** Mỗi file JSON trong `results/selected_features/final/` cho `E2/N100/rf_filter` chứa đủ `rf_ranking_indices` (hoán vị đúng của `0..2*d0-1`), `rf_importances` hữu hạn không âm, tie-break khớp `(-importance, index)`, `sorted(ranking[:d0]) == selected_indices`, và `selector_seed` khớp `derive_selector_seed(..., "E2", "N100", "rf_filter")`.
   - **`9/9` Random Anchors verified:** `sorted(np.random.default_rng(selector_seed).choice(2*d0, size=d0, replace=False))` khớp từng phần tử với `selected_indices` lưu trong JSON.
   - **`9/9` MLP Reference Records verified:** Đều `status="success"` và có cùng `noise_fingerprint` với `rf_filter`/`random_selection` cùng `(dataset, seed)`.
6. **Danh sách chưa kiểm chứng (`NOT VERIFIED` trong X0):**
   - Schema, version OpenML thực tế, tỷ lệ lớp, missing/nonfinite/constant columns, exact/conflicting duplicates, sentinel values và cross-split duplicates của `eye_movements` (`44130`) và `house_16H` (`44123`).
   - Wall-clock runtime, số epochs, peak RAM thực tế của `MiniBooNE` (`50,977` train rows) và `jannis` (`40,306` train rows) khi train full-data MLP và RF selector trên CPU 4 threads.

---

## 2. Bản đồ Tái sử dụng & Thay đổi theo Module + Kiến trúc Đề xuất

### 2.1. Module-by-Module Reuse & Change Map

| Module / File | Contracts có thể Tái sử dụng nguyên trạng | Điểm Hardcoded / Giới hạn khi mở rộng | Mức độ / Hướng xử lý đề xuất |
|---|---|---|---|
| `src/config.py` | `load_config` (L56), `validate_config` (L69), `derive_seed` (L117), `derive_noise_seeds` (L124), `derive_model_seed` (L136), `collect_environment_metadata` (L337) | `VALID_EXPERIMENTS = {"E1","E2"}` (L20); `derive_selector_seed` (L156) chỉ nhận E1/E2; `compute_scientific_cell_key` (L210) thiếu `study/block`, `n_train`/`subset_id`, `k`; `generate_freeze_manifest`/`validate_freeze_manifest` (L382–510) gắn cứng `1 split_id/dataset` & schema core. | **Giữ nguyên 100%** để bảo toàn regression core. Thêm `src/ext_config.py` chứa `resolve_safe_extension_path`, `derive_e3_extra_noise_seed`, `compute_ext_cell_key`, `compute_ext_tuning_key`, `compute_ext_execution_key`, `generate_extension_freeze_manifest`, `validate_extension_freeze_manifest`. |
| `src/data.py` | `fetch_openml_dataset` (L66, `liac-arff` + `auto`), `compute_dataframe_snapshot_sha256` (L113), `encode_binary_target` (L138), `analyze_duplicates` (L300), `apply_duplicate_policy` (L397), `inspect_dataset` (L498), `build_training_bundle` (L684), `build_holdout_bundle` (L724), `load_training_bundle_for_dataset` (L753) | `create_fixed_splits` (L183) dùng `train_cap` từ một vị trí cho toàn train_full — gọi lại với `train_cap=5000` không đảm bảo `S5 ⊂ S10` (chỉ tình cờ lồng nếu subsample cùng source; không kiểm soát được và ghi đè `split_id`). | **Giữ nguyên** cho Block A & core; trong `src/ext_e3.py` thêm `create_or_load_e3_subset_manifest()` đọc read-only `results/manifests/split_<ds>.json`, lấy mẫu stratified `5,000` **từ `train_used_indices` (10k)** bằng `subsample_seed=43`, và dựng `TrainingBundle`/`HoldoutBundle` theo từng subset mà không sửa `split_*.json` core. |
| `src/preprocessing.py` | `FittedPreprocessor` (L15), `fit_preprocessor` (L51), `transform_features` (L97), `preprocess_training_bundle` (L108) | **BUG tiềm ẩn tại L57:** `missing_policy = cfg["split"].get("missing_policy", "pending_preflight")` đọc key toàn cục `cfg["split"]` thay vì `get_dataset_policy(dataset_name, cfg, "missing_policy")`. | **GIỮ NGUYÊN ở X1 (EA2):** Chạy preflight A trước; chỉ dùng adapter ở tầng extension hoặc xin duyệt riêng nếu Block A thực sự cần missing-value policy riêng. |
| `src/noise.py` | `NOISE_MULTIPLIERS` (L13), `compute_dn` (L41), `compute_actual_noise_ratio` (L53), `generate_split_noise_pool` (L60), `inject_noise_split` (L68), `inject_training_bundle_noise` (L94) | `generate_split_noise_pool(n_rows, d0, seed)` tạo ngẫu nhiên theo **thứ tự vị trí hàng `0..n_rows-1`** của tập hiện tại. Nếu gọi trực tiếp trên `S5` hoặc `Sfull`, cùng seed sẽ gán vector nhiễu khác nhau cho cùng 1 `original_row_id`! | **Giữ nguyên** cho Block A & E4; trong `src/ext_e3.py` xây `build_e3_row_aligned_noise_pool()` tái tạo pool 10k chuẩn (khớp fingerprint core), tạo pool bổ sung `train_full \ S10` qua seed domain-separated `E3_train_extra_v1`, map theo `original_row_id` rồi slice cho `S5`/`S10`/`Sfull`. |
| `src/feature_selection.py` | `SelectionResult` (L14), `select_rf_features` (L38, trả về full `rf_ranking_indices` & `rf_importances`), `select_random_features` (L87), `apply_selected_features` (L106) | `compute_k(experiment, d0, e1_keep_ratio)` (L27) chỉ hỗ trợ `"E1"` (`ceil(0.7*d0)`) và `"E2"` (`d0`). | **Giữ nguyên** cho core/A/E3; trong `src/ext_e4.py` thêm `compute_e4_k(d0, dn, keep_ratio)` (`k = ceil(q * (d0 + dn))`) và `slice_reused_rf_ranking(ranking_indices, k)` (lấy `ranking[:k]` rồi sort tăng dần theo input order). |
| `src/models.py` | `TabularMLP` (L20), `ModelFitResult` (L48), `predict_proba_mlp` (L71), `evaluate_model` (L96), `train_mlp` (L127), `train_xgboost` (L256) | Không trả về `optimizer_updates` (`sum(len(train_loader))` × epochs hoặc `epochs_run * ceil(n_train/256)`) và `best_epoch_updates` trực tiếp trong `ModelFitResult` (L48); không có lỗi nhưng E3 cần log số bước cập nhật. | **Giữ nguyên** hoàn toàn `src/models.py`! Tính chính xác `steps_per_epoch = math.ceil(n_train / batch_size)` (`DataLoader` mặc định `drop_last=False` tại L177), `total_optimizer_updates = epochs_run * steps_per_epoch`, `best_epoch_updates = best_epoch * steps_per_epoch` ở tầng `ext_runner.py` / metadata. |
| `src/metrics.py` | `compute_predictive_metrics` (L12), `compute_selection_diagnostics` (L43, hoạt động đúng cho **mọi `k` bất kỳ** ở E4!), `compute_robustness_drops` (L79), `compute_paired_deltas` (L90), `aggregate_mean_sd` (L101) | Hoàn toàn tổng quát cho mọi dataset/budget/k. | **Tái sử dụng 100%, không cần sửa.** |
| `src/storage.py` | `CANONICAL_CSV_COLUMNS` (L13), `write_json_atomic` (L74), `write_csv_atomic` (L85), `write_run_record_atomic` (L99), `write_failed_run_atomic` (L127), `next_attempt_id` (L153), `find_completed_execution` (L175) | `CANONICAL_CSV_COLUMNS` thiếu cột nhận diện block/subset/reuse (`study_block`, `subset_id`, `budget_ratio`, `rf_fit_reused`, `source_run_id`, `selector_time_actual`, `counterfactual_end_to_end_time`, `optimizer_updates`). | **Giữ nguyên** `CANONICAL_CSV_COLUMNS` cho Block A (hoặc ghi 37 cột core tương thích) + lưu đầy đủ trường mở rộng vào `.meta.json` và dùng `EXTENSION_CSV_COLUMNS` (hoặc schema chung trong `ext_config.py`/`ext_runner.py`) cho summary & raw extension. |
| `src/runner.py` | Helper patterns `_lookup_candidate`, `run_tuning`, `run_pilot` | `enumerate_unique_cells` (L77), `enumerate_expected_aliases` (L98), `summarize_matrix_counts` (L114), `run_final` (L746) hardcoded cho E1/E2 16 fits/dataset/repeat, 1 `split_id`, `pool_cache[(ds, seed)]`, và không đọc `core_sources`. | **Không sửa** `src/runner.py` để bảo toàn core. Tạo `src/ext_runner.py` tái gọi các hàm ML từ `src/data.py`, `src/preprocessing.py`, `src/noise.py`, `src/feature_selection.py`, `src/models.py`, `src/storage.py`. |
| `run_experiment.py` | Toàn bộ CLI core | Default `--config configs/experiment.yaml` và `--out results/manifests/freeze_manifest.json` (L42, L50). | **Không sửa** `run_experiment.py`! Tạo entrypoint riêng **`run_extension.py`** đòi hỏi `--block {a,e3,e4}`, chặn mọi đường dẫn trỏ về `results/raw`, `results/manifests/freeze_manifest.json`, hoặc `configs/experiment.yaml` (fail-closed). |
| `analyze_results.py` | Helpers `_to_float_or_none`, `_plot_figure1_e1`..`_plot_figure3_diagnostics` | Default `--raw-dir results/raw`, `--out-dir results` (L639–640), hardcode `enumerate_unique_cells`, `180` logical rows. | **Không sửa** `analyze_results.py`. Tạo **`analyze_extension.py`** xử lý độc lập từng block (`--block a|e3|e4|integrated`), đọc core `results/` chỉ ở chế độ read-only khi nối với `core_sources` đã kiểm chứng provenance. |
| `tests/` | 7 file tests core (`30 passed`) | Đã kiểm chứng core V0–V6. | Thêm `tests/test_extension_*.py` độc lập kiểm chứng EV1–EV5; chạy lại toàn bộ core tests ở X1 (`EV1.2`). |

### 2.2. So sánh Phương án Kiến trúc & Lựa chọn Đề xuất
- **Phương án A (Sửa in-place vào `src/config.py`, `src/runner.py`, `run_experiment.py`, `analyze_results.py`):** Rủi ro cao phá vỡ hành vi `v1.0.0-core`, tăng xác suất ghi đè mặc định vào `results/`, làm phình nhánh điều kiện `if block == ...` trong core runner. **Loại bỏ.**
- **Phương án B (Khuyến nghị & Đã duyệt ED1 — Minimal Isolated Extension Layer):** Giữ nguyên toàn bộ core entrypoints (`run_experiment.py`, `analyze_results.py`), `configs/experiment.yaml`, `DECISIONS.md`, `src/preprocessing.py` (EA2) và core tests. Thêm:
  - 3 block configs độc lập (EA1) & decisions riêng: `configs/extension_a.yaml`, `configs/extension_e3.yaml`, `configs/extension_e4.yaml`, `docs/EXTENSION_DECISIONS.md`
  - Modules riêng gọn nhẹ: `src/ext_config.py`, `src/ext_e3.py`, `src/ext_e4.py`, `src/ext_runner.py`
  - Entrypoints riêng: `run_extension.py`, `analyze_extension.py`
  - Tests riêng: `tests/test_extension_x1.py`, `tests/test_extension_a_and_regression.py`, `tests/test_extension_e3_e4.py`, `tests/test_extension_analysis.py`.

---

## 3. Đánh giá Feasibility Khoa học & Bảng Đăng ký Conflicts / Risks

### 3.1. Feasibility Block A — Dataset Expansion (`eye_movements` 44130, `house_16H` 44123)
- **Feasibility:** **Cao.** Cả 2 datasets đã khai báo sẵn trong `configs/experiment.yaml` mục `fallbacks` (`openml_id: 44130`, `44123`; `expected_binary: true`, `expected_numeric: true`). Toàn bộ pipeline `inspect_dataset`, `create_fixed_splits`, `preprocess_training_bundle`, `inject_noise_split`, E1/E2 runner và tuning grid 5+5 đều tương thích trực tiếp.
- **Rủi ro mở:** Chưa tải dataset thật nên chưa biết có exact/conflicting duplicates, missing/constant values hay non-binary/categorical quirks (cần D6-A preflight gate trước khi tuning/pilot/freeze). Lưu ý `configs/experiment.yaml` không được sửa khi thêm `eye_movements`/`house_16H`: hai dataset này chỉ kích hoạt trong `configs/extension.yaml`.

### 3.2. Feasibility Block B / E3 — Training Sample Size Sensitivity (`MiniBooNE`, `jannis`; `5k / 10k / full`)
- **Feasibility:** **Khả thi có điều kiện (cần thiết kế subset & row-aligned noise bridge mới + benchmark X3).**
  - Cả 2 datasets có `train_full` lớn hơn `10,000` rõ rệt (`50,977` và `40,306`), và `36/36` anchor 10k từ Core Study đã xác minh đủ điều kiện tái sử dụng.
  - Tuy nhiên `QuantileTransformer(max_n_quantiles=1000, subsample=100000)` chỉ `fit` tối đa `50,977` hàng (`< 100,000` subsample limit), nên khác biệt giữa `5k`, `10k`, `full` được phản ánh trọn vẹn vào transformer.
  - **Cảnh báo khoa học (Compute Confound):** Vì `batch_size=256`, `max_epochs=100`, `patience=15` cố định theo công thức core (`EP3`), mỗi epoch trên `5k`, `10k`, `jannis full (40,306)` và `MiniBooNE full (50,977)` thực hiện lần lượt **`20`, `40`, `158` và `200` optimizer updates/epoch** (`ceil(n_train/256)`). Do đó E3 đo ảnh hưởng tổng hợp của **sample size dưới recipe tối ưu cố định** (fixed epoch/LR/patience budget), không tách riêng hoàn toàn khỏi số gradient steps.

### 3.3. Feasibility Block C / E4 — Feature Budget Sensitivity (`25% / 50% / 75%` tại `N100`)
- **Feasibility:** **Rất cao (tái sử dụng toàn bộ `9/9` rankings đã xác minh).**
  - `k = ceil(q * 2 * d0)` cho ra:
    - `pol` ($d_0=26, d=52$): $k \in \{13, 26, 39\}$
    - `MiniBooNE` ($d_0=50, d=100$): $k \in \{25, 50, 75\}$
    - `jannis` ($d_0=54, d=108$): $k \in \{27, 54, 81\}$
  - Lưu ý `q = 0.50` cho `k = d0` trùng khớp chính xác với core E2/`N100`; và `9/9` core `rf_filter`, `9/9` core `random_selection`, `9/9` core `mlp` đã xác minh khớp bit-exact không cần fit lại.
  - Lưu ý khoa học (`EP4.2`): dùng `default_rng(selector_seed).choice(2*d0, size=k, replace=False)` giữ nguyên thuật toán và neo 50% core, nhưng tập con Random ở `25%/50%/75%` **không lồng nhau** (`R_25 ⊄ R_50 ⊄ R_75`), khác với RF (`RF_25 ⊂ RF_50 ⊂ RF_75`). Phải ghi rõ hạn chế này thay vì tự ý đổi sang permutation lồng.

### 3.4. Bảng Đăng ký Conflicts & Risks (`C1`–`C9`)

| ID | Vị trí nguồn | Mức độ | Hậu quả nếu không xử lý | Phương án xử lý đề xuất |
|---|---|---|---|---|
| **C1** | `src/preprocessing.py:57` | **HIGH** | `fit_preprocessor` đọc `cfg["split"]["missing_policy"]` toàn cục thay vì policy từng dataset (`get_dataset_policy`). Nếu `eye_movements` hoặc `house_16H` cần `median_impute` trong khi dataset khác là `none`, có thể fail hoặc vô tình impute nhầm dataset. | Cập nhật backward-compatible `fit_preprocessor` / `preprocess_training_bundle` để đọc policy theo `dataset_name`, giữ nguyên default khi không truyền `dataset_name`. |
| **C2** | `src/noise.py:60–91` | **HIGH** | `generate_split_noise_pool` gán Gaussian vector theo vị trí hàng `0..n_rows-1`. Nếu chỉ chạy lại với `n_rows=5000` hay `50977`, cùng seed sẽ sinh nhiễu **hoàn toàn khác** trên các `original_row_id` dùng chung với anchor 10k core! | Triển khai **Row-Aligned Noise Bridge** (`src/ext_e3.py`): tái tạo pool 10k gốc (kiểm khớp SHA-256 fingerprint core), sinh pool bổ sung cho `train_full \ S10` bằng stream domain-separated `E3_train_extra_v1`, map theo `original_row_id` và slice về `S5`/`S10`/`Sfull`. |
| **C3** | `src/data.py:183–286` | **HIGH** | Gọi lại `create_fixed_splits(train_cap=5000)` có thể không đảm bảo `S5 ⊂ S10` về mặt thiết kế, đồng thời sinh `split_id` khác không tương thích mapping anchor. | Đọc read-only core `split_<ds>.json`, lấy mẫu stratified `5,000` **chỉ từ `train_used_indices` (10k)** bằng `subsample_seed=43` → lưu vào `results/extended/e3/manifests/subsets_<ds>.json`. |
| **C4** | `run_experiment.py:42,50`, `analyze_results.py:639–640`, `.gitignore:21` | **HIGH** | Cả `main` và `research/extended-study` dùng chung thư mục `results/` bị gitignore; mặc định CLI core trỏ thẳng vào `results/raw`, `results/manifests/freeze_manifest.json`. Rủi ro ghi đè hoặc trộn kết quả core! | Tách riêng `run_extension.py` & `analyze_extension.py`; triển khai `resolve_safe_extension_path()` bắt buộc path kết quả nằm trong `results/extended/{block}/`, từ chối `..`, đường dẫn tuyệt đối, symlink/junction và từ chối mọi path ngoài vùng `results/extended/`. |
| **C5** | `src/config.py:20,156,210,382` | **HIGH** | Core `cell_key` không có `subset_id`, `n_train`, `budget_ratio`/`k`; `generate_freeze_manifest` chỉ lưu 1 `split_id/dataset` và check `configs/experiment.yaml`. | Thêm namespace identity riêng (`extcell_`, `exttune_`, `extexec_`) và `generate_extension_freeze_manifest` scope theo block (`a`/`e3`/`e4`), khóa đủ `subset_ids`, `budgets`, `reuse_source_hashes`. |
| **C6** | `src/models.py:177` | **MEDIUM** | E3 cố định `batch_size=256`, `max_epochs=100`, `patience=15` làm số optimizer steps/epoch tăng gấp `2×` (`5k→10k`) và `4×–5×` (`10k→full`). | Không đổi training recipe (`EP3`); log bắt buộc `epochs_run`, `best_epoch`, `optimizer_updates_total`, `best_epoch_updates`, và ghi rõ diễn giải fixed-recipe confound. |
| **C7** | `src/feature_selection.py:87`, `src/runner.py:929` | **MEDIUM** | E4 Random Control không lồng nhau across `25/50/75%`; reuse RF ranking có `selector_time=0` dễ gây hiểu nhầm chi phí end-to-end khi so sánh với MLP/XGBoost. | Ghi rõ trong E4 schema 2 cột tách biệt: `selector_time_actual` (`0.0` + prefix slice time) vs `counterfactual_end_to_end_time` (`source_rf_fit_time + slice_time + train_time`), đánh dấu `rf_fit_reused=true` & `source_ranking_id`. |
| **C8** | Working tree & `README.md:142` | **MEDIUM** | 6 file kit untracked làm `git_dirty=True` (sẽ làm `validate_extension_freeze_manifest` fail closed); `README.md:142` còn link cục bộ `file:///d:/...` từ Core. | Yêu cầu commit bộ kit + code/plan sau khi Technical Lead duyệt trước khi tạo freeze manifest. Sửa link `README.md:142` trên nhánh `research/extended-study` trong Milestone X1 hoặc X5 (không đụng `main`). |
| **C9** | `data/cache/` | **MEDIUM** | `44130` (`eye_movements`) và `44123` (`house_16H`) chưa có trong cache và sandbox chặn mạng. | Cần Technical Lead phê duyệt tải 2 OpenML datasets ở X1 (chỉ lệnh tải chạy ngoài sandbox, dữ liệu lưu vào `data/cache/` gitignored). |

---

## 4. Thiết kế Đề xuất (PROPOSED ONLY — Chưa Freeze)

### 4.1. Schema Cấu hình Tách Biệt 3 Blocks (EA1 — Initial `frozen: false`)
Thay vì một file đơn chung hash, mỗi block dùng file YAML riêng hoàn toàn độc lập với `configs/experiment.yaml`:
- `configs/extension_a.yaml` (`study_block: "a"`, `frozen: false`): `datasets: {eye_movements: 44130, house_16H: 44123}` (`duplicate/missing/constant_policy: "pending_preflight"`), split `70/15/15` cap `10,000` (`42/43`), QT (`1000/100000/44`), grid 5+5 XGB/MLP, `rf_final` 300 trees/`n_jobs=4`, `tuning_seed: 42`, `repeat_seeds: [42, 21, 84]`, `selected: {}`, paths trong `results/extended/a/*`.
- `configs/extension_e3.yaml` (`study_block: "e3"`, `frozen: false`): `datasets: ["MiniBooNE", "jannis"]`, `sizes: ["5k", "10k", "full"]`, `conditions: ["N0", "N100"]`, `subset_subsample_seed: 43`, `extra_noise_domain: "E3_train_extra_v1"`, `anchor_reuse_10k: true`, `benchmark_configs` 4 cấu hình theo EA4, paths trong `results/extended/e3/*`.
- `configs/extension_e4.yaml` (`study_block: "e4"`, `frozen: false`): `datasets: ["pol", "MiniBooNE", "jannis"]`, `condition: "N100"`, `budget_ratios: [0.25, 0.50, 0.75]`, `anchor_budget_ratio: 0.50`, `reuse_core_rf_ranking: true`, `random_subsets_nested: false`, paths trong `results/extended/e4/*`.
- Cả 3 file đều tham chiếu read-only `core_reference` (`expected_core_config_sha256: "9a46b8673984b49863f7b6ebc4e46913d7e57ac212694700fd534de2f65df525"`, `core_freeze_manifest: "results/manifests/freeze_manifest.json"`, `core_raw_dir: "results/raw"`, `core_selected_features_dir: "results/selected_features/final"`, `core_manifests_dir: "results/manifests"`) và giữ `execution: {default_device: "cpu", cpu_threads: 4, approved_environments: []}`.
- **Lý do chọn 3 file YAML thay vì 1 YAML scoped hashing:** Giúp thay đổi config hoặc freeze `selected` ở Block A hoàn toàn không làm đổi `config_sha256` của Block E3 hoặc E4, đơn giản hóa kiểm toán `live` vs `historical` manifest theo EA1.

### 4.2. Isolation Paths (Tuyệt đối ngoài vùng Core)
```text
results/extended/
├── a/{manifests,pilot,tuning,raw,selected_features,summary,figures,logs}/
├── e3/{manifests,pilot,raw,selected_features,summary,figures,logs}/
├── e4/{manifests,pilot,raw,selected_features,summary,figures,logs}/
└── integrated/{summary,figures,logs,handoff}/
```
Hàm `resolve_safe_extension_path(path, allowed_root)` kiểm tra: (1) path là relative repo path, (2) resolve realpath (bao gồm kiểm tra các parent dirs nếu file chưa tồn tại) để chặn symlink/junction trỏ ra ngoài `results/extended/`, (3) từ chối mọi đường dẫn chạm `results/raw`, `results/manifests`, `results/summary`, `results/figures`, `results/pilot`, `results/tuning`, `results/handoff`, `configs/experiment.yaml`, `DECISIONS.md`.

### 4.3. E3 Nested Subsets & Row-Aligned Noise Bridge
1. **Subset Manifest (`results/extended/e3/manifests/subsets_<ds>.json`):**
   - Đọc read-only `results/manifests/split_<ds>.json`.
   - `S10`: giữ nguyên `train_used_indices` và `train_used_original_row_ids` của core.
   - `S5`: chạy `train_test_split(train_used_indices, train_size=5000, stratify=y_proc[train_used_indices], random_state=43)` rồi `np.sort(...)` theo thứ tự processed row index tăng dần.
   - `Sfull`: giữ nguyên `train_full_indices` và `train_full_original_row_ids`.
   - Khẳng định bất biến `set(S5_orig) ⊂ set(S10_orig) ⊂ set(Sfull_orig)`, `Sfull_orig ∩ (val_orig ∪ test_orig) == ∅`.
   - Tính `subset_id = f"sub_{sha256(canonical({dataset, parent_split_id, size_label, ordered_orig_row_ids}))[:12]}"`.
2. **Row-Aligned Noise Bridge (phương án duy nhất đảm bảo row equality với Core 10k):**
   - Với cặp `(dataset, repeat_seed)`:
     - Lấy `n_seeds = derive_noise_seeds(ds, rep_seed, "v1")` (y hệt core).
     - Sinh `P10 = generate_split_noise_pool(10000, d0, n_seeds["train"])`; đối chiếu SHA-256 `P10[:, :d0]` khớp 100% `noise_fingerprint.train` trong core N100 sidecars. Gán map `orig_row_id -> P10[pos]` cho mọi hàng thuộc `S10`.
     - Lấy danh sách hàng dư `S_extra = sorted(Sfull_orig \ S10_orig)`. Sinh pool `P_extra = generate_split_noise_pool(len(S_extra), d0, extra_seed)` với `extra_seed = derive_seed(ds, rep_seed, "noise", "E3_train_extra_v1", scheme_version="v1")` (kiểm tra rõ ràng `extra_seed ∉ {n_seeds["train"], n_seeds["val"], n_seeds["test"]}`). Gán map `orig_row_id -> P_extra[pos]`.
     - Lắp `P_full` theo đúng thứ tự hàng tăng dần của `Sfull_orig` (`[row_to_vec[rid] for rid in Sfull_orig]`), và lắp `P_5` theo thứ tự `S5_orig` (`[row_to_vec[rid] for rid in S5_orig]`).
     - Validation (`n_val`) và Test (`n_test`) dùng đúng `generate_split_noise_pool` + `n_seeds["val"]`/`n_seeds["test"]` như core (thứ tự hàng bất biến), khớp 100% fingerprint val/test của core.

### 4.4. E4 Ranking Reuse, Random Control & Timing Schema
- **RF Prefix Slicing:** Đọc `rf_ranking_indices` từ `selected_features` JSON của core `E2/N100/rf_filter`, xác minh đủ 7 ràng buộc provenance (EV4.1), sau đó lấy `ranking[:k]` và sắp xếp tăng dần theo index đầu vào (`sorted(ranking[:k])`). Ghi kèm `source_run_id`, `source_ranking_sha256`, `rf_fit_reused=true`, `source_rf_fit_time`.
- **Random Control:** Gọi `select_random_features(n_features=2*d0, k=k, seed=derive_selector_seed(ds, rep_seed, "E2", "N100", "random_selection"))`. Ghi chú rõ không lồng giữa các `k`.
- **Timing Contract (EV4.3):**
  - `selector_time_actual`: thời gian chọn thực tế ở lần chạy E4 (`slice_overhead_sec` đối với `rf_filter` khi reuse; `random_select_time` đối với `random_selection`).
  - `source_rf_fit_time`: ghi một lần theo `source_ranking_id` để tính **counterfactual end-to-end cost** (`source_rf_fit_time + selector_time_actual + train_time`), **tuyệt đối không cộng trùng `source_rf_fit_time` vào tổng compute mới thực chi**.

### 4.5. Canonical Identity Keys, Cross-Study References & Proposed CLI
- **Keys mới tách biệt hoàn toàn khỏi Core (`EV1.3`):**
  - `ext_cell_key = f"extcell_{hash({study_block, dataset, processed_snapshot_sha256, parent_split_id, subset_id, n_train, experiment, condition, actual_dn, model, selector, k_effective, repeat_seed, ext_config_id, noise_scheme_version})[:12]}"`
  - `ext_tune_key = f"exttune_{hash({study_block, dataset, processed_snapshot_sha256, parent_split_id, model, candidate_id, effective_model_config_hash, tuning_seed, ext_config_id})[:12]}"`
  - `ext_exec_key = f"extexec_{hash({identity_key, phase, git_commit, environment_id, device, cpu_threads})[:12]}"`
- **Cross-study reference schema (không tạo fake raw CSV trong `results/extended/*/raw/`):**
  - Mỗi source anchor tái sử dụng (48 dòng 10k trong E3; 18 dòng 50% + 9 dòng MLP trong E4) được analyzer ghi vào bảng `source_references.csv` / `logical_results.csv` kèm: `is_source_reference=true`, `is_alias`, `source_study="core"`, `source_run_id`, `source_config_id="cfg_9a46b8673984"`, `source_commit="13870772..."`, `source_scientific_cell_key`, `source_execution_key`, `source_artifact_sha256`, và `equivalence_status="VERIFIED"`.
- **Proposed CLI Examples (chỉ minh họa theo EA1, cập nhật từng milestone):**
  ```powershell
  .venv\Scripts\python.exe run_extension.py --block a --config configs/extension_a.yaml --dry-run
  .venv\Scripts\python.exe run_extension.py --block a --config configs/extension_a.yaml --dataset eye_movements --preflight
  .venv\Scripts\python.exe run_extension.py --block e3 --config configs/extension_e3.yaml --benchmark
  .venv\Scripts\python.exe run_extension.py --block e4 --config configs/extension_e4.yaml --generate-freeze-manifest --approved-by "Technical Lead" --decisions-ref "docs/EXTENSION_DECISIONS.md#FREEZE-E4"
  .venv\Scripts\python.exe analyze_extension.py --block integrated --a-manifest results/extended/a/manifests/freeze_manifest_a.json --e3-manifest results/extended/e3/manifests/freeze_manifest_e3.json --e4-manifest results/extended/e4/manifests/freeze_manifest_e4.json
  ```

---

## 5. Ma trận Thực nghiệm, Bảng Đối chiếu Số lượng Fits, Fallback & Ước lượng Runtime

### 5.1. Bảng Đối chiếu Số lượng Fits & Logical Rows (Design Targets — Contingent on Reuse)

| Thành phần | Datasets | Điều kiện / Mức | Unique Predictor Fits Mới | RF Selector Fits Mới | Tuning Fits Tối đa | Internal Aliases Mới | Source Refs từ Core | Tổng Logical Rows trong View |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **Core E1/E2 (Immutable)** | `pol, MiniBooNE, jannis` | E1 N0; E2 N0/N25/N50/N100 | `144` (đã xong) | `36` (đã xong) | `30` (đã xong) | `36` | `—` | `180` |
| **Block A (E1/E2 Expansion)** | `eye_movements, house_16H` | E1 N0; E2 N0/N25/N50/N100 | **`+96`** | **`+24`** | **`+20`** | `24` | `0` | `120` (Integrated E1/E2 5-dataset = `300`) |
| **Block B / E3 (Sample Size)** | `MiniBooNE, jannis` | `5k` & `full` mới (`10k` reuse); `N0, N100` | **`+72`** | **`+12`** | `0` | `24` | `48` (`36` unique + `12` N0 alias từ 10k) | `144` |
| **Block C / E4 (Feature Budget)** | `pol, MiniBooNE, jannis` | `N100`; `25%` & `75%` mới (`50%` reuse) | **`+36`** | **`0*`** | `0` | `0` | `18` (`50%` RF/Rnd) + `9` (`MLP` ref riêng) | `54` budget rows (+`9` MLP ref riêng) |
| **Tổng Extension Mới** | `5` datasets (across blocks) | A + E3 + E4 | **`+204`** | **`+36*`** | **`+20`** | `48` | `66` (+`9` MLP ref) | `—` |
| **Tổng Core + Extension** | `5` unique datasets | Toàn bộ | **`348`** | **`72*`** | **`50`** | `84` | `—` | `(không cộng gộp N giữa các views)` |

### 5.2. Fallback Budgets (Chỉ kích hoạt nếu Audit Reuse Thất bại & Được Phê duyệt)
- **E3 Fallback (nếu `10k` anchor không thể chứng minh tương đương):** Chạy lại cả 3 sizes (`5k, 10k, full`) tách biệt trong `results/extended/e3/` → Block B tăng từ `72` lên **`108` unique predictors (`+36`)** và từ `12` lên **`18` RF fits (`+6`)**; tổng extension trở thành `240` predictors / `42` RF fits.
- **E4 Fallback (nếu bất kỳ source ranking nào trong 9 file bị lỗi/không khớp provenance):** Fit lại tối đa **`1` RF ranking / `(dataset, repeat_seed)` bị ảnh hưởng** (tối đa **`+9` RF fits** thay vì `0`). Nếu 50% RF/Random không chứng minh tương đương với source core, chạy mới thêm `18` predictor fits tại 50% (`+18` → `54` predictors cho E4).

### 5.3. Runtime Measured vs. Unverified Estimates
- **Measured Core Runtime (thực tế đã đo trên `env_f058bef6e78e`):**
  - Tổng wall-clock Core (144 unique fits + 36 RF fits): **`1,331.43s`** (`~22.2 phút`; trong đó `pol`: `~508s`, `MiniBooNE`: `~440s`, `jannis`: `~383s` qua 3 seeds).
  - Trung bình Core tại `10k` / `d0`: RF selector trên `MiniBooNE` `N100` tốn `6.79s/fit`, trên `jannis` `N100` tốn `6.87s/fit`; MLP trên `MiniBooNE` `N0`/`N100` tốn `8.68s`/`4.74s` per fit.
- **Unverified Extension Estimates (CHƯA ĐO, chỉ ước tính sơ bộ trước benchmark X3):**
  - **Block A (`eye_movements`, `house_16H`, `n_train ≈ 5.3k & 9.4k`, `d0 = 20 & 16`):** Rất nhẹ (~5–15 phút cho toàn bộ tuning + 96 fits trên CPU 4 threads).
  - **Block C / E4 (`36` predictor fits ở `10k`, `0` RF fits):** Ước tính thô ~5–8 phút trên CPU 4 threads.
  - **Block B / E3 (`5k` + `full = 40.3k & 50.9k`):** **KHÔNG NGOẠI SUY TUYẾN TÍNH từ 10k** vì `RandomForestClassifier` và hội tụ early-stopping MLP (`4–5×` batches/epoch + overhead) scale phi tuyến. Phải đo thực tế qua **X3 full-data validation-only benchmark (`EV3.5`)** trên `MiniBooNE` (`50,977` rows, seed `42`) trước khi phê duyệt chạy final E3!

---

## 6. Lộ trình Milestones X1–X5 & Ma trận Verification (`EV0`–`EV5`)

### Thứ tự đã duyệt (ED5): `X1 → X2 → X4 → X3 → X5`
- **Tuần tự cốt lõi:** `X0` → Review & Conditional Approval → `X1` (3 block configs, isolation, core inventory, tests, Block A preflight) → Gate duyệt D6-A.
- **Thứ tự thực thi sau X1 (ED5):** `X2 (Block A)` → `X4 (Block C/E4 — độc lập về full-data runtime)` → `X3 (Block B/E3 — chạy 4-config validation-only benchmark EA4 trước Freeze-E3)` → `X5 (Integrated Analysis reading historical block manifests per EA1)`.

| Milestone | Files tạo / sửa (chỉ Extension) | Tasks & Acceptance Criteria | Tests & Verification IDs | Điểm dừng / Human Gate |
|---|---|---|---|---|
| **X1** — Isolation, Configs (EA1), Core Inventory (EA6) & Block A Preflight | `configs/extension_{a,e3,e4}.yaml`, `docs/EXTENSION_DECISIONS.md`, `src/ext_config.py`, `run_extension.py`, `tests/test_extension_x1.py`, `AGENTS.md` (append), `README.md` (sửa L142) — **không sửa `src/preprocessing.py` (EA2)** | Path guard chặn core/symlink/junction; `extcell_`/`exttune_`/`extexec_` + block freeze guard (`live` vs `historical` EA1); inventory 7 nhóm core (EA6); core regression `30 passed` + dry-run; tải OpenML `44130`/`44123` và chạy preflight thật; kiểm tra có cần sửa preprocessing hay không. | `EV1.1`, `EV1.2`, `EV1.3`, `EV1.4`, `EV1.5`, `EV2.1` | **Dừng sau X1** để Technical Lead duyệt **D6-A policies** và quyết định có cần extension adapter / preprocessing fix (EA2). |
| **X2** — Block A Tuning, Pilot & Final E1/E2 | `src/ext_runner.py`, `tests/test_extension_a_and_regression.py` | Dry-run A (`96/24/24/120`, max `20` tuning); validation-only tuning (`10` cands/dataset, test=`NA`); validation-only pilot trên 1 dataset A. Chỉ sau Freeze-A & Final-A authorization mới chạy 96 fits (`--final --resume`), rồi verify core inventory (`EA6`). | `EV2.2`, `EV2.3`, `EV2.4`, `EV5.1` | **2 Gates dừng:** (1) Review tuning & pilot trước Freeze-A; (2) Sau Final-A + audit 96/96. |
| **X4** — E4 Ranking Reuse (EA5), Budget Keys & Final E4 | `src/ext_e4.py`, cập nhật `src/ext_runner.py`, `tests/test_extension_e4.py` | Kiểm chứng đầy đủ source provenance, effective hyperparams, ordered IDs, noise fingerprints, `9/9` rankings, `9/9` Random anchors, `9/9` MLP refs (EA5); tách 4 thành phần timing; smoke test validation-only. Chỉ sau Freeze-E4 & Final-E4 authorization mới chạy 36 fits, rồi verify core inventory (`EA6`). | `EV4.1`, `EV4.2`, `EV4.3`, `EV4.4`, `EV5.1` | **2 Gates dừng:** (1) Review `EV4.1` & smoke test trước Freeze-E4; (2) Sau Final-E4 + audit 36/36. |
| **X3** — E3 Subsets (EA3), Noise Bridge & 4-Config Benchmark (EA4) / Final E3 | `src/ext_e3.py`, cập nhật `src/ext_runner.py`, `tests/test_extension_e3.py` | Xây `subsets_{MiniBooNE,jannis}.json` (`S5 ⊂ S10 ⊂ Sfull`); audit duplicates trên `train_full` + xuyên splits (EA3); Row-Aligned Noise Bridge (`E3_train_extra_v1`, test noise chỉ khi final); chạy **4-config validation-only benchmark (EA4)** (`MiniBooNE full N0 MLP`, `N100 MLP`, `N100 RF-Filter MLP`, `jannis full N100 RF-Filter MLP`, seed 42) đo wall/selector/train/peak RAM/epochs/updates. Chỉ sau duyệt runtime/protocol & Freeze-E3 mới chạy 72 fits + 12 RF fits, rồi verify core inventory (`EA6`). | `EV3.1`, `EV3.2`, `EV3.3`, `EV3.4`, `EV3.5`, `EV3.6`, `EV5.1` | **2 Gates dừng:** (1) Review `EV3.5` 4-config benchmark + `train_full` audit + 10k equivalence trước Freeze-E3; (2) Sau Final-E3 + audit 72/72. |
| **X5** — Integrated Analysis (Historical Manifests EA1), Report & Handoff | `analyze_extension.py`, `tests/test_extension_analysis.py`, `results/extended/integrated/summary/EXTENSION_FINAL_REPORT.md`, `results/extended/integrated/handoff/*.zip` | Đọc độc lập multiple historical block freeze manifests (A, E3, E4) + core manifest không ghi đè provenance (EA1); kiểm chứng `EV5.2` (`ddof=1`, paired deltas, không double-count RF compute EA5); verify core inventory trước/sau X5 (`EA6`); đóng gói Extension Handoff ZIP + `SHA256SUMS.txt`. | `EV5.2`, `EV5.3`, `EV5.4` | **Dừng trước khi merge/PR/release** để Technical Lead & Research/Evaluation Leads review. |

---

## 7. Danh sách Quyết định Mở cần Technical Lead Phê duyệt (`ED1`–`ED6`)

1. **`ED1` — Kiến trúc cô lập, sửa `README.md:142` & Commit Extension Kit:**
   - *Đề xuất:* Chọn Phương án B (`configs/extension.yaml`, `docs/EXTENSION_DECISIONS.md`, `src/ext_*.py`, `run_extension.py`, `analyze_extension.py`, `results/extended/{a,e3,e4,integrated}/`); **append** đoạn Extended Study vào `AGENTS.md` (chỉ trên `research/extended-study`) và sửa link cục bộ `README.md:142`; commit kit docs + `EXTENSION_IMPLEMENTATION_PLAN.md` để dọn `git_dirty` trước bất kỳ freeze gate nào.
   - *Trade-off:* Thêm ~5 file module mới thay vì nhồi `if/else` vào core, đổi lại bảo toàn tuyệt đối code core (`v1.0.0-core`).
   - *Cần phê duyệt:* Phê duyệt kiến trúc + cho phép commit bộ kit trên branch mở rộng.
2. **`ED2` — Chấp thuận Download OpenML `44130` & `44123` cho Preflight (X1) & Xác nhận vá `src/preprocessing.py:57`:**
   - *Đề xuất:* Cấp quyền tải `eye_movements` (`44130`) và `house_16H` (`44123`) vào `data/cache/` ở X1 và áp dụng sửa lỗi backward-compatible đọc per-dataset `missing_policy` tại `src/preprocessing.py:57`.
   - *Cần bằng chứng trước Final A:* Output preflight thật (`EV2.1`), quyết định D6 riêng cho từng dataset mới, và kết quả `tuning` (`EV2.3`) + pilot A.
3. **`ED3` — Thiết kế E3 Nested Subsets (`subsample_seed=43`), Noise Stream `E3_train_extra_v1` & Anchor 10k Reuse:**
   - *Đề xuất:* Dùng `S5` lấy từ `S10` (`seed=43`), `Sfull = train_full`; sinh nhiễu bổ sung cho `train_full \ S10` qua `derive_seed(ds, rep, "noise", "E3_train_extra_v1", scheme_version="v1")` và map theo `original_row_id` để khớp 100% fingerprint 10k core; tái sử dụng `36` unique + `12` alias 10k core thay vì chạy lại.
   - *Trade-off:* Giữ cặp ghép chính xác từng hàng với Core 10k nhưng đòi hỏi phải chạy **X3 validation-only full-data benchmark (`EV3.5`)** trên `MiniBooNE` (`50,977` rows) để kiểm tra wall-clock/RAM CPU 4 threads trước khi freeze E3.
   - *Fallback nếu audit 10k thất bại:* +`36` predictor fits + `+6` RF fits (cần phê duyệt riêng).
4. **`ED4` — E4 Ranking Reuse (`9/9`), Non-Nested Random Control & Timing Contract:**
   - *Đề xuất:* Tái sử dụng `9/9` RF rankings core (đã xác minh ở X0: permutation + tie-break + top-`d0` + SHA-256 đều pass) nên **0 RF fits mới ở E4**; giữ `default_rng(selector_seed).choice(2*d0, size=k, replace=False)` cho Random Control (ghi nhận rõ không lồng nhau giữa `25/50/75%` như limitation thay vì đổi thuật toán); tách `selector_time_actual` và `counterfactual_end_to_end_time`.
   - *Fallback nếu audit sau freeze phát hiện hỏng:** Tối đa `+9` RF refits (hoặc `+18` predictors tại 50% nếu anchor hỏng).
5. **`ED5` — Thứ tự Ưu tiên & Compute Environment cho Extended Study:**
   - *Đề xuất:* Tiếp tục sử dụng **Local CPU (`env_f058bef6e78e`, `cpu_threads=4`, RF `n_jobs=4`)** làm môi trường chính để giữ runtime hoàn toàn so sánh được với Core Study và E3 10k / E4 50% anchors! Triển khai `X1 → X2 (Block A)`, sau đó đánh giá benchmark `X3` (`EV3.5`) — có thể chạy `X4` song song/trước `X3` nếu benchmark full-data cần cân nhắc tài nguyên. Không chuyển GPU/Kaggle trừ khi được phê duyệt riêng (và khi đó không trộn runtime/anchors với CPU).
6. **`ED6` — Per-Block Freeze & Final Authorization Gates:**
   - Mỗi block (`A`, `E3`, `E4`) phải có bước freeze config + commit + post-commit manifest riêng và batch `--final` authorization riêng từ Technical Lead sau khi đạt đủ EV gates tiền-freeze tương ứng.

---

## 8. Chiến lược Bảo toàn Core, Regression, Integrated Reporting & Post-hoc Framing

- **Core Artifact & Regression Integrity (`EV1.1`, `EV1.2`):** Lưu inventory SHA-256 của toàn bộ files trong `results/raw/`, `results/summary/`, `results/figures/`, `results/manifests/freeze_manifest.json`, `configs/experiment.yaml`, `DECISIONS.md` và backup ZIP trước X1 và kiểm tra lại trước X5 (`diff == 0`). Chạy `pytest -q` trên 30 core unit tests + `--tier tier3 --dry-run` sau mọi chỉnh sửa ở X1–X4 (output temp cô lập).
- **Integrated Reporting & Handoff (`EV5.3`, `EV5.4`):** Xuất bảng/biểu đồ riêng cho từng block (`a/`, `e3/`, `e4/`) và bản tổng hợp đọc-chỉ tại `results/extended/integrated/` kèm `EXTENSION_FINAL_REPORT.md` và `CS114_ML_Extension_Handoff_*.zip` + `SHA256SUMS.txt` (không chứa `.venv`, `data/cache`, secrets). Core ZIP và `v1.0.0-core` được giữ nguyên độc lập.
- **Post-hoc Framing & Limitations Bắt buộc:**
  - Nêu rõ toàn bộ Extended Study là **post-hoc follow-up** sau khi đã quan sát kết quả test Core Study: E3 và E4 tái sử dụng chính các holdout test splits của `pol`/`MiniBooNE`/`jannis` nên **không phải independent confirmatory evidence**; Block A dùng 2 datasets chưa chạy trên pipeline này nhưng thuộc danh sách `fallbacks` đã công bố trước trong `configs/experiment.yaml`.
  - Không gộp số quan sát từ logical aliases, cross-study references hoặc 3 correlated repeats trên 1 fixed split để tính `n` lớn giả tạo hay báo cáo `p-value` / khoảng tin cậy như các thử nghiệm độc lập.
  - Ghi nhận đầy đủ các giới hạn: `batch_size=256` cố định tạo chênh lệch optimizer steps theo sample size ở E3; `k=d0` ở E2/E3 và lưới `q` cố định ở E4 vẫn dựa trên hiểu biết tỷ lệ nhiễu thiết kế (`oracle-informed`); nhiễu chỉ là Gaussian IID $\mathcal{N}(0,1)$; tuning giới hạn 5 candidates/model trên clean `10k`/`N0`.
