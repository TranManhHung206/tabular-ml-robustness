# IMPLEMENTATION_PLAN — Kế hoạch triển khai thực nghiệm

**Trạng thái:** `APPROVED WITH AMENDMENTS (A1–A6 applied; M0–M1 authorized; D6, D14 & Freeze pending)`  
**Ngày lập:** 26/11/2026 (cập nhật review & amendments A1–A6: 26/11/2026)  
**Đề tài chính thức:** Improving Neural Network Robustness to Irrelevant Features in Tabular Data through Feature Selection  
**Chiến lược:** Local-first, Kaggle-ready · Một codebase duy nhất · Ưu tiên vertical slice (`pol` E2 N0/N100, 1 seed, validation-only: 6 predictor fits + 1 RF fit) trước khi mở rộng automation/matrix.

> [!IMPORTANT]
> Kế hoạch đã được Technical Lead review và phê duyệt kèm **Amendments A1–A6** cho phạm vi triển khai **M0 và M1** (`DECISIONS.md` ghi nhận D1–D5, D7–D13 đã duyệt; D6, D14, Freeze và Final Execution vẫn `PENDING`). Chưa tự động chuyển sang M2 hay mở test metrics.

---

## 1. Repository & Environment Assessment

### 1.1. Tài liệu đã đọc và trạng thái workspace

Kiểm tra chỉ đọc trên `d:\CS114_ML\ML_experiment` tại thời điểm lập kế hoạch:

| Đường dẫn | Trạng thái | Vai trò / ghi chú |
|---|---|---|
| `AGENTS.md` | Có (36 dòng) | Quy tắc phase, quyền thực thi, an toàn dữ liệu và mẫu báo cáo milestone |
| `BOOTSTRAP_PROMPT.md` | Có (23 dòng) | Yêu cầu đầu ra của phase Analysis & Planning |
| `KIT_README.md` | Có (26 dòng) | Hướng dẫn dùng bộ kit; xác nhận chưa có sẵn `IMPLEMENTATION_PLAN.md` và `DECISIONS.md` |
| `docs/EXPERIMENT_PROTOCOL.md` | Có (95 dòng) | Đặc tả khoa học P1–P8 và danh sách quyết định cần freeze |
| `docs/IMPLEMENTATION_SPEC.md` | Có (141 dòng) | Technical contracts I1–I7 (đề xuất engineering) |
| `docs/VERIFICATION_CHECKLIST.md` | Có (70 dòng) | Cổng nghiệm thu V0–V7 (hiện tất cả chưa đánh dấu) |
| `docs/PROJECT_PLAN.md` | Có (604 dòng) | Kế hoạch sprint 7 ngày, phạm vi, ngân sách, phân công nhóm |
| `docs/MASTER_CONTENT.md` | Có (506 dòng) | Nội dung học thuật, khung bảng/figure (template `PENDING`), slide blueprint, Q&A |
| `DECISIONS.md` | **Chưa tồn tại** | Chủ đích theo `KIT_README.md`; đề xuất tạo template tại M0 sau khi được duyệt |
| `docs/IMPLEMENTATION_PLAN.md` | **Mới tạo ở bước này** | Bản kế hoạch đề xuất chờ duyệt |
| `.git/` | **Chưa tồn tại** | Thư mục hiện **không phải Git repository** (`fatal: not a git repository`) |
| `src/`, `tests/`, `configs/`, `data/`, `notebooks/`, `results/`, `run_experiment.py`, `analyze_results.py`, `requirements.txt`, `README.md`, `.gitignore` | **Chưa tồn tại** | Repo hiện chỉ có bộ tài liệu đặc tả |

### 1.2. Khảo sát môi trường cục bộ (read-only)

| Thành phần | Quan sát thực tế | Đánh giá / Blocker |
|---|---|---|
| Hệ điều hành | `Windows-11-10.0.26200-SP0` | Phải dùng `pathlib`, relative paths, UTF-8 rõ ràng (`I1`, `V0.3`) |
| CPU | Intel (`Family 6 Model 154 Stepping 3`), **16 logical cores** | Đủ mạnh cho CPU pilot; cần giới hạn thread policy để tránh oversubscription (`I6`) |
| GPU | `NVIDIA GeForce RTX 3050 Laptop GPU` (4096 MiB VRAM, driver `581.95`) | Có GPU cục bộ 4 GB VRAM; **chưa cài PyTorch/CUDA**; chỉ benchmark sau CPU pilot |
| RAM | *Chưa đọc được* (`Get-CimInstance` bị chặn quyền CIM trong sandbox) | Cần ghi nhận bằng Python (`ctypes`/`psutil`) ở môi trường local khi tạo `environment.json` |
| Git | `git version 2.53.0.windows.2` đã cài | **Blocker nhẹ cho M0/Freeze:** workspace chưa `git init` và chưa có remote GitHub (cần cho `git_commit` provenance & Kaggle runner) |
| Python 3.14.6 (`C:\Python314\python.exe`, mặc định `PATH`) | Có: `numpy 2.5.3`, `pandas 3.0.6`, `pyyaml 6.0.3`, `matplotlib 3.11.2`, `seaborn 0.13.2`, `pytest 9.1.1`. **Thiếu:** `scikit-learn`, `xgboost`, `torch`, `scipy`, `openml` | **Blocker nghiêm trọng nếu dùng 3.14:** thiếu toàn bộ ML core stack và rủi ro không tương thích wheel PyTorch/XGBoost/Kaggle |
| Python 3.12.9 (`...\Python312\python.exe`) | Có: `numpy 1.26.4`, `pandas 2.3.3`, `scikit-learn 1.8.0`, `scipy 1.17.1`, `matplotlib 3.10.8`, `seaborn 0.13.2`, `pytest 9.0.2`. **Thiếu:** `xgboost`, `torch`, `pyyaml`, `openml` | **Lựa chọn khuyến nghị:** tạo `.venv` riêng từ **Python 3.12.9** và cài pinned packages sau khi Technical Lead duyệt |
| `uv` / `conda` | Không có trên `PATH` | Dùng `python -m venv .venv` + `pip` chuẩn, pin `requirements.txt` |

### 1.3. Những điểm chưa biết / chưa được xác minh (KHÔNG claim đã pass)

1. Kết nối mạng tới OpenML / PyPI từ máy Technical Lead và khả năng tải 3 dataset (`44122`, `44128`, `45021`).
2. Schema thực tế, tên/kiểu target, phân bố lớp, missing values, constant columns và duplicate rows của cả 3 dataset (các số 10.082 / 72.998 / 57.580 và 26 / 50 / 54 feature chỉ là metadata tham chiếu).
3. Runtime thực tế trên máy cục bộ (CPU 16 logical cores / RTX 3050 4 GB) và quota/Python/package version thực tế trên Kaggle.
4. Rubric chấm điểm cụ thể của môn học và tên 3 thành viên để điền vào tài liệu bàn giao.

---

## 2. Scientific Requirements, Technical Contracts & Conflicts Register

### 2.1. Tóm tắt Scientific Invariants bắt buộc (`EXPERIMENT_PROTOCOL.md` P1–P8)

- **Scope cố định (P1):** Chỉ 4 cấu hình `xgboost` (M1), `mlp` (M2), `rf_filter` (M3), `random_selection` (M4) trên tối đa 3 dataset numerical classification (`pol`, `MiniBooNE`, `jannis`). Không thêm Gated-MLP, rotation test, permutation importance (scope chính), ADTM chính hoặc dataset thứ 4.
- **Dữ liệu & Anti-Leakage (P2, P6):**
  - Stratified split 70/15/15 cố định; train cap 10.000 bằng stratified subsample cố định từ train; phần train dư bỏ hẳn (không đưa sang val/test).
  - `QuantileTransformer(output_distribution="normal")` (và imputer nếu có missing) **chỉ fit trên training subsample**, transform val/test bằng cùng object, không refit theo noise/model; dùng cùng transformed space cho cả XGBoost, RF và MLP.
  - `d0` là số feature gốc sau preprocessing.
  - Pilot và tuning là **validation-only** (không gọi test predict/metric, không log test score).
- **RNG & Nested Noise (P3):**
  - Derive deterministic seed streams không dùng `hash()` của Python; không phụ thuộc thứ tự chạy ma trận.
  - Với mỗi `(dataset, repeat_seed)` và từng split (`train`, `val`, `test`) có RNG stream riêng tạo ma trận `N100` kích thước `n_split × d0` IID `N(0,1)` sau transformation.
  - `N0`: `dn = 0`; `N25`: `dn = ceil(d0/4)` (prefix đầu); `N50`: `dn = ceil(d0/2)` (prefix đầu); `N100`: `dn = d0` (toàn bộ). Append sau cột gốc, giữ nguyên nhãn và thứ tự cột gốc.
  - Noise mask **tuyệt đối không** đưa vào model hay selector; chỉ dùng sau selection để tính diagnostic.
- **Models & Selectors (P4):**
  - XGBoost & MLP: tune tối đa 5 ứng viên/model/dataset trên clean train/val (primary: `val_accuracy`), khóa hyperparameters cho toàn bộ noise levels và mọi biến thể MLP (M2/M3/M4 dùng chung PyTorch MLP code, hidden sizes, LR, batch size, max epochs, patience, dropout; early stopping theo `val_loss`, restore best checkpoint bằng bản copy).
  - RF selector (`RandomForestClassifier`): fit chỉ trên `(X_train, y_train)`, ranking theo MDI `feature_importances_` giảm dần, tie-break theo index tăng dần, chọn Top-`k` rồi **sort selected indices tăng dần theo input order**; áp dụng đúng indices đó cho val/test.
  - Random selector: uniform sampling without replacement đúng `k` cột, **chỉ nhận `(d, k, seed)`** (không nhận labels hay noise mask), sort indices theo input order.
- **Ma trận E1/E2 & Alias (P5):**
  - **E1 (clean pruning):** `k = ceil(0.7 * d0)` cho M3/M4; M1/M2 alias từ `E2/N0`.
  - **E2 (noise robustness):** `k = d0` ở mọi mức noise kể cả N0; tại `E2/N0`, M3/M4 là identity selection alias từ `E2/N0` M2 (không fit RF/MLP thừa).
  - **Tuyệt đối không dùng E1 M3/M4 làm mốc degradation cho E2.**
  - Alias do analyzer tạo có `is_alias=True`, `source_run_id`; không tính vào raw fits, independent observations hay compute bổ sung.
- **Metrics & Aggregation (P7):**
  - `Accuracy` primary, `Macro-F1` secondary (`[0, 1]`), `ROC-AUC` optional (từ probability/score, không từ hard labels).
  - Tính `Absolute drop (pp)`, `Relative drop (%)`, `Delta_RF (pp)`, `Delta_Ranking (pp)` **theo từng matched repeat seed trước khi aggregate**. Giữ drop âm; mẫu số 0 → `NA`.
  - Retention = `selected_original / d0`; Rejection = `(dn - selected_noise) / dn` (`NA` tại `dn=0`).
  - Mean ± sample SD (`ddof=1`; `NA` nếu `n=1`); không gộp samples giữa datasets; chỉ so runtime trong cùng môi trường phần cứng/device/thread policy (CUDA sync nếu dùng GPU).

### 2.2. Mâu thuẫn / Khác biệt giữa các tài liệu (Conflicts & Discrepancies Register)

Không tự ý chọn ngầm bất kỳ mục nào ảnh hưởng đến giao diện hoặc validity; mọi mục dưới đây cần Technical Lead xác nhận:

| ID | Vị trí xung đột | Nội dung khác biệt | Tác động | Phương án đề xuất |
|---|---|---|---|---|
| **C1** | `PROJECT_PLAN.md §7.3, §7.4` vs `IMPLEMENTATION_SPEC.md §I3` & `VERIFICATION_CHECKLIST.md V5.2` | Plan gốc minh họa lệnh chạy final **không có** cờ `--final` (`--dataset pol --seed 42 --device cpu --resume`). Spec và Checklist bổ sung guard kỹ thuật bắt buộc cờ `--final` + freeze manifest xác thực (fail closed nếu thiếu). | Giao diện CLI và an toàn chống rò rỉ test set (không đổi methodology khoa học). | **Đề xuất áp dụng `--final` + freeze manifest guard** theo Spec/V5.2; cập nhật thống nhất trong `README.md` và `kaggle_runner.ipynb`. Cần duyệt ở M0/M5. |
| **C2** | `PROJECT_PLAN.md §7.5` vs `IMPLEMENTATION_SPEC.md §I4` & `VERIFICATION_CHECKLIST.md V5.3–V5.4` | Plan gốc ví dụ filename chỉ theo scientific cell (`pol_E2_mlp_N50_seed42.csv`) với 36 cột CSV. Spec bổ sung **execution key**, `attempt_id`, extended metadata và cấm ghi đè raw success hay xóa provenance khi retry hoặc chạy trên môi trường khác. | Nếu đặt tên file chỉ theo scientific cell, retry hoặc chạy khác config/env sẽ đè file cũ, vi phạm `V5.4`. | Giữ đúng **36 cột chuẩn** trong file CSV để Content Leads dễ đọc; lưu extended engineering metadata trong sidecar `.meta.json`; đặt tên file gồm `<cell>__<exec8>__a<NN>.csv` để **không bao giờ ghi đè** raw provenance. |
| **C3** | `PROJECT_PLAN.md §7.2` vs `IMPLEMENTATION_SPEC.md §I1, §I4` | Plan gốc liệt kê `results/{raw, selected_features, summary, figures}`. Spec thêm `results/pilot/` và `results/tuning/` để tách biệt hoàn toàn với final `results/raw/`. | Ngăn rủi ro analyzer đọc nhầm pilot/tuning vào bảng final (`V5.2`, `V6.3`). | Áp dụng tách thư mục theo Spec: `results/pilot/`, `results/tuning/`, `results/raw/` (chỉ final), `results/selected_features/<phase>/`, `results/manifests/`, `results/summary/`, `results/figures/`. |
| **C4** | `PROJECT_PLAN.md §2.1` vs `EXPERIMENT_PROTOCOL.md P2` | `jannis` trong preprint gốc là OpenML ID `44131`, còn data card INRIA SODA hiện hành ghi `45021` (và suite 298 vs 337 có thể khác thành phần). Toàn bộ metadata 3 dataset đều chưa xác minh bằng tải thật. | Rủi ro sai dataset, sai số lớp (multiclass thay vì binary) hoặc sai schema. | Preflight thật trên `44122`, `44128`, `45021` (và kiểm tra fallback `44130` `eye_movements` / `44123` `house_16H` nếu schema lệch) trước khi freeze. |
| **C5** | `PROJECT_PLAN.md §0.1, §5.2, §12` vs `MASTER_CONTENT.md §3.3, §12, §15` & `EXPERIMENT_PROTOCOL.md` | Plan dẫn `Figure 5` không ghi phiên bản; Master Content phân biệt `Figure 4` (NeurIPS 2022 chính thức) và `Figure 5` (arXiv v1). | Chỉ ảnh hưởng báo cáo/slide, **không ảnh hưởng code**. | Giữ nguyên tài liệu nguồn; bàn giao Research Lead đối chiếu khi làm slide. |
| **C6** | `EXPERIMENT_PROTOCOL.md P2, P4, P6, P8` (chưa chốt các tham số chi tiết) | Chưa chốt: quy tắc làm tròn split 70/15/15, `preprocessing_seed`, `n_quantiles`, chính sách duplicates/missing/constants, 5 candidate configs cho XGBoost & MLP, tuning seed & tie-break, MLP threshold (`0.5`), `Macro-F1 zero_division`, RF `n_estimators`/`n_jobs`, thư viện tải OpenML (`sklearn.fetch_openml` vs `openml`). | Ảnh hưởng trực tiếp tính tái lập và công bằng giữa models. | Liệt kê đầy đủ tại **Mục 7 (Open Decisions)** với default đề xuất rõ ràng; khóa sau M4 pilot và trước M5 freeze. |
| **C7** | `MASTER_CONTENT.md` header vs tên file thực tế | Dòng 6 của `MASTER_CONTENT.md` dẫn `ML_Project_7_Day_Sprint_Final.md`, đã được đổi tên thành `docs/PROJECT_PLAN.md` (`KIT_README.md`). | Không ảnh hưởng kỹ thuật. | Ghi nhận để tránh nhầm lẫn khi trích dẫn nội bộ; không sửa tài liệu nguồn. |
| **C8** | `IMPLEMENTATION_SPEC.md §I4` (`git_commit` provenance) vs trạng thái repo thực tế | Repo hiện chưa có `.git/`, và Python mặc định trên máy là `3.14.6` không có ML stack. | Không thể ghi `git_commit` hay chạy bất kỳ test/pilot ML nào nếu chưa giải quyết ở M0. | Xin Technical Lead phê duyệt `git init` + tạo `.venv` trên Python `3.12.9` tại M0. |

---

## 3. Proposed Architecture, Data Flow, Budgets & Contracts

### 3.1. Kiến trúc thư mục tối giản (Local-first, Kaggle-ready)

Theo đúng `IMPLEMENTATION_SPEC.md §I1` (không tạo framework phức tạp, không Docker/DB/MLflow):

```text
ML_experiment/
├── AGENTS.md
├── BOOTSTRAP_PROMPT.md
├── KIT_README.md
├── DECISIONS.md                    # M0: template Proposed, không tự ghi Approved
├── README.md                       # M7: hướng dẫn setup, freeze, rerun, Kaggle
├── requirements.txt                # M0 -> cập nhật pin chính xác ở M0 & M7
├── .gitignore                      # M0: chặn .venv, data/cache, results/ (A1), secrets
├── configs/
│   └── experiment.yaml             # M0 -> hoàn thiện ở M5 -> commit trước freeze manifest (A1)
├── data/
│   └── README.md                   # M1: nguồn OpenML, cache policy, không commit dữ liệu lớn
├── src/
│   ├── __init__.py                 # M0
│   ├── config.py                   # M0/M5: load/validate YAML, seed derivation, keys, freeze manifest
│   ├── data.py                     # M1: OpenML load, preflight, fixed split/subsample, TrainingBundle vs HoldoutBundle
│   ├── preprocessing.py            # M1: train-only QuantileTransformer (+ optional imputer)
│   ├── noise.py                    # M2: nested N100 Gaussian noise generator per split + fingerprint
│   ├── feature_selection.py        # M2: RF MDI selector + Random matched-k selector + diagnostics
│   ├── models.py                   # M3: unified PyTorch MLP + XGBoost wrapper, fit vs evaluate boundary
│   ├── metrics.py                  # M2/M6: predictive, robustness drops, deltas, diagnostics, paired agg
│   └── storage.py                  # M4/M5: atomic CSV/JSON writes, schema validation, resume index (module nhỏ)
├── tests/
│   ├── conftest.py                 # M0: synthetic binary tabular fixtures (d0=26, deterministic)
│   ├── test_config_and_seeds.py    # M0
│   ├── test_data_and_preprocessing.py # M1
│   ├── test_noise_and_selection.py # M2
│   ├── test_models.py              # M3
│   ├── test_pilot_vertical_slice.py# M4
│   ├── test_matrix_freeze_resume.py# M5
│   └── test_analyzer_and_metrics.py# M6
├── notebooks/
│   └── kaggle_runner.ipynb         # M7: thin runner gọi CLI tại frozen commit, không copy logic
├── results/
│   ├── manifests/                  # preflight, split indices, environment JSON, freeze manifest
│   ├── pilot/                      # validation-only pilot CSV + .meta.json
│   ├── tuning/                     # validation-only clean tuning CSV + .meta.json
│   ├── raw/                        # FINAL ONLY: unique fit CSV + .meta.json (never overwritten)
│   ├── selected_features/          # pilot/ và final/ JSON (ranking, scores, indices, counts)
│   ├── summary/                    # logical rows (with aliases), aggregated tables, missing report
│   └── figures/                    # Figure 1, Figure 2, Figure 3 (và pilot_figures tách riêng nếu có)
├── run_experiment.py               # M0 skeleton -> M4 pilot -> M5 full runner + freeze gate
└── analyze_results.py              # M6: manifest check, alias expansion, paired stats, figures
```

### 3.2. Data Flow & Ranh giới Anti-Leakage

```mermaid
flowchart TD
    A["OpenML Dataset (preflight + snapshot hash)"] --> B["Fixed Stratified Split 70/15/15 + Train Cap <= 10,000"]
    B --> C1["TrainingBundle: X_train, y_train, X_val, y_val"]
    B -. "Holdout Boundary (FINAL + Freeze Manifest ONLY)" .-> C2["HoldoutBundle: X_test, y_test"]
    C1 --> D["Train-only Fit: (Optional Imputer) + QuantileTransformer(normal)"]
    D --> E1["Transform X_train, X_val (d0 features)"]
    D -. "Transform only (no refit) in FINAL" .-> E2["Transform X_test (d0 features)"]
    E1 --> F["Nested N100 Noise Generator (independent stream per split)"]
    E2 -. "Independent test noise stream in FINAL" .-> F
    F --> G1["M1 XGBoost (all d0+dn)"]
    F --> G2["M2 MLP (all d0+dn)"]
    F --> G3["M3 RF MDI fit on X_train, y_train -> Top-k sorted -> MLP"]
    F --> G4["M4 Random uniform(d, k, seed) -> k sorted -> MLP"]
    G1 & G2 & G3 & G4 --> H1["Pilot / Tuning: Val metrics ONLY (test=NA)"]
    G1 & G2 & G3 & G4 -. "After Freeze + --final" .-> H2["Final: Val + Test metrics -> Atomic CSV + Sidecar"]
    H2 --> I["analyze_results.py -> Alias Expansion + Paired Metrics + Figures"]
```

**Cơ chế chống leakage bằng cấu trúc code (by construction):**
1. `TrainingBundle` không chứa `X_test`, `y_test`. Trong `--pilot` và `--tune`, runner không truyền `HoldoutBundle` vào hàm train/eval và không gọi `transform(X_test)` hay `predict(X_test)`.
2. `fit_preprocessor` chỉ nhận `X_train` (training subsample).
3. `select_rf_features(X_train, y_train, k, rf_config, seed)` không có tham số `X_val`, `X_test`, `y_test`, `noise_mask`, hay `feature_names`.
4. `select_random_features(n_features, k, seed)` chỉ nhận đúng 3 số nguyên `(n_features, k, seed)`.
5. Diagnostics (`selected_original_count`, `selected_noise_count`) chỉ được tính **sau khi** selector trả về `selected_indices`, dựa trên `idx < d0` (original) vs `idx >= d0` (noise).

### 3.3. Thiết kế Seed Derivation, Manifest, Run Keys & Alias

#### A. Deterministic Seed Derivation (`scheme_version = "v1"`, cập nhật theo **A3**)
Không dùng Python `hash()`. Mỗi seed mục đích được tính bằng:
`seed = int.from_bytes(hashlib.sha256(f"v1|{dataset}|{repeat_seed}|{scope}|{purpose}".encode("utf-8")).digest()[:4], "big") % (2**31 - 1)`
- Cố định theo dataset (mọi repeats): `split_seed = 42`, `subsample_seed = 43`, `preprocessing_seed = 44`.
- Theo `(dataset, repeat_seed)`:
  - **Noise streams (độc lập theo split, nested theo noise level):**
    - `noise_train`: `derive_seed(dataset, repeat_seed, "noise", "train")`
    - `noise_val`: `derive_seed(dataset, repeat_seed, "noise", "val")`
    - `noise_test`: `derive_seed(dataset, repeat_seed, "noise", "test")` (chỉ tiêu thụ ở final)
  - **Model seeds (theo **A3**, KHÔNG đưa `experiment` hay `condition` vào derivation):**
    - `model_xgboost`: `derive_seed(dataset, repeat_seed, "model", "xgboost")`
    - `model_mlp`: `derive_seed(dataset, repeat_seed, "model", "mlp")` — dùng chung cho **M2 (`mlp`), M3 (`rf_filter`), và M4 (`random_selection`)** trong cùng `(dataset, repeat_seed)` để giữ pairing; không claim identical initialization khi `input_dim` khác nhau.
  - **Selector streams (deterministic theo cell & selector family):**
    - `selector_rf`: `derive_seed(dataset, repeat_seed, "selector", experiment, condition, "rf_filter")`
    - `selector_random`: `derive_seed(dataset, repeat_seed, "selector", experiment, condition, "random_selection")`
- Toàn bộ actual seeds được ghi vào CSV và `.meta.json`. Gọi `N50` trước `N25` sinh ra đúng cùng ma trận vì `N25`/`N50` luôn cắt prefix `[:, :dn]` từ ma trận `N100` sinh bởi cùng `(noise_train/val/test)` stream.

#### B. Run Identity, Tuning Identity & Atomic Resume (`I4`, cập nhật theo **A2, A4, A6**)
- **Giai đoạn pre-pilot (M0–M4, theo **A6**):** dùng `run_id` đơn giản, CSV 36 cột chuẩn + JSON sidecar tối thiểu, chưa triển khai full `execution_key`, retry management hay full resume để ưu tiên MVE sớm.
- **Giai đoạn M5–M6 đầy đủ:**
  1. **Scientific Cell Key (`scientific_cell_key`):** SHA-256 (12 hex) của JSON canonical gồm:
     `{experiment, dataset, dataset_snapshot_id, condition, model, repeat_seed, split_id, config_id}`.
  2. **Tuning Run Identity (**A2**):** tách biệt hoàn toàn khỏi final records; gồm `{phase="tuning", dataset, dataset_snapshot_id, split_id, model, candidate_id, effective_model_config_hash, tuning_seed}` nên các candidates không thể collision với nhau hoặc với final, và `--tune --resume` chỉ skip đúng candidate đã hoàn thành.
  3. **Execution Key (`execution_key`):** SHA-256 (12 hex) của JSON canonical gồm:
     `{scientific_cell_key, phase, git_commit, environment_id, device, thread_policy}`.
     Working tree của tracked source phải sạch ở `--final`; mọi generated artifacts và `freeze_manifest.json` được gitignore (**A1**) để không gây dirty working tree.
  4. **File Naming & Atomic Write:**
     - Raw CSV (đúng 36 cột chuẩn từ `PROJECT_PLAN.md §7.5`): `results/<phase_dir>/<dataset>_<exp>_<model>_<cond>_seed<seed>__<exec8>__a<NN>.csv`
     - Extended sidecar JSON: `...__a<NN>.meta.json` (chứa `schema_version`, `phase`, `dataset_snapshot_id`, `scientific_cell_key`, `execution_key`, `attempt_id`, `actual_noise_ratio`, `seed_stream_manifest`, `noise_fingerprint`, `timestamps`, `selected_features_path`, `error_path`).
     - **Atomic write:** ghi sidecar & selected features trước, rồi ghi CSV vào `<path>.tmp.<pid>` cùng filesystem, `flush` + `os.fsync`, sau đó `os.replace()`.
     - **Resume:** chỉ skip nếu tìm thấy record cùng `execution_key` (hoặc `tuning_identity_key` khi `--tune`) có `status == "success"`, schema hợp lệ, không thiếu metric bắt buộc và các artifact liên kết hợp lệ. Failed/partial không bị skip và không bị xóa khi retry.
  5. **Duplicate Execution & Cross-Environment Handling (**A4**):**
     - Phân biệt frozen scientific protocol với `approved_environments` (cho phép chuyển môi trường nếu Technical Lead phê duyệt và ghi provenance).
     - `analyze_results.py` phải phát hiện nhiều bản ghi `success` cho cùng `scientific_cell_key` **cả giữa nhiều `environment_id` khác nhau lẫn trong cùng một `environment_id`**, không tự đếm duplicate executions thành independent observations, và không trộn runtime giữa các môi trường không tương đương.

#### C. Alias Expansion Contract (`P5`, `I5`)
Runner **chỉ fit và ghi raw unique fits**. `analyze_results.py` tạo 4 logical alias rows mỗi `(dataset, repeat_seed)`:
- `(E2, N0, rf_filter)` → alias từ `(E2, N0, mlp)` (`is_alias=True`, `source_run_id=<mlp_run_id>`, `n_selected_features=d0`, `selected_original_count=d0`, `selected_noise_count=0`, `noise_rejection=NA`, `selector_time=0.0`, kế thừa `val/test metrics` & `train_time` gắn nhãn alias).
- `(E2, N0, random_selection)` → alias từ `(E2, N0, mlp)` (tương tự).
- `(E1, N0, xgboost)` → alias từ `(E2, N0, xgboost)` (`is_alias=True`, `source_run_id=<xgb_run_id>`).
- `(E1, N0, mlp)` → alias từ `(E2, N0, mlp)` (`is_alias=True`, `source_run_id=<mlp_run_id>`).
- **Quy tắc bảo vệ:** chỉ alias khi source khớp cùng `dataset`, `dataset_snapshot_id`, `repeat_seed`, `split_id`, `config_id`, `phase`, `environment_id`. Nếu source thiếu → báo missing, **không giả số**. Khi tổng hợp tổng compute hoặc đếm số quan sát độc lập, loại trừ `is_alias=True`.

#### D. Freeze Manifest Lifecycle (`results/manifests/freeze_manifest.json`, cập nhật theo **A1 & A4**)
1. **Không tạo dependency vòng tròn với Git commit:** đầu tiên Technical Lead phê duyệt `DECISIONS.md` + `configs/experiment.yaml` (với `frozen: true`) và commit toàn bộ source code + `DECISIONS.md` + frozen config lên Git.
2. **Sinh manifest sau commit:** chỉ sau khi commit sạch xong mới tạo `results/manifests/freeze_manifest.json` tham chiếu trực tiếp `git_commit` đã commit, cùng `config_id`, `config_sha256`, `approved_tier`, `approved_datasets`, `approved_seeds`, `dataset_snapshots`, `split_ids`, `approved_environments` (**A4**), `decisions_approval_ref` và `approved_by_human`.
3. **Lưu ngoài tracked tree:** `results/` (gồm `freeze_manifest.json` và toàn bộ artifacts) nằm trong `.gitignore`, đồng thời được export/sao lưu kèm provenance. Nhờ đó các artifacts sinh ra không làm Git working tree bị dirty và không chặn lệnh `--final`.

### 3.4. Expected Experiment Counts (Ngân sách thiết kế — không phải kết quả)

| Phạm vi / Tier | Datasets | Repeats | Unique Predictor Fits | RF Selector Fits | Alias Rows | Logical Rows | Tuning Fits (Val-Only, ngoài final) | Test Evaluations |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Day 1 Pilot** (`pol`, E2 N0/N100) | 1 | 1 (`42`) | **6** (2 N0 + 4 N100) | **1** (N100) | 2 (tùy chọn pilot summary) | 8 (tùy chọn) | 0 | **0 (cấm)** |
| **Per (Dataset, Repeat)** | 1 | 1 | **16** (14 E2 + 2 E1) | **4** (3 E2 + 1 E1) | 4 | 20 | — | 16 (chỉ khi final) |
| **Tier 1 (MVE Final)** | 1 | 1 | **16** | **4** | 4 | 20 | ≤ 10 | 16 |
| **Tier 2 (MVP Final)** | 2 | 3 | **96** | **24** | 24 | 120 | ≤ 20 | 96 |
| **Tier 3 (Full Final)** | 3 | 3 | **144** | **36** | 36 | 180 | ≤ 30 | 144 |
| **Tổng Tier 3 thiết kế (ngoài pilot/debug)** | 3 | 3 | **144** | **36** | — | — | **≤ 30** | **Tổng fits ≤ 210** |

*Kích thước feature minh họa từ metadata tham chiếu (chưa xác minh tải thật):*
- `pol` (`d0=26`): E1 `k=19`; E2 `k=26`; `dn = [0, 7, 13, 26]` → tổng cột `[26, 33, 39, 52]`; actual noise ratio `[0%, 26.92%, 50.00%, 100.00%]`.
- `MiniBooNE` (`d0=50`): E1 `k=35`; E2 `k=50`; `dn = [0, 13, 25, 50]` → tổng cột `[50, 63, 75, 100]`; actual noise ratio `[0%, 26.00%, 50.00%, 100.00%]`.
- `jannis` (`d0=54`): E1 `k=38`; E2 `k=54`; `dn = [0, 14, 27, 54]` → tổng cột `[54, 68, 81, 108]`; actual noise ratio `[0%, 25.93%, 50.00%, 100.00%]`.

### 3.5. Đề xuất CLI Interface (Target Design)

```bash
# 1. Xem ma trận & số lượt fit dự kiến (không tải dữ liệu nặng / không train)
python run_experiment.py --config configs/experiment.yaml --tier tier3 --dry-run

# 2. Preflight dataset (tải & kiểm tra schema, xuất preflight JSON)
python run_experiment.py --config configs/experiment.yaml --dataset pol --preflight

# 3. Day 1 Vertical Slice Pilot (validation-only, E2 N0/N100, 6 predictor fits + 1 RF fit)
python run_experiment.py --config configs/experiment.yaml --dataset pol --seed 42 --device cpu --pilot

# 4. Clean Validation-Only Tuning (M1/M2, tối đa 5 ứng viên/model/dataset)
python run_experiment.py --config configs/experiment.yaml --dataset pol --device cpu --tune

# 5. Final Evaluation (CHỈ chạy sau freeze manifest + human approval; fail-closed nếu thiếu)
python run_experiment.py --config configs/experiment.yaml --freeze-manifest results/manifests/freeze_manifest.json --dataset pol --seed 42 --device cpu --final --resume
python run_experiment.py --config configs/experiment.yaml --freeze-manifest results/manifests/freeze_manifest.json --all --device cpu --final --resume

# 6. Tổng hợp & vẽ biểu đồ (đọc validated final records khớp manifest)
python analyze_results.py --freeze-manifest results/manifests/freeze_manifest.json --results-dir results/raw --out-dir results
```

**Guard rules của CLI:**
- `--pilot`, `--tune`, `--final`, `--preflight`, `--dry-run` là mutually exclusive modes; không có cờ mode → in lỗi & thoát (không mặc định mở test).
- `--final` từ chối chạy nếu thiếu `--freeze-manifest`, mismatch `config_sha256`/dataset snapshot/`git_commit`, dirty git tree, hoặc dataset/seed nằm ngoài phạm vi tier đã duyệt.
- `--all` chỉ liệt kê phạm vi `approved_datasets × approved_seeds` trong freeze manifest, không tự mở rộng sang Tier 3 nếu chỉ duyệt Tier 2.

### 3.6. Handoff Artifacts cho 2 Research/Content Leads

| Artifact | Thời điểm bàn giao | Người nhận |
|---|---|---|
| Preflight JSON (`results/manifests/preflight_*.json`) | M1 (`pol`), M5 (3 datasets) | Research Lead (cập nhật Slide 4 & Dataset Table) |
| Freeze manifest + `configs/experiment.yaml` + `DECISIONS.md` | Freeze Gate (cuối Ngày 2) | Research Lead (đối chiếu Methodology) |
| Pilot validation summary + runtime estimate | Sau M4 (cuối Ngày 1) | Evaluation Lead (kiểm tra CSV schema & figure template; gắn nhãn `VALIDATION-ONLY`) |
| Final `summary/*.csv`, `missing_report.csv`, `figures/fig1..3.png`, `README.md` | Sau Final Batches + M6/M7 | Evaluation Lead & Research Lead (Results/Discussion/Slides 8–11 & reproducibility check) |

---

## 4. Milestone Implementation Plan

Ưu tiên tuyệt đối: hoàn thành **M0 → M4 (Vertical Slice `pol` E2 N0/N100, 1 seed, validation-only)** trong Ngày 1 trước khi đầu tư vào automation mở rộng.

### Milestone M0 — Bootstrap, Environment & Config Contract (Ngày 1 — Khởi đầu, tối giản theo **A6**)
- **Objective:** Thiết lập môi trường Python 3.12.9 sạch có pin version, khởi tạo Git provenance, khung config & seed derivation (**A3**), synthetic fixtures và runner CLI skeleton.
- **Dependencies:** Phê duyệt plan này + phê duyệt cài đặt packages vào `.venv` và `git init`.
- **Ordered Tasks:**
  1. Khởi tạo Git repo (`git init`), tạo `.gitignore` (chặn `.venv/`, `__pycache__/`, `.pytest_cache/`, `data/cache/`, `results/`, `*.pkl`, secrets/tokens theo **A1**).
  2. Tạo `.venv` từ `C:\Users\G15\AppData\Local\Programs\Python\Python312\python.exe`, cài đặt và ghi `requirements.txt` (pinned: `numpy`, `pandas`, `scikit-learn`, `scipy`, `xgboost`, `torch` CPU wheel trước, `pyyaml`, `matplotlib`, `seaborn`, `pytest`).
  3. Tạo `DECISIONS.md` ghi nhận đầy đủ các quyết định đã phê duyệt (`A1–A6`, `D1–D5`, `D7–D13`) và các mục `PENDING` (`D6`, `D14`, `FREEZE`).
  4. Tạo `configs/experiment.yaml` với cấu trúc theo `I3`, `candidate_id` rõ ràng (**A2**), đánh dấu `frozen: false`.
  5. Viết `src/config.py` (tối giản theo **A6**): load/validate YAML schema, deterministic seed derivation theo **A3** (`derive_noise_seeds`, `derive_model_seed`, `derive_selector_seed`), môi trường snapshot (`collect_environment_metadata`). Hoãn full `execution_key` & freeze validation sang M5.
  6. Tạo `tests/conftest.py` (synthetic binary fixture `d0=26`, `n=400`, deterministic) và `tests/test_config_and_seeds.py`; tạo `run_experiment.py` skeleton hỗ trợ `--help`, mode validation và `--preflight`.
- **Files / Symbols dự kiến:** `.gitignore`, `requirements.txt`, `DECISIONS.md`, `configs/experiment.yaml`, `src/__init__.py`, `src/config.py` (`load_config`, `validate_config`, `derive_seed`, `derive_noise_seeds`, `derive_model_seed`, `derive_selector_seed`, `collect_environment_metadata`), `run_experiment.py`, `tests/conftest.py`, `tests/test_config_and_seeds.py`.
- **Contracts / Invariants áp dụng:** `P1`, `P3`, `P8`, `I1`, `I3`, `A1`, `A3`, `A6`.
- **Acceptance Criteria:** `V0.3` (versions, config validation, relative paths, UTF-8, `.gitignore`, no secrets, CLI `--help` pass).
- **Verification Commands:**
  - `.venv\Scripts\python.exe -m pytest -q tests/test_config_and_seeds.py`
  - `.venv\Scripts\python.exe run_experiment.py --help`
- **Risks & Fallback:** Nếu tải PyTorch wheel chậm/lỗi mạng → thử CPU-only index `https://download.pytorch.org/whl/cpu` (nhẹ hơn nhiều so với CUDA wheel) để không trễ pilot Ngày 1; chỉ cân nhắc CUDA wheel nếu benchmark cần.
- **Approval Gate:** M0 được phép thực hiện liên tục cùng M1 theo review 26/11/2026; phải chạy verification tests riêng cho M0.

### Milestone M1 — Data Preflight, Fixed Stratified Split & Train-Only Preprocessing (Ngày 1, cập nhật theo **A5**)
- **Objective:** Tải & preflight thật dataset `pol` (OpenML 44122) với kiểm tra duplicate chi tiết (**A5**), cố định stratified 70/15/15 split + train cap ≤ 10.000 (**D5**), và xây dựng train-only preprocessing (**D7**) tách biệt tuyệt đối holdout test.
- **Dependencies:** M0 hoàn tất; sử dụng `sklearn.datasets.fetch_openml` (**D2**).
- **Ordered Tasks:**
  1. Viết `src/data.py`: tải OpenML dataset theo ID + local cache có fingerprint, tạo preflight report (`openml_id`, `version`, `n_samples`, `n_features`, `dtypes`, `target_name`, `class_counts`, `missing_counts`, `n_constant_cols`, `snapshot_sha256`), kèm kiểm tra duplicate theo **A5**: phân biệt exact duplicates `(X, y)`, duplicate feature vectors `X` có conflicting labels `y`, và duplicates xuyên split (không tự động bỏ samples hoặc columns).
  2. Implement `create_fixed_splits` (stratified 70/15/15 hai bước + stratified train cap `min(10000, n_train)`, lưu `row_id` ổn định + `split_manifest.json`) và tách `TrainingBundle` (train/val) khỏi `HoldoutBundle` (test).
  3. Viết `src/preprocessing.py`: fit `QuantileTransformer(output_distribution="normal", n_quantiles=min(1000, n_train), subsample=100000, random_state=44)` (và imputer chỉ khi `missing_policy` được duyệt) **chỉ trên `X_train`**, transform `X_val` (và `X_test` chỉ khi hàm final gọi); validate finite numeric values, shape, feature order và `d0`.
  4. Tạo `data/README.md` và viết `tests/test_data_and_preprocessing.py` gồm spy/crafted-data test chứng minh thay đổi `X_val`/`X_test` không làm đổi fitted transformer và test phân biệt 3 loại duplicate theo **A5** (không auto-drop).
  5. Chạy preflight thật trên `pol` (44122) và lưu `results/manifests/preflight_pol.json`.
- **Files / Symbols dự kiến:** `src/data.py` (`TrainingBundle`, `HoldoutBundle`, `analyze_duplicates`, `inspect_dataset`, `create_fixed_splits`, `run_preflight`, `build_training_bundle`, `build_holdout_bundle`), `src/preprocessing.py` (`FittedPreprocessor`, `fit_preprocessor`, `transform_features`, `preprocess_training_bundle`), `data/README.md`, `tests/test_data_and_preprocessing.py`.
- **Contracts / Invariants áp dụng:** `P2`, `I2`, `A5`.
- **Acceptance Criteria:** `V1.1` (`pol` thật; `MiniBooNE`/`jannis` ghi rõ `NOT RUN` tới M5), `V1.2`, `V1.3`, `V1.4`, `V1.5`.
- **Verification Commands:**
  - `.venv\Scripts\python.exe -m pytest -q tests/test_data_and_preprocessing.py`
  - `.venv\Scripts\python.exe run_experiment.py --config configs/experiment.yaml --dataset pol --preflight`
- **Risks & Fallback:** Nếu OpenML `44122` lỗi tải hoặc schema không phải binary/numeric → dừng báo blocker ngay, không tự đoán target. Nếu phát hiện duplicate rows (exact / conflicting labels / cross-split), missing values hoặc constant columns → dừng báo preflight report để Technical Lead chốt **D6** trước khi tiếp tục.
- **Approval Gate (STOP CONDITION):** Dừng sau M1 báo cáo kết quả tests và `preflight_pol.json` để Technical Lead duyệt **D6** và cho phép chuyển sang M2.

### Milestone M2 — Nested Gaussian Noise & Feature Selectors (RF MDI + Random) (Ngày 1)
- **Objective:** Cài đặt nested Gaussian noise generator độc lập theo split và 2 selectors (`rf_filter`, `random_selection`) cùng công thức diagnostics và unit tests bất biến khoa học.
- **Dependencies:** M1 hoàn tất (có thể thiết kế song song với M1 bằng synthetic fixture `d0=26`).
- **Ordered Tasks:**
  1. Viết `src/noise.py`: tính `dn` (`0`, `ceil(d0/4)`, `ceil(d0/2)`, `d0`), sinh ma trận `N100` theo `noise_train`/`noise_val`/`noise_test` streams riêng, cắt prefix theo condition, append sau original columns, trả về arrays + `noise_fingerprint` (SHA-256).
  2. Viết `src/feature_selection.py`:
     - `select_rf_features`: fit `RandomForestClassifier` chỉ trên `(X_train, y_train)`, sort MDI `feature_importances_` giảm dần, tie-break bằng `np.lexsort((indices, -importances))`, lấy Top-`k`, sort selected indices tăng dần theo input order; đo `selector_time` chính xác.
     - `select_random_features`: `np.random.default_rng(seed).choice(n_features, size=k, replace=False)`, sort tăng dần; không nhận `y` hay noise mask.
     - `apply_feature_indices` và `compute_k(experiment, d0)` (`E1 -> ceil(0.7*d0)`, `E2 -> d0`).
  3. Viết phần lõi `src/metrics.py`: `compute_predictive_metrics` (Accuracy, Macro-F1, optional ROC-AUC từ proba), `compute_selection_diagnostics` (`selected_original_count`, `selected_noise_count`, `retention`, `rejection`, `expected_random_retention`, `expected_random_rejection` theo actual `dn`).
  4. Viết `tests/test_noise_and_selection.py` kiểm chứng đầy đủ prefix equality, order independence (N50 trước N25), stream independence, tie-breaking, no-mask/no-label contract, và `d0=26` counts (`[26, 33, 39, 52]`, E1 `k=19`, E2 `k=26`).
- **Files / Symbols dự kiến:** `src/noise.py` (`compute_dn`, `generate_nested_noise`, `inject_noise`), `src/feature_selection.py` (`SelectionResult`, `compute_k`, `select_rf_features`, `select_random_features`, `apply_feature_indices`), `src/metrics.py`, `tests/test_noise_and_selection.py`.
- **Contracts / Invariants áp dụng:** `P3`, `P4`, `P5`, `P7`, `I2`.
- **Acceptance Criteria:** `V2.1`, `V2.2`, `V2.3`, `V2.4`, `V2.5`, `V2.6`.
- **Verification Commands:**
  - `.venv\Scripts\python.exe -m pytest -q tests/test_noise_and_selection.py`
- **Risks & Fallback:** RF đa luồng gây tranh chấp CPU hoặc nhiễu runtime → giới hạn `n_jobs` cố định trong config (ví dụ `n_jobs=4` hoặc `1` cho benchmark ổn định, chốt sau pilot).
- **Approval Gate:** Tất cả invariant tests `V2.1–V2.6` pass.

### Milestone M3 — Unified Models (XGBoost & PyTorch MLP) Validation-Only (Ngày 1)
- **Objective:** Xây dựng một implementation PyTorch MLP dùng chung cho M2/M3/M4 và wrapper XGBoost với checkpoint restore, timing chuẩn và kiểm chứng cách ly test set.
- **Dependencies:** M0 (có thể làm song song với M2).
- **Ordered Tasks:**
  1. Viết `src/models.py`:
     - `TabularMLP(nn.Module)`: 1–2 hidden layers, ReLU, optional Dropout, 1 binary logit output.
     - `train_mlp(X_train, y_train, X_val, y_val, config, seed, device)`: `BCEWithLogitsLoss`, Adam, early stopping theo `val_loss`, deep-copy `state_dict` khi cải thiện, restore best state, đánh giá ở `model.eval()` + `torch.no_grad()`, `torch.cuda.synchronize()` trước/sau timing nếu `device == "cuda"`, trả về `TrainResult` (`model`, `val_metrics`, `val_loss`, `train_time`, `epochs_run`, `best_epoch`, `n_params`).
     - `train_xgboost(X_train, y_train, X_val, y_val, config, seed, device)`: `XGBClassifier` với seed, thread limit (`nthread`), timing tách bạch.
     - Hàm `evaluate_model(model, X, y, threshold, zero_division)` tách rời khỏi `train_*` để đảm bảo pilot/tuning không bao giờ gọi trên holdout.
  2. Viết `tests/test_models.py`:
     - Kiểm chứng M2/M3/M4 gọi cùng class/hyperparameters với `input_dim` khác nhau và fresh initialization.
     - Kiểm chứng best-checkpoint restore bằng fixture có `val_loss` dao động (best epoch < last epoch) và xác nhận `eval()` mode không còn dropout randomness.
     - Kiểm chứng spy evaluator không nhận lời gọi nào cho test split trong chế độ validation-only.
     - CPU smoke fit nhỏ: không NaN, metric `[0, 1]`, runtime ≥ 0, `1 <= best_epoch <= epochs_run`.
- **Files / Symbols dự kiến:** `src/models.py` (`TabularMLP`, `ModelFitResult`, `train_mlp`, `train_xgboost`, `predict_proba`, `evaluate_predictions`), `tests/test_models.py`.
- **Contracts / Invariants áp dụng:** `P4`, `P6`, `P7`, `I2`.
- **Acceptance Criteria:** `V3.1`, `V3.2` (phần early stopping + test-isolation spy), `V3.4`.
- **Verification Commands:**
  - `.venv\Scripts\python.exe -m pytest -q tests/test_models.py`
- **Risks & Fallback:** MLP không hội tụ hoặc chậm trên CPU → kiểm tra `float32` dtype, batch size (128/256), LR (`1e-3`), `torch.set_num_threads(...)`; điều chỉnh trong pilot validation-only.
- **Approval Gate:** Tất cả tests `V3.1`, `V3.2` (pilot guard), `V3.4` pass.

### Milestone M4 — Vertical Slice Pilot (`pol`, E2 N0/N100, Seed 42, Validation-Only) (Cột mốc trọng tâm Ngày 1, tối giản theo **A6**)
- **Objective:** Kết nối toàn bộ pipeline end-to-end chạy thật **pilot Ngày 1** trên `pol` (`E2`, `N0` + `N100`, seed `42`, CPU, validation-only): đúng **6 unique predictor fits + 1 RF fit**, xuất đủ artifacts tối thiểu (36 cột CSV + JSON sidecar tối thiểu, chưa cần full execution key/retry/resume theo **A6**) và đo runtime thật.
- **Dependencies:** M1, M2, M3 hoàn tất.
- **Ordered Tasks:**
  1. Viết `src/storage.py` (phiên bản tối giản trước pilot theo **A6**): atomic write CSV (36 cột chuẩn) + minimal `.meta.json` sidecar + `selected_features/*.json` + `environment.json`; kiểm tra schema không cho ghi `test_*` trong mode `pilot`/`tuning` (bắt buộc `NA`).
  2. Hoàn thiện mode `--pilot` trong `run_experiment.py`: enumerate đúng 6 unique fits (`N0`: `xgboost`, `mlp`; `N100`: `xgboost`, `mlp`, `rf_filter`, `random_selection`) + 1 RF fit (`N100`), xuất vào `results/pilot/` và `results/selected_features/pilot/`.
  3. Viết `tests/test_pilot_vertical_slice.py` (chạy trên synthetic fixture để test CI nhanh, xác nhận số lượng fits = 6 + 1 RF, zero test calls, schema đầy đủ, identity E2/N0 không fit RF/MLP thừa).
  4. Chạy lệnh pilot thật trên `pol` CPU từ repo root; thu thập validation metrics, diagnostics và CPU runtime breakdown (ước lượng tổng thời gian cho Tier 2 / Tier 3).
- **Files / Symbols dự kiến:** `src/storage.py` (`write_run_artifacts_atomic`, `write_selected_features_atomic`, `write_environment_manifest`), `run_experiment.py` (`run_pilot`), `tests/test_pilot_vertical_slice.py`.
- **Contracts / Invariants áp dụng:** `P1–P7`, `I2`, `I3`, `A6`.
- **Acceptance Criteria:** `V4.1`, `V4.2`, `V4.3`.
- **Verification Commands:**
  - `.venv\Scripts\python.exe -m pytest -q tests/test_pilot_vertical_slice.py`
  - `.venv\Scripts\python.exe run_experiment.py --config configs/experiment.yaml --dataset pol --seed 42 --device cpu --pilot`
- **Risks & Fallback:** Nếu runtime CPU cho `pol` quá cao (ví dụ RF 300 trees hoặc MLP epochs lớn) → báo số đo thực tế và đề xuất điều chỉnh `n_estimators`/`threads`/batch hoặc thử benchmark GPU cục bộ (RTX 3050) / Kaggle trước khi chốt M5.
- **Approval Gate (MAJOR GATE — Cuối Ngày 1):** Technical Lead review validation output, runtime estimate, MLP convergence và quyết định **D14** (chọn môi trường compute: Local CPU vs Local GPU vs Kaggle; Tier 2 vs Tier 3) trước khi mở M5.

### Milestone M5 — Full Matrix Enumeration, Clean Tuning, Freeze Gate & Atomic Resume (Ngày 2, cập nhật theo **A1, A2, A4, A6**)
- **Objective:** Preflight 2 dataset còn lại (`MiniBooNE`, `jannis`), hoàn thiện enumerator E1/E2 (`--dry-run`), clean validation tuning (`--tune`) với identity riêng theo candidate (**A2**), full two-tier `execution_key` + retry + `--resume` (**A6**), cơ chế `approved_environments` (**A4**), và cổng khóa `--final` + post-commit gitignored `freeze_manifest.json` (**A1**).
- **Dependencies:** M4 được duyệt; chốt danh sách 5 candidate configs cho XGBoost và MLP (và `D6`, `D14`).
- **Ordered Tasks:**
  1. Chạy preflight thật cho `MiniBooNE` (44128) và `jannis` (45021) với phân tích duplicate theo **A5**; nếu schema lệch hoặc không tải được thì áp dụng fallback (`44130` / `44123`) sau khi được duyệt. Kiểm tra `k < d0` tại E1 cho cả 3 dataset.
  2. Triển khai enumerator đầy đủ trong `run_experiment.py` (hoặc tách `src/runner.py` nếu `run_experiment.py` > ~350 dòng): hỗ trợ `--dry-run` in chính xác counts (16 unique fits + 4 RF fits / dataset / repeat; Tier 1/2/3 = 16/96/144; ≤30 tuning fits; 0 raw alias fits).
  3. Triển khai `--tune` (clean train/val, tối đa 5 ứng viên/model/dataset, chọn theo `val_accuracy` + tie-break đã duyệt, lưu `results/tuning/`, test fields = `NA`) với **tuning run identity riêng theo `candidate_id` + `effective_model_config_hash`** (**A2**).
  4. Hoàn thiện full two-tier identity (`scientific_cell_key` + `execution_key`), extended `.meta.json`, retry attempt management (`attempt_id`), và `--resume` (skip chỉ complete valid success; failed/partial/missing artifact/changed config-commit-env/changed tuning candidate thì không skip; retry không ghi đè raw cũ).
  5. Triển khai `--final` guard theo **A1 & A4**: bắt buộc `--freeze-manifest` (lưu ngoài Git tree tại `results/manifests/freeze_manifest.json`), đối chiếu `config_sha256`, `dataset_snapshot_id`, `split_id`, `git_commit` (source commit trước khi tạo manifest), clean tracked source tree (không bị ảnh hưởng bởi `results/` đã gitignore), `device`/`environment_id` nằm trong `approved_environments`, `approved_tier`/`approved_datasets`/`approved_seeds`, và `decisions_approval_ref`; fail closed nếu thiếu/lệch.
  6. Viết `tests/test_matrix_freeze_resume.py` kiểm chứng toàn bộ `V5.1–V5.5`, cộng thêm **tests riêng cho A2** (tuning candidate collision-freedom & candidate-level resume), **A1** (post-commit manifest + gitignored artifacts không gây dirty tree), và **A4** (`approved_environments`).
- **Files / Symbols dự kiến:** `run_experiment.py`, `src/runner.py` (tùy độ dài), `src/config.py` (`compute_scientific_cell_key`, `compute_tuning_identity_key`, `compute_execution_key`, `validate_freeze_manifest`), `src/storage.py`, `configs/experiment.yaml`, `tests/test_matrix_freeze_resume.py`.
- **Contracts / Invariants áp dụng:** `P2`, `P5`, `P6`, `P8`, `I3`, `I4`, `A1`, `A2`, `A4`, `A5`, `A6`.
- **Acceptance Criteria:** `V1.1` (đủ 3 datasets), `V3.2`, `V3.3`, `V5.1`, `V5.2`, `V5.3`, `V5.4`, `V5.5`.
- **Verification Commands:**
  - `.venv\Scripts\python.exe -m pytest -q tests/test_matrix_freeze_resume.py`
  - `.venv\Scripts\python.exe run_experiment.py --config configs/experiment.yaml --tier tier3 --dry-run`
  - `.venv\Scripts\python.exe run_experiment.py --config configs/experiment.yaml --dataset pol --device cpu --tune` (sau khi duyệt bước M5)
- **Risks & Fallback:** Nếu tuning 30 fits quá lâu → giảm xuống 3 ứng viên/model/dataset (được phép theo `P5`/`PROJECT_PLAN §4.3`) trước khi freeze và ghi nhận vào `DECISIONS.md`.
- **Approval Gate (CRITICAL FREEZE GATE — Cuối Ngày 2):** Technical Lead chốt toàn bộ P8 open decisions, cập nhật `DECISIONS.md` + `configs/experiment.yaml` (`frozen: true`), commit source/decisions/config trước, rồi mới sinh `freeze_manifest.json` tham chiếu commit đó (**A1**). **Agent không tự duyệt hay tự chạy `--final`.**

### Milestone M6 — Analyzer, Alias Expansion, Paired Aggregation & Figures (Ngày 2–3; cập nhật theo **A4**)
- **Objective:** Xây dựng `analyze_results.py` chuẩn hóa logical rows (có alias), kiểm tra missing & duplicate executions (**A4**), tính paired drops/deltas đúng công thức, và sinh summary tables + 3 figures chính.
- **Dependencies:** Schema raw CSV/JSON chốt ở M4 (có thể phát triển & test trên synthetic final fixtures song song với M5).
- **Ordered Tasks:**
  1. Hoàn thiện `src/metrics.py`: `compute_robustness_drops`, `compute_paired_deltas`, `aggregate_mean_sd` (`ddof=1`, `NA` nếu `n=1`, trả về `n_valid`, `coverage`), kiểm tra zero-denominator → `NA`, giữ nguyên drop âm.
  2. Viết `analyze_results.py`:
     - Đọc raw `status == "success"` records khớp `freeze_manifest.json`; loại bỏ/báo cáo failed/invalid/mismatched.
     - **Kiểm tra duplicate executions theo A4:** phát hiện mọi trường hợp có ≥ 2 bản ghi `success` cho cùng `scientific_cell_key` **cả trên nhiều `environment_id` khác nhau lẫn trong cùng một `environment_id`**; báo conflict rõ ràng và không tính thành independent observations.
     - Expand 4 aliases/dataset/repeat (`E2/N0` M3/M4 → `E2/N0` M2; `E1/N0` M1/M2 → `E2/N0` M1/M2) có `is_alias`, `source_run_id`; thiếu source → báo missing.
     - Đảm bảo E2 drop chỉ ghép `E2/N0` cùng model (qua identity alias với M3/M4), không bao giờ lấy E1.
     - Nhóm runtime theo `(environment_id, device, thread_policy)` (không trộn runtime các môi trường không tương đương theo **A4**), không tính alias thành chi phí compute mới.
     - Xuất `results/summary/logical_results.csv`, `summary_e1.csv`, `summary_e2.csv`, `paired_comparisons.csv`, `diagnostics_and_runtime.csv`, `missing_and_conflicts_report.csv`.
     - Sinh **Figure 1** (E1 clean comparison), **Figure 2** (E2 robustness curves 4 models × noise ratio, 1 panel/dataset, mean ± SD), **Figure 3** (selector retention/rejection & expected random reference) vào `results/figures/` với nhãn rõ experiment, dataset, units, `n` thực tế.
  3. Hỗ trợ cờ riêng `--pilot-summary` (chỉ đọc `results/pilot/`, ghi vào `results/pilot/summary/`, gắn nhãn `VALIDATION-ONLY`) để kiểm tra trực quan hóa sớm nếu cần.
  4. Viết `tests/test_analyzer_and_metrics.py` kiểm chứng bằng fixture số (`0.90 -> 0.80`, `RF=0.86`, `Random=0.81`, negative drop, zero denominator, 180 logical rows / 36 aliases cho Tier 3, missing source, duplicate executions cả **same-environment** và **cross-environment** theo **A4**).
- **Files / Symbols dự kiến:** `analyze_results.py`, `src/metrics.py`, `tests/test_analyzer_and_metrics.py`.
- **Contracts / Invariants áp dụng:** `P5`, `P7`, `I4`, `I5`.
- **Acceptance Criteria:** `V6.1`, `V6.2`, `V6.3`, `V6.4`, `V6.5`.
- **Verification Commands:**
  - `.venv\Scripts\python.exe -m pytest -q tests/test_analyzer_and_metrics.py`
- **Risks & Fallback:** Trục Figure 2 có actual noise ratio khác danh nghĩa (`7/26 = 26.9%`) → vẽ theo mức thiết kế (0/25/50/100%) kèm chú thích actual ratio trên caption/bảng đúng `MASTER_CONTENT.md §10.2`.
- **Approval Gate:** Tất cả tests `V6.1–V6.5` pass; Content Leads kiểm tra thử format bảng/hình trên synthetic fixture.

### Milestone M7 — Reproducibility, README & Kaggle Thin Runner (Ngày 3–5; song song trước/trong final batches)
- **Objective:** Đóng gói hướng dẫn tái lập `README.md`, `notebooks/kaggle_runner.ipynb` mỏng không trùng lặp logic và kiểm tra khả năng chạy lại sạch.
- **Dependencies:** M5, M6 hoàn tất (CLI & freeze manifest đã ổn định).
- **Ordered Tasks:**
  1. Viết `README.md`: cấu trúc repo, setup Python 3.12 `.venv`, toàn bộ lệnh (`--preflight`, `--pilot`, `--tune`, `--dry-run`, `--final --resume`, `analyze_results.py`), quy trình freeze/rerun/incident, cấu trúc artifacts, known limitations.
  2. Tạo `notebooks/kaggle_runner.ipynb` mỏng: clone/checkout `<FROZEN_COMMIT>` (hoặc attach dataset/source snapshot nếu private/offline), `pip install -r requirements.txt`, kiểm tra device, restore previous batch artifacts, gọi `run_experiment.py ... --final --resume`, đóng gói output `/kaggle/working`. Không hardcode token, không copy training logic.
  3. Rà soát toàn bộ repo: không hardcode đường dẫn máy cá nhân (`C:\Users\...`, `D:\...`), không token/secret, kiểm tra `requirements.txt` khớp môi trường đã test.
- **Files / Symbols dự kiến:** `README.md`, `notebooks/kaggle_runner.ipynb`, `requirements.txt`.
- **Contracts / Invariants áp dụng:** `P6`, `P8`, `I1`, `I5`, `I6`.
- **Acceptance Criteria:** `V7.1`, `V7.2` (nếu chưa chạy thật trên Kaggle ghi rõ `NOT RUN`), `V7.3` (sẵn sàng gate), `V7.4` (cấu trúc bàn giao).
- **Verification Commands:**
  - `.venv\Scripts\python.exe -m pytest -q` (toàn bộ test suite)
  - Quét chuỗi cứng (`Select-String` tìm `C:\`, `D:\`, `ghp_`, `kaggle_key`) trên `src/`, `configs/`, `notebooks/`, `run_experiment.py`, `analyze_results.py`.
- **Risks & Fallback:** Kaggle hết quota hoặc không có Internet → dùng Local CPU/GPU đã benchmark hoặc Kaggle CPU session; notebook hỗ trợ gắn source snapshot offline.
- **Approval Gate:** Xác nhận toàn bộ `V0–V7.2` sẵn sàng trước khi kích hoạt Final Batches.

### Giai đoạn hậu Freeze — Authorized Final Evaluation Batches (Ngày 3–5, CẦN LỆNH RIÊNG)
- **Không nằm trong phạm vi thực thi tự động.** Chỉ chạy sau khi Technical Lead hoàn thành **Freeze Gate (`V7.3`)** và ban hành lệnh rõ ràng cho từng batch:
  1. **Batch 1 (Ngày 3):** Seed đầu (`42`) trên các dataset thuộc tier đã duyệt (`pol` trước, sau đó dataset high-dimensional thứ 2, rồi thứ 3 nếu Tier 3).
  2. **Batch 2 (Ngày 4):** Bổ sung repeats (`21`, `84`) với `--final --resume`, xử lý failed runs (giữ provenance).
  3. **Batch 3 (Ngày 5):** Chạy `analyze_results.py` trên frozen final records, đối chiếu coverage (`V7.4`), bàn giao tables/figures/README cho Research & Evaluation Leads.

### Công việc có thể làm song song / trì hoãn
- **Song song:** M2 & M3 có thể làm song song ngay sau M0; M6 (analyzer trên synthetic fixtures) có thể làm song song với M5; 2 Content Leads viết draft Sections 1–9 và dựng report/slide skeleton từ Ngày 1 mà không cần đợi code.
- **Hoãn / Bỏ qua nếu thiếu thời gian:** `notebooks/exploration.ipynb` (tùy thời gian theo `I1`), E1 trong pilot Ngày 1 (optional theo `P5`), Kaggle GPU setup nếu Local CPU/GPU benchmark đã đủ nhanh cho Tier 2/Tier 3.

---

## 5. Verification Strategy & Phase Transitions

### 5.1. Sơ đồ chuyển pha (Phase Gates)

```mermaid
stateDiagram-v2
    [*] --> Planning: Read-only audit & plan
    Planning --> Implementation: Technical Lead approves plan + M0
    Implementation --> PilotGate: M0-M4 done (pol E2 N0/N100 val-only)
    PilotGate --> Implementation: Review metrics/runtime -> approve M5-M7
    Implementation --> FreezeGate: M5-M6 done + all 3 preflights + clean tuning
    FreezeGate --> FinalEvaluation: Human signs DECISIONS.md + freeze_manifest + clean git commit + explicit batch command
    FinalEvaluation --> Handoff: analyze_results.py + V7.4 verified
```

### 5.2. Luật chuyển pha bắt buộc
1. **Planning → Implementation:** Phê duyệt `docs/IMPLEMENTATION_PLAN.md` và phạm vi M0 (cài `.venv` Python 3.12 + `git init`).
2. **Implementation → Freeze:** Hoàn thành M0–M6, kiểm chứng `V0.3`, `V1.1–V1.5`, `V2.1–V2.6`, `V3.1–V3.4`, `V4.1–V4.3`, `V5.1–V5.5`, `V6.1–V6.5`; chốt toàn bộ P8 open decisions vào `DECISIONS.md`; tạo `freeze_manifest.json` trỏ tới commit sạch.
3. **Freeze → Final Evaluation:** Chỉ bắt đầu khi Technical Lead xác nhận freeze và chỉ định rõ batch (`dataset`, `seed`, `tier`, `device`). Nếu phát hiện bug ảnh hưởng validity sau freeze: ghi incident vào `DECISIONS.md`, đánh dấu run cũ `invalid` (không xóa), xin duyệt phạm vi rerun.

### 5.3. Quy tắc kiểm chứng
- Mọi test tự động (`V0–V6`) chạy trên **synthetic fixtures nhỏ, deterministic** trong `tests/conftest.py` để nhanh (< 30s) và tuyệt đối không chạm test set thật.
- Anti-leakage (`V1.4`, `V2.4`, `V2.5`, `V3.2`) phải được chứng minh bằng **automated spy/crafted-data tests**, không chỉ bằng code review hay comment.
- Mỗi kết thúc milestone đều xuất bảng Verification Report theo mẫu `VERIFICATION_CHECKLIST.md` (ghi rõ `PASS` / `FAIL` / `NOT RUN` / `BLOCKED` kèm lệnh thật và đường dẫn artifact).

---

## 6. Risks, Fallbacks & Tier Strategy

| Rủi ro | Mức độ | Biện pháp phòng ngừa / Fallback |
|---|---|---|
| Python 3.14 mặc định thiếu ML stack & không tương thích Kaggle | Cao | Cô lập bằng `.venv` từ Python `3.12.9` có sẵn; pin `requirements.txt` tương thích local/Kaggle. |
| Dataset OpenML lỗi tải / schema lệch / multiclass / duplicate xuyên split | Cao | Preflight thật trước khi freeze; fallback `eye_movements` (44130) hoặc `house_16H` (44123) cần duyệt trước test; xử lý duplicate theo policy đã duyệt. |
| Runtime vượt ngân sách (đặc biệt RF 300 trees + 3 seeds × 3 datasets) | Trung bình | Đo thật trong M4 pilot trên `pol`; giới hạn `n_jobs`/`torch.set_num_threads`; thử benchmark Local GPU (RTX 3050 4 GB) hoặc Kaggle nếu MLP là bottleneck; giảm tuning (từ 5 → 3 ứng viên) trước khi giảm seeds; cắt xuống **Tier 2** (`pol` + 1 dataset high-dim chốt trước test) thay vì chạy dở dang Tier 3. |
| MLP không hội tụ hoặc overfit sớm | Trung bình | Kiểm tra `float32`, `QuantileTransformer(normal)`, `BCEWithLogitsLoss` trên raw logits, LR/batch/patience trong M4 pilot (validation-only). |
| Rò rỉ test set hoặc lẫn pilot/tuning vào final | Cao | Tách `TrainingBundle` / `HoldoutBundle`; bắt buộc `--final` + `freeze_manifest.json`; tách thư mục `results/pilot`, `results/tuning`, `results/raw`. |
| Mất tiến độ / ghi đè raw khi resume hoặc chuyển giữa Local ↔ Kaggle | Trung bình | Two-tier run key, atomic `tmp + fsync + replace`, file có `<exec8>__a<NN>`, analyzer phát hiện cross-environment duplicates và tách nhóm runtime. |
| Kết quả thực nghiệm không ủng hộ H1–H4 (RF không cải thiện hoặc kém Random) | Thấp (về kỹ thuật) | Báo cáo trung thực, phân tích MDI bias / retention-rejection / failure cases; **tuyệt đối không** đổi dataset, `k` hay hyperparameters theo test score. |

**Bất biến không được cắt trong mọi tình huống fallback:** Random-Selection control (M4), chống leakage (train-only fit, validation-only pilot/tuning), paired per-seed protocol, nested noise, và raw provenance logging.

---

## 7. Open Decisions & Approval Status (P8 & Technical Setup)

Trạng thái cập nhật theo review ngày **26/11/2026** (ghi chi tiết tại `DECISIONS.md`):

| # | Hạng mục (Tham chiếu) | Trạng thái | Quyết định / Đề xuất | Tác động nếu thay đổi |
|---|---|---|---|---|
| **D1** | Python env & Git (`V0.3`, `I4`) | **APPROVED** | Tạo `.venv` từ **Python 3.12.9**, cài CPU PyTorch cho pilot; chạy `git init` (không đổi global env, không tạo remote/push) | Ảnh hưởng khả năng cài đặt, tốc độ pilot và `git_commit` provenance |
| **D2** | Thư viện tải OpenML (`P2`) | **APPROVED** | Dùng `sklearn.datasets.fetch_openml(data_id=..., as_frame=True, parser="auto")`; hash dữ liệu tải làm `snapshot_sha256` | Đổi danh sách dependencies & mức chi tiết metadata preflight |
| **D3** | CLI `--final` guard (`C1`, `I3`, `V5.2`, **A1**) | **APPROVED (với A1)** | Bắt buộc `--final` + `--freeze-manifest` (fail closed); commit code/config/decisions trước, sinh manifest gitignored sau commit | Ngăn rò rỉ test và tránh circular Git hash |
| **D4** | Raw file naming & sidecar (`C2`, `I4`, **A6**) | **APPROVED (tối giản trước pilot)** | Giữ 36 cột CSV + JSON sidecar; triển khai tối thiểu ở M4, full `execution_key`/`attempt_id` ở M5 | Bảo toàn provenance khi retry/chạy nhiều môi trường |
| **D5** | Split 70/15/15 & Rounding (`P2`, `P8`) | **APPROVED** | Hai bước `train_test_split(..., test_size=0.30, stratify=y, random_state=42)` rồi chia đôi `temp` (`test_size=0.50`, `random_state=42`); subsample train lấy `train_size=10000` (`random_state=43`) khi `n_train > 10000` | Thay đổi ±1 mẫu ranh giới và split ID |
| **D6** | Duplicate / Missing / Constant Policy (`P2`, `P8`, **A5**) | **APPROVED (`pol`, `MiniBooNE`, `jannis`)** | `pol`: `deduplicate_exact_before_split` (`10082→10052`); `MiniBooNE`: `drop_all_sentinel_rows_before_split` (`-999.0`, label-independent, `72998→72825`); `jannis`: `none` (`57580` sạch) | Đã giải quyết cho cả 3 dataset trước freeze |
| **D7** | Preprocessing QT Config (`P2`, `P8`) | **APPROVED** | `QuantileTransformer(output_distribution="normal", n_quantiles=min(1000, n_train), subsample=100000, random_state=44)` chỉ fit train | Thay đổi nhẹ phân phối transformed space |
| **D8** | Seed Derivation & Repeat List (`P3`, `P8`, **A3**) | **APPROVED (với A3)** | `repeat_seeds=[42, 21, 84]`; SHA-256; model seed derive theo `(dataset, repeat_seed, model_family)` (không gồm `experiment`/`condition`); M2/M3/M4 dùng chung `model_mlp` seed | Thay đổi noise/model realizations |
| **D9** | RF Selector Config & Threads (`P4`, `P8`) | **APPROVED (pilot only)** | `n_estimators=300`, `criterion="gini"`, `max_features="sqrt"`, `min_samples_leaf=1`, `n_jobs=4` cho pilot; chưa freeze cho final | Ảnh hưởng chất lượng ranking và selector runtime |
| **D10** | MLP Candidate Grid & Training (`P4`, `P8`) | **APPROVED (tuning grid only)** | `threshold=0.5`, `max_epochs=100`, `patience=15`, `batch_size=256`, `weight_decay=0.0`; 5 candidates với `candidate_id` (`mlp_c1`..`mlp_c5`) cho validation-only tuning; chưa freeze cấu hình thắng | Ảnh hưởng hội tụ, Accuracy và runtime MLP |
| **D11** | XGBoost Candidate Grid (`P4`, `P8`) | **APPROVED (tuning grid only)** | `eval_metric="logloss"`, `tree_method="hist"`, `n_jobs=4`; 5 candidates với `candidate_id` (`xgb_c1`..`xgb_c5`) cho validation-only tuning; chưa freeze cấu hình thắng | Ảnh hưởng M1 benchmark và tuning time |
| **D12** | Tuning Seed & Tie-Break (`P6`, `P8`, **A2**) | **APPROVED (với A2)** | `tuning_seed=42`; tie-break: `val_accuracy` ↓ → `val_macro_f1` ↓ → `val_loss` ↑ → `candidate_index` ↑; identity tách riêng theo `candidate_id` + `effective_model_config_hash` | Xác định hyperparameter bị khóa khi có tie |
| **D13** | Metric Edge Cases (`P7`, `P8`) | **APPROVED (conditional on binary schema)** | `labels=[0, 1]`, `Macro-F1 zero_division=0.0`, `ROC-AUC` từ `predict_proba[:, 1]`; xác nhận binary schema qua preflight | Đảm bảo nhất quán khi lớp mất cân bằng |
| **D14** | Compute Environment & Tier Target (`P5`, `P8`, **A4**) | **APPROVED (26/11/2026)** | Local CPU (Python `3.12.9`, CPU PyTorch, `cpu_threads=4`, RF `300 trees, n_jobs=4`) và **Tier 3** mục tiêu (`pol`, `MiniBooNE`, `jannis`; seeds `[42, 21, 84]`). Chưa gồm final authorization | Quyết định phạm vi chạy M5–M6; không cài CUDA |

---

## 8. Traceability Matrix (Protocol ↔ Spec ↔ Checklist ↔ Milestones)

| Protocol (`EXPERIMENT_PROTOCOL.md`) | Spec (`IMPLEMENTATION_SPEC.md`) | Checklist (`VERIFICATION_CHECKLIST.md`) | Milestone(s) |
|---|---|---|---|
| **P1** Scope, mục tiêu, model IDs (`xgboost`, `mlp`, `rf_filter`, `random_selection`) | **I1, I3** Kiến trúc tối giản, config schema | **V0.1, V0.2, V0.3** | Planning, M0 |
| **P2** Datasets, preflight, 70/15/15 split, train cap 10k, train-only QT | **I2, I3** `data.py`, `preprocessing.py`, `TrainingBundle`/`HoldoutBundle` | **V1.1, V1.2, V1.3, V1.4, V1.5** | M1 (`pol`), M5 (`MiniBooNE`, `jannis`) |
| **P3** Deterministic RNG streams & Nested Gaussian noise (`N0/N25/N50/N100`) | **I2, I4** `noise.py`, `seed_stream_manifest`, `noise_fingerprint` | **V2.1, V2.2, V2.3** | M0 (seed helper), M2 |
| **P4** XGBoost, unified PyTorch MLP, RF MDI top-k, Random matched-k | **I2** `feature_selection.py`, `models.py` | **V2.4, V2.5, V3.1, V3.2, V3.3, V3.4** | M2, M3, M5 (tuning) |
| **P5** Ma trận E1/E2, unique fits (16/dataset/repeat), aliases, Tier 1–3, pilot 6+1 | **I3, I4, I5** Enumerator, alias expansion, pilot isolation | **V2.5, V4.1, V4.2, V4.3, V5.1, V6.2** | M4 (pilot), M5 (matrix), M6 (alias) |
| **P6** Pilot → Clean Tuning → Freeze → Authorized Final, incident/provenance | **I3, I4** `--pilot`/`--tune`/`--final`, freeze manifest, atomic resume | **V3.2, V3.3, V5.2, V5.3, V5.4, V5.5, V7.3** | M4, M5, Freeze Gate, Final Batches |
| **P7** Metrics, paired drops/deltas, retention/rejection, mean ± SD, runtime policy | **I2, I5** `metrics.py`, `analyze_results.py`, Figures 1–3 | **V2.6, V6.1, V6.2, V6.3, V6.4, V6.5** | M2, M6 |
| **P8** Open decisions cần xác nhận trước freeze | **I1, I3, I5, I6** `DECISIONS.md`, `README.md`, `kaggle_runner.ipynb` | **V0.1, V0.2, V7.1, V7.2, V7.3, V7.4** | Planning, M0, M5, M7, Freeze Gate |

---

## 9. Trạng thái hiện tại & Bước tiếp theo đề xuất

- **Trạng thái hiện tại:** Hoàn tất phase `ANALYSIS & PLANNING ONLY`. Chỉ tạo duy nhất `docs/IMPLEMENTATION_PLAN.md`; toàn bộ tài liệu nguồn giữ nguyên, chưa viết code, chưa cài dependency, chưa tải dữ liệu và chưa chạy thực nghiệm.
- **Đề xuất bước tiếp theo sau khi Technical Lead review:**
  1. Xác nhận các quyết định mở cần thiết cho Ngày 1 (`D1` Python 3.12.9 `.venv` + `git init`, `D2` OpenML loader, `D3` `--final` guard, `D4` CSV + sidecar naming, `D5` split rounding).
  2. Phê duyệt triển khai **Milestone M0** (hoặc gom phê duyệt **M0 → M1** để nhanh chóng có `preflight_pol.json` ngay trong Ngày 1).
  3. Sau khi hoàn tất từng milestone, agent sẽ dừng báo cáo đúng 6 mục theo `AGENTS.md §4` và chờ phê duyệt bước kế tiếp.
