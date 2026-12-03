# X6 Final Acceptance & Release Preparation Report

**Đề tài chính thức:** *Improving Neural Network Robustness to Irrelevant Features in Tabular Data through Feature Selection*  
**Milestone:** `X6 — Core Regression Hardening, Final Acceptance & Release Preparation`  
**Ngày lập báo cáo:** `2026-12-03`  
**Branch hiện tại:** `research/extended-study`  
**Trạng thái cuối cùng:** **`READY_FOR_TECHNICAL_LEAD_MERGE_REVIEW`** *(Chưa tự merge, chưa tạo PR, chưa gắn tag `v2.0.0`, chưa publish GitHub Release)*

---

## A. Executive Summary (Tóm tắt Điều hành)

### 1. Trạng thái trước X6
- `main` và tag `v1.0.0-core` (`4d9a6aa3615401ea15d09758765ac0fe4b3b6476`) trỏ cố định tới frozen Core commit `13870772a8331aa8de53a7eae66f5e69f9083d40` (`configs/experiment.yaml`, `cfg_9a46b8673984`).
- `research/extended-study` ở commit `0bbac1d32cdd240d51837dde27447ca4d876aa06` (`15` commits phía trước `main`, `0` commits phía sau), hoàn tất toàn bộ phạm vi thực nghiệm và tổng hợp `X5 Rev1` (`CS114_ML_Extension_Integrated_Handoff_X5_Rev1.zip`, `348` unique final predictor fits, `72` unique RF selector fits, `50` clean validation-only tuning fits).
- Technical Lead đã nghiệm thu nội dung nghiên cứu `X5 Rev1` (định vị đóng góp so với Grinsztajn et al., NeurIPS 2022) và mở milestone bảo trì phần mềm **X6** để xử lý hai findings từ báo cáo review Core ngày `01/12/2026` (`CORE_CODE_REVIEW.md`) trên commit `1387077`.

### 2. Phạm vi đã thực hiện trong X6
1. **X6.0 Preservation Gate:** Kiểm chứng live Git state, `7/7` SHA-256 inventories (bao gồm external backups) và `6/6` archive ZIP SHA-256 trước khi chỉnh sửa mã nguồn.
2. **X6.1 Independent Historical Impact Assessment:** Kiểm tra độc lập trên cả local historical artifacts và archived Core ZIP (`CS114_ML_Experiment_Handoff_Tier3_cfg_9a46b8673984.zip`), đồng thời kiểm tra ảnh hưởng lan truyền sang Block A, Block E3, Block E4 và X5 Integrated.
3. **X6.2 Remediation F1 (HIGH):** Bổ sung canonical split manifest validator `validate_split_manifest()` trong `src/data.py` và tích hợp đồng nhất vào `src/config.py`, `src/runner.py` (loại bỏ TOCTOU disk re-read và double fetch), `src/ext_config.py`, cùng fix tương thích tại `src/ext_e3.py`.
4. **X6.3 Remediation F2 (MEDIUM):** Siết completeness gate `FULL_MATRIX_PASS` và CLI exit code (`1` khi thiếu/xung đột) trong `analyze_results.py`, loại bỏ hoàn toàn biểu thức zero-imputation (`or 0.0`) khỏi `analyze_results.py`, `analyze_extension.py`, `src/ext_analysis.py` và `src/ext_e4.py`, đồng thời giữ nguyên `--pilot-summary` và bổ sung `--allow-incomplete` cho diagnostic partial workflows.
5. **X6.4 Regression Tests:** Bổ sung `tests/test_core_x6_regressions.py` (bao phủ tối thiểu 14 F1 scenarios và 10 F2 requirements) và cập nhật đúng 1 legacy stub fixture trong `tests/test_matrix_freeze_resume.py:162-165`.
6. **X6.5 Full Verification:** Chạy full `pytest -q` (**84 passed**), `4/4` dry-runs, offline isolated Core & Integrated analysis (đối chiếu **0.0** `max_abs_diff` trên toàn bộ `6` Core CSVs và `21` Integrated CSVs), kiểm tra `6/6` ZIPs và tái kiểm `7/7` SHA-256 inventories (`PASS`).
7. **X6.6–X6.7 Documentation & Release Prep:** Cập nhật `docs/EXTENSION_DECISIONS.md` (giữ `DECISIONS.md` bất biến), `README.md`, tạo `CHANGELOG.md` (`[Unreleased] — v2.0.0 Release Candidate`) và lập báo cáo này.

### 3. Kết luận Historical Impact (F1 & F2)
- **Không phát hiện điều kiện kích hoạt F1 hoặc F2 trong toàn bộ historical artifacts Core lẫn Extended Study.** Cả 3 Core split manifests (`pol`, `MiniBooNE`, `jannis`) và 2 Block A split manifests khớp byte-for-byte với ZIP lưu trữ, `split_id` tái tính khớp 100%, `0` overlap, `100%` partition coverage; `144/144` Core unique runs và `60/60` E1/E2 summary cells đều đủ `n_valid = n_expected = 3` với `0` unresolved conflicts.
- Theo chỉ dẫn khoa học, X6 **không** retrain, **không** retune, **không** tạo test predictions mới và **không** thay đổi bất kỳ kết quả hay provenance lịch sử nào.

### 4. Khuyến nghị Release Readiness
- Toàn bộ acceptance gates nội bộ đều **PASS**.
- Trạng thái: **`READY_FOR_TECHNICAL_LEAD_MERGE_REVIEW`**, sẵn sàng cho Technical Lead review, cấp quyền mở PR `research/extended-study` → `main` (`merge commit`), thực hiện post-merge verification và phê duyệt gắn tag `v2.0.0` / GitHub Release.

---

## B. Remediation Details (Chi tiết Khắc phục Findings)

### 1. Finding F1 — Core Runner May Accept a Corrupted Data Split (`Severity: HIGH`)

- **Root Cause:**
  - Khi tạo split ở giai đoạn preflight (`src/data.py:create_fixed_splits`), hệ thống kiểm tra tính disjoint/partition và hash `split_core` để sinh `split_id`.
  - Tuy nhiên, khi kiểm chứng lại tại `src/config.py:validate_freeze_manifest()` và nạp dữ liệu ở `src/runner.py:_load_final_dataset_context()` / `src/data.py:build_training_bundle()` / `build_holdout_bundle()`, code cũ chỉ đối chiếu `processed_snapshot_sha256` và chuỗi `split_id` khai báo trong JSON mà không tính lại canonical `split_id` từ index arrays và không kiểm tra bất biến cấu trúc khi đọc lại; ngoài ra `src/runner.py` đọc lại `split_<ds>.json` nhiều lần từ đĩa và gọi `fetch_openml_dataset` hai lần (tiềm ẩn TOCTOU), và `src/ext_e3.py:2828` truyền một dict rút gọn 3 khóa vào `build_holdout_bundle()`.
- **Reproduction Evidence:**
  - Kịch bản tái hiện tổng hợp (synthetic 80 dòng): lấy split hợp lệ không overlap, sửa `test_indices` để chèn 1 mẫu từ tập train nhưng giữ nguyên chuỗi `split_id`. Code trước X6 chấp nhận trong `validate_freeze_manifest()` và dựng `HoldoutBundle` bị rò rỉ dữ liệu train vào test.
  - Regression test tái hiện & chứng minh chặn: `tests/test_core_x6_regressions.py::test_f1_tampered_test_indices_with_kept_split_id_rejected` và `test_f1_run_final_blocks_invalid_split_before_any_training_or_evaluation`.
- **Files Changed (Commit `bc356b7f29e33b1954e768988ea7dbe0e7883a96`):**
  - `src/data.py`: Thêm shared helper `validate_split_manifest(...)`; tích hợp vào `build_training_bundle()`, `build_holdout_bundle()`, và `load_training_bundle_for_dataset()`.
  - `src/config.py`: Gọi `validate_split_manifest(..., require_snapshot_metadata=True)` trong `generate_freeze_manifest()` và `validate_freeze_manifest(..., out_verified_splits=...)`.
  - `src/runner.py`: Truyền exact verified in-memory `split_manifest` từ `validate_freeze_manifest()` vào `_load_final_dataset_context()`, nạp OpenML 1 lần duy nhất, đối chiếu live `processed_snapshot_sha256` + `expected_original_row_ids` và dựng cả `TrainingBundle` lẫn `HoldoutBundle` từ đúng snapshot đã xác minh.
  - `src/ext_config.py`: Ủy quyền `verify_split_manifest_integrity()` cho `src.data.validate_split_manifest()`, bảo toàn nguyên vẹn `split_content_sha256` cho Block A/E3/E4.
  - `src/ext_e3.py` *(compatibility fix tối thiểu)*: Tại `run_block_e3_final()` (lines `2806–2845`), nạp và xác minh đầy đủ `split_<ds>.json` của Core, đối chiếu `test_indices`/`test_original_row_ids` khớp `sub_m["fixed_holdouts"]`, và truyền full Core split manifest vào `build_holdout_bundle()` thay vì dict 3 khóa.
- **Implementation Approach:**
  1. Một shared canonical validator `validate_split_manifest()` giữ nguyên công thức hash `split_core` (14 keys) và serialization JSON chuẩn của Core.
  2. Kiểm tra nghiêm ngặt kiểu dữ liệu (`isinstance(x, int) and not isinstance(x, bool)`), tính hữu hạn và tổng `= 1.0` của `train_frac + val_frac + test_frac`, `train_cap > 0`, mảng index tăng chặt không trùng trong `[0, n_total)`, cặp disjoint `train_full`/`val`/`test`, exact partition coverage, `train_used ⊆ train_full`, `train_discarded == train_full \ train_used`, khớp `counts` và `n_rows_processed`, khớp ánh xạ `original_row_ids`.
  3. Chế độ **offline/historical** (`expected_n_rows=None, expected_original_row_ids=None`) không yêu cầu tải OpenML dataset; chế độ **live** xác minh khớp độ dài và `original_row_ids` thực tế trước mọi bước fit/eval.
- **Regression Tests & Legacy Fixture Adjustment:**
  - `tests/test_core_x6_regressions.py`: 14 test cases kiểm chứng đầy đủ valid offline/live split, tampered indices + kept `split_id`, train/test overlap (cả khi recompute `split_id`), train/val overlap, val/test overlap, duplicate indices, out-of-bounds/negative/bool indices, missing/malformed arrays (kể cả stub JSON không có index arrays), `train_used` non-subset, `train_discarded` non-complement, `counts` mismatch, live `original_row_ids` mismatch (trong khi offline vẫn pass), valid recomputed `split_id` sai lệch freeze manifest, và spy test xác nhận `run_final()` fail-closed với `0` lời gọi `train_xgboost`/`train_mlp`/`select_rf_features`/`evaluate_model`.
  - **Cập nhật tối thiểu legacy test fixture (`tests/test_matrix_freeze_resume.py:162-165`):** `test_v52_v55_a1_a4_freeze_manifest_fail_closed_and_clean_tree` trước đây tạo stub `split_pol.json` chỉ có 2 khóa (`processed_snapshot_sha256`, `split_id`) để kiểm tra A1/A4 (dirty Git tree, env mismatch, `--generate-freeze-manifest` khi `frozen=False`). Dưới bản vá F1, stub thiếu index arrays bắt buộc phải bị từ chối; do đó fixture này được thay bằng `create_fixed_splits()` hợp lệ để bảo toàn bài test A1/A4 gốc, còn hành vi từ chối stub thiếu index arrays được kiểm chứng trực tiếp bởi `tests/test_core_x6_regressions.py::test_f1_missing_or_malformed_index_arrays_rejected`.
- **Remaining Limitations (F1):**
  - Xác minh lịch sử dựa trên file split manifests và archive ZIP chỉ chứng minh tính nhất quán nội tại của split đã lưu (không thể tự tái dựng bằng chứng runtime memory lúc quá khứ chạy xong nếu không chạy lại).
  - Kiểm tra NTFS junction ở Extended layer vẫn dựa trên mocked `_has_reparse_or_link` như đã ghi nhận tại `X1`/`X2b.1`.

---

### 2. Finding F2 — Core Analyzer May Conceal Incomplete Experimental Coverage (`Severity: MEDIUM`)

- **Root Cause:**
  - Trong `analyze_results.py`, `_plot_figure1_e1`, `_plot_figure2_e2` và `_plot_figure3_diagnostics` dùng biểu thức `... or 0.0` cho mean và sample SD (`ddof=1`), biến `None` (`NA` khi `n_valid=0` hoặc `n_valid=1`) thành `0.0` trên đồ thị; dòng `E2/N0` khi `n_valid=0` cũng gán `abs_drop_pp_mean = 0.0` thay vì `None`.
  - Hàm `analyze_results.py:main()` luôn trả về `return 0` dù `missing_and_conflicts_report.csv` ghi nhận thiếu runs, thiếu alias sources hoặc duplicate conflicts.
  - Rà soát toàn repo phát hiện mẫu `or 0.0` tương tự trong plotting helpers của `analyze_extension.py`, `src/ext_analysis.py` và `src/ext_e4.py`.
- **Reproduction Evidence:**
  - Khi bỏ một số runs trong ma trận tổng hợp (`n_valid=0` hoặc `n_valid=1`), CSV ghi `NA` nhưng biểu đồ Figure 1 vẽ cột cao `0.0` hoặc error bar `±0.0`, đồng thời CLI vẫn exit `0`.
- **Files Changed (Commit `df038b6a44057f942db36bbde8dad7e98ceb2418`):**
  - `analyze_results.py`:
    - Sửa `E2/N0` drop fields thành `0.0 if acc_agg["n"] >= 1 else None` (giữ `NA` khi `n_valid=0`).
    - Định nghĩa `NON_BLOCKING_ISSUE_TYPES = frozenset({"non_final_excluded", "failed_or_incomplete_excluded"})`; tính `is_complete`, `audit_status` (`FULL_MATRIX_PASS` vs `INCOMPLETE_OR_CONFLICTED_MATRIX`), `n_expected_unique`, `n_expected_aliases`, `n_expected_logical`, `n_blocking_issues`.
    - Bỏ toàn bộ `or 0.0` trong `_plot_figure1_e1`, `_plot_figure2_e2`, `_plot_figure3_diagnostics`: không vẽ bar/point cho `mean is None`, chú thích `"NA\n(0/N)"`; không vẽ error bar khi `sd is None` và chú thích `"n/N\nSD=NA"`; vẽ bar/errorbar bình thường cho giá trị thật `0.0` Accuracy và `0.0` SD; gắn nhãn `"INCOMPLETE MATRIX — DIAGNOSTIC ONLY"` lên tiêu đề khi `not is_complete`.
    - Vẫn lưu đầy đủ 6 file CSV và 3 file PNG chẩn đoán ngay cả khi fail gate; `main()` trả exit code `1` nếu `not is_complete` (trừ khi truyền rõ `--allow-incomplete`); `--pilot-summary` vẫn trả `0`.
  - `analyze_extension.py`, `src/ext_analysis.py`, `src/ext_e4.py`: Loại bỏ toàn bộ `or 0.0` trong các plotting helpers (dùng kiểm tra `is not None`), giữ nguyên hoàn toàn render khi ma trận đầy đủ.
- **Regression Tests:**
  - `tests/test_core_x6_regressions.py`: 5 test functions kiểm chứng đủ 10 yêu cầu F2 — kiểm tra trực tiếp `summary_e1.csv`, `summary_e2.csv`, `missing_and_conflicts_report.csv`, matplotlib `ax.patches` (không vẽ bar cho `n_valid=0`, vẽ bar `0.0` cho genuine `0.0`), `ErrorbarContainer` (chỉ vẽ cho genuine `SD=0.0`, bỏ qua khi `n_valid=1`), text annotations (`NA`, `SD=NA`, `INCOMPLETE MATRIX — DIAGNOSTIC ONLY`), phát hiện `missing_unique_cell` & `missing_alias_source`, `same_environment_duplicate` fail gate, exit code `1` vs `0`, `--allow-incomplete` và `--pilot-summary`.
- **Remaining Limitations (F2):**
  - Ba cảnh báo `UserWarning: Tight layout not applied...` của Matplotlib vẫn xuất hiện ở một số figure tổng hợp 1-dataset trong unit tests (không ảnh hưởng dữ liệu số hoặc exit code).
  - Extension analyzers (`analyze_extension.py`, `src/ext_e4.py`, `src/ext_e3.py`) có sẵn logic audit status riêng; X6 chỉ dọn `or 0.0` trong plotting helpers của Extension để tránh làm thay đổi hành vi đã nghiệm thu của X2b/X3/X4/X5.

---

## C. Verification Matrix (Ma trận Kiểm chứng)

| Req ID | Hạng mục kiểm chứng | Status | Actual Command | Exit Code | Evidence Path / Kết quả |
|---|---|---|---|---:|---|
| **X6.0-GIT** | Pre-edit Git state (`branch`, `HEAD`, `main`, `v1.0.0-core`) | `PASS` | `git status --short; git rev-parse HEAD; git rev-parse main; git rev-parse 'v1.0.0-core^{commit}'` | `0` | Pre-X6 `HEAD=0bbac1d3...`, `main=13870772...`, `v1.0.0-core=4d9a6aa3...` → `13870772...`, clean tree |
| **X6.0-INV** | Pre-edit `7/7` SHA-256 inventories & `6/6` ZIPs | `PASS` | `verify_core_artifact_inventory` (`v1.0`/`v1.1`), `verify_block_{a,e4,e3}_artifact_inventory`, `verify_integrated_artifact_inventory` (`X5`/`Rev1`) *(BypassSandbox cho sibling backup)* | `0` | `454, 468, 338, 142, 195, 37, 38` files `PASS`; `external_backup_ok=true`; `6/6` ZIPs khớp hash |
| **X6.1-F1** | Historical F1 split integrity (local & Core ZIP + Block A + E3 subsets) | `PASS` | Python audit đối chiếu `split_*.json` local vs ZIP + `subsets_{MiniBooNE,jannis}.json` | `0` | `pol` (`split_2bee03994f2d`, 10,052), `MiniBooNE` (`split_4b3419ea9aea`, 72,825), `jannis` (`split_1ac1dba4e0fa`, 57,580), Block A (`7,608` & `13,487`), E3 (`5k⊂10k⊂full`), `0` overlaps |
| **X6.1-F2** | Historical F2 coverage & summaries (Core + Extension) | `PASS` | Python audit `results/raw`, `results/summary/*` vs Core ZIP & Extension audit summaries | `0` | `144/144` raw valid, `12/12` `summary_e1`, `48/48` `summary_e2`, `180` logical, `0` issues; A/E4/E3/X5 Rev1 đều `FULL_*_PASS` |
| **X6.4-TEST** | Full regression suite (Core + Extended + X6 F1/F2) | `PASS` | `.\.venv\Scripts\python.exe -m pytest -q` *(chạy với BypassSandbox để kiểm tra external backup)* | `0` | **84 passed, 0 failed, 0 skipped**, `3` Matplotlib `tight_layout` warnings, `157.42s` (`84d6268`, sau đó thêm `0673627` cô lập `tests/test_extension_a_x2b1.py`); tái chạy kiểm xác trên clean tree hậu-commit cuối |
| **X6.5-DRY-CORE** | Core Tier 3 dry-run invariant | `PASS` | `.\.venv\Scripts\python.exe run_experiment.py --config configs/experiment.yaml --tier tier3 --dry-run` | `0` | `144` unique predictors, `36` RF fits, `36` aliases, `180` logical rows |
| **X6.5-DRY-A** | Block A dry-run invariant | `PASS` | `.\.venv\Scripts\python.exe run_extension.py --config configs/extension_a.yaml --block a --dry-run` | `0` | `96` unique predictors, `24` RF fits, `24` aliases, `120` logical rows |
| **X6.5-DRY-E3** | Block E3 dry-run invariant | `PASS` | `.\.venv\Scripts\python.exe run_extension.py --config configs/extension_e3.yaml --block e3 --dry-run` | `0` | `72` new predictors, `12` new RF fits, `24` new aliases, `48` Core refs (`36+12`), `144` logical rows |
| **X6.5-DRY-E4** | Block E4 dry-run invariant | `PASS` | `.\.venv\Scripts\python.exe run_extension.py --config configs/extension_e4.yaml --block e4 --dry-run` | `0` | `36` new predictors, `0` new RF fits, `18` Core 50% refs, `54` logical budget + `9` Core full-MLP refs |
| **X6.5-CORE-ANA** | Isolated offline Core analysis & numerical equivalence | `PASS` | `.\.venv\Scripts\python.exe analyze_results.py --freeze-manifest results/manifests/freeze_manifest.json --raw-dir results/raw --out-dir results/x6_verify_core` | `0` | `FULL_MATRIX_PASS`, `is_complete=true`, `144/144`, `180/180`, `0` issues; `6/6` CSVs khớp `results/summary/` (`max_abs_diff=0.0`) |
| **X6.5-INT-ANA** | Isolated offline Integrated analysis, `X5-C1/C2` & CSV equivalence | `PASS` | `.\.venv\Scripts\python.exe analyze_extension.py --block integrated --out-dir results/extended/integrated_x6_verify` | `0` | `FULL_INTEGRATED_PASS`, `X5-C1=PASS`, `X5-C2=PASS`, `training_invoked=false`, `new_test_predictions_invoked=false`; `21/21` CSVs khớp `results/extended/integrated_rev1/tables/` (`max_abs_diff=0.0`) |
| **X6.5-ZIP** | Inspect 6 approved ZIPs (dependencies, hashes, secret/path scan) | `PASS` | Python script `verify_x6_5.py` kiểm tra entries, `sha256` & regex secrets/paths | `0` | `6/6` ZIPs khớp SHA-256; `X5_Rev1.zip` sạch (`0` secret/local-path hits); xác nhận phụ thuộc 4 block ZIPs cho raw artifacts |
| **X6.5-INV** | Post-remediation `7/7` SHA-256 inventories | `PASS` | Python script `verify_x6_5.py` gọi 7 inventory verifiers | `0` | `7/7 PASS`, `modified=[]`, `missing=[]`, `external_backup_ok=true`; Core cfg/DECISIONS khớp `13870772` & ext cfgs khớp frozen commits (`b8acb26e`/`ef9aa47b`/`ba30588c`) |
| **X6.8-RESTORE** | Six-Archive Release Restoration Smoke Test (isolated clean clone `core.autocrlf=true`) | `PASS` | `git clone -c core.autocrlf=true ...` + safe `results/` extract từ 6 ZIP + `analyze_results.py` + `analyze_extension.py --block integrated` | `0` | `.gitattributes` giữ LF cho `/configs/*.yaml` & `/DECISIONS.md` dưới `core.autocrlf=true` (Git blobs bất biến); `6/6` ZIP SHA-256 match (`CS114_ML_Core_Pilot_Supplement_v1.1.zip` = `4d65b305...`); Core `FULL_MATRIX_PASS` (`6/6` CSVs `0.0` diff); Integrated `FULL_INTEGRATED_PASS` (`X5-C1=PASS`, `X5-C2=PASS`, `21/21` CSVs `0.0` diff, `core_pilot = 6 fits, 41.89842s`) |

---

## D. Historical Result Integrity (Tính Toàn vẹn Kết quả Lịch sử)

1. **Core Split Integrity:**
   - `pol`: `split_2bee03994f2d`, `10,052` rows (`7,036` train_used / `1,508` val / `1,508` test), `0` overlaps, khớp byte-for-byte với `CS114_ML_Experiment_Handoff_Tier3_cfg_9a46b8673984.zip`.
   - `MiniBooNE`: `split_4b3419ea9aea`, `72,825` rows (`10,000` train_used / `40,977` discarded / `10,924` val / `10,924` test), `0` overlaps, khớp ZIP.
   - `jannis`: `split_1ac1dba4e0fa`, `57,580` rows (`10,000` train_used / `30,306` discarded / `8,637` val / `8,637` test), `0` overlaps, khớp ZIP.
2. **Core Coverage & Summaries:**
   - `results/raw`: `144/144` valid `success` records khớp `cfg_9a46b8673984` và frozen `split_id`s, mọi metric hữu hạn.
   - `summary_e1.csv`: `12/12` cells đạt `n_valid = n_expected = 3`; `summary_e2.csv`: `48/48` cells đạt `n_valid = n_expected = 3`; `logical_results.csv`: `180` rows (`144` unique + `36` aliases); `paired_comparisons.csv`: `15/15` cells đạt `n_matched = 3`; `missing_and_conflicts_report.csv`: `0` issues.
3. **Extension Coverage:**
   - Block A (`eye_movements` `split_83a80dd0a942` 7,608 rows; `house_16H` `split_860c1aef1c54` 13,487 rows): `96/96` unique, `24` RF fits, `120` logical rows, `FULL_MATRIX_PASS`, `0` issues.
   - Block E4 (`extcfg_e4_997e70624a3a`): `36/36` new predictors, `0` new RF fits, `18` Core 50% anchors, `54` budget + `9` Core full-MLP refs, `FULL_MATRIX_PASS`, `0` issues.
   - Block E3 (`extcfg_e3_6188a6387f22`, `subsets_{MiniBooNE,jannis}.json` nested `5k ⊂ 10k ⊂ 50,977` và `5k ⊂ 10k ⊂ 40,306`): `72/72` new predictors, `12` new RF fits, `24` new aliases, `36` Core unique + `12` Core aliases = `144` logical rows, `FULL_MATRIX_PASS`, `0` issues.
4. **Frozen Configs & Per-Block Checkpoint Integrity:**
   - Đối chiếu `git diff` từng file cấu hình với đúng frozen commit của block tương ứng cho **`0` bytes sai lệch (`len=0`)**:
     - Core: `configs/experiment.yaml` (`cfg_9a46b8673984`) và `DECISIONS.md` đối chiếu trực tiếp với Core checkpoint `13870772a8331aa8de53a7eae66f5e69f9083d40` (`v1.0.0-core`).
     - Block A: `configs/extension_a.yaml` (`extcfg_a_98b1bcf43bca`) đối chiếu với frozen commit `b8acb26ec67c8ea48769afd5d1cf64ac0704e4c0`.
     - Block E4: `configs/extension_e4.yaml` (`extcfg_e4_997e70624a3a`) đối chiếu với frozen commit `ef9aa47b4fe6968103d2c07ec0176aafc430b87b`.
     - Block E3: `configs/extension_e3.yaml` (`extcfg_e3_6188a6387f22`) đối chiếu với frozen commit `ba30588c91cd9ad330aef5c031601a2112aca093`.
   - Chạy lại offline `analyze_results.py` và `analyze_extension.py --block integrated` vào thư mục cô lập tại repo gốc đều cho `max_abs_diff = 0.0` trên toàn bộ `6 + 21 = 27` CSVs.
5. **Six-Archive Release Restoration Smoke Test (Isolated Clean Clone với `core.autocrlf=true`):**
   - Trước đó, smoke test 5-archive ở commit `60263b09` phát hiện hai lỗ hổng đóng gói: (1) Windows default `core.autocrlf=true` đổi `configs/extension_e3.yaml` sang CRLF làm `X5-C2` trả `NOT_VERIFIED`; (2) `14` file non-final `results/pilot/` (Core `v1.1`) vắng mặt trong 5 ZIP làm `runtime_compute_accounting.csv` dòng `core_pilot` cho `0` fits.
   - Đã khắc phục dứt điểm bằng: (1) bổ sung root `.gitattributes` (`/configs/*.yaml text eol=lf` và `/DECISIONS.md text eol=lf`, không chạy `--renormalize .`, giữ nguyên 100% Git blob SHAs & byte hashes của cả 5 file); (2) đóng gói đúng 14 historical files trong `results/pilot/` (đã đối chiếu khớp từng SHA-256 & size với `core_inventory_v1_1_with_pilot.json`) thành `CS114_ML_Core_Pilot_Supplement_v1.1.zip` (`66,852` bytes, SHA-256 `4d65b30583d1f658721dee2b76d01bac6d201e2e0d29101f2e3d69c92421cbd6`) mà không chạm 5 archive đã nghiệm thu.
   - Thực hiện lại smoke test trên isolated clean clone với **`git clone -c core.autocrlf=true`** (không dùng workaround `core.autocrlf=false`), safe extraction chỉ cây `results/` (kiểm tra path traversal, `is_relative_to(results)`, duplicate byte-equality):
     - Cả 4 `configs/*.yaml` & `DECISIONS.md` giữ nguyên LF (`\r\n` absent) và exact byte SHA-256.
     - Core analyzer đạt **`FULL_MATRIX_PASS`** (`144/144`, `180/180`, exit code `0`, `6/6` CSVs `max_abs_diff = 0.0`).
     - Integrated analyzer đạt **`FULL_INTEGRATED_PASS`** (exit code `0`, **`X5-C1 = PASS`**, **`X5-C2 = PASS`**), **`21/21` Integrated CSVs khớp `max_abs_diff = 0.0`** (bao gồm `non_final_pilot / core_pilot = 6 fits, 41.89842s`, `348` unique final predictors, `72` RF fits). Ghi nhận rõ kiểm thử clean clone chứng minh *internal artifact integrity*, tách biệt với *external backup verification* (`external_backup_ok`). Chi tiết trong [`docs/release/RESTORATION_GUIDE.md`](release/RESTORATION_GUIDE.md) và [`docs/release/SHA256SUMS.txt`](release/SHA256SUMS.txt).
6. **X5 Integrated Audit:**
   - `audit_status = "FULL_INTEGRATED_PASS"`, `X5-C1 = PASS` (`264/264` MLP-family runs verified `Adam`, `patience=15`, `QuantileTransformer`), `X5-C2 = PASS` (`68/68` Batch 1 immutable files + `1,517`-byte prefix `bcf77c9022662b1c315c2f9cf2cf991aca4703618de4d28d38b22783528df29c` của `execution_batch_log.jsonl`), `source_reference_map.csv` = `507` rows ánh xạ về `348` unique final predictors (`2,459.015843s`).
7. **Seven Artifact Inventories & Six Archive SHA-256 + External Backups (`7/7 PASS`, `6/6 Match`):**
   - `core_inventory_baseline.json`: `454` files (`PASS`, `external_backup_ok=true`)
   - `core_inventory_v1_1_with_pilot.json`: `468` files (`PASS`, `external_backup_ok=true`)
   - `block_a_artifact_inventory.json`: `338` files (`PASS`, `external_backup_ok=true`)
   - `block_e4_artifact_inventory.json`: `142` files (`PASS`, `external_backup_ok=true`)
   - `block_e3_artifact_inventory.json`: `195` files (`PASS`, `external_backup_ok=true`)
   - `integrated_artifact_inventory.json`: `37` files (`PASS`, `external_backup_ok=true`)
   - `integrated_rev1_artifact_inventory.json`: `38` files (`PASS`, `external_backup_ok=true`)

---

## E. Scientific Change Assessment (Đánh giá Thay đổi Khoa học)

| Hạng mục | Có thay đổi không? | Bằng chứng xác minh cụ thể |
|---|---|---|
| **Dataset policies** | **Không** | `configs/experiment.yaml` (`0` diff vs Core `13870772`) và `configs/extension_{a,e4,e3}.yaml` (`0` diff vs `b8acb26e`/`ef9aa47b`/`ba30588c`); chính sách D6 (`pol`: `deduplicate_exact_before_split`, `MiniBooNE`: `drop_all_sentinel_rows_before_split`, `jannis`: `none`, `eye_movements`: `none`, `house_16H`: `deduplicate_exact_before_split`) không thay đổi. |
| **Split semantics** | **Không** | `create_fixed_splits()`, `split_seed=42`, `subsample_seed=43`, `train_cap=10000`, `70/15/15` và công thức `split_id` giữ nguyên; chỉ siết kiểm tra hợp lệ khi đọc lại qua `validate_split_manifest()`. |
| **Model architecture** | **Không** | `src/models.py` có `0` thay đổi so với commit `1387077` và `0bbac1d`; `TabularMLP`, `XGBoost`, `Adam`, `patience=15` bất biến. |
| **Hyperparameters** | **Không** | `models.selected` trong `configs/experiment.yaml` khớp Core commit `13870772` và trong `configs/extension_{a,e4,e3}.yaml` khớp từng frozen commit `b8acb26e`/`ef9aa47b`/`ba30588c` (`config_sha256` bất biến). |
| **Noise semantics** | **Không** | `src/noise.py` có `0` thay đổi; per-split `N100` noise pools, `N0/N25/N50/N100` nesting và SHA-256 seed derivation bất biến. |
| **Experimental matrix** | **Không** | `4/4` dry-runs xác nhận giữ nguyên đúng `144/36/180` (Core), `96/24/120` (Block A), `72/12/144` (E3), `36/0/54+9` (E4). |
| **Historical metrics** | **Không** | Không chạy thêm bất kỳ fit/eval nào trên real datasets; kiểm chứng offline vào `results/x6_verify_core` và `results/extended/integrated_x6_verify` cho `max_abs_diff = 0.0` ở cả `6` Core CSVs và `21` Integrated CSVs. |
| **Historical provenance** | **Không** | `DECISIONS.md`, freeze manifests, `results/raw/`, `results/extended/*/raw/`, `results/selected_features/`, `6/6` ZIPs và `7/7` SHA-256 inventories giữ nguyên `0` sửa đổi (`modified=[]`). |

---

## F. Repository & Release Readiness

### 1. Trạng thái Git & Diff Review
- **Branch:** `research/extended-study`
- **Base / Core immutable checkpoint:** `main` = `13870772a8331aa8de53a7eae66f5e69f9083d40`; annotated tag `v1.0.0-core` (`4d9a6aa3615401ea15d09758765ac0fe4b3b6476` → `13870772...`), bất biến.
- **Pre-docs & Test Hygiene Commits đã tạo trên `research/extended-study`:**
  1. `bc356b7f29e33b1954e768988ea7dbe0e7883a96` — `fix(core): validate split manifest integrity before execution` (`src/data.py`, `src/config.py`, `src/runner.py`, `src/ext_config.py`, `src/ext_e3.py`)
  2. `df038b6a44057f942db36bbde8dad7e98ceb2418` — `fix(analysis): report incomplete results without zero imputation` (`analyze_results.py`, `analyze_extension.py`, `src/ext_analysis.py`, `src/ext_e4.py`)
  3. `84d626822925c364e041db224ebc1063e1eaeaec` — `test: cover core integrity and completeness regressions` (`tests/test_core_x6_regressions.py`, `tests/test_matrix_freeze_resume.py`)
  4. `868b2c67ee6a98d4a5d83cc5ef280e79ca85c31b` — `docs: prepare integrated study for final release review` (`docs/EXTENSION_DECISIONS.md`, `README.md`, `CHANGELOG.md`, `docs/X6_FINAL_ACCEPTANCE_REPORT.md`)
  5. `06736271ef74134231baaa58df885a1f81e88c0e` — `test: isolate Block A CLI freeze-manifest guard test from real repo artifacts` (`tests/test_extension_a_x2b1.py`: cô lập lệnh `--generate-freeze-manifest` dùng file YAML unfrozen và `--out` trong `tmp_path` để tránh ghi đè `results/extended/a/manifests/freeze_manifest_a.json` khi chạy `pytest` trên clean Git tree; manifest lưu trữ đã được khôi phục nguyên bản `99cf3b28753e0a40e4dddcc84aff13fc0b208f817298737e151dac757c53c2eb` và kiểm chứng `7/7` inventory `PASS`)
  6. `60263b0982e7e761d85c70b3d4041c4a2455fbe4` — `docs: record clean-tree test isolation fix in X6 acceptance report` (`docs/X6_FINAL_ACCEPTANCE_REPORT.md`, `docs/EXTENSION_DECISIONS.md`)
  7. `03845113970c9e237be56861f74b48aea86221d5` — `docs(release): finalize post-merge README, restoration guide, SHA256SUMS, and smoke-test report` (`README.md`, `CHANGELOG.md`, `docs/release/*`, `docs/X6_FINAL_ACCEPTANCE_REPORT.md`, `docs/EXTENSION_DECISIONS.md`)
- **Commit follow-up đóng gói cuối trên PR #1:** `chore(release): add .gitattributes LF rules, pilot supplement manifest, and hardened restoration guide` (`.gitattributes`, `docs/release/SHA256SUMS.txt`, `docs/release/RESTORATION_GUIDE.md`, `README.md`, `CHANGELOG.md`, `docs/X6_FINAL_ACCEPTANCE_REPORT.md`, `docs/EXTENSION_DECISIONS.md`).
- **Core Diff Review (`research/extended-study` vs `13870772`):**
  - Không thay đổi `configs/experiment.yaml`, `DECISIONS.md`, `run_experiment.py`, `src/models.py`, `src/noise.py`, `src/feature_selection.py`, `src/preprocessing.py`, `src/metrics.py`, `src/storage.py`.
  - Mọi thay đổi Core nằm gọn trong 4 file thuộc phạm vi F1/F2 (`src/data.py`, `src/config.py`, `src/runner.py`, `analyze_results.py`) + test suite + `README.md`.
- **CI Status:** Chưa có workflow GitHub Actions / CI status checks cấu hình trên nhánh `research/extended-study`.

### 2. Proposed Pull Request (Chưa tạo PR thật)
- **Base branch:** `main`
- **Head branch:** `research/extended-study`
- **Merge strategy khuyến nghị:** **Merge commit (`git merge --no-ff`)** — **không** squash hoặc rebase, để bảo toàn nguyên vẹn toàn bộ các frozen commits (`b8acb26e`, `ef9aa47b`, `ba30588c`, `0bbac1d3`) trong lịch sử tổ tiên của `main` và giữ nguyên `v1.0.0-core` (`13870772`).
- **Proposed PR Title:**  
  `feat(extended-study): integrate Block A/E3/E4 study, X5 Rev1 handoff, and X6 Core F1/F2 hardening`  
  *(Không gắn `!` breaking-change marker ở tiêu đề PR; ghi rõ trong body thay đổi hành vi CLI của `analyze_results.py` trả exit code `1` khi thiếu/xung đột ma trận, kèm `--allow-incomplete` và giữ nguyên `--pilot-summary`.)*
- **Proposed PR Description:**
  - **Research Scope:** Integrates Extended Study (`Block A` on `eye_movements` & `house_16H`; post-hoc `Block E4` feature-budget sensitivity; post-hoc `Block E3` sample-size sensitivity; `X5 Rev1` strictly offline integrated analysis — total `348` unique final predictors, `72` RF fits, `50` clean tuning fits, `2,459.02s` deduplicated CPU compute) alongside Core Study hardening (`v1.0.0-core` preserved intact).
  - **Core Findings & X6 Remediation:** Fixes `F1` (`validate_split_manifest` canonical `split_id`/partition/complement/row-ID checks + TOCTOU removal across `src/data.py`, `src/config.py`, `src/runner.py`, `src/ext_config.py`, `src/ext_e3.py`) and `F2` (completeness gate `FULL_MATRIX_PASS` with exit code `1` and elimination of `or 0.0` zero-imputation in `analyze_results.py` and shared plotting helpers).
  - **Historical Impact Assessment:** Independent verification across local + archived ZIPs confirms `0` triggering conditions in historical Core (`144/144` runs, `3/3` splits) and Extended blocks; historical results and provenance remain completely unchanged.
  - **Verification & Preservation:** `pytest -q` (`84 passed`), `4/4` dry-runs pass, offline Core (`FULL_MATRIX_PASS`) & Integrated (`FULL_INTEGRATED_PASS`, `X5-C1`/`X5-C2` PASS) match archived CSVs with `max_abs_diff = 0.0`, and `7/7` SHA-256 inventories + `6/6` ZIPs pass with `external_backup_ok=true`.
  - **Known Limitations & Release Notes:** Not an exact replication of Grinsztajn et al. (2022); `eye_movements` negative results preserved; 3 seeds on 1 fixed split support descriptive stats only; E3/E4 are post-hoc; `results/` and `data/cache/` are gitignored and distributed separately via release archives. Merge strategy MUST be a merge commit (no squash/rebase); keep `v1.0.0-core`, and create annotated tag `v2.0.0` only after post-merge verification.

### 3. Proposed Release Asset Inventory (Tái sử dụng Existing Verified Archives)

Kiểm tra trực tiếp `6/6` archives và `ARCHIVE_DEPENDENCIES.json` xác nhận: `CS114_ML_Extension_Integrated_Handoff_X5_Rev1.zip` (`109` entries) **không** tự chứa các thư mục `raw/` hoặc OpenML cache. Để tái tạo đầy đủ offline `analyze_extension.py --block integrated` trên một clean clone, người dùng **bắt buộc** cần trọn bộ **4 dependency block archives** (`Core`, `Block A`, `Block E4`, `Block E3`) kèm `X5 Rev1`:

| Asset File (Existing Approved) | Vai trò / Có cần để chạy offline `--block integrated`? | Entries | Size (bytes) | Verified SHA-256 | Secret / Path Scan |
|---|---|---:|---:|---|---|
| `CS114_ML_Experiment_Handoff_Tier3_cfg_9a46b8673984.zip` | **Bắt buộc** (Core manifests, `144` raw CSV/meta, `selected_features`, summaries) | 449 | 1,821,150 | `b80eda48f6c0b81b6432e80e33faa577e4daf11cf6a47916949f4200729f9924` | Clean (`0` hits) |
| `CS114_ML_Extension_BlockA_Handoff_extcfg_a_98b1bcf43bca.zip` | **Bắt buộc** (Block A manifests, `96` raw CSV/meta, `selected_features`, summaries) | 337 | 1,004,551 | `6e46adce30e661f44e4239f617a6ae53904ee76fd5cce9f624d217e722af431d` | Clean (`0` hits) |
| `CS114_ML_Extension_E4_Handoff_extcfg_e4_997e70624a3a.zip` | **Bắt buộc** (Block E4 manifests, `36` raw CSV/meta, `selected_features`, summaries) | 141 | 440,940 | `f0135ddf46d3d4f6b1c9d2e7a3cfe8c19cf76088045aa4e97cad2895c3ebeee0` | Clean (`0` hits) |
| `CS114_ML_Extension_E3_Handoff_extcfg_e3_6188a6387f22.zip` | **Bắt buộc** (Block E3 manifests/subsets, `72` raw CSV/meta, Batch 1 logs & 5 inventories) | 210 | 1,959,348 | `d08016aa1a876419d6d043013ebb0c6aae87c9ae6084ddac89b62f4985a50d70` | Clean (`0` hits) |
| `CS114_ML_Extension_Integrated_Handoff_X5_Rev1.zip` | **Gói tổng hợp chính thức** (7 integrated docs, 21 tables, 6 figures, `ARCHIVE_DEPENDENCIES.json`, `SHA256SUMS_X5_Rev1.txt`) | 109 | 3,524,417 | `8b3706651c0adba293334b00341caa000a63d194abf4d28a7f9aba129d73c83b` | Clean (`0` hits) |
| `CS114_ML_Core_Pilot_Supplement_v1.1.zip` | **Gói bổ sung (`results/pilot/` Core `v1.1`)** — 14 historical pilot files khôi phục dòng `core_pilot` (`6` fits, `41.89842s`) mà không chạm 5 ZIP gốc | 14 | 66,852 | `4d65b30583d1f658721dee2b76d01bac6d201e2e0d29101f2e3d69c92421cbd6` | Historical pilot artifacts (`14/14` matched Core `v1.1` SHA-256) |

- **Tài liệu khuyến nghị đính kèm thêm (nếu được Technical Lead phê duyệt):**
  - `results/extended/integrated_rev1/EXTENSION_FINAL_REPORT.md` & `RESEARCH_FINDINGS.md` (đã nằm trong `X5_Rev1.zip`, có thể đính kèm bản đọc nhanh).
  - `docs/X6_FINAL_ACCEPTANCE_REPORT.md`, `docs/release/SHA256SUMS.txt`, `docs/release/RESTORATION_GUIDE.md` & `CHANGELOG.md` (từ repo tại merge commit `v2.0.0`).
  - Slide thuyết trình `Rev4` (PDF, 25 slide chính + 15 phụ lục): **chưa có trong workspace repo** — chỉ đính kèm vào Release nếu Technical Lead cung cấp file PDF và phê duyệt phát hành.
- **Lưu ý đối với `CS114_ML_Extension_Integrated_Handoff_X5.zip` (bản X5 cũ, SHA-256 `acf49f10...`):** Chỉ giữ làm historical audit archive (đã có `1` chuỗi `D:\CS114_ML` trong `ARTIFACT_INDEX.md` cũ và đã được sửa sạch trong `X5_Rev1.zip`); **không** đề xuất làm asset phát hành công khai `v2.0.0`.

### 4. Blockers & Explicit Authorizations Still Required
- **Technical Blockers (Local):** Không có (`7/7` inventories PASS, `0` failed tests, offline equivalence PASS).
- **Ghi chú TLS Git trên host Windows:** Schannel (`git push` mặc định) gặp `SEC_E_UNTRUSTED_ROOT (0x80090325)`, đã kiểm chứng kết nối TLS hợp lệ qua OpenSSL backend (`git -c http.sslBackend=openssl ls-remote`, **giữ nguyên xác minh chứng chỉ TLS**).
- **Explicit Authorizations còn thiếu (`PENDING`):**
  1. Technical Lead review `docs/X6_FINAL_ACCEPTANCE_REPORT.md` và diff nhánh `research/extended-study`.
  2. Phê duyệt tạo PR `research/extended-study` → `main`.
  3. Phê duyệt thực hiện **merge commit** (bảo toàn `v1.0.0-core` và frozen commit ancestry).
  4. Phê duyệt post-merge verification và gắn annotated tag `v2.0.0` + publish GitHub Release với assets đã kiểm duyệt.

---

**Final Acceptance Status:** **`READY_FOR_TECHNICAL_LEAD_MERGE_REVIEW`**
