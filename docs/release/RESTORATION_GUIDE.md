# Release Asset Restoration & Offline Verification Guide

Hướng dẫn khôi phục và kiểm chứng độc lập toàn bộ kết quả thực nghiệm (Core + Extended Study `Block A` / `E4` / `E3` + `X5 Rev1` Integrated Analysis) từ bộ **5 Release Archives** trên một clean clone mới, hoàn toàn offline (không huấn luyện lại, không sinh dự đoán test mới, không tải lại dữ liệu OpenML).

---

## 1. Proposed Release Archives & SHA-256 Checksums

Danh sách checksum chuẩn nằm tại [`docs/release/SHA256SUMS.txt`](SHA256SUMS.txt). **Cả 5 gói đều bắt buộc** để tái tạo đầy đủ Core + Integrated offline analysis vì `CS114_ML_Extension_Integrated_Handoff_X5_Rev1.zip` chỉ chứa báo cáo/bảng/hình tổng hợp và **không** tự chứa thư mục `raw/` hoặc `manifests/` của từng block:

| Archive Filename | Vai trò | Entries | Size (bytes) | SHA-256 |
|---|---|---:|---:|---|
| `CS114_ML_Experiment_Handoff_Tier3_cfg_9a46b8673984.zip` | Core Study manifests, `144` raw CSV/meta, `selected_features`, Core tuning & summaries (`447` `results/*` + `configs/experiment.yaml`, `DECISIONS.md`) | 449 | 1,821,150 | `b80eda48f6c0b81b6432e80e33faa577e4daf11cf6a47916949f4200729f9924` |
| `CS114_ML_Extension_BlockA_Handoff_extcfg_a_98b1bcf43bca.zip` | Block A manifests, `96` raw CSV/meta, `selected_features`, tuning & summaries (`335` `results/*` + `configs/extension_a.yaml`, `docs/EXTENSION_DECISIONS.md`) | 337 | 1,004,551 | `6e46adce30e661f44e4239f617a6ae53904ee76fd5cce9f624d217e722af431d` |
| `CS114_ML_Extension_E4_Handoff_extcfg_e4_997e70624a3a.zip` | Block E4 manifests, `36` raw CSV/meta, `selected_features` & summaries (`139` `results/*` + `configs/extension_e4.yaml`, `docs/EXTENSION_DECISIONS.md`) | 141 | 440,940 | `f0135ddf46d3d4f6b1c9d2e7a3cfe8c19cf76088045aa4e97cad2895c3ebeee0` |
| `CS114_ML_Extension_E3_Handoff_extcfg_e3_6188a6387f22.zip` | Block E3 manifests/subsets, `72` raw CSV/meta, `selected_features`, Batch 1 `execution_batch_log.jsonl` & 5 JSON inventories (`208` `results/*` + `configs/extension_e3.yaml`, `docs/EXTENSION_DECISIONS.md`) | 210 | 1,959,348 | `d08016aa1a876419d6d043013ebb0c6aae87c9ae6084ddac89b62f4985a50d70` |
| `CS114_ML_Extension_Integrated_Handoff_X5_Rev1.zip` | `X5 Rev1` integrated reports, 21 CSV tables, 6 figures, `ARCHIVE_DEPENDENCIES.json`, `SHA256SUMS_X5_Rev1.txt` (`101` `results/*` + 8 tracked metadata files) | 109 | 3,524,417 | `8b3706651c0adba293334b00341caa000a63d194abf4d28a7f9aba129d73c83b` |

*(Gói `CS114_ML_Extension_Integrated_Handoff_X5.zip` cũ **không** thuộc release assets và chỉ lưu làm historical audit archive nội bộ.)*

---

## 2. Step-by-Step Clean Restoration Procedure

### Bước 1 — Verify Archive Checksums BEFORE Extracting

**Linux / macOS / Git Bash:**
```bash
sha256sum -c docs/release/SHA256SUMS.txt
```

**Windows PowerShell:**
```powershell
Get-Content docs\release\SHA256SUMS.txt | ForEach-Object {
    $expected, $file = $_ -split '\s+', 2
    $actual = (Get-FileHash $file -Algorithm SHA256).Hash.ToLower()
    if ($actual -ne $expected) { throw "SHA-256 mismatch for $file: $actual != $expected" }
    Write-Host "OK  $file"
}
```

### Bước 2 — Clean Clone with LF Line Endings Preserved

> [!IMPORTANT]
> **`core.autocrlf=false` trên Windows:** Check `X5-C2` (`verify_x5_c2_batch1_log_prefix`) đối chiếu raw byte SHA-256 của `configs/extension_e3.yaml` (được lưu ở định dạng **LF**, `4,008` bytes). Nếu clone mặc định trên Windows với `core.autocrlf=true`, Git sẽ đổi `configs/extension_e3.yaml` sang CRLF (`4,182` bytes) khiến `X5-C2` trả về `NOT_VERIFIED` và chặn `FULL_INTEGRATED_PASS`. Hãy luôn clone với `-c core.autocrlf=false`:

```bash
git clone -c core.autocrlf=false https://github.com/TranManhHung206/tabular-ml-robustness.git
cd tabular-ml-robustness
```

*(Nếu đang trên clone sẵn có bị CRLF ở `configs/*.yaml`, chạy `git -c core.autocrlf=false checkout -- configs/` hoặc `git config core.autocrlf false` rồi reset working file LF.)*

### Bước 3 — Safe Extraction (`results/` Subtree Only)

Mỗi archive có chứa bản sao snapshot của một số file tracked (`README.md`, `docs/EXTENSION_DECISIONS.md`, `configs/*.yaml`, `DECISIONS.md`, `requirements.txt`) tại thời điểm đóng băng từng block. Để **không ghi đè** `README.md` / `docs/EXTENSION_DECISIONS.md` mới hơn trên `main`, chỉ giải nén nhánh `results/` vào thư mục gốc của repo clone:

```powershell
# Giải nén an toàn chỉ cây results/ từ 5 ZIP vào thư mục repo hiện tại (Python chuẩn, cross-platform)
python -c "
import zipfile
from pathlib import Path

archives = [
    'CS114_ML_Experiment_Handoff_Tier3_cfg_9a46b8673984.zip',
    'CS114_ML_Extension_BlockA_Handoff_extcfg_a_98b1bcf43bca.zip',
    'CS114_ML_Extension_E4_Handoff_extcfg_e4_997e70624a3a.zip',
    'CS114_ML_Extension_E3_Handoff_extcfg_e3_6188a6387f22.zip',
    'CS114_ML_Extension_Integrated_Handoff_X5_Rev1.zip',
]
for name in archives:
    with zipfile.ZipFile(name, 'r') as zf:
        for rel in zf.namelist():
            if rel.startswith('results/') and not rel.endswith('/'):
                dest = Path(rel)
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(zf.read(rel))
"
```

*(Với `unzip` trên POSIX: `for z in CS114_ML_*.zip; do unzip -o "$z" 'results/*' -d .; done`. Kiểm tra `git status --short` sau giải nén phải rỗng vì `results/` được gitignore.)*

### Bước 4 — Run Offline Verification Analyzers

Sau khi cài dependencies (`pip install -r requirements.txt`):

```powershell
# 1. Kiểm chứng Core final matrix vào thư mục cô lập (kỳ vọng exit code 0, FULL_MATRIX_PASS, 144/144, 180/180)
python analyze_results.py --freeze-manifest results/manifests/freeze_manifest.json --raw-dir results/raw --out-dir results/smoke_verify_core

# 2. Kiểm chứng Integrated X5 Rev1 vào thư mục cô lập (kỳ vọng exit code 0, FULL_INTEGRATED_PASS, X5-C1=PASS, X5-C2=PASS)
python analyze_extension.py --block integrated --out-dir results/extended/integrated_smoke_verify
```

---

## 3. Documented Scope & Known Restoration Caveats

Kiểm chứng trực tiếp Release Restoration Smoke Test trên clean clone ghi nhận rõ hai giới hạn đóng gói sau (không nới lỏng guard và không chỉnh sửa archive đã nghiệm thu):

1. **Non-final Core Day-1 Pilot (`results/pilot/`, `14` files) không nằm trong 5 release archives:**
   - `CS114_ML_Experiment_Handoff_Tier3_cfg_9a46b8673984.zip` (`449` entries) được đóng gói theo baseline Core `v1.0` (`core_inventory_baseline.json`, `454` files) trước khi Core `v1.1` (`core_inventory_v1_1_with_pilot.json`, `468` files) bổ sung `results/pilot/` (`6` pilot CSV+meta, `pilot_summary_pol_seed42.csv`, `1` figure).
   - **Tác động:** Khi chạy `analyze_extension.py --block integrated` chỉ từ 5 ZIP:
     - Toàn bộ `348` unique final predictors (`2,459.015843s`), `72` RF fits, `50` clean tuning fits, `6/6` Core CSVs và `20/21` Integrated CSVs (`E1/E2` 300, `E3` 144, `E4` 54+9, `source_reference_map.csv` 507 rows, paired stats, diagnostics) khớp **chính xác 100% (`max_abs_diff = 0.0`)**.
     - Riêng 1 dòng non-final `non_final_pilot / core_pilot` trong `tables/runtime_compute_accounting.csv` sẽ ghi `0` fits (`0.0s`) thay vì `6` fits (`41.89842s`), và `core_inventory_v1_1_with_pilot.json` không tự pass nếu thiếu gói `results/pilot/` bổ sung.
2. **Dữ liệu gốc & External Backup ngoài kho lưu trữ:**
   - Thư mục `data/cache/` (OpenML raw ARFF downloads) không bao gồm trong bất kỳ archive nào để tránh phân phối lại dữ liệu ngoài.
   - Các hàm `verify_*_artifact_inventory()` kiểm tra tồn tại của file archive gốc (với `external_backup_ok` chỉ `true` khi chạy kèm bản backup ngoài tại sibling directory `*_core_backup` / `*_extension_backup`).
