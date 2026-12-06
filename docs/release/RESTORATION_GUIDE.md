# Release Asset Restoration & Offline Verification Guide

Hướng dẫn khôi phục và kiểm chứng độc lập toàn bộ kết quả thực nghiệm (Core + Extended Study `Block A` / `E4` / `E3` + `X5 Rev1` Integrated Analysis) từ bộ **6 Release Archives** trên một clean clone mới, hoàn toàn offline (không huấn luyện lại, không sinh dự đoán test mới, không tải lại dữ liệu OpenML).

---

## 1. Release Archives & SHA-256 Checksums

Danh sách checksum chuẩn nằm tại [`docs/release/SHA256SUMS.txt`](SHA256SUMS.txt). **Cả 5 gói block/integrated gốc cộng thêm gói bổ sung `CS114_ML_Core_Pilot_Supplement_v1.1.zip`** đều cần thiết để tái tạo đầy đủ 100% Core + Integrated offline analysis (bao gồm cả `6/6` Core CSVs và `21/21` Integrated CSVs khớp hoàn toàn `non_final_pilot / core_pilot = 6 fits, 41.89842s`):

| Archive Filename | Vai trò | Entries | Size (bytes) | SHA-256 |
|---|---|---:|---:|---|
| `CS114_ML_Experiment_Handoff_Tier3_cfg_9a46b8673984.zip` | Core Study `v1.0` manifests, `144` raw CSV/meta, `selected_features`, Core tuning & summaries (`447` `results/*` + `configs/experiment.yaml`, `DECISIONS.md`) | 449 | 1,821,150 | `b80eda48f6c0b81b6432e80e33faa577e4daf11cf6a47916949f4200729f9924` |
| `CS114_ML_Extension_BlockA_Handoff_extcfg_a_98b1bcf43bca.zip` | Block A manifests, `96` raw CSV/meta, `selected_features`, tuning & summaries (`335` `results/*` + `configs/extension_a.yaml`, `docs/EXTENSION_DECISIONS.md`) | 337 | 1,004,551 | `6e46adce30e661f44e4239f617a6ae53904ee76fd5cce9f624d217e722af431d` |
| `CS114_ML_Extension_E4_Handoff_extcfg_e4_997e70624a3a.zip` | Block E4 manifests, `36` raw CSV/meta, `selected_features` & summaries (`139` `results/*` + `configs/extension_e4.yaml`, `docs/EXTENSION_DECISIONS.md`) | 141 | 440,940 | `f0135ddf46d3d4f6b1c9d2e7a3cfe8c19cf76088045aa4e97cad2895c3ebeee0` |
| `CS114_ML_Extension_E3_Handoff_extcfg_e3_6188a6387f22.zip` | Block E3 manifests/subsets, `72` raw CSV/meta, `selected_features`, Batch 1 `execution_batch_log.jsonl` & 5 JSON inventories (`208` `results/*` + `configs/extension_e3.yaml`, `docs/EXTENSION_DECISIONS.md`) | 210 | 1,959,348 | `d08016aa1a876419d6d043013ebb0c6aae87c9ae6084ddac89b62f4985a50d70` |
| `CS114_ML_Extension_Integrated_Handoff_X5_Rev1.zip` | `X5 Rev1` integrated reports, 21 CSV tables, 6 figures, `ARCHIVE_DEPENDENCIES.json`, `SHA256SUMS_X5_Rev1.txt` (`101` `results/*` + 8 tracked metadata files) | 109 | 3,524,417 | `8b3706651c0adba293334b00341caa000a63d194abf4d28a7f9aba129d73c83b` |
| `CS114_ML_Core_Pilot_Supplement_v1.1.zip` | Supplemental archive chứa đúng `14` historical files trong `results/pilot/` (bổ sung từ Core `v1.1` inventory để khôi phục `core_pilot: 6 fits, 41.89842s` mà không đóng gói lại Core `v1.0` ZIP) | 14 | 66,852 | `4d65b30583d1f658721dee2b76d01bac6d201e2e0d29101f2e3d69c92421cbd6` |

*(Gói `CS114_ML_Extension_Integrated_Handoff_X5.zip` bản đầu **không** thuộc release assets và chỉ lưu làm historical audit archive nội bộ.)*

---

## 2. Clean Repository Checkout & Access Notes (`Public` & `Private`)

- **Repository Access:**
  - **Public repository:** Có thể `git clone` trực tiếp qua HTTPS và tải bộ **6 archive ZIP** cùng 3 tài liệu tại [GitHub Release v2.0.0](https://github.com/TranManhHung206/tabular-ml-robustness/releases/tag/v2.0.0) mà không cần token xác thực.
  - **Private repository (trước khi chuyển sang public):** Cần cấu hình xác thực Git (SSH key hoặc GitHub Personal Access Token có quyền đọc `repo`).
- **Checkout Exact Release Tag (`v2.0.0`):**
  ```bash
  git clone https://github.com/TranManhHung206/tabular-ml-robustness.git
  cd tabular-ml-robustness
  git checkout v2.0.0
  ```
- **LF Line Endings Preserved Automatically:** File [`.gitattributes`](../../.gitattributes) tại thư mục gốc đặt rule `/configs/*.yaml text eol=lf` và `/DECISIONS.md text eol=lf`, bảo toàn nguyên vẹn định dạng LF (`4,008` bytes cho `configs/extension_e3.yaml`) ngay cả trên Windows với `core.autocrlf=true` — **không** cần workaround `core.autocrlf=false`.

---

## 3. Download Placement & Pre-Extraction SHA-256 Verification

Tải cả **6 archive** từ GitHub Release (hoặc thư mục phân phối do Technical Lead cung cấp) vào một thư mục làm việc (ví dụ `$ARCHIVE_DIR`, hoặc ngay tại thư mục gốc clone nếu muốn):

**Linux / macOS / Git Bash:**
```bash
ARCHIVE_DIR=/path/to/downloaded/archives
(cd "$ARCHIVE_DIR" && sha256sum -c "$(pwd)/docs/release/SHA256SUMS.txt")
# Hoặc nếu đã đặt SHA256SUMS.txt và 6 ZIP cùng một thư mục:
# (cd "$ARCHIVE_DIR" && sha256sum -c SHA256SUMS.txt)
```

**Windows PowerShell:**
```powershell
$ArchiveDir = "."  # Thay bằng thư mục chứa 6 archive ZIP đã tải
Get-Content docs\release\SHA256SUMS.txt | ForEach-Object {
    $expected, $file = $_ -split '\s+', 2
    $target = Join-Path $ArchiveDir $file
    $actual = (Get-FileHash $target -Algorithm SHA256).Hash.ToLower()
    if ($actual -ne $expected) { throw "SHA-256 mismatch for ${file}: $actual != $expected" }
    Write-Host "OK  ${file}"
}
```

---

## 4. Safe Extraction (`results/` Subtree Only, Fail-Closed Guards)

Các archive block gốc chứa bản sao snapshot của một số file tracked (`README.md`, `docs/EXTENSION_DECISIONS.md`, `configs/*.yaml`, `DECISIONS.md`, `requirements.txt`) tại thời điểm đóng băng từng block. Để **không ghi đè** `README.md` / `docs/` mới hơn và chống path traversal hoặc xung đột nội dung trùng lặp, hãy dùng script Python kiểm tra an toàn dưới đây để giải nén chỉ cây `results/`:

```powershell
python -c "
import zipfile
from pathlib import Path, PurePosixPath

repo_root = Path('.').resolve()
archive_dir = Path('.')  # Thư mục chứa 6 file ZIP đã xác minh SHA-256
archives = [
    'CS114_ML_Experiment_Handoff_Tier3_cfg_9a46b8673984.zip',
    'CS114_ML_Extension_BlockA_Handoff_extcfg_a_98b1bcf43bca.zip',
    'CS114_ML_Extension_E4_Handoff_extcfg_e4_997e70624a3a.zip',
    'CS114_ML_Extension_E3_Handoff_extcfg_e3_6188a6387f22.zip',
    'CS114_ML_Extension_Integrated_Handoff_X5_Rev1.zip',
    'CS114_ML_Core_Pilot_Supplement_v1.1.zip',
]
for name in archives:
    with zipfile.ZipFile(archive_dir / name, 'r') as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            rel = info.filename
            pure = PurePosixPath(rel)
            if pure.is_absolute() or '..' in pure.parts or ':' in rel or rel.startswith('\\\\'):
                raise ValueError(f'Unsafe archive entry path in {name}: {rel!r}')
            if not rel.startswith('results/'):
                continue
            dest = (repo_root / pure).resolve()
            if not dest.is_relative_to(repo_root / 'results'):
                raise ValueError(f'Archive path escapes results/ workspace: {dest}')
            payload = zf.read(rel)
            if dest.exists():
                if dest.read_bytes() != payload:
                    raise ValueError(f'Conflicting duplicate archive content at {rel} from {name}')
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(payload)
print('SAFE_EXTRACTION_COMPLETE')
"
```

Kiểm tra sau giải nén: `git status --short` phải **trống hoàn toàn** vì `results/` được gitignore.

---

## 5. Run Offline Verification Analyzers

Sau khi kích hoạt môi trường và cài dependencies (`pip install -r requirements.txt`):

```powershell
# 1. Kiểm chứng Core final matrix vào thư mục cô lập
# Kỳ vọng: exit code 0, audit_status="FULL_MATRIX_PASS", 144/144 unique, 180/180 logical, 0 issues
python analyze_results.py --freeze-manifest results/manifests/freeze_manifest.json --raw-dir results/raw --out-dir results/smoke_verify_core

# 2. Kiểm chứng Integrated X5 Rev1 vào thư mục cô lập
# Kỳ vọng: exit code 0, audit_status="FULL_INTEGRATED_PASS", X5-C1=PASS, X5-C2=PASS, 348 predictors, 72 RF fits, core_pilot=6 fits (41.89842s)
python analyze_extension.py --block integrated --out-dir results/extended/integrated_smoke_verify
```

---

## 6. Internal Integrity vs. External Backup & Scope Notes

- **Internal Artifact Integrity vs. External Backup Verification:**
  - Việc giải nén đủ `6` release archives trên clean clone tái tạo đầy đủ nội dung nội tại của các thư mục `results/` (`144` Core raw, `96` Block A, `36` E4, `72` E3, `14` Core `results/pilot/`, `results/tuning/`, manifests, inventories, logs, summaries và figures).
  - Ngược lại, **external backup verification** (`external_backup_ok=true` trong `verify_*_artifact_inventory`) là lớp đối chiếu độc lập giữa kho lưu trữ cục bộ với các bản sao dự phòng lưu tại thư mục anh em ngoài workspace (`*_core_backup`, `*_extension_backup`). Trong môi trường clean clone chỉ tải 6 asset từ Release, không được giả lập hay coi kiểm chứng nội tại là bằng chứng external backup.
- **Không chứa dữ liệu OpenML gốc (`data/cache/`):** `data/cache/` (raw ARFF cache từ OpenML) không phân phối trong release archives để tuân thủ chính sách dữ liệu ngoài.
