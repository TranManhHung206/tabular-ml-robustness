# Extension Implementation Kit — hướng dẫn sử dụng

Bộ tài liệu v0.1 cho `research/extended-study` của repository `TranManhHung206/tabular-ml-robustness`. Không chứa source implementation, core ZIP hoặc dataset. Không phải authorization chạy experiments. Giữ nguyên tên đề tài chính thức.

## Cách đặt file

1. Kiểm tra current branch `git branch --show-current` là `research/extended-study`, `git status --short` sạch hoặc hiểu rõ user changes. Xác nhận `main` và `v1.0.0-core` vẫn trỏ frozen commit `13870772a8331aa8de53a7eae66f5e69f9083d40`. Backup ZIP đã có checksum trong plan; không ghi đè nó.
2. Giải nén và copy nội dung kit vào repo root, giữ nguyên layout `docs/`. Kit không chứa file trùng tên với core; nếu local đã có file cùng tên thì review diff trước, không ghi đè. Không copy folder kit lồng thành subfolder khác.
3. Để agent tự đọc extension rules qua bootstrap prompt. Nếu muốn root `AGENTS.md` luôn nhận biết extension, **append** đoạn dưới vào cuối AGENTS.md trên branch mở rộng (không replace nguyên file, không sửa main). Đây là thao tác tùy chọn do Technical Lead thực hiện trước planning; có thể để agent đề xuất ở X0 và thực hiện sau approval.

```markdown
## Extended Study (research/extended-study only)

Khi nhiệm vụ liên quan Extended Study, đọc thêm `docs/EXTENSION_AGENT_RULES.md`,
`docs/EXTENDED_STUDY_PLAN.md`, `docs/EXTENSION_PROTOCOL.md` và
`docs/EXTENSION_VERIFICATION_CHECKLIST.md`. Quy tắc planning chỉ cho phép tạo
`docs/EXTENSION_IMPLEMENTATION_PLAN.md` trong phase extension. Không ghi đè core plan,
config hoặc artifacts. Quy tắc extension chuyên biệt không thay đổi core protocol.
```

4. Gửi prompt ngắn dưới đây hoặc toàn bộ `EXTENSION_BOOTSTRAP_PROMPT.md` cho agent ở planning mode.

> Đọc đầy đủ AGENTS.md, EXTENSION_BOOTSTRAP_PROMPT.md và các tài liệu extension trong docs/. Thực hiện đúng ANALYSIS & PLANNING ONLY: khảo sát repo và core artifacts ở chế độ read-only, phân tích feasibility A/E3/E4, phát hiện conflicts và lập docs/EXTENSION_IMPLEMENTATION_PLAN.md. Chưa code, chưa tải dữ liệu, chưa chạy training hoặc final evaluation. Dừng để tôi review và phê duyệt.

## File map

- `docs/EXTENDED_STUDY_PLAN.md`: research questions, matrix/budget, priority, milestone gates, group deliverables.
- `docs/EXTENSION_PROTOCOL.md`: scientific invariants, data/noise/reuse contracts, freeze/path isolation, metrics, open decisions.
- `docs/EXTENSION_VERIFICATION_CHECKLIST.md`: EV0–EV5 verification evidence.
- `docs/EXTENSION_AGENT_RULES.md`: addendum for agent, protects core and phase boundaries.
- `EXTENSION_BOOTSTRAP_PROMPT.md`: planning task with read/write boundaries.
- This README: human setup and usage.

Agent writes implementation plan; no implementation config or decisions are pre-generated. Core study remains fallback. The 204 additional predictor fits are contingent on valid 10k and 50% anchor reuse.

## Repository-informed review notes

Read-only review at frozen commit via GitHub (27/11/2026):

- [configs/experiment.yaml](https://github.com/TranManhHung206/tabular-ml-robustness/blob/13870772a8331aa8de53a7eae66f5e69f9083d40/configs/experiment.yaml) already has both fallbacks; core paths and frozen settings must stay unchanged.
- [src/data.py](https://github.com/TranManhHung206/tabular-ml-robustness/blob/13870772a8331aa8de53a7eae66f5e69f9083d40/src/data.py): `create_fixed_splits` saves full/used/unused and original row IDs; `load_training_bundle_for_dataset` loads `split_{dataset}.json` if present. Different cap alone cannot safely implement nested size subsets or distinguish manifests.
- [src/noise.py](https://github.com/TranManhHung206/tabular-ml-robustness/blob/13870772a8331aa8de53a7eae66f5e69f9083d40/src/noise.py): `generate_split_noise_pool` is shape/row-order based. `inject_noise_split` checks shape and hashes noise prefix. E3 requires explicit row ID alignment; no seed-only assumption.
- [src/feature_selection.py](https://github.com/TranManhHung206/tabular-ml-robustness/blob/13870772a8331aa8de53a7eae66f5e69f9083d40/src/feature_selection.py) and [src/runner.py](https://github.com/TranManhHung206/tabular-ml-robustness/blob/13870772a8331aa8de53a7eae66f5e69f9083d40/src/runner.py): `SelectionResult` carries full ranking/importances and runner writes them; E4 reuse feasible in principle, verify actual local JSONs. `compute_k` supports E1/E2 only, `enumerate_unique_cells` fixed E1/E2 matrix, pool cache keyed by dataset/repeat. Keep core functions compatible.
- [src/config.py](https://github.com/TranManhHung206/tabular-ml-robustness/blob/13870772a8331aa8de53a7eae66f5e69f9083d40/src/config.py): selector seeds validate E1/E2; cell key lacks explicit subset/k; freeze maps a single split ID per dataset. Add scoped extension contracts, do not bypass original checks. Model seed derivation independent of condition.
- [run_experiment.py](https://github.com/TranManhHung206/tabular-ml-robustness/blob/13870772a8331aa8de53a7eae66f5e69f9083d40/run_experiment.py) and [analyze_results.py](https://github.com/TranManhHung206/tabular-ml-robustness/blob/13870772a8331aa8de53a7eae66f5e69f9083d40/analyze_results.py): core defaults and analyzer aliases must not be silently reused for extension write targets or integrated mixed-config records. Separate validated per-study ingestion, then explicit joins with source provenance.

This is targeted source inspection, not a full code audit. No source code was run, no private repo modified, no core ZIP binary extracted and no new dataset preflight performed by the kit author. Local agent must verify actual environment, artifacts, data and implementation feasibility. Proposed seed and architectural decisions are pending human approval.
