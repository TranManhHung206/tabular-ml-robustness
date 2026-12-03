# TASK — Extended Study: Analysis & Planning Only

Bạn là ML Research Engineer / Software Engineer hỗ trợ Technical Lead của đồ án **Improving Neural Network Robustness to Irrelevant Features in Tabular Data through Feature Selection**.

Core Study đã freeze, chạy đủ E1/E2 và archive tại `v1.0.0-core`. Branch phát triển `research/extended-study` được tạo từ frozen commit `13870772a8331aa8de53a7eae66f5e69f9083d40`. Chỉ lập kế hoạch cho A (dataset expansion), E3 (sample size) và E4 (feature budget). Đây là post-hoc follow-up.

## 1. Read and assess

Đọc đầy đủ `AGENTS.md`, `docs/EXTENSION_AGENT_RULES.md`, `docs/EXTENDED_STUDY_PLAN.md`, `docs/EXTENSION_PROTOCOL.md`, `docs/EXTENSION_VERIFICATION_CHECKLIST.md`. Đối chiếu `docs/EXPERIMENT_PROTOCOL.md`, `docs/IMPLEMENTATION_SPEC.md`, `docs/VERIFICATION_CHECKLIST.md`, `docs/IMPLEMENTATION_PLAN.md`, `DECISIONS.md`, `configs/experiment.yaml`, README và relevant code/tests.

Kiểm tra branch/HEAD, main/tag, working tree, local core artifacts và backup (read-only), environment hiện tại. Xác định có đủ core manifests, raw CSV/sidecars, selected-feature JSONs/rankings để reuse không; ghi rõ những gì chưa kiểm chứng. Không giả định rằng ZIP ở release đã được tải hoặc các filenames tự chứng minh provenance.

Review code cụ thể: `src/data.py` split manifests/ordered IDs and bundle loaders; `src/preprocessing.py` train-only fitting; `src/noise.py` ordered RNG pools; `src/feature_selection.py` ranking and random sampling; `src/models.py` training recipe; `src/config.py` identities/freeze/seed validation; `src/runner.py` matrix and storage; `src/storage.py`; `run_experiment.py`; `analyze_results.py`; tests. Nêu rõ các contracts nào reuse được và các điểm hardcoded E1/E2, tier, split, k, config, paths cần mở rộng.

## 2. Feasibility and scientific decisions

- A: hai fallbacks đã có trong frozen YAML; đề xuất preflight/tuning 2 datasets mới, D6 approval, giữ E1/E2, không chạy core 3 lần nữa.
- E3: kiểm tra kế hoạch nested subsets và anchor 10k theo row ID; noise bridge phải khớp core fingerprint, val/test pools, extra-row domain-separated stream. Không chỉ đổi train_cap hoặc dùng cùng RNG seed rồi giả định row noise bằng nhau. Đề xuất full-data validation-only benchmark và measured resource gate.
- E4: kiểm tra source full MDI ranking/importances, E2 selector seed và 50% anchors; slice ranking với correct input order; matched random control không mặc định nested; actual RF compute vs end-to-end cost.
- Giữ nguyên core artifact/config; đề xuất output isolation, read-only source map, namespace keys và scoped freeze manifest. Chú ý `--out` / analyzer defaults có thể trỏ core paths. Một split ID/dataset trong manifest cũ chưa biểu diễn E3 nhiều subsets; đề xuất giải pháp tối thiểu.
- Tính dry-run matrix bằng lý luận trong planning (không chạy training). Target +204 unique predictors (A96, B72, C36), +36 RF fits nếu reuse full ranking, +20 tuning max. Nêu fallback và counts thay đổi nếu reuse không chứng minh được. Không silently approve fallback.

## 3. Expected output

Tạo `docs/EXTENSION_IMPLEMENTATION_PLAN.md` với:

1. Repository assessment, exact branch/commit and evidence; core preservation assessment.
2. Module-by-module reuse/change map (path/function/contract), alternatives and recommended minimal architecture.
3. Scientific feasibility and conflicts register (source location, severity, consequence, options).
4. Proposed configuration, per-block output paths, manifest and row/subset/seed semantics, cell/execution identity, alias/reference schema, CLI examples (proposed only).
5. Exact proposed matrix/counts and reuse map; fallback costs; runtime assumptions clearly distinguished from measured core runtime.
6. Milestones X1–X5 (reorder only with justification), dependencies, files, tasks, acceptance criteria, tests and commands mapped to EV IDs. Identify what can be parallelized and what gates stop work.
7. Open decisions with recommended choice, trade-offs and what evidence is required. Explicit human approval for D6 policies, E3 design/benchmark, E4 reuse/fallback, compute, freeze/final scope.
8. Core regression and artifact-preservation strategy; integrated report/figures/handoff plan; limitations and post-hoc framing.

## 4. Hard constraints

**ANALYSIS & PLANNING ONLY.** Only new/updated file allowed: `docs/EXTENSION_IMPLEMENTATION_PLAN.md`. No source/config/test/decision edits, no package installation, no downloads, no training, no pilot/tuning/final test prediction, no generated results writes, no commit/push/merge. Read-only checks of code, Git refs and existing artifact metadata are allowed. Do not alter frozen main/tag/config/core results or user changes. No need to implement infrastructure before planning. If actual current branch/HEAD or artifacts differ from expected, report, do not reset or switch silently.

Dừng sau khi tạo kế hoạch, báo cáo tóm tắt và danh sách decisions cần Technical Lead phê duyệt. Không tự khởi động implementation.
