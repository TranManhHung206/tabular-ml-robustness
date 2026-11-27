# Extended Study Plan — v0.1 (proposed for planning)

**Đề tài chính thức:** Improving Neural Network Robustness to Irrelevant Features in Tabular Data through Feature Selection

**Ngày:** 27/11/2026 · CS114 ML · Technical Lead approval pending.

## 1. Bối cảnh và mục tiêu

Core Study (E1 clean pruning; E2 Gaussian IID noise robustness) đã hoàn thành theo báo cáo: 3 datasets, 3 repeats, 144 predictor fits, 36 RF fits, 180 logical rows, 1.331,43 giây wall-clock. Kết quả mean Delta_RF và Delta_Ranking dương ở 9/9 noisy cells. Failure cases: pol/N25 RF giữ tất cả 7 noise features; MiniBooNE/N100 RF loại hết noise; jannis/N100 còn nhiều residual noise. Đây là cơ sở đặt câu hỏi follow-up, không phải căn cứ loại bỏ kết quả bất lợi.

Core đã được lưu tại [Release v1.0.0-core](https://github.com/TranManhHung206/tabular-ml-robustness/releases/tag/v1.0.0-core). Frozen commit `13870772a8331aa8de53a7eae66f5e69f9083d40`, config `cfg_9a46b8673984`, SHA-256 ZIP `b80eda48f6c0b81b6432e80e33faa577e4daf11cf6a47916949f4200729f9924`. Không sửa core results, tag, config hoặc main. Extended Study là **post-hoc follow-up** được thiết kế sau khi xem Core Study test results; không tuyên bố preregistered hay independent confirmatory evidence trên holdouts cũ.

Mục tiêu: đánh giá khả năng khái quát giữa datasets, sensitivity với lượng training data và với feature budget. Không thêm model/selector/noise family, không tối ưu để thắng XGBoost, không thay tên đề tài.

## 2. Research questions & hypotheses

| ID | Câu hỏi | Giả thuyết làm việc, không phải acceptance criterion |
|---|---|---|
| RQ1 (A) | MLP nhạy cảm với irrelevant features hơn XGBoost trên các datasets bổ sung không? | MLP thường suy giảm nhiều hơn. |
| RQ2 (A) | RF selection có giảm suy giảm MLP trên datasets mới không? | Mean paired Delta_RF dương. |
| RQ3 (A) | RF ranking có lợi hơn random matched-k không? | Mean paired Delta_Ranking dương. |
| RQ4 (E3/B) | Training size ảnh hưởng thế nào đến degradation và lợi ích RF? | Nhiều dữ liệu có thể giảm degradation của MLP và thu hẹp Delta_RF; hướng tương tác chưa chắc chắn. |
| RQ5 (E4/C) | Lợi ích RF có nhạy với feature budget không? | Pruning quá mạnh có thể mất signal; pruning nhẹ có thể giữ noise. Không giả định 50% tối ưu. |

Phân tích thêm E1 clean pruning trên 2 datasets mới như secondary result. Không thêm RQ dựa trên test sau freeze mà không ghi rõ exploratory.

## 3. Experimental matrix

| Block | Dataset | Conditions / levels | Models | Repeats | New predictor fits | New RF fits |
|---|---|---|---|---:|---:|---:|
| A E1/E2 | eye_movements, house_16H | E1 N0; E2 N0/N25/N50/N100 | 4 core models | 3 | 96 | 24 |
| B E3 | MiniBooNE, jannis | 5k / 10k / full train; N0/N100 | 4 core models | 3 | 72 | 12 |
| C E4 | pol, MiniBooNE, jannis | N100; keep 25/50/75% total | RF + Random MLP; full MLP reference | 3 | 36 | 0* |
| Total extension | | | | | 204 | 36* |
| Core + extension | 5 unique datasets | E1/E2/E3/E4 | | | 348 | 72* |

A: 16 unique fits + 4 aliases per dataset/repeat = 96 new fits + 24 internal aliases = 120 logical rows. Up to 20 tuning fits (5 candidates × 2 model families × 2 datasets). E1/E2 integrated across five datasets: 240 unique predictors, 60 RF fits, 60 aliases, 300 logical rows.

B: only 5k and full are new. Each (dataset,size,seed) = 2 N0 predictors + 4 N100 predictors = 6 unique fits + 1 RF fit + 2 N0 aliases. 2 × 2 × 3 × 6 = 72. New logical rows = 96; 48 source logical rows from E2/10k; E3 view = 144 logical rows. The source rows include existing identity aliases (not new fits).

C: each (dataset,seed) has two new budgets × two selectors = 4 fits; 3 × 3 × 4 = 36. 18 source rows from E2/N100 at 50% and 9 full-feature MLP reference rows displayed separately (not E4 budget rows). 54 budget rows. *Reuse full RF ranking if verified; if unavailable, propose at most 9 additional RF ranking fits (one per dataset/seed), not one per budget. Reuse must be demonstrated, not assumed; revised budget required if a core anchor cannot be reused. Never count cross-view references as new independent runs.

Core tuning 30; extension tuning max 20; overall max 50. Counts exclude pilots, failed attempts and infrastructure tests. Report actual counts separately from logical end-to-end cost.

## 4. Priorities, milestones, fallback

| Milestone | Goal | Gate |
|---|---|---|
| X0 | Agent read-only feasibility / planning; identify risks, data availability, changes needed | Human approve implementation plan |
| X1 | Isolation, schema, core read-only artifact audit, regression tests; preflight A | D6-style policies approved individually |
| X2 | A validation-only tuning, matrix dry-run and pilot; E1/E2 on both new datasets after separate freeze/final authorization | A integrity audit |
| X3 | E3 nested subsets, row-aligned noise and validation-only full-data benchmark | Human approves runtime, exact subsets and protocol; freeze/final separately |
| X4 | E4 verified ranking reuse, budget-aware keys and validation-only smoke tests | Freeze/final separately |
| X5 | Integrated descriptive analysis, failure cases, tables, figures, artifact export | Review before PR/merge/release |

X2 is highest priority for additional unseen datasets; X4 may precede X3 if full-data runtime uncertain, but decision made using operational feasibility only. Core remains sufficient fallback. If time/resources become constrained, complete balanced blocks (A then C then B proposed), no seed/dataset dropped based on outcomes. Scope reduction explicitly approved and reported. Full sample-size benchmark on one predeclared dataset (MiniBooNE, seed 42, N0 MLP, validation-only; optionally RF N100 validation-only for selector cost) before estimating B. Do not change training protocol based on test metrics. Current core CPU 4 threads; no GPU/Kaggle unless separately approved. Core runtime is not a valid linear estimate of full-data costs.

## 5. Group deliverables

Technical Lead: code/verification/freeze/run orchestration; independent audit of core and extension; report implementation changes. Research Lead: update literature, motivation and methodology (including post-hoc design, sample size vs steps, oracle budget). Evaluation/Presentation Lead: prepare core slides now, extension figures and failure cases after final audit; keep main deck focused, E3/E4 or additional tables in appendix if presentation time tight. Do not wait for extension before finishing core report. No additional experiments at expense of rehearsal.

## 6. Evidence and scope

Reference sources: frozen [config](https://github.com/TranManhHung206/tabular-ml-robustness/blob/13870772a8331aa8de53a7eae66f5e69f9083d40/configs/experiment.yaml), [Core release](https://github.com/TranManhHung206/tabular-ml-robustness/releases/tag/v1.0.0-core), [INRIA numerical classification benchmark](https://huggingface.co/datasets/inria-soda/tabular-benchmark). Source metadata verified from GitHub read-only; no local execution or ZIP binary audit performed by author of this kit. Extension numbers are design targets, not observed results. See EXTENSION_PROTOCOL.md for mandatory proposals and decisions requiring approval, and EXTENSION_VERIFICATION_CHECKLIST.md for evidence gates.
