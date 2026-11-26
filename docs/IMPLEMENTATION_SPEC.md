# IMPLEMENTATION_SPEC — Đặc tả kỹ thuật

**Nguồn:** PROJECT_PLAN §6–7, EXPERIMENT_PROTOCOL P1–P8. Contract kỹ thuật đề xuất để agent phân tích repo và lập plan; tên hàm, dataclass, CLI có thể điều chỉnh khi có lý do và được duyệt. Không phải source code đã implement.

## I1. Kiến trúc tối giản

```text
repo/
├── AGENTS.md
├── docs/
│   ├── PROJECT_PLAN.md
│   ├── MASTER_CONTENT.md
│   ├── EXPERIMENT_PROTOCOL.md
│   ├── IMPLEMENTATION_SPEC.md
│   ├── VERIFICATION_CHECKLIST.md
│   └── IMPLEMENTATION_PLAN.md    # agent tạo ở planning phase
├── configs/experiment.yaml
├── data/README.md
├── src/
│   ├── data.py
│   ├── preprocessing.py
│   ├── noise.py
│   ├── feature_selection.py
│   ├── models.py
│   └── metrics.py
├── tests/                        # tập trung invariant khoa học
├── notebooks/
│   ├── exploration.ipynb         # tùy thời gian
│   └── kaggle_runner.ipynb
├── results/
│   ├── pilot/
│   ├── tuning/
│   ├── raw/
│   ├── selected_features/
│   ├── summary/
│   └── figures/
├── run_experiment.py
├── analyze_results.py
├── DECISIONS.md
├── requirements.txt
├── README.md
└── .gitignore
```

Dùng repo hiện hữu nếu có, không tạo skeleton song song. Không bắt buộc tạo tất cả folder ngay. Python modules đơn giản, NumPy/pandas/sklearn/XGBoost/PyTorch, YAML, matplotlib/seaborn; pytest đề xuất. Pin versions đã chạy được, tương thích local/Kaggle; không tùy tiện cài latest hoặc pin CUDA riêng nếu chưa khảo sát. Windows/WSL/Linux: dùng pathlib, đường dẫn CLI/config tương đối repo, UTF-8. Không Docker, API, database, orchestration, registry hay MLflow. Nếu runner quá dài, tách một module orchestration nhỏ có lý do.

## I2. Module contracts và data flow

Các chữ ký dưới đây là mô tả concept, không ép kiểu implementation. Tất cả training nhận arrays từ runner, không tự load/split/noise riêng.

| Module | Input | Output / trách nhiệm |
|---|---|---|
| data.py | dataset spec, split/subsample seeds, cap | load, preflight report, X/y và feature names, stable row IDs, split manifest |
| preprocessing.py | train/val (và test chỉ khi cần) | train-fitted transformer/imputer, transformed arrays giữ row/column order, d0 |
| noise.py | transformed arrays, d0, noise streams | N100 noise matrices từng split; condition lấy prefix, giữ labels, fingerprint |
| feature_selection.py | train X,y (RF) hoặc d,k,seed (random) | selected sorted indices, RF ranking/scores, selector time; transform mọi split bằng indices |
| models.py | train/val arrays, model config, device, model seed | fitted predictor/best checkpoint, validation scores/loss, runtime, epochs, params nếu áp dụng; API predict/score tách khỏi fit |
| metrics.py | y_true, predictions/scores hoặc paired rows | Accuracy, Macro-F1, optional AUC, drops, deltas, diagnostics |
| run_experiment.py | config, phase, dataset, repeat, device, tier | orchestration, tune/freeze gate, enumerate unique fits, artifacts, resume |
| analyze_results.py | frozen final success records + manifest | validated logical rows, aliases, missing report, summaries, figures |

Data bundle tối thiểu: dataset ID/version, row IDs/index arrays, X_train/y_train, X_val/y_val, X_test/y_test chỉ tiếp cận ở evaluation boundary, feature names, split_id, d0, dn/condition, seed metadata. Có thể dùng dataclass nhẹ hoặc dict với validation. Đề xuất tách `TrainingData` (train/val) khỏi final holdout để tránh lẫn quyền truy cập; pilot/tuning không gọi test predictor/evaluator. Transform test bằng object đã fit chỉ khi cần final, không fit lại. Test labels không vào model fitting/tuning/selector. Không dùng mask noise trong interface selector. Chỉ runner/diagnostics quản lý thông tin original/noise.

Validation shape: numeric finite features sau preprocessing, y encoded nhất quán, row counts khớp, d0>0, k trong [1,d], selected indices unique/bounds/order. Không silently sửa dữ liệu khi không đáp ứng protocol. Cache dataset, split, preprocessing nếu hữu ích; fingerprint cache theo dataset snapshot, split, preprocessing config; không tái dùng stale data.

RNG: derive stable seed theo purpose bằng SeedSequence hoặc deterministic mapping đã freeze, không Python hash(); log actual seed cho train/val/test noise streams, model, RF và random selector; không phụ thuộc run order. Dùng cùng transformed arrays và nested noise cho tất cả configs trong cell. MLP reuse code và hyperparameters, fresh model mỗi unique fit; restore best state bằng bản copy checkpoint, evaluation mode, no_grad; predictions từ best checkpoint. Không share fitted model qua điều kiện khác.

## I3. Configuration & lifecycle

`configs/experiment.yaml` đơn giản, validate trước khi run. Nhóm keys đề xuất (không điền giá trị chưa duyệt như frozen):

- `datasets`: canonical name, OpenML ID, expected type, optional snapshot/checksum; fallback/tier list.
- `split`: fractions, split/subsample seed, cap, duplicate/missing/constant policy.
- `preprocessing`: quantile settings, random state; `noise`: levels, distribution, stream derivation version.
- `selection`: E1/E2 policy, RF config, random policy; `seeds`: repeat list, purpose mapping.
- `models`: candidates và selected config theo dataset cho M1/M2, early-stopping, threshold, tuning tie-break.
- `evaluation`: metrics, label order/zero_division policy, phases; `execution`: device/threads, paths, tier, runtime metadata.
- Freeze manifest (JSON/YAML): config snapshot/digest, dataset/split fingerprints, approved tier/seed list, code commit/version, approval reference từ DECISIONS, frozen state. Chốt cách tạo/verify manifest, không dùng boolean tùy ý do agent set làm bằng chứng approval.

Đề xuất CLI an toàn: phase mặc định không mở test; final phải explicit, có frozen manifest và human authorization. Các lệnh dưới là target interface, chưa tồn tại:

```bash
python run_experiment.py --dataset pol --seed 42 --device cpu --pilot
python run_experiment.py --dataset pol --device cpu --tune
python run_experiment.py --dataset pol --seed 42 --device cpu --final --resume
python run_experiment.py --all --device cpu --final --resume
python analyze_results.py
```

Đây là guard kỹ thuật bổ sung so với ví dụ final command trong plan gốc (vốn không có `--final`), không đổi methodology. Agent đề xuất CLI chi tiết, gồm dry-run/list expected matrix, scope dataset/seed/tier, config path, output dir và validation errors. `--all` chỉ trong tier đã duyệt, không tự chạy. `--pilot` và `--tune` không kết hợp `--final`. Không có approval thật thì chỉ dừng trước final; không tự tạo freeze. Smoke synthetic data có thể dùng flags riêng hoặc test fixture; không ghi vào final.

## I4. Run identity, artifacts và resume

Hai cấp identity đề xuất:

1. Scientific cell key = experiment, dataset/snapshot, condition, model, repeat_seed, split_id, frozen protocol/config ID; logical aliases tham chiếu source tương ứng (P5).
2. Execution/run key = scientific cell + phase, code version/commit, environment ID, device/policy liên quan. Tạo deterministic serialization/digest, không dùng timestamp làm identity. Ghi attempt ID riêng nếu retry. Nếu dùng dirty tree, ghi dirty/digest và không coi như frozen commit; đề xuất chặn final dirty tree trừ approval có provenance.

Resume skip **chỉ** success đầy đủ, đúng execution key, schema và artifacts cần thiết; không skip failed/partial, run khác config/phase/commit/env. Atomic write temp rồi replace cùng filesystem; không mark success trước khi metrics và artifacts cần thiết hoàn tất. Failed attempt lưu status, error/traceback, retry không xóa provenance; không ghi đè raw success. Nếu có duplicate success của cùng scientific cell trên nhiều environments, analyzer phải báo conflict, dùng manifest/approval chọn một record; không tính hai independent observations. Không tự gộp kết quả CPU/GPU cho runtime.

Raw results theo từng run, pilot/tuning/final tách thư mục. Output schema tối thiểu từ plan §7.5:

```text
run_id,experiment,dataset,openml_id,model,condition,noise_ratio,
n_original_features,n_noise_features,n_selected_features,n_train,
repeat_seed,split_seed,subsample_seed,noise_seed,model_seed,selector_seed,split_id,
val_accuracy,val_macro_f1,test_accuracy,test_macro_f1,test_roc_auc,
selector_time,train_time,total_fit_time,epochs_run,best_epoch,n_params,
selected_original_count,selected_noise_count,config_id,git_commit,
environment_id,device,status,notes
```

Bổ sung engineering metadata đề xuất: phase, dataset snapshot ID, execution key/attempt ID, actual_noise_ratio, seed stream manifest, noise fingerprint, timestamps, error path, schema version; có thể lưu JSON sidecar thay vì nhồi CSV. `noise_ratio` danh nghĩa 0/0.25/0.5/1.0; counts cho phép derive actual. MLP/XGBoost all features có count đầy đủ; RF/random ghi diagnostics; NA nếu không áp dụng; selector_time=0 nếu thực sự không có selector; không thay NA bằng 0. `train_time` là predictor fit time. Pilot/tuning test fields NA hoặc không có, tuyệt đối không log metric test. Final rows cần đủ metrics bắt buộc, success chỉ khi mọi required artifacts hợp lệ.

Selected feature artifacts: run_id, feature order/names hoặc indices, RF ranking/importance nếu RF, selected indices, k, original/noise counts; link từ run. Environment JSON: CPU/GPU, RAM, Python/library versions, device, threads, OS nếu khả thi; cache/hash theo snapshot. Split manifest, configs, metadata, decisions và artifacts phải truy ngược được. Không commit data/cache/secrets; kết quả lớn có thể export riêng.

## I5. Analyzer và deliverables

- Chỉ đọc raw final success records khớp manifest; báo invalid/duplicate/missing cells theo expected matrix. Alias E2/N0 và E1/N0 theo P5, giữ `source_run_id` và `is_alias`; source thiếu thì logical row thiếu, không tự điền.
- Tính per-seed paired differences/drop trước mean ± sample SD, đếm n thật và matched coverage. Không nhập pilot/tuning vào final. Không tính alias là compute mới hoặc extra repeat. Tách E1/E2, runtime theo môi trường tương đương.
- Figure 1: E1 clean comparison 4 models; Figure 2: E2 noise curves per dataset, mean ± SD; Figure 3: selector counts/retention/rejection và optional expected random. Summary CSV: Accuracy, Macro-F1, drops, deltas, runtime, missing report. Figure labels rõ experiment, dataset, noise units, n; không vẽ số liệu giả như thật. Nếu có pilot chart, ghi validation-only và tách nơi lưu.
- README: setup, commands, config/freeze, rerun, artifacts, known limitations. DECISIONS: ngày, vấn đề, lựa chọn, rationale, trạng thái proposed/approved, approval, impact/rerun scope. Không tự ghi approved.

## I6. Local-first, Kaggle-ready

Local CPU debug và pilot. Benchmark CPU/GPU end-to-end cùng config; RF sklearn/QT CPU, MLP/XGBoost device tùy benchmark. Giới hạn thread/avoid oversubscription. Log runtime boundaries; CUDA sync. Kaggle notebook mỏng: clone/check out frozen commit hoặc attach source snapshot, install dependencies nếu cần, check device, restore results từ batch đã lưu, gọi CLI, export artifacts `/kaggle/working`. Không duplicate training logic. Public repo + Internet hoặc private repo qua Secrets/snapshot; không hardcode token. Quota và session limits phải xác nhận; không giả định GPU miễn phí luôn còn. Artifact transfer/merge giữ key, provenance; kiểm tra conflict khi resume giữa môi trường. Không cần Kaggle GPU để pass local smoke test.

## I7. Milestone gợi ý cho agent (không phải plan đã duyệt)

| Milestone | Outcome / gate |
|---|---|
| M0 Bootstrap | Repo/env/config contract, synthetic test fixture, runner skeleton |
| M1 Data | pol preflight, fixed split/subsample, train-only preprocessing |
| M2 Noise/selection | nested noise, RF and random, invariant tests |
| M3 Models | XGBoost/MLP validation fit, best-checkpoint restore |
| M4 Vertical slice | pol E2 N0/N100, 6 fits + 1 RF fit, validation export, runtime |
| M5 Automation | E1/E2, tuning, freeze gate, resume, logging, dry-run counts |
| M6 Analysis | aliases, paired metrics, missing report, figures |
| M7 Reproducibility | README, Kaggle runner, verification; separate authorized final batch |

M0–M4 hướng đến ngày 1, có thể gom milestone nếu vẫn có verification gates. M5–M7 triển khai theo sprint, không trì hoãn pilot để hoàn thiện infrastructure. Day 2 freeze, Day 3 seed đầu, Day 4 repeats, Day 5 analysis, Day 6–7 report/rehearsal. Agent phải thích ứng repo thật, không tự coi milestones là xong hoặc tự mở final.
