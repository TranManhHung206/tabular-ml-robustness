# EXPERIMENT_PROTOCOL — Đặc tả thực nghiệm

**Nguồn:** `PROJECT_PLAN.md` §0–4, §6–7, §10–11 và `MASTER_CONTENT.md` §5–9. Đây là bản cô đọng để implementation, giữ nguyên scope đã thống nhất trong cuộc trao đổi. Những giá trị ghi “đề xuất” cần Technical Lead freeze sau preflight/pilot. Không có kết quả thực nghiệm nào được xác nhận.

## P1. Scope, mục tiêu và model IDs

Tên đăng ký: **Improving Neural Network Robustness to Irrelevant Features in Tabular Data through Feature Selection**. Mục tiêu là PoC mở rộng Finding 2 của Grinsztajn et al. (NeurIPS 2022), không claim thuật toán mới hoặc tái hiện toàn bộ benchmark. RQ1: độ nhạy MLP so với XGBoost; RQ2: RF selection giúp performance/robustness không; RQ3: RF ranking so với random matched-k; RQ4: retention, rejection và compute. H1–H4 là giả thuyết, không phải kết luận.

| ID | Tên trong báo cáo | Canonical ID đề xuất | Predictor/selection |
|---|---|---|---|
| M1 | XGBoost | `xgboost` | XGBoost, tất cả feature |
| M2 | MLP | `mlp` | MLP, tất cả feature |
| M3 | RF-Filter MLP | `rf_filter` | RF MDI Top-k, rồi MLP |
| M4 | Random-Selection MLP | `random_selection` | Uniform random k, rồi MLP |

Không thêm model, Gated-MLP, rotation, ADTM chính, dataset thứ tư. RF selection là model-based selection. `Improving` trong tên là mục tiêu chứ không phải kết luận.

## P2. Dataset và dữ liệu cố định

| Dataset | OpenML ID đề xuất | Samples tham chiếu | Features tham chiếu |
|---|---:|---:|---:|
| pol | 44122 | 10082 | 26 |
| MiniBooNE | 44128 | 72998 | 50 |
| jannis | 45021 | 57580 | 54 |

Dùng transformed numerical classification benchmark. ID/số liệu trên lấy từ plan, chưa xác minh bằng tải thật. Preflight xác nhận ID, version, source, checksum nếu có, schema/feature order, target, class count/distribution, numeric types, missing/duplicates/constants, sample count. Không tự đoán target hay dùng raw Kaggle/UCI thay thế. Dự phòng `eye_movements` 44130, `house_16H` 44123, hoặc benchmark numerical classification khác; phải duyệt trước test. Binary classification là thiết lập dự kiến; nếu multiclass/schema lệch, báo blocker/đề xuất thay thế. Không cân bằng lớp hay bỏ cột/mẫu tùy tiện. Chính sách duplicate xuyên split, missing, constant columns, target mapping phải được xác nhận; nếu impute thì chỉ fit train. Không dùng test scores để chọn dataset.

- Stratified 70/15/15; lưu indices thực tế theo row identity ổn định. Train cap 10.000, stratified subsample cố định từ train khi vượt cap; phần bỏ ra không nhập lại val/test. Lưu full split và train subsample, ID/checksum. Dùng cùng indices cho mọi model, condition, repeats.
- Đề xuất split_seed=42, subsample_seed=43, repeat_seeds=[42,21,84]. Một fixed split; repeats thay đổi noise/model/selection, không phải independent data splits.
- Preprocessing: fit `QuantileTransformer(output_distribution='normal')` trên training subsample; đề xuất n_quantiles=min(1000,n_train), random_state cố định. Transform train/val/test bằng cùng object; dùng transformed space cho cả XGBoost, RF, MLP. Nếu cần impute, fit train trước QT. Không refit theo noise/model. `d0` là số original features sau preprocessing; giữ tên/thứ tự cột để audit.

## P3. RNG và Nested Gaussian Noise

Derive streams deterministic từ dataset/repeat và purpose (noise theo split, MLP, XGBoost, RF, random selector); mapping cụ thể cần freeze và log. Không dùng `hash()` phụ thuộc process. RNG không phụ thuộc thứ tự chạy matrix. Cùng model seed cho các biến thể MLP trong cùng repeat là đề xuất pairing; không claim identical initialization khi shape khác nhau. Dùng split/subsample/preprocessing cố định.

Sinh noise IID N(0,1) sau transformation, độc lập với X và y theo cơ chế sinh. Với mỗi dataset/repeat, mỗi split có RNG stream riêng và matrix N100 kích thước n_split × d0. N0 không thêm; N25/N50 dùng prefix cột của chính matrix đó. Append noise sau original, giữ labels và input order. Mọi model trong cùng dataset/condition/repeat dùng cùng arrays (hoặc hash/reconstruction tương đương). Không tính tương quan mẫu phải bằng đúng 0. Không đưa original/noise mask, tên cột gợi ý noise hay nhãn test cho selector; mask chỉ phục vụ diagnostics sau selection.

| Condition | dn | Noise ratio danh nghĩa |
|---|---:|---:|
| N0 | 0 | 0 |
| N25 | ceil(d0/4) | 0.25 |
| N50 | ceil(d0/2) | 0.50 |
| N100 | d0 | 1.00 |

Noise ratio theo original feature count, không phải tỷ lệ trong tổng features. Lưu actual dn/d0 (có làm tròn) riêng hoặc derive từ counts. Ví dụ d0=26 → 0,7,13,26; tổng 26,33,39,52.

## P4. Model và selector contracts

- XGBoost classifier; tune tối đa 5 ứng viên/model/dataset trên clean train/val. Dùng config khóa cho toàn noise levels. CPU mặc định pilot; device/threads log.
- PyTorch MLP: 1–2 hidden layers, ReLU, Adam, binary logits + BCEWithLogitsLoss nếu binary; probability sigmoid và threshold cố định (0.5 là đề xuất cần freeze); target encoding train-compatible. Early stopping theo validation loss, restore best checkpoint. Tune theo validation Accuracy. Kiến trúc ẩn, optimizer, LR, batch size, max epochs, patience, dropout giống nhau cho M2/M3/M4 theo dataset. Input dimensions/parameter count và actual epochs có thể khác. Không tự thay loss/threshold/tuning dựa trên test.
- RF: RandomForestClassifier fit chỉ X_train,y_train; MDI `feature_importances_`, descending sort, tie-break theo index tăng dần. Top-k rồi sort selected indices tăng dần theo input order. Apply đúng indices cho val/test. Đề xuất n_estimators=300, giới hạn threads; pilot đo rồi freeze. Log ranking, scores, selected indices, runtime. Không chọn theo noise identity.
- Random: uniform sampling without replacement đúng k; chỉ nhận input dimension, k, seed (không nhận labels/mask). Sort indices theo input order, apply giống RF. Cùng MLP config và k với RF. Random expectation là sanity reference, không phải yêu cầu mỗi seed phải bằng kỳ vọng.

## P5. Ma trận E1/E2 và unique fits

| Experiment | Condition | M1/M2 input | M3/M4 input | Fit thực tế / dataset/repeat |
|---|---|---|---|---:|
| E2 | N0 | d0 | identity d0, alias M2 | 2 |
| E2 | N25 | d0+dn | k=d0 | 4 |
| E2 | N50 | d0+dn | k=d0 | 4 |
| E2 | N100 | d0+dn | k=d0 | 4 |
| E1 | N0 | alias M1/M2 từ E2/N0 | k=ceil(0.7*d0) | 2 bổ sung |

E2 dùng k=d0 ở mọi noise level; E1 là clean pruning riêng. Tuyệt đối không dùng E1/M3 hoặc M4 làm mốc degradation E2. k=d0 là oracle-informed count, không phải biết feature nào là noise, không claim adaptive k. Nếu k bằng d0 ở E1 vì dataset quá ít chiều, báo và duyệt xử lý trước test; ngân sách dự kiến giả định các shortlist thông thường.

**Alias:** E2/N0 M3, M4 tham chiếu M2; E1/N0 M1, M2 tham chiếu E2/N0 tương ứng. Không fit RF/MLP thừa, giữ input order/config/seed/split giống nhau. Analyzer tạo logical rows có `is_alias`, `source_run_id`; không thêm vào raw predictor fits hay số independent observations, không đếm runtime alias thành chi phí compute bổ sung. Logical identity selection có k=d0, selected original=d0, selected noise=0, rejection NA; selector time 0 nếu báo thời gian thực thi identity, predictor runtime kế thừa và phải gắn nhãn. Không alias giữa phases, dataset/split/repeat/config hoặc môi trường không tương thích. Nếu source thiếu, báo missing, không giả số.

- Mỗi dataset/repeat: 14 E2 + 2 E1 = 16 unique predictor fits, 4 RF fits. 20 logical result rows gồm 4 alias (E1 4 + E2 16).
- Tier 1: 1×16×1=16; Tier 2: 2×16×3=96; Tier 3: 3×16×3=144. Tier 3 có 180 logical rows, 36 alias, tối đa 30 tuning predictor fits và 36 RF selector fits → 210 fits dự kiến ngoài pilot/debug. Tuning không thêm vào final table. Các con số là ngân sách thiết kế, không phải kết quả.
- Pilot ngày 1: pol, 1 seed, E2/N0 + N100 → 6 predictor fits (2+4) và 1 RF fit; chỉ validation; E1 optional. Không nhầm pilot với Tier 1 final.
- Tier 2 ưu tiên pol + một dataset high-dimensional chọn theo preflight/runtime trước test. Không bỏ random control hoặc paired protocol. Giảm tuning trước khi giảm repeat; nếu thiếu seed báo đúng coverage.

## P6. Pilot, tuning, freeze, final

1. Pilot: chỉ train/validation; không gọi test prediction/metric, không log/hiển thị test scores. Có thể tạo split indices trước nhưng không dùng test để chọn pipeline. Synthetic fixture cho unit tests không phải test set thật.
2. Tuning M1/M2 clean: tối đa 5 ứng viên/model/dataset; validation Accuracy primary, tie-break và tuning seed phải chốt trước. Validation loss điều khiển MLP early stopping; khác với tiêu chí chọn hyperparameters. Không tune theo noise level hay riêng M3/M4.
3. Freeze dataset/split/subsample/preprocessing, config, seed derivation/list, k/noise, metric policy, thresholds, tier, runtime environment và commit. Ghi quyết định được duyệt. Agent không tự phê duyệt.
4. Chỉ sau freeze và lệnh final rõ ràng mới evaluate test. Chạy seed đầu đủ matrix theo tier, rồi repeats; save từng success/failed. Không chọn lại phương pháp khi test score bất lợi. Nếu bug ảnh hưởng validity, ghi incident, phạm vi rerun và xin duyệt; giữ provenance, đánh dấu invalid thay vì ghi đè. Không trộn phase/tier khác config.

## P7. Metrics và aggregation

Accuracy primary, Macro-F1 secondary; lưu [0,1]. ROC-AUC optional từ score/probability, không hard labels; NA nếu không áp dụng. Freeze label order, threshold, zero_division policy. Với E2, match N0 của cùng model (identity alias với MLP nếu M3/M4), dataset, repeat, split, frozen protocol; tính theo seed trước aggregate.

- Absolute drop (pp) = 100*(Acc_N0-Acc_Nx); Relative drop (%) = 100*(Acc_N0-Acc_Nx)/Acc_N0; NA nếu mẫu số 0. Giữ drop âm.
- Delta_RF (pp) = 100*(Acc_RF-Acc_MLP); Delta_Ranking (pp) = 100*(Acc_RF-Acc_Random), match experiment/condition/dataset/repeat/split/config. Có thể báo E1 riêng, không trộn với E2.
- Retention = selected_original/d0; Rejection = (dn-selected_noise)/dn; NA nếu dn=0. Chỉ diagnostic từ selected indices sau selection. Với E2 k=d0: original bị bỏ = noise được giữ. Original không đồng nghĩa informative.
- Expected random retention = k/(d0+dn); rejection = 1-k/(d0+dn) (rejection NA tại dn=0). Dùng actual dn, không yêu cầu observed equals expectation.
- Mean ± sample SD (ddof=1) trên repeats hợp lệ; SD NA nếu n=1; báo n và missing/failed. Paired aggregate chỉ dùng matched pairs, báo coverage; không tính significance mạnh từ 3 seeds. Không gộp samples tùy tiện giữa datasets.
- Selector time, predictor fit time, total fit = selector+predictor (không gồm tải/preprocessing); seconds. Ghi boundary, hardware/device/thread policy, synchronize CUDA trước/sau đo. So sánh runtime chỉ trong môi trường tương đương, không trộn laptop CPU và Kaggle GPU.

## P8. Các quyết định phải xác nhận trước freeze

ID/schema/target thực, duplicate/missing/constants policy, split rounding và mapping, seed derivation/preprocessing seed, QT n_quantiles và subsampling nếu liên quan, candidate configs/tuning seed/tie-break, MLP architecture/LR/batch/patience/epoch/dropout/threshold, RF config/threads, metric edge cases, library versions, benchmark environment, tier/dataset fallback. Không biến các defaults đề xuất thành frozen config chỉ vì agent thấy hợp lý. Quyết định có thể được đề xuất trong plan, nhưng cần phê duyệt trước khi chạy final.

**Ghi chú nguồn:** PROJECT_PLAN dẫn Figure 5 chưa ghi version; MASTER_CONTENT §3.3 phân biệt Figure 4 (NeurIPS) và Figure 5 (arXiv v1). Đây là việc Research Lead kiểm tra trước slide, không ảnh hưởng code. Không tự sửa tài liệu nguồn trong planning.
