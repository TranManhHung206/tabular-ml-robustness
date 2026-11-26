# KẾ HOẠCH TRIỂN KHAI ĐỒ ÁN MACHINE LEARNING – SPRINT 7 NGÀY

**Bản cập nhật:** 26/11/2026 – đề xuất thống nhất nhóm trước khi triển khai  
**Đề tài (tên chính thức đã đăng ký):** Improving Neural Network Robustness to Irrelevant Features in Tabular Data through Feature Selection  
**Paper nền tảng:** *Why do tree-based models still outperform deep learning on tabular data?* – Grinsztajn, Oyallon & Varoquaux, NeurIPS 2022, Datasets and Benchmarks Track.  
**Hướng đồ án:** Hướng 2 – Tối ưu/cải tiến một nghiên cứu đã công bố tại hội nghị lớn.  
**Quy mô:** 3 thành viên; 1 Technical & Experiment Lead + 2 Research/Content Leads.  
**Thời gian:** 7 ngày.  
**Thuyết trình:** 12–13 phút, tính cả chuyển tiếp; giới hạn dưới 15 phút.  
**Chiến lược triển khai:** Solo implementation, collaborative research; Local-first, Kaggle-ready.

---

## 0. QUYẾT ĐỊNH PHẠM VI – THỐNG NHẤT TRƯỚC KHI CODE

### 0.1. Mục tiêu và đóng góp

Hoàn thành một controlled empirical study/PoC mở rộng **Finding 2: Uninformative features affect more MLP-like NNs** của paper gốc. Không tái hiện toàn bộ benchmark của tác giả.

Paper gốc đã nghiên cứu việc loại feature theo RF importance và thêm feature nhiễu (Section 5.3, Figure 5 và Appendix A.4.2). Vì vậy nhóm không claim phát minh feature selection hoặc noise injection. Đóng góp của đồ án là kết hợp hai ý tưởng thành một thí nghiệm noise-removal có đối chứng: đánh giá RF-based feature selection trước MLP sau khi bơm nhiễu, so với giảm chiều ngẫu nhiên, kèm phân tích chi phí và failure cases. Đây là cải tiến thực nghiệm trong phạm vi môn học, không phải thuật toán mới được chứng minh vượt trội.

- Giữ paper NeurIPS 2022 làm nền tảng; tập trung vào Finding 2.
- Bốn cấu hình model: XGBoost, MLP, RF-Filter MLP, Random-Selection MLP.
- Tách clean feature selection (E1) khỏi noise robustness (E2).
- Tất cả model dùng chung split và noise realization; các MLP dùng chung hidden architecture và training protocol.
- Không giả định RF-Filter MLP chắc chắn cải thiện hiệu suất. Tên đề tài chính thức thể hiện mục tiêu nghiên cứu, không phải kết luận đã được chứng minh.

### 0.2. Những gì bỏ khỏi phạm vi chính

- Bỏ Gated-MLP: L1 trên logit `w` không trực tiếp đóng `sigmoid(w)` vì `sigmoid(0) = 0.5`; hướng này cần cơ chế regularization và ablation riêng.
- Không claim xử lý Finding 1 (overly smooth solutions) hoặc Finding 3 (rotation invariance); chỉ giới thiệu chúng khi tóm tắt paper.
- Không tuning riêng ở từng noise level hoặc chạy random search quy mô lớn.
- Không dùng ADTM làm metric chính; chỉ bổ sung nếu thực sự cần và triển khai đúng.
- Không xây dựng framework training phức tạp, web app, API, database hay hệ thống tracking bên ngoài.

### 0.3. Ma trận mô hình

| ID | Model | Vai trò |
|---|---|---|
| M1 | XGBoost | Tree-based benchmark |
| M2 | MLP | Neural baseline |
| M3 | RF-Filter MLP | RF-based/model-based feature selection rồi huấn luyện MLP |
| M4 | Random-Selection MLP | Đối chứng chọn ngẫu nhiên cùng số feature với M3 |

Tên `RF-Filter MLP` được giữ để tiện trình bày, nhưng về thuật ngữ đây là model-based feature selection, không phải filter thuần túy độc lập với mô hình.

### 0.4. Quy mô và ngân sách thực nghiệm

- 3 dataset, 4 noise conditions (N0, N25, N50, N100), 3 repeated seeds.
- E2: N0 chỉ cần chạy XGBoost và MLP; RF/Random ở N0 giữ toàn bộ `d0` feature, tái sử dụng kết quả MLP nếu đúng input order và toàn bộ training configuration. Ba noisy conditions chạy đủ 4 model.
- E1: tái sử dụng XGBoost và MLP từ E2/N0; chạy thêm RF/Random giữ 70% feature.

| Hạng mục | Số lượt fit dự kiến |
|---|---:|
| E2: 3 × (2 + 3 × 4) × 3 | 126 |
| E1 bổ sung: 3 × 2 × 3 | 18 |
| Tổng final predictor fits (không tính alias) | **144** |
| Tuning XGBoost/MLP: tối đa 3 × 2 × 5 | 30 |
| RF selector fits: 3 × (1 clean + 3 noisy) × 3 | 36 |
| Tổng model/selector fits dự kiến | **210** |

Các số trên chưa tính pilot/debug và giả định không chạy lại các baseline trùng nhau. Báo cáo rõ alias trong summary E2/N0; không coi chúng là independent runs. Không mở rộng scope trước khi hoàn thành ma trận chính.

---

## 1. MỤC TIÊU, RESEARCH QUESTIONS VÀ GIẢ THUYẾT

### 1.1. Research Questions

- **RQ1:** Khi tăng số lượng synthetic irrelevant features, MLP suy giảm như thế nào so với XGBoost?
- **RQ2:** RF-based feature selection có cải thiện hiệu suất và giảm degradation của MLP dưới noise không?
- **RQ3:** RF ranking có tốt hơn chọn ngẫu nhiên cùng số feature không?
- **RQ4 (phụ):** RF selector loại được bao nhiêu synthetic noise features, giữ lại bao nhiêu original features, và tốn bao nhiêu compute?

E1 bổ sung ngữ cảnh: việc loại bớt feature trên clean data có làm mất thông tin hữu ích hay không?

### 1.2. Giả thuyết

- H1: Khi noise tăng, MLP có xu hướng suy giảm; mức suy giảm có thể lớn hơn XGBoost.
- H2: RF-Filter MLP có degradation thấp hơn hoặc hiệu suất noisy cao hơn MLP.
- H3: RF-Filter MLP tốt hơn Random-Selection MLP nhờ ranking sử dụng training labels.
- H4: RF selector loại được một phần đáng kể noise, nhưng có thể loại nhầm original features.

Đây là giả thuyết, không phải kết quả dự kiến chắc chắn. Nếu không được ủng hộ, báo cáo trung thực và phân tích giới hạn.

---

## 2. DATASET VÀ DATA PROTOCOL

### 2.1. Nguồn và shortlist

Ưu tiên transformed numerical classification datasets từ benchmark của paper, không tự tải bản thô rồi lặp lại preprocessing gốc. Paper preprint liệt kê benchmark ID 298; OpenML cũng có numerical classification suite ID 337 được cập nhật. Dùng dataset ID cụ thể, đối chiếu nguồn hiện hành, không suy diễn hai suite có thành phần giống nhau.

| Dataset | Samples tham chiếu | Features tham chiếu | OpenML transformed ID |
|---|---:|---:|---:|
| `pol` | 10.082 | 26 | [44122](https://www.openml.org/d/44122) |
| `MiniBooNE` | 72.998 | 50 | [44128](https://www.openml.org/d/44128) |
| `jannis` | 57.580 | 54 | [45021](https://www.openml.org/d/45021) |

Nguồn bảng: [INRIA SODA – Tabular Benchmark](https://huggingface.co/datasets/inria-soda/tabular-benchmark). Bản preprint cũ ghi jannis 44131; data card hiện tại ghi 45021, nên ưu tiên ID cập nhật. Các số liệu này là metadata tham chiếu, chưa phải kết quả tải dữ liệu thực tế. Technical Lead phải xác nhận schema, target và ID trước khi freeze.

Dataset dự phòng: `eye_movements` (44130, 20 features), `house_16H` (44123, 16 features), hoặc numerical classification dataset khác từ benchmark. Nếu thay dataset, ghi rõ lý do trước khi đánh giá test; không thay vì kết quả không ủng hộ giả thuyết.

### 2.2. Preflight check

- Dataset name, ID, source, version/checksum (nếu có), sample count, numeric feature count, class count/distribution và target encoding.
- Missing values, duplicates, constant columns; ghi nhận và xử lý theo một quy tắc thống nhất. Nếu có duplicate rows giữa các split có nguy cơ leakage, kiểm tra và xử lý trước khi freeze.
- Xác nhận binary classification; nếu có multiclass ngoài dự kiến, chọn dataset dự phòng hoặc điều chỉnh loss/output/metrics một cách nhất quán trước khi chạy.
- Không tự ý cân bằng lớp hoặc preprocessing lại dataset đã được transformed mà không ghi lý do.

### 2.3. Split và training sample budget

- Stratified Train/Validation/Test = 70/15/15 trên từng dataset; lưu split indices.
- Nếu train vượt 10.000 samples, lấy stratified subsample cố định 10.000 từ train, giữ nguyên validation/test; không đưa phần train bị loại vào test.
- Dùng đúng cùng train subsample cho toàn bộ models, conditions và seeds. Đây là thiết lập gần với training budget medium-sized của paper, không phải tái hiện chính xác split của tác giả.
- Một split cố định cho mỗi dataset; ba repeated seeds thay đổi model initialization, noise và selection randomness, không phải ba independent data splits.
- Quy tắc seed đề xuất: `split_seed=42`, `subsample_seed=43`, `repeat_seeds=[42, 21, 84]`; derive seed riêng cho noise, MLP, XGBoost, RF và random selection bằng các offset cố định hoặc SeedSequence, lưu lại trong config. Không dùng Python hash không ổn định làm seed.
- Không dùng test set cho tuning, feature ranking, chọn k hay quyết định dừng/mở rộng model.

### 2.4. Preprocessing và leakage

Pipeline thống nhất:

`Load/validate → split → cap train → fit QuantileTransformer trên train → transform train/val/test → noise injection → model/selector → evaluation`.

Dùng `QuantileTransformer(output_distribution="normal")`, `n_quantiles=min(1000, n_train)` (đề xuất), random state cố định, fit trên training subsample. Áp dụng cùng transformed feature space cho toàn bộ model, kể cả XGBoost/RF, để tránh khác biệt do noise scale. Nếu phát hiện missing values cần impute, fit imputer trên train trước transformer; ghi quyết định. Không fit lại transformer theo noise level; noise sinh trực tiếp trong transformed space. Không dùng mask original/noise như input cho model hay selector.

---

## 3. MÔ HÌNH, FEATURE SELECTION VÀ NOISE INJECTION

### 3.1. XGBoost

- XGBoost classifier đại diện tree-based models.
- Tuning tối đa 5 cấu hình trên clean validation cho từng dataset; khóa hyperparameters và giữ nguyên ở mọi noise level.
- CPU là mặc định cho pilot; GPU chỉ cân nhắc sau benchmark. Lưu version, device, thread count, seed và tham số.

### 3.2. MLP

- Chọn PyTorch; một training implementation duy nhất cho M2/M3/M4.
- 1–2 hidden layers, ReLU, Adam, binary output (logits và `BCEWithLogitsLoss` nếu binary), dropout nhỏ hoặc không dropout.
- Dùng validation loss cho early stopping; restore best checkpoint. Chọn hyperparameters theo validation Accuracy (primary metric), ghi rõ tie-breaking trước khi chạy.
- Các MLP dùng cùng hidden layer sizes, learning rate, batch size, max epochs, patience, dropout và protocol; input dimension khác nhau nên số parameter có thể khác nhau. Cùng max budget không đồng nghĩa cùng actual epochs hoặc runtime.
- Lưu số epochs, best epoch, parameter count nếu khả thi; set seeds rõ ràng và ghi giới hạn determinism giữa CPU/GPU.

### 3.3. RF-Filter MLP

`X_train, y_train → fit RandomForestClassifier → MDI importance → Top-k indices → chọn cột train/val/test → MLP`.

- Selector chỉ fit trên train; dùng `feature_importances_` (Mean Decrease in Impurity). Cấu hình đề xuất `n_estimators=300`, seed cố định theo repeat, thread count được giới hạn; pilot đo runtime rồi freeze, không tune theo test.
- Xếp hạng giảm dần; tie-breaking xác định theo index. Sau khi chọn Top-k, sắp selected indices theo input order để tránh confound do đổi thứ tự feature.
- E1 giữ `k = ceil(0.7 × d0)`; E2 giữ **`k = d0` ở mọi noise level, kể cả N0**. N0 dùng identity selection, bỏ qua việc fit RF không cần thiết.
- Lưu ranking, selected indices, selected original/noise counts, selector time và MLP fit time.
- MDI có thể thiên lệch về continuous/high-cardinality features, đặc biệt Gaussian noise; tương quan feature cũng có thể ảnh hưởng ranking. Permutation Importance là extension, không bắt buộc.
- `k=d0` là oracle-informed feature budget: biết số chiều gốc từ thiết kế synthetic experiment, không biết danh tính noise khi ranking. Không phải test leakage nhưng giới hạn applicability; không claim tự tìm số feature tối ưu ở dữ liệu thực tế.

### 3.4. Random-Selection MLP

- Uniform sampling không hoàn lại đúng `k` cột; không dùng nhãn hoặc mask noise. Seed riêng, lưu selected indices và sắp lại theo input order.
- Cùng số chiều, hidden architecture, training protocol với RF-Filter MLP.
- E2/N0 dùng identity selection giống MLP baseline.
- Đối chứng giúp phân biệt lợi ích RF ranking với giảm số chiều ngẫu nhiên; không tự chứng minh RF là phương pháp selection tối ưu.

### 3.5. Nested Gaussian Noise Injection

Ký hiệu `d0`: số original features sau preprocessing; `dn`: số cột noise.

| Condition | `dn` | Tổng số feature trước selection |
|---|---:|---:|
| N0 | 0 | `d0` |
| N25 | `ceil(0.25 × d0)` | `d0 + dn` |
| N50 | `ceil(0.50 × d0)` | `d0 + dn` |
| N100 | `d0` | `2 × d0` |

- Với mỗi dataset/repeat seed, tạo một noise matrix N100 gồm `d0` cột IID `N(0,1)` cho từng split; train/validation/test dùng các RNG streams độc lập.
- N25 lấy các cột đầu tiên, N50 lấy prefix lớn hơn, N100 lấy toàn bộ. N0 không thêm cột. Như vậy các levels là nested, không thay noise realization khi tăng số chiều.
- Noise độc lập với target và original features theo quy trình sinh; không thay nhãn. Tương quan mẫu ngẫu nhiên nhỏ vẫn có thể xảy ra.
- Cùng noisy arrays cho mọi model trong một dataset/condition/repeat. Lưu config/seed và kiểm tra prefix equality, shape, labels.
- Mask original/noise chỉ dùng cho evaluation diagnostics, không cung cấp cho selectors.

---

## 4. EXPERIMENTAL DESIGN VÀ EVALUATION

### 4.1. E1 – Clean Feature Selection

Mục tiêu: đánh giá tác động của việc loại bớt feature khi chưa có synthetic noise.

| Model | Input features |
|---|---|
| XGBoost | `d0` |
| MLP | `d0` |
| RF-Filter MLP | RF Top-`ceil(0.7 × d0)` |
| Random-Selection MLP | Random `ceil(0.7 × d0)` |

E1 là experiment riêng; không lấy clean RF/Random 70% làm mốc degradation của E2.

### 4.2. E2 – Noise Robustness Stress Test

| Condition | XGBoost | MLP | RF-Filter MLP | Random-Selection MLP |
|---|---|---|---|---|
| N0 | `d0` | `d0` | `d0` (identity) | `d0` (identity) |
| N25/N50/N100 | `d0+dn` | `d0+dn` | RF Top-`d0` | Random `d0` |

Tại N0, M3/M4 dùng lại kết quả M2 cùng seed nếu mọi điều kiện giống nhau; không tính là independent observations. E2 giữ fixed selection budget nên không trộn ảnh hưởng tăng `k` với tăng noise.

### 4.3. Tuning và final evaluation

1. Pilot trên `pol`, 1 seed, N0/N100. Chỉ dùng validation metrics để debug và ra quyết định; chưa mở test results.
2. Tuning XGBoost và MLP trên clean train/validation, tối đa 5 cấu hình ứng viên/model/dataset. Chốt Accuracy làm primary metric; Macro-F1 là secondary predictive metric (đặc biệt hữu ích khi mất cân bằng).
3. Khóa dataset, split, preprocessing, model/selector config, seed list, metrics, noise generator, k policy. Ghi `DECISIONS.md` và config ID/Git commit.
4. Chạy toàn bộ ma trận với seed đầu tiên, rồi bổ sung hai seeds còn lại. Test chỉ được đánh giá theo protocol đã freeze. Không đổi phương pháp vì test score bất lợi; nếu phải sửa bug ảnh hưởng kết quả, ghi rõ và chạy lại các cấu hình liên quan.
5. Nếu tuning quá tốn thời gian, giảm số cấu hình hoặc dùng default có cơ sở trước khi mở test; nêu limitation.

### 4.4. Metrics và paired comparisons

**Predictive metrics:** Accuracy (primary), Macro-F1 (secondary), ROC-AUC nếu phù hợp với target và probability. Báo cáo theo từng dataset/condition/model; không gộp đơn giản các samples khác dataset.

**Robustness metrics:**

- Absolute drop (percentage points): `100 × (Accuracy_N0 − Accuracy_Nx)` nếu Accuracy lưu trong [0,1].
- Relative degradation (%): `100 × (Accuracy_N0 − Accuracy_Nx) / Accuracy_N0` (NA nếu mẫu số bằng 0).
- `Delta_RF (pp) = 100 × (Accuracy_RF-MLP − Accuracy_MLP)`.
- `Delta_Ranking (pp) = 100 × (Accuracy_RF-MLP − Accuracy_Random-MLP)`.

Tính degradation và paired differences theo cùng dataset/condition/repeat seed trước khi aggregate. Nếu degradation âm, hiệu suất đã tăng; giữ nguyên dấu. Có thể tính tương tự với Macro-F1 nếu báo cáo rõ.

**Selector diagnostics:**

- Original feature retention rate = selected original / `d0`.
- Noise rejection rate = (total noise − selected noise) / `dn`; NA tại N0/E1.
- Với uniform Random Selection, kỳ vọng retention = `k/(d0+dn)`, rejection = `1−k/(d0+dn)`.

| Noise | Retention kỳ vọng (xấp xỉ) | Rejection kỳ vọng (xấp xỉ) |
|---|---:|---:|
| N25 | 80% | 20% |
| N50 | 66,7% | 33,3% |
| N100 | 50% | 50% |

Dùng công thức chính xác với `ceil()` để kiểm tra từng dataset; 3 seeds có thể dao động đáng kể. Original feature không đồng nghĩa informative feature. Với E2 giữ đúng `d0`, số original bị loại bằng số noise được giữ; hai tỷ lệ có liên hệ toán học, không coi là hai bằng chứng độc lập.

**Compute metrics:** selector time, predictor fit time, total fit time = selector + predictor (quy định rõ không gồm tải/preprocessing; có thể log riêng end-to-end time). Đo trên cùng hardware/device/thread policy khi so sánh runtime; nếu dùng CUDA, synchronize trước/sau phép đo. Không so trực tiếp thời gian laptop CPU với Kaggle GPU để kết luận tốc độ thuật toán.

**Thống kê:** mean ± sample SD qua 3 repeat seeds; nếu chỉ 1 seed, SD = NA. Đây là descriptive statistics trên fixed split, không phải confidence interval hay bằng chứng statistical significance. Báo cáo số seeds và missing runs; không cherry-pick.

---

## 5. PHÂN CÔNG – 1 TECHNICAL LEAD + 2 RESEARCH/CONTENT LEADS

### 5.1. Thành viên 1 – Technical & Experiment Lead

Chịu trách nhiệm duy nhất với source code chính để giảm chi phí phối hợp và integration risk. Đồng thời cần hiểu paper, RQs và methodology; không chỉ chạy code.

- Chốt protocol với nhóm, kiểm tra dataset, implement data/preprocessing/noise/model/selector pipeline.
- Viết experiment runner, logging, resume, evaluation và visualization tối thiểu.
- Chạy pilot, benchmark local/Kaggle, tuning, final runs; freeze config và lưu artifacts.
- Giải thích technical failure cases, bàn giao kết quả và review các claim kỹ thuật trong report/slide.

**Deliverables:** repository chạy được, config, `DECISIONS.md`, raw CSV/JSON, selected feature diagnostics, summary tables, figures, README và hướng dẫn chạy lại.

### 5.2. Thành viên 2 – Research & Methodology Lead

- Đọc paper gốc, nhất là Section 3–5, Figure 5, Appendix A.1/A.4.2; viết tóm tắt 3 findings và trọng tâm Finding 2.
- Xác minh dataset metadata/IDs và nguồn tài liệu; tìm related work có trích dẫn về tabular learning, RF importance, feature selection.
- Viết problem statement, RQs, hypotheses, background, methodology, scope và novelty positioning; đối chiếu với protocol đã freeze.
- Review chống leakage, kiểm tra k policy, fairness, seed protocol và giả định oracle-informed budget.
- Chuẩn bị nội dung slide học thuật và Q&A; không đợi kết quả mới bắt đầu.

**Deliverables:** paper notes có nguồn/section, dataset reference table, draft Introduction/Background/Methodology, methodology review checklist, phần slide tương ứng và Q&A.

### 5.3. Thành viên 3 – Evaluation, Report & Presentation Lead

- Dựng report/slide skeleton ngay ngày 1, thống nhất format bảng/figure và story của đồ án.
- Kiểm tra summary/raw CSV: đủ runs, đúng metric, đúng số seeds, không trộn E1/E2; đối chiếu figure với số liệu.
- Viết Results, Discussion, Limitations, Conclusion từ số liệu thật; phân tích failure cases cùng Technical Lead, không yêu cầu Lead viết thay.
- Tổng hợp report, 11 slides, backup slides, speaker notes; điều phối rehearsal và nộp bài.
- Thử chạy lại một experiment theo README (không cần viết code); có thể hỗ trợ chạy batch đã đóng gói nếu cần chia compute, không sửa implementation.

**Deliverables:** report/slide skeleton, evaluation checklist, draft Results/Discussion/Limitations, final report/slides/speaker notes, biên bản reproducibility check.

### 5.4. Cơ chế phối hợp và trách nhiệm

- Một người sở hữu implementation, không đồng nghĩa một người làm toàn bộ đồ án. Hai Content Leads chủ động nghiên cứu, viết, kiểm chứng và thuyết trình.
- Sync ngắn mỗi ngày: deliverable hoàn thành, blocker, quyết định cần chốt; dùng một nơi lưu tài liệu chung. Technical Lead chỉ cần bàn giao bảng kết quả, config, figure và ghi chú ngắn; hai thành viên tự phát triển nội dung.
- Không chỉnh sửa raw results bằng tay. Mọi thay đổi protocol vào `DECISIONS.md`; nếu thay đổi sau freeze phải nêu lý do và phạm vi rerun.
- Cả nhóm cùng chịu trách nhiệm tính đúng đắn của kết luận; mỗi người phải hiểu pipeline đủ để trả lời Q&A.

---

## 6. LỘ TRÌNH TRIỂN KHAI 7 NGÀY

### Ngày 1 – Minimum Viable Experiment (vertical slice)

**Technical Lead:** tạo repo/env; tải `pol`, preflight, split, preprocessing; implement noise, MLP, XGBoost, RF/Random selector phiên bản tối thiểu; runner xuất CSV. Chạy N0 và N100 với 1 seed (2 fit tại N0, 4 fit tại N100; có thể thêm E1 nếu kịp). Pilot chỉ xem validation; đo runtime CPU và nếu cần thử Kaggle GPU/CPU.

**Research Lead:** đọc paper, đối chiếu dataset IDs, xác nhận scope/RQ/novelty và rà soát leakage.

**Evaluation Lead:** tạo report/slide skeleton, bảng schema kết quả, checklist kiểm tra và chuẩn bị figure templates.

**Acceptance criteria:** [ ] ít nhất một dataset đi từ load đến evaluation/export; [ ] đủ 4 configurations ở N100; [ ] chung split/noise; [ ] validation log và thời gian pilot; [ ] hai Content Leads có bản nháp riêng. Nếu pilot chưa chạy được, ưu tiên sửa pipeline thay vì mở rộng model.

### Ngày 2 – Freeze protocol, tuning và automation

**Technical Lead:** xác minh 3 datasets, hoàn chỉnh nested noise và seed streams, E1/E2 k policy, resume/skip completed, logging, sanity checks; tuning nhỏ; freeze config; chạy thử runner trên Kaggle nếu cần.

**Research Lead:** hoàn thành Introduction/Background/Methodology draft; review protocol theo paper và limitations.

**Evaluation Lead:** kiểm tra CSV schema, sanity check output pilot (validation), chốt layout hình và slide 1–7.

**Acceptance criteria:** [ ] dataset metadata, config và Git commit được lưu; [ ] hyperparameters khóa; [ ] E1/E2 không lẫn; [ ] có runtime estimate từ pilot; [ ] chưa dùng test để chọn config.

### Ngày 3 – Full matrix với seed đầu tiên

**Technical Lead:** chạy 48 predictor fits trên 3 dataset (16/dataset gồm E1 bổ sung và E2); export sau từng run; ưu tiên hai dataset đầu nếu compute chậm.

**Research Lead:** hoàn thiện phần methodology, kiểm tra wording không claim novelty quá mức, chuẩn bị Q&A.

**Evaluation Lead:** kiểm tra matrix và missing/duplicate runs, dựng kết quả sơ bộ; chưa chốt kết luận từ một seed.

**Acceptance criteria:** [ ] đủ matrix 1 seed hoặc log rõ blocker; [ ] kết quả truy ngược config/commit/device; [ ] không ghi đè raw results.

### Ngày 4 – Repeated evaluation

**Technical Lead:** chạy thêm hai seeds, resume failed jobs; kiểm tra NaN, output shape, identity baseline và RF/random counts. Bàn giao artifacts từng batch.

**Research Lead:** review failure cases theo cơ sở lý thuyết, hoàn thiện threats to validity.

**Evaluation Lead:** kiểm tra paired differences, mean/SD, tạo figures và draft Results; thử chạy lại một configuration nếu có thể.

**Acceptance criteria:** [ ] đạt Tier 2 trước, hướng tới Tier 3; [ ] mọi failed run có lý do; [ ] runtime log nhất quán hoặc phân nhóm theo environment.

### Ngày 5 – Analysis, sanity check và khóa kết quả

**Technical Lead:** tổng hợp CSV, kiểm tra reproducibility và công thức metric; bàn giao final tables/figures, README; rerun chỉ khi phát hiện lỗi có căn cứ.

**Research Lead:** đối chiếu RQs/hypotheses với kết quả; viết giải thích về MDI, oracle-informed k và giới hạn replication.

**Evaluation Lead:** hoàn thiện Results/Discussion/Limitations/Conclusion, đối chiếu số liệu trên slides và report.

**Acceptance criteria:** [ ] có full result matrix theo tier thực tế; [ ] báo cáo số seeds thật; [ ] mọi claim quan trọng có figure/table; [ ] không chọn bỏ seed bất lợi.

### Ngày 6 – Report, slide và đóng gói

- Technical Lead review kỹ thuật, hoàn thiện requirements/config/README, kiểm tra chạy lại trên môi trường sạch.
- Research Lead hoàn thiện citations, methodology và backup Q&A.
- Evaluation Lead hoàn thiện 11 slides, 2–3 backup slides, report và speaker notes; kiểm tra tính nhất quán.
- Cả nhóm đọc chéo và phân chia phần thuyết trình. Không thêm thí nghiệm lớn.

**Acceptance criteria:** [ ] report/slide khớp CSV; [ ] code có hướng dẫn reproduce; [ ] không có token/đường dẫn máy cá nhân; [ ] bản nộp đã được backup.

### Ngày 7 – Buffer, rehearsal và nộp

- Chỉ sửa lỗi, hoàn thiện formatting và Q&A; không thay methodology vì kết quả không đẹp.
- Rehearsal ít nhất 2 lần, tổng thời lượng 12–13 phút gồm chuyển tiếp.
- Freeze code/config/results/report/slides; sao lưu và nộp theo rubric.

**Acceptance criteria:** [ ] mỗi thành viên giải thích được RQ, method và kết quả; [ ] timing dưới giới hạn; [ ] có backup đầy đủ.

---

## 7. MÔI TRƯỜNG TRIỂN KHAI – LOCAL-FIRST, KAGGLE-READY

### 7.1. Workflow

Một codebase duy nhất; GitHub là single source of truth. Phát triển/debug/smoke test local bằng VS Code; Kaggle Notebook chỉ là runner gọi code repository khi cần thêm compute. Không duy trì hai implementation.

`Local VS Code → Git commit/push → Local CPU hoặc Kaggle CPU/GPU → artifacts → report/slides`.

| Thành phần | Stack đề xuất |
|---|---|
| IDE / version control | VS Code, Git + GitHub |
| Language | Python (pin version đã test) |
| ML libraries | scikit-learn, XGBoost, PyTorch |
| Config | YAML đơn giản |
| Tracking | CSV/JSON, config snapshot và Git commit |
| Visualization | Matplotlib/Seaborn |
| Development | Local CPU |
| Final runs | Local hoặc Kaggle, chọn sau pilot benchmark |

MLP nhỏ và train cap 10.000 có thể chạy CPU hiệu quả; RF selector sklearn và preprocessing chủ yếu dùng CPU. GPU không đảm bảo nhanh hơn cho toàn pipeline. Quota Kaggle (nhóm dự kiến khoảng 30 giờ GPU/tuần) và session limits phụ thuộc tài khoản/tài nguyên; kiểm tra trực tiếp trước khi lên lịch, không coi là compute bảo đảm.

Pilot benchmark: cùng config trên `pol`, đo predictor/selector/total time; nếu cần kiểm tra thêm dataset lớn hoặc N100. Ước lượng toàn workload theo runtime từng loại fit, không chỉ nhân thời gian GPU của MLP. Chốt môi trường chính sau benchmark, không giả định cấu hình máy cá nhân đủ mạnh khi chưa đo.

### 7.2. Repository tối giản

```text
ml-tabular-robustness/
├── configs/
│   └── experiment.yaml
├── data/
│   └── README.md
├── src/
│   ├── data.py
│   ├── preprocessing.py
│   ├── noise.py
│   ├── models.py
│   ├── feature_selection.py
│   └── metrics.py
├── notebooks/
│   ├── exploration.ipynb
│   └── kaggle_runner.ipynb
├── results/
│   ├── raw/
│   ├── selected_features/
│   ├── summary/
│   └── figures/
├── run_experiment.py
├── analyze_results.py
├── requirements.txt
├── DECISIONS.md
├── README.md
└── .gitignore
```

Không cần xây package framework, database, Docker hay orchestration phức tạp. Các modules nhận cùng data object do runner tạo; không tự load/split/noise riêng. Notebook exploration không chứa implementation chính.

### 7.3. Runner interface (đề xuất, chưa phải command đã implement)

```bash
# Pilot: validation only
python run_experiment.py --dataset pol --seed 42 --device cpu --pilot

# Final batch sau freeze
python run_experiment.py --dataset pol --seed 42 --device cpu --resume
python run_experiment.py --all --device cpu --resume
python analyze_results.py
```

Runner cần tạo unique run key từ experiment, dataset, condition, model, seed, split, config/commit và environment; skip chỉ khi run thành công và key khớp. Save mỗi run thành file riêng/atomic write, lỗi có status và traceback; không ghi kết quả partial thành success. Không skip nhầm run khác config. Alias E2/N0 do analyzer tạo từ baseline đã lưu.

### 7.4. Kaggle runner (khi cần)

Notebook mỏng, chỉ thực thi code đã được pin ở một commit:

```python
# Ví dụ với public repo và Internet enabled
!git clone https://github.com/YOUR_USERNAME/ml-tabular-robustness.git /kaggle/working/ml-tabular-robustness
%cd /kaggle/working/ml-tabular-robustness
!git checkout <FROZEN_COMMIT>
!pip install -r requirements.txt
```

```python
import torch
print(torch.cuda.is_available())
# Chọn device theo benchmark; CPU vẫn là phương án hợp lệ
```

```python
!python run_experiment.py --dataset pol --seed 42 --device cpu --resume
!python analyze_results.py
```

Thay URL/commit/device bằng giá trị thật. Với private repo, dùng Kaggle Secrets hoặc source snapshot đính kèm; không hardcode token. Nếu Internet bị tắt, chuẩn bị dataset/source/dependencies phù hợp. Lưu artifacts vào `/kaggle/working`, lưu Notebook output hoặc tải về theo từng batch. Session reset không bảo đảm giữ file; restore artifacts từ output đã lưu trước khi `--resume`. Giữ cùng library versions, seed/config, và phân biệt environment metadata khi merge results.

### 7.5. CSV schema và logging

Mỗi run tối thiểu có:

```text
run_id,experiment,dataset,openml_id,model,condition,noise_ratio,
n_original_features,n_noise_features,n_selected_features,n_train,
repeat_seed,split_seed,subsample_seed,noise_seed,model_seed,selector_seed,split_id,
val_accuracy,val_macro_f1,test_accuracy,test_macro_f1,test_roc_auc,
selector_time,train_time,total_fit_time,epochs_run,best_epoch,n_params,
selected_original_count,selected_noise_count,config_id,git_commit,
environment_id,device,status,notes
```

Metadata môi trường (CPU/GPU, RAM, Python/library versions, thread count) lưu file JSON tham chiếu `environment_id`. Selected indices/ranking lưu riêng. NA cho metric không áp dụng hoặc không khả dụng; không điền 0 thay NA. Pilot logs tách khỏi final results. Ví dụ filename: `pol_E2_mlp_N50_seed42.csv`, `jannis_E1_rf_filter_N0_seed21.csv`.

---

## 8. VISUALIZATION VÀ SLIDE

### 8.1. Figures chính

- **Figure 1 – E1 Clean Feature Selection:** grouped bar/dot plot Accuracy theo dataset, 4 configurations, mean ± SD; ghi rõ M3/M4 giữ 70% original features.
- **Figure 2 – E2 Robustness:** line chart Accuracy theo noise ratio 0/25/50/100%, 4 configurations, mean ± SD; một panel mỗi dataset; N0 của 3 MLP trùng nhau do identity baseline.
- **Figure 3 – Feature selection diagnostics:** selected original/noise counts, noise rejection và original retention; có thể thêm expected Random Selection reference.
- **Summary table/backup:** paired `Delta_RF`, `Delta_Ranking`, absolute/relative drop, Macro-F1 và selector/predictor/total fit time. Không dùng runtime trộn phần cứng để xếp hạng tốc độ.

### 8.2. Kịch bản 11 slides

| Slide | Nội dung | Thời lượng |
|---|---|---:|
| 1 | Title, team, paper nền tảng | 0:20 |
| 2 | Motivation, Finding 2, RQs | 1:00 |
| 3 | Paper gốc, đóng góp và scope của nhóm | 0:50 |
| 4 | Dataset, split, training cap | 1:20 |
| 5 | E1/E2, nested noise injection | 1:00 |
| 6 | Baselines và RF-based selection pipeline | 1:20 |
| 7 | Random Selection, tuning, evaluation protocol | 1:00 |
| 8 | E1 clean results | 1:20 |
| 9 | E2 robustness results, paired differences | 1:40 |
| 10 | Diagnostics, runtime và discussion | 1:20 |
| 11 | Conclusion, limitations, future work | 0:50 |
| | **Tổng (chưa tính chuyển tiếp)** | **12:00** |

Phân bổ đề xuất: Research Lead slides 1–4; Technical Lead slides 5–7; Evaluation Lead slides 8–11. Cả nhóm review chéo; kết luận phải dựa trên evidence. Backup slides: configs/hyperparameters, per-dataset detail, selector diagnostics/runtime.

---

## 9. Q&A – CÂU HỎI CẦN CHUẨN BỊ

**Q1. Tại sao không dùng XGBoost luôn?** Mục tiêu là kiểm tra một hạn chế của MLP và khả năng giảm hạn chế đó, không phải tìm model có Accuracy cao nhất bằng mọi giá.

**Q2. Phương pháp có gì mới so với paper?** Paper đã có RF importance và noise injection. Nhóm mở rộng bằng controlled noise-removal evaluation với matched Random Selection, fixed selection budget, paired comparisons và chi phí. Không claim thuật toán mới.

**Q3. Tại sao cần Random Selection?** Để đối chứng lợi ích ranking với việc giảm số chiều ngẫu nhiên trong cùng input budget.

**Q4. Chống leakage thế nào?** Preprocessing và selector fit trên train; validation chọn cấu hình; test chỉ đánh giá theo protocol đã freeze; không cung cấp noise mask cho selector.

**Q5. Vì sao E1 và E2 dùng k khác nhau?** E1 đánh giá pruning trên clean data. E2 dùng `k=d0` xuyên suốt mọi mức noise, kể cả N0, để không trộn thay đổi k với tăng noise. Không lấy E1 làm baseline degradation cho E2.

**Q6. Biết d0 có thực tế không?** Đây là oracle-informed feature budget phục vụ synthetic controlled study; không phải cách xác định k cho dataset thực tế. Cần validation-based k selection hoặc adaptive selection ở future work.

**Q7. Vì sao RF selector có thể thất bại?** MDI bias, feature correlation, finite-sample spurious correlations hoặc loại nhầm original features. Original không đồng nghĩa informative; xem diagnostics cùng predictive metrics.

**Q8. Nếu RF không cải thiện?** Kết quả vẫn hợp lệ; báo cáo điều kiện thành công/thất bại, không sửa method theo test score.

**Q9. Tái hiện đầy đủ paper không?** Không; đây là PoC tập trung Finding 2, dùng subset dataset, split và tuning budget riêng. Ba repeat seeds trên fixed split không phải ba independent splits.

**Q10. Tại sao dùng CPU/GPU như vậy?** Chọn theo pilot benchmark; pipeline có nhiều bước CPU. So sánh runtime phải nhất quán về hardware/config.

---

## 10. RỦI RO, FALLBACK VÀ NGƯỠNG CẮT SCOPE

### 10.1. Các mức hoàn thành

| Tier | Quy mô (unique predictor fits) | Mục tiêu |
|---|---:|---|
| Tier 1 – Minimum Viable Experiment | 1 dataset × 16 × 1 seed = 16 | Kiểm chứng end-to-end; chưa đủ kết luận rộng |
| Tier 2 – Minimum Viable Project | 2 dataset × 16 × 3 seeds = 96 | Có đối chứng và repeated evaluation trên hai dataset |
| Tier 3 – Full Project | 3 dataset × 16 × 3 seeds = 144 | Hoàn thành phạm vi chính |

`16` = 14 E2 predictor fits + 2 E1 bổ sung trên mỗi dataset/repeat. Ngày 1 ưu tiên pilot N0/N100 trước Tier 1 đầy đủ. Tier 2 ưu tiên `pol` và một dataset nhiều feature đã xác minh (MiniBooNE hoặc jannis, chốt theo preflight/runtime trước test); không chọn dataset dựa vào test performance.

### 10.2. Rủi ro và phương án xử lý

| Rủi ro | Phương án |
|---|---|
| Single Technical Lead quá tải | Scope nhỏ, pipeline duy nhất; Content Leads tự viết/review, hỗ trợ chạy batch đã đóng gói |
| Dataset không tải hoặc schema lệch | Dùng benchmark dataset dự phòng, ghi ID/lý do trước test |
| Runtime vượt ngân sách | Giảm tuning, giới hạn CPU threads, chọn local/Kaggle theo pilot; Tier 2 trước Tier 3 |
| MLP không hội tụ | Kiểm tra scale, loss/target, learning rate, batch, checkpoint; sửa trong pilot |
| RF ranking không hiệu quả | Báo cáo failure cases và MDI limitation; không tune theo test |
| Kaggle reset/quota hết | Lưu outputs từng batch, restore/resume; chuyển sang local hoặc Kaggle CPU |
| Kết quả lệch do nhiều environment | Lưu environment ID, so sánh runtime trong từng nhóm; không gộp duplicate runs |
| Hai Content Leads phụ thuộc hoàn toàn vào Technical Lead | Deliverables độc lập từ ngày 1, tự đọc paper/CSV và chủ động viết nội dung |
| Không đủ 3 seeds | Ưu tiên hoàn thành đủ model/condition và 3 seeds cho hai dataset; ghi rõ missing runs, SD NA nếu 1 seed |

**Không cắt:** Random Selection control, chống leakage, paired protocol và log kết quả. Không thêm Gated-MLP, rotation test, dataset thứ tư hoặc permutation importance ở ngày cuối. Nếu thiếu thời gian, báo cáo scope thực tế thay vì cố tạo kết quả không đáng tin.

---

## 11. CHECKLIST TRƯỚC KHI NỘP

### Methodology & data integrity

- [ ] Nêu đúng Finding 2, scope và đóng góp empirical extension.
- [ ] Dataset source/ID, schema, class distribution, split/subsample indices đã lưu.
- [ ] Mọi transformer và RF selector fit chỉ trên train; test không dùng tuning.
- [ ] Nested noise tái lập được; tất cả model dùng chung realization.
- [ ] E1 giữ 70%, E2 giữ d0 kể cả N0; identity alias đúng.
- [ ] M3/M4 cùng k và MLP training protocol; nêu khác biệt parameter count.
- [ ] Ghi rõ oracle-informed k, MDI bias và fixed-split limitation.

### Evaluation & reproducibility

- [ ] Accuracy, Macro-F1, degradation, paired differences và selector diagnostics.
- [ ] Runtime tách selector/predictor; hardware/device/thread policy ghi rõ.
- [ ] Mean ± SD và số seeds thực tế; không claim significance quá mức.
- [ ] Missing/failed runs minh bạch; raw CSV không bị sửa tay.
- [ ] Config, commit, requirements, README và resume hoạt động.
- [ ] Một thành viên khác thử reproduce tối thiểu một configuration nếu điều kiện cho phép.

### Team & presentation

- [ ] Technical Lead bàn giao artifacts; hai Content Leads hoàn thành nội dung riêng.
- [ ] Report/slides khớp số liệu và nguồn; có backup slides.
- [ ] Cả nhóm hiểu RQs, method, failure cases và limitations.
- [ ] Rehearsal 12–13 phút, dưới 15 phút; có bản sao nộp đầy đủ.

---

## 12. TÀI LIỆU THAM KHẢO

1. Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). *Why do tree-based models still outperform deep learning on typical tabular data?* NeurIPS 2022. [DOI](https://doi.org/10.52202/068431-0037) · [arXiv](https://arxiv.org/abs/2207.08815) · [HTML full text](https://arxiv.org/html/2207.08815). Trọng tâm Section 5.3, Figure 5, Appendix A.1, A.3, A.4.2.
2. [Official benchmark repository](https://github.com/LeoGrin/tabular-benchmark).
3. [INRIA SODA – Tabular Benchmark data card](https://huggingface.co/datasets/inria-soda/tabular-benchmark) – metadata và transformed dataset IDs; vẫn cần xác nhận dữ liệu tải về.
4. OpenML numerical classification suites: [298 (paper preprint)](https://www.openml.org/search?type=benchmark&study_type=task&id=298), [337 (updated listing)](https://www.openml.org/search?type=benchmark&study_type=task&id=337).
5. [scikit-learn – Permutation feature importance](https://scikit-learn.org/stable/modules/permutation_importance.html) – tham khảo hạn chế impurity-based importance.

---

## KẾT LUẬN PHẠM VI

**Paper phát hiện MLP nhạy với irrelevant features → nhóm tái hiện xu hướng bằng nested synthetic noise → kiểm tra RF-based feature selection trước MLP → dùng Random Selection đối chứng → phân tích robustness, cost và failure cases.**

Chiến lược 7 ngày là một người duy trì codebase, hai người chủ động nghiên cứu và trình bày; chạy vertical slice trước, mở rộng theo tier, phát triển local và dùng Kaggle khi benchmark cho thấy có lợi. Thành công của đồ án là một thí nghiệm có đối chứng, tái lập được và kết luận trung thực, không phải số lượng model hay kết quả đẹp bằng mọi giá.

**Các quyết định vẫn cần xác nhận trong ngày 1–2:** dataset tải về thực tế, model/selector hyperparameters, phần cứng và quota Kaggle, runtime pilot, rubric cụ thể của giảng viên và phân công theo tên thành viên. Bản này là protocol và kế hoạch triển khai đề xuất, chưa phải kết quả đã chạy thực nghiệm.
