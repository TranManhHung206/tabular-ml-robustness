# MASTER CONTENT DOCUMENT — ĐỒ ÁN MACHINE LEARNING

## Improving Neural Network Robustness to Irrelevant Features in Tabular Data through Feature Selection

**Bản nội dung học thuật v0.1 — 26/11/2026**  
**Cơ sở:** `ML_Project_7_Day_Sprint_Final.md` (protocol đề xuất), Grinsztajn, Oyallon & Varoquaux (NeurIPS 2022).  
**Mục đích:** tài liệu học tập nội bộ, nguồn nội dung cho báo cáo, slide và Q&A; không thay thế file kế hoạch quản lý sprint.  
**Trạng thái:** pre-experiment draft. Các cấu hình chưa freeze, metadata chưa kiểm tra bằng tải dữ liệu và mọi kết quả của nhóm đều chưa có. Không sử dụng placeholder như số liệu thật.

> Cách đọc: phần 1–9 là kiến thức và thiết kế có thể chuẩn bị trước; phần 10–11 là khung phân tích phải cập nhật sau thực nghiệm; phần 12–14 phục vụ làm slide, phân công nội dung và Q&A. Các giải thích lý thuyết bổ sung nhằm giúp hiểu protocol, không phải bằng chứng rằng giả thuyết của nhóm đã đúng.

---

## 1. Introduction — Giới thiệu và động lực

### 1.1. Bối cảnh

Tabular data (dữ liệu dạng bảng) là dạng dữ liệu phổ biến trong nhiều bài toán phân loại và hồi quy. Mỗi hàng biểu diễn một quan sát, mỗi cột biểu diễn một thuộc tính (feature), và target là đại lượng cần dự đoán. Ví dụ trong bài toán dự đoán khách hàng rời bỏ dịch vụ, mỗi hàng là một khách hàng, các feature có thể là thời gian sử dụng, số giao dịch, chi phí và tần suất liên hệ; target là có rời bỏ hay không. Ví dụ này chỉ nhằm minh họa, không phải dataset được sử dụng trong đồ án.

Khác với ảnh có cấu trúc không gian hay văn bản có cấu trúc chuỗi, các cột dữ liệu bảng thường mang ý nghĩa riêng, có phân phối và mức độ liên quan đến target khác nhau. Một bộ dữ liệu có thể gồm feature hữu ích, feature dư thừa và feature không mang thông tin dự đoán bổ sung. Điều này làm cho việc học trên tabular data không chỉ là vấn đề tăng độ phức tạp của mô hình mà còn là vấn đề phù hợp giữa đặc điểm dữ liệu và inductive bias của thuật toán.

Nghiên cứu của Grinsztajn và cộng sự [1] cho thấy, trong benchmark tabular data kích thước trung bình của họ, các mô hình tree-based thường có ưu thế so với neural networks. Nghiên cứu phân tích một số nguyên nhân, trong đó có độ nhạy của MLP-like architectures trước các feature không hữu ích. Đồ án này tập trung vào nguyên nhân đó, thay vì cố gắng giải quyết toàn bộ khoảng cách giữa tree-based models và deep learning.

### 1.2. Problem statement

Cho dữ liệu phân loại nhị phân X ∈ R^(n×d₀), nhãn y ∈ {0,1}^n. Giả sử dữ liệu được bổ sung dₙ cột nhiễu Z, độc lập với X và y. Dữ liệu sau bổ sung là X' = [X | Z], có d₀ + dₙ cột. Mặc dù Z không chứa thông tin dự đoán trong phân phối sinh dữ liệu, mô hình học từ mẫu hữu hạn có thể khai thác tương quan ngẫu nhiên của chúng và giảm khả năng tổng quát hóa.

Câu hỏi đặt ra là: liệu dùng feature importance từ Random Forest để lựa chọn một tập con các cột trước khi huấn luyện MLP có giúp mô hình giữ được hiệu suất phân loại khi số feature nhiễu tăng hay không?

### 1.3. Mục tiêu và phạm vi

- Kiểm tra lại xu hướng MLP nhạy với synthetic irrelevant features so với XGBoost.
- Đánh giá pipeline RF-based feature selection → MLP trong điều kiện nhiễu được kiểm soát.
- So sánh với Random-Selection MLP có cùng số cột đầu vào để đánh giá giá trị của ranking.
- Phân tích feature selection diagnostics và chi phí tính toán, bao gồm trường hợp phương pháp thất bại.

Đây là controlled empirical study/PoC phục vụ đồ án môn học. Từ **Improving** trong tên đăng ký biểu thị mục tiêu nghiên cứu, không phải kết luận thực nghiệm. Đồ án không đề xuất neural architecture mới, không tái hiện toàn bộ benchmark gốc và không giải quyết mọi loại nhiễu hay mọi nhược điểm của neural networks.

### 1.4. Tóm tắt đề tài (abstract dự thảo trước thực nghiệm)

Các mô hình neural network dạng MLP có thể gặp khó khăn khi dữ liệu bảng chứa nhiều feature không liên quan đến target. Dựa trên phát hiện của Grinsztajn và cộng sự (NeurIPS 2022), đồ án xây dựng một thiết lập thực nghiệm có đối chứng nhằm đánh giá khả năng cải thiện robustness của MLP bằng Random Forest-based feature selection. Synthetic Gaussian noise được bổ sung theo các mức 0%, 25%, 50% và 100% số feature gốc. Bốn cấu hình được so sánh gồm XGBoost, MLP, RF-Filter MLP và Random-Selection MLP. Quy trình sử dụng chung data splits, noise realization và protocol huấn luyện MLP; feature selection chỉ sử dụng training data. Hiệu quả được đánh giá qua Accuracy, Macro-F1, độ suy giảm hiệu suất, chênh lệch giữa các phương pháp, tỷ lệ loại nhiễu và chi phí tính toán. Nghiên cứu hướng đến xác định điều kiện mà feature ranking có thể giúp ích hoặc thất bại.

**Sau khi có kết quả:** thêm số dataset/seed thực tế, các kết quả định lượng quan trọng và kết luận có điều kiện; chuyển các động từ mô tả kế hoạch sang mô tả những gì đã thực hiện.

---

## 2. Background — Dữ liệu và các khái niệm cốt lõi

### 2.1. Informative, irrelevant và redundant features

| Khái niệm | Giải thích | Ví dụ minh họa |
|---|---|---|
| Informative feature | Có giá trị dự đoán target, có thể chỉ hữu ích khi kết hợp với cột khác | Tuổi kết hợp với thu nhập trong một bài toán tín dụng giả định |
| Irrelevant feature | Không cung cấp thông tin hữu ích bổ sung cho bài toán dự đoán đang xét | Cột số ngẫu nhiên độc lập với dữ liệu và nhãn |
| Redundant feature | Thông tin đã được thể hiện toàn bộ hoặc phần lớn qua feature khác | Hai cột biểu diễn cùng chiều dài theo hai đơn vị |
| Synthetic noise feature | Cột nhân tạo được tạo theo một phân phối đã biết nhằm stress-test | Z ~ N(0,1), độc lập với X và y |

Một original feature không nhất thiết informative. Ngược lại, feature có tương quan biên nhỏ với target chưa chắc vô dụng: ví dụ XOR có thể cần hai biến kết hợp để dự đoán. Vì vậy, feature importance là ước lượng phụ thuộc mô hình và dữ liệu, không phải chân lý về sự liên quan hay quan hệ nhân quả.

### 2.2. Robustness trong đồ án này

Robustness được operationalize (định nghĩa bằng phép đo cụ thể) là khả năng duy trì hiệu suất test khi tăng số cột nhiễu độc lập, với cùng dữ liệu gốc và protocol đã khóa. Đây là robustness trước feature-space augmentation; không phải adversarial robustness, không phải chống label noise, missing data, outliers, distribution shift hay khả năng loại feature xấu khi chỉ xuất hiện lúc inference.

Trong thí nghiệm, noise được thêm vào cả train, validation và test, với các giá trị được sinh độc lập giữa tập. Các model được huấn luyện trên từng condition; không sử dụng một model clean cố định rồi thay đổi input dimension lúc test. Đây là khác biệt quan trọng khi trình bày.

### 2.3. Vì sao irrelevant features có thể ảnh hưởng generalization?

Trong phân phối lý tưởng, cột nhiễu độc lập không cải thiện Bayes-optimal predictor. Tuy nhiên, mô hình thực tế học từ số samples hữu hạn. Khi số chiều tăng, có thêm nhiều cơ hội để mô hình khớp các tương quan ngẫu nhiên. Với mạng fully connected, các cột mới còn tạo thêm trọng số ở lớp đầu tiên. Những yếu tố này có thể làm tăng độ khó của tối ưu hóa hoặc generalization. Mức độ ảnh hưởng phụ thuộc kích thước dữ liệu, regularization, kiến trúc, optimizer và đặc điểm của tín hiệu thật; không có bảo đảm mọi MLP sẽ suy giảm đơn điệu theo noise.

---

## 3. Foundational paper — Nghiên cứu nền tảng

### 3.1. Thông tin và câu hỏi

Léo Grinsztajn, Edouard Oyallon và Gaël Varoquaux, *Why do tree-based models still outperform deep learning on typical tabular data?*, NeurIPS 2022, Datasets and Benchmarks Track [1]. Bản arXiv v1 có tiêu đề không chứa chữ “typical”. Khi đưa vào reference slide, dùng tiêu đề của bản hội nghị chính thức.

Công trình không chỉ xếp hạng các thuật toán, mà còn khảo sát đặc tính của dữ liệu và inductive bias để giải thích vì sao các họ mô hình có hiệu suất khác nhau. Benchmark gồm 45 bộ dữ liệu với quy trình lựa chọn hyperparameters; phân tích thực nghiệm tập trung vào các đặc điểm dữ liệu có khả năng làm thay đổi khoảng cách hiệu suất.

### 3.2. Ba phát hiện

| Finding | Ý nghĩa | Phạm vi nhóm |
|---|---|---|
| 1 — Smoothness | Neural networks trong thiết lập nghiên cứu khó khai thác một số quan hệ biến thiên gắt so với cây | Giới thiệu, không kiểm chứng |
| 2 — Uninformative features | Bổ sung cột không mang tín hiệu làm MLP-like models bất lợi hơn trong thí nghiệm tác giả | Trọng tâm |
| 3 — Rotation | Việc trộn các trục feature làm mất cấu trúc cột vốn có lợi cho các model dựa trên từng feature | Giới thiệu, không kiểm chứng |

Inductive bias là xu hướng/giả định của phương pháp học khiến nó ưu tiên một số hàm hoặc nghiệm hơn các hàm khác. Ví dụ, cây quyết định thường xây dựng các vùng bằng ngưỡng trên từng feature. MLP sử dụng tổ hợp tuyến tính và activation; mức độ nhạy với phép xoay còn phụ thuộc thiết lập huấn luyện, nên không tuyên bố mọi MLP luôn rotation-invariant trong thực tế.

### 3.3. Finding 2 và mối liên hệ với đề tài

Section 5.3 của paper có các thí nghiệm xếp hạng feature bằng Random Forest, loại bỏ feature có importance thấp và bổ sung cột Gaussian độc lập. Kết quả của tác giả cho thấy khoảng cách giữa MLP-like models và các mô hình khác thay đổi theo các thao tác này. Xem **Figure 4 trong bản NeurIPS chính thức; Figure 5 trong arXiv v1**. Khi dùng hình gốc trên slide, ghi rõ nguồn, phiên bản và giải thích rằng normalized test scores/ribbons của tác giả không phải Accuracy thô hoặc mean ± SD ba seeds của nhóm.

### 3.4. Đồ án mở rộng như thế nào?

| Khía cạnh | Paper gốc | Đồ án |
|---|---|---|
| Mục tiêu | Benchmark và phân tích inductive bias | Kiểm tra một biện pháp giảm tác động của nhiễu |
| Phạm vi | Nhiều datasets và họ mô hình | Ba numerical classification datasets đề xuất, 4 configurations |
| Thao tác | Thêm và loại feature trong các phân tích | Thêm synthetic noise rồi lựa chọn feature trước MLP |
| Đối chứng chính của nhóm | Không suy diễn toàn bộ thiết lập gốc | Random Selection với cùng k |
| Evaluation của nhóm | Không dùng trực tiếp normalized scores của paper | Accuracy, Macro-F1, paired differences, diagnostics, runtime |

Đóng góp của nhóm là thiết lập empirical extension có đối chứng, không phải phát minh Random Forest importance hay feature selection. Không khẳng định đây là nghiên cứu đầu tiên kết hợp các kỹ thuật đó nếu chưa có systematic literature review.

---

## 4. Theoretical background — Mô hình và feature selection

### 4.1. Multilayer Perceptron (MLP)

MLP là feed-forward neural network gồm các lớp fully connected. Cho input x ∈ R^d, hidden layer đầu tiên có dạng h₁ = ReLU(W₁x + b₁), trong đó ReLU(t) = max(0,t). Nếu có hidden layer thứ hai, h₂ = ReLU(W₂h₁ + b₂). Lớp output cho binary classification trả về logit z; xác suất lớp 1 là sigmoid(z) = 1/(1+exp(−z)).

Binary cross-entropy cho một mẫu: L = −[y log p + (1−y)log(1−p)]. Khi code bằng PyTorch, dùng `BCEWithLogitsLoss` trực tiếp trên logits thay vì áp dụng sigmoid trước loss. Adam cập nhật tham số dựa trên gradient; validation loss dùng early stopping và restore best checkpoint theo plan.

Nếu hidden layer đầu tiên có h neurons, số tham số lớp đó là (d+1)h. Thêm dₙ cột noise làm tăng dₙh tham số ở lớp đầu tiên, dù các hidden sizes được giữ nguyên. Đây là một lý do hợp lý để xem xét ảnh hưởng của input dimension, nhưng không phải bằng chứng rằng tăng số tham số chắc chắn làm giảm Accuracy.

**Vai trò:** MLP là neural baseline; M2, M3 và M4 cùng training implementation, hidden architecture, optimizer và hyperparameters. Khác biệt chính là tập cột đầu vào. Không gọi ba model là parameter-matched tuyệt đối.

### 4.2. Decision tree và XGBoost

Decision tree học các quy tắc chia dữ liệu, thường theo dạng xⱼ ≤ threshold. Cây có thể tạo decision boundaries theo từng trục feature mà không cần kết hợp tuyến tính tất cả các cột ngay ở bước đầu. Một feature kém hữu ích có thể không được chọn ở các split; tuy nhiên cây vẫn có thể chọn noise do tương quan ngẫu nhiên hoặc overfitting.

XGBoost [2] là hệ thống gradient tree boosting: các cây được bổ sung tuần tự, với mục đích giảm objective của ensemble. Biểu diễn khái quát: Fₜ(x) = Fₜ₋₁(x) + η fₜ(x), với η là learning rate. Objective gồm loss dự đoán và regularization cho độ phức tạp của cây. Không cần trình bày đầy đủ derivation gradient/Hessian trong 12 phút, nhưng người thuyết trình nên hiểu boosting không phải huấn luyện các cây hoàn toàn độc lập như bagging.

**Vai trò:** M1 là benchmark tree-based để so sánh xu hướng robustness, không phải một phần của RF-Filter MLP. XGBoost không được đảm bảo miễn nhiễu hoặc luôn thắng MLP.

### 4.3. Random Forest

Random Forest [3] xây dựng nhiều decision trees dựa trên bootstrap samples và xem xét một tập con feature tại các split; các cây kết hợp dự đoán để giảm độ phụ thuộc vào một cây đơn lẻ. Trong đồ án, Random Forest không phải predictor cuối cùng của M3: nó chỉ học ranking từ training labels. Predictor cuối vẫn là MLP.

### 4.4. Feature importance — Mean Decrease in Impurity (MDI)

Với classification tree và Gini impurity, I(t) = 1 − Σ_c p(c|t)². Tại node t chia thành hai node con L,R, mức giảm impurity có trọng số:

Δ(t) = (N_t/N) × [I(t) − (N_L/N_t)I(L) − (N_R/N_t)I(R)].

Tích lũy Δ(t) trên các node sử dụng feature j rồi tổng hợp qua các cây và chuẩn hóa cho ra impurity-based importance của feature j. Trong implementation sklearn, sử dụng `RandomForestClassifier.feature_importances_` thay vì tự cài công thức. Công thức trên mô tả ý tưởng với Gini; criterion cuối phải khớp config thực tế.

Ví dụ minh họa: nếu importance của 4 cột lần lượt là [0.50, 0.30, 0.15, 0.05], Top-2 sẽ chọn hai cột đầu. Các số này hoàn toàn giả lập, không phải output của nhóm.

**Hạn chế:** MDI có thể ưu tiên các cột có nhiều giá trị phân biệt [4]; Gaussian noise liên tục có thể hưởng lợi từ bias đó. Các feature tương quan có thể chia sẻ importance. Importance thấp cũng có thể do selector không học được tương tác quan trọng. Do đó ranking chỉ là một heuristic học từ dữ liệu, cần được đánh giá thực nghiệm.

### 4.5. Feature selection và đối chứng ngẫu nhiên

Feature selection giữ một tập con cột gốc, khác feature extraction như PCA tạo ra biến mới từ tổ hợp các cột. Trong taxonomy thường dùng, filter methods dựa trên thống kê/ranking độc lập với predictor cuối; wrapper methods đánh giá các tập feature bằng predictor; embedded methods tích hợp lựa chọn với quá trình học. Pipeline của nhóm dùng một mô hình RF riêng để tạo ranking, nên thuật ngữ chính xác và ít mơ hồ là **RF-based/model-based feature selection**. Tên RF-Filter MLP trong bảng vẫn được giữ theo plan.

Random Selection lấy đều k cột không hoàn lại, không dùng y hoặc noise mask. Khi RF và Random giữ cùng k, so sánh giữa M3 và M4 giúp đánh giá giá trị của ranking có giám sát so với baseline giảm chiều ngẫu nhiên. So sánh này không chứng minh RF tốt hơn mọi feature selection method khác.

---

## 5. Research questions và hypotheses

| RQ | Câu hỏi | Bằng chứng cần có | Giả thuyết |
|---|---|---|---|
| RQ1 | MLP suy giảm thế nào so với XGBoost khi noise tăng? | E2 robustness curves, absolute drop theo seed | H1: MLP có xu hướng giảm, có thể giảm mạnh hơn XGBoost |
| RQ2 | RF selection có giúp MLP trước noise không? | M3–M2, degradation so với N0 | H2: M3 duy trì Accuracy tốt hơn hoặc có degradation thấp hơn |
| RQ3 | RF ranking có tốt hơn chọn ngẫu nhiên cùng k không? | M3–M4 paired differences | H3: supervised ranking mang lại lợi ích |
| RQ4 | Selector giữ/loại cột ra sao và tốn bao nhiêu? | Retention, rejection, runtime, failure cases | H4: selector loại được một phần noise nhưng có thể bỏ nhầm original features |

E1 cung cấp thêm bối cảnh về tác động của pruning trên clean data; không dùng E1 thay mốc N0 của E2. Không gọi H1–H4 là kết luận cho đến khi có kết quả.

---

## 6. Proposed method — RF-Filter MLP

### 6.1. Tổng quan pipeline

```mermaid
flowchart TD
 A[OpenML dataset] --> B[Stratified split & training cap]
 B --> C[Train-only fit: QuantileTransformer]
 C --> D[Nested Gaussian noise injection]
 D --> E[XGBoost: all columns]
 D --> F[MLP: all columns]
 D --> G[RF fit on train + labels]
 D --> H[Uniform random selection]
 G --> I[Top-k columns]
 H --> J[Random k columns]
 I --> K[Shared MLP training protocol]
 J --> L[Shared MLP training protocol]
 E --> M[Evaluation]
 F --> M
 K --> M
 L --> M
```

### 6.2. Quy trình chi tiết

1. Nhận training, validation, test đã preprocessing và noise injection từ pipeline chung.
2. Fit Random Forest bằng X_train và y_train; đọc importance scores. Không đưa validation/test vào selector.
3. Xếp hạng cột giảm dần, tie-break theo index; lấy Top-k và sắp selected indices theo thứ tự input ban đầu.
4. Dùng cùng indices để lấy cột từ train, validation, test. Không tính lại importance trên validation/test.
5. Khởi tạo MLP với input dimension k; dùng cấu hình đã chọn cho neural baseline trên dataset tương ứng.
6. Huấn luyện với early stopping theo validation; đánh giá test sau freeze protocol. Lưu selected indices, ranking, metrics và thời gian.

Ở E2/N0, k = d₀ nên selection là identity; không cần fit RF hoặc chạy lại cùng MLP chỉ để có ba đường trùng nhau. E1 là phép thử riêng với k = ceil(0.7d₀).

### 6.3. Giả định feature budget

E2 biết d₀ từ thiết kế synthetic experiment và giữ đúng d₀ feature, nhưng selector không được biết danh tính các cột noise. Đây là **oracle-informed feature budget**, không phải leakage từ test. Nó làm cho bài toán dễ kiểm soát nhưng giới hạn applicability ngoài thực tế, nơi không biết trước số feature thực sự hữu ích. Một phương án future work là lựa chọn k trên validation, với protocol đánh giá tương ứng.

---

## 7. Data protocol

### 7.1. Dataset shortlist

Dữ liệu tham chiếu từ INRIA SODA benchmark data card [5] theo plan, **chưa phải thống kê đã tải và xác nhận**.

| Dataset | OpenML ID đề xuất | Samples tham chiếu | Features tham chiếu |
|---|---:|---:|---:|
| pol | 44122 | 10.082 | 26 |
| MiniBooNE | 44128 | 72.998 | 50 |
| jannis | 45021 | 57.580 | 54 |

Các ID, số lớp, class balance, missing/constant values, duplicate policy, schema và số samples sau xử lý phải xác nhận khi preflight. Không tự bổ sung mô tả domain/target nếu chưa đọc metadata tương ứng. Nếu không phù hợp, dùng dataset dự phòng theo plan và ghi lý do trước khi xem test performance.

### 7.2. Data splits và training cap

Dùng stratified train/validation/test 70/15/15; stratification nhằm giữ tỷ lệ lớp tương đối ổn định giữa các tập. Training set được giới hạn 10.000 samples bằng stratified subsampling nếu vượt cap. Validation/test giữ nguyên; các mẫu train không được chọn không chuyển sang test. Mọi model, noise conditions và repeat seeds dùng cùng split/subsample indices.

Train dùng học tham số, transformer và feature selector; validation dùng tuning, early stopping; test dùng đánh giá protocol đã khóa. Nếu có duplicate rows xuyên split, cần kiểm tra rủi ro leakage trước khi freeze.

### 7.3. Quantile transformation

Feature có scale và phân phối khác nhau; nếu thêm trực tiếp N(0,1) vào dữ liệu thô, noise có thể có thang đo rất khác dữ liệu gốc. Plan chọn `QuantileTransformer(output_distribution="normal")` [6], fit trên training subsample và áp dụng cho val/test. Về trực giác, biến đổi ánh xạ thứ hạng/quantile thực nghiệm của mỗi feature sang quantile của phân phối chuẩn. Không bảo đảm mọi cột trở thành Gaussian hoàn hảo, nhất là dữ liệu rời rạc/ties. Nếu cần impute missing values, imputer cũng fit chỉ trên train.

Tất cả model nhận cùng transformed feature space; noise được sinh sau transformation và không refit transformer theo noise level. `n_quantiles = min(1000,n_train)` là đề xuất cần freeze trong config.

### 7.4. Nested Gaussian noise

Định nghĩa Z ∈ R^(n×d₀), với các phần tử IID N(0,1), độc lập X và y theo quy trình sinh. Mỗi split có noise stream riêng; với mỗi dataset và repeat seed, N25, N50 và N100 dùng các prefix của cùng matrix Z. Nhãn không đổi.

| Condition | Noise columns dₙ | Tổng cột trước selection |
|---|---:|---:|
| N0 | 0 | d₀ |
| N25 | ceil(0.25d₀) | d₀ + dₙ |
| N50 | ceil(0.50d₀) | d₀ + dₙ |
| N100 | d₀ | 2d₀ |

Với pol và d₀=26 (giả sử metadata xác nhận): N25 thêm 7 cột, N50 thêm 13 cột, N100 thêm 26 cột. Do làm tròn, noise ratio thực tế tại N25 là 7/26, không đúng tuyệt đối 25%. N100 có 26 original và 26 noise, tức noise chiếm 50% tổng cột, không phải 100% tổng cột.

Noise mask chỉ dùng để tính diagnostic. Noise độc lập trong cơ chế sinh không có nghĩa sample correlation luôn đúng bằng 0. Nested injection giúp phép so sánh giữa các mức noise không bị thay toàn bộ noise realization.

---

## 8. Experimental design

### 8.1. E1 — Clean Feature Selection

Mục đích: kiểm tra tác động của giảm số chiều ngay cả khi chưa có synthetic noise. Giữ k = ceil(0.7d₀) cho M3 và M4. E1 không khẳng định 30% feature gốc là irrelevant; đây là tỷ lệ pruning được chọn trước trong PoC.

| Model | Input |
|---|---|
| M1 XGBoost | Toàn bộ d₀ |
| M2 MLP | Toàn bộ d₀ |
| M3 RF-Filter MLP | RF Top-ceil(0.7d₀) |
| M4 Random-Selection MLP | Random ceil(0.7d₀) |

Nếu M3 kém M2, có thể vì pruning bỏ tín hiệu hữu ích; nếu M3 hơn M4, ranking có thể giúp tìm tập con tốt hơn random. Các diễn giải này phải đối chiếu dữ liệu thực nghiệm.

### 8.2. E2 — Noise Robustness Stress Test

Mục đích: đo performance khi noise tăng, giữ ngân sách feature của M3/M4 không đổi qua tất cả conditions.

| Condition | XGBoost | MLP | RF-Filter MLP | Random-Selection MLP |
|---|---:|---:|---:|---:|
| N0 | d₀ | d₀ | d₀ (identity) | d₀ (identity) |
| N25/N50/N100 | d₀+dₙ | d₀+dₙ | Top-d₀ | Random d₀ |

**Ví dụ pol (d₀=26, minh họa theo metadata):**

| Condition | Tổng cột | M2 | M3/M4 |
|---|---:|---:|---:|
| E1 clean | 26 | 26 | 19 |
| E2 N0 | 26 | 26 | 26 |
| E2 N25 | 33 | 33 | 26 |
| E2 N50 | 39 | 39 | 26 |
| E2 N100 | 52 | 52 | 26 |

Không lấy E1 clean (19 cột) làm baseline cho E2 (26 cột), vì sẽ trộn ảnh hưởng noise với thay đổi selection budget.

### 8.3. Tuning, fairness và reproducibility

Pilot dùng validation, không mở test để quyết định. M1 và M2 tuning tối đa năm ứng viên mỗi model/dataset trên clean validation, primary metric Accuracy. Sau tuning, freeze hyperparameters, preprocessing, noise policy và seeds. M3/M4 dùng chung cấu hình MLP; selector RF đề xuất 300 cây, chưa chốt trước pilot. Early stopping dùng cùng quy tắc, không yêu cầu số epoch thực tế phải giống nhau. Cùng train split, noise realization và budget theo protocol, không có nghĩa mọi model có compute hoặc số parameters bằng nhau.

Repeat seeds đề xuất [42,21,84], split seed 42, subsample seed 43; seed streams cho noise, MLP, XGBoost, RF và random selection phải được derive và log. Ba repeats trên một fixed split phản ánh variability có điều kiện trên split đó, không phải ba independent data splits.

E2 mỗi dataset/repeat cần 2 predictor fits ở N0 và 12 ở ba noisy conditions. E1 thêm 2 fits (RF và Random). Tổng 16 unique predictor fits/dataset/repeat, tức 144 cho 3 datasets và 3 repeats; cộng tối đa 30 tuning fits và 36 RF selector fits thành 210 fits kế hoạch. Pilot/debug không tính. E2/N0 alias không là independent runs.

Local-first, Kaggle-ready là chiến lược engineering, không phải đóng góp khoa học: một source code, chạy local hoặc Kaggle sau benchmark, log hardware/device/thread count và config. Runtime chỉ được so sánh trực tiếp trong môi trường tương đương.

---

## 9. Evaluation metrics — đo gì và vì sao?

### 9.1. Predictive metrics

Accuracy = (TP+TN)/(TP+TN+FP+FN). Accuracy là primary metric theo plan, nhưng có thể che khuất lỗi trên lớp thiểu số.

Precision_c = TP_c/(TP_c+FP_c); Recall_c = TP_c/(TP_c+FN_c); F1_c = 2·Precision_c·Recall_c/(Precision_c+Recall_c). Macro-F1 là trung bình F1 của các lớp, cho mỗi lớp trọng số ngang nhau. Quy định xử lý zero division nhất quán. ROC-AUC (nếu triển khai) đánh giá khả năng ranking theo probability/score trên các thresholds; không tính từ hard labels.

### 9.2. Robustness và paired differences

Giả sử Accuracy lưu dạng [0,1]. Với mỗi dataset, model và repeat seed:

- Absolute drop (pp) = 100 × (Acc_N0 − Acc_Nx).
- Relative degradation (%) = 100 × (Acc_N0 − Acc_Nx)/Acc_N0, NA nếu mẫu số 0.
- Δ_RF (pp) = 100 × (Acc_RF-MLP − Acc_MLP).
- Δ_Ranking (pp) = 100 × (Acc_RF-MLP − Acc_Random-MLP).

Ví dụ hoàn toàn giả lập: MLP clean 0.90, noisy 0.80, RF noisy 0.86, Random noisy 0.81. Absolute drop của MLP là 10 pp, relative degradation 11.11%, Δ_RF=6 pp, Δ_Ranking=5 pp. RF drop là 4 pp nếu dùng đúng identity N0=0.90 cùng seed. Đừng dùng số minh họa này trong Results.

Tính chênh lệch theo matched seed trước khi tổng hợp. Drop âm nghĩa là Accuracy noisy tăng, không được cắt về 0. Δ_Ranking dương là bằng chứng mô tả ủng hộ RF ranking trong điều kiện tương ứng, không phải tự động statistical significance.

### 9.3. Feature selection diagnostics

Original retention = selected original / d₀. Noise rejection = (dₙ − selected noise)/dₙ; NA ở N0/E1. Khi giữ đúng k=d₀, số original bị bỏ bằng số noise giữ lại: hai diagnostic liên hệ toán học và không được xem như hai bằng chứng độc lập.

Với uniform random selection, mỗi feature có xác suất được chọn k/(d₀+dₙ). Do đó kỳ vọng retention = k/(d₀+dₙ), rejection = 1 − k/(d₀+dₙ). Với tỷ lệ lý tưởng 25%, 50%, 100% và k=d₀, retention xấp xỉ 80%, 66.7%, 50%; rejection xấp xỉ 20%, 33.3%, 50%. Dùng actual dₙ (đã ceil) khi đối chiếu. Ba repeats có thể dao động quanh kỳ vọng; không yêu cầu observed rates bằng đúng kỳ vọng.

Original retention cao không bảo đảm Accuracy cao. Một original feature có thể dư thừa; một cột ít nhưng quan trọng bị bỏ có thể làm giảm performance mạnh.

### 9.4. Compute và thống kê

Selector time, predictor fit time và total fit time = selector + predictor (không gồm tải/preprocessing theo plan). Ghi metadata môi trường, synchronize CUDA khi đo nếu dùng GPU. Không so thời gian CPU laptop với GPU Kaggle để kết luận thuật toán nhanh hơn.

Báo cáo mean ± sample standard deviation qua ba repeat seeds. Mean = Σaᵢ/r; sample SD = sqrt(Σ(aᵢ−mean)²/(r−1)) với r≥2. SD không phải confidence interval; nếu chỉ một seed thì SD=NA. Không dùng ba seeds để khẳng định significance mạnh. Phân tích theo dataset trước, không gộp tùy tiện các test samples khác domain.

---

## 10. Results — khung điền kết quả sau thực nghiệm

**CHƯA CÓ KẾT QUẢ THỰC TẾ.** Các bảng dưới đây là template, không được điền số dự đoán hoặc dùng làm bằng chứng. Dùng `NA` khi không áp dụng và `PENDING` khi chưa có dữ liệu.

### 10.1. E1 — Clean Feature Selection

| Dataset | XGBoost | MLP | RF-Filter MLP (70%) | Random-Selection MLP (70%) |
|---|---|---|---|---|
| pol | PENDING | PENDING | PENDING | PENDING |
| MiniBooNE | PENDING | PENDING | PENDING | PENDING |
| jannis | PENDING | PENDING | PENDING | PENDING |

**Figure 1:** grouped bar chart hoặc dot plot, Accuracy mean ± SD; caption nêu k=ceil(0.7d₀) ở hai phương pháp selection. Bảng Macro-F1 để backup hoặc report. Khi điền, trả lời: giảm chiều có ảnh hưởng ra sao; RF ranking có hơn Random Selection hay không; pattern có nhất quán giữa datasets không?

### 10.2. E2 — Noise robustness

Lặp bảng sau cho mỗi dataset (mỗi ô Accuracy mean ± SD, kèm số runs nếu thiếu).

| Model | N0 | N25 | N50 | N100 |
|---|---|---|---|---|
| XGBoost | PENDING | PENDING | PENDING | PENDING |
| MLP | PENDING | PENDING | PENDING | PENDING |
| RF-Filter MLP | Alias MLP N0 | PENDING | PENDING | PENDING |
| Random-Selection MLP | Alias MLP N0 | PENDING | PENDING | PENDING |

**Figure 2:** ba panels theo dataset, x-axis noise ratio theo thiết kế, y-axis test Accuracy, bốn đường mean ± SD. Hiển thị rõ baseline trùng nhau tại N0 của các MLP; ghi actual ratio nếu ceil gây lệch đáng kể. Không làm mượt curve hay chọn trục gây hiểu nhầm. Cùng noise level, so sánh độ chênh lệch tuyệt đối và degradation theo baseline riêng của từng model.

### 10.3. Paired comparison table

| Dataset | Condition | Drop MLP (pp) | Drop XGBoost (pp) | Δ_RF (pp) | Δ_Ranking (pp) |
|---|---|---|---|---|---|
| [dataset] | [N25/N50/N100] | PENDING | PENDING | PENDING | PENDING |

Tạo dòng cho mọi tổ hợp dataset/noisy condition thực sự hoàn thành. Báo cáo paired mean ± SD; không tính Δ bằng cách ghép các runs từ seed khác hoặc bỏ runs bất lợi.

### 10.4. Diagnostics và cost

| Dataset | Condition | Selector | Original retention | Noise rejection | Selector time | MLP fit time | Total fit time |
|---|---|---|---|---|---|---|---|
| [dataset] | [condition] | RF / Random | PENDING | PENDING | PENDING | PENDING | PENDING |

**Figure 3:** stacked bars selected original/noise counts hoặc plot retention/rejection có expected Random Selection reference. Chỉ chọn một cách trình bày chính để tránh trùng lặp. Bảng runtime nên ghi device/environment rõ ràng. Với N0/E1, noise rejection = NA.

---

## 11. Discussion, Limitations và Conclusion

### 11.1. Khung diễn giải theo kết quả thật

| Kết quả có thể quan sát | Diễn giải cần kiểm tra | Không được kết luận vội |
|---|---|---|
| MLP drop lớn hơn XGBoost | Ủng hộ xu hướng Finding 2 trong thiết lập nhóm | Mọi neural network luôn kém cây |
| RF-MLP tốt hơn MLP và Random | Ranking có thể giúp giảm tác động của noise | RF là selector tốt nhất hoặc thuật toán mới |
| RF-MLP tốt hơn Random nhưng kém MLP | Ranking có ích tương đối, nhưng pruning vẫn gây tổn thất | Phương pháp đã cải thiện robustness |
| RF loại được nhiều noise nhưng Accuracy không tăng | Kiểm tra loại nhầm original features, tương tác feature, MLP training | Diagnostic tốt đồng nghĩa dự đoán tốt |
| RF và Random gần nhau | Tác động của giảm chiều có thể quan trọng, hoặc ranking chưa tốt | Hai phương pháp tương đương thống kê |
| MLP không suy giảm khi noise tăng | Kiểm tra regularization, sample size, seed, metric và generator; báo cáo trung thực | Thí nghiệm sai chỉ vì khác paper |
| RF có Accuracy tốt nhưng fit time lớn | Có trade-off giữa chất lượng và compute | Pipeline luôn hiệu quả hơn về tốc độ |

Phân tích theo từng dataset trước, sau đó tìm pattern chung. Đối chiếu H1–H4 với bảng/figure cụ thể. Nêu rõ số runs, seeds, thay đổi protocol và lỗi được phát hiện. Nếu kết quả khác kỳ vọng, thảo luận điều kiện thực nghiệm thay vì tự thay dataset, k hoặc hyperparameters dựa vào test.

### 11.2. Threats to validity — có thể viết trước

- **Internal validity:** finite-sample spurious correlations; MDI bias; khác biệt input dimension/parameter count; hạn chế tuning budget và việc reuse clean hyperparameters trên noisy data. Giảm rủi ro bằng shared splits, shared nested noise, matched k, train-only fit và locked protocol.
- **Construct validity:** robustness chỉ được đo bằng performance sau khi thêm cột Gaussian độc lập ở train/val/test; không đo adversarial, inference-only corruption hoặc feature nhiễu tương quan. Original retention không phải informative retention.
- **External validity:** ba datasets numerical classification được chọn và training cap 10.000; khó khái quát cho dữ liệu hỗn hợp categorical, regression, multiclass, dataset lớn hoặc mọi neural architecture. Oracle-informed k hạn chế khả năng áp dụng trực tiếp vào dữ liệu thật.
- **Statistical conclusion validity:** ba repeat seeds trên fixed split, không phải independent dataset splits; descriptive mean ± SD, chưa đủ cơ sở khẳng định statistical significance hoặc equivalence. Runtime phụ thuộc môi trường và thread/device settings.
- **Reproducibility:** library versions, config ID, split indices, seed streams, selected columns, Git commit và environment metadata cần lưu; determinism tuyệt đối giữa phần cứng không được đảm bảo.

### 11.3. Future work

Sau khi hoàn thành PoC, có thể nghiên cứu k theo validation (không dùng test), permutation importance để đối chiếu MDI, nhiều independent splits/seeds, thêm dataset hoặc categorical features, các dạng noise khác và các kiến trúc neural network khác. Đây là định hướng tương lai, không thêm vào sprint nếu chưa hoàn thành scope chính.

### 11.4. Conclusion — template chưa chốt

> Đồ án khảo sát [số dataset thực tế] với [số repeats thực tế] nhằm kiểm tra tác động của synthetic irrelevant features lên MLP và đánh giá RF-based feature selection. Kết quả cho thấy [bằng chứng trả lời RQ1]. So với MLP và Random Selection, RF-Filter MLP [kết quả định lượng và điều kiện cụ thể]. Diagnostics chỉ ra [phát hiện về selector], đi kèm [trade-off compute]. Trong phạm vi thiết lập này, [kết luận có điều kiện]. Nghiên cứu còn giới hạn bởi [limitations chính].

Không sử dụng template nguyên trạng trong bài nộp; điền dựa trên final tables và kiểm tra từng claim.

---

## 12. Slide blueprint — 11 slides, 12 phút nội dung

Mỗi slide gồm nội dung ngắn trên màn hình và ý giải thích khi nói. Không copy toàn bộ lý thuyết từ tài liệu lên slide. Tên đề tài giữ nguyên tên đã đăng ký; các tiêu đề slide có thể dùng tiếng Anh nhất quán. Bố cục/thời gian theo plan cuối, tổng khoảng 12 phút chưa tính chuyển tiếp; rehearsal nhắm 12–13 phút.

| Slide / thời gian | Nội dung hiển thị | Visual đề xuất | Talking points |
|---|---|---|---|
| 1 — Title (0:20) | Tên đề tài, team, NeurIPS 2022 | Title tối giản | Giới thiệu vấn đề và trọng tâm feature selection |
| 2 — Motivation & RQs (1:00) | Tabular data có irrelevant features; RQ1–RQ3, RQ4 phụ | Bảng nhỏ với original/noise columns | Vì sao dữ liệu nhiều cột chưa chắc tốt; câu hỏi nghiên cứu |
| 3 — Foundational paper (0:50) | 3 findings; highlight Finding 2; empirical extension | Figure 4 bản hội nghị hoặc Figure 5 arXiv v1, ghi nguồn | Phân biệt điều paper đã làm và phần nhóm đánh giá thêm |
| 4 — Data protocol (1:20) | 3 datasets, 70/15/15, train cap 10K, train-only transformation | Dataset table + split diagram | Metadata phải cập nhật sau preflight; fixed split; không leakage |
| 5 — Experimental design (1:00) | E1 k=70%; E2 k=d₀; noise 0/25/50/100% | Nested noise diagram + k table | E1 không là N0 của E2; N100 gấp đôi số cột |
| 6 — Models & method (1:20) | XGBoost, MLP, RF-Filter MLP, RF importance → Top-k → MLP | Four-branch pipeline | RF chỉ làm selector, MLP là predictor; k là oracle-informed |
| 7 — Controls & metrics (1:00) | Random-k; clean tuning; shared seeds/splits/noise; Accuracy, Δ_RF, Δ_Ranking | Protocol diagram | Random giúp phân biệt ranking và giảm chiều; không dùng test tuning |
| 8 — E1 results (1:20) | Accuracy và key observation | Figure 1, chờ số thật | Đọc kết quả clean, so sánh RF vs Random vs MLP |
| 9 — E2 results (1:40) | Robustness curves + paired differences | Figure 2, chờ số thật | Trả lời RQ1–RQ3, nêu pattern theo dataset |
| 10 — Diagnostics & discussion (1:20) | Noise rejection, retention, cost, failure cases | Figure 3 + runtime table | Trả lời RQ4; giải thích trade-off và MDI bias |
| 11 — Conclusion (0:50) | Findings có bằng chứng, limitations, future work | 3–4 câu ngắn | Kết luận theo phạm vi, không claim universal superiority |

### 12.1. Speaker notes nháp cho slides 1–7

**Slide 1:** Nhóm nghiên cứu khả năng cải thiện độ bền của neural network trên dữ liệu dạng bảng trước các feature không liên quan. Đề tài dựa trên một phát hiện trong nghiên cứu NeurIPS 2022 và tập trung vào kiểm chứng bằng thí nghiệm có đối chứng.

**Slide 2:** Không phải cột dữ liệu nào cũng có giá trị dự đoán. Khi bổ sung cột ngẫu nhiên, mô hình vẫn phải học trên input lớn hơn, và có thể khai thác tương quan tình cờ. Nhóm muốn biết MLP bị ảnh hưởng ra sao so với XGBoost, feature selection có cải thiện hay không và ranking của RF có tốt hơn giảm chiều ngẫu nhiên hay không.

**Slide 3:** Paper phân tích ba đặc tính liên quan đến khoảng cách giữa neural networks và tree-based models. Nhóm chỉ tập trung Finding 2 về uninformative features. Tác giả đã sử dụng RF importance và Gaussian noise; nhóm không đề xuất hai kỹ thuật mới mà đánh giá pipeline chọn feature sau khi thêm nhiễu, có đối chứng cùng số feature và phân tích chi phí.

**Slide 4:** Nhóm dự kiến chọn ba numerical classification datasets từ benchmark, chia stratified 70/15/15 và giới hạn training set ở 10.000 mẫu. QuantileTransformer được fit trên train để giảm khác biệt scale trước khi thêm noise. Tất cả mô hình dùng chung split và training subsample; validation dùng tuning và test chỉ đánh giá cuối. [Cập nhật số liệu chính xác sau preflight.]

**Slide 5:** Nhóm tách hai thí nghiệm. E1 kiểm tra việc bỏ khoảng 30% feature trên dữ liệu clean. E2 bổ sung Gaussian noise tăng dần, với selector luôn giữ số cột bằng số feature gốc. Các mức noise dùng prefix của cùng matrix để kiểm soát realization. Tại N0, ba biến thể MLP có cùng input nên dùng chung baseline.

**Slide 6:** XGBoost đại diện tree-based models, MLP là neural baseline. Với phương pháp đề xuất, Random Forest được fit trên training data để xếp hạng các feature theo impurity-based importance. Top-k được áp dụng cho cả train, validation, test, sau đó một MLP cùng training protocol được huấn luyện. RF không phải mô hình dự đoán cuối cùng. Biết d₀ là giả định từ thiết kế synthetic experiment.

**Slide 7:** Random Selection chọn cùng k nhưng không dùng nhãn, giúp đối chiếu lợi ích của ranking. MLP variants giữ chung hidden architecture và hyperparameters; các cấu hình được chọn trên clean validation rồi khóa. Nhóm dự kiến báo cáo Accuracy, Macro-F1, chênh lệch theo matched seeds và diagnostics. Ba seeds được dùng cho thống kê mô tả trên một fixed split.

Các notes trên là bản nháp ý nói, không phải lời thoại cố định; cần luyện để đạt timing và đổi sang thì quá khứ sau khi protocol thực tế đã hoàn thành. Slides 8–11 chỉ viết speaker notes sau khi có final results.

---

## 13. Phân công nội dung và thứ tự học

**Research & Methodology Lead:** phụ trách sections 1–5, 7 và phần học thuật của 8, 11; slides 1–4. Đọc paper Section 3–5 và appendix, đối chiếu Figure 4/5 đúng phiên bản, làm rõ taxonomy/MDI, xác minh dataset metadata. Deliverable ngày 1–2 là draft có citations, không chỉ bản slide.

**Technical & Experiment Lead:** phụ trách review sections 4, 6–9, chốt protocol thực tế, bàn giao CSV/figures/config; slides 5–7. Không cần tự viết toàn bộ báo cáo; ưu tiên implementation, kiểm tra tính đúng đắn của claims và hỗ trợ giải thích technical failure cases.

**Evaluation, Report & Presentation Lead:** dựng skeleton theo sections 10–12 ngay ngày 1; đọc trước metrics ở section 9 để hiểu cách kiểm chứng; viết Results/Discussion/Conclusion sau khi nhận artifacts, phụ trách slides 8–11 và rehearsal. Thử chạy lại một configuration theo README nếu có thể.

### Thứ tự học đề xuất cho cả nhóm

1. Hiểu supervised learning trên tabular data, phân biệt feature/target, irrelevant/redundant.
2. Đọc paper, tập trung Finding 2 và phân biệt finding của tác giả với giả thuyết của nhóm.
3. Hiểu MLP, cây quyết định, Random Forest và XGBoost ở mức giải thích cơ chế; hiểu MDI và limitation.
4. Tự vẽ lại pipeline, giải thích train-only fit và nested noise.
5. Tính tay ví dụ E1/E2 với pol và một ví dụ Accuracy drop/paired difference.
6. Học cách đọc robustness curves, diagnostics, mean ± SD; phân biệt limitation với bug.

Hai Content Leads cần cùng Technical Lead xác nhận cách dùng thuật ngữ và protocol trước khi freeze. Không chờ kết quả để viết phần 1–9, nhưng cũng không biến proposal thành báo cáo đã hoàn thành.

---

## 14. Q&A tự kiểm tra

| Câu hỏi | Ý trả lời cốt lõi |
|---|---|
| Tại sao dùng MLP khi XGBoost có thể tốt hơn? | Đề tài kiểm tra biện pháp giảm một nhược điểm của MLP, không chỉ tìm Accuracy cao nhất. |
| RF và XGBoost khác nhau thế nào? | RF là bagging/randomized trees; XGBoost là sequential gradient boosting. RF chỉ làm selector trong M3. |
| Noise 100% nghĩa là gì? | Thêm số cột noise bằng số cột gốc, không phải toàn bộ input là noise. |
| Noise độc lập sao vẫn ảnh hưởng? | Mẫu hữu hạn có tương quan ngẫu nhiên; model có thể khớp noise; input dimension tăng. |
| Vì sao không dùng E1 làm baseline E2? | k khác nhau; dùng E1 sẽ confound tác động của noise với số feature giữ lại. |
| Tại sao N0 ba MLP giống nhau? | E2 dùng k=d₀, identity selection, cùng input order và training config; alias không là run độc lập. |
| Có biết trước noise không? | Biết số chiều gốc để đặt budget, nhưng selector không biết noise mask/danh tính cột; giới hạn applicability. |
| Vì sao cần Random Selection? | Kiểm soát k để đánh giá ranking so với giảm chiều ngẫu nhiên. |
| RF importance có chắc đúng? | Không; MDI phụ thuộc model, high cardinality, correlations và sampling. |
| Vì sao chỉ fit transformer/selector trên train? | Tránh khai thác thông tin validation/test trong quá trình học dữ liệu hoặc ranking. |
| Ba seed có chứng minh significant? | Không; mean ± SD là mô tả variability trên fixed split. |
| Nếu phương pháp thất bại? | Báo cáo bằng chứng và phân tích failure cases, không tune hậu nghiệm theo test. |
| Có tái hiện toàn bộ paper không? | Không; partial reproduction và empirical extension với dataset/split/tuning budget riêng. |
| Có giải quyết rotation invariance không? | Không đo rotation, không claim xử lý Finding 3. |
| Phương pháp có mới không? | Đóng góp là controlled evaluation trong phạm vi đồ án, không claim thuật toán mới hay ưu tiên lịch sử. |
| GPU có bắt buộc? | Không; RF/preprocessing dùng CPU, MLP nhỏ có thể chạy CPU; chọn môi trường sau pilot benchmark. |

---

## 15. References và hướng đọc

1. Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). *Why do tree-based models still outperform deep learning on typical tabular data?* NeurIPS 2022, Datasets and Benchmarks Track. [Bản hội nghị](https://papers.nips.cc/paper_files/paper/2022/hash/0378c7692da36807bdec87ab043cdadc-Abstract.html), [DOI](https://doi.org/10.52202/068431-0037), [arXiv v1 HTML](https://arxiv.org/html/2207.08815). Section 5.3, Figure 4 (bản hội nghị) / Figure 5 (arXiv v1); Appendix A.1/A.3/A.4.2 của preprint. [Repository](https://github.com/LeoGrin/tabular-benchmark).
2. Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System.* KDD 2016. [DOI](https://doi.org/10.1145/2939672.2939785).
3. Breiman, L. (2001). *Random Forests.* Machine Learning, 45, 5–32. [DOI](https://doi.org/10.1023/A:1010933404324). Tài liệu đọc thêm về cơ chế RF.
4. scikit-learn. [Permutation feature importance](https://scikit-learn.org/stable/modules/permutation_importance) và [MDI vs permutation importance example](https://scikit-learn.org/stable/auto_examples/inspection/plot_permutation_importance.html). Tham khảo để hiểu hạn chế của impurity-based ranking.
5. INRIA SODA. [Tabular Benchmark data card](https://huggingface.co/datasets/inria-soda/tabular-benchmark); OpenML IDs [44122](https://www.openml.org/d/44122), [44128](https://www.openml.org/d/44128), [45021](https://www.openml.org/d/45021). Metadata theo plan; chưa tải xác minh trong lần soạn tài liệu này.
6. scikit-learn. [QuantileTransformer documentation](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.QuantileTransformer.html). Tài liệu đọc thêm để triển khai preprocessing.
7. PyTorch. [BCEWithLogitsLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html). Tài liệu đọc thêm về loss cho binary classification.

**Ghi chú nguồn:** protocol, dataset shortlist, k policy, metrics và phân công dựa trên file plan cuối của nhóm; phần giải thích ML là kiến thức nền bổ sung. Paper NeurIPS, arXiv v1 và hạn chế MDI đã được đối chiếu khi soạn; các reference đọc thêm không phải systematic literature review. Chưa xác nhận hyperparameters, dataset schemas, runtime, rubric hoặc kết quả bằng thực nghiệm. Trước khi nộp, nhóm cần đọc và kiểm tra từng nguồn được sử dụng trong final report.
