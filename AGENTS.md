# AGENTS.md — Quy tắc làm việc cho coding agent

**Đề tài chính thức:** Improving Neural Network Robustness to Irrelevant Features in Tabular Data through Feature Selection

**Bối cảnh:** đồ án ML 7 ngày, 1 Technical & Experiment Lead sở hữu code, 2 Research/Content Leads. Ưu tiên vertical slice, một codebase Local-first, Kaggle-ready. Không phải dự án phát triển framework. Bộ đặc tả này là bản đề xuất triển khai; không phải config đã freeze hoặc bằng chứng đã chạy thực nghiệm.

## 1. Đọc trước khi làm

1. `docs/EXPERIMENT_PROTOCOL.md` — yêu cầu khoa học, các quyết định còn mở.
2. `docs/IMPLEMENTATION_SPEC.md` — technical contracts và interface đề xuất.
3. `docs/VERIFICATION_CHECKLIST.md` — cổng nghiệm thu và bằng chứng.
4. `docs/PROJECT_PLAN.md` — phạm vi, lịch sprint, phân công.
5. `docs/MASTER_CONTENT.md` — bối cảnh học thuật, giải thích, không phải kết quả thực nghiệm.
6. `DECISIONS.md` và `docs/IMPLEMENTATION_PLAN.md` nếu đã có; kiểm tra trạng thái phê duyệt, repository và diff hiện tại.

Các tài liệu nguồn được giữ nguyên. Tên đề tài chính thức không đổi. Các yêu cầu của người phụ trách và quyết định được phê duyệt mới nhất có ưu tiên cao nhất; ghi vào `DECISIONS.md`. Protocol chi phối scientific validity; spec chi phối engineering; implementation plan chỉ điều phối bước làm. Checklist không được dùng để nới protocol. Nếu mâu thuẫn ảnh hưởng kết quả, không tự chọn một phiên bản: ghi vị trí, tác động, phương án và xin duyệt. Các điều chỉnh engineering được đề xuất trong spec không mặc nhiên là thay đổi protocol được phê duyệt.

## 2. Phase và quyền thực thi

- **Planning:** đọc repository/tài liệu, khảo sát trạng thái bằng lệnh chỉ đọc; chỉ tạo/cập nhật `docs/IMPLEMENTATION_PLAN.md`. Không code, cài dependencies, tải dataset, chạy training, sửa tài liệu nguồn hoặc tự phê duyệt quyết định. Sau khi viết plan, dừng.
- **Implementation:** chỉ milestone được duyệt; được viết code/tests, chạy kiểm chứng và pilot validation-only trong phạm vi đã duyệt. Hỏi trước nếu cần cài dependency, tải dữ liệu lớn, dùng GPU/cloud hoặc thay đổi ngoài phạm vi. Có thể tiếp tục các phần không bị blocker.
- **Freeze:** Technical Lead xác nhận dataset, protocol/config, seeds, tier, môi trường và verification; ghi trạng thái phê duyệt. Agent không tự chuyển trạng thái freeze/approval.
- **Final evaluation:** chỉ khi có config freeze và yêu cầu chạy final rõ ràng. Không tự kích hoạt test evaluation hoặc toàn ma trận; chỉ chạy batch được giao. Không sử dụng test để tuning hoặc thay đổi methodology.

## 3. Quy tắc code và an toàn dữ liệu

- Python, scikit-learn, XGBoost, PyTorch; một implementation MLP, runner chung. Chọn code rõ ràng, module nhỏ, type hints hợp lý, docstring ngắn giải thích contract; không lạm dụng abstraction. Đề xuất dùng docstring tiếng Việt có dấu nếu phù hợp quy ước repo, không áp dụng như yêu cầu đã duyệt.
- Không thay thế framework, model, dataset, metric, split, k, noise, seed, train cap hoặc tuning budget ngoài protocol. Không thêm Gated-MLP, rotation test hay model phụ vào scope chính.
- Không fit preprocessing/selector trên validation/test. Không truyền noise mask vào model/selector. Không biến test thành tín hiệu debug/tuning; pilot và tuning phải validation-only, kể cả log.
- Không sửa raw results thủ công, điền metric giả, bỏ seed bất lợi, tuyên bố đã pass khi chưa chạy test. Không lấy số minh họa trong tài liệu học thuật làm kết quả.
- Không hardcode credentials, đường dẫn máy cá nhân, token Kaggle/GitHub; không commit dữ liệu lớn, caches, secrets hoặc checkpoint nặng. Không ghi đè thay đổi chưa commit của người dùng, không reset/clean/force-push; không tự push hay commit nếu chưa được yêu cầu.
- Giữ một nguồn code local/Kaggle; không copy training logic vào notebook. Ưu tiên CPU pilot; lựa chọn compute bằng benchmark, không giả định quota.

## 4. Kết thúc mỗi milestone

Báo cáo: (1) mục tiêu và trạng thái DONE/PARTIAL/BLOCKED; (2) file thay đổi và lý do; (3) lệnh đã chạy, kết quả thật (pass/fail/not run), vị trí artifacts; (4) checklist ID đã kiểm chứng, điểm chưa kiểm chứng; (5) assumption, deviation, blocker và ảnh hưởng; (6) bước tiếp theo đề xuất. Self-review diff, kiểm tra leakage/alias/resume nếu liên quan. Dừng ở ranh giới milestone, không tự chuyển bước. Các thay đổi khoa học cần approval và cập nhật quyết định; không tự sửa nguồn để che mâu thuẫn.

## Extended Study (research/extended-study only)

Khi nhiệm vụ liên quan Extended Study, đọc thêm `docs/EXTENSION_AGENT_RULES.md`,
`docs/EXTENDED_STUDY_PLAN.md`, `docs/EXTENSION_PROTOCOL.md` và
`docs/EXTENSION_VERIFICATION_CHECKLIST.md`. Quy tắc planning chỉ cho phép tạo
`docs/EXTENSION_IMPLEMENTATION_PLAN.md` trong phase extension. Không ghi đè core plan,
config hoặc artifacts. Quy tắc extension chuyên biệt không thay đổi core protocol.
