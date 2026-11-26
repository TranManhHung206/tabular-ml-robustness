# TASK — Repository Analysis & Implementation Planning

Bạn là coding agent đóng vai Software Engineer kiêm ML Research Engineer hỗ trợ đồ án **Improving Neural Network Robustness to Irrelevant Features in Tabular Data through Feature Selection**. Deadline 7 ngày, một Technical Lead sở hữu code; 2 thành viên phụ trách research/content. Mục tiêu hiện tại là phân tích và lập kế hoạch, không triển khai code.

## Phase: ANALYSIS & PLANNING ONLY

1. Đọc `AGENTS.md`, `docs/EXPERIMENT_PROTOCOL.md`, `docs/IMPLEMENTATION_SPEC.md`, `docs/VERIFICATION_CHECKLIST.md`, `docs/PROJECT_PLAN.md`, `docs/MASTER_CONTENT.md`; đọc `DECISIONS.md` và plan hiện hữu nếu có. Kiểm tra trạng thái repo/diff bằng thao tác chỉ đọc. Nếu tài liệu thiếu hoặc không truy cập được, ghi rõ; không suy diễn nội dung.
2. Tóm tắt yêu cầu, scientific invariants, technical contracts, open decisions và trạng thái repo. Kiểm tra các mâu thuẫn giữa tài liệu, nhất là split/leakage, E1/E2, alias, seeds, phase boundaries và budget. Dẫn file/heading cụ thể cho các điểm quan trọng.
3. Đề xuất implementation plan phù hợp repo thật, ưu tiên vertical slice pol E2 N0/N100 1 seed validation-only (6 predictor fits + 1 RF fit), sau đó mới mở rộng tuning, matrix, resume, analyzer, Kaggle. Không dành quá nhiều thời gian vào framework.
4. Mỗi milestone phải có objective, tasks theo thứ tự, files/symbols dự kiến, dependencies, contracts/invariants áp dụng (P/I IDs), acceptance criteria (V IDs), verification commands/tests, risks/fallback, và approval gate. Nêu các việc có thể parallel/hoãn; chia nhỏ để Technical Lead review.
5. Lập expected experiment counts, phase transition, manifest/run key/alias design, data flow, CLI đề xuất, handoff artifacts. Phân biệt giá trị đã thống nhất và default cần freeze. Nêu blocker môi trường và những việc chưa biết, không claim đã xác minh.
6. Lưu kết quả vào `docs/IMPLEMENTATION_PLAN.md` với trạng thái `PROPOSED — awaiting Technical Lead approval`. Nếu file đã tồn tại, bảo toàn nội dung người dùng, không ghi đè plan đã duyệt; đề xuất revision có diff hoặc dừng báo conflict. Không tự tạo approval trong DECISIONS.

### Constraints

- Chỉ tạo/cập nhật plan nêu trên. Không chỉnh sửa source, config, các tài liệu nguồn, không scaffold repo, cài package, tải datasets, chạy tests/training, commit/push hoặc gọi cloud/GPU trong phase này.
- Không thay tên đề tài, scope, methodology hoặc tự chốt thông số chưa freeze. Mâu thuẫn quan trọng phải báo và đề xuất xử lý, không âm thầm chọn.
- Local-first, Kaggle-ready, một codebase, modular tối giản; giữ RF/Random matched-k và nested noise. Pilot/tuning validation-only; final cần human approval và frozen config.
- Không lấy placeholder/giả thuyết làm kết quả, không claim verification đã chạy.

### Expected output

Trong plan: (1) repository assessment, (2) requirements & conflicts, (3) proposed architecture/data flow, (4) milestone plan, (5) verification & phase gates, (6) risks/fallback & tier strategy, (7) danh sách quyết định cần human review, đề xuất mặc định và ảnh hưởng, (8) traceability giữa protocol/spec/checklist. Kết thúc bằng tóm tắt những gì đã đọc, file plan tạo/cập nhật, blocker và đề xuất milestone đầu tiên. **Dừng lại, chờ phê duyệt. Không bắt đầu implementation.**
