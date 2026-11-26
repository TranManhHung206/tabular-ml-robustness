# ML Agent Implementation Kit — Cách sử dụng

Bộ tài liệu chuẩn bị cho sprint 7 ngày. Không chứa source code, config freeze hay kết quả thực nghiệm. Hai file nguồn trong docs là bản sao nguyên byte từ plan cuối và master content hiện có, đổi tên để dễ tham chiếu; không sửa tên đề tài hoặc nội dung nguồn. Các file protocol/spec/checklist là đặc tả cô đọng và đề xuất engineering để Technical Lead review. Agent chưa được cấp quyền chạy final.

## Bắt đầu

1. Giải nén ZIP, copy các file vào root repository (giữ `docs/` như trong kit). Nếu repo đã có AGENTS.md/docs cùng tên, so sánh và merge thủ công, không ghi đè mù quáng. Không cần tạo cây source trước khi agent lập plan.
2. Mở repository trong coding agent. Copy toàn bộ `BOOTSTRAP_PROMPT.md` gửi agent, hoặc yêu cầu đọc và thực hiện file đó ở planning mode. Nếu agent có chế độ read-only/planning, ưu tiên dùng; cho phép ghi duy nhất `docs/IMPLEMENTATION_PLAN.md` hoặc lưu plan thủ công nếu mode không cho ghi.
3. Review plan agent sinh: ưu tiên pilot, P1–P8, V0–V7, quyết định mở và scope. Chỉ duyệt milestone đầu khi plan hợp lý. Không cần duyệt toàn bộ full runs lúc này.
4. Khi thực thi, gửi prompt bên dưới cho từng milestone; review verification thật, ghi quyết định và commit theo nhu cầu. Final evaluation chỉ sau freeze + approval riêng.

## Prompt dùng sau khi đã duyệt plan

```text
Triển khai milestone [ID] trong docs/IMPLEMENTATION_PLAN.md đã được tôi duyệt.
Tuân thủ AGENTS.md, EXPERIMENT_PROTOCOL.md, IMPLEMENTATION_SPEC.md và VERIFICATION_CHECKLIST.md.
Chỉ thực hiện phạm vi milestone này. Chạy verification được phép, self-review diff và báo cáo file thay đổi, lệnh/kết quả thật, checklist IDs, artifacts, deviations và blockers. Không mở test, chạy full matrix, đổi methodology hay chuyển milestone nếu chưa được duyệt. Dừng sau khi hoàn tất hoặc nêu blocker.
```

## Những điểm cần review

- Dataset IDs/schema, hardware, Kaggle quota và runtime vẫn chưa xác minh thực tế; các giá trị đề xuất không phải frozen configuration.
- Kit bổ sung engineering guards: explicit `--final`, freeze manifest, scientific vs execution keys, atomic outputs và provenance, alias metadata, tests. Đây là thiết kế đề xuất, không phải code đã tồn tại.
- Số fit 144 là unique final predictor fits; 180 logical rows sau alias nếu đủ Tier3. Pilot ngày 1 chỉ 6 predictor fits + 1 RF fit. Không lẫn hai loại.
- Plan gốc ghi Figure 5 chưa phân phiên bản; master content phân biệt Figure 4 NeurIPS và Figure 5 arXiv v1. Research Lead kiểm tra khi làm slide. Không tự sửa tài liệu nguồn.
- Không có IMPLEMENTATION_PLAN.md dựng sẵn: đó là deliverable của agent sau khi inspect repo. Không thêm DECISIONS.md mẫu để tránh ghi đè nhật ký repo; agent đề xuất tạo khi bootstrap được duyệt.
