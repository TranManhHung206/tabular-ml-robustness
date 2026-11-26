# Data Directory

- Dữ liệu OpenML được tải thông qua `sklearn.datasets.fetch_openml` (Quyết định `D2`) và lưu cache cục bộ tại `data/cache/` (được ignore bởi `.gitignore`, không commit vào Git).
- Danh sách dataset chính thức (`EXPERIMENT_PROTOCOL.md §P2`):
  - `pol`: OpenML ID `44122`
  - `MiniBooNE`: OpenML ID `44128`
  - `jannis`: OpenML ID `45021` (fallback dự phòng nếu schema/tải lỗi: `eye_movements` `44130`, `house_16H` `44123` — chỉ dùng khi được Technical Lead phê duyệt trước test).
- Không chỉnh sửa thủ công dữ liệu tải về; không tự động loại bỏ samples/columns khi phát hiện duplicates, missing values hoặc constant columns (Amendment `A5`).
