# VERIFICATION_CHECKLIST — Nghiệm thu và sanity checks

Checklist dựa trên EXPERIMENT_PROTOCOL và IMPLEMENTATION_SPEC. Tất cả ô chưa đánh dấu; tài liệu không phải bằng chứng đã pass. Agent phải ghi evidence thực tế (lệnh, pass/fail, output/artifact path) trong báo cáo milestone. Synthetic fixtures nhỏ, deterministic cho unit tests; không dùng test set thật để debug. Ưu tiên invariant quan trọng, không chạy full matrix chỉ để kiểm tra code.

## V0 — Bootstrap / planning

- [ ] V0.1 Đọc đủ tài liệu, khảo sát repo/diff, xác định các quyết định chưa freeze. Không overwrite source hoặc docs người dùng.
- [ ] V0.2 Plan có tasks, dependencies, files, acceptance criteria, verification, fallback, human review gates; phân biệt pilot và final.
- [ ] V0.3 Python/library versions, config validation, relative paths, UTF-8, gitignore, không secrets; chạy import/CLI help sau setup đã duyệt.

## V1 — Data & leakage

- [ ] V1.1 Preflight thật cho từng dataset: ID/schema/target/class counts, missing/duplicate/constants, stable row ID; nếu chưa tải ghi NOT RUN. Không giả định metadata đúng.
- [ ] V1.2 Split stratified, train/val/test pairwise disjoint, union đúng tập hợp eligible rows; tỷ lệ lớp hợp lý, rounding ghi rõ. Duplicate rows xuyên split được kiểm tra và xử lý/duyệt trước freeze.
- [ ] V1.3 Train cap ≤10000, subsample subset của train, val/test giữ nguyên, discarded train không tái sử dụng; indices tái lập, dùng chung mọi model/repeat.
- [ ] V1.4 Test bằng spy/mock hoặc crafted data chứng minh fit transformer/imputer chỉ nhận training subsample, val/test chỉ transform; thay đổi val/test không làm đổi fitted transformer. Không chỉ dựa vào code comment.
- [ ] V1.5 Feature order, y mapping, shape, finite numeric values và row alignment được validate; dữ liệu invalid fail rõ ràng. d0 lấy sau preprocessing.

## V2 — Noise & selectors

- [ ] V2.1 Với fixture d0=26, dn=[0,7,13,26], tổng [26,33,39,52]; N0 giữ nguyên X/y.
- [ ] V2.2 Cùng seed/stream tái lập noise matrix, gọi N50 trước N25 không làm thay đổi kết quả; N25/N50 exact prefix N100 từng split. Noise stream train/val/test riêng; khác repeat sinh noise khác.
- [ ] V2.3 Original columns và labels không đổi; tất cả model cùng fingerprint/arrays trong matched cell. Không yêu cầu sample correlation bằng 0.
- [ ] V2.4 RF fit chỉ training X/y; spy hoặc kiểm tra contract. RF tie-break index xác định, top-k đúng, selected indices sorted, unique, in-bounds; apply cùng indices cho mọi split.
- [ ] V2.5 Random không nhận labels/noise mask, sample without replacement, seed tái lập, cùng k với RF. E1 d0=26 k=19, E2 k=26 ở mọi noise level. Identity E2/N0 không fit RF.
- [ ] V2.6 Diagnostic counts sum=k, retention/rejection đúng, N0 rejection NA; E2 noisy original_removed=noise_selected. Random theoretical expectation với actual dn; observed không bắt buộc bằng expected.

## V3 — Model & training

- [ ] V3.1 MLP 3 biến thể chung code/hyperparameters; input dimension đúng, fresh initialization, correct binary target/loss, probabilities hợp lệ. Test checkpoint restore bằng fixture có validation loss khác nhau; evaluation không dùng dropout training mode.
- [ ] V3.2 Early stopping validation loss; tuning validation Accuracy, tie-break đã duyệt. Không xem test trong pilot/tuning; kiểm chứng bằng spy evaluator/test prediction phải không được gọi, test metrics NA/absent.
- [ ] V3.3 M1/M2 tuning chỉ clean, tối đa 5 ứng viên mỗi dataset/model; config đã khóa được dùng cho noisy conditions và MLP variants.
- [ ] V3.4 CPU smoke fit nhỏ hoàn thành, không NaN, metric [0,1], fit time không âm, epochs/best_epoch hợp lệ nếu MLP. Log seed/device/threads; không claim CPU/GPU bitwise deterministic.

## V4 — Vertical slice

- [ ] V4.1 Pilot pol, một repeat, E2 N0/N100: 6 unique predictor fits, 1 RF fit; N100 đủ M1–M4. Có validation metrics, selector artifacts và runtime; không mở test.
- [ ] V4.2 E2/N0 logical RF/Random identity (nếu pilot summary hỗ trợ); không chạy lặp MLP/RF. Nếu E1 optional, tách rõ k/experiment.
- [ ] V4.3 Chạy command từ repo root; artifact xuất đủ schema và source fingerprint. Benchmark CPU trước; GPU optional, nếu chưa đo thì không kết luận tốc độ.

## V5 — Matrix, freeze & resume

- [ ] V5.1 Dry-run enumerator không train: 16 unique predictor fits/dataset/repeat (E2 14 + E1 2), RF 4; tier 1/2/3 = 16/96/144, tuning tối đa 30 toàn bộ. Không tạo raw alias fits.
- [ ] V5.2 Final thiếu `--final`/freeze/approval hoặc mismatch manifest thì fail closed (theo CLI được duyệt); pilot/tuning không ghi test output. Final batch chỉ scope được duyệt.
- [ ] V5.3 Resume same complete successful execution key → skip; changed config/split/seed/phase/commit/env → không skip; failed/partial/missing artifact → retry hoặc báo lỗi rõ. Test bằng fixtures, không cần training thật. Atomic write và error logs kiểm tra được.
- [ ] V5.4 Success/raw artifacts không bị overwrite; retry giữ attempt provenance; duplicate scientific cells khác environment được phát hiện thay vì tính là nhiều repeats.
- [ ] V5.5 Freeze manifest traceable tới human approval, dataset/split/config/seed/version/tier/environment; không tự tạo approval. Bug sau freeze có incident/rerun policy, raw cũ còn provenance.

## V6 — Evaluation & visualization

- [ ] V6.1 Metric fixtures: Acc clean=.90 noisy=.80 → drop 10 pp, relative 11.111…%; RF=.86, random=.81 → Delta_RF=6 pp, Delta_Ranking=5 pp. Negative drop giữ nguyên; zero denominator → NA. Macro-F1/ROC-AUC đúng loại input và policy.
- [ ] V6.2 E2/N0 M3/M4 alias M2; E1/N0 M1/M2 alias E2/N0. Source cùng dataset/seed/config/split/phase và execution policy. Missing source báo thiếu. E2 drop không lấy E1 clean RF/random làm mốc. Tier3 kỳ vọng 180 logical rows, 36 alias nếu hoàn chỉnh.
- [ ] V6.3 Paired differences tính từng matched repeat trước aggregate; missing pair không bịa, báo n và coverage. Sample SD ddof=1; n=1 SD NA; không gộp E1/E2, pilot/tuning/final hay duplicate runs. Aliases không tính thêm compute.
- [ ] V6.4 Retention/rejection và runtime đúng công thức; total=selector+predictor (tolerance), NA không thay 0; group hardware/device/thread policy; CUDA sync nếu dùng.
- [ ] V6.5 Summary tables và figures đọc từ validated results, n thật, axis/units rõ; missing/failed report; figure không dùng placeholder làm kết quả; output traceable to raw run_id.

## V7 — Reproducibility, handoff và final gate

- [ ] V7.1 README và requirements được kiểm chứng bằng run local; config/dataset/split/seed manifest và artifact paths đầy đủ. Thành viên khác có thể thử reproduce một config nếu khả thi.
- [ ] V7.2 Kaggle runner cùng code/commit, không token hardcode; paths và artifact restore/resume được mô tả. Nếu chưa chạy Kaggle ghi NOT RUN, không claim verified.
- [ ] V7.3 Technical Lead xác nhận P8 open decisions, pilot, runtime/tier, checklist trọng yếu, freeze/approval rồi mới cho phép final batch. Không bắt buộc full Tier3 nếu đã duyệt Tier2; không bỏ Random control.
- [ ] V7.4 Final coverage theo tier, failed/missing rõ ràng, raw logs/figures/summary và README bàn giao cho Content Leads; không claim hypothesis đúng nếu chưa có evidence.

## Mẫu báo cáo verification

| ID | Status (PASS/FAIL/NOT RUN/BLOCKED) | Command/evidence | Ghi chú/impact |
|---|---|---|---|
| Vx.y | NOT RUN | — | Chưa thực hiện |

Lệnh dự kiến (chỉ sau khi có tests/CLI): `python -m pytest -q`, `python run_experiment.py --help`, dry-run matrix theo interface được duyệt, `python run_experiment.py --dataset pol --seed 42 --device cpu --pilot`. Không báo PASS chỉ vì lệnh dự kiến xuất hiện trong plan. Nếu không chạy được, nêu dependency, environment hoặc permission blocker. Dừng sau milestone đã được giao.
