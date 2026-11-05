# Luật nộp bài DataMate — đối chiếu với giải pháp

Nguồn: https://challenge.zalo.ai/portal/datamate, tab Rule và Submission Guidance (đọc 01/11/2026).
Tab Data và "Docker guideline" (base image bắt buộc) cần đăng nhập — **team phải đọc và điền mục cuối**.

| # | Luật BTC | Giải pháp hiện tại | Trạng thái |
|---|---|---|---|
| 2 | Weights công khai trước 01/10/2026, license cho phép; tổng tham số mọi model lúc inference ≤ 15B; khai báo trong README | Qwen3.5-9B: phát hành 27/02/2026, Apache-2.0, 9,65B tham số; không model phụ | Đạt |
| 3 | Offline hoàn toàn, image chạy với mạng tắt: không API thương mại, không tải gì | vLLM chạy trong container trên localhost; weights bake vào image; `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `VLLM_NO_USAGE_STATS=1`; `pip install` chỉ lúc build | Đạt về thiết kế; **chưa test** `docker run --network none` |
| 4 | Không người can thiệp; cấm hard-code đáp án hoặc logic theo id câu hỏi / doanh nghiệp | Không có logic theo id. Id câu hỏi chỉ dùng làm seed sampling; business_id chỉ dùng chia máy chủ | Đạt; nên đổi seed sang hash nội dung câu hỏi để tránh bị hiểu nhầm |
| 5 | Được sinh và chạy code; `/data` read-only, file tạm ghi chỗ khác | Sandbox subprocess; SQLite mở `mode=ro`; cache ở `/tmp/datamate_cache` | Đạt |
| 6 | Chỉ train bằng train / dữ liệu tự tạo / dữ liệu công khai; không dùng public/private test để train | Few-shot và calibrator chỉ dựng từ train; public test chỉ dùng để kiểm tra loader nạp được | Đạt |
| 7 | 2×RTX 5090, cả private test ≤ 6 giờ kể cả load model; base image theo Docker guideline | Watchdog giảm N, abstain 10 phút cuối; 2 server vLLM | **Chưa đo** trên 5090; base image chưa biết |
| 8 | Điểm cuối = BTC chạy lại image; \|PA nộp − PA chạy lại\| ≤ 0,03; log để giải thích; quá giờ thì chỉ chấm dòng đã ghi | `submission.jsonl` flush từng dòng; `logs/<id>.json`; seed cố định, temperature 0 cho ứng viên đầu | Thiết kế đạt; **chưa chạy 2 lần** để đo |

## Nộp bài
- Vòng public (đến 16/11): tối đa 5 lần nộp `submission.jsonl`/ngày qua portal.
- 16/11/2026 23:59: nộp Docker package (code train, code inference, dữ liệu) qua form "Solution Submission": **link Google Drive công khai + checksum**. Tối đa 2 lần, BTC chấm lần cuối.
- 20/11 9:00 phát private test; 23/11 23:59 nộp `submission.jsonl` chạy bằng đúng image đã nộp.

## Docker guideline (team điền sau khi đăng nhập)
- Base image bắt buộc: _chưa có_
- Cách gọi container / entrypoint: _chưa có_
- Yêu cầu log trong tab Data: _chưa có_
