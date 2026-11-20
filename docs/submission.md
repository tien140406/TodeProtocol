# Nộp bài DataMate: luật và trạng thái

Nguồn: portal https://challenge.zalo.ai/portal/datamate (tab Rule, Submission Guidance) và hướng dẫn Docker của ban tổ
chức (`zac2026_DataMate_docker_guideline_final.pdf`).

## Trạng thái (20/11/2026)

| Mục | Giá trị |
|---|---|
| Lượt nộp solution | 2/2: v5 rồi **v4 (lần cuối, được chấm)**. Luật portal: tối đa 2 lần, ban tổ chức chấm lần cuối |
| v4 | MD5 `a6efc37bac5e0eb560f73534d5ecdd0d`, 25.265.381.199 byte, qua Test Solution 15/11, public 0.735 |
| v5 | MD5 `f0b7357398dd5aabbd664a2336d50d88`, 25.265.636.831 byte, chưa chạy được Test Solution, public ước lượng 0.739 |
| Link Drive | cả hai file đều tải công khai được, kích thước đã kiểm khớp từng byte |
| Tiếp theo | private test (14 cửa hàng, 500 câu) đã có ở `data/private_test`. Chạy **code v4** (`5234ad5` + bank 2745) và nộp `submission.jsonl` của v4 trước 23/11 23:59 |

Cách chạy private: dùng lệnh chấm trong [reproduce.md](reproduce.md). Trên pod thì dùng `scripts/pod_image.sh` với
`SPLIT=<private dir>` và giữ mặc định 2 lượt. |PA nộp − PA ban tổ chức chạy lại| phải ≤ 0,03.

## Đối chiếu luật

| # | Luật | Giải pháp | Trạng thái |
|---|---|---|---|
| 2 | Weights công khai trước 01/10/2026, license cho phép, tổng tham số lúc inference ≤ 15B, khai báo trong README | Qwen3.5-9B (27/02/2026, Apache-2.0) + vietnamese-error-correction (19/12/2025, MIT) = 10,05B | Đạt |
| 3 | Offline hoàn toàn | weights nằm trong image, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `VLLM_NO_USAGE_STATS=1`; test trong image chạy với `--network none` | Đạt |
| 4 | Không người can thiệp, không hard-code theo id câu hỏi hay doanh nghiệp | id câu chỉ dùng làm seed; business_id chỉ dùng để chia server | Đạt |
| 5 | `/data` read-only | sandbox chỉ đọc, SQLite mở `mode=ro`, cache ở `/tmp/datamate_cache` | Đạt |
| 6 | Chỉ train bằng train, dữ liệu tự tạo hoặc công khai; không thu thập đáp án test | bank sinh từ train và cửa hàng synthetic tạo bằng code; public chỉ dùng để chấm cả file | Đạt |
| 7 | 2×RTX 5090, cả private ≤ 6 giờ kể cả load model | khoảng 12,5 giây/câu/lượt trên 1 GPU, ước tính 1,5–2 giờ; có watchdog | Đạt (đo trên pod) |
| 8 | Ban tổ chức chạy lại, \|ΔPA\| ≤ 0,03, log giải thích được | seed cố định; R1 lệch tối đa 0,017; log từng câu trong `/result/logs/` | Đạt |

## Mốc thời gian

- Đến 16/11: nộp public `submission.jsonl` tối đa 5 lần/ngày. Test Solution Docker 1 lần/ngày.
- 16/11 23:59: nộp image qua form Solution Submission (link Google Drive công khai + MD5), tối đa 2 lần, ban tổ chức chấm lần cuối.
- 20/11 9:00: phát private test. 23/11 23:59: nộp `submission.jsonl` chạy bằng image đã nộp.
