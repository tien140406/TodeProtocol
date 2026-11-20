# Handoff cho session code: DataMate (Zalo AI Challenge 2026, team TodeProtocol)

## Trạng thái

- Image đã chốt (hạn nộp 16/11 đã qua). Nộp v5 rồi v4; ban tổ chức chấm lần cuối, tức **v4** (code `5234ad5`, bank 2745).
  Chi tiết, MD5 và link: `docs/submission.md`.
- Việc còn lại: 20/11 nhận private test. Chạy **đúng image đã nộp**, không sửa code, rồi nộp `submission.jsonl` trước
  23/11 23:59. |ΔPA| so với ban tổ chức chạy lại phải ≤ 0,03.
- Không sửa code ảnh hưởng tới kết quả private. Mọi thay đổi sau 16/11 chỉ là tài liệu hoặc phục vụ lần sau.

## Đọc trước

- `README.md`: tổng quan, kết quả, model.
- `docs/architecture.md`: pipeline (thư viện tất định, rewrite, code path, bỏ phiếu, hai lượt).
- `docs/experiments.md`: lịch sử điểm và bài học. Không thử lại những gì đã ghi là không có lợi.
- `docs/reproduce.md`: dev, pod RunPod, build và export image, các lỗi Docker Desktop thường gặp.
- `docs/superpowers/plans/2026-11-01-datamate-agent.md`: kế hoạch ban đầu, chỉ còn giá trị lịch sử.

## Luật cứng

- Chấm: đúng +1, sai −1, bỏ qua 0. Trả lời câu unanswerable là sai. So khớp chính xác, chuẩn hoá theo
  `datamate/scorer.py`.
- Tổng tham số mọi model lúc inference ≤ 15B (hiện 10,05B). Weights công khai trước 01/10/2026. Offline hoàn toàn.
- **Cấm hard-code** theo id câu hỏi hoặc doanh nghiệp. **Không dùng public/private test để train**, không đọc đáp án
  test, không chỉnh theo từng câu public (luật 6). Public chỉ được dùng để chấm điểm cả file.
- Máy chấm: 2×RTX 5090, 6 giờ cho toàn bộ private kể cả load model. `/data` read-only, kết quả ghi vào `/result`.

## Quy ước làm việc

- Trao đổi bằng tiếng Việt. Code và tên biến bằng tiếng Anh.
- Không commit dữ liệu thi, weights, khoá hay token (`data/`, `result/`, `weights/`, `fewshot/` đã gitignore).
  `reports/` và `research_notes/` không commit.
- Mỗi thay đổi có test (`uv run pytest -q`). Điểm báo cáo phải kèm cách đo: split nào, chạy ở đâu, cache rỗng hay không.
- Quyết định cấu hình đo bằng BF16 trên 5090 với cache rỗng (`scripts/pod_image.sh`), không đo bằng điểm Q4 trên laptop
  hay PA train (train quá dễ, khoảng 0.99).
- Sửa `cleaners.py` hoặc `loader.py` thì dừng mọi tiến trình eval đang chạy trước, vì cache key dùng nội dung file
  trên đĩa và tiến trình cũ có thể ghi cache sai.

## Máy dev

Windows, Ryzen 9 8945HS, RAM 15,3 GB, RTX 4060 8 GB, Python 3.12, Docker Desktop (overlay2). GPU thuê: RunPod RTX 5090
(SSH key `~/.ssh/vast_aic_ed25519`).
