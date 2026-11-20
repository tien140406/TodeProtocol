# DataMate: team TodeProtocol (Zalo AI Challenge 2026)

Agent trả lời câu hỏi tiếng Việt trên dữ liệu bảng của tiểu thương (CSV, XLSX nhiều sheet, SQLite), chạy offline trong
Docker trên 2×RTX 5090. Hướng đi: **thư viện tất định trả lời trước** những gì nó hiểu chắc, **LLM sinh code pandas**
cho phần còn lại, nhiều ứng viên bỏ phiếu theo kết quả thực thi, **bỏ qua (abstain)** khi không đủ đồng thuận.

## Kết quả

| Bản | Nội dung | Public PA |
|---|---|---|
| v4 (image, đã qua Test Solution 15/11) | thư viện + rewrite + code path, 2 lượt gộp phiếu | **0.735** |
| v5 (image, nộp 16/11, chưa chạy được Test Solution) | v4 + few-shot synthetic + sửa luật unanswerable | **0.739** (ước lượng gộp 2 lượt), 0.733 một lượt |

Đã nộp v5 rồi v4 qua form Solution Submission; ban tổ chức chấm lần cuối, tức **v4** ([docs/submission.md](docs/submission.md)).
Lịch sử điểm đầy đủ: [docs/experiments.md](docs/experiments.md).

Điểm PA: đúng +1, sai −1, bỏ qua 0. Trên public, các câu đã trả lời đúng khoảng 93%, bỏ qua khoảng 14%.

## Model dùng lúc inference

| Model | Tham số | Nguồn | Vai trò |
|---|---|---|---|
| Qwen3.5-9B (rev `c2022362`, Apache-2.0, 27/02/2026) | 9,65B | https://huggingface.co/Qwen/Qwen3.5-9B | LLM chính, BF16 trên vLLM 0.32.0 |
| yammdd/vietnamese-error-correction (rev `4c5a5531`, MIT, 19/12/2025) | 0,40B | https://huggingface.co/yammdd/vietnamese-error-correction | sửa từ không đọc được trong câu hỏi |
| **Tổng** | **10,05B** | | ≤ 15B |

Weights gốc, không fine-tune. Không dùng embedding hay reranker.

## Tài liệu

- [docs/architecture.md](docs/architecture.md): pipeline từng bước, các module trong `datamate/`.
- [docs/experiments.md](docs/experiments.md): lịch sử điểm public/train, những gì có lợi và không có lợi.
- [docs/reproduce.md](docs/reproduce.md): chạy dev trên laptop, chạy trên pod RunPod, build và export image.
- [docs/submission.md](docs/submission.md): luật thi đối chiếu với giải pháp, trạng thái nộp bài.
- [docker/README.md](docker/README.md): README nằm trong image (`/code/README.md`), giữ nguyên như bản đã nộp.
- [training_code/README.md](training_code/README.md): cách tạo few-shot bank (dữ liệu sinh duy nhất).
- [docs/superpowers/plans/2026-11-01-datamate-agent.md](docs/superpowers/plans/2026-11-01-datamate-agent.md): kế hoạch ban đầu (lịch sử, nhiều phần đã thay đổi).

## Cấu trúc repo

```
datamate/        code inference (loader, thư viện tất định, agent, sandbox, vote, pool)
tests/           pytest, 403 test (5 skip khi thiếu dữ liệu)
scripts/         eval trên train, tạo bank/profile, probe public, script pod, sinh cửa hàng synthetic
training_code/   README + manifest của few-shot bank (copy vào image)
docker/          base.Dockerfile (vLLM + weights) và README trong image
Dockerfile       lớp code của image nộp bài (FROM datamate-base:v1)
predict.sh       entrypoint: 2 server vLLM, lượt 1, lượt 2, gộp phiếu
fewshot/         bank.jsonl + rulebook_train.md (gitignored, sinh bằng script)
data/, result/, weights/   dữ liệu thi, kết quả chạy, weights (gitignored)
```

## Chạy nhanh

```bash
uv sync
uv run pytest -q
```

Chạy đánh giá, chạy trên GPU và build image: xem [docs/reproduce.md](docs/reproduce.md).

Dữ liệu thi, weights, khoá/token không được commit.
