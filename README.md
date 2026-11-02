# DataMate — team TodeProtocol (Zalo AI Challenge 2026)

Agent trả lời câu hỏi tiếng Việt trên dữ liệu bảng của tiểu thương: loader tất định làm sạch CSV/XLSX/SQLite,
LLM sinh hàm `answer()` bằng pandas theo `rulebook.md` của split, chạy N ứng viên trong sandbox, bỏ phiếu theo kết quả,
abstain theo xác suất đã hiệu chỉnh (leave-one-business-out trên train).

## Model dùng lúc inference
| Model | Tham số | Nguồn | Ghi chú |
|---|---|---|---|
| Qwen3.5-9B | 9,65B | https://huggingface.co/Qwen/Qwen3.5-9B | duy nhất, `enable_thinking=False` |

Tổng tham số: **9,65B** (≤ 15B; phát hành 27/02/2026, Apache-2.0). Không dùng embedding/reranker. Bản cuối có thể đổi sau bake-off; bảng này sẽ cập nhật theo.

## Chạy
- Dev: `uv sync`, `uv run pytest`, `uv run python scripts/eval_train.py --split data/train --sample 90 --out result/x`
  (cần server OpenAI-compatible; trên RTX 4060 8 GB tốt nhất: `llama-server -m weights/Qwen3.5-9B-Q4_K_M.gguf --alias qwen -ngl 99 -c 81920 --parallel 4 -ctk q8_0 -ctv q8_0 --jinja -fa on --port 8080`, 46 tok/s tổng so với 36 tok/s của 2 slot).
- Nộp: `predict.sh` (entrypoint Docker) đọc `/data`, ghi `/result/submission.jsonl` và `/result/logs/<id>.json`.

Dữ liệu thi, weights, khoá/token không được commit.
