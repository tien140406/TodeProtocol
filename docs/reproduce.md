# Chạy lại

## Dữ liệu

Giải nén `train.zip` và `public_test.zip` của ban tổ chức vào `data/train/` và `data/public_test/` (gitignored). Mỗi
split có cấu trúc `data/<business_id>/...`, `rulebook.md`, `calendar.csv`, `questions.jsonl`, và `answers.jsonl`
(chỉ train có).

## Dev trên laptop (RTX 4060 8 GB)

```bash
uv sync
uv run pytest -q
```

Server LLM tương thích OpenAI dùng llama.cpp bản CUDA 12.4 và Qwen3.5-9B Q4_K_M:

```bash
llama-server -m weights/Qwen3.5-9B-Q4_K_M.gguf --alias qwen -ngl 99 -c 81920 --parallel 4 -ctk q8_0 -ctv q8_0 --jinja -fa on --port 8080
```

Đánh giá trên train (chấm bằng `datamate/scorer.py`, đúng luật chấm của ban tổ chức):

```bash
uv run python scripts/eval_train.py --split data/train --sample 90 --out result/x
```

Điểm trên laptop (Q4, 4 slot song song, không tất định) chỉ để kiểm tra code. Mọi quyết định cấu hình đều đo bằng
BF16 trên 5090.

## Chạy trên pod RunPod (giống máy chấm)

Pod không chạy được Docker. `scripts/pod_image.sh` dựng lại đúng môi trường của image: venv vLLM 0.32.0, weights
đúng revision, layout `/code/...`, rồi chạy `predict.sh` với cache rỗng.

1. Tạo pod RTX 5090 (template PyTorch, ổ ≥ 80 GB). SSH bằng key đã thêm vào tài khoản RunPod.
2. Đóng gói và gửi lên pod:
   ```bash
   tar czf v.tgz datamate scripts predict.sh requirements.txt fewshot data/public_test
   ```
3. Trên pod:
   ```bash
   mkdir -p /workspace/repo && cd /workspace/repo && tar xzf ../v.tgz
   DATAMATE_PASSES=1 BUDGET_H=6 nohup bash scripts/pod_image.sh runX > /workspace/x.log 2>&1 &
   ```
   Kết quả nằm ở `/workspace/out/runX/{submission.jsonl,logs/,time.txt}`. Lần đầu mất khoảng 10 phút để cài vLLM và
   tải weights.
4. Chép kết quả về `result/pod_image/runX`, rồi **stop pod**. Ổ container bị xoá khi stop, nên lần sau phải cài lại.

Gộp phiếu nhiều lần chạy (như lượt 2 trong image):

```bash
uv run python scripts/pool_runs.py data/public_test result/pool_XY.jsonl result/pod_image/runX result/pod_image/runY --agree 0.67
```

Lưu ý:
- `BUDGET_H` phải quy được ra số giây nguyên. Script đã tự làm việc này.
- Pattern của `pkill -f` không được xuất hiện trong chính lệnh ssh, nếu không sẽ tự kill shell của mình.
- vLLM cần `--attention-backend TRITON_ATTN` trên Blackwell, vì FlashInfer JIT lỗi khi không có nvcc.

## Few-shot bank

Xem [training_code/README.md](../training_code/README.md). Tóm tắt:

```bash
uv run python scripts/bank_from_train.py data/train new.jsonl --base-url http://127.0.0.1:8000/v1
uv run python scripts/synth_shops.py data/synth --per-type 4
uv run python scripts/bank_from_train.py data/synth syn.jsonl --base-url http://127.0.0.1:8000/v1 --n 3
```

Gộp các bank bằng `--merge`, kết quả đặt ở `fewshot/bank.jsonl`. File `fewshot/rulebook_train.md` là bản copy của
`data/train/rulebook.md`.

## Image nộp bài

Image gồm hai lớp:
- **`datamate-base:v1`** (`docker/base.Dockerfile`): CUDA, vLLM 0.32.0, các package, weights. Build một lần, mất
  khoảng 2 giờ. Context build ở `~/dm_base` trong WSL.
- **Lớp code** (`Dockerfile`): code, bank, README. Build trong vài giây.

```bash
docker build --platform linux/amd64 -t zaic2026_datamate_todeprotocol:final .
docker save zaic2026_datamate_todeprotocol:final | gzip -6 > zaic2026_datamate_todeprotocol_vN.tar.gz
gzip -t zaic2026_datamate_todeprotocol_vN.tar.gz && md5sum zaic2026_datamate_todeprotocol_vN.tar.gz
```

- Export mất khoảng 2–2,5 giờ và tạo file khoảng 25,3 GB. Cần ổ trống ≥ 30 GB.
- Không chạy lệnh docker nào khác trong lúc build hoặc export.
- Chạy test bên trong image:
  ```bash
  docker run --rm --network none --entrypoint bash -v "<repo>/tests:/tests:ro" zaic2026_datamate_todeprotocol:final -c "cd /code/src && python3 -m pytest -q /tests --ignore=/tests/test_build_fewshot.py --ignore=/tests/test_build_v17.py --ignore=/tests/test_check_submission.py --ignore=/tests/test_eval_sampling.py --ignore=/tests/test_fit_calibrator.py"
  ```
- Lệnh chấm của ban tổ chức:
  ```bash
  docker run --rm --gpus '"device=0,1"' --network none --shm-size=16g --entrypoint bash -v <test>:/data:ro -v <out>:/result zaic2026_datamate_todeprotocol:final /code/predict.sh
  ```

Docker Desktop trên Windows:
- Dùng store overlay2 (`UseContainerdSnapshotter: false`). Containerd export rất chậm và hay lỗi
  "lease does not exist".
- Nếu backend không lên được với lỗi socket trong `AppData\Local\Docker\run`, đổi tên thư mục `run` rồi mở lại
  Docker Desktop.
- numpy phải ghim 2.2.6, đúng bản numba trong base.
