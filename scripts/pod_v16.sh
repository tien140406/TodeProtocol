#!/usr/bin/env bash
# v16 on a rented RTX 5090: the rewrite step in BF16, then the code path (8 plain + 4 thinking candidates, answered
# at >= 75% agreement) on what is still abstained. Run from the repo root on the pod, with data/public_test, .cache
# and the model at /workspace/models/Qwen3.5-9B already copied.
# usage: bash scripts/pod_v16.sh
set -euo pipefail
MODEL=${MODEL:-/workspace/models/Qwen3.5-9B}
if ! curl -sf http://127.0.0.1:8000/v1/models >/dev/null; then
  nohup vllm serve "$MODEL" --served-model-name qwen --port 8000 --max-model-len 32768 --kv-cache-dtype fp8 \
    --gpu-memory-utilization 0.92 --max-num-seqs 64 --max-num-batched-tokens 8192 \
    --attention-backend TRITON_ATTN --enable-prefix-caching > /workspace/vllm.log 2>&1 &
  until curl -sf http://127.0.0.1:8000/v1/models >/dev/null; do sleep 5; done
fi
URL=http://127.0.0.1:8000/v1
# 1. router + BF16 rewrite (writes result/public_v16_rw and result/public_v16_rw_router)
DATAMATE_WORKERS=48 uv run python scripts/submit_direct.py data/public_test result/public_v16_rw "$URL"
# 2. code path with thinking on the questions still abstained
uv run python scripts/probe_codepath.py data/public_test result/public_v16_rw/submission.jsonl result/public_v16 \
  --n 8 --think 4 --agree 0.75 --no-gate --workers 48 --base-url "$URL" --log result/public_v16_votes.jsonl
uv run python scripts/check_submission.py data/public_test result/public_v16/submission.jsonl
