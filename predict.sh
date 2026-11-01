#!/usr/bin/env bash
# Entrypoint: /data (read-only) -> /result/submission.jsonl + /result/logs/
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-/models/Qwen3.5-9B}"
MODEL_NAME="${DATAMATE_MODEL:-qwen}"
MAX_SEQS="${MAX_NUM_SEQS:-8}"   # fixed for reproducibility
mkdir -p /result/logs
START=$(date +%s)

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
for GPU in 0 1; do
  CUDA_VISIBLE_DEVICES=$GPU python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_DIR" --served-model-name "$MODEL_NAME" --port $((8000 + GPU)) \
    --max-num-seqs "$MAX_SEQS" --max-model-len 32768 --gpu-memory-utilization 0.9 --seed 0 \
    > "/result/logs/vllm_gpu$GPU.log" 2>&1 &
done
trap 'kill $(jobs -p) 2>/dev/null || true' EXIT

for PORT in 8000 8001; do
  until curl -sf "http://127.0.0.1:$PORT/health" > /dev/null; do
    if (( $(date +%s) - START > 1800 )); then echo "vLLM on $PORT not healthy after 30 min" >&2; break; fi
    sleep 5
  done
done

ELAPSED=$(( $(date +%s) - START ))
export DATAMATE_DATA=/data DATAMATE_RESULT=/result DATAMATE_MODEL="$MODEL_NAME"
export DATAMATE_LLM_URLS="http://127.0.0.1:8000/v1,http://127.0.0.1:8001/v1"
export DATAMATE_BUDGET_S=$(( 6 * 3600 - ELAPSED - 900 ))   # 15 min safety on top of the watchdog reserve
python -m datamate.run 2>&1 | tee /result/logs/run.log
