#!/usr/bin/env bash
# Entrypoint: /data (read-only) -> /result/submission.jsonl + /result/logs/
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-/code/models/Qwen3.5-9B}"
MODEL_NAME="${DATAMATE_MODEL:-qwen}"
MAX_SEQS="${MAX_NUM_SEQS:-64}"  # fixed: same batching limits on every run
mkdir -p /result/logs
START=$(date +%s)

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
for GPU in 0 1; do
  CUDA_VISIBLE_DEVICES=$GPU python3 -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_DIR" --served-model-name "$MODEL_NAME" --port $((8000 + GPU)) \
    --max-num-seqs "$MAX_SEQS" --max-model-len 49152 --gpu-memory-utilization 0.88 --seed 0 \
    --kv-cache-dtype fp8 --max-num-batched-tokens 8192 --enable-prefix-caching \
    --attention-backend TRITON_ATTN \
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
python3 -m datamate.run 2>&1 | tee /result/logs/run.log

# Pass 2 (5 worked examples per prompt instead of 3) while time is left, then a pooled vote of both passes.
# /result/submission.jsonl from pass 1 stays in place until the pooled file replaces it in one move.
LEFT=$(( 6 * 3600 - ( $(date +%s) - START ) - 1200 ))
PASS1=$(( $(date +%s) - START - ELAPSED ))
if [ "${DATAMATE_PASSES:-2}" -ge 2 ] && (( LEFT > PASS1 / 2 )); then
  mkdir -p /tmp/pass2/logs
  DATAMATE_RESULT=/tmp/pass2 DATAMATE_FEWSHOT_K=5 DATAMATE_BUDGET_S=$LEFT python3 -m datamate.run     > /result/logs/run_pass2.log 2>&1 || echo "pass 2 failed: pass 1 answers stand" >&2
  python3 -m datamate.pool /data/questions.jsonl /result/submission.jsonl /result /tmp/pass2 2>&1 | tee -a /result/logs/run.log     || echo "pooling failed: pass 1 answers stand" >&2
  mkdir -p /result/logs/pass2 && cp -r /tmp/pass2/logs/. /result/logs/pass2/ 2>/dev/null || true
fi
