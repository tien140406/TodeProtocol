#!/usr/bin/env bash
# On the pod, after pod_image.sh installed everything: few-shot bank from TRAIN with the BF16 model (bank_from_train.py),
# merged into fewshot/bank.jsonl. Run from the repo root with data/train copied. usage: bash scripts/pod_bank.sh
set -euo pipefail
export PATH=/workspace/venv/bin:$PATH
M=/code/models
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false \
  PYTHONPATH=$PWD NCCL_P2P_DISABLE=1 DATAMATE_CORRECTOR=$M/vietnamese-error-correction
CUDA_VISIBLE_DEVICES=0 python3 -m vllm.entrypoints.openai.api_server --model $M/Qwen3.5-9B --served-model-name qwen \
  --port 8000 --max-num-seqs 64 --max-model-len 32768 --gpu-memory-utilization 0.88 --seed 0 --kv-cache-dtype fp8 \
  --max-num-batched-tokens 8192 --enable-prefix-caching --attention-backend TRITON_ATTN > /workspace/vllm_bank.log 2>&1 &
trap 'kill $(jobs -p) 2>/dev/null || true' EXIT
until curl -sf http://127.0.0.1:8000/health > /dev/null; do sleep 5; done
# how well the model drafts profiles for shops whose README gives the right one (3 vs 10 sample rows shown)
python3 scripts/draft_profiles.py data/train /workspace/drafts_rows3.jsonl --force --base-url http://127.0.0.1:8000/v1 --workers 8 > /workspace/drafts_rows3.txt 2>&1 || true
DATAMATE_PROFILE_ROWS=10 python3 scripts/draft_profiles.py data/train /workspace/drafts_rows10.jsonl --force --base-url http://127.0.0.1:8000/v1 --workers 8 > /workspace/drafts_rows10.txt 2>&1 || true
python3 scripts/bank_from_train.py data/train /workspace/bank_bf16.jsonl --workers 48 --n 3
cp fewshot/bank.jsonl /workspace/bank_old.jsonl
python3 scripts/bank_from_train.py --merge /workspace/bank_old.jsonl /workspace/bank_bf16.jsonl > /workspace/bank_new.jsonl
cp /workspace/bank_new.jsonl fewshot/bank.jsonl
wc -l fewshot/bank.jsonl
echo POD_BANK_DONE
