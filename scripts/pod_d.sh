#!/usr/bin/env bash
# Runs D and E on a fresh pod: hard train questions again with reasoning votes (bank), public with it (D),
# then public with 5 examples per prompt (E).
# Needs data/train, data/public_test, fewshot/bank.jsonl (merged) and result/bank_bf16.jsonl. usage: bash scripts/pod_d.sh
set -euo pipefail
export PATH=/workspace/venv/bin:$PATH
[ -x /workspace/venv/bin/vllm ] || { uv venv --python 3.12 /workspace/venv; VIRTUAL_ENV=/workspace/venv uv pip install vllm==0.32.0 -r requirements.txt "huggingface_hub[cli]"; }
M=/code/models
[ -f $M/Qwen3.5-9B/config.json ] || hf download Qwen/Qwen3.5-9B --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a --local-dir $M/Qwen3.5-9B
[ -f $M/vietnamese-error-correction/config.json ] || hf download yammdd/vietnamese-error-correction --revision 4c5a5531e1a0cc2967ac3bd255cf2799ee10d8c1 --local-dir $M/vietnamese-error-correction
(
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false \
    PYTHONPATH=$PWD NCCL_P2P_DISABLE=1 DATAMATE_CORRECTOR=$M/vietnamese-error-correction
  CUDA_VISIBLE_DEVICES=0 python3 -m vllm.entrypoints.openai.api_server --model $M/Qwen3.5-9B --served-model-name qwen \
    --port 8000 --max-num-seqs 64 --max-model-len 32768 --gpu-memory-utilization 0.88 --seed 0 --kv-cache-dtype fp8 \
    --max-num-batched-tokens 8192 --enable-prefix-caching --attention-backend TRITON_ATTN > /workspace/vllm_bank.log 2>&1 &
  V=$!
  until curl -sf http://127.0.0.1:8000/health > /dev/null; do sleep 5; done
  python3 scripts/bank_from_train.py data/train /workspace/bank_hard.jsonl --missing result/bank_bf16.jsonl --n 8 --think 8 --workers 48 || true
  kill $V; wait $V 2>/dev/null || true
)
cp fewshot/bank.jsonl /workspace/bank_c.jsonl
PYTHONPATH=$PWD python3 scripts/bank_from_train.py --merge /workspace/bank_c.jsonl /workspace/bank_hard.jsonl > /workspace/bank_d.jsonl
cp /workspace/bank_d.jsonl fewshot/bank.jsonl && wc -l fewshot/bank.jsonl
bash scripts/pod_image.sh runD   # C + context/OOM fixes + hard-question examples
echo POD_D_DONE
DATAMATE_FEWSHOT_K=5 bash scripts/pod_image.sh runE   # D with 5 examples per prompt
echo POD_E_DONE
