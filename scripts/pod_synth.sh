#!/usr/bin/env bash
# Few-shot examples from synthetic shops (scripts/synth_shops.py), then a one-pass run on an eval split with the
# merged bank. Needs data/synth (generated split with answers), data/pteval (eval split), fewshot/bank.jsonl.
# usage: bash scripts/pod_synth.sh   -> /workspace/bank_syn.jsonl, /workspace/bank_v5.jsonl, /workspace/out/runT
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
    --port 8000 --max-num-seqs 64 --max-model-len 49152 --gpu-memory-utilization 0.88 --seed 0 --kv-cache-dtype fp8 \
    --max-num-batched-tokens 8192 --enable-prefix-caching --attention-backend TRITON_ATTN > /workspace/vllm_syn.log 2>&1 &
  V=$!
  until curl -sf http://127.0.0.1:8000/health > /dev/null; do sleep 5; done
  python3 scripts/bank_from_train.py data/synth /workspace/bank_syn.jsonl --n 8 --think 8 --workers 48 || true
  kill $V; wait $V 2>/dev/null || true
)
echo "synthetic examples: $(wc -l < /workspace/bank_syn.jsonl)"
PYTHONPATH=$PWD python3 scripts/bank_from_train.py --merge fewshot/bank.jsonl /workspace/bank_syn.jsonl > /workspace/bank_v5.jsonl
cp /workspace/bank_v5.jsonl fewshot/bank.jsonl && wc -l fewshot/bank.jsonl
echo BANK_DONE
SPLIT=data/pteval DATAMATE_PASSES=1 BUDGET_H=6 bash scripts/pod_image.sh runT
echo POD_SYNTH_DONE
