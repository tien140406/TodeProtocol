#!/usr/bin/env bash
# Replay the submission image on a RunPod pod (pods cannot run Docker): same /code layout, env, predict.sh, vLLM 0.32.0
# and model revisions as Dockerfile + docker/base.Dockerfile. Each run starts from an empty cache, like the scorer.
# Run from the repo root on the pod with data/public_test and fewshot/bank.jsonl copied.
# usage: bash scripts/pod_image.sh RUN_NAME   -> /workspace/out/RUN_NAME/{submission.jsonl,logs/,time.txt}
set -euo pipefail
RUN=$1
export PATH=/workspace/venv/bin:$PATH
[ -x /workspace/venv/bin/vllm ] || {
  uv venv --python 3.12 /workspace/venv
  VIRTUAL_ENV=/workspace/venv uv pip install vllm==0.32.0 -r requirements.txt "huggingface_hub[cli]"
}
M=/code/models
[ -f $M/Qwen3.5-9B/config.json ] || hf download Qwen/Qwen3.5-9B --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a --local-dir $M/Qwen3.5-9B
[ -f $M/vietnamese-error-correction/config.json ] || hf download yammdd/vietnamese-error-correction \
  --revision 4c5a5531e1a0cc2967ac3bd255cf2799ee10d8c1 --local-dir $M/vietnamese-error-correction
rm -rf /code/src /code/assets && mkdir -p /code/src /code/assets/fewshot
cp -r datamate /code/src/ && cp fewshot/bank.jsonl fewshot/rulebook_train.md /code/assets/fewshot/ && cp predict.sh /code/predict.sh
if [ "$(nvidia-smi -L | wc -l)" = 1 ]; then  # 1-GPU pod: one server takes every shop (time ~2x the scorer's)
  sed -i 's/for GPU in 0 1; do/for GPU in 0; do/; s/for PORT in 8000 8001; do/for PORT in 8000; do/; s#,http://127.0.0.1:8001/v1##' /code/predict.sh
  grep -c 8001 /code/predict.sh || true
fi
# public has 1000 questions vs ~500 private: no watchdog trimming here; scorer time is projected from the measured rate
B=$(awk "BEGIN{print int(${BUDGET_H:-24} * 3600)}")  # bash arithmetic is integer-only: BUDGET_H=4.5 broke pass 2 (run R1)
sed -i "s/6 \* 3600/$B/" /code/predict.sh  # BUDGET_H: let the watchdog end a run early
ln -sfn "$(realpath "${SPLIT:-data/public_test}")" /data  # SPLIT: another split dir (noisy train)
rm -rf /tmp/datamate_cache /result && mkdir -p /workspace/out && ln -sfn /workspace/out/$RUN /result
mkdir -p /workspace/out/$RUN
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false \
  PYTHONPATH=/code/src NCCL_P2P_DISABLE=1 DATAMATE_CACHE=/tmp/datamate_cache \
  DATAMATE_CORRECTOR=$M/vietnamese-error-correction DATAMATE_FEWSHOT=/code/assets/fewshot/bank.jsonl \
  MODEL_DIR=$M/Qwen3.5-9B
T0=$(date +%s)
bash /code/predict.sh
echo "total_s $(( $(date +%s) - T0 ))" | tee /workspace/out/$RUN/time.txt
echo POD_IMAGE_DONE $RUN
