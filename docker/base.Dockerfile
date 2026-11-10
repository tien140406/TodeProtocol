# Base layer of the submission image: vLLM, Python packages and the weights (built once; ~30 GB).
# Context = a folder holding requirements.txt and models/{Qwen3.5-9B,vietnamese-error-correction}. Keep it on the
# WSL ext4 disk: sending 20 GB from C: to Docker Desktop runs at ~8 MB/s. From WSL Ubuntu:
#   mkdir -p ~/dm_base/models && cp requirements.txt ~/dm_base/ && cp -r weights/* ~/dm_base/models/
#   docker build --platform linux/amd64 -f docker/base.Dockerfile -t datamate-base:v1 ~/dm_base
# Base image: the guide's vllm/vllm-openai:v0.10.1.1 cannot load Qwen3.5; v0.32.0 runs it on the RTX 5090 (SM120).
FROM vllm/vllm-openai:v0.32.0
ENTRYPOINT []
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 PIP_NO_CACHE_DIR=1 PYTHONHASHSEED=0 \
    TOKENIZERS_PARALLELISM=false PYTHONPATH=/code/src NCCL_P2P_DISABLE=1 \
    DATAMATE_CACHE=/tmp/datamate_cache DATAMATE_CORRECTOR=/code/models/vietnamese-error-correction \
    DATAMATE_FEWSHOT=/code/assets/fewshot/bank.jsonl MODEL_DIR=/code/models/Qwen3.5-9B
WORKDIR /code
COPY requirements.txt /code/requirements.txt
RUN python3 -m pip install --no-cache-dir -r /code/requirements.txt
COPY models /code/models
