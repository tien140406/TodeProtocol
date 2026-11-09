# DataMate private-test image, laid out as the organizers' guide asks (zac2026_DataMate_docker_guideline_final.pdf):
#   /code/predict.sh  /code/README.md  /code/requirements.txt  /code/src  /code/models  /code/assets  /code/training_code
# Build from the repo root with the weights in weights/Qwen3.5-9B (BF16 safetensors) and
# weights/vietnamese-error-correction:
#   docker build --platform linux/amd64 -t zaic2026_datamate_todeprotocol:final .
# Scoring command (guide):
#   docker run --rm --gpus '"device=0,1"' --network none --shm-size=16g --entrypoint bash \
#     -v /path/to/test:/data:ro -v /path/to/output:/result zaic2026_datamate_todeprotocol:final /code/predict.sh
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
# weights first: a code change does not rebuild their layers
COPY weights/Qwen3.5-9B /code/models/Qwen3.5-9B
COPY weights/vietnamese-error-correction /code/models/vietnamese-error-correction
COPY fewshot /code/assets/fewshot
COPY training_code/ /code/training_code/
COPY scripts/build_fewshot.py /code/training_code/data_generation/build_fewshot.py
COPY fewshot/bank.jsonl /code/training_code/data/bank.jsonl
COPY docker/README.md /code/README.md
COPY predict.sh /code/predict.sh
COPY datamate /code/src/datamate
RUN sed -i 's/\r$//' /code/predict.sh && chmod +x /code/predict.sh
CMD ["bash", "/code/predict.sh"]
