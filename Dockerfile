# BASE_IMAGE must follow the organizers' Docker guide (CUDA >= 12.8, vLLM with Blackwell/SM120 support, pinned tag).
# docker build --build-arg BASE_IMAGE=<organizer image> -t todeprotocol/datamate .
ARG BASE_IMAGE
FROM ${BASE_IMAGE}

WORKDIR /app
COPY pyproject.toml uv.lock ./
COPY datamate ./datamate
RUN pip install --no-cache-dir pandas openpyxl duckdb rapidfuzz openai scikit-learn sentencepiece && pip install --no-cache-dir --no-deps -e .
# transformers and torch come with the vLLM base image (used for the 396M error-correction model)

# Weights baked in (downloaded before build into weights/Qwen3.5-9B, safetensors); nothing is fetched at inference.
COPY weights/Qwen3.5-9B /models/Qwen3.5-9B
COPY weights/vietnamese-error-correction /models/vietnamese-error-correction
COPY fewshot ./fewshot
COPY calibrator.pkl* ./
COPY predict.sh /app/predict.sh
RUN chmod +x /app/predict.sh

ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DATAMATE_CACHE=/tmp/datamate_cache     DATAMATE_CORRECTOR=/models/vietnamese-error-correction
ENTRYPOINT ["/app/predict.sh"]
