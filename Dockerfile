# DataMate private-test image, laid out as the organizers' guide asks (zac2026_DataMate_docker_guideline_final.pdf):
#   /code/predict.sh  /code/README.md  /code/requirements.txt  /code/src  /code/models  /code/assets  /code/training_code
# vLLM, packages, env and weights come from datamate-base (docker/base.Dockerfile, built once); this layer only adds
# code, so a code change rebuilds in seconds:
#   docker build --platform linux/amd64 -t zaic2026_datamate_todeprotocol:final .
# Scoring command (guide):
#   docker run --rm --gpus '"device=0,1"' --network none --shm-size=16g --entrypoint bash \
#     -v /path/to/test:/data:ro -v /path/to/output:/result zaic2026_datamate_todeprotocol:final /code/predict.sh
FROM datamate-base:v1
COPY fewshot /code/assets/fewshot
COPY training_code/ /code/training_code/
COPY scripts/build_fewshot.py scripts/bank_from_train.py scripts/synth_shops.py /code/training_code/data_generation/
COPY fewshot/bank.jsonl /code/training_code/data/bank.jsonl
COPY docker/README.md /code/README.md
COPY predict.sh /code/predict.sh
COPY datamate /code/src/datamate
RUN sed -i 's/\r$//' /code/predict.sh && chmod +x /code/predict.sh
CMD ["bash", "/code/predict.sh"]
