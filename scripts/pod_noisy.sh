#!/usr/bin/env bash
# Labelled public-like dev run on the pod: the pipeline on noisy TRAIN questions (scripts/make_noisy.py output),
# own-shop few-shots hidden. usage: bash scripts/pod_noisy.sh NOISY.jsonl RUN_NAME   (score later with answers.jsonl)
# unseen-shop rehearsal: RULEBOOK=data/public_test/rulebook.md DATAMATE_NO_README=1 bash scripts/pod_noisy.sh data/train/questions.jsonl runG
set -euo pipefail
D=/workspace/noisy_split
mkdir -p $D && ln -sfn "$PWD/data/train/data" $D/data
cp data/train/calendar.csv $D/ && cp "${RULEBOOK:-data/train/rulebook.md}" $D/rulebook.md && cp "$1" $D/questions.jsonl
SPLIT=$D DATAMATE_EXCLUDE_OWN_SHOP=1 bash scripts/pod_image.sh "$2"
