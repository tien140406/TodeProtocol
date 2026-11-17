#!/usr/bin/env bash
# v17 on a fresh RTX 5090 pod (no volume): install, then two code-path runs over vote logs for build_v17.py.
#  1. cross-check: code path (8 plain + 4 thinking on split votes) on the questions the rewrite step answered;
#  2. extra votes: 4 more thinking candidates (new seeds) on the abstained questions the v16 run already voted on.
# Run from the repo root on the pod with data/public_test, .cache, weights/vietnamese-error-correction and
# result/{v17_rw_ids.txt,v17_abstain_ids.txt,public_v16b} copied. usage: bash scripts/pod_v17.sh
set -euo pipefail
export PATH=$PWD/.venv/bin:$PATH
MODEL=${MODEL:-/workspace/models/Qwen3.5-9B}
[ -x .venv/bin/vllm ] || { uv sync --python 3.12 && uv pip install vllm==0.32.0; }
[ -f "$MODEL/config.json" ] || hf download Qwen/Qwen3.5-9B --local-dir "$MODEL"
# the loader cache key differs per machine: LLM-only profiles (no README profile) must sit under this machine's key
python - <<'EOF'
import shutil
from pathlib import Path
from datamate.loader import cache_path, profile_path
C = Path(".cache/businesses")
for d in sorted(Path("data/public_test/data").iterdir()):
    want = profile_path(cache_path(d, C))
    have = sorted((C / "profiles").glob(f"{d.name}-*.json"))
    if not want.exists() and have:
        shutil.copy(have[0], want)
        print("profile copied for", d.name)
EOF
if ! curl -sf http://127.0.0.1:8000/v1/models >/dev/null; then
  nohup vllm serve "$MODEL" --served-model-name qwen --port 8000 --max-model-len 32768 --kv-cache-dtype fp8 \
    --gpu-memory-utilization 0.88 --max-num-seqs 64 --max-num-batched-tokens 8192 \
    --attention-backend TRITON_ATTN --enable-prefix-caching > /workspace/vllm.log 2>&1 &
  until curl -sf http://127.0.0.1:8000/v1/models >/dev/null; do sleep 5; done
fi
P="python scripts/probe_codepath.py data/public_test result/public_v16b/submission.jsonl - --agree 0.75 --no-gate --workers 32 --base-url http://127.0.0.1:8000/v1"
$P --ids result/v17_rw_ids.txt --n 8 --think 4 --log result/public_v17_votes_rw.jsonl
$P --ids result/v17_abstain_ids.txt --n 0 --think 4 --log result/public_v17_votes_think.jsonl
echo POD_V17_DONE
