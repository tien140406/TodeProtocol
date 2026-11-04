# Serving a ≤15B LLM on RTX 5090 (SM120) with vLLM/SGLang, offline in Docker (state as of 2026-11-02)

Context: 2× RTX 5090 (32 GB), one vLLM server per GPU, N=4–8 samples × ~1000 output tokens, prompts 12–18k tokens with a ~10k shared rulebook prefix and a per-shop prefix. Candidate models: Qwen3.5-9B (hybrid Gated-DeltaNet + attention, multimodal), Qwen3-14B (pure attention, dense), Gemma-4-12B.

## 1. Which vLLM / SGLang versions and images support RTX 5090 / SM120?

### Takeaway
SM120 is supported by current vLLM, but old official images (≤0.9) failed with "no kernel image". Current working setups use the CUDA 13 images (`vllm/vllm-openai:cu130-nightly`, or a pinned release built on cu130) on driver 580.x. The newest release seen is vLLM 0.31.0 (in NVIDIA's 26.10 container); a handbook mentions v0.32.0. FlashInfer added SM12.0 to its supported list only in 0.7.x. Pin one exact image digest and test it on a rented 5090. Do not trust "latest"/"nightly" at submission time.

### Cited Findings
- `vllm/vllm-openai:v0.9.0` failed on the 5090 with "CUDA error: no kernel image is available for execution on the device". The fix at that time was building with `torch_cuda_arch_list="12.0 12.1"`. — [vLLM Forums](https://discuss.vllm.ai/t/docker-image-vllm-vllm-openai-v0-9-0-doesnt-work-on-5090/761)
- A Qwen3.6 NVFP4 5090 repo uses `vllm/vllm-openai:cu130-nightly` (CUDA 13.0, vLLM v0.17+, driver 580.x) and says it works "out of the box", with kernels compiled for SM 12.0. It warns this is not the same as SM 12.1 (GB10). — [li-yifei/vllm-qwen3.6-nvfp4-5090](https://github.com/li-yifei/vllm-qwen3.6-nvfp4-5090/blob/main/README.md)
- NVIDIA vLLM container 26.10: vLLM 0.31.0, CUDA 13.4.3, PyTorch 2.15.0a0, FlashInfer 0.7.1rc5, FlashInfer autotune on by default. It lists DGX Spark, RTX PRO 6000 and SM100/SM103, but does not mention GeForce RTX 5090 explicitly. — [NVIDIA vLLM Release 26.10](https://docs.nvidia.com/deeplearning/frameworks/vllm-release-notes/rel-26-10.html)
- NVIDIA 26.08 container: vLLM 0.27.1 with FlashInfer 0.6.17. — [NVIDIA vLLM release notes PDF](https://docs.nvidia.com/deeplearning/frameworks/pdf/vLLM-Release-Notes.pdf)
- vLLM v0.27.0 added `vllm download-kernels` (installs FlashInfer's precompiled kernels) and SM120 FlashInfer sparse-MLA work. v0.25.0 notes "skip cooperative top-K on SM120". — [vLLM releases](https://github.com/vllm-project/vllm/releases)
- FlashInfer 0.7.2 lists "Blackwell SM 12.0, 12.1 RTX 50 series, DGX Spark" as supported. Older 0.7.0rc pages did not list SM12x. — [PyPI flashinfer-python 0.7.2](https://pypi.org/project/flashinfer-python/0.7.2/)
- NVFP4 on 5090: CUTLASS 4.4+ supports SM120, but the precompiled package shipped no SM120 binaries, so the write-up forced `VLLM_NVFP4_GEMM_BACKEND=flashinfer-cutlass` (runtime compile). Without it: `cudaErrorNoKernelImageForDevice`. — [jpmrblood blog, Aug 2026](https://jpmrblood.codeberg.page/2026/08/07-vllm-docker-nvfp4-27b-rtx5090-command-line-breakdown/)
- vLLM 0.24.0 on an RTX 5090 wrongly warned "no native FP4 support" and fell back to Marlin for a ModelOpt mixed NVFP4 checkpoint. — [vLLM issue #47749](https://github.com/vllm-project/vllm/issues/47749)
- On SM120, FlashAttention 2 accepts BF16 KV cache but rejects FP8 KV. FP8 KV needs FA3 (SM90) or FA4 (SM100), so on a 5090 FP8 KV goes through other backends, and uncalibrated checkpoints fall back to scale 1.0. — [Level1Techs Qwen quant guide for 5090](https://forum.level1techs.com/t/qwen-3-8-quant-selection-guide-for-rtx-5090/254095)
- PyTorch 2.7.0 was the first stable release with sm_120. Salad (Apr 2026) recommends `pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime`. — [Salad docs](https://docs.salad.com/container-engine/tutorials/machine-learning/pytorch-rtx5090)
- SGLang: Blackwell tracker says use `lmsysorg/sglang:blackwell`, but users noted the 5090 lacks a great attention backend. Working 5090 setups in 2026 use `lmsysorg/sglang:nightly-dev-cu13-20260830-a1fe4e30` (driver ≥580) or community `voipmonitor/sglang:cu130`. — [SGLang #5338](https://github.com/sgl-project/sglang/issues/5338), [darksidewalker repo](https://github.com/darksidewalker/qwen3.8-27b-sglang-dspark-blackwell), [hughmadden/blackwell-llm-docker](https://github.com/hughmadden/blackwell-llm-docker)
- SGLang 0.5.9 + RTX 5090 + Qwen3.5-35B-A3B-GPTQ-Int4 crashed repeatedly. The reporter blamed gptq_marlin kernels validated only on Ampere/Ada. — [SGLang #20670](https://github.com/sgl-project/sglang/issues/20670)
- Head-to-head on a 5090 (Qwen3-Coder-30B-A3B): vLLM 555.82 tok/s vs SGLang 207.93 tok/s output throughput in CloudRift's test. — [CloudRift blog](https://www.cloudrift.ai/blog/optimizing-qwen3-coder-rtx5090-pro6000)

### Inferences
- Default to vLLM, not SGLang. On the 5090, SGLang needs nightly/community images, and one published comparison has vLLM ~2.7× faster.
- Pin a released cu130-based vLLM image by digest (≥0.27 so `vllm download-kernels` exists). Re-verify on rented 5090s that the grader's CUDA ≥12.8 driver can run a CUDA 13 image. CUDA 13 user-space needs a 580-series driver. If the grader only guarantees a 12.8-capable driver (570.x), a cu128/cu129 image is the safe choice. This must be checked against the organizers' required base image.
- Avoid FP8 KV cache and NVFP4 on SM120 unless measured. Both have SM120-specific backend gaps.

### Gaps
- No primary source confirms which exact vLLM release tag (vs nightly) is the most stable on GeForce SM120 as of Nov 2026. The upstream GitHub releases page snapshot showed v0.27.0. NVIDIA's container says 0.31.0. Not verified: v0.32.0 (mentioned only in a third-party handbook).
- Image sizes and driver minimums for the cu130 images were not found.

## 2. Qwen3.5 support in vLLM (hybrid GDN, multimodal, prefix caching, text-only), plus Gemma 4 caveats

### Takeaway
Qwen3.5-9B is officially supported (vLLM ≥0.17.0), and `--language-model-only` skips the vision encoder. Prefix caching for hybrid GDN models is the big caveat. Only `align` mode exists (marked experimental). Attention blocks are forced to ~528 tokens. vLLM keeps only ~1 Mamba checkpoint per request at the last block boundary before the prompt ends, so a shared 10k prefix plus a >1-block unique suffix can give **0% hits**. Qwen3-14B (pure attention) has none of these issues. Gemma-4-12B currently needs a nightly vLLM and has several open SM120/FP8 bugs: high risk.

### Cited Findings
- Qwen3.5-9B recipe: vLLM ≥ 0.17.0. Dense multimodal with gated delta networks hybrid attention, 262K context, MTP support, sized for one 24 GB GPU. Command `vllm serve Qwen/Qwen3.5-9B --max-model-len 262144 --reasoning-parser qwen3`. MTP via `--speculative-config '{"method": "mtp", "num_speculative_tokens": 1}'`. Disable thinking via `--default-chat-template-kwargs '{"enable_thinking": false}'`. If you hit the "cuda graph capture size is larger than mamba cache size" error, lower `--max-cudagraph-capture-size` (default 512). — [vLLM recipe Qwen3.5-9B](https://recipes.vllm.ai/Qwen/Qwen3.5-9B), [Qwen3.5 usage guide](https://docs.vllm.ai/projects/recipes/en/stable/Qwen/Qwen3.5.html)
- `--language-model-only` "skips vision encoder loading" to maximize text throughput and free KV-cache memory. Example for 27B: `vllm serve Qwen/Qwen3.5-27B-FP8 --language-model-only --reasoning-parser qwen3 --enable-prefix-caching` (0.17.0+). — [vLLM recipes Qwen3.5](https://github.com/vllm-project/recipes/blob/main/Qwen/Qwen3.5.md)
- Recipe: for low-concurrency latency use MTP-1 and disable prefix caching. MTP "degrades throughput under high concurrency due to KV cache consumption". — [Qwen3.5 usage guide](https://docs.vllm.ai/projects/recipes/en/stable/Qwen/Qwen3.5.html)
- Accuracy dropped ~20% when `--enable-prefix-caching` was combined with MTP spec decoding (Qwen3.6-35B-A3B). Either feature alone was fine. — [vLLM issue #43559](https://github.com/vllm-project/vllm/issues/43559)
- Hybrid models: vLLM sets the attention block size to 528 tokens to match the Mamba page size. Prompts under 528 tokens get ~0% hits. Closed "not planned" Oct 2026 (vLLM 0.19.1, Qwen3.5-4B). — [vLLM issue #40696](https://github.com/vllm-project/vllm/issues/40696)
- In align mode only ~1–2 Mamba checkpoints are kept per request, "at the last block boundary before the prompt ends". If that boundary is in request-unique tokens, the Mamba-group miss vetoes all attention-side hits. Repro (Qwen3.5-4B, block 528): 1600 shared + 600 unique → 52/64 hits, TTFT 433 ms; 1500 + 700 → 0/64 hits, TTFT 905 ms. Reproduced through 0.27.1. A Marconi-style admission (PR #37898) partly mitigates this (~40% in the unlucky case). A `--prefix-match-unit` workaround exists but kills reuse with EAGLE spec decode. Observability counter: `vllm:prefix_cache_sparse_retention_misses` (PR #52527). — [vLLM issue #45238](https://github.com/vllm-project/vllm/issues/45238)
- Mode values: a handbook check of vLLM v0.32.0 found `MambaCacheMode = Literal["align","none"]`. Qwen3.5 errors on `all` and tells you to use `--mamba-cache-mode=align`. align needs chunked prefill. LMCache recipe: `--max-num-batched-tokens` must be ≥ block size N; if ≥2N, cached prefixes align to step boundaries. — [vllm-sglang-handbook PR #11](https://github.com/evenchen6/vllm-sglang-handbook/pull/11), [LMCache Qwen3.5 recipe](https://docs.lmcache.ai/recipes/qwen3_5.html) (summarized via search result; not fetched directly)
- `all` mode for GDN was tried in PRs #36649 (closed unmerged May 2026; it reported 37 s → 2.6 s prefill on a cached run) and #26807 (closed unmerged Oct 2026). In #26807, `align` beat `all` by 1.03–1.37× RPS, and `all` crashed on mixed lengths at concurrency ≥2. — [PR #36649](https://github.com/vllm-project/vllm/pull/36649), [PR #26807](https://github.com/vllm-project/vllm/pull/26807)
- PR #45845 (merged) adds `VLLM_PREFIX_CACHE_RETENTION_INTERVAL` for hit-rate collapse in long sessions. In align mode it "deposits a snapshot every block_size tokens". — [PR #45845](https://github.com/vllm-project/vllm/pull/45845) (via search snippet)
- Quantized Qwen3.5: lm_head built without quant_config (vLLM #40999). NVFP4 Qwen3.5 needs some layers kept in BF16. Qwen3.5-9B NVFP4A16 on a 5090 (vLLM 0.19.1): GPQA 0.8232 (BF16) → 0.7677, VRAM 17.66 → 10.58 GiB. — [Level1Techs guide](https://forum.level1techs.com/t/qwen-3-8-quant-selection-guide-for-rtx-5090/254095), [AlphaOxO/Qwen3.5-9B-NVFP4A16](https://huggingface.co/AlphaOxO/Qwen3.5-9B-NVFP4A16)
- Gemma 4: needs vLLM ≥0.19 and transformers ≥5.5.0. Gemma-4-12B uses `gemma4_unified`, registered only in `vllm/vllm-openai:nightly`; released ≤0.22.1 falls back to transformers and crashes. Mixed head dims (256/512) force TRITON_ATTN; forcing FLASHINFER on SM120 fails with "head_size not supported". FP8_BLOCK checkpoints produced garbage repeated tokens, and CUTLASS block-FP8 GEMM is unsupported on SM120 with CUDA <12.9. A throughput regression appeared from v0.21.0 to v0.23.0 with MTP. — [#44494](https://github.com/vllm-project/vllm/issues/44494), [#40677](https://github.com/vllm-project/vllm/issues/40677), [#39407](https://github.com/vllm-project/vllm/issues/39407), [#47047](https://github.com/vllm-project/vllm/issues/47047)

### Inferences
- Our prompt layout (10k rulebook + shop prefix + several-hundred-to-thousands of unique tokens: question, few-shot, repair traceback) is exactly the "checkpoint lands in unique tokens" case. With Qwen3.5-9B we should expect low and geometry-dependent prefix hits unless we engineer it. Options:
  - Pad the shared prefix to end exactly on a multiple of the block size (read N from the startup log).
  - Keep the per-request unique suffix under one block where possible.
  - Watch `vllm:prefix_cache_queries/hits` and `prefix_cache_sparse_retention_misses`.
- Qwen3-14B uses standard APC (small blocks, hash per block), so the 10k rulebook and per-shop prefix are reliably shared. That can make prefill nearly free and may offset its higher per-token cost. This is a strong reason to include it in the bake-off on equal footing.
- Do not combine MTP with prefix caching on Qwen3.5 without an accuracy A/B test, because of #43559.
- Gemma-4-12B: only consider it if a pinned release (not nightly) registers `gemma4_unified` and passes on a 5090. Otherwise drop it.

### Gaps
- No direct confirmation that n>1 parallel sampling shares prefill for hybrid models in vLLM v1 (for pure-attention models it goes through the prefix cache). Measure it with prompt-token counters.
- No Qwen3.5-9B FP8 official checkpoint accuracy found.

## 3. Throughput expectations on one 5090 (9B–14B; BF16 vs FP8 vs NVFP4/AWQ)

### Takeaway
No published vLLM batch-throughput benchmark for Qwen3.5-9B or Qwen3-14B on a 5090 was found. Comparable data points: ~188 tok/s single-stream decode for a 9B on a 5090 (engine unclear), and thousands of tok/s aggregate for batched small-active models. BF16 9B (~18 GB weights) leaves ~10 GB for KV on 32 GB. Qwen3-14B BF16 (~28 GB) leaves almost no KV, so 14B effectively needs FP8 weights. We have to measure this ourselves.

### Cited Findings
- 5090 benchmark dataset: "35B-A3B sibling dominates the 9B on every axis on this card, including decode speed (303 vs 188 tok/s)". Engine is llama.cpp or vLLM, quantization unspecified. — [witcheer/rtx-5090-benchmarks](https://huggingface.co/datasets/witcheer/rtx-5090-benchmarks)
- Qwen3-Coder-30B-A3B AWQ batched on vLLM: 4,570 tok/s on one RTX 5090 vs 2,259 on a 4090. Separate test peaked at 1,186 tok/s at 24 concurrent requests, with TTFT ~5 s. — [CloudRift GPU benchmarks](https://www.cloudrift.ai/gpu-benchmarks), [CloudRift blog](https://www.cloudrift.ai/blog/optimizing-qwen3-coder-rtx5090-pro6000)
- Hardware-corner reports ~10K tokens/s prompt processing on a 5090 (llama.cpp-style test). — [hardware-corner](https://www.hardware-corner.net/rtx-5090-llm-benchmarks/)
- Qwen3.5-9B BF16 VRAM 17.66 GiB vs NVFP4A16 10.58 GiB. GPQA drop 0.8232 → 0.7677 (−5.5 pts) for 4-bit. — [AlphaOxO model card](https://huggingface.co/AlphaOxO/Qwen3.5-9B-NVFP4A16)
- Benchmarks of Qwen3 AWQ/GPTQ on a 5090 with vLLM 0.11.0 exist (VRAM behavior). — [zenn.dev](https://zenn.dev/toki_mwc/articles/ed9ad65bca8691?locale=en)

### Inferences
- Budget estimate (to be measured): 2000 questions × 8 samples × 1000 tokens = 16M output tokens, plus repairs (~+30%) ≈ 21M tokens. Over 2 GPUs in ~5 h usable that needs ≈ 580 tok/s per GPU aggregate. That is plausible for a 9B at batch 32–64 on a 5090 if prefill is not repeated: 15k-token prefill × 16k requests ≈ 240M prompt tokens, which at ~10k tok/s/GPU is ~3.3 h per GPU. So prefix-cache hits are the decisive factor. Without them, prefill alone eats most of the budget.
- FP8 W8A8 (dynamic) is the standard low-risk choice for a 14B. For a 9B, BF16 fits and avoids quantization risk. NVFP4/AWQ/GPTQ on SM120 have documented kernel issues and a measurable accuracy loss.

### Gaps
- No measured FP8-vs-BF16 accuracy for code generation on Qwen3.5/Qwen3 found in this pass.
- No batch-32–128 tok/s number for 9B/14B dense on a 5090.

## 4. Best settings (APC, chunked prefill, max_num_seqs, max_model_len, gpu_memory_utilization, n>1, speculative decoding)

### Takeaway
Use `--enable-prefix-caching` (align mode for Qwen3.5), `--language-model-only` for Qwen3.5, and `max_model_len` ≈ 24–32k (not 262k) so KV goes to concurrency. Set gpu_memory_utilization ~0.90–0.92. Send n samples per request. Skip MTP/EAGLE at high concurrency: the recipe says it hurts throughput there, and it has an accuracy bug with prefix caching.

### Cited Findings
- MTP-1 reduces latency but degrades throughput under high concurrency. The recipe pairs MTP with prefix caching disabled. — [Qwen3.5 usage guide](https://docs.vllm.ai/projects/recipes/en/stable/Qwen/Qwen3.5.html)
- MTP + prefix caching: ~20% accuracy drop. — [#43559](https://github.com/vllm-project/vllm/issues/43559)
- 5090 Qwen3.6 setup uses `gpu_memory_utilization` 0.92, batch token budget 4096, FP8 KV. — [li-yifei README](https://github.com/li-yifei/vllm-qwen3.6-nvfp4-5090/blob/main/README.md)
- align mode requires chunked prefill. `--max-num-batched-tokens` should be ≥ block size and <2× block size for per-block alignment. — [LMCache recipe](https://docs.lmcache.ai/recipes/qwen3_5.html), [handbook PR #11](https://github.com/evenchen6/vllm-sglang-handbook/pull/11)
- Lower `--max-cudagraph-capture-size` if you get the mamba-cache-size CUDA-graph error. — [Qwen3.5-9B recipe](https://recipes.vllm.ai/Qwen/Qwen3.5-9B)
- NVIDIA 26.10 known issue: "vLLM serve uses aggressive GPU memory allocation by default". — [NVIDIA 26.10](https://docs.nvidia.com/deeplearning/frameworks/vllm-release-notes/rel-26-10.html)

### Inferences
- Starting config to measure, Qwen3.5-9B BF16:
  `vllm serve /models/Qwen3.5-9B --language-model-only --enable-prefix-caching --mamba-cache-mode align --max-model-len 32768 --max-num-seqs 64 --gpu-memory-utilization 0.92 --default-chat-template-kwargs '{"enable_thinking": false}' --seed 0`
  Then sweep `--max-num-seqs` 32/64/128 and `--max-num-batched-tokens` (one block size vs 8192) and read the prefix-hit metrics.
- Qwen3-14B: use an FP8 checkpoint, and do not combine it with FP8 KV on SM120. `max_num_seqs` 32–64.
- Use one request with `n=N` (or N requests with identical prefix sent together) and confirm via `/metrics` that prompt tokens are computed once.
- Prefill-dominated workload: order the queue by shop so per-shop prefixes stay hot.

### Gaps
- No source quantifies EAGLE/MTP gains for code at batch ≥32 on a 5090.

## 5. Determinism / reproducibility

### Takeaway
`VLLM_BATCH_INVARIANT=1` gives bitwise batch-invariant outputs for standard attention models (Qwen3 dense validated). It **refuses to start on Qwen3.5 / any GDN hybrid** ("batch_invariant mode is not supported for GDN_ATTN"). The fix PR is unmerged and still not fully invariant. So with Qwen3.5-9B, two runs will differ somewhat. With Qwen3-14B, batch invariance is available at some throughput cost.

### Cited Findings
- Batch invariance: output deterministic and independent of batch size/order. Beta. Needs NVIDIA CC ≥8.0. Enable with `VLLM_BATCH_INVARIANT=1`. "may impact performance". — [vLLM docs](https://docs.vllm.ai/en/latest/features/batch_invariance/)
- Launched Oct 2025. The PoC was tested on Qwen3-8B. — [vLLM on X](https://x.com/vllm_project/status/1981088876082188450), [PR #24583](https://github.com/vllm-project/vllm/pull/24583)
- GDN models fail at startup with "RuntimeError: VLLM batch_invariant mode is not supported for GDN_ATTN" (v0.21.0 and nightly). — [issue #42960](https://github.com/vllm-project/vllm/issues/42960) (via search snippet)
- PR #45819 (GDN batch invariance) is still open as of Oct 2026. Its FLA `chunk_gated_delta_rule` kernel is "not reduction-order invariant", it got 15/16 prompts bitwise identical on H100, and it disables prefix caching and spec decoding. — [PR #45819](https://github.com/vllm-project/vllm/pull/45819)
- Validated batch-invariant models on Blackwell (GB300, SM103, not SM120) include Qwen3-32B and Qwen3-30B-A3B. Qwen3-Next was removed for the GDN error. In BI mode, FA2 lacks FP8 KV, so TRITON_ATTN is auto-selected. — [PR #59972 (draft)](https://github.com/vllm-project/vllm/pull/59972)
- The offline BI example uses `seed=42` in SamplingParams and `cudagraph_mode: PIECEWISE`. — [vllm-ascend batch invariance doc](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/feature_guide/batch_invariance/)
- LMCache: GDN outputs are not bit-exact cached vs fresh, so use score-level equivalence. — [LMCache hybrid models](https://docs.lmcache.ai/mp/hybrid_models.html) (via search snippet)
- SGLang `--enable-deterministic-inference` had GDN non-invariance under chunked prefill. It was fixed by aligning chunking to the 64-token GDN block (PR #44076). — [SGLang PR #44076](https://github.com/sgl-project/sglang/pull/44076)

### Inferences
- For Qwen3.5-9B, reproducibility must be achieved statistically:
  - per-request seeds and temperature 0 for the greedy candidate;
  - fixed processing order and fixed `max_num_seqs`;
  - majority voting, which damps token-level drift;
  - abstain on low-agreement answers.
  Measure |PA1−PA2| by running train twice on the same rented 5090s. The 0.03 bar is on the average over ~1000+ questions, which likely tolerates a few flips. This is an inference to verify.
- If run-to-run drift exceeds ~0.01 PA on train, Qwen3-14B (FP8 or BF16) with `VLLM_BATCH_INVARIANT=1` is the reproducibility-safe alternative. BI is not validated on SM120 specifically, so test it. SGLang deterministic mode is another option, but its 5090 maturity is weaker.

### Gaps
- No measured throughput overhead of batch-invariant mode on a 5090.
- Not verified whether BI mode works with prefix caching for Qwen3 dense.

## 6. Offline packaging (weights in image, HF_HUB_OFFLINE, JIT caches, size, cold start)

### Takeaway
Bake the weights at a local path and set `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1`. At build time run `vllm download-kernels` (or install `flashinfer-cubin` + `flashinfer-jit-cache` matching the FlashInfer and CUDA versions). Then do one warm-up launch on a GPU so the Triton/torch.compile/FlashInfer caches get written into the image. Otherwise the first start will JIT-compile (minutes) or try to download.

### Cited Findings
- FlashInfer is installed with vLLM, but its precompiled kernels are not. Without `vllm download-kernels`, they are "downloaded and compiled at startup", adding "several minutes on Hopper and newer". Kernels must match the FlashInfer version (import refuses on mismatch). With a CUDA <12.9 PyTorch, only `flashinfer-cubin` exists (no jit-cache). — [vLLM GPU install docs](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/) (via search summary), [vllm.utils.flashinfer](https://docs.vllm.ai/en/stable/api/vllm/utils/flashinfer/)
- Manual: `pip install flashinfer-cubin --index-url https://flashinfer.ai/whl` and `pip install flashinfer-jit-cache --index-url https://flashinfer.ai/whl/cu129` (cu130/cu134 variants). Check with `flashinfer show-config`. — [FlashInfer install docs](https://docs.flashinfer.ai/installation.html)
- Runtime cache dirs used on Blackwell setups: `~/.cache/huggingface`, `~/.cache/vllm` (torch.compile), `~/.cache/flashinfer`, `~/.triton`, `~/.tilelang`. — [eugr/spark-vllm-docker](https://github.com/eugr/spark-vllm-docker)
- 26.10 NVIDIA container enables FlashInfer autotune by default (startup-time work). — [NVIDIA 26.10](https://docs.nvidia.com/deeplearning/frameworks/vllm-release-notes/rel-26-10.html)

### Inferences
- `/data` is read-only, and the image filesystem is probably writable. Set `HOME`/`XDG_CACHE_HOME`/`VLLM_CACHE_ROOT`/`TRITON_CACHE_DIR` to an in-image path that was pre-warmed during a build run on a 5090. Warm caches are arch-specific (SM120), so warm them on the same GPU type.
- Launch both servers in parallel with `CUDA_VISIBLE_DEVICES=0/1`. Pass `--served-model-name` and a local path so the tokenizer loads from disk. With `HF_HUB_OFFLINE=1` set, a missing file fails loudly instead of hanging on the network.
- Image size: BF16 9B ≈ 18–19 GB of weights. Qwen3-14B FP8 ≈ 15 GB. Plus a ~10–20 GB vLLM base. Cold-start load from local NVMe is typically under a minute for the weights, plus CUDA-graph capture. Unmeasured: time it on the rented box.

### Gaps
- No source gives measured cold-start times or image sizes for cu130 vLLM images.
- Not checked whether tiktoken/other tokenizer assets are fetched for Qwen (Qwen uses HF tokenizer files, so probably not; verify with networking disabled via `docker run --network none`).
