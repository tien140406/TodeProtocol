# GPU rental and ops for an offline LLM Docker submission (DataMate, Zalo AI 2026)

Research date: 2026-11-02. All prices are USD per GPU-hour unless stated, and they move daily on marketplaces. Re-check before renting.

## Which provider to rent RTX 5090 (1x and 2x) from, at what price, and how to avoid idle cost

### Takeaway
Vast.ai is the practical default: 1x and 2x RTX 5090 are in stock at about $0.50-0.65/GPU-h (median about $0.60-0.86), billed per second, and the vastai CLI is already installed. RunPod Community ($0.69) was listed out of stock on 2026-11-02. Lambda does not list the 5090. The idle-cost trap on Vast is that a stopped instance still pays for storage (often more than when running) and bandwidth is billed per byte. Destroy instances, do not just stop them.

### Cited Findings
- Price snapshot dated 2026-11-02, 1x RTX 5090: Salad Lowest $0.250, Salad Low $0.367, OpenRelay/ParalonCloud/Lium $0.50, Vast.ai $0.606 (in stock), RunPod Community $0.690 (out of stock), RunPod Secure $1.19 (out of stock), Runcrate $0.81, Spheron $1.62. 2x offers: Vast.ai $0.574/GPU-h, ParalonCloud $0.570, Lium Frankfurt $0.650, all in stock. Lambda Labs is not listed for the 5090. — [ComputePrices RTX 5090](https://computeprices.com/gpus/rtx5090)
- Other Vast.ai figures from Oct-Nov 2026: "from" $0.45 and median $0.86 (quoting Vast's pricing page, Oct 2026). Cheapest in-stock on-demand ranged $0.53-0.89 over 14 days in mid-October. Spot offers as low as $0.25. Cheapest offers ($0.45-0.55) come from newer hosts with higher interruption risk. — [UsagePricing](https://www.usagepricing.com/blueprint/vast-ai); [GPUPerHour](https://gpuperhour.com/rent/rtx-5090); [MadeByAgents](https://www.madebyagents.com/hardware/gpu-rental-prices); [Beam Cloud](https://www.beam.cloud/blog/nvidia-rtx-5090-pricing)
- RunPod: Community $0.69, Secure $1.19 (an August 2026 source says Secure $0.99, so sources conflict). No ingress/egress fees. Volume storage $0.10/GB/month while running, $0.20/GB/month while idle. A claimed $0.35 spot price is disputed: Flexprice says RunPod publishes no spot rate. — [RunPod RTX 5090 page](https://www.runpod.io/gpu-models/rtx-5090); [Flexprice](https://flexprice.io/blog/runprod-pricing-guide-with-gpu-costs); [DeployBase](https://deploybase.ai/articles/rtx-5090-on-runpod-pricing-specs-how-to-rent)
- SaladCloud: new 5090 prices from 2026-11-01: High $0.600, Medium $0.483, Low $0.367, Lowest $0.250. Nodes are individually owned consumer machines that can disconnect at any time; lower tiers are pre-emptible. It is a container-job platform, not SSH boxes. — [Salad pricing](https://salad.com/pricing/); [Salad blog Sept 2026 changes](https://blog.salad.com/saladcloud-price-changes-september-2026/)
- Vast.ai billing: you pay the active rate per second while running. Storage ($/GB/hr) is charged every second the instance exists, including when stopped, and the docs say it is often higher for stopped instances. Only deleting the instance stops storage charges. Bandwidth ($/TB) is charged per byte and does not appear in the $/hr figure. When your balance hits zero, instances are stopped and the GPU released. — [Vast billing docs](https://docs.vast.ai/guides/reference/billing); [Vast pricing docs](https://docs.vast.ai/guides/instances/pricing)
- Vast on-demand vs interruptible: on-demand is "fixed pricing, guaranteed resources". Interruptible is usually 50%+ cheaper but "may be paused". Higher reliability scores usually cost more. — [Vast pricing docs](https://docs.vast.ai/guides/instances/pricing)
- Container disk is fixed at creation and cannot be resized (default and minimum 10 GB). Volumes survive instance destruction and are billed per GB while they exist. — [Vast billing docs](https://docs.vast.ai/guides/reference/billing)
- Typical Vast storage is about $0.10-0.20/GB/month (third-party samples, not official). — [Thunder Compute](https://www.thundercompute.com/blog/vast-ai-vs-thunder-compute); [AI Chat Daily](https://www.aichatdaily.com/tools/vast-ai)
- vastai CLI patterns:
  - `vastai search offers 'gpu_name=RTX_4090 num_gpus=1 verified=true direct_port_count>=1 rentable=true' -o 'dlperf_usd-'`, then `vastai search offers --help` for the full list of fields.
  - `vastai create instance OFFER_ID --image <img> --disk 20 --onstart-cmd "..." --ssh --direct`
  - `vastai ssh-url ID`, `vastai stop instance ID` (disk charges continue), `vastai destroy instance ID`
  - `vastai copy local:./data/ ID:/workspace/data/` and the reverse direction.
  — [Vast CLI commands](https://docs.vast.ai/cli/commands)
- Vast volumes are local to one machine only. Commands: `vastai search volumes`, `vastai create volume <offer_id> -s <GB> -n <name>`. Attach with `--env '-v V.<id>:/mnt'` on `create instance`, or use `--create-volume`. Volume-to-volume copy works, but copy between a volume and your local machine does not. — [Vast volumes docs](https://docs.vast.ai/guides/instances/storage/volumes); [create volume reference](https://docs.vast.ai/cli/reference/create-volume.md)

### Inferences
- Recommended search for this project (field names should be checked with `--help`): `vastai search offers 'gpu_name=RTX_5090 num_gpus=1 verified=true rentable=true reliability>0.98 cuda_vers>=12.8 inet_down>500 disk_space>=120' -o 'dph+'`. Use the same query with `num_gpus=2` for the final rehearsal. High `inet_down` matters because the first job is pulling weights (20-30 GB per model x 5 models) and the image.
- Use on-demand, not interruptible: losing a vLLM server midway through a 600-question bake-off wastes more than the 50% saving. The repo already has `DATAMATE_RESUME=1`, which makes interruptible usable for the long N=8 train sweep if cost matters.
- Vast volumes are machine-local, so they do not save re-downloads when you rent a different host. Since a host may not be rentable again, a volume is only worth it if you plan several sessions on the same machine. Otherwise, the cheapest pattern is: rent, pull weights straight from HF on the host (host bandwidth is fast, so the cost is minutes plus bandwidth $/TB), run, `vastai copy` the logs back, destroy.
- Keep the Vast balance low (prepaid, no auto top-up) as a hard spending cap. Add a self-destruct guard in onstart, e.g. `sleep 8h; vastai destroy instance $CONTAINER_ID` with an API key scoped to the instance. Check that the env var name exists on the host first.
- Pick hosts in Asia (Japan, Korea, Singapore, Taiwan) for SSH latency from Vietnam, but bandwidth to HF matters more than latency.
- 2x5090 on Vast costs about the same per GPU as 1x ($0.57 vs $0.61 snapshot), so splitting work across 2 GPUs costs no more per GPU-hour.

### Gaps
- No official Vast statement on what happens to interruptible instances when outbid (docs only say "may be paused").
- No Lambda 5090 offering found. TensorDock and Hyperbolic 5090 prices not found.
- Exact current vastai search field names (`cuda_vers`, `reliability`, `inet_down`, `disk_space`, `dph`) not verified on the fetched page beyond the example; run `vastai search offers --help`.
- Whether Vast hosts expose `CONTAINER_ID`/an API key inside the container for self-destroy was not verified.

## Estimated GPU-hours and cost-minimizing order of operations

### Takeaway
The planned work fits in roughly 12-20 GPU-hours on 1x 5090 plus about 6-12 instance-hours on 2x 5090, i.e. about $15-35 at $0.55-0.65/GPU-h (snapshot 2026-11-02). The sandbox (2-4 s per candidate, CPU-bound), not the GPU, is the likely bottleneck, so fix the sandbox on the laptop before renting.

### Cited Findings
- Price inputs: Vast 1x $0.606, 2x $0.574/GPU-h on 2026-11-02. — [ComputePrices](https://computeprices.com/gpus/rtx5090)
- Billing is per second on Vast, so short sessions cost nothing extra. — [Beam Cloud summary](https://www.beam.cloud/blog/nvidia-rtx-5090-pricing); [Vast billing docs](https://docs.vast.ai/guides/reference/billing)

### Inferences
(These are back-of-envelope estimates; measure throughput in the first rented hour and redo them.)
- Assumptions: about 400 output tokens per candidate, a few-shot prefix shared across candidates (prefix caching), and a 9B BF16 model on vLLM at a guessed 1.5-3k aggregate output tok/s on one 5090 with batching.
- Bake-off, 5 models x 600 questions x N=8: 24k generations, about 9.6M output tokens, about 1-2 GPU-h of decode. Add load and download time of about 10 min per model. About 3-5 GPU-h in total, if the sandbox keeps up. With today's sandbox at 2-4 s per candidate and 24k candidates, that is about 13-27 h of CPU time when run serially. You need at least 16-32 parallel sandbox workers, which most 5090 hosts with 16-32 vCPUs can just about provide. Filter offers on `cpu_cores_effective` and RAM.
- Cheaper bake-off: first run N=1 greedy on 600 questions for all 5 models (about 15 min each), drop the bottom 2-3, and only then run N=8 for the top 2.
- N=8 on 3000 train questions with the chosen model: 24k generations, about 2-4 GPU-h. It can run on 2 GPUs (one vLLM per GPU, shops split between them) to halve the wall time at the same cost.
- Full-image rehearsals on 2x5090: build, `docker run --network none`, timed full public-test or train run, then a second run for the reproducibility check. If the run takes about 1-2 h, that is about 3-6 instance-hours, i.e. 6-12 GPU-h at $0.57.
- Order of operations:
  1. Laptop (free): sandbox fork-server, adaptive sampling, a DuckDB/pandas warm cache, and the Dockerfile builds (CPU-only smoke test with a tiny model or a mocked LLM).
  2. 1x5090, session A (about 4-6 h): verify the vLLM image runs on sm_120, measure tok/s for BF16 vs FP8, run the N=1 bake-off on all models, run N=8 on the top 2. Download the logs, then destroy.
  3. 1x or 2x 5090, session B (about 3-4 h): N=8 sweep over 3000 train questions for the calibrator and the few-shot bank (use resume).
  4. 2x5090, session C (about 4-6 h, around 2026-11-12/13): push the final image, run 2 timed runs with the network off, compare PA, check the logs.
  5. Keep a spare day before 11-16 for a re-run of session C after fixes.

### Gaps
- Real tok/s of Qwen3.5-9B on a 5090 with vLLM was not found; it must be measured.
- Size of the private test (number of questions) is unknown, so the 6-hour budget cannot yet be converted to a per-question budget.

## Making the sandbox fast: fork / forkserver workers, pre-warming, resource limits

### Takeaway
Use one persistent worker per shop: load pandas, numpy and the shop's tables once, then `os.fork()` a child per candidate. Copy-on-write makes each child start in milliseconds instead of 2-4 s. The main pitfall is forking a process that already has threads (BLAS/OpenMP pools, vLLM client threads): it can deadlock. Pin `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` to 1 before importing numpy, and fork only from a single-threaded parent.

### Cited Findings
- Python 3.12+ `os.fork()` raises a DeprecationWarning when it detects a multithreaded process. Mutexes held by other threads are copied into the child locked, and can never be released there. Importing numpy/pandas can start internal BLAS thread pools, which is enough to trigger this. Python 3.14 changes the Linux default start method from fork to forkserver. — [discuss.python.org thread](https://discuss.python.org/t/concerns-regarding-deprecation-of-fork-with-alive-threads/33555); [Ubuntu bug 2087935](https://lists.ubuntu.com/archives/foundations-bugs/2025-November/543761.html)
- A real deadlock: pip-installed numpy with embedded OpenBLAS hangs on a mutex in `np.linalg.inv` (dgetrf) after fork. `OMP_NUM_THREADS=1` fixes it. Fix PR: OpenBLAS #5520 (the release that includes it is not stated). — [numpy#30092](https://github.com/numpy/numpy/issues/30092); [OpenBLAS PR #5520](https://github.com/OpenMathLib/OpenBLAS/pull/5520)
- Workarounds used in practice: switch to spawn or forkserver (Cirq, Oct 2026); limit BLAS threads to 1 before importing numpy; silencing the warning (Airflow) hides the risk without fixing it. — [Cirq PR #8445](https://github.com/quantumlib/Cirq/pull/8445); [technetexperts](https://www.technetexperts.com/numpy-multiprocessing-fork-blas-slowdown/); [Airflow PR #67901](https://github.com/apache/airflow/pull/67901)

### Inferences
- Simplest design that keeps today's isolation:
  - Per shop, start one "zygote" process with `subprocess` or `multiprocessing` spawn, so the parent's vLLM/HTTP threads are never inherited. Set the BLAS env vars to 1 first.
  - The zygote imports pandas, numpy and duckdb, unpickles the shop tables once, and stays single-threaded (no DuckDB connection opened yet, since DuckDB starts threads).
  - For each candidate, the zygote `os.fork()`s. In the child: `resource.setrlimit(RLIMIT_AS, ...)`, `RLIMIT_CPU`, and optionally `RLIMIT_NOFILE`. Then exec the code, send the JSON result back over a pipe, and `os._exit(0)`. The zygote applies a wall-clock timeout with `waitpid` plus SIGKILL.
  - This is what `multiprocessing` forkserver does, minus the pickling of the task.
- Copy-on-write caveat: CPython refcount updates write to object pages, so touching many Python objects (object-dtype columns, i.e. Vietnamese strings) gradually copies pages. With a 30 MB pickle and short-lived children this is cheap. Optional: `gc.freeze()` in the zygote before forking reduces copying caused by the GC.
- If candidate code mutates the DataFrames, it only affects the child's copy, which is good for isolation and needs no defensive `.copy()`.
- RLIMIT_AS with numpy/OpenBLAS: virtual address reservations from thread stacks and allocators can be large, so set the limit generously (e.g. 4-8 GB). With threads pinned to 1 this is less of a problem. 512 GB RAM on the grader makes memory limits a safety net, not a constraint. cgroups need root or systemd inside Docker, which you may not have on the grader, so prefer rlimits.
- Network-off inside the sandbox is already guaranteed by `--network none` at grading. Locally, keep any existing guard.
- Expected effect: per-candidate overhead drops from 2-4 s to tens of milliseconds plus run time, which removes the CPU bottleneck in the GPU-hour estimate above.

### Gaps
- No primary source fetched on `gc.freeze` or CoW behaviour with pandas object columns; the advice above comes from general CPython knowledge, not a cited benchmark.
- Whether the grader's container allows `setrlimit` and has enough PIDs (`--pids-limit`) was not checked.

## Adaptive / early-stopping self-consistency

### Takeaway
Stopping sampling once candidates agree is well supported. It saves 34-84% of samples (up to 7.9x fewer) with under 0.1-point accuracy loss on reasoning benchmarks. For DataMate, a simple rule works: generate 2-3 candidates, stop if all execution results agree, otherwise continue to N=8. It needs no tuning, keeps runs deterministic, and the agreement rate stays usable as a calibrator feature.

### Cited Findings
- Adaptive-Consistency (Aggarwal et al., 2023): samples one at a time and stops when a Dirichlet / beta-binomial posterior says the leading answer is confident enough. Up to 7.9x fewer samples with less than 0.1% accuracy drop. — [Emergent Mind summary](https://www.emergentmind.com/topics/self-consistency-sampling); [ESC paper](https://arxiv.org/pdf/2401.10480)
- ESC (Li et al., 2024): splits sampling into windows and stops when every answer in a window is the same; it has no extra hyperparameter. It cut samples by 33.8%-84.2% across reasoning tasks with accuracy close to standard SC. Critique of AC: AC needs a tuned threshold and generates samples one by one, which re-sends the few-shot prompt each time. In ESC's Table 7 (GSM8K, GPT-3.5), AC used 4930 prompt tokens vs SC's 497 and did not reduce dollar cost ($0.0087 vs $0.0084); with GPT-4, AC did save ($0.150 vs $0.232). — [ESC arXiv 2401.10480](https://arxiv.org/pdf/2401.10480)
- Related: Wan et al. 2024, criteria-based stopping with about 70% fewer samples; Difficulty-Adaptive SC, up to 65% cost reduction; ReASC (2026), confidence-weighted stopping. — [Self-Consistency Is Losing Its Edge, related-work](https://arxiv.org/html/2511.00751); [ReASC](https://www.emergentmind.com/topics/reliability-aware-adaptive-self-consistency-reasc)
- An anytime-valid stopping preprint finds that AC at its published setting exceeds its implied error tolerance in 27 of 70 simulated cells. — [Zenodo preprint](https://zenodo.org/records/23014174)
- CASE (EMNLP 2026 Findings) filters samples by token-level confidence and adapts the stopping threshold to difficulty. — [ACL Anthology](https://aclanthology.org/2026.findings-emnlp.1983/)

### Inferences
- The ESC prompt-cost critique largely disappears with vLLM prefix caching on a local model: re-sent prompts hit the cache. So a window-based scheme (window w=2-3) is cheap here.
- Determinism: use a fixed window schedule (e.g. greedy plus 2 seeded samples, then 5 more) where the stop decision depends only on results. Combined with seed = hash(id, idx), reruns make the same stop decisions.
- Calibrator: train the abstain model on features computed in the same adaptive regime used at inference (e.g. "stopped at 3, all agree" vs "8 samples, 5/8 agree"). Otherwise the agreement feature distribution shifts.
- Saved budget can go to more candidates on hard questions or to the 6-hour watchdog margin.
- Evidence is from math/QA reasoning benchmarks, not code-execution table QA; measure the PA delta on train (leave-one-business-out) before adopting.

### Gaps
- No paper found evaluating early-stopping SC specifically on text-to-pandas/SQL with execution-result voting.
- The ESC PDF could not be parsed by the fetch tool; the numbers come from the search summary of that paper, not a direct read.

## Docker image with baked-in 10-30 GB weights: layers, size, Drive upload with checksum, offline testing

### Takeaway
Put the weights in their own early layer (`COPY` of a weights dir), after the system and Python deps but before the code, so code changes rebuild only small layers. Compressing quantized or BF16 weights barely shrinks them: gzip -9 vs -0 differ by 1-2%. Use `docker save | pigz --fast` (about 6x faster than gzip, about 6% larger), take a `sha256sum` of the final file, and upload with rclone. Google Drive allows files up to 5 TB but caps uploads at 750 GB/day.

### Cited Findings
- `docker image save repo:tag | pigz --fast > image.tar.gz`: pigz is multithreaded. One report: about 6x faster save with about a 6% bigger file. Saving several tags in one command stores shared layers once. Images can also be split into chunks (`docker save img | split -b 1G - img.tar.part.`) or piped over SSH (`docker save img | gzip | ssh host 'gunzip | docker load'`). — [Docker forums](https://forums.docker.com/t/docker-save-load-performance/9245); [OneUptime 2026 guide](https://oneuptime.com/blog/post/2026-01-16-docker-export-import-images/view)
- In a 13 GB LLM image, the weights layer was 50-100x larger than any other layer. A single OCI layer is one gzip stream and cannot be parallelised. gzip -9 vs -0 on weights differed by only 1-2%. — [Vertexcover cold-start blog](https://blog.vertexcover.io/container-coldstart)
- Docker pulls 3 layers in parallel by default, so splitting large data over several layers can make pulls faster. — [Learn Docker in a Month of Lunches](https://livebook.manning.com/learn/concepts/automatic-parallelization--technique/learn-docker-in-a-month-of-lunches-second-edition)
- Google Drive: 750 GB/day upload or copy cap (an in-progress upload is allowed to finish); 5 TB maximum file size. — [Rowan KB](https://support.rowan.edu/kb_view.do?sys_kb_id=2b690e241b2ccd540290c995624bcbe5&sysparm_media=print); [Filerev](https://filerev.com/blog/file-size-limit-google/)
- Generic industry advice is to keep weights out of images (load at runtime), but that does not apply here because inference must be offline with no downloads. — [DZone](https://dzone.com/articles/docker-llm-containerization)

### Inferences
- Layer order: base vLLM image (pinned digest) → apt/pip deps → `COPY weights/ /models/<name>/` (one layer per model or per shard group so pulls parallelise) → `COPY src/ predict.sh`. Set `ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1`. Point vLLM at a local path, not a repo id.
- Also bake any tokenizer, chat-template or tiktoken files, and avoid anything that downloads on first use, such as the flashinfer JIT cache or triton kernels compiled at runtime. Triton/torch.compile caches are compiled at startup, which takes time but needs no network. Measure that startup time inside the 6-hour budget, or pre-warm them at build time on the same GPU arch.
- Build and save the image on the rented Linux host, not the Windows laptop: Docker Desktop/WSL disk images bloat with 30 GB layers, and the laptop's upload speed is likely the bottleneck. Upload from the host straight to Drive with rclone (configure the token outside the repo and do not commit it), so the image never passes through Vietnam's uplink.
- Use `.tar` (uncompressed) or `pigz --fast`: weights do not compress, so heavy compression only adds hours. Publish `sha256sum image.tar.gz` and, if the organisers accept it, also the image ID or digest (`docker inspect --format '{{.Id}}'`).
- Verification before submitting: on a fresh 2x5090 host, download from the public Drive link (test with an incognito session or gdown to catch "virus scan" and quota pages), check the sha256, `docker load`, then run `docker run --rm --gpus all --network none -v /path/data:/data:ro -v /path/result:/result <img>`. Confirm both vLLM servers start, `/result/submission.jsonl` and `/result/logs/` appear, and nothing tries to reach the network (watch the vLLM and HF logs for connection errors).
- Large public Drive files sometimes hit "download quota exceeded" when many people download them. Keep a second copy, e.g. a second Drive account or HF private repo, as a backup link.

### Gaps
- The organisers' required base image and Submission Guidance have not been read yet (flagged in CLAUDE.md). The layer plan must adapt to it.
- Whether official `vllm/vllm-openai` tags in Nov 2026 ship sm_120 kernels: older v0.9.x images failed on the 5090 ("no kernel image"), and community builds used `torch_cuda_arch_list="12.0 12.1"`. A 2026 maintainer pointed to `latest` having CUDA 12.8 support, but this is not confirmed for the specific pinned tag. — [vLLM forum v0.9.0 on 5090](https://discuss.vllm.ai/t/docker-image-vllm-vllm-openai-v0-9-0-doesnt-work-on-5090/761); [vLLM forum torch 2.9 cu128](https://discuss.vllm.ai/t/vllm-on-rtx5090-working-gpu-setup-with-torch-2-9-0-cu128/1492/2); [HF Hunyuan discussion](https://huggingface.co/tencent/Hunyuan-A13B-Instruct/discussions/27). The first check on any rented 5090 is to run the pinned tag and a 10-prompt smoke test.
- rclone's Drive-specific flags (`--drive-stop-on-upload-limit`, chunk size) were not verified.

## Reproducibility of vLLM outputs across runs (operational)

### Takeaway
vLLM only promises reproducibility on the same hardware and the same vLLM version, and not by default. To pass the |PA1−PA2| ≤ 0.03 rule, pin the image digest, use per-request seeds, and either turn on batch invariance (`VLLM_BATCH_INVARIANT=1`, beta, slower, sm≥8.0, verified on Qwen3) or make the scheduling itself deterministic (fixed request order and fixed `max_num_seqs`). Then measure the PA gap across two full runs on rented 2x5090.

### Cited Findings
- Reproducibility is only provided "when it runs on the same hardware and the same vLLM version", and is not guaranteed by default. In V1, `seed` defaults to 0 and seeds each worker, so runs stay consistent even with temperature > 0. `VLLM_ENABLE_V1_MULTIPROCESSING=0` makes scheduling deterministic in offline mode, but changes user-code random state. Batch invariance makes outputs insensitive to scheduling, in both offline and online (server) modes. — [vLLM reproducibility docs](https://docs.vllm.ai/en/latest/usage/reproducibility.html)
- Batch invariance: `VLLM_BATCH_INVARIANT=1`. Supported on NVIDIA compute capability ≥ 8.0 (the 5090 sm_120 is not named explicitly), with FLASH_ATTN or TRITON_ATTN backends on CUDA. It disables FlashInfer, AITER and QuickReduce, may reduce performance, is beta, and is verified on Qwen3, Llama 3 and others. — [vLLM batch invariance docs](https://docs.vllm.ai/en/latest/features/batch_invariance.html)

### Inferences
- Operational checklist:
  1. Pin the image by digest, and pin vLLM, torch, CUDA and the driver-agnostic libs.
  2. Pass a `seed` per request = hash(question_id, candidate_idx), as already planned. Use temperature 0 for the greedy candidate.
  3. Use a fixed question order and fixed shop-to-GPU assignment (e.g. by sorted business_id parity, not a dynamic queue whose order depends on timing).
  4. Fix `max_num_seqs`, `max_model_len`, `--enable-prefix-caching` on/off, dtype, and quantization (FP8 kernels may differ).
  5. Try `VLLM_BATCH_INVARIANT=1` with `--attention-backend FLASH_ATTN` or `TRITON_ATTN` on the 5090 and measure the throughput cost. If it fails on sm_120 or is too slow, fall back to fixed order and accept small nondeterminism.
  6. Make the adaptive-stopping and watchdog decisions deterministic too. A time-based watchdog that reduces N differently on two runs is a real source of PA drift: log when it fires, and set its thresholds so that it never fires in a normal run.
  7. Sandbox: pin `PYTHONHASHSEED`, avoid set-iteration order in result normalisation, and set BLAS threads to 1 (which also makes float sums deterministic).
  8. Log per question: prompt hash, seeds, candidate outputs, the vote, p̂, the decision and timings. If two runs differ, the logs explain it, which the rules require.
- The grader's 5090s may run a different driver than the rental. The docs only guarantee same hardware and version, so expect small differences even then and rely on voting plus the calibrator to absorb them. A 0.03 PA margin is about 3 questions per 100.

### Gaps
- No public measurement found of the batch-invariance throughput penalty on an RTX 5090 or of whether it works on sm_120.
- No data on how much PA varies between two non-batch-invariant vLLM runs for this kind of workload; it must be measured (two runs in session C).
