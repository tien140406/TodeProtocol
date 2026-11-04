# Model selection for DataMate (≤15B total params, offline, 2× RTX 5090)

## Which candidates have the best benchmark evidence for code generation, table QA, text-to-SQL, instruction following and Vietnamese?

### Takeaway
On published coding numbers the ≤15B ranking is Gemma-4-12B-it (LCB v6 72.0) > Nemotron-Nano-9B-v2 (LCB 71.1, different LCB window) > Qwen3.5-9B (LCB v6 65.6) > Qwen3.5-4B (55.8) > Gemma-4-E4B (52.0) > Ministral-3-14B-Instruct (about 35 non-reasoning, independent eval). These are almost all thinking-mode scores. Nobody has published Vietnamese table-QA or Vietnamese code-gen numbers for any of them, so the team's own bake-off on the 30 train shops is the only evidence that counts.

### Cited Findings
**Qwen3.5-9B / 4B (Apache-2.0)**
- Qwen3.5-9B: LiveCodeBench v6 65.6, OJBench 29.2, MMLU-Pro 82.5, IFEval 91.5, AA-LCR 63.0, LongBench v2 55.2, MMMLU 81.2, MMLU-ProX 76.3, WMT24++ 72.6. Qwen3.5-4B: LCB v6 55.8, MMLU-Pro 79.1, IFEval 89.8, AA-LCR 57.0, LongBench v2 50.0. The card reports no Vietnamese-specific score — [HF model card Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B)
- Native context is 262,144 tokens. Licence is Apache 2.0 — [HF model card](https://huggingface.co/Qwen/Qwen3.5-9B)
- One third-party page lists LCB v6 82.7 for the 9B. That is the GPT-OSS-120B figure from the official table, so it is a copy error — [APXML](https://apxml.com/models/qwen35-9b) vs [Together AI (65.6)](https://www.together.ai/models/qwen3-5-9b)
- Small Qwen3.5 models (9B, 4B, 2B, 0.8B) were released on 2026-03-02 — [Qwen release-history aggregator](https://try-qwen-ai.com/updates/release-history/). The card itself only says "February 2026" ([HF](https://huggingface.co/Qwen/Qwen3.5-9B)). Either date is before 2026-10-01.
- A community fine-tune, Qwick-3.5-9B, claims +7.3 pp LiveCodeBench over the base model. This is the uploader's own claim and has not been verified — [Featherless](https://featherless.ai/models/horiuchinobuyuki/Qwick-3.5-9B)

**Gemma 4 (Apache-2.0)**
- Gemma-4-12B "Unified": 11.95B dense parameters. LCB v6 72.0, MMLU-Pro 77.2, MMMLU 83.4, Tau2 69.0, GPQA-D 78.8, MRCR v2 128k 43.4. Gemma-4-E4B: LCB v6 52.0, MMLU-Pro 69.4, MMMLU 76.6, Tau2 42.2 — [HF google/gemma-4-12b-it](https://huggingface.co/google/gemma-4-12b-it); [Gemma 4 model card](https://ai.google.dev/gemma/docs/core/model_card_4)
- E4B is "4.5B effective (8B with embeddings)". E2B is 2.3B effective (5.1B with embeddings). The 26B-A4B MoE has 25.2B total parameters, which disqualifies it under the cap — [Gemma 4 model card](https://ai.google.dev/gemma/docs/core/model_card_4)
- Licence is Apache 2.0. Gemma 4 supports 35+ languages out of the box and was pre-trained on 140+ languages. Thinking is switched on with a `<|think|>` token in the system prompt — [Gemma 4 model card](https://ai.google.dev/gemma/docs/core/model_card_4)
- Release dates: E2B, E4B, 26B and 31B on 2026-03-31 (other sources say 2026-04-02). The 12B came out on 2026-06-03 — [Gemma releases page, via search](https://ai.google.dev/gemma/docs/releases); [Google on X](https://x.com/Google/status/2062203526588088452?lang=en). The HF card cites arXiv 2607.02770 dated 2026-07-02, which is probably the tech-report date — [HF](https://huggingface.co/google/gemma-4-12b-it). The task brief said "2026-05", which matches none of these.

**Ministral-3-14B-Instruct-2512 (Apache-2.0)**
- Released 2025-12-04. It has a 13.5B language model plus a 0.4B vision encoder, and 256K context — [Together AI](https://www.together.ai/models/ministral-3-14b-instruct-2512); [HF Mistral card](https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512-BF16)
- Artificial Analysis (independent) scores it LiveCodeBench 35.1%, MMLU-Pro 69.3%, GPQA-D 57.2%, Coding Index 14.4 — [OpenRouter](https://openrouter.ai/mistralai/ministral-14b-2512). The separate *Reasoning* variant scores LCB 64.6 — [llm-stats](https://llm-stats.com/models/ministral-3-14b-instruct-2512)
- On Red Hat's FP8 build it scores IFEval 76.86 — [RedHatAI HF](https://huggingface.co/RedHatAI/Ministral-3-14B-Instruct-2512)

**NVIDIA Nemotron-Nano-9B-v2 (NVIDIA Open Model License, not Apache)**
- Released 2025-08 (Together says 2025-08-12, llm-stats says 2025-08-18). It is a hybrid Mamba2-Transformer (27 Mamba layers, 4 attention layers) with 128K context, and reasoning can be toggled on or off — [Together AI](https://www.together.ai/models/nvidia-nemotron-nano-9b-v2); [VentureBeat](https://venturebeat.com/ai/nvidia-releases-a-new-small-open-model-nemotron-nano-9b-v2-with-toggle-on-off-reasoning)
- Reasoning on: LiveCodeBench 71.1, IFEval 90.3, RULER-128K 78.9, GPQA 64.0. NVIDIA claims up to 6× the throughput of Qwen3-8B at 8k input / 16k output. In the tech report on the 07/24–12/24 LCB window, Qwen3-8B scores 59.5 and Qwen3-14B 63.08 — [NVIDIA tech report](https://research.nvidia.com/labs/adlr/files/NVIDIA-Nemotron-Nano-2-Technical-Report.pdf); [Neurohive summary](https://neurohive.io/en/state-of-the-art/nvidia-nemotron-nano-2-reasoning-and-code-generation-model-outperforms-qwen3-8b-on-benchmarks-and-supports-128k-context/)
- VentureBeat says the licence has no revenue-threshold clause — [VentureBeat](https://venturebeat.com/ai/nvidia-releases-a-new-small-open-model-nemotron-nano-9b-v2-with-toggle-on-off-reasoning)

**No newer small Qwen**
- Qwen3.6 has only open 35B-A3B (2026-04-16) and 27B (2026-04-22) models. Qwen3.8 (2026-08) is open only at 27B dense. No 9B-class successor to Qwen3.5 exists — [search summary of Qwen3.6 repo discussion and guides](https://github.com/QwenLM/Qwen3.6/discussions/11); [insiderllm guide](https://insiderllm.com/guides/qwen-models-guide/)

**Table QA / data analysis (proxy evidence, English)**
- TableZoomer, a code (PoT) multi-agent framework on DataBench, scored Qwen3-8B 67.82 and Qwen3-14B 76.25 (first column, probably overall). TableZoomer with Qwen3-8B beats a baseline Qwen3-32B. Errors come mostly from misreading the question or table and from code errors such as wrong column names — [arXiv 2509.01312](https://www.arxiv.org/pdf/2509.01312)
- ReasonTabQA (2026-01): Qwen3-8B scores 40.97 without thinking and 49.87 with thinking. Qwen3-32B with thinking scores 58.76. Qwen3-8B after Think-SFT plus TabCodeRL scores 61.89 — [arXiv 2601.07280](https://arxiv.org/html/2601.07280v1)
- The TableBench leaderboard has Qwen3-32B at 52.45 — [TableBench](https://tablebench.github.io/)

**Text-to-SQL (BIRD dev)**
- Zero-shot execution accuracy: Qwen2.5-Coder-7B 42.6, Qwen2.5-Coder-14B 52.0, 32B 54.9, Llama-3.1-8B 37.1. Self-correction adds 1.2–3.7 pp at 1.1–1.5× the tokens. Schema linking gave no significant gain — [arXiv 2606.29733](https://arxiv.org/html/2606.29733)
- With MCTS (Alpha-SQL), Qwen2.5-Coder-14B reaches 68.7 — [arXiv 2502.17248](https://arxiv.org/pdf/2502.17248)
- I found no BIRD or Spider 2.0 numbers for Qwen3.5-9B, Gemma-4-12B or Ministral-3 — (search, see Gaps)

**Vietnamese**
- VMLU (Zalo AI and JAIST) has 10,880 multiple-choice questions over 58 subjects — [ACL 2025](https://aclanthology.org/2025.acl-long.563/). The leaderboard snapshot of 2026-04-25 is led by Qwen3-based fine-tunes (MISA-AI-1.0 81.26, Vi-Sovereign-Medium 80.57). No ≤15B general model appears except KiLM-13b at 66.07 — [NRL VN-Bench](https://www.nrl.ai/en/bench)
- On a strict benchmark built on Vietnam's 2025 exam marking scheme, Qwen3.5-9B scores 90.7 and Qwen3.5-27B 93.8. The metric semantics are unclear from the snippet — [arXiv 2608.18336](https://arxiv.org/pdf/2608.18336)
- Vietnamese dialect inputs lower performance by 2.82% on average across ten instruction-tuned models, and QA degrades the most. The model names were not visible in the abstract — [arXiv 2608.10414](https://arxiv.org/abs/2608.10414)

### Inferences
- Gemma-4-12B-it has the strongest published coding (LCB 72.0) and multilingual (MMMLU 83.4 vs 81.2) scores under the cap, with 11.95B parameters. It is the main challenger to Qwen3.5-9B. It also leaves about 3B of headroom, which is too little for a second strong model.
- Ministral-3-14B-Instruct is clearly weaker on code (LCB about 35) and uses almost the whole 15B budget. It is low priority.
- Qwen2.5-Coder-14B and Phi-4 are 2024-era models. Qwen3.5-9B and Gemma-4-12B beat them on general coding benchmarks, and they use almost the full budget. The only reason to keep Qwen2.5-Coder-14B is its strong BIRD/SQL record.
- For our task the bottleneck is question/table understanding and column names (TableZoomer error analysis), more than raw coding. IFEval and multilingual scores therefore matter as much as LCB.

### Gaps
- No public Vietnamese table-QA or Vietnamese code-gen benchmark covers these models. VMLU has no official Qwen3.5 or Gemma 4 entries.
- I could not extract thinking vs non-thinking numbers for Qwen3-4B/8B/14B (the Qwen3 tech report PDF did not parse). I found no non-thinking LCB number for Qwen3.5-9B or Gemma-4-12B. The model cards appear to report thinking mode.
- I found no source for the Phi-4 or Granite 4 licence, release date or benchmarks in this pass. From memory (unverified), Phi-4 is MIT and was released 2024-12. Verify before use.
- I found no DABench, DSBench or Spider 2.0 numbers for any candidate.
- The Qwen3.5-9B card summary had conflicting architecture text ("sparse MoE" vs a dense hybrid layout). This matters for the total-parameter declaration: the user's 9.65B figure should be checked against the safetensors index.

## Is Qwen3.5-9B thinking mode worth enabling for code generation?

### Takeaway
Thinking helps code and table QA a lot when it has enough tokens (Qwen3-8B: LCB 55.6 with thinking vs 21.8 without; ReasonTabQA +8.9 pp). Small Qwen3.5 models sometimes never stop thinking, and truncated thinking collapses accuracy. If enabled, use a hard reasoning budget (vLLM reasoning budget) and measure on train. Fewer thinking candidates may beat N=8 non-thinking ones, or may not, within 6 hours.

### Cited Findings
- Qwen3.5 thinks by default. Turn it off with `enable_thinking=False`. Recommended non-thinking sampling is temperature 0.7, top_p 0.8, top_k 20, presence_penalty 1.5 — [HF card](https://huggingface.co/Qwen/Qwen3.5-9B)
- On LiveCodeBench, Qwen3-8B scores 55.6% with thinking and 21.8% without — [ThinKV, arXiv 2510.01290](https://arxiv.org/pdf/2510.01290)
- On ReasonTabQA, Qwen3-8B scores 40.97 without thinking and 49.87 with it — [arXiv 2601.07280](https://arxiv.org/html/2601.07280v1)
- Under a fixed 512-token output cap, Qwen3.5-27B scores 95.5% on GSM8K without thinking and 18.4% with it, because 99.3% of thinking responses get truncated. The "thinking tax" for an 8B model was 36.2 pp at the same cap — [Coupling Tax, arXiv 2605.07686](https://arxiv.org/pdf/2605.07686)
- Qwen3-4B and Qwen3.5-4B in thinking mode never closed `</think>` on a non-trivial fraction of prompts. The authors capped them at 32K tokens with vLLM's configurable reasoning budget. Qwen publishes no official budget for the 4B/9B — [Mellum2 tech report, arXiv 2605.31268](https://arxiv.org/pdf/2605.31268)
- A Kaitchup evaluation also capped quantized Qwen3.5 at 32k because of overthinking and loops — [Kaitchup](https://kaitchup.substack.com/p/qwen35-quantization-similar-accuracy)
- Qwen3 supports thinking budgets for fine-grained control of reasoning effort — [Qwen3 tech report](https://arxiv.org/pdf/2505.09388)

### Inferences
- Budget arithmetic: 2000 questions in about 5.5 h on 2 GPUs is about 20 s of GPU time per question per card. At 1–2k thinking tokens per candidate, throughput rather than accuracy probably limits thinking to N of about 2–4 candidates. The team should measure tokens/s on a 5090 before deciding.
- A hybrid is worth testing: non-thinking for N-1 candidates plus one budgeted thinking candidate (for example a 1–2k-token budget), or thinking only on the repair round after a traceback. A budget cut must force `</think>` and then the answer. Plain truncation is disastrous (Coupling Tax).
- Reproducibility risk: long thinking traces make outputs more sensitive to batching nondeterminism.

### Gaps
- I found no published accuracy-vs-thinking-budget curve for Qwen3.5-9B on code.
- I found no direct measurement of thinking tokens per question on pandas/table tasks for Qwen3.5-9B.

## Are there strong fine-tunes or official variants ≤15B (released before 2026-10-01, permissive licence)?

### Takeaway
No official Qwen "coder" or "2507-style" update exists for the Qwen3.5 small models. Qwen3.6 and Qwen3.8 open weights are 27B and up. The credible official alternatives are Gemma-4-12B-it and E4B (Apache-2.0), Ministral-3-14B Instruct and Reasoning (Apache-2.0), and Nemotron-Nano-9B-v2 (NVIDIA Open Model License, 2025-08). I found no strong Vietnamese ≤15B code model.

### Cited Findings
- No Qwen3.6 small models exist. One community comment says they "won't opensource anymore" (unofficial). Qwen3.8 is open only at 27B — [GitHub discussion](https://github.com/QwenLM/Qwen3.6/discussions/11); [insiderllm](https://insiderllm.com/guides/qwen-models-guide/)
- Gemma-4-12B-it: Apache-2.0, released 2026-06-03 — [Gemma releases](https://ai.google.dev/gemma/docs/releases); [HF](https://huggingface.co/google/gemma-4-12b-it)
- Ministral-3-14B: Instruct and Reasoning 2512 variants, Apache-2.0, released 2025-12-04 — [HF](https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512-BF16); [llm-stats](https://llm-stats.com/models/ministral-3-14b-instruct-2512)
- Nemotron-Nano-9B-v2 (and a 12B-v2-Base): NVIDIA Open Model License — [NVIDIA report](https://research.nvidia.com/labs/adlr/files/NVIDIA-Nemotron-Nano-2-Technical-Report.pdf); [VentureBeat](https://venturebeat.com/ai/nvidia-releases-a-new-small-open-model-nemotron-nano-9b-v2-with-toggle-on-off-reasoning)
- On VMLU, the Vietnamese fine-tunes at the top (MISA-AI-1.0, Vi-Sovereign-Medium, Cake-Mochi) are Qwen3-32B-class models, too big for the cap — [NRL VN-Bench](https://www.nrl.ai/en/bench)
- Community Qwen3.5 SQL fine-tunes exist, such as a Qwen3.5-2B distilled from 27B that claims about 68.5 BIRD dev EX with 7-sample voting. These are single-author claims — [HF AlioLeuchtmann](https://huggingface.co/AlioLeuchtmann/qwen-3.5-sql-27B-Distill-2B)

### Inferences
- Community fine-tunes (Qwick, SQL distills) come from individual authors, not "reputable orgs". Their licences inherit Apache-2.0, but their training data is unknown. Avoid them unless they win clearly in the bake-off.
- Whether the NVIDIA Open Model License is "permissive" enough for the competition is a question for the organizers. Gemma, Qwen and Mistral are cleanly Apache-2.0.

### Gaps
- I did not check IBM Granite 4, DeepSeek-R1 distills (Qwen-7B/14B), SeaLLM, Vistral or Arcee in this pass. Their dates, licences and scores are unverified.

## Ensembles and cascades under the 15B cap

### Takeaway
Some papers suggest that mixing model families beats sampling one model repeatedly for code. Voting must use execution results or behaviour, not exact text. Our pipeline already votes on executed results. Qwen3.5-9B + Qwen3.5-4B (14.31B) is the only strong pair under the cap. Both models come from the same family and probably make correlated errors. Gemma-4-E4B (8B with embeddings) + Qwen3.5-4B (4.66B) = about 12.7B is a cross-family alternative, but both models are weak.

### Cited Findings
- A study of cross-family LLM ensembles for code generation and repair found that an ensemble of all models beats ensembles of only large or only small models. A diversity-based (CodeBLEU) selector captures over 95% of the theoretical potential for small-model ensembles. Models often produce syntactically similar but wrong code, so pure consensus can mislead — [arXiv 2510.21513](https://arxiv.org/pdf/2510.21513)
- EnsLLM votes across candidates from different LLMs using syntactic, semantic and behavioural similarity, because different LLMs are not calibrated — [arXiv 2503.15838](https://arxiv.org/html/2503.15838v1)
- SLM-MUX picks between small models by self-consistency (N=5 per model). Mistral-Small-24B + Qwen2.5-Coder-7B reached 0.939 pass@1 on HumanEval — [arXiv 2510.05077](https://arxiv.org/pdf/2510.05077)
- Self-ensembles cannot draw on the strengths of other models, and fusion can be misled when weak members make correlated errors — [arXiv 2607.29087](https://arxiv.org/pdf/2607.29087)
- For small models, majority voting lowered per-problem accuracy on 56.6% (Qwen2.5-7B) and 65.7% (Llama-3-8B) of hard GPQA problems, even though the average rose slightly — [arXiv 2608.11403](https://arxiv.org/html/2608.11403)

### Inferences
- I found no compute-matched head-to-head (same token budget) comparing a heterogeneous ensemble with self-consistency at the ≤15B scale. The gain is unproven for our setting.
- Practical options, in priority order:
  1. Single Qwen3.5-9B or Gemma-4-12B with N candidates and execution voting (the current design).
  2. Qwen3.5-9B on GPU0 and Qwen3.5-4B on GPU1 (14.31B), voting together, with 4B weighted lower. Calibrate agreement across the two models as a separate abstain feature. Disagreement between models is likely a better abstain signal than agreement within one model.
  3. A cascade: 4B first, and escalate to 9B when the 4B candidates disagree. This only saves time, and accuracy probably drops.
- Gemma-4-12B (11.95B) cannot be paired with any useful second model. Adding Qwen3.5-2B would come to about 14B, if that size is about 2B (not verified).
- Embedding or reranker models count toward the cap, so similarity-based voting should use executed results, not embeddings.

### Gaps
- There is no evidence specific to Vietnamese or tabular data on cross-model voting.
- I did not verify the exact parameter count of Qwen3.5-2B.

## vLLM on RTX 5090 (support, VRAM)

### Takeaway
Qwen3.5 (Gated DeltaNet hybrid) on SM120 is workable but fragile. FP8 weight quantization has crashed in several reports. FP8 KV cache slowed the hybrid model down, and some fused GDN kernels are gated off for SM120. BF16 for a 9–12B model (about 19–24 GB of weights) fits in 32 GB, with less room for KV. Plan for BF16 weights with a BF16 KV cache, pin the vLLM version, and check the GDN kernel path in the startup log.

### Cited Findings
- Qwen3.5 on vLLM needs vLLM from main/nightly (at card time). `--language-model-only` skips the vision encoder to free KV memory. `--reasoning-parser qwen3` handles thinking — [HF card](https://huggingface.co/Qwen/Qwen3.5-9B)
- On SM120 (RTX PRO 5000, vLLM 0.17.1, CUDA 13): GDN models needed `--max-num-batched-tokens 2096`. FLASH_ATTN + `--kv-cache-dtype fp8` crashed silently. Five undocumented fixes were needed — [vLLM #37714](https://github.com/vllm-project/vllm/issues/37714)
- `--quantization fp8` on a Qwen3.5 hybrid crashes in `cutlass_scaled_mm` inside the GDN layer (GB10, sm_121). It works without FP8 — [vLLM #40934](https://github.com/vllm-project/vllm/issues/40934)
- FP8 block-scaled (compressed-tensors w8a8) weights fail on RTX 5090 with a DeepGEMM assertion — [vLLM #51884](https://github.com/vllm-project/vllm/issues/51884)
- On RTX 5090 (SM120), the fused GDN decode kernel is gated to SM100 in some builds. It falls back to Triton/FLA. One of the two gates is still open. Look for the log line "Qwen3.5 GDN decode kernel: triton" — [HF Qwen3.8-27B discussion #51](https://huggingface.co/Qwen/Qwen3.8-27B/discussions/51)
- FP8 KV cache made vLLM slower on the hybrid model on a 5090 (1,195 → 776 tok/s at 32 requests), because KV pages and GDN state share one block pool — [computingforgeeks](https://computingforgeeks.com/tensorrt-llm-vs-vllm/)
- Another user reported being unable to run any Qwen model on an RTX 5090 — [vLLM #41695](https://github.com/vllm-project/vllm/issues/41695)
- Gemma-4-12B runs in about 16 GB VRAM and about 7 GB at 4-bit, per Google and press coverage — [Google on X](https://x.com/Google/status/2062203526588088452?lang=en); [VentureBeat](https://venturebeat.com/technology/googles-new-open-source-gemma-4-12b-analyzes-audio-video-and-runs-entirely-locally-on-a-typical-16gb-enterprise-laptop)

### Inferences
- BF16 weight sizes are about 2 bytes/param: Qwen3.5-9B about 19 GB, Gemma-4-12B about 24 GB, Qwen3.5-4B about 9 GB. All fit on one 32 GB card. A 9B+4B pair fits as one model per card.
- Gemma-4-12B at BF16 leaves only about 6 GB for KV per card. That limits concurrency, though sliding-window attention (1024) reduces KV use. Throughput must be measured.
- Dense attention models (Gemma 4, Ministral 3, Qwen3) avoid the GDN-specific SM120 problems. That is a robustness argument for having a non-Qwen3.5 fallback ready.

### Gaps
- I found no first-hand report of Gemma-4-12B or Ministral-3 running on vLLM on an RTX 5090. Measured tok/s figures for any candidate on a 5090 are also missing.

## Ranked shortlist (synthesis, for the bake-off)
1. **Qwen3.5-9B** (current): Apache-2.0, released 2026-03. LCB 65.6, IFEval 91.5. Risks are GDN on SM120 and runaway thinking. Keep it as the baseline.
2. **Gemma-4-12B-it**: Apache-2.0, released 2026-06-03. It has the highest LCB (72.0) and MMMLU (83.4) under the cap, and a dense architecture. Highest priority for the bake-off.
3. **Qwen3.5-9B + Qwen3.5-4B** (14.31B): cross-model voting and agreement as an abstain feature. Test only if (1) wins.
4. **Nemotron-Nano-9B-v2**: LCB 71.1 and high throughput, but it is from 2025-08, its Vietnamese ability is unknown, and its licence is custom NVIDIA.
5. **Qwen3-14B / Ministral-3-14B / Phi-4 / Qwen2.5-Coder-14B**: each uses nearly the whole budget for weaker or older code scores. Qwen2.5-Coder-14B is only interesting as an SQL specialist.
