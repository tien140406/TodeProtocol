# Fine-tune ~9B (Qwen3.5-9B) bằng rejection sampling cho DataMate trong ~5 ngày

Bối cảnh repo (đọc trực tiếp, không phải nguồn web): `scripts/build_fewshot.py` đã sinh "few-shot bank" từ ứng viên đúng trên train (lấy ứng viên đầu tiên khớp gold) và `datamate/fewshot.py` đã dùng nó ở inference. Plan `docs/superpowers/plans/2026-11-01-datamate-agent.md` mục 6 đã chốt "Bỏ LoRA" vì thời gian. Commit gần nhất cho thấy train PA = 0.400 (prompt hiện tại). Như vậy dữ liệu RFT gần như đã có sẵn: chính bank này, chỉ cần giữ nhiều hơn 1 lời giải/câu.

## 1. Bằng chứng RFT / STaR / ReST-EM / GRPO giúp model nhỏ trên code, SQL, table QA

### Takeaway
Có bằng chứng nhất quán là lọc theo thực thi rồi fine-tune (hoặc GRPO với reward = kết quả thực thi khớp) cải thiện model 7–8B vài điểm đến >10 điểm, nhưng các kết quả lớn đều dùng hàng nghìn–triệu mẫu và nhiều GPU-ngày; với tập nhỏ cỡ ~2–3k bài (giống APPS), gần như toàn bộ lợi ích đến từ vòng đầu tiên và vòng thứ hai bắt đầu overfit.

### Cited Findings
- ReST-EM: sinh mẫu, lọc bằng phản hồi nhị phân (chạy code/kiểm đáp án), fine-tune, lặp; mỗi vòng fine-tune lại từ base model để tránh drift — [Singh et al. 2023, arXiv 2312.06585](https://arxiv.org/abs/2312.06585)
- ReST-EM trên APPS: PaLM 2-L tăng 6.4% pass@1 sau vòng 1; "most of the gains for APPS come from the first iteration, and more iterations lead to a regression on both APPS and HumanEval"; APPS chỉ có 2.342 bài train (≈1/3 MATH), khoảng cách train–test tăng mạnh sau vòng 2 — [ReST-EM HTML v4](https://arxiv.org/html/2312.06585v4)
- ReST-EM sinh 64 lời giải/bài cho APPS và cắt tối đa 10 lời giải đúng/bài để không nghiêng về bài dễ — [ReST-EM HTML v4](https://arxiv.org/html/2312.06585v4)
- Dữ liệu tự sinh có lọc cho lợi ích lớn hơn fine-tune trên dữ liệu người viết; lợi ích tăng theo kích thước model — [ReST-EM, arXiv](https://arxiv.org/abs/2312.06585)
- RFT (Yuan et al.): yếu tố quyết định là số lượng lời giải *khác nhau* (distinct reasoning paths), dedup lời giải trùng; gộp mẫu từ nhiều model tăng hiệu quả; lợi ích lớn nhất ở model yếu — [Yuan et al. 2023, arXiv 2308.01825](https://arxiv.org/abs/2308.01825)
- Hạn chế đã biết của RFT: bài dễ có nhiều lời giải đúng hơn nên dữ liệu lệch về bài dễ — [tóm tắt rl-llm-wiki về 2308.01825](https://huggingface.co/datasets/rl-llm-wiki/knowledge-base/commit/bbfa92f98017b1c5703017075f68e70399cf3a0f)
- Arctic-Text2SQL-R1-7B: GRPO với reward đơn giản (1 nếu kết quả thực thi khớp gold, cộng điểm cú pháp hợp lệ); BIRD-dev 68.9, trung bình 6 benchmark 57.2 so với OmniSQL-7B 54.4; nhưng xuất phát từ checkpoint OmniSQL đã SFT trên hàng triệu mẫu và dữ liệu BIRD/Spider/Gretel — [arXiv 2505.20315](https://arxiv.org/abs/2505.20315), [HF model card](https://huggingface.co/Snowflake/Arctic-Text2SQL-R1-7B)
- Khi khởi đầu từ Qwen2.5-Coder-7B-Instruct thay vì OmniSQL-7B, Arctic-R1 thấp hơn ~4 điểm BIRD-dev (khoảng 63.9–64.8 so với 67.6–69.4) — [arXiv 2505.20315 v2](https://arxiv.org/html/2505.20315v2)
- SQL-R1: 200k mẫu SFT + 5k mẫu khó cho RL (GRPO), base Qwen2.5-Coder 3B/7B/14B — [alphaXiv 2504.08600](https://www.alphaxiv.org/abs/2504.08600v4)
- Chi phí GRPO text-to-SQL: SQL-Zero mỗi vòng 7B ~26 giờ trên 3 GPU, tổng ~820 GPU-giờ; CogniSQL-R1-Zero (GRPO Qwen2.5-Coder-7B) dùng 5.024 cặp, peak <40 GB/GPU — [SQL-Zero arXiv 2609.04697](https://arxiv.org/pdf/2609.04697), [CogniSQL arXiv 2507.06013](https://arxiv.org/pdf/2507.06013)
- OmniSQL-7B (Qwen2.5-Coder-7B SFT trên SynSQL-2.5M + Spider/BIRD): +8.4 điểm trung bình so với base (52.8 → 61.2); 7B hưởng lợi từ full FT nhiều hơn, LoRA đủ cho 14B/32B — [OmniSQL arXiv 2503.02240](https://arxiv.org/pdf/2503.02240); con số +8.4 trích qua [báo cáo CS224R Stanford](https://cs224r.stanford.edu/projects/pdfs/CS224R_Final_Project_Report%20(3).pdf)
- Table-r1 (program-based table reasoning, 2506.06137): SSL hiểu layout bảng + GRPO biến thể; ≥15% so với base LLaMA-8B trên 4 benchmark; Qwen2.5-Coder-7B đạt 76.5% WTQ; cold start bằng distill từ model lớn là đóng góp lớn nhất; GRPO "biến pass@16 thành pass@1" — [arXiv 2506.06137](https://arxiv.org/pdf/2506.06137)
- Table-R1 (region-based, 2505.12415): +14.36 điểm trung bình trên nhiều base model — [arXiv 2505.12415](https://arxiv.org/html/2505.12415)
- TableGPT-R1: trộn dữ liệu reasoning tổng quát vào RL để tránh quên thảm họa (HumanEval 95.73, GSM8K 95.60) — [Lacuna summary](https://lacuna.tiptreesystems.com/work/tablegpt-r1-advancing-tabular-reasoning-through-reinforcement-learning/wrk_30fc720132cd0191a5f5f8c23dbb813a)

### Inferences
- DataMate gần với ReST-EM/APPS nhất (≈3.000 câu, reward nhị phân, ít dữ liệu), nên kỳ vọng thực tế là **một vòng RFT**, lợi ích vài điểm trên câu đã "giải được đôi khi" (pass@N > 0 nhưng pass@1 thấp), không mở rộng tới câu model chưa bao giờ giải được. Đây cũng chính là thứ bỏ phiếu N=8 + few-shot đã khai thác một phần, nên lợi ích biên sau voting có thể nhỏ hơn số trong paper (paper đo pass@1 greedy).
- Con số GRPO lớn (Arctic, SQL-R1, Table-r1) đều cần SFT/cold-start trên dữ liệu lớn và hàng chục–hàng trăm GPU-giờ; không khả thi trong 5 ngày trên 1×5090 với rủi ro tooling Qwen3.5 (xem mục 2).
- Do 30 shop với nhiều câu cùng template, dữ liệu RFT sẽ lặp mẫu rất mạnh; cần cap số lời giải/câu (ReST-EM dùng 10) và dedup theo code chuẩn hóa.

### Gaps
- Không tìm thấy paper nào làm RFT/GRPO trên pandas-code QA tiếng Việt hay với chỉ ~30 "database"; không có số liệu trực tiếp về khái quát hóa sang shop/ngành mới.
- Không tìm được con số GPU-giờ của SQL-R1.
- Không có bằng chứng định lượng về lợi ích RFT *sau* khi đã có self-consistency voting.

## 2. LoRA vs full FT cho 8–9B trên 1×RTX 5090 32 GB; tooling cho Qwen3.5 và Blackwell; thời gian

### Takeaway
bf16 LoRA cho Qwen3.5-9B cần ~22 GB (vừa 5090), QLoRA bị Unsloth khuyên tránh với Qwen3.5, full FT không vừa 32 GB. LoRA đủ tốt cho SFT tập nhỏ và cho RL. Huấn luyện SFT ~5–10k mẫu ngắn (~1–3 M token) ước tính vài giờ, nhưng con số throughput 5090 là ước lượng bên thứ ba.

### Cited Findings
- Unsloth hỗ trợ fine-tune Qwen3.5 (0.8B–122B), cả SFT và RL; VRAM bf16 LoRA: 4B 10 GB, **9B 22 GB**, 27B 56 GB; full FT dùng ~4× VRAM — [Unsloth Qwen3.5 Fine-tuning Guide](https://unsloth.ai/docs/models/qwen3.5/fine-tune)
- "It is not recommended to do QLoRA (4-bit) training on the Qwen3.5 models" — [Unsloth Qwen3.5 guide](https://unsloth.ai/docs/models/qwen3.5/fine-tune)
- Qwen3.5 cần transformers v5 — [Unsloth Qwen3.5 guide](https://unsloth.ai/docs/models/qwen3.5/fine-tune)
- Muốn giữ khả năng reasoning khi trộn dữ liệu: giữ ≥75% mẫu có reasoning, hoặc bỏ reasoning hoàn toàn (với DataMate đang `enable_thinking=False`, bỏ reasoning là phù hợp) — [Unsloth Qwen3.5 guide](https://unsloth.ai/docs/models/qwen3.5/fine-tune)
- GRPO cho Qwen3.5 chạy trong Unsloth chỉ khi tắt fast vLLM inference (dùng Unsloth inference) ⇒ rollout chậm hơn — [Unsloth Qwen3.5 guide](https://unsloth.ai/docs/models/qwen3.5/fine-tune)
- Issue Unsloth #4188: Qwen3.5-9B train rất chậm, VRAM gần đầy, CPU cao (với max_seq_length 16384); #4108: load_in_4bit không có tác dụng với 27B — [#4188](https://github.com/unslothai/unsloth/issues/4188), [#4108](https://github.com/unslothai/unsloth/issues/4108)
- Unsloth hỗ trợ Blackwell RTX 50 (5060–5090) và có Docker image — [Unsloth Blackwell blog](https://unsloth.ai/docs/blog/fine-tuning-llms-with-blackwell-rtx-50-series-and-unsloth.md)
- Throughput huấn luyện 8B QLoRA trên 5090 ~720 tok/s (so với ~520 trên 4090) — [Spheron](https://www.spheron.network/blog/rtx-5090-vs-rtx-4090/) (số có vẻ dùng lại giữa các bài, độ tin cậy thấp)
- LoRA khớp full FT với RL ngay cả rank 1; LR tối ưu của LoRA ≈10× full FT; áp LoRA lên mọi lớp, đặc biệt MLP; LoRA kém full FT khi batch lớn hoặc dataset lớn vượt dung lượng rank — [Thinking Machines, "LoRA Without Regret"](https://thinkingmachines.ai/blog/lora/); tái lập độc lập [michaelbzhu/lora-without-regret](https://github.com/michaelbzhu/lora-without-regret)
- LoRA học ít hơn nhưng quên ít hơn full FT (code IFT/CPT trên Llama-2-7B); rank cao (256) thu hẹp phần lớn khoảng cách ở IFT — [Biderman et al., arXiv 2405.09673](https://ar5iv.labs.arxiv.org/html/2405.09673)

### Inferences
- Lựa chọn hợp lý: Unsloth (hoặc TRL+PEFT) bf16 LoRA r=16–64, all-linear, seq_len 4–6k (prompt hiện tại có schema + few-shot), 1–2 epoch. Với ~5k mẫu × ~2k token ≈ 10 M token/epoch; ở 700–2.000 tok/s là ~1,5–4 giờ/epoch trên 1×5090 (ước lượng, phải đo).
- Chi phí thời gian lớn nhất không phải train mà là: (a) sinh dữ liệu (N=32–64 mẫu/câu × 3.000 câu bằng vLLM), (b) leave-one-business-out — làm đúng 30 fold là không khả thi; chỉ làm được k-fold theo shop (ví dụ 3 fold × 10 shop), mỗi fold một lần train.
- Qwen3-8B/14B: kiến trúc transformer thường, tooling và vLLM-LoRA ổn định hơn Qwen3.5 hybrid (GDN). Nếu chọn 14B, bf16 LoRA cần ~30+ GB, sát giới hạn 32 GB (suy luận từ tỉ lệ 9B→22 GB, chưa kiểm chứng).

### Gaps
- Không có benchmark tok/s đáng tin cho LoRA bf16 Qwen3.5-9B trên 5090; không rõ #4188 đã sửa chưa.
- Không kiểm chứng LLaMA-Factory/Axolotl hỗ trợ Qwen3.5 trên Blackwell.

## 3. Serving LoRA với vLLM: merged vs adapter; tất định; giới hạn 15B

### Takeaway
Với Qwen3.5 phải **merge** LoRA vào weights rồi serve như model thường: vLLM `--enable-lora` trên Qwen3.5 có lỗi âm thầm (adapter không áp dụng, output y như base) ở 0.22.0–0.32.1rc0, chỉ mới sửa trên main 19/10/2026. Merged LoRA không thêm tham số nên không ảnh hưởng hạn mức 15B.

### Cited Findings
- vLLM issue #49354: với Qwen3.5/3.6 hybrid-GDN, `enable_lora` cho output giống hệt base (base↔lora = 1.0) trong khi HF PEFT thay đổi output; nguyên nhân là lệch tiền tố `language_model.` giữa PEFT (Qwen3_5ForCausalLM) và vLLM (Qwen3_5ForConditionalGeneration); ảnh hưởng 0.22.0 đến 0.32.1rc0; sửa bởi PR #62224 merge vào main 2026-10-19; workaround: đổi tên key hoặc `merge_and_unload()` rồi load không cần `enable_lora` (~97% khớp HF LoRA) — [vLLM #49354](https://github.com/vllm-project/vllm/issues/49354)
- Các lỗi LoRA Qwen3.5 khác trên vLLM: startup fail với LoRA trên q/k/v do GQA (#36372, 0.17.1), lỗi `init_static_loras` với 2B (#36478), TP=4 + LoRA cần `--disable-custom-all-reduce` (#42583, 0.19.0) — [#36372](https://github.com/vllm-project/vllm/issues/36372), [#36478](https://github.com/vllm-project/vllm/issues/36478), [#42583](https://github.com/vllm-project/vllm/issues/42583)
- Unsloth khuyên export `merged_16bit` để tương thích vLLM — [Unsloth Qwen3.5 guide](https://unsloth.ai/docs/models/qwen3.5/fine-tune)

### Inferences
- Merged bf16 checkpoint giữ nguyên số tham số (9B) và nguyên pipeline serve hiện tại (2 server vLLM, 1/card), nên tái lập/tất định không đổi so với base; adapter runtime thêm một đường code (punica kernels) có thể đổi số học và là rủi ro tái lập không cần thiết.
- Bắt buộc có test hồi quy: so output greedy merged vs base trên ~20 câu (phải khác) và so với HF PEFT (phải gần khớp), để bắt lỗi "adapter âm thầm không áp".
- Nếu định lượng FP8 cho serving, phải merge trước rồi mới lượng tử hóa, và đo lại PA.

### Gaps
- Không xác nhận được bản vLLM release nào (sau 2026-10-19) đã chứa PR #62224 và có hỗ trợ SM120 ổn định.

## 4. Phương án rẻ hơn thu được phần lớn lợi ích

### Takeaway
Bằng chứng cho model 7–8B nghiêng về: tối ưu prompt / few-shot động có lời giải đã kiểm chứng thường ngang hoặc hơn fine-tune một mình; kết hợp cả hai đôi khi cộng thêm chút ít nhưng không ổn định. DataMate đã có few-shot bank, nên đường rẻ nhất là làm bank tốt hơn (nhiều lời giải đúng/câu, retrieval theo "khung câu hỏi" bỏ thực thể).

### Cited Findings
- BetterTogether (DSPy): trên mistral-7b/llama-2-7b/llama-3-8b, tối ưu prompt một mình cao hơn tối ưu weights một mình ở mọi cột (ví dụ 57.3 vs 29.3, 79.3 vs 37.3); xen kẽ hai cách cho thêm lợi ích — [Soylu et al., arXiv 2407.10930](https://arxiv.org/pdf/2407.10930); [DSPy BetterTogether docs](https://dspy.ai/current/api/optimizers/BetterTogether/)
- Với Qwen2.5-7B-Instruct trên GSM8K, MIPROv2 một mình 84.82 ± 0.50 so với Weights→Prompts 83.06 ± 1.08; trên Iris kết hợp giúp nhưng phương sai lớn — [ClusterFewshot, arXiv 2609.25939](https://arxiv.org/pdf/2609.25939)
- Có trường hợp MIPROv2 kém prompt viết tay (Macro F1 0.3848 vs 0.4273) — [arXiv 2605.09893](https://arxiv.org/pdf/2605.09893)
- DB-GPT-Hub: fine-tune LoRA hơn few-shot nhưng khoảng cách nhỏ với model mạnh (Qwen-72B LoRA vs base: 68.5 vs 64.8 ở 3-shot) và thu hẹp khi model lớn — [arXiv 2406.11434](https://arxiv.org/pdf/2406.11434)
- So sánh công bằng fine-tune few-shot vs ICL thường cho kết quả tương đương — [Mosbach et al. 2023](https://www.lsv.uni-saarland.de/wp-content/uploads/2023/07/Few-shot-Fine-tuning-vs.-In-context-Learning.pdf)
- Retrieval ví dụ cho text-to-SQL nên che thực thể để khớp theo cấu trúc câu hỏi (question skeleton), vì so khớp ngữ nghĩa thô bị thực thể chi phối — [CodeS arXiv 2402.16347](https://arxiv.org/pdf/2402.16347); [SQLfuse arXiv 2407.14568](https://arxiv.org/pdf/2407.14568)
- SQLPrompt (ICL ít nhãn): bỏ consistency decoding còn 55.9 EX, bỏ lọc thực thi còn 55.2, so với ~70.5 hệ đầy đủ — lọc thực thi + đồng thuận ở inference là đóng góp lớn — [arXiv 2311.02883](https://arxiv.org/pdf/2311.02883)
- Fine-tuned Gemini-1.5-Flash F1 59.31% thua prompting tăng cường retrieval 74.05% (phát hiện lỗ hổng code) — [arXiv 2512.04106](https://arxiv.org/pdf/2512.04106)

### Inferences
- Các cải tiến rẻ, cùng nguồn dữ liệu với RFT, theo thứ tự lợi ích/chi phí: (1) chạy train với N lớn (32–64) trên GPU thuê để bank có lời giải đúng cho nhiều câu hơn (cũng là bước 1 của RFT, nên không lãng phí nếu sau đó vẫn fine-tune); (2) retrieval theo khung câu hỏi đã che thực thể/ngày, loại ví dụ cùng `business_id` khi đánh giá (mô phỏng shop lạ); (3) checklist quy tắc rút từ lỗi thường gặp trên train (sai dấu percent, quên loại đơn hủy...) đưa vào system prompt; (4) DSPy/MIPRO ít đáng làm vì pipeline không viết bằng DSPy và chi phí tích hợp cao.
- Lưu ý: few-shot bank khi đánh giá trên train phải loại chính shop đang thử (leave-business-out), nếu không PA train bị thổi phồng.

### Gaps
- Không có so sánh trực tiếp RFT vs few-shot động có lời giải đã kiểm chứng trên cùng một tác vụ code/SQL.

## 5. Rủi ro và công thức tối thiểu

### Takeaway
Rủi ro chính là overfit 30 shop (vòng 2 trở đi chắc chắn hại theo ReST-EM), lỗi tooling Qwen3.5 (QLoRA, vLLM-LoRA âm thầm), và thời gian: với 14 ngày còn lại và Docker/tái lập chưa xong, fine-tune chỉ đáng làm như một nhánh song song có tiêu chí giữ/bỏ cứng, không chặn đường chính.

### Cited Findings
- Vòng lặp nhiều hơn trên tập nhỏ làm hồi quy cả in-domain và HumanEval — [ReST-EM HTML v4](https://arxiv.org/html/2312.06585v4)
- LoRA quên ít hơn full FT ở miền ngoài — [Biderman et al.](https://ar5iv.labs.arxiv.org/html/2405.09673)
- Trộn dữ liệu tổng quát chống quên — [TableGPT-R1 summary](https://lacuna.tiptreesystems.com/work/tablegpt-r1-advancing-tabular-reasoning-through-reinforcement-learning/wrk_30fc720132cd0191a5f5f8c23dbb813a)
- Lỗi vLLM-LoRA âm thầm trên Qwen3.5 — [vLLM #49354](https://github.com/vllm-project/vllm/issues/49354)
- QLoRA không khuyến nghị với Qwen3.5 — [Unsloth guide](https://unsloth.ai/docs/models/qwen3.5/fine-tune)

### Inferences
Đánh giá quyết định (suy luận, chưa đo):
- **Lợi ích kỳ vọng**: +0 đến +5 điểm PA sau voting, tập trung ở câu "đôi khi giải được"; có thể âm trên shop/ngành mới. Few-shot bank tốt hơn có thể lấy phần lớn lợi ích này với rủi ro thấp hơn.
- **Chi phí**: ~1 ngày sinh dữ liệu (dùng chung với cải tiến few-shot), ~0,5 ngày dựng môi trường train (transformers v5 + Unsloth trên Blackwell), ~0,5–1 ngày train 3 fold + 1 bản full, ~0,5 ngày đánh giá; tổng 2,5–3 ngày-người, vài chục giờ 5090.
- **Rủi ro thêm**: tiếng Việt — câu hỏi tiếng Việt nhưng output là code, nên quên tiếng Việt ít đáng lo; rủi ro lớn hơn là model học thuộc tên cột/shop của train (giảm bằng cap/dedup, che thực thể, k-fold theo shop). Mất khả năng tự sửa lỗi theo traceback nếu dữ liệu chỉ có lời giải đúng lượt đầu — nên giữ cả mẫu sửa lỗi thành công (vòng repair) trong dữ liệu.

Công thức tối thiểu nếu làm:
1. Sinh dữ liệu: base Qwen3.5-9B (đúng model sẽ nộp), prompt và few-shot y như inference (few-shot loại shop hiện tại), N=32 ở temperature 0.8–1.0 + các vòng repair; giữ ứng viên mà `score_one(...) == 1`; dedup theo code chuẩn hóa (bỏ comment/khoảng trắng); cap 4–8 lời giải/câu; bỏ câu unanswerable khỏi SFT (hoặc chỉ giữ một ít nếu đáp án unanswerable được sinh bằng code).
2. Định dạng: đúng chat template inference, `enable_thinking=False`, loss chỉ trên phần trả lời (assistant), không chèn few-shot vào mẫu train hoặc chèn đúng như inference (chọn một và giữ nhất quán).
3. Train: Unsloth/TRL bf16 LoRA, r=32, alpha=32–64, all-linear, LR ~1e-4–2e-4 (≈10× LR full FT), 1–2 epoch, 1 vòng duy nhất, luôn từ base.
4. Đánh giá: 3 fold theo shop (train trên 20 shop, chấm 10 shop còn lại, few-shot bank cũng loại 10 shop đó); so với base + cùng few-shot ở cùng N và cùng seed. Giữ chỉ khi PA tăng ≥ 2 điểm ở trung bình fold và không fold nào giảm (khớp tiêu chí bước 7 trong CLAUDE.md).
5. Serve: `merge_and_unload()` → bf16 → vLLM không `--enable-lora`; test hồi quy merged ≠ base và ≈ HF PEFT; chạy 2 lần kiểm tra tái lập. Parameter count không đổi (9B).
6. Mốc dừng: nếu chưa có kết quả fold trước ~10/11, bỏ nhánh này và nộp bản base.

GRPO/RLVR: không khuyến nghị trong khung thời gian này (cần cold-start, GRPO Qwen3.5 trong Unsloth phải tắt vLLM fast inference, chi phí cỡ hàng chục–hàng trăm GPU-giờ theo các paper SQL).

### Gaps
- Không có số đo thực tế pass@N vs pass@1 của DataMate trên train; đây là chỉ số quyết định trần lợi ích của RFT (RFT chỉ chuyển câu pass@N>0 thành pass@1) và nên đo trước khi quyết.
- Không có bằng chứng định lượng về quên tiếng Việt khi SFT code-only.
