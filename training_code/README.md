# Training code and data (TodeProtocol, DataMate)

**No model was trained or fine-tuned.** Both models run with their original public weights (see `/code/README.md`).

The only generated data is the few-shot bank `data/bank.jsonl` (3073 examples: 30 train businesses + 16 synthetic shops), which the
inference prompt draws worked examples from. It comes from the provided **train split** and from shops invented by code; public and private
test data were never used.

## How the bank was made
1. Run the code path of the agent on train questions with Qwen3.5-9B (laptop runs: Q4_K_M GGUF on llama.cpp,
   temperature 0 for candidate 0 and 0.7 with seed `crc32("<id>:<i>")` for the others).
2. `data_generation/build_fewshot.py` keeps, for each train question, the first generated program whose answer
   scores correct against `answers.jsonl`, skipping questions the deterministic library answers on its own:

       python data_generation/build_fewshot.py <train split> data/bank.jsonl <run dir> [<run dir> ...]

3. `data_generation/bank_from_train.py` adds entries made with the inference model itself (Qwen3.5-9B BF16 on vLLM
   0.32.0, one RTX 5090): the code path on every answerable train question, 3 candidates (temperature 0, then 0.7),
   own-shop examples hidden, the first program whose answer matches `answers.jsonl` kept (2643 of 2930 questions);
   the questions it missed were run once more with 8 candidates and 8 reasoning candidates
   (`--missing new.jsonl --n 8 --think 8`, 125 more kept); `--merge` joins the sets without duplicates.

       python data_generation/bank_from_train.py <train split> new.jsonl --base-url http://127.0.0.1:8000/v1

4. Synthetic shops (328 more entries): `data_generation/synth_shops.py` writes 16 invented shops of business types
   absent from train (nail salon, appliance instalments, laundry, gym): random data in messy layouts, questions from
   templates, answers computed by the script. `bank_from_train.py` then runs on them like step 3 (3 candidates,
   first program matching the script's answer kept) and `--merge` joins the result. No test data is involved.

       python data_generation/synth_shops.py synth --per-type 4

Which runs and which candidates were kept depend on sampling on that hardware, so a rebuild can differ; the bank
used for the submission is the file shipped here, with its SHA-256 in `data_manifest.json`.

Hardware: laptop (Ryzen 9 8945HS, RTX 4060 8 GB) for step 1; one rented RTX 5090 for step 3. Dependencies: `requirements.txt` (same as inference).
