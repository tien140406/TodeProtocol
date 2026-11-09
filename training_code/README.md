# Training code and data (TodeProtocol, DataMate)

**No model was trained or fine-tuned.** Both models run with their original public weights (see `/code/README.md`).

The only generated data is the few-shot bank `data/bank.jsonl` (162 examples, 29 train businesses), which the
inference prompt draws worked examples from. It comes from the provided **train split only**; public and private
test data were never used.

## How the bank was made
1. Run the code path of the agent on train questions with Qwen3.5-9B (laptop runs: Q4_K_M GGUF on llama.cpp,
   temperature 0 for candidate 0 and 0.7 with seed `crc32("<id>:<i>")` for the others).
2. `data_generation/build_fewshot.py` keeps, for each train question, the first generated program whose answer
   scores correct against `answers.jsonl`, skipping questions the deterministic library answers on its own:

       python data_generation/build_fewshot.py <train split> data/bank.jsonl <run dir> [<run dir> ...]

Which runs and which candidates were kept depend on sampling on that hardware, so a rebuild can differ; the bank
used for the submission is the file shipped here, with its SHA-256 in `data_manifest.json`.

Hardware: laptop, Ryzen 9 8945HS, RTX 4060 8 GB. Dependencies: `requirements.txt` (same as inference).
