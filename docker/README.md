# DataMate – team TodeProtocol (Zalo AI Challenge 2026)

Run: `bash /code/predict.sh` (no arguments). Reads `/data` (read-only), writes `/result/submission.jsonl` (one line
per question, written as soon as it is answered) and one log file per question in `/result/logs/<id>.json`.
Temporary files go to `/tmp/datamate_cache`. Fully offline.

## Approach
1. **Reading data** (`src/datamate/loader.py`, `cleaners.py`): every CSV / XLSX sheet / SQLite table is loaded with
   header detection, number and date parsing. A per-shop profile maps columns to roles (order, date, item, quantity,
   amount, status, customer, staff, payment): read from the shop's README when its column list is in the known
   vocabulary, otherwise drafted by the LLM, then audited against the data (`audit.py`).
2. **Deterministic library** (`direct.py`, `sales.py`, `debt.py`, `imports.py`, `stock.py`, `lots.py`): the rulebook
   rules (revenue, best sellers, periods, debt, purchases, stock, lots, unit conversion) as Python functions. A
   question the router fully understands is answered by the library with no model call.
3. **Error correction** of unreadable words with a small seq2seq model (`corrector.py`), then the router again.
4. **Unanswerable rules** (`unanswerable.py`): periods fully outside the data and information the shop does not
   record.
5. **Rewrite** (`rewrite.py`): the LLM picks a template and slots that the library answers; the answer is kept unless
   the code path (6) agrees on a different answer with at least 75% of its candidates.
6. **Code path** (`agent.py`, `run.py`, `sandbox.py`): the LLM writes a pandas `answer(tables, periods, as_of)`
   function; 8 candidates (1 greedy + 7 sampled with fixed seeds), up to 2 repair rounds on errors, run in a
   subprocess sandbox with a timeout. When the vote is split, 8 reasoning (thinking) candidates are added, then up to
   3 rounds of 4 more while it stays split. The answer is given only when at least 75% of the candidates agree and it is plausible
   (`vote.py`), otherwise the question is abstained.
   Rulebook rows whose term appears in the question are repeated next to it (`rules.py`). A question that touches a
   row the library was not written against (new or reworded compared with the train rulebook kept in
   `/code/assets/fewshot/rulebook_train.md`) skips steps 2-5 and goes to the code path, which reads the rulebook.
7. A time watchdog lowers the number of candidates when the 6-hour budget runs short and abstains on what is left.

Settings are fixed in `predict.sh` and `src/datamate/run.py` (seed per candidate = crc32 of question id and index,
temperatures 0 / 0.7 / 0.6, max 64 sequences per vLLM server). One vLLM server per GPU (no tensor parallelism),
businesses split between the two servers.

## Models (all inference models: 10.05B parameters in total)
| model | public source | revision | release | license | parameters |
|---|---|---|---|---|---|
| Qwen3.5-9B | https://huggingface.co/Qwen/Qwen3.5-9B | c202236235762e1c871ad0ccb60c8ee5ba337b9a | 2026-02-27 | Apache-2.0 | 9,653,104,368 |
| vietnamese-error-correction (BARTpho-syllable) | https://huggingface.co/yammdd/vietnamese-error-correction | 4c5a5531e1a0cc2967ac3bd255cf2799ee10d8c1 | 2025-12-19 | MIT | 395,854,942 |

Original weights, no fine-tuning. Weights in `/code/models/`.

## Data
Only the provided train split was used during development; public and private test data were never used for
training. The few-shot bank (`/code/assets/fewshot/bank.jsonl`, 2745 train examples) is the only generated data; see
`/code/training_code/README.md` and `data_manifest.json`. No model training was performed.

## Logs
`/result/logs/<id>.json`: `id`, `answer`, `elapsed_ms`, `thinking` (reasoning text of each thinking call, as
generated, or null), `code` and `output` (every generated program executed and its result; for library answers the
function `src/datamate/direct.py::route` with its `inputs`), plus the pipeline's own fields (route, candidates, vote).
vLLM server logs: `/result/logs/vllm_gpu{0,1}.log`, pipeline log: `/result/logs/run.log`.

## Layout
`/code/predict.sh`, `/code/README.md`, `/code/requirements.txt`, `/code/src/datamate/` (inference code),
`/code/models/` (weights), `/code/assets/fewshot/` (few-shot bank), `/code/training_code/` (bank generation, data,
manifest).
