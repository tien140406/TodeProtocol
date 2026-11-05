"""Noisy copies of train questions for measuring normalization (never built from public/private test).

Noise is spelling-level, not a word list (so it does not just mirror our abbreviation table): accents dropped,
'qu'->'w', 'gi'->'j', 'ph'->'f', 'c'->'k' before a/o/u, final 'nh'->'nk', 'không'->'k'. Fixed seed.
usage: uv run python scripts/make_noisy.py data/train 600 0 > .cache/noisy_train.jsonl
"""
import json
import random
import re
import sys
import unicodedata

_RULES = [(r"^qu", "w"), (r"^gi", "j"), (r"^ph", "f"), (r"^c(?=[aoăâôơu])", "k"), (r"nh$", "nk"), (r"^không$", "k")]


def strip_accents(s: str) -> str:
    s = unicodedata.normalize("NFD", s).replace("đ", "d").replace("Đ", "D")
    return unicodedata.normalize("NFC", "".join(c for c in s if unicodedata.category(c) != "Mn"))


def noisy(q: str, rng: random.Random) -> str:
    words = []
    for w in q.split():
        if re.search(r"\d", w) or rng.random() > 0.35:
            words.append(w)
            continue
        low = w.lower()
        for rx, rep in rng.sample(_RULES, len(_RULES)):
            if re.search(rx, strip_accents(low) if rep != "k" else low):
                low = re.sub(rx, rep, strip_accents(low) if rep != "k" else low)
                break
        words.append(low)
    out = " ".join(words)
    return strip_accents(out) if rng.random() < 0.5 else out


def main(split: str, n: int, seed: int) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    rng = random.Random(seed)
    qs = [json.loads(x) for x in open(f"{split}/questions.jsonl", encoding="utf-8")]
    for q in rng.sample(qs, n):
        print(json.dumps({**q, "question": noisy(q["question"], rng), "original": q["question"]}, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
