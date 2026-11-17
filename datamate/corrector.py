"""Vietnamese error correction (yammdd/vietnamese-error-correction, BARTpho-syllable 396M, MIT) as a guarded fallback.

The model fixes teencode, missing diacritics and typos, but it was trained on social media: it also turns shop
words into everyday ones ('dthu' -> 'dễ thấy', 'hop' -> 'hợp'). So its output is used word by word: a word of the
already-normalized question is replaced only when it is not a shop word, carries no digit, and the change is short.
"""
import difflib
import os
import re
import threading
from pathlib import Path

from datamate.vnlang import is_syllable

_MODEL = Path(os.environ.get("DATAMATE_CORRECTOR", "weights/vietnamese-error-correction"))
_LOCK = threading.Lock()
_LOADED = {}


def available() -> bool:
    return (_MODEL / "model.safetensors").exists()


def _load():
    with _LOCK:
        if "m" not in _LOADED:
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            tok = AutoTokenizer.from_pretrained(_MODEL)
            dev = "cuda" if torch.cuda.is_available() and os.environ.get("DATAMATE_CORRECTOR_CPU") != "1" else "cpu"
            m = AutoModelForSeq2SeqLM.from_pretrained(
                _MODEL, torch_dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev).eval()
            _LOADED.update(m=m, tok=tok, dev=dev)
    return _LOADED["m"], _LOADED["tok"], _LOADED["dev"]


def _generate(text: str) -> str:
    import torch
    m, tok, dev = _load()
    with torch.no_grad(), _LOCK:  # deterministic: greedy decoding, one call at a time
        try:
            ids = tok(text, return_tensors="pt", truncation=True, max_length=256).to(dev)
            out = m.generate(**ids, max_new_tokens=160, num_beams=1, do_sample=False)
        except RuntimeError:  # CUDA out of memory next to vLLM (run C: 4 questions lost): the CPU does it from now on
            if dev == "cpu":
                raise
            m = _LOADED["m"] = m.to("cpu").float()
            _LOADED["dev"] = "cpu"
            out = m.generate(**tok(text, return_tensors="pt", truncation=True, max_length=256), max_new_tokens=160,
                             num_beams=1, do_sample=False)
    return tok.decode(out[0], skip_special_tokens=True)


def merge(src: str, fixed: str, keep: set[str]) -> str:
    """Take the model's words only where a short, digit-free stretch of non-shop words was changed."""
    a, b = src.split(), fixed.split()
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=[w.lower() for w in a], b=[w.lower() for w in b],
                                                      autojunk=False).get_opcodes():
        old, new = a[i1:i2], b[j1:j2]
        ok = (op == "replace" and not any(re.search(r"\d", w) for w in old + new)
              and not any(re.sub(r"\W", "", w.lower()) in keep for w in old)
              and (len(old) == len(new) and all(not is_syllable(x.lower()) for x in old)
                   or len(old) == 1 and len(new) <= 3 and not is_syllable(old[0].lower())))
        # only non-words get replaced ('mik' -> 'mình'); a real word turned into another ('la' -> 'vị') is refused,
        # and accent-only changes are useless to the router, which compares words without accents
        out += new if ok else old
    return " ".join(out)


def correct(normalized: str, keep: set[str] | None = None) -> str:
    """The normalized question with guarded corrections applied (unchanged when the model is not installed)."""
    if not available():
        return normalized
    return merge(normalized, _generate(normalized), keep or set())
