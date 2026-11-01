"""One candidate: generate answer() code, run it in the sandbox, feed errors back (max 2 repair rounds)."""
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from datamate.answer_format import format_answer, relabel
from datamate.linking import EntityHit, link_entities
from datamate.llm import extract_code
from datamate.loader import Business
from datamate.prompt import build_messages
from datamate.qtype import guess_type
from datamate.sandbox import run_candidate
from datamate.unanswerable import unanswerable_flags

MAX_REPAIRS = 2


@dataclass
class Context:
    business: Business
    pkl: Path
    calendar: Path
    rulebook: str
    fewshots: list[dict] = field(default_factory=list)


@dataclass
class Candidate:
    code: str | None
    answer: dict | None
    repairs: int
    error: str | None
    seconds: float
    raw: object = None


def prepare(question: str, as_of: date, ctx: Context) -> tuple[list[dict], list[str], list[EntityHit]]:
    b = ctx.business
    flags = unanswerable_flags(question, as_of, b)
    hits = link_entities(question, b)
    return build_messages(question, as_of, b, ctx.rulebook, ctx.fewshots, hits, flags, guess_type(question)), flags, hits


def _feedback(error: str, b: Business) -> str:
    cols = "\n".join(f"- `{t.name}`: {[c for c in t.df.columns if c != '_source']}" for t in b.tables.values())
    hint = ("\nCode chạy quá lâu. Lọc bằng df[mask1 & mask2] (không viết df[mask1] & mask2), "
            "không dùng apply/iterrows theo dòng." if error.startswith("timeout") else "")
    return f"Code lỗi:\n```\n{error[-1500:]}\n```{hint}\nBảng và cột hợp lệ:\n{cols}\nHãy sửa và trả lại đúng MỘT khối ```python."


def attempt(question: str, as_of: date, ctx: Context, llm, seed: int, temperature: float,
            messages: list[dict] | None = None, expected_type: str | None = None) -> Candidate:
    t0 = time.time()
    msgs = list(messages or prepare(question, as_of, ctx)[0])
    expected_type = expected_type or guess_type(question)
    code, error, raw = None, None, None
    for round_ in range(MAX_REPAIRS + 1):
        reply = llm.complete(msgs, seed=seed + round_, temperature=temperature)
        code = extract_code(reply)
        if code is None:
            error = "Không thấy khối ```python chứa def answer(tables, periods, as_of)."
        else:
            r = run_candidate(code, ctx.pkl, ctx.calendar, as_of)
            raw = (r.type, r.value)
            if r.ok:
                fa = format_answer(relabel(r.type, r.value, expected_type), r.value)
                if fa is not None:
                    return Candidate(code, fa, round_, None, time.time() - t0, raw)
                error = f"Kết quả không hợp lệ với type '{r.type}': {r.value!r}"[:800]
            else:
                error = r.error
        if round_ < MAX_REPAIRS:
            msgs += [{"role": "assistant", "content": reply}, {"role": "user", "content": _feedback(error, ctx.business)}]
    return Candidate(code, None, MAX_REPAIRS, error, time.time() - t0, raw)
