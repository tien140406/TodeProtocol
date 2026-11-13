"""One candidate: generate answer() code, run it in the sandbox, feed errors back (max 2 repair rounds)."""
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from datamate.answer_format import format_answer, relabel
from datamate.linking import EntityHit, link_entities
from datamate.llm import extract_code, trace
from datamate.loader import Business
from datamate.prompt import build_messages
from datamate.qtype import asks_month, guess_type
from datamate.sandbox import run_candidate
from datamate.unanswerable import capability_flags, unanswerable_flags

MAX_REPAIRS = 2
ZERO_RECHECK = ("Kết quả = 0. Kiểm tra lại bộ lọc: khoảng ngày (dùng đúng kỳ đã tính sẵn, s, e = ...), giá trị trạng thái "
                "đúng nguyên văn, tên mặt hàng/khách khớp dữ liệu. Nếu đúng là 0 thì trả lại y như cũ. Trả đúng MỘT khối ```python.")


@dataclass
class Context:
    business: Business
    pkl: Path
    calendar: Path
    rulebook: str
    fewshots: list[dict] = field(default_factory=list)
    sales: object = None  # datamate.sales.Sales when the shop's profile validated; enables the deterministic path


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
    flags = unanswerable_flags(question, as_of, b) + capability_flags(question, ctx.sales.at(as_of) if ctx.sales is not None else None)
    hits = link_entities(question, b)
    msgs = build_messages(question, as_of, b, ctx.rulebook, ctx.fewshots, hits, flags, guess_type(question), ctx.sales)
    return msgs, flags, hits


def _feedback(error: str, b: Business) -> str:
    cols = "\n".join(f"- `{t.name}`: {[c for c in t.df.columns if c != '_source']}" for t in b.tables.values())
    hint = ("\nCode chạy quá lâu. Lọc bằng df[mask1 & mask2] (không viết df[mask1] & mask2), "
            "không dùng apply/iterrows theo dòng." if error.startswith("timeout") else "")
    return f"Code lỗi:\n```\n{error[-1500:]}\n```{hint}\nBảng và cột hợp lệ:\n{cols}\nHãy sửa và trả lại đúng MỘT khối ```python."


def attempt(question: str, as_of: date, ctx: Context, llm, seed: int, temperature: float,
            messages: list[dict] | None = None, expected_type: str | None = None, think: bool = False) -> Candidate:
    t0 = time.time()
    msgs = list(messages or prepare(question, as_of, ctx)[0])
    expected_type = expected_type or guess_type(question)
    code, error, raw = None, None, None
    zero = None  # a valid 0 kept while the model re-checks it once
    base = len(msgs)
    for round_ in range(MAX_REPAIRS + 1):
        kw = {"think": True} if think else {}
        try:
            reply = llm.complete(msgs, seed=seed + round_, temperature=temperature, **kw)
        except Exception as e:  # noqa: BLE001 - the repair dialogue outgrew the context (run C: 14 questions lost to it)
            error = f"LLM: {type(e).__name__}: {str(e)[:200]}"
            if len(msgs) == base:
                if "Timeout" in type(e).__name__:  # one slow reasoning reply (run I: 3 questions lost) ends this candidate
                    break
                raise  # the first request failed: the server or the prompt itself, not this candidate's dialogue
            if len(msgs) <= base + 2:
                break  # this candidate ends, the question goes on
            msgs = msgs[:base] + msgs[-2:]  # keep only the last failed program and its feedback, once
            try:
                reply = llm.complete(msgs, seed=seed + round_, temperature=temperature, **kw)
            except Exception:  # noqa: BLE001
                break
        code = extract_code(reply)
        if code is None:
            error = "Không thấy khối ```python chứa def answer(tables, periods, as_of)."
        else:
            r = run_candidate(code, ctx.pkl, ctx.calendar, as_of)
            raw = (r.type, r.value)
            trace("code", code)
            trace("output", {"type": r.type, "value": r.value} if r.ok else {"error": r.error})
            if r.ok:
                fa = format_answer(relabel(r.type, r.value, expected_type), r.value)
                if fa is not None and fa["type"] == "date" and len(fa["answer"]) == 10 and asks_month(question):
                    fa["answer"] = fa["answer"][:7]
                if fa is not None and fa["type"] == "number" and fa["answer"] == 0 and zero is None and round_ < MAX_REPAIRS:
                    zero = Candidate(code, fa, round_, None, 0.0, raw)  # eval_v0/v2: most zeros were empty filters
                    msgs += [{"role": "assistant", "content": reply}, {"role": "user", "content": ZERO_RECHECK}]
                    continue
                if fa is not None:
                    return Candidate(code, fa, round_, None, time.time() - t0, raw)
                error = f"Kết quả không hợp lệ với type '{r.type}': {r.value!r}"[:800]
            else:
                error = r.error
        if round_ < MAX_REPAIRS:
            msgs += [{"role": "assistant", "content": reply}, {"role": "user", "content": _feedback(error, ctx.business)}]
    if zero is not None:
        zero.seconds = time.time() - t0
        return zero
    return Candidate(code, None, MAX_REPAIRS, error, time.time() - t0, raw)
