from datetime import date

from datamate.agent import Context, attempt
from tests.test_sandbox import shop_pickle  # noqa: F401  (fixture)

BAD = "```python\ndef answer(tables, periods, as_of):\n    return {'type': 'number', 'value': tables['Sai']['Tiền'].sum()}\n```"
GOOD = "```python\ndef answer(tables, periods, as_of):\n    return {'type': 'number', 'value': tables['SoBanHang']['Tiền'].sum()}\n```"


class FakeLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def complete(self, messages, seed, temperature, max_tokens=2048):
        self.calls.append(messages)
        return self.replies.pop(0)


def ctx(shop_pickle):
    from datamate.loader import Business
    import pickle
    pkl, cal = shop_pickle
    b = pickle.loads(pkl.read_bytes())
    return Context(b, pkl, cal, rulebook="RB")


def test_repair_after_error(shop_pickle):
    llm = FakeLLM([BAD, GOOD])
    c = attempt("tổng tiền", date(2025, 3, 31), ctx(shop_pickle), llm, seed=1, temperature=0.0)
    assert c.answer == {"type": "number", "answer": 3500}
    assert c.repairs == 1
    assert "KeyError" in llm.calls[1][-1]["content"]  # traceback fed back to the model


def test_gives_up_after_two_repairs(shop_pickle):
    llm = FakeLLM([BAD, BAD, BAD])
    c = attempt("tổng tiền", date(2025, 3, 31), ctx(shop_pickle), llm, seed=1, temperature=0.0)
    assert c.answer is None and c.repairs == 2 and len(llm.calls) == 3


def test_reply_without_code(shop_pickle):
    llm = FakeLLM(["tôi không biết", "vẫn không biết", GOOD])
    c = attempt("tổng tiền", date(2025, 3, 31), ctx(shop_pickle), llm, seed=1, temperature=0.0)
    assert c.answer == {"type": "number", "answer": 3500}


def test_timeout_feedback_hints_at_slow_patterns():
    from datamate.agent import _feedback
    from datamate.loader import Business
    msg = _feedback("timeout after 20s", Business("b", "", {}, None, None))
    assert "df[mask1 & mask2]" in msg


def test_contract_shows_filter_idiom():
    from datamate.prompt import CONTRACT
    assert "df[mask1 & mask2]" in CONTRACT


def test_contract_asks_for_structured_comment_header():
    from datamate.prompt import CONTRACT
    for h in ("# PLAN:", "# RULES APPLIED:", "# PERIOD:", "# FILTERS:", "# EXPECTED TYPE:"):
        assert h in CONTRACT
    assert "không viết comment" not in CONTRACT  # comments are the model's reasoning (eval_v4)


def test_attempt_relabels_to_expected_type(shop_pickle):
    reply = "```python\ndef answer(tables, periods, as_of):\n    return {'type': 'string', 'value': '2025-03'}\n```"
    c = attempt("tháng nào bán nhiều nhất", date(2025, 3, 31), ctx(shop_pickle), FakeLLM([reply]), seed=1,
                temperature=0.0, expected_type="date")
    assert c.answer == {"type": "date", "answer": "2025-03"}


ZERO = "```python\ndef answer(tables, periods, as_of):\n    return {'type': 'number', 'value': 0}\n```"


def test_zero_result_gets_one_recheck(shop_pickle):
    llm = FakeLLM([ZERO, GOOD])
    c = attempt("tổng tiền hôm qua", date(2025, 3, 31), ctx(shop_pickle), llm, seed=1, temperature=0.0)
    assert c.answer == {"type": "number", "answer": 3500} and len(llm.calls) == 2
    assert "= 0" in llm.calls[1][-1]["content"]


def test_zero_confirmed_is_kept(shop_pickle):
    llm = FakeLLM([ZERO, ZERO])
    c = attempt("mấy đơn huỷ", date(2025, 3, 31), ctx(shop_pickle), llm, seed=1, temperature=0.0)
    assert c.answer == {"type": "number", "answer": 0} and len(llm.calls) == 2


def test_month_question_gets_year_month(shop_pickle):
    reply = "```python\ndef answer(tables, periods, as_of):\n    return {'type': 'date', 'value': '2025-10-01'}\n```"
    c = attempt("tháng nào doanh thu cao nhất", date(2025, 3, 31), ctx(shop_pickle), FakeLLM([reply]), seed=1, temperature=0.0)
    assert c.answer == {"type": "date", "answer": "2025-10"}


def test_thinking_reply_keeps_only_what_follows_the_reasoning():
    from types import SimpleNamespace

    from datamate.llm import LLM, THINK_TOKENS
    seen = {}

    def create(**kw):
        seen.update(kw)
        msg = SimpleNamespace(content="<think>```python\ndef answer(): draft\n```</think>\nfinal")
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

    llm = LLM.__new__(LLM)
    llm.model, llm.client = "qwen", SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    from datamate.llm import TRACE, trace_reset
    trace_reset()
    assert llm.complete([], seed=1, temperature=0.6, think=True).strip() == "final"
    assert TRACE.thinking == ["```python\ndef answer(): draft\n```"]  # kept verbatim for the logs
    assert seen["max_tokens"] == THINK_TOKENS and seen["extra_body"]["chat_template_kwargs"]["enable_thinking"]


class FailingLLM(FakeLLM):
    def complete(self, messages, seed, temperature, max_tokens=2048):
        if len(self.calls) == 1:
            raise RuntimeError("maximum context length is 32768 tokens")
        return super().complete(messages, seed, temperature, max_tokens)


def test_llm_error_in_a_repair_round_ends_the_candidate_not_the_question(shop_pickle):
    c = attempt("tổng tiền", date(2025, 3, 31), ctx(shop_pickle), FailingLLM([BAD, GOOD]), seed=1, temperature=0.0)
    assert c.answer is None and "LLM: RuntimeError" in c.error


class OverflowLLM(FakeLLM):
    """Refuses any dialogue with two repair rounds in it, as a full context window does."""
    def complete(self, messages, seed, temperature, max_tokens=2048):
        if sum(m["role"] == "assistant" for m in messages) >= 2:
            raise RuntimeError("maximum context length")
        return super().complete(messages, seed, temperature, max_tokens)


def test_overflowing_repair_dialogue_is_trimmed_to_the_last_round(shop_pickle):
    llm = OverflowLLM([BAD, BAD, GOOD])
    c = attempt("tổng tiền", date(2025, 3, 31), ctx(shop_pickle), llm, seed=1, temperature=0.0)
    assert c.answer == {"type": "number", "answer": 3500}
    assert sum(m["role"] == "assistant" for m in llm.calls[-1]) == 1


class APITimeoutError(Exception):
    pass


class SlowLLM(FakeLLM):
    def complete(self, messages, seed, temperature, max_tokens=2048):
        raise APITimeoutError("Request timed out.")


def test_a_timed_out_first_request_ends_the_candidate_not_the_question(shop_pickle):
    c = attempt("tổng tiền", date(2025, 3, 31), ctx(shop_pickle), SlowLLM([]), seed=1, temperature=0.0)
    assert c.answer is None and "Timeout" in c.error
