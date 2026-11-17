"""Client for a local OpenAI-compatible server (llama.cpp on the laptop, vLLM in the container)."""
import re
import threading
import zlib

from openai import OpenAI

_FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)


def candidate_seed(qid: str, i: int) -> int:
    """Stable across processes, unlike hash() (randomized per process)."""
    return zlib.crc32(f"{qid}:{i}".encode())


def extract_code(reply: str) -> str | None:
    blocks = [b for b in _FENCE.findall(reply) if "def answer" in b]
    if blocks:
        return blocks[-1].strip()
    i = reply.find("def answer(")
    return reply[i:].strip() if i >= 0 else None


THINK_TOKENS = 8192  # reasoning plus the code block
TRACE = threading.local()  # per question (one worker thread each): reasoning, code run and outputs, for the logs


def trace_reset() -> None:
    TRACE.thinking, TRACE.code, TRACE.output = [], [], []


def trace(kind: str, value) -> None:
    if hasattr(TRACE, kind):
        getattr(TRACE, kind).append(value)


class LLM:
    def __init__(self, base_url: str, model: str, timeout: float = 300):
        # 8 retries with the client's exponential backoff ride out a server restart (~30 s model load)
        self.client = OpenAI(base_url=base_url, api_key="local", timeout=timeout, max_retries=8)
        self.model = model

    def complete(self, messages: list[dict], seed: int, temperature: float, max_tokens: int = 2048,
                 think: bool = False) -> str:
        r = self.client.chat.completions.create(
            model=self.model, messages=messages, seed=seed, temperature=temperature, top_p=0.95 if temperature else 1.0,
            max_tokens=THINK_TOKENS if think else max_tokens, extra_body={"chat_template_kwargs": {"enable_thinking": think}})
        msg = r.choices[0].message
        text = msg.content or ""
        reasoning = getattr(msg, "reasoning_content", None) or (text.split("</think>")[0].replace("<think>", "").strip()
                                                                 if think and "</think>" in text else None)
        if reasoning:
            trace("thinking", reasoning)  # the guide: reasoning recorded as generated, in call order
        return text.split("</think>")[-1] if think else text  # drafts inside the reasoning are not the answer
