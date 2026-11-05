"""Per-shop fork workers (POSIX): load a shop's tables once, fork one child per candidate.

A worker is started with `spawn` so it inherits no vLLM/HTTP client threads; BLAS threads are pinned to 1
before numpy loads (forking a threaded BLAS can deadlock, numpy#30092). Each child gets the memory cap,
runs `_runner.execute`, writes JSON to a pipe and exits; a timeout SIGKILLs the child, not the worker.
Workers are pooled per shop and created on demand, so N threads on one shop get N workers.
"""
import json
import multiprocessing as mp
import os
import select
import signal
import threading
import time
from datetime import date
from pathlib import Path

from datamate.sandbox import DEFAULT_TIMEOUT, SandboxResult

LOAD_GRACE_S = 300  # first request also waits for the worker to unpickle the shop
_POOL: dict[tuple[str, str], list] = {}
_LOCK = threading.Lock()


def _fork_run(code: str, tables: dict, api, sales, as_of: date, timeout: float) -> dict:
    from datamate import _runner

    t0 = time.time()
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:  # child: never returns
        os.close(r)
        try:
            _runner.limit_memory()
            data = json.dumps(_runner.execute(code, tables, api, as_of, sales), ensure_ascii=False).encode()
        except BaseException as e:  # noqa: BLE001 - report anything, including MemoryError while serializing
            data = json.dumps({"ok": False, "error": repr(e)}).encode()
        with os.fdopen(w, "wb") as f:
            f.write(data)
        os._exit(0)
    os.close(w)
    buf = b""
    try:
        while True:
            left = t0 + timeout - time.time()
            if left <= 0:
                os.kill(pid, signal.SIGKILL)
                return {"ok": False, "error": f"timeout after {timeout}s"}
            if select.select([r], [], [], left)[0]:
                chunk = os.read(r, 1 << 16)
                if not chunk:
                    break
                buf += chunk
    finally:
        os.close(r)
        _, status = os.waitpid(pid, 0)
    if not buf:
        return {"ok": False, "error": f"candidate process died without a result (exit status {status})"}
    return json.loads(buf)


def _serve(conn, pkl: str, cal: str) -> None:
    from datamate import _runner

    tables, api, sales = _runner.load_shop(pkl, cal)
    while True:
        msg = conn.recv()
        if msg is None:
            return
        code, as_of, timeout = msg
        conn.send(_fork_run(code, tables, api, sales, date.fromisoformat(as_of), timeout))


class _Worker:
    def __init__(self, pkl: Path, cal: Path):
        for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ.setdefault(v, "1")  # inherited by the spawned worker before it imports numpy
        ctx = mp.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_serve, args=(child, str(pkl), str(cal)), daemon=True)
        self.proc.start()
        self.loaded = False


def run_in_worker(code: str, business_pkl: Path, calendar_csv: Path, as_of: date,
                  timeout: float = DEFAULT_TIMEOUT) -> SandboxResult:
    key = (str(business_pkl), str(calendar_csv))
    with _LOCK:
        idle = _POOL.setdefault(key, [])
        w = idle.pop() if idle else None
    if w is None or not w.proc.is_alive():
        w = _Worker(business_pkl, calendar_csv)
    t0 = time.time()
    try:
        w.conn.send((code, as_of.isoformat(), timeout))
        if not w.conn.poll(timeout + 5 + (0 if w.loaded else LOAD_GRACE_S)):
            raise TimeoutError("worker did not answer")
        res = w.conn.recv()
    except (EOFError, OSError, TimeoutError) as e:  # worker died: drop it, the next call starts a fresh one
        w.proc.kill()
        return SandboxResult(False, error=f"sandbox worker failed: {e!r}", seconds=time.time() - t0)
    w.loaded = True
    with _LOCK:
        _POOL[key].append(w)
    dt = time.time() - t0
    if not res.get("ok"):
        return SandboxResult(False, error=res.get("error"), seconds=dt)
    return SandboxResult(True, value=res["value"], type=res["type"], seconds=dt)
