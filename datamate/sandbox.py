"""Run one candidate answer() in a separate, isolated Python process with a hard timeout."""
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path

DEFAULT_TIMEOUT = 20


@dataclass
class SandboxResult:
    ok: bool
    value: object = None
    type: str | None = None
    error: str | None = None
    seconds: float = 0.0


def run_candidate(code: str, business_pkl: Path, calendar_csv: Path, as_of: date,
                  timeout: float = DEFAULT_TIMEOUT) -> SandboxResult:
    """Fork worker on POSIX (tables loaded once per shop); a fresh subprocess elsewhere or with DATAMATE_ZYGOTE=0."""
    if hasattr(os, "fork") and os.environ.get("DATAMATE_ZYGOTE", "1") == "1":
        from datamate.zygote import run_in_worker
        return run_in_worker(code, business_pkl, calendar_csv, as_of, timeout)
    return run_candidate_subprocess(code, business_pkl, calendar_csv, as_of, timeout)


def run_candidate_subprocess(code: str, business_pkl: Path, calendar_csv: Path, as_of: date,
                             timeout: float = DEFAULT_TIMEOUT) -> SandboxResult:
    t0 = time.time()
    # -I drops PYTHONPATH, so put the package's parent on sys.path explicitly (the image keeps it in /code/src)
    boot = (f"import sys, runpy; sys.path.insert(0, {str(Path(__file__).resolve().parent.parent)!r}); "
            "runpy.run_module('datamate._runner', run_name='__main__', alter_sys=True)")
    cmd = [sys.executable, "-I", "-c", boot, str(business_pkl), str(calendar_csv), as_of.isoformat()]
    try:
        p = subprocess.run(cmd, input=code, capture_output=True, text=True, encoding="utf-8", timeout=timeout)
    except subprocess.TimeoutExpired:
        return SandboxResult(False, error=f"timeout after {timeout}s", seconds=time.time() - t0)
    dt = time.time() - t0
    lines = p.stdout.strip().splitlines()
    try:
        res = json.loads(lines[-1])
    except (IndexError, json.JSONDecodeError):
        return SandboxResult(False, error=(p.stderr or p.stdout or f"exit {p.returncode}")[-2000:], seconds=dt)
    if not res["ok"]:
        return SandboxResult(False, error=res["error"], seconds=dt)
    return SandboxResult(True, value=res["value"], type=res["type"], seconds=dt)
