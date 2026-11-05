import os
import time
from datetime import date

import pytest

from tests.test_sandbox import shop_pickle  # noqa: F401  (fixture)

pytestmark = pytest.mark.skipif(not hasattr(os, "fork"), reason="fork worker only on POSIX (the Docker image)")

AS_OF = date(2025, 3, 31)
SUM = "def answer(tables, periods, as_of):\n    return {'type': 'number', 'value': tables['SoBanHang']['Tiền'].sum()}\n"


def test_same_result_as_subprocess_and_fast_after_warmup(shop_pickle):
    from datamate.sandbox import run_candidate_subprocess
    from datamate.zygote import run_in_worker
    pkl, cal = shop_pickle
    assert run_candidate_subprocess(SUM, pkl, cal, AS_OF).value == run_in_worker(SUM, pkl, cal, AS_OF).value == 3500
    t = time.time()
    r = run_in_worker(SUM, pkl, cal, AS_OF)
    assert r.ok and time.time() - t < 1.0  # tables already loaded: only a fork


def test_timeout_kills_child_and_worker_survives(shop_pickle):
    from datamate.zygote import run_in_worker
    pkl, cal = shop_pickle
    r = run_in_worker("def answer(tables, periods, as_of):\n    while True: pass\n", pkl, cal, AS_OF, timeout=2)
    assert not r.ok and "timeout" in r.error and r.seconds < 6
    assert run_in_worker(SUM, pkl, cal, AS_OF).value == 3500


def test_crashing_child_is_reported(shop_pickle):
    from datamate.zygote import run_in_worker
    pkl, cal = shop_pickle
    r = run_in_worker("import os\ndef answer(tables, periods, as_of):\n    os._exit(3)\n", pkl, cal, AS_OF)
    assert not r.ok and "exit" in r.error


def test_candidates_cannot_corrupt_shared_tables(shop_pickle):
    from datamate.zygote import run_in_worker
    pkl, cal = shop_pickle
    bad = "def answer(tables, periods, as_of):\n    tables['SoBanHang']['Tiền'] = 0\n    return {'type': 'number', 'value': 0}\n"
    run_in_worker(bad, pkl, cal, AS_OF)
    assert run_in_worker(SUM, pkl, cal, AS_OF).value == 3500  # each candidate is its own copy-on-write fork
