"""Limit concurrent /start calls across independent OpenHands subprocesses."""
import fcntl
import os
import time
from contextlib import contextmanager
from functools import wraps
from pathlib import Path

SLOTS = Path(__file__).resolve().parents[3] / ".swe/run/start-slots"


@contextmanager
def startup_slot(directory, limit=8):
    directory.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    while True:
        for offset in range(limit):
            with (directory / str((os.getpid() + offset) % limit)).open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                yield time.monotonic() - start
                return
        time.sleep(0.2 + (os.getpid() % 100) / 1000)


def install_start_limit(runtime_cls):
    original = runtime_cls._start_runtime

    @wraps(original)
    def start(runtime):
        with startup_slot(SLOTS) as waited:
            sandbox = runtime.config.sandbox
            previous = sandbox.remote_runtime_api_timeout
            sandbox.remote_runtime_api_timeout = max(previous, 240)
            try:
                runtime.log("info", f"SWE startup slot acquired after {waited:.2f}s")
                return original(runtime)
            finally:
                sandbox.remote_runtime_api_timeout = previous

    runtime_cls._start_runtime = start
