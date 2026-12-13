"""Run a call that must not block, failing the test instead of hanging it."""

from __future__ import annotations

import threading

import pytest


def bounded(call, seconds: float = 30.0):
    """`call()`'s result or exception; a test failure if it is still running
    after `seconds`. The stuck daemon thread is abandoned.
    """
    outcome = {}

    def run():
        try:
            outcome["value"] = call()
        except BaseException as exc:
            outcome["error"] = exc

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(seconds)
    if thread.is_alive():
        pytest.fail(f"still blocked after {seconds} seconds")
    if "error" in outcome:
        raise outcome["error"]
    return outcome["value"]
