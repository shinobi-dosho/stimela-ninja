"""Tests for interrupt teardown (`shinobi.backends._stream`).

The hermetic half drives the signal ladder against plain processes. The
live half is at the bottom, one test per container runtime, and is the only
half that can prove the thing that matters: a container is not always a
descendant of the process that launched it, so "we killed our child" and
"the work stopped" are different claims. Under docker and podman the first
is true while the second is false -- a mock cannot show that, because a mock
is written from the same belief that produced the bug.
"""

from __future__ import annotations

import io
import os
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from click.testing import CliRunner

from shinobi.backends import _stream
from shinobi.backends._stream import run_streaming, terminate_all
from shinobi.backends.container import container_stopper
from shinobi.cli import main

# A payload that ignores the polite signals, standing in for a tool sitting in
# a long C-level call (casacore does exactly this for the duration of an
# mstransform, and Python never gets round to running its handler).
STUBBORN = "import signal, time\nsignal.signal(signal.SIGINT, signal.SIG_IGN)\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\nprint('up', flush=True)\ntime.sleep(600)\n"


@pytest.fixture(autouse=True)
def _fast_ladder(monkeypatch):
    """Shorten the grace periods; the ladder's *order* is what is under test,
    not how patient it is. Also resets the process-wide interrupt state, which
    is module-level and would otherwise leak between tests."""
    monkeypatch.setattr(_stream, "TERM_GRACE_SECONDS", 0.5)
    monkeypatch.setattr(_stream, "KILL_GRACE_SECONDS", 2.0)
    _stream._IMPATIENT.clear()
    _stream._TERMINATE_CALLS = 0
    _stream.forget_unconfirmed()
    yield
    _stream._IMPATIENT.clear()
    _stream._TERMINATE_CALLS = 0
    _stream.forget_unconfirmed()


def _alive(pid: int) -> bool:
    """Is `pid` still running?

    An exited process that has not been reaped yet answers signal 0 too. Teardown
    counts it as stopped (see `_stream._only_zombies`), and an orphan is only
    reaped when init gets round to it, so asking signal 0 alone would fail an
    assertion intermittently on a process that is dead.
    """
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    try:
        with open(f"/proc/{pid}/stat", "rb") as fh:
            parsed = _stream._parse_stat(fh.read())
    except (FileNotFoundError, ProcessLookupError):
        # Gone since signal 0 -- unless there is no `/proc` to look in at all
        # (not Linux), in which case signal 0's "alive" is all there is.
        return not os.path.isdir("/proc/self")
    except OSError:
        return True
    return parsed is None or parsed[0] not in ("Z", "X")


# ---- the child gets its own session -----------------------------------------


def test_child_runs_in_its_own_session():
    """Without this, the terminal's Ctrl-C goes to the tool and to ninja at
    the same time, and ninja starts unwinding (and deleting) while the tool
    is still running.

    The assertion has to come back *through* `run_streaming` -- an earlier
    version of this test compared `os.getpgrp()` with itself and then spawned
    its own `Popen(start_new_session=True)`, so it passed against a
    `run_streaming` that did no such thing.
    """
    run = run_streaming([sys.executable, "-c", "import os; print(os.getpgrp())"], label="t", stream=False)
    assert run.returncode == 0
    child_pgid = int(run.stdout.strip())
    assert child_pgid != os.getpgrp(), "the child shares ninja's process group"
    assert child_pgid != os.getsid(0), "the child shares ninja's session"


# ---- the signal ladder ------------------------------------------------------


def test_teardown_kills_a_child_that_ignores_sigterm():
    proc = subprocess.Popen([sys.executable, "-c", STUBBORN], stdout=subprocess.PIPE, text=True, start_new_session=True)
    assert proc.stdout.readline().strip() == "up"
    child = _stream._Child(proc=proc, label="stubborn", runtime_stop=None)

    _stream._teardown(child)

    assert proc.poll() is not None, "teardown returned with the child still alive"
    assert not _alive(proc.pid)


def test_teardown_reaches_a_grandchild_the_direct_child_left_behind():
    """The apptainer shape: what must die is not the process we launched but
    what it started. Signalling the process group is what covers that."""
    spawner = "import subprocess, sys, time\np = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'])\nprint(p.pid, flush=True)\ntime.sleep(600)\n"
    proc = subprocess.Popen([sys.executable, "-c", spawner], stdout=subprocess.PIPE, text=True, start_new_session=True)
    grandchild = int(proc.stdout.readline().strip())
    assert _alive(grandchild)

    _stream._teardown(_stream._Child(proc=proc, label="spawner", runtime_stop=None))

    for _ in range(50):
        if not _alive(grandchild):
            break
        time.sleep(0.1)
    assert not _alive(grandchild), "the grandchild outlived teardown"


def test_teardown_calls_the_runtime_stop_first():
    """docker/podman order: `rm -f` is not a fallback for when signals fail,
    it is the only thing that reaches the container at all."""
    calls: list[str] = []
    proc = subprocess.Popen([sys.executable, "-c", STUBBORN], stdout=subprocess.PIPE, text=True, start_new_session=True)
    assert proc.stdout.readline().strip() == "up"
    rs = _stream.RuntimeStop(stop=lambda: calls.append("stop"), running=lambda: False)

    assert _stream._teardown(_stream._Child(proc=proc, label="c", runtime_stop=rs)) is True
    assert calls[0] == "stop"
    assert proc.poll() is not None


def test_teardown_retries_the_runtime_stop_while_the_container_lives():
    """`docker rm -f` on a container the daemon has not created yet exits 0.
    A teardown that asked once and trusted that exit code reported success
    over a container that then started -- so the ask is repeated until
    `running()` says otherwise."""
    proc = subprocess.Popen([sys.executable, "-c", "print('up', flush=True)"], stdout=subprocess.PIPE, text=True, start_new_session=True)
    proc.stdout.readline()
    proc.wait()
    asks = []
    # "running" until the second ask -- the create-then-stop race, compressed.
    rs = _stream.RuntimeStop(stop=lambda: asks.append(1), running=lambda: len(asks) < 2)

    assert _stream._teardown(_stream._Child(proc=proc, label="c", runtime_stop=rs)) is True
    assert len(asks) >= 2, "teardown asked once and took the answer on faith"


def test_teardown_reports_failure_when_the_container_will_not_die():
    """The signal ladder can succeed against the client while the container
    survives. Teardown must return False so nothing downstream tidies up
    around it."""
    proc = subprocess.Popen([sys.executable, "-c", "print('up', flush=True)"], stdout=subprocess.PIPE, text=True, start_new_session=True)
    proc.stdout.readline()
    proc.wait()
    rs = _stream.RuntimeStop(stop=lambda: None, running=lambda: True)  # never stops

    assert _stream._teardown(_stream._Child(proc=proc, label="c", runtime_stop=rs)) is False


def test_a_failing_runtime_stop_is_reported_not_swallowed():
    """For docker/podman `stop()` is the entire mechanism; if it fails and the
    container is still there, teardown has not succeeded."""
    proc = subprocess.Popen([sys.executable, "-c", "print('up', flush=True)"], stdout=subprocess.PIPE, text=True, start_new_session=True)
    proc.stdout.readline()
    proc.wait()

    def _stop() -> None:
        raise RuntimeError("daemon is wedged")

    rs = _stream.RuntimeStop(stop=_stop, running=lambda: True)
    assert _stream._teardown(_stream._Child(proc=proc, label="c", runtime_stop=rs)) is False  # and does not raise


def test_teardown_never_signals_our_own_process_group():
    """The fallback path (no new session) must not killpg *us* -- that would
    take ninja and the user's shell job down with the step."""
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])  # same group as us
    try:
        _stream._teardown(_stream._Child(proc=proc, label="same-group", runtime_stop=None))
        assert proc.poll() is not None  # the child alone died
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


# ---- what the child leaves behind in its group ------------------------------


def _kill(pid: int | None) -> None:
    if pid is not None and _alive(pid):
        os.kill(pid, signal.SIGKILL)


# A child that obeys SIGTERM, having started something that does not. The
# member reports its pid only once its trap is set, so a test that gates on it
# cannot signal the group while the member would still die of SIGTERM.
LEAVES_ONE_BEHIND = "sh -c 'trap \"\" TERM; echo $$; exec sleep 600 >/dev/null 2>&1' &\nwait\n"


def _leaves_one_behind() -> tuple[subprocess.Popen, int]:
    proc = subprocess.Popen(["/bin/sh", "-c", LEAVES_ONE_BEHIND], stdout=subprocess.PIPE, text=True, start_new_session=True)
    return proc, int(proc.stdout.readline())


def test_teardown_kills_what_outlives_a_child_that_obeyed_sigterm(monkeypatch):
    """Reaping the child used to lose its group, so what it left behind was
    never sent SIGKILL -- and teardown reported success."""
    monkeypatch.setattr(_stream, "TERM_GRACE_SECONDS", 0.2)
    proc, member = _leaves_one_behind()
    try:
        assert _stream._teardown(_stream._Child(proc=proc, label="t", runtime_stop=None)) is True
        assert proc.poll() == -signal.SIGTERM, "the child itself was meant to stop on SIGTERM"
        assert not _alive(member), "what the child started outlived teardown"
    finally:
        _kill(member)


@pytest.mark.parametrize("in_a_container", [False, True], ids=["native", "container"])
def test_teardown_fails_and_names_the_group_while_it_is_still_running(monkeypatch, caplog, in_a_container):
    monkeypatch.setattr(_stream, "TERM_GRACE_SECONDS", 0.3)
    monkeypatch.setattr(_stream, "KILL_GRACE_SECONDS", 0.3)
    real = os.killpg
    monkeypatch.setattr(_stream.os, "killpg", lambda pgid, sig: None if sig == signal.SIGKILL else real(pgid, sig))
    stop = _stream.RuntimeStop(stop=lambda: None, running=lambda: False) if in_a_container else None
    proc, member = _leaves_one_behind()
    try:
        assert _stream._teardown(_stream._Child(proc=proc, label="left", runtime_stop=stop)) is False
        assert proc.poll() is not None and _alive(member)
        assert _stream.still_running() == ["left"]
        # The pid we launched is gone; the group is what to look for.
        assert f"process group {proc.pid}" in caplog.text and f"pgrep -g {proc.pid}" in caplog.text
        # And the runtime too, only where there is one.
        runtime_too = " and your container runtime" if in_a_container else ""
        assert f"Check `pgrep -g {proc.pid}`{runtime_too} before re-running." in caplog.text
    finally:
        _kill(member)


@pytest.mark.parametrize("in_a_container", [False, True], ids=["native", "container"])
def test_teardown_fails_and_names_the_pid_while_it_is_still_running(monkeypatch, caplog, in_a_container):
    """The pid we launched is unreaped, so it still names what to look for."""
    monkeypatch.setattr(_stream, "TERM_GRACE_SECONDS", 0.2)
    monkeypatch.setattr(_stream, "KILL_GRACE_SECONDS", 0.2)
    real = os.killpg
    monkeypatch.setattr(_stream.os, "killpg", lambda pgid, sig: None if sig == signal.SIGKILL else real(pgid, sig))
    stop = _stream.RuntimeStop(stop=lambda: None, running=lambda: True) if in_a_container else None
    # Reports only once its trap is set, so SIGTERM cannot beat it.
    proc = subprocess.Popen(["/bin/sh", "-c", "trap '' TERM; echo ready; exec sleep 600 >/dev/null 2>&1"], stdout=subprocess.PIPE, text=True, start_new_session=True)
    try:
        assert proc.stdout.readline() == "ready\n"
        child = _stream._Child(proc=proc, label="left", runtime_stop=stop)
        assert _stream._teardown(child) is False
        assert proc.poll() is None
        runtime_too = " and your container runtime" if in_a_container else ""
        assert _stream._left_running(child) == (f"pid {proc.pid}", f"`ps -p {proc.pid}`{runtime_too}")
        assert f"left (pid {proc.pid}) did NOT stop" in caplog.text
        assert f"Check `ps -p {proc.pid}`{runtime_too} before re-running." in caplog.text
    finally:
        if proc.poll() is None:
            os.kill(proc.pid, signal.SIGKILL)
        proc.wait(timeout=30)
        proc.stdout.close()


def test_a_group_seen_empty_is_never_signalled_again(monkeypatch):
    """Its id may be someone else's once the group is empty."""
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"], start_new_session=True)
    try:
        child = _stream._Child(proc=proc, label="t", runtime_stop=None)
        assert child.pgid == proc.pid
        assert _stream._teardown(child) is True
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    sent = []
    monkeypatch.setattr(_stream.os, "killpg", lambda pgid, sig: sent.append((pgid, sig)))
    _stream._signal_group(child, signal.SIGKILL)
    assert _stream._teardown(child) is True
    assert sent == [], "a group id that may now be someone else's was signalled"


def test_a_group_is_looked_at_again_before_it_is_signalled(monkeypatch):
    """Nothing pins the id once the child is reaped, and a runtime's `rm -f`
    can run for seconds between the last look and the signal."""
    proc = subprocess.Popen([sys.executable, "-c", ""], start_new_session=True)
    child = _stream._Child(proc=proc, label="t", runtime_stop=None)
    proc.wait()
    assert child.pgid == proc.pid and not child.group_gone
    calls = []
    real = os.killpg
    monkeypatch.setattr(_stream.os, "killpg", lambda pgid, sig: (calls.append(sig), real(pgid, sig) if sig == 0 else None))
    _stream._signal_group(child, signal.SIGTERM)
    assert calls == [0], "an empty group's id was signalled"
    assert child.group_gone


def test_a_group_that_empties_while_proc_is_scanned_is_gone(monkeypatch, tmp_path):
    """The scan finds no members in a group that has just emptied, which on
    its own cannot be told from one it cannot vouch for."""
    proc = subprocess.Popen([sys.executable, "-c", ""], start_new_session=True)
    child = _stream._Child(proc=proc, label="t", runtime_stop=None)
    proc.wait()
    probes = []

    def _empties_after_the_first_probe(pgid, sig):
        probes.append(sig)
        if len(probes) > 1:
            raise ProcessLookupError

    monkeypatch.setattr(_stream, "_PROC", str(tmp_path))  # no reuse to see
    monkeypatch.setattr(_stream.os, "killpg", _empties_after_the_first_probe)
    monkeypatch.setattr(_stream, "_only_zombies", lambda pgid: False)
    assert _stream._group_alive(child) is False
    assert child.group_gone and probes == [0, 0]


def _ours_no_longer(pgid, sig):
    raise PermissionError


def test_a_group_no_longer_ours_to_signal_is_alive(monkeypatch):
    """Not established to have stopped, so not reported as stopped."""
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"], start_new_session=True)
    try:
        child = _stream._Child(proc=proc, label="t", runtime_stop=None)
        monkeypatch.setattr(_stream.os, "killpg", _ours_no_longer)
        assert _stream._group_alive(child) is True
        assert not child.group_gone
    finally:
        proc.kill()
        proc.wait()


def test_a_group_no_longer_ours_to_signal_falls_back_to_the_child(monkeypatch):
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"], start_new_session=True)
    try:
        child = _stream._Child(proc=proc, label="t", runtime_stop=None)
        sent = []
        monkeypatch.setattr(_stream.os, "killpg", _ours_no_longer)
        monkeypatch.setattr(proc, "send_signal", sent.append)
        _stream._signal_group(child, signal.SIGTERM)
        assert sent == [signal.SIGTERM]
    finally:
        os.kill(proc.pid, signal.SIGKILL)  # not `proc.kill()`, which is patched
        proc.wait()


def test_a_child_that_shares_our_group_or_is_already_reaped_has_no_group_to_signal():
    same = subprocess.Popen([sys.executable, "-c", ""])
    try:
        assert _stream._Child(proc=same, label="t", runtime_stop=None).pgid is None
    finally:
        same.wait()
    reaped = subprocess.Popen([sys.executable, "-c", ""], start_new_session=True)
    reaped.wait()
    assert _stream._Child(proc=reaped, label="t", runtime_stop=None).pgid is None


def test_a_stat_line_is_read_from_the_last_parenthesis():
    # A process may name itself anything, including `a) (b`.
    rest = "1 77 77 0 -1 4194560 0 0 0 0 0 0 0 0 20 0 3 0 100"
    assert _stream._parse_stat(f"42 (a) (b) Z {rest}".encode()) == ("Z", 77, 3)
    assert _stream._parse_stat(f"42 (sleep) S {rest}".encode()) == ("S", 77, 3)
    assert _stream._parse_stat(b"42 (sleep) S 1 77") is None
    assert _stream._parse_stat(b"") is None


def _fake_proc(monkeypatch, root, *, options: str = "rw,nosuid,nodev,noexec,relatime") -> None:
    """Point `_stream` at `root` as its `/proc`, mounted with `options`."""
    (root / "self").mkdir(exist_ok=True)
    (root / "self" / "mountinfo").write_text(f"1 0 0:1 / / rw - ext4 /dev/root rw\n22 1 0:21 / {root} rw,nosuid shared:12 - proc proc {options}\n")
    monkeypatch.setattr(_stream, "_PROC", str(root))


def _stat(root, pid: str, state: str, pgrp: int, threads: int = 1) -> None:
    (root / pid).mkdir()
    (root / pid / "stat").write_text(f"{pid} (t) {state} 1 {pgrp} {pgrp} 0 -1 0 0 0 0 0 0 0 0 0 20 0 {threads} 0 0")


@pytest.mark.parametrize(
    "members, only_zombies",
    [
        ({"10": ("Z", 1), "11": ("X", 1)}, True),
        # Its main thread has exited and shows Z; another thread still runs.
        ({"10": ("Z", 1), "11": ("Z", 2)}, False),
        ({"10": ("Z", 1), "11": ("S", 1)}, False),
        ({}, False),
    ],
    ids=["all-dead", "threads-left", "one-running", "none-seen"],
)
def test_only_a_group_of_single_threaded_zombies_counts_as_gone(monkeypatch, tmp_path, members, only_zombies):
    for pid, (state, threads) in members.items():
        _stat(tmp_path, pid, state, 77, threads)
    _stat(tmp_path, "12", "S", 99)  # not in the group
    _fake_proc(monkeypatch, tmp_path)
    assert _stream._only_zombies(77) is only_zombies
    monkeypatch.setattr(_stream, "_PROC", str(tmp_path / "missing"))
    assert _stream._only_zombies(77) is False


@pytest.mark.parametrize(
    "appearing, alive",
    [
        # A trap starts a cleanup, then the member that ran it exits.
        ([[("11", "S")]], True),
        # The cleanup itself starts another and exits before it is read.
        ([[("11", "Z")], [("12", "S")]], True),
        # Only processes elsewhere on the machine appear: no reason to doubt.
        ([[("13", "S", 99)], [("14", "S", 99)]], False),
    ],
    ids=["started-after-the-listing", "started-by-one-first-seen-late", "unrelated-processes-only"],
)
def test_a_member_started_after_proc_was_listed_is_found(monkeypatch, tmp_path, appearing, alive):
    """A member read as a zombie may have started another before it exited,
    one the listing it came from never saw."""
    proc = subprocess.Popen([sys.executable, "-c", ""], start_new_session=True)
    child = _stream._Child(proc=proc, label="t", runtime_stop=None)
    proc.wait()
    _stat(tmp_path, "10", "Z", child.pgid)
    _fake_proc(monkeypatch, tmp_path)
    monkeypatch.setattr(_stream.os, "killpg", lambda pgid, sig: None)  # the group answers
    real = os.listdir
    pending = list(appearing)

    def _grows_after_each_listing(path):
        names = real(path)
        if path == str(tmp_path) and pending:
            for entry in pending.pop(0):
                pid, state, *pgrp = entry
                _stat(tmp_path, pid, state, pgrp[0] if pgrp else child.pgid)
        return names

    monkeypatch.setattr(_stream.os, "listdir", _grows_after_each_listing)
    assert _stream._group_alive(child) is alive
    assert child.group_gone is not alive


def test_a_stat_line_that_cannot_be_read_vouches_for_nothing(monkeypatch, tmp_path):
    _stat(tmp_path, "10", "Z", 77)
    (tmp_path / "11").mkdir()
    (tmp_path / "11" / "stat").write_text("garbage")  # could be a live member
    _fake_proc(monkeypatch, tmp_path)
    assert _stream._only_zombies(77) is False


@pytest.mark.parametrize(
    "options, vouches",
    [("rw,hidepid=0", True), ("rw,hidepid=off", True), ("rw,hidepid=2", False), ("rw,hidepid=invisible", False), ("rw,hidepid=ptraceable", False)],
)
def test_a_proc_that_hides_processes_vouches_for_nothing(monkeypatch, tmp_path, options, vouches):
    """A member running as another user would not be listed, while our
    zombies keep the group answering."""
    _stat(tmp_path, "10", "Z", 77)
    _fake_proc(monkeypatch, tmp_path, options=options)
    assert _stream._only_zombies(77) is vouches


def test_without_mount_info_proc_vouches_for_nothing(monkeypatch, tmp_path):
    _stat(tmp_path, "10", "Z", 77)
    _fake_proc(monkeypatch, tmp_path)
    (tmp_path / "self" / "mountinfo").write_text("1 0 0:1 / / rw - ext4 /dev/root rw\n")  # nothing at _PROC
    assert _stream._only_zombies(77) is False
    (tmp_path / "self" / "mountinfo").unlink()
    assert _stream._only_zombies(77) is False


def test_a_reaped_leaders_number_in_use_again_means_the_group_is_gone(monkeypatch):
    """The kernel does not reuse a number while it is a group's id, so once
    our leader is reaped, a process with its number is not ours -- however
    willingly it answers `killpg`."""
    reaped = subprocess.Popen([sys.executable, "-c", ""], start_new_session=True)
    child = _stream._Child(proc=reaped, label="t", runtime_stop=None)
    reaped.wait()
    stranger = subprocess.Popen(["sleep", "600"], start_new_session=True)
    try:
        # What a reuse looks like: the number our leader and group had now
        # leads an unrelated group.
        reaped.pid = child.pgid = stranger.pid
        sent = []
        real = os.killpg
        monkeypatch.setattr(_stream.os, "killpg", lambda pgid, sig: (sent.append(sig), real(pgid, sig)))
        _stream._signal_group(child, signal.SIGTERM)
        assert sent == [], "an unrelated group was probed or signalled"
        assert child.group_gone
        assert stranger.poll() is None
    finally:
        stranger.kill()
        stranger.wait()


class _Clock:
    """Stands in for `_stream`'s `time`: each sleep advances it exactly, so a
    wait goes the way it is meant to however loaded the machine is."""

    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock(monkeypatch) -> _Clock:
    fake = _Clock()
    monkeypatch.setattr(_stream, "time", fake)
    return fake


def _a_group_zombies_hold_up(monkeypatch, tmp_path) -> tuple[_stream._Child, list[int]]:
    """A reaped child whose group keeps answering, and a count of the
    `/proc` scans asked about it -- each of which finds a member running."""
    proc = subprocess.Popen([sys.executable, "-c", ""], start_new_session=True)
    child = _stream._Child(proc=proc, label="t", runtime_stop=None)
    proc.wait()
    scans = []
    monkeypatch.setattr(_stream, "_PROC", str(tmp_path))  # no reuse to see
    monkeypatch.setattr(_stream.os, "killpg", lambda pgid, sig: None)
    monkeypatch.setattr(_stream, "_only_zombies", lambda pgid: (scans.append(pgid), False)[1])
    return child, scans


def test_a_wait_scans_proc_at_most_every_zombie_scan_interval(monkeypatch, tmp_path, clock):
    monkeypatch.setattr(_stream, "ZOMBIE_SCAN_SECONDS", 0.5)
    child, scans = _a_group_zombies_hold_up(monkeypatch, tmp_path)
    assert _stream._wait_stopped(child, 1.0) is False
    # One at the start, one an interval in, and the last look: not one per
    # 50 ms poll (21 of them).
    assert len(scans) == 3, scans


def _waited(child: _stream._Child, seconds: float, *, full: bool = False) -> bool:
    """`_wait_stopped`, with an escaping interrupt made a test failure rather
    than the end of the whole session."""
    try:
        return _stream._wait_stopped(child, seconds, full=full)
    except KeyboardInterrupt:
        pytest.fail("an interrupt escaped the wait")


def test_an_interrupt_inside_a_look_cuts_the_wait_short_without_escaping(monkeypatch, tmp_path, clock):
    """A second Ctrl-C used to escape from a look and abandon every child
    `terminate_all` had not reached yet."""
    child, _ = _a_group_zombies_hold_up(monkeypatch, tmp_path)
    looks = []

    def _interrupted_first(child, *, throttle=False):
        looks.append(throttle)
        if len(looks) == 1:
            raise KeyboardInterrupt
        return False

    monkeypatch.setattr(_stream, "_stopped", _interrupted_first)
    assert _waited(child, 30.0) is False
    assert clock.now < 30, "the interrupt did not cut the wait short"
    assert _stream._IMPATIENT.is_set()
    assert looks == [True, False], "it did not go straight to an unthrottled last look"


def test_an_interrupt_does_not_cut_short_the_wait_that_confirms_a_kill(monkeypatch, tmp_path, clock):
    """There is nothing left to escalate to, and a killed process takes a
    moment to be gone: ending the wait early only reports it as unstoppable."""
    child, _ = _a_group_zombies_hold_up(monkeypatch, tmp_path)
    looks = []

    def _gone_a_second_after_an_interrupt(child, *, throttle=False):
        looks.append(clock.now)
        if len(looks) == 1:
            raise KeyboardInterrupt
        return clock.now >= 1.0

    monkeypatch.setattr(_stream, "_stopped", _gone_a_second_after_an_interrupt)
    assert _waited(child, 5.0, full=True) is True
    assert _stream._IMPATIENT.is_set(), "the interrupt was not recorded"


def test_an_interrupt_while_the_wait_reads_the_clock_does_not_escape(monkeypatch, tmp_path, clock):
    child, _ = _a_group_zombies_hold_up(monkeypatch, tmp_path)
    reads = []
    tick = clock.monotonic

    def _interrupted_second_read():
        reads.append(True)
        if len(reads) == 2:  # the first look's "is this the last?"
            raise KeyboardInterrupt
        return tick()

    monkeypatch.setattr(clock, "monotonic", _interrupted_second_read)
    monkeypatch.setattr(_stream, "_stopped", lambda child, *, throttle=False: False)
    assert _waited(child, 30.0) is False
    assert _stream._IMPATIENT.is_set()


def test_an_interrupted_last_look_is_taken_again(monkeypatch, tmp_path):
    """Rather than read as "not stopped", which would fail a teardown that
    worked."""
    child, _ = _a_group_zombies_hold_up(monkeypatch, tmp_path)
    looks = []

    def _interrupted_first(child, *, throttle=False):
        looks.append(throttle)
        if len(looks) == 1:
            raise KeyboardInterrupt
        return True

    monkeypatch.setattr(_stream, "_stopped", _interrupted_first)
    assert _waited(child, 0.0) is True
    assert looks == [False, False]


# PID 1 of a container without an init adopts orphans and never reaps them.
NO_REAPER = """
import ctypes, subprocess
from shinobi.backends import _stream
assert ctypes.CDLL(None).prctl(36, 1, 0, 0, 0) == 0  # PR_SET_CHILD_SUBREAPER
_stream.TERM_GRACE_SECONDS = _stream.KILL_GRACE_SECONDS = 1.0
proc = subprocess.Popen(["/bin/sh", "-c", "sleep 600 >/dev/null 2>&1 & echo $!; wait"], stdout=subprocess.PIPE, text=True, start_new_session=True)
member = proc.stdout.readline().strip()
stopped = _stream._teardown(_stream._Child(proc=proc, label="t", runtime_stop=None))
print(stopped, open(f"/proc/{member}/stat").read().rsplit(")", 1)[1].split()[0])
"""


@pytest.mark.skipif(
    not sys.platform.startswith("linux") or not _stream._proc_shows_everyone(),
    reason="needs PR_SET_CHILD_SUBREAPER and a /proc without hidepid, where zombies are counted as running by design",
)
def test_zombies_nobody_reaps_do_not_count_as_running():
    done = subprocess.run([sys.executable, "-c", NO_REAPER], capture_output=True, text=True, timeout=60)
    assert done.stdout.split() == ["True", "Z"], done.stdout + done.stderr


# ---- run_streaming's own guarantee ------------------------------------------


def test_run_streaming_tears_down_on_interrupt(monkeypatch):
    """A KeyboardInterrupt out of the wait must not propagate past a live
    child: `steps.pyfunc` deletes the runner's I/O directory as this unwinds,
    and that directory is open inside the container."""
    launched: list[int] = []
    real_popen = subprocess.Popen

    def _spy(*args, **kwargs):
        proc = real_popen(*args, **kwargs)
        launched.append(proc.pid)
        return proc

    def _interrupt(self, *a, **k):
        raise KeyboardInterrupt

    # The wait being interrupted is the join on the reader threads -- for
    # `stream=False` as much as `stream=True`, since capping what is held in
    # memory took the non-streaming path off `communicate()` too.
    monkeypatch.setattr(threading.Thread, "join", _interrupt)
    monkeypatch.setattr(subprocess, "Popen", _spy)

    with pytest.raises(KeyboardInterrupt):
        run_streaming([sys.executable, "-c", STUBBORN], label="t", stream=False)

    assert launched, "nothing was launched"
    assert not _alive(launched[0]), "run_streaming propagated the interrupt with its child still alive"


def test_run_streaming_raises_teardown_incomplete_when_it_cannot_stop_the_child(monkeypatch):
    """The signal that must reach `steps.pyfunc`: do not delete the workspace,
    something is still using it."""

    def _interrupt(self, *a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(threading.Thread, "join", _interrupt)
    monkeypatch.setattr(_stream, "_teardown", lambda child: False)

    with pytest.raises(_stream.TeardownIncomplete) as caught:
        run_streaming([sys.executable, "-c", "import time; time.sleep(5)"], label="t", stream=False)
    assert isinstance(caught.value.__cause__, KeyboardInterrupt), "the original interrupt was lost"


def test_a_further_interrupt_does_not_abandon_the_child_being_torn_down(monkeypatch):
    """Only the sleeps inside `_teardown` absorb an interrupt. One landing
    elsewhere in it -- asking docker whether the container is gone, say --
    used to escape with the child still up."""
    attempts = []
    real_teardown = _stream._teardown

    def _interrupted_twice(child):
        attempts.append(child.proc.pid)
        if len(attempts) < 3:
            raise KeyboardInterrupt
        return real_teardown(child)

    def _interrupt(self, *a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(threading.Thread, "join", _interrupt)
    monkeypatch.setattr(_stream, "_teardown", _interrupted_twice)
    try:
        with pytest.raises(KeyboardInterrupt):
            run_streaming([sys.executable, "-c", STUBBORN], label="t", stream=False)
        assert len(attempts) == 3
        assert not _alive(attempts[0])
    finally:
        if attempts and _alive(attempts[0]):
            os.kill(attempts[0], signal.SIGKILL)


def test_second_interrupt_makes_teardown_impatient():
    """A user leaning on Ctrl-C is asking for escalation. The flag has to be
    set when teardown is *asked for*, not when it finishes -- set at the end
    (as this first was) it could only ever be read by a teardown that no
    longer needed it. What it skips is below."""
    assert not _stream._IMPATIENT.is_set()
    terminate_all(reason="first")
    assert not _stream._IMPATIENT.is_set(), "one interrupt should still get the full ladder"
    terminate_all(reason="second")
    assert _stream._IMPATIENT.is_set()


def test_impatience_skips_the_sigterm_grace_and_never_the_sigkill_one(monkeypatch):
    waits = []
    monkeypatch.setattr(_stream, "_wait_stopped", lambda child, seconds, full=False: (waits.append((seconds, full)), False)[1])
    _stream._IMPATIENT.set()
    assert _stream._teardown(_container_outliving_its_client(lambda: True)) is False
    assert waits == [(0.5, False), (0.0, False), (_stream.KILL_GRACE_SECONDS, True)]


@pytest.mark.parametrize("shape", ["the-child", "what-it-left"])
def test_a_second_interrupt_still_finds_a_killed_step_stopped(shape):
    """With one look straight after SIGKILL, before the kernel had finished
    with the process, a step gone a moment later was reported as one that
    could not be stopped -- exit 1, workspace kept -- every time."""
    if shape == "the-child":
        proc = subprocess.Popen([sys.executable, "-c", STUBBORN], stdout=subprocess.PIPE, text=True, start_new_session=True)
        assert proc.stdout.readline().strip() == "up"
        pid = proc.pid
    else:
        proc, pid = _leaves_one_behind()
    _stream._IMPATIENT.set()
    try:
        assert _stream._teardown(_stream._Child(proc=proc, label="t", runtime_stop=None)) is True
        assert not _alive(pid)
    finally:
        _kill(pid)
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def test_terminate_all_waits_out_one_sigterm_grace_not_one_per_child(monkeypatch):
    """Each child's grace runs from the sweep that sent every child SIGTERM,
    so a recipe with several steps that ignore it stops in about one grace,
    not one each."""
    monkeypatch.setattr(_stream, "TERM_GRACE_SECONDS", 1.5)
    steps = [_leaves_one_behind() for _ in range(3)]
    try:
        for proc, _ in steps:
            monkeypatch.setitem(_stream._LIVE, proc.pid, _stream._Child(proc=proc, label="t", runtime_stop=None))
        started = time.monotonic()
        assert terminate_all(reason="test") == 3
        # One grace is 1.5 s; one each would be 4.5 s and more.
        assert time.monotonic() - started < 3.0
        assert not any(_alive(member) for _, member in steps)
        sent = [child.term_sent_at for child in _stream._LIVE.values()]
        terminate_all(reason="again")
        assert [child.term_sent_at for child in _stream._LIVE.values()] == sent, "a repeat sweep restarted the grace"
    finally:
        for _, member in steps:
            _kill(member)


def test_a_further_interrupt_during_teardown_makes_it_impatient(monkeypatch):
    """One landing outside the waits that absorb it -- here, while the
    runtime is asked to stop -- restarts teardown, and must not restart it
    patiently: a second interrupt skips the rest of the SIGTERM grace."""
    monkeypatch.setattr(_stream, "TERM_GRACE_SECONDS", 10.0)
    asked = []

    def _stop():
        asked.append(True)
        if len(asked) == 1:
            raise KeyboardInterrupt

    def _interrupt(self, *a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(threading.Thread, "join", _interrupt)
    stop = _stream.RuntimeStop(stop=_stop, running=lambda: False)
    started = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        run_streaming([sys.executable, "-c", STUBBORN], label="t", stream=False, stop=stop)
    assert _stream._IMPATIENT.is_set()
    assert time.monotonic() - started < 8, "the restarted teardown waited out the SIGTERM grace"


def test_a_fresh_burst_of_work_restores_the_grace_period():
    """Otherwise, in a notebook or any long-lived process, one interrupted run
    permanently strips the SIGTERM grace from every run after it."""
    terminate_all(reason="first")
    terminate_all(reason="second")
    assert _stream._IMPATIENT.is_set()

    run_streaming([sys.executable, "-c", "print('hi')"], label="t", stream=False)
    assert not _stream._IMPATIENT.is_set()


def test_registry_is_emptied_on_the_normal_path():
    run_streaming([sys.executable, "-c", "print('hi')"], label="t", stream=False)
    assert not _stream._LIVE


def test_a_run_drops_only_its_own_registration(monkeypatch):
    """Once its child is reaped, the pid may already be another worker's new
    child -- whose entry `terminate_all` needs."""
    other = object()  # stands in for that worker's child
    real = _stream._group_alive

    def _pid_reused_meanwhile(child, **kwargs):
        _stream._LIVE[child.proc.pid] = other
        return real(child, **kwargs)

    monkeypatch.setattr(_stream, "_group_alive", _pid_reused_meanwhile)
    try:
        run_streaming([sys.executable, "-c", ""], label="t", stream=False)
        assert list(_stream._LIVE.values()) == [other], "another run's registration was dropped"
    finally:
        _stream._LIVE.clear()


def test_terminate_all_reaches_a_child_of_another_thread():
    """The recipe case: the interrupt lands in the main thread while workers
    sit blocked on children of their own, which is exactly the set that
    `terminate_all` exists to reach."""
    import threading

    started = threading.Event()
    result: list[object] = []

    def _worker():
        started.set()
        try:
            result.append(run_streaming([sys.executable, "-c", STUBBORN], label="worker", stream=False))
        except BaseException as exc:  # noqa: BLE001 -- recorded for the assertion
            result.append(exc)

    thread = threading.Thread(target=_worker)
    thread.start()
    started.wait(5)
    for _ in range(50):  # wait for the child to be registered
        if _stream._LIVE:
            break
        time.sleep(0.1)
    assert _stream._LIVE, "the worker's child never registered"
    pid = next(iter(_stream._LIVE))

    assert terminate_all(reason="test") == 1

    thread.join(timeout=15)
    assert not thread.is_alive(), "the worker never unwound"
    assert not _alive(pid)


def _on_a_recipes_worker(function):
    """Call `function` as a recipe's worker would, and return what it raised."""
    raised: list[BaseException | None] = [None]
    start = _stream.run_start()

    def _worker():
        try:
            _stream.run_for(start, function)
        except BaseException as exc:  # noqa: BLE001 -- returned for the assertion
            raised[0] = exc

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()
    thread.join(timeout=30)
    assert not thread.is_alive(), "the worker never returned"
    return raised[0]


def test_a_worker_launches_nothing_once_its_run_was_told_to_stop(monkeypatch):
    """`terminate_all` reaches the children that exist; a step still being
    prepared has none yet, and would start one after the teardown (#312)."""
    launched = []
    monkeypatch.setattr(_stream.subprocess, "Popen", lambda *args, **kwargs: launched.append(args))

    def _prepare_then_launch():
        terminate_all(reason="test")
        run_streaming(["tool"], label="t", stream=False)

    assert isinstance(_on_a_recipes_worker(_prepare_then_launch), _stream.RunStopped)
    assert not launched


def test_a_worker_stops_a_child_whose_launch_the_teardown_missed(monkeypatch):
    """The sweep falls between `Popen` and registration, so it cannot see the
    child. The worker finds out as it registers it, and a child of a stopped
    run is no fresh burst of work: it must not reset the interrupt count."""
    procs = []
    child = _stream._Child

    def _swept_meanwhile(**kwargs):
        if not procs:
            assert terminate_all(reason="test") == 0, "the child was already registered"
        procs.append(kwargs["proc"])
        return child(**kwargs)

    monkeypatch.setattr(_stream, "_Child", _swept_meanwhile)
    raised = _on_a_recipes_worker(lambda: run_streaming([sys.executable, "-c", STUBBORN], label="t", stream=False))

    assert isinstance(raised, _stream.RunStopped)
    assert len(procs) == 1 and not _alive(procs[0].pid)
    assert not _stream._LIVE and not _stream.still_running()
    assert _stream._TERMINATE_CALLS == 1


def test_a_step_that_exits_0_when_stopped_has_not_succeeded():
    """Its output may be half written, and a success would be cached."""
    polite = "import signal, sys, time\nsignal.signal(signal.SIGTERM, lambda *a: sys.exit(0))\nprint('up', flush=True)\ntime.sleep(30)\n"

    def _stop_once_up():
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline and not any(_ready(child.proc.pid) for child in list(_stream._LIVE.values())):
            time.sleep(0.02)
        terminate_all(reason="test")

    threading.Thread(target=_stop_once_up, daemon=True).start()
    returned = []
    raised = _on_a_recipes_worker(lambda: returned.append(run_streaming([sys.executable, "-c", polite], label="t", stream=False)))
    assert isinstance(raised, _stream.RunStopped) and not returned


def _ready(pid: int) -> bool:
    """Whether `pid` handles SIGTERM itself by now."""
    if not os.path.isdir("/proc/self"):
        time.sleep(1)
        return True
    try:
        status = Path(f"/proc/{pid}/status").read_text()
    except OSError:
        return False
    caught = int(next(line for line in status.splitlines() if line.startswith("SigCgt")).split()[1], 16)
    return bool(caught & (1 << (signal.SIGTERM - 1)))


def test_a_run_started_after_an_interrupt_is_not_stopped_by_it():
    """In a notebook, say. Only runs that were under way are."""
    terminate_all(reason="an earlier run")
    assert _on_a_recipes_worker(lambda: run_streaming([sys.executable, "-c", ""], label="t", stream=False)) is None
    assert not hasattr(_stream._WORKING_FOR, "start")


def test_a_recipe_nested_in_a_stopped_run_does_not_look_untouched():
    def _nested():
        terminate_all(reason="test")
        _stream.run_for(_stream.run_start(), lambda: None)

    assert isinstance(_on_a_recipes_worker(_nested), _stream.RunStopped)


@pytest.mark.parametrize("raised, sweeps", [(KeyboardInterrupt, 1), (SystemExit, 1), (_stream.RunStopped, 0), (ValueError, 0)])
def test_only_an_interrupt_nobody_acted_on_yet_sweeps(raised, sweeps):
    """`RunStopped` follows from a sweep. Another would count as the user
    asking twice, and take the grace period from every step."""
    assert _stream.stop_on_interrupt("test")(raised, raised(), None) is False
    assert _stream._TERMINATE_CALLS == sweeps


def test_one_sigterm_is_one_request_to_stop(main_thread_handlers):
    """Its handler has stopped everything by the time it raises. If the recipe's
    unwinding did so again, that would count as the user asking twice."""
    _stream.install_signal_handlers()
    with pytest.raises(KeyboardInterrupt) as caught:
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(5)
    _stream.stop_on_interrupt("test")(caught.type, caught.value, None)
    assert _stream._TERMINATE_CALLS == 1 and not _stream._IMPATIENT.is_set()


def test_terminate_all_with_nothing_running_is_a_no_op():
    assert terminate_all(reason="test") == 0


# ---- an interrupt while the child is being launched -------------------------

INTERRUPTS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)


@pytest.fixture
def main_thread_handlers():
    """Signal handlers belong to the main thread; put back whatever a test
    installs."""
    if threading.current_thread() is not threading.main_thread():
        pytest.skip("signal handlers only run on the main thread")
    before = {sig: signal.getsignal(sig) for sig in INTERRUPTS}
    yield
    for sig, handler in before.items():
        signal.signal(sig, handler)


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM, signal.SIGHUP])
def test_an_interrupt_between_launch_and_registration_still_stops_the_child(monkeypatch, main_thread_handlers, signum):
    """The window the issue injects into: the child started, not yet known to
    `terminate_all` or to `run_streaming`'s own `except`."""
    launched, procs = [], []
    real_popen, real_child = subprocess.Popen, _stream._Child

    def _spy(*args, **kwargs):
        proc = real_popen(*args, **kwargs)
        launched.append(proc.pid)
        procs.append(proc)
        return proc

    def _interrupted(*args, **kwargs):
        signal.raise_signal(signum)
        return real_child(*args, **kwargs)

    signal.signal(signal.SIGINT, signal.default_int_handler)
    _stream.install_signal_handlers()
    handlers = {sig: signal.getsignal(sig) for sig in INTERRUPTS}
    monkeypatch.setattr(subprocess, "Popen", _spy)
    monkeypatch.setattr(_stream, "_Child", _interrupted)
    try:
        with pytest.raises(KeyboardInterrupt):
            run_streaming(["/bin/sh", "-c", "exec sleep 600 >/dev/null 2>&1"], label="t", stream=False)
        assert launched and not _alive(launched[0]), "the interrupt was let through before the child could be stopped"
        assert not _stream._LIVE
        assert {sig: signal.getsignal(sig) for sig in INTERRUPTS} == handlers, "the launch did not put the handlers back"
        # The interrupt came before any reader existed to close them.
        assert procs[0].stdout.closed and procs[0].stderr.closed, "the child's pipes were leaked"
    finally:
        for pid in launched:
            _kill(pid)


def test_a_launch_that_fails_raises_as_before_and_registers_nothing():
    before = {sig: signal.getsignal(sig) for sig in INTERRUPTS}
    with pytest.raises(FileNotFoundError):
        run_streaming(["/no/such/tool"], label="t", stream=False)
    assert not _stream._LIVE
    assert {sig: signal.getsignal(sig) for sig in INTERRUPTS} == before


def test_interrupts_during_a_launch_are_held_then_each_handed_on_once(main_thread_handlers):
    calls = []

    def _handler(signum, frame):
        calls.append(signum)

    for sig in INTERRUPTS:
        signal.signal(sig, _handler)
    with _stream._DeferredInterrupts():
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGTERM):
            signal.raise_signal(sig)
        assert calls == [], "a signal was acted on inside the launch"
    assert calls == [signal.SIGTERM, signal.SIGINT]
    assert all(signal.getsignal(sig) is _handler for sig in INTERRUPTS)


def test_only_python_handlers_are_deferred(main_thread_handlers):
    """Deferring `SIG_IGN` or `SIG_DFL` would mean emulating them."""

    def _handler(signum, frame):
        pass

    signal.signal(signal.SIGINT, _handler)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    with _stream._DeferredInterrupts():
        assert signal.getsignal(signal.SIGINT) is not _handler
        assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL
        assert signal.getsignal(signal.SIGHUP) is signal.SIG_IGN
    assert signal.getsignal(signal.SIGINT) is _handler


def test_deferring_off_the_main_thread_does_nothing():
    """A worker's launch is never interrupted by a handler, and it may not
    install one."""
    before = {sig: signal.getsignal(sig) for sig in INTERRUPTS}
    inside, failed = [], []

    def _worker():
        try:
            with _stream._DeferredInterrupts():
                inside.append({sig: signal.getsignal(sig) for sig in INTERRUPTS})
        except BaseException as exc:  # noqa: BLE001 -- recorded for the assertion
            failed.append(exc)

    thread = threading.Thread(target=_worker)
    thread.start()
    thread.join(10)
    assert not failed and inside == [before]
    assert {sig: signal.getsignal(sig) for sig in INTERRUPTS} == before


def test_entering_restores_the_handlers_when_a_swap_is_interrupted(monkeypatch, main_thread_handlers):
    """`__exit__` does not run when `__enter__` raises, so `__enter__` has to
    put back what it had already replaced."""

    def _handler(signum, frame):
        pass

    for sig in INTERRUPTS:
        signal.signal(sig, _handler)
    real = signal.signal

    def _interrupted_second_swap(sig, handler):
        if handler is not _handler and sig == _stream._INTERRUPTS[1]:
            raise KeyboardInterrupt
        return real(sig, handler)

    monkeypatch.setattr(signal, "signal", _interrupted_second_swap)
    with pytest.raises(KeyboardInterrupt):
        with _stream._DeferredInterrupts():
            pytest.fail("the block ran")
    monkeypatch.undo()
    assert all(signal.getsignal(sig) is _handler for sig in INTERRUPTS)


def test_leaving_restores_every_handler_when_a_restore_is_interrupted(monkeypatch, main_thread_handlers):
    """A signal reaching a wrapper not yet replaced goes to the handler it
    stands in for, which may raise mid-restore. The rest must not stay
    wrapped."""

    def _handler(signum, frame):
        pass

    for sig in INTERRUPTS:
        signal.signal(sig, _handler)
    real = signal.signal
    interrupted = []

    def _first_restore_interrupted(sig, handler):
        if handler is _handler and not interrupted:
            interrupted.append(sig)
            raise KeyboardInterrupt
        return real(sig, handler)

    with pytest.raises(KeyboardInterrupt):
        with _stream._DeferredInterrupts():
            monkeypatch.setattr(signal, "signal", _first_restore_interrupted)
    monkeypatch.undo()
    assert interrupted, "no restore was interrupted"
    assert all(signal.getsignal(sig) is _handler for sig in INTERRUPTS)


def test_entering_hands_on_what_it_held_when_a_swap_is_interrupted(monkeypatch, main_thread_handlers):
    """No child exists yet, but a held SIGTERM's handler still reaches every
    other child of the run."""
    handled = []

    def _handler(signum, frame):
        handled.append(signum)

    for sig in INTERRUPTS:
        signal.signal(sig, _handler)
    real = signal.signal

    def _held_then_interrupted(sig, handler):
        if handler is not _handler and sig == _stream._INTERRUPTS[1]:
            signal.raise_signal(_stream._INTERRUPTS[0])  # wrapped already: held
            raise KeyboardInterrupt  # one not yet wrapped
        return real(sig, handler)

    monkeypatch.setattr(signal, "signal", _held_then_interrupted)
    with pytest.raises(KeyboardInterrupt):
        with _stream._DeferredInterrupts():
            pytest.fail("the block ran")
    monkeypatch.undo()
    assert handled == [_stream._INTERRUPTS[0]], "what was held was dropped"
    assert all(signal.getsignal(sig) is _handler for sig in INTERRUPTS)


def test_a_signal_held_the_moment_its_handler_is_swapped_is_handed_on(monkeypatch, main_thread_handlers):
    """Recorded by the wrapper just installed, then an interrupt before
    `__enter__` goes on: the held signal must still find its handler."""
    handled = []

    def _handler(signum, frame):
        handled.append(signum)

    for sig in INTERRUPTS:
        signal.signal(sig, _handler)
    real = signal.signal
    first = _stream._INTERRUPTS[0]

    def _recorded_then_interrupted(sig, handler):
        installed = real(sig, handler)
        if handler is not _handler and sig == first:
            handler(first, None)  # the new wrapper records it
            raise KeyboardInterrupt  # and another signal lands straight after
        return installed

    monkeypatch.setattr(signal, "signal", _recorded_then_interrupted)
    with pytest.raises(KeyboardInterrupt):
        with _stream._DeferredInterrupts():
            pytest.fail("the block ran")
    monkeypatch.undo()
    assert handled == [first], "the held signal was lost"
    assert all(signal.getsignal(sig) is _handler for sig in INTERRUPTS)


def test_a_restore_that_keeps_failing_gives_up_and_says_so(monkeypatch, main_thread_handlers):
    """Bounded: an error that recurs every time must not spin forever."""

    def _handler(signum, frame):
        pass

    for sig in INTERRUPTS:
        signal.signal(sig, _handler)
    real = signal.signal
    attempts = []

    def _restores_fail(sig, handler):
        if handler is _handler:
            attempts.append(sig)
            raise ValueError("cannot set it")
        return real(sig, handler)

    deferred = _stream._DeferredInterrupts()
    with pytest.raises(ValueError):
        with deferred:
            monkeypatch.setattr(signal, "signal", _restores_fail)
    monkeypatch.undo()
    assert len(attempts) == _stream._RESTORE_ATTEMPTS * len(_stream._INTERRUPTS)
    # What stays in place hands every signal on to the handler it replaced.
    for sig in INTERRUPTS:
        signal.getsignal(sig)(sig, None)


def _settle(capsys) -> None:
    """Discard what was echoed so far, and a line that was already being
    echoed when the reader was muted, which may still appear (see `_pump`)."""
    capsys.readouterr()
    time.sleep(0.1)
    capsys.readouterr()


def test_leaving_still_hands_on_a_held_signal_when_restoring_fails(monkeypatch, main_thread_handlers):
    """A SIGTERM held over the launch must reach its handler -- which stops
    the run's children -- even if putting the handlers back failed."""
    handled = []

    def _handler(signum, frame):
        handled.append(signum)
        raise KeyboardInterrupt

    for sig in INTERRUPTS:
        signal.signal(sig, _handler)
    real = signal.signal

    def _restores_fail(sig, handler):
        if handler is _handler:
            raise OSError("cannot set it")
        return real(sig, handler)

    with pytest.raises(KeyboardInterrupt) as caught:
        with _stream._DeferredInterrupts():
            signal.raise_signal(signal.SIGTERM)
            monkeypatch.setattr(signal, "signal", _restores_fail)
    monkeypatch.undo()
    assert handled == [signal.SIGTERM], "the held signal was lost"
    assert isinstance(caught.value.__context__, OSError), "the restore error was not kept as context"


def test_a_muted_reader_reads_on_but_echoes_nothing(capsys):
    mute = threading.Event()
    mute.set()
    buf = _stream.LineBuffer()
    _stream._pump(io.StringIO("a\nb\n"), buf, label="t", err=False, echo=True, mute=mute)
    assert capsys.readouterr().out == ""
    assert buf.text() == "a\nb\n"


TICKS = "import time\nwhile True:\n    print('tick', flush=True)\n    time.sleep(0.02)\n"


def test_a_run_that_cannot_stop_its_child_stops_echoing_it(monkeypatch, capsys):
    launched = []
    real_popen = subprocess.Popen

    def _spy(*args, **kwargs):
        proc = real_popen(*args, **kwargs)
        launched.append(proc)
        return proc

    def _interrupt(self, *a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(subprocess, "Popen", _spy)
    monkeypatch.setattr(threading.Thread, "join", _interrupt)
    monkeypatch.setattr(_stream, "_teardown", lambda child: False)
    try:
        with pytest.raises(_stream.TeardownIncomplete):
            run_streaming([sys.executable, "-c", TICKS], label="t", stream=True)
        _settle(capsys)
        time.sleep(0.3)
        assert launched[0].poll() is None, "the child was meant to be left running"
        assert "tick" not in capsys.readouterr().out, "a reader the run gave up on still echoes"
    finally:
        for proc in launched:
            proc.kill()
            proc.wait()


# SIGTERM handled on the main thread while it holds `_LIVE_LOCK`, as when the
# signal lands in `run_streaming`'s `finally`. With a plain lock the handler's
# `terminate_all` waits for the lock its own thread holds, forever.
SIGNALLED_HOLDING_THE_LOCK = """
import signal, sys
from shinobi.backends import _stream

class Live(dict):
    def __delitem__(self, key):
        signal.raise_signal(signal.SIGTERM)
        return super().__delitem__(key)

_stream._LIVE = Live()
_stream.install_signal_handlers()
try:
    _stream.run_streaming([sys.executable, "-c", ""], label="t", stream=False)
except KeyboardInterrupt:
    print("interrupted")
"""


def test_a_signal_while_the_registry_is_locked_does_not_deadlock():
    try:
        done = subprocess.run([sys.executable, "-c", SIGNALLED_HOLDING_THE_LOCK], capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired:
        pytest.fail("the SIGTERM handler deadlocked on the registry lock")
    assert done.stdout == "interrupted\n", done.stdout + done.stderr


# Leaves its own session, so is no part of the group teardown stops, and keeps
# writing to the step's output. Its pid arrives by file, once it has left.
DAEMONISES = """
import os, subprocess, sys, time
subprocess.Popen([sys.executable, "-c", '''
import os, sys, time
os.setsid()
with open(sys.argv[1] + ".tmp", "w") as fh:
    fh.write(str(os.getpid()))
os.rename(sys.argv[1] + ".tmp", sys.argv[1])
while True:
    print("tick", flush=True)
    time.sleep(0.02)
''', sys.argv[1]])
time.sleep(600)
"""


def test_an_interrupted_run_does_not_wait_on_output_held_by_a_process_it_does_not_own(monkeypatch, main_thread_handlers, tmp_path, caplog, capsys):
    """Nor echo it any more: the readers it gives up on would otherwise write
    to the console while the interpreter shuts down."""
    monkeypatch.setattr(_stream, "READER_DRAIN_SECONDS", 0.3)
    pidfile = tmp_path / "daemon.pid"
    main = threading.get_ident()

    gave_up = []

    def _interrupt_once_daemonised():
        for _ in range(300):
            if pidfile.exists():
                break
            time.sleep(0.05)
        else:
            # Interrupt anyway, so that the run returns and the test fails
            # rather than waits forever.
            gave_up.append(True)
        signal.pthread_kill(main, signal.SIGINT)

    signal.signal(signal.SIGINT, signal.default_int_handler)
    threading.Thread(target=_interrupt_once_daemonised, daemon=True).start()
    try:
        started = time.monotonic()
        with pytest.raises(KeyboardInterrupt):
            run_streaming([sys.executable, "-c", DAEMONISES, str(pidfile)], label="t", stream=True)
        assert not gave_up, "the daemon never reported its pid"
        assert time.monotonic() - started < 30
        assert "still held open by a process outside its process group" in caplog.text
        _settle(capsys)
        time.sleep(0.3)
        assert _alive(int(pidfile.read_text())), "not this run's to stop"
        assert "tick" not in capsys.readouterr().out, "a reader the run gave up on still echoes"
    finally:
        if pidfile.exists():
            _kill(int(pidfile.read_text()))


# ---- what the caller of `ninja run` is told ---------------------------------

INTERRUPT_TARGETS = """
from pathlib import Path

from pydantic import BaseModel

from shinobi import SlurmPlacement
from shinobi.steps import Cab, Recipe, StepRef


class Nothing(BaseModel):
    pass


tool = Cab(name="tool", command=str(Path(__file__).with_name("tool.sh")), inputs_model=Nothing, outputs_model=Nothing)
pipe = Recipe(name="pipe", inputs_model=Nothing, outputs_model=Nothing, steps=[StepRef(name="tool", step=tool)])
mixed = Recipe(name="mixed", inputs_model=Nothing, outputs_model=Nothing, steps=[StepRef(name="pipe", step=pipe, placement=SlurmPlacement())])
"""

# SIGINT is reset because a shell starts background jobs with it ignored, and
# the child would inherit that from however pytest itself was launched.
NINJA = "import signal; signal.signal(signal.SIGINT, signal.default_int_handler); from shinobi.cli import main; main()"


def _line_with(proc: subprocess.Popen, marker: str, timeout: float = 60.0) -> str:
    """The first line `proc` prints that contains `marker`.

    Fails the test, killing `proc`, if none arrives within `timeout` -- a bare
    loop over its output would hang the run instead. The reader stops at that
    line, so the caller can go on to `communicate` with `proc`.
    """
    lines: queue.Queue[str | None] = queue.Queue()

    def _read() -> None:
        for line in iter(proc.stdout.readline, ""):
            lines.put(line)
            if marker in line:
                return
        lines.put(None)  # end of output

    threading.Thread(target=_read, daemon=True).start()
    deadline = time.monotonic() + timeout
    seen: list[str] = []
    while True:
        try:
            line = lines.get(timeout=max(0.0, deadline - time.monotonic()))
        except queue.Empty:
            line = None
        if line is None:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            pytest.fail(f"no line with {marker!r} within {timeout:.0f} s: {''.join(seen)}")
        seen.append(line)
        if marker in line:
            return line


@pytest.mark.parametrize("target", ["tool", "pipe", "mixed"])
@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
@pytest.mark.usefixtures("child_home")
def test_interrupted_ninja_run_exits_130(tmp_path, target, signum):
    """A caller that sees only the exit status -- a shell `&&`, a batch
    script, the exit file `--remote` leaves behind -- must not read an
    interrupted run as a finished one. Needs a real process: the status was
    lost between the two nested click commands, after teardown had worked."""
    (tmp_path / "targets.py").write_text(INTERRUPT_TARGETS)
    tool = tmp_path / "tool.sh"
    tool.write_text('#!/bin/sh\necho "tool-pid=$$"\nexec sleep 600\n')
    tool.chmod(0o755)

    ninja = subprocess.Popen(
        [sys.executable, "-c", NINJA, "run", f"{tmp_path / 'targets.py'}:{target}"],
        cwd=tmp_path,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    tool_pid = None
    try:
        tool_pid = int(_line_with(ninja, "tool-pid=").rpartition("=")[2])

        ninja.send_signal(signum)
        output, _ = ninja.communicate(timeout=60)

        assert ninja.returncode == 130, output
        assert f"'{target}' interrupted" in output
        assert not _alive(tool_pid), "ninja exited with its tool still running"
    finally:
        if ninja.poll() is None:
            ninja.kill()
            ninja.wait()
        if tool_pid is not None and _alive(tool_pid):
            os.kill(tool_pid, signal.SIGKILL)


# A step whose preparation is still going on when the interrupt lands: it ends
# only once the run has been told to stop.
PREPARING_NINJA = (
    """
import time
from shinobi.backends import _stream, native

launch = native.run_streaming

def prepare_then_launch(*args, **kwargs):
    print("preparing", flush=True)
    while _stream.termination_count() == 0:
        time.sleep(0.02)
    return launch(*args, **kwargs)

native.run_streaming = prepare_then_launch
"""
    + NINJA
)


@pytest.mark.parametrize("target", ["pipe", "mixed"])
@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
@pytest.mark.usefixtures("child_home")
def test_a_step_still_being_prepared_when_interrupted_never_starts(tmp_path, target, signum):
    """It used to start after the teardown and run to its end (#312)."""
    (tmp_path / "targets.py").write_text(INTERRUPT_TARGETS)
    tool = tmp_path / "tool.sh"
    # Ends by itself, so a failure of this test leaves nothing behind.
    tool.write_text(f'#!/bin/sh\ntouch "{tmp_path}/ran"\nsleep 5\n')
    tool.chmod(0o755)
    ninja = subprocess.Popen(
        [sys.executable, "-c", PREPARING_NINJA, "run", f"{tmp_path / 'targets.py'}:{target}"],
        cwd=tmp_path,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        _line_with(ninja, "preparing")
        ninja.send_signal(signum)
        said, _ = ninja.communicate(timeout=60)
        assert ninja.returncode == 130, said
        assert not (tmp_path / "ran").exists(), "the step started after the interrupt"
    finally:
        if ninja.poll() is None:
            ninja.kill()
            ninja.wait()


PARKED_TARGETS = """
from pathlib import Path

from pydantic import BaseModel

from shinobi.steps import Cab, Recipe, StepRef


class Nothing(BaseModel):
    pass


def recipe(name, *steps):
    return Recipe(name=name, inputs_model=Nothing, outputs_model=Nothing, max_workers=2, steps=[StepRef(name=step.name, step=step) for step in steps])


def cab(name):
    return Cab(name=name, command=str(Path(__file__).with_name("tool.sh")), inputs_model=Nothing, outputs_model=Nothing, resources={"cpus": 1})


parked = recipe("parked", cab("holder"), recipe("inner", cab("waiting")))
"""

# Interrupts itself, once, when the nested recipe waits for the budget.
PARKED_NINJA = (
    """
import os, signal, threading
from shinobi.resources import Budget

wait_for_change = Budget.wait_for_change

sent = threading.Event()

def parked(self, *args, **kwargs):
    if threading.current_thread() is not threading.main_thread() and os.path.exists("started") and not sent.is_set():
        sent.set()
        os.kill(os.getpid(), signal.SIGINT)
    return wait_for_change(self, *args, **kwargs)

Budget.wait_for_change = parked
"""
    + NINJA
)


@pytest.mark.usefixtures("child_home")
def test_a_nested_recipe_waiting_for_budget_does_not_outwait_an_interrupt(tmp_path):
    """The outer recipe gives back what its stopped step reserved only once the
    nested one has ended, so waiting for that to happen hung forever."""
    config = Path(os.environ["HOME"]) / ".shinobi" / "config.yml"
    config.parent.mkdir()
    config.write_text("execution:\n  resources:\n    cpus: 1\n")
    (tmp_path / "targets.py").write_text(PARKED_TARGETS)
    tool = tmp_path / "tool.sh"
    # Ends by itself, so a failure of this test leaves nothing behind for long.
    tool.write_text("#!/bin/sh\necho x >> started\nexec sleep 30\n")
    tool.chmod(0o755)
    ninja = subprocess.Popen(
        [sys.executable, "-c", PARKED_NINJA, "run", f"{tmp_path / 'targets.py'}:parked"], cwd=tmp_path, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    try:
        said, _ = ninja.communicate(timeout=60)
        assert ninja.returncode == 130, said
        assert (tmp_path / "started").read_text() == "x\n", "the waiting step was started"
    finally:
        if ninja.poll() is None:
            ninja.kill()
            ninja.wait()


# A short SIGTERM grace, which the tool's member always waits out. The SIGKILL
# grace ends as soon as the member is gone.
FAST = "from shinobi.backends import _stream\n_stream.TERM_GRACE_SECONDS = 0.3\n_stream.KILL_GRACE_SECONDS = {}\n"
FAST_NINJA = FAST.format(5.0) + NINJA
# ... and a SIGKILL that does nothing: a member that cannot be killed.
UNKILLABLE_NINJA = FAST.format(0.3) + "import os, signal\n_killpg = os.killpg\nos.killpg = lambda pgid, sig: None if sig == signal.SIGKILL else _killpg(pgid, sig)\n" + NINJA


def _ninja_leaving_one_behind(tmp_path, ninja_code: str, target: str, output: str) -> tuple[subprocess.Popen, int]:
    """`ninja run` of a tool that obeys SIGTERM, having started a member that
    does not -- the issue's reproducer -- once that member is ready."""
    (tmp_path / "targets.py").write_text(INTERRUPT_TARGETS)
    tool = tmp_path / "tool.sh"
    tool.write_text(f'#!/bin/sh\nsh -c \'trap "" TERM; echo "child=$$"; exec sleep 600{output}\' &\nwait\n')
    tool.chmod(0o755)
    ninja = subprocess.Popen(
        [sys.executable, "-c", ninja_code, "--backend", "native", "run", f"{tmp_path / 'targets.py'}:{target}"],
        cwd=tmp_path,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return ninja, int(_line_with(ninja, "child=").rpartition("=")[2])


QUIET, HOLDS_OUTPUT = " >/dev/null 2>&1", ""


@pytest.mark.parametrize(
    "target, output, signum",
    [("tool", QUIET, signal.SIGINT), ("tool", QUIET, signal.SIGTERM), ("pipe", QUIET, signal.SIGTERM), ("tool", HOLDS_OUTPUT, signal.SIGINT)],
    ids=["tool-sigint", "tool-sigterm", "pipe-sigterm", "tool-holds-output"],
)
@pytest.mark.usefixtures("child_home")
def test_interrupted_ninja_run_kills_what_its_step_left_behind(tmp_path, target, output, signum):
    ninja, member = _ninja_leaving_one_behind(tmp_path, FAST_NINJA, target, output)
    try:
        ninja.send_signal(signum)
        said, _ = ninja.communicate(timeout=30)
        assert ninja.returncode == 130, said
        assert not _alive(member), "ninja exited 130 with a process of its step still running"
    finally:
        if ninja.poll() is None:
            ninja.kill()
            ninja.wait()
        _kill(member)


@pytest.mark.usefixtures("child_home")
def test_interrupted_ninja_run_exits_1_while_its_steps_group_runs_on(tmp_path):
    """Its member holding the output open must not keep ninja from saying so,
    although the threads reading that output never finish. (A recipe's step
    is reported through `still_running`, covered above.)"""
    ninja, member = _ninja_leaving_one_behind(tmp_path, UNKILLABLE_NINJA, "tool", HOLDS_OUTPUT)
    try:
        ninja.send_signal(signal.SIGINT)
        said, _ = ninja.communicate(timeout=30)
        assert _alive(member)
        assert ninja.returncode == 1, said
        assert "could not be stopped" in said
        assert "pgrep -g" in said, "the pid ninja launched has exited; what is left is its group"
    finally:
        if ninja.poll() is None:
            ninja.kill()
            ninja.wait()
        _kill(member)


# A SIGTERM grace long enough that the test would notice waiting it out.
PATIENT_NINJA = "from shinobi.backends import _stream\n_stream.TERM_GRACE_SECONDS = _stream.KILL_GRACE_SECONDS = 10.0\n" + NINJA


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="finds the tool's group through /proc")
@pytest.mark.usefixtures("child_home")
def test_a_second_interrupt_during_the_sigterm_grace_exits_130_with_nothing_left(tmp_path):
    """The common case with a member that ignores SIGTERM: its grace always
    runs out, so that is where the user presses Ctrl-C again."""
    ninja, member = _ninja_leaving_one_behind(tmp_path, PATIENT_NINJA, "tool", QUIET)
    try:
        with open(f"/proc/{member}/stat", "rb") as fh:
            tool = _stream._parse_stat(fh.read())[1]  # leads the group
        ninja.send_signal(signal.SIGINT)
        # Into the SIGTERM grace: the tool has died of SIGTERM, its member not.
        deadline = time.monotonic() + 20
        while _alive(tool):
            if time.monotonic() > deadline:
                pytest.fail("the tool was never sent SIGTERM")
            time.sleep(0.02)
        second = time.monotonic()
        ninja.send_signal(signal.SIGINT)
        said, _ = ninja.communicate(timeout=30)
        assert ninja.returncode == 130, said
        assert not _alive(member)
        # Well inside the 10 s SIGTERM grace the second interrupt skips.
        assert time.monotonic() - second < 6, "the second interrupt did not skip the SIGTERM grace"
    finally:
        if ninja.poll() is None:
            ninja.kill()
            ninja.wait()
        _kill(member)


# `ninja`, sent SIGTERM once `tool.pid` appears, but on a thread that is not the
# one waiting for the step. Python then has a signal to act on and nothing has
# broken the main thread's wait: the state a signal leaves when it arrives just
# before that wait begins, without having to hit the instant.
MISSED_SIGNAL_NINJA = (
    """
import os, signal, threading, time

def send():
    while not os.path.exists("tool.pid"):
        time.sleep(0.02)
    time.sleep(0.5)  # for the main thread to settle in its wait
    signal.pthread_kill(threading.get_ident(), signal.SIGTERM)

threading.Thread(target=send, daemon=True).start()
"""
    + NINJA
)


@pytest.mark.parametrize(
    "target, output",
    [("tool", ""), ("tool", " >/dev/null 2>&1"), ("pipe", ""), ("mixed", "")],
    ids=["tool", "tool-without-output", "pipe", "mixed"],
)
@pytest.mark.usefixtures("child_home")
def test_an_interrupt_that_did_not_break_the_wait_is_acted_on(tmp_path, target, output):
    """Each case waits somewhere else: for a step's output, for its process
    once it has closed that, and in the two recipe schedulers."""
    (tmp_path / "targets.py").write_text(INTERRUPT_TARGETS)
    tool = tmp_path / "tool.sh"
    tool.write_text(f'#!/bin/sh\necho $$ > "{tmp_path}/pid" && mv "{tmp_path}/pid" "{tmp_path}/tool.pid"\nexec sleep 600{output}\n')
    tool.chmod(0o755)
    ninja = subprocess.Popen(
        [sys.executable, "-c", MISSED_SIGNAL_NINJA, "run", f"{tmp_path / 'targets.py'}:{target}"], cwd=tmp_path, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    try:
        said, _ = ninja.communicate(timeout=60)
        assert ninja.returncode == 130, said
        assert "could not" not in said and "did NOT stop" not in said
        assert not _alive(int((tmp_path / "tool.pid").read_text()))
    finally:
        if ninja.poll() is None:
            ninja.kill()
            ninja.wait()
        if (tmp_path / "tool.pid").exists() and _alive(tool_pid := int((tmp_path / "tool.pid").read_text())):
            os.kill(tool_pid, signal.SIGKILL)


SLOW_IMPORT = """
import time

print("importing", flush=True)
time.sleep(600)
"""


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
@pytest.mark.usefixtures("child_home")
def test_ninja_run_interrupted_while_importing_its_target_exits_130(tmp_path, signum):
    """Nothing has started, so exit 1 -- "a step may still be running" to
    `ninja cancel` -- would be a false alarm."""
    target = f"{tmp_path / 'targets.py'}:tool"
    (tmp_path / "targets.py").write_text(SLOW_IMPORT)
    ninja = subprocess.Popen([sys.executable, "-c", NINJA, "run", target], cwd=tmp_path, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        assert _line_with(ninja, "importing") == "importing\n"
        ninja.send_signal(signum)
        output, _ = ninja.communicate(timeout=60)
        assert (ninja.returncode, output) == (130, f"'{target}' interrupted\n")
    finally:
        if ninja.poll() is None:
            ninja.kill()
            ninja.wait()


def _run_tool(monkeypatch, tmp_path, dispatch):
    """`ninja run` of a target in this process, with `dispatch` for `_dispatch`."""
    (tmp_path / "targets.py").write_text(INTERRUPT_TARGETS)
    monkeypatch.setattr("shinobi.cli._dispatch", dispatch)
    return CliRunner().invoke(main, ["run", f"{tmp_path / 'targets.py'}:tool"])


def _interrupt(*args, **kwargs):
    raise KeyboardInterrupt


def test_an_interrupt_before_dispatch_exits_130(monkeypatch, tmp_path):
    monkeypatch.setattr("shinobi.cli.resolve_inputs", _interrupt)
    result = _run_tool(monkeypatch, tmp_path, lambda *a, **k: pytest.fail("dispatched"))
    assert result.exit_code == 130 and "interrupted" in result.output and "Aborted" not in result.output


def test_an_interrupt_after_dispatch_exits_130(monkeypatch, tmp_path):
    class Result:
        cached = property(_interrupt)

    result = _run_tool(monkeypatch, tmp_path, lambda *a, **k: Result())
    assert result.exit_code == 130 and "interrupted" in result.output and "Aborted" not in result.output


def test_end_of_input_is_not_an_interrupt(monkeypatch, tmp_path):
    def end_of_input(*args, **kwargs):
        raise EOFError

    result = _run_tool(monkeypatch, tmp_path, end_of_input)
    assert result.exit_code == 1 and "Aborted!" in result.output


def test_interrupting_a_remote_launch_says_it_may_have_been_launched(monkeypatch):
    monkeypatch.setattr("shinobi.cli._run_remote", _interrupt)
    result = CliRunner().invoke(main, ["run", "r.py:t", "--remote", "host:/p"])
    assert result.exit_code == 130
    assert "'r.py:t' interrupted; it may already have been launched on host:/p" in result.output


def _still_up() -> BaseException:
    return _stream.TeardownIncomplete("'tool' could not be stopped (pid 7)")


def test_a_further_interrupt_while_an_incomplete_teardown_unwinds_still_exits_1(monkeypatch, tmp_path):
    """130 would tell `ninja cancel` that the stop was clean."""

    def dispatch(*args, **kwargs):
        try:
            raise _still_up() from KeyboardInterrupt()
        finally:
            _interrupt()

    result = _run_tool(monkeypatch, tmp_path, dispatch)
    assert result.exit_code == 1 and "'tool' could not be stopped (pid 7)" in result.output


def test_a_further_interrupt_while_an_incomplete_teardown_is_reported_still_exits_1(monkeypatch, tmp_path):
    reported = []

    class InterruptedReport(_stream.TeardownIncomplete):
        def __str__(self):
            reported.append(self)
            if len(reported) == 1:
                raise KeyboardInterrupt
            return super().__str__()

    def dispatch(*args, **kwargs):
        raise InterruptedReport("'tool' could not be stopped (pid 7)")

    result = _run_tool(monkeypatch, tmp_path, dispatch)
    assert len(reported) == 2
    assert result.exit_code == 1 and "'tool' could not be stopped (pid 7)" in result.output


# `ninja`, with every step's client paired with a container the runtime reports
# as still running, or as gone, whatever becomes of the client.
CONTAINERISED_NINJA = (
    """
import sys
from shinobi.backends import _stream, native

running = sys.argv.pop(1) == "running"
real = native.run_streaming
stop = _stream.RuntimeStop(stop=lambda: None, running=lambda: running)
native.run_streaming = lambda *args, **kwargs: real(*args, **{**kwargs, "stop": stop})
_stream.TERM_GRACE_SECONDS = _stream.KILL_GRACE_SECONDS = 0.5
"""
    + NINJA
)


@pytest.mark.parametrize(
    "container, code, said",
    [("running", 1, "Error: 'pipe' interrupted, but tool could not be stopped; see the log\n"), ("gone", 130, "'pipe' interrupted\n")],
    ids=["running", "gone"],
)
@pytest.mark.usefixtures("child_home")
def test_an_interrupted_recipe_exits_130_only_if_its_steps_container_is_gone(tmp_path, container, code, said):
    """The step is on a worker thread, where killing the client looks like the
    step ending: nothing is raised for a container that outlived it."""
    (tmp_path / "targets.py").write_text(INTERRUPT_TARGETS)
    tool = tmp_path / "tool.sh"
    tool.write_text('#!/bin/sh\necho "tool-pid=$$"\nexec sleep 600\n')
    tool.chmod(0o755)
    ninja = subprocess.Popen(
        [sys.executable, "-c", CONTAINERISED_NINJA, container, "run", f"{tmp_path / 'targets.py'}:pipe"],
        cwd=tmp_path,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    tool_pid = None
    try:
        tool_pid = int(_line_with(ninja, "tool-pid=").rpartition("=")[2])
        ninja.send_signal(signal.SIGTERM)
        output, _ = ninja.communicate(timeout=60)
        assert not _alive(tool_pid)
        assert ninja.returncode == code, output
        assert output.endswith(said)
    finally:
        if ninja.poll() is None:
            ninja.kill()
            ninja.wait()
        if tool_pid is not None and _alive(tool_pid):
            os.kill(tool_pid, signal.SIGKILL)


def _container_outliving_its_client(running, stop=lambda: None) -> _stream._Child:
    client = subprocess.Popen([sys.executable, "-c", ""], start_new_session=True)
    client.wait(timeout=30)
    return _stream._Child(proc=client, label="stuck", runtime_stop=_stream.RuntimeStop(stop=stop, running=running))


def _runtime_hung() -> bool:
    raise subprocess.TimeoutExpired(["docker", "ps"], 10)


@pytest.mark.parametrize("running", [lambda: True, _runtime_hung], ids=["reported-running", "runtime-hung"])
def test_a_container_outliving_its_client_is_what_is_reported_left(monkeypatch, caplog, running):
    """Not the client's pid, which has exited: nothing of ours leads to the
    container but the runtime -- whether it says the container is running or
    cannot be asked at all."""
    left = ("its container, which the runtime has not confirmed gone", "your container runtime's `ps`")
    gone_early = _container_outliving_its_client(running)  # no group recorded
    proc = subprocess.Popen([sys.executable, "-c", ""], start_new_session=True)
    gone_later = _stream._Child(proc=proc, label="stuck", runtime_stop=_stream.RuntimeStop(stop=lambda: None, running=running))
    proc.wait()
    gone_later.group_gone = True
    for child in (gone_early, gone_later):
        assert _stream._left_running(child) == left

    monkeypatch.setattr(_stream, "TERM_GRACE_SECONDS", 0.2)
    monkeypatch.setattr(_stream, "KILL_GRACE_SECONDS", 0.3)
    assert _stream._teardown(gone_early) is False
    # The check already is the runtime; it is not named twice.
    assert "Check your container runtime's `ps` before re-running." in caplog.text
    assert "and your container runtime" not in caplog.text

    def _interrupt(self, *a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(threading.Thread, "join", _interrupt)
    stop = _stream.RuntimeStop(stop=lambda: None, running=running)
    with pytest.raises(_stream.TeardownIncomplete) as caught:
        run_streaming([sys.executable, "-c", ""], label="t", stream=False, stop=stop)
    assert str(caught.value) == (f"'t' could not be stopped ({left[0]}; check {left[1]}); leaving its workspace untouched. See the log above.")


FAKE_RUNTIME = """#!/bin/sh
echo "$@" >> "$0.log"
[ "$1" = ps ] || exit 0
[ -s "$0.failures" ] || exit 0
tail -n +2 "$0.failures" > "$0.rest" && mv "$0.rest" "$0.failures"
echo "storage is locked" >&2
exit 125
"""


def _fake_runtime(monkeypatch, tmp_path, runtime: str, ps_failures: int = 0):
    """Put a stand-in `runtime` on PATH whose first `ps_failures` calls to
    `ps` fail, and which then reports nothing running. Returns its stopper
    and a function giving the commands it was sent."""
    tool = tmp_path / runtime
    tool.write_text(FAKE_RUNTIME)
    tool.chmod(0o755)
    (tmp_path / f"{runtime}.failures").write_text("x\n" * ps_failures)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    log = tmp_path / f"{runtime}.log"
    return container_stopper(runtime, "shinobi-x"), lambda: log.read_text().splitlines()


@pytest.mark.parametrize("runtime", ["docker", "podman"])
def test_a_container_is_not_stopped_while_the_runtime_cannot_be_asked(monkeypatch, tmp_path, caplog, runtime):
    """A failing `ps` says nothing about the container, which may be running
    behind a locked store or a socket we may not open. Taken as "gone", it had
    the workspace deleted under whatever was still writing it."""
    monkeypatch.setattr(_stream, "TERM_GRACE_SECONDS", 0.2)
    monkeypatch.setattr(_stream, "KILL_GRACE_SECONDS", 0.3)
    stop, _ = _fake_runtime(monkeypatch, tmp_path, runtime, ps_failures=10_000)
    child = _container_outliving_its_client(stop.running, stop=stop.stop)
    child.runtime_stop = stop

    assert _stream._teardown(child) is False
    assert _stream._left_running(child)[0] == "its container shinobi-x, which the runtime has not confirmed gone"
    assert "its container shinobi-x, which" in caplog.text
    # Why is said, and said once however often it was asked.
    assert caplog.text.count(f"`{runtime} ps` exited 125 for container shinobi-x: storage is locked") == 1


def test_a_passing_failure_to_ask_the_runtime_does_not_fail_the_stop(monkeypatch, tmp_path):
    stop, sent = _fake_runtime(monkeypatch, tmp_path, "podman", ps_failures=2)
    child = _container_outliving_its_client(stop.running, stop=stop.stop)
    assert _stream._teardown(child) is True
    assert sum(line.startswith("ps ") for line in sent()) == 3


def test_podman_is_told_to_kill_before_it_removes(monkeypatch, tmp_path):
    """Its `rm -f` alone waits out the container's 10 s stop timeout; docker's
    does not, and needs nothing first."""
    for runtime, expected in (("docker", ["rm -f shinobi-x"]), ("podman", ["kill shinobi-x", "rm -f shinobi-x"])):
        stop, sent = _fake_runtime(monkeypatch, tmp_path, runtime)
        stop.stop()
        assert sent() == expected


def test_a_hung_podman_kill_does_not_prevent_the_removal(monkeypatch):
    sent = []

    def _run(argv, **kwargs):
        sent.append(argv[1])
        if argv[1] == "kill":
            raise subprocess.TimeoutExpired(argv, kwargs["timeout"])

    stop = container_stopper("podman", "shinobi-x")
    monkeypatch.setattr(subprocess, "run", _run)
    stop.stop()
    assert sent == ["kill", "rm"]


@pytest.mark.parametrize("name, where", [(None, ""), ("shinobi-x", " for shinobi-x")], ids=["unnamed", "named"])
def test_a_containers_name_is_given_with_the_pid(name, where):
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"], start_new_session=True)
    try:
        stop = _stream.RuntimeStop(stop=lambda: None, running=lambda: True, container=name)
        child = _stream._Child(proc=proc, label="t", runtime_stop=stop)
        assert _stream._left_running(child) == (f"pid {proc.pid}", f"`ps -p {proc.pid}` and your container runtime{where}")
    finally:
        proc.kill()
        proc.wait()


class _GroupGoneOnceAsked(_stream._Child):
    """A child whose group a worker marks gone the moment it is looked at."""

    def __getattribute__(self, name):
        value = object.__getattribute__(self, name)
        if name == "group_gone":
            object.__setattr__(self, "group_gone", True)
        return value


def test_what_is_left_is_told_from_one_look_at_the_child():
    """Two looks could name the group from the first and leave the runtime
    out on the strength of the second."""
    proc = subprocess.Popen([sys.executable, "-c", ""], start_new_session=True)
    child = _GroupGoneOnceAsked(proc=proc, label="t", runtime_stop=_stream.RuntimeStop(stop=lambda: None, running=lambda: True))
    proc.wait(timeout=30)
    child.group_gone = False
    assert _stream._left_running(child) == (f"process group {proc.pid}, whose leader has exited", f"`pgrep -g {proc.pid}` and your container runtime")


def test_a_child_is_reported_until_it_is_found_stopped():
    state = {"running": True}
    child = _container_outliving_its_client(lambda: state["running"])
    assert _stream._teardown(child) is False
    assert _stream.still_running() == ["stuck"]
    state["running"] = False
    assert _stream.still_running() == []


def test_an_interrupted_teardown_leaves_every_child_unconfirmed(monkeypatch):
    """The workers drop their children from `_LIVE` whether or not the
    interrupted call got to them. (Asking the runtime to stop is where one
    can escape: the waits absorb an interrupt, see `_wait_stopped`.)"""

    def asked():
        if not interrupts:
            interrupts.append(True)
            raise KeyboardInterrupt

    interrupts = []
    for _ in range(2):
        child = _container_outliving_its_client(lambda: True, stop=asked)
        monkeypatch.setitem(_stream._LIVE, child.proc.pid, child)
    with pytest.raises(KeyboardInterrupt):
        terminate_all(reason="test")
    _stream._LIVE.clear()
    assert _stream.still_running() == ["stuck", "stuck"]


def test_a_child_left_by_an_earlier_run_is_not_blamed_on_this_one(monkeypatch, tmp_path):
    assert _stream._teardown(_container_outliving_its_client(lambda: True)) is False
    result = _run_tool(monkeypatch, tmp_path, _interrupt)
    assert result.exit_code == 130 and "'tool' interrupted" in result.output


# ---- live: does the container actually stop? --------------------------------

BUSYBOX = "docker.io/library/busybox:latest"
# `sleep` in its own container, found from the host by its distinctive
# duration -- **one marker per runtime**, so a case that does leak fails its
# own assertion instead of the next case's. (It cost a debugging round to
# learn that a single shared marker makes every later parametrisation report
# the first one's leak.) Long enough that anything still alive after teardown
# is a leak and not a race.
SLEEP_MARKERS = {"docker": "999501", "podman": "999502", "apptainer": "999503", "singularity": "999504"}


def _has(runtime: str) -> bool:
    if not shutil.which(runtime):
        return False
    probe = ["image", "inspect", BUSYBOX] if runtime in ("docker", "podman") else ["--version"]
    return subprocess.run([runtime, *probe], capture_output=True).returncode == 0


def _container_argv(runtime: str, name: str, marker: str) -> list[str]:
    if runtime in ("docker", "podman"):
        return [runtime, "run", "--rm", "--name", name, BUSYBOX, "sleep", marker]
    return [runtime, "exec", f"docker://{BUSYBOX}", "sleep", marker]


def _payload_running(marker: str) -> bool:
    """Is the *payload* up -- not merely the client that will start it?

    Exact match on `sleep <marker>`, because a substring test also matches the
    launcher's own `docker run --rm --name ... sleep <marker>` argv. That
    mistake made this test's readiness gate trip the instant the client was
    spawned, sometimes before the daemon had created the container at all, so
    teardown ran against a container that did not exist yet and the test flaked
    (observed: 1 failure in 6 consecutive runs). It also flattered the fix --
    a `stop=None` control would have "leaked" for the same reason, whatever
    the code did.
    """
    ps = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout
    for line in ps.splitlines():
        parts = line.split()
        # `sleep <marker>` and nothing else -- but matched on the *basename*,
        # because the runtimes disagree on the form: docker's payload shows as
        # `sleep 999501`, apptainer's as `/bin/sleep 999503`. Requiring the
        # bare form made the apptainer gate time out and leak its container.
        if len(parts) == 2 and os.path.basename(parts[0]) == "sleep" and parts[1] == marker:
            return True
    return False


def _container_up(runtime: str, name: str) -> bool:
    """Does the runtime itself say the container is running? The host-side
    `ps` check cannot distinguish "not started yet" from "already gone", and
    for docker/podman the daemon is the only authority on either."""
    if runtime not in ("docker", "podman"):
        return True
    out = subprocess.run([runtime, "ps", "--quiet", "--filter", f"name=^{name}$"], capture_output=True, text=True)
    return bool(out.stdout.strip())


@pytest.mark.parametrize("runtime", ["docker", "podman", "apptainer", "singularity"])
def test_live_interrupt_leaves_no_container_running(runtime, monkeypatch):
    """The regression, end to end, per runtime.

    Skipped where the runtime isn't installed. Worth the wall-clock when it
    does run: docker and podman pass here *only* because of the `--name` +
    `rm -f` path, and would pass a signals-only implementation's unit tests
    while leaking a real container.
    """
    if not _has(runtime):
        pytest.skip(f"{runtime} (or {BUSYBOX}) not available")
    monkeypatch.setattr(_stream, "TERM_GRACE_SECONDS", 2.0)
    monkeypatch.setattr(_stream, "KILL_GRACE_SECONDS", 5.0)

    from shinobi.backends.container import new_container_name

    marker = SLEEP_MARKERS[runtime]
    assert not _payload_running(marker), f"a {marker} payload leaked from an earlier run -- kill it before trusting this test"
    name = new_container_name()
    argv = _container_argv(runtime, name, marker)
    stop = container_stopper(runtime, name)

    # Run it the way a recipe worker does -- on another thread, blocked on the
    # container -- and interrupt from here, which is where a Ctrl-C lands.
    # (Patching `Popen.communicate` to raise would be the shorter route and is
    # a trap: this test shells out to `ps`, so the patch recurses into itself.)
    import threading

    done = threading.Event()

    def _worker():
        try:
            run_streaming(argv, label=runtime, stream=False, stop=stop)
        except BaseException:  # noqa: BLE001,S110 -- teardown is what's asserted
            pass
        finally:
            done.set()

    thread = threading.Thread(target=_worker)
    thread.start()
    try:
        # Both conditions: the payload visible on the host *and* the runtime
        # agreeing the container is up. Either alone leaves the window this
        # test kept falling into.
        for _ in range(300):
            if _payload_running(marker) and _container_up(runtime, name):
                break
            time.sleep(0.1)
        else:
            pytest.fail(f"{runtime}: the container never started")

        assert terminate_all(reason="test") == 1

        for _ in range(100):
            if not _payload_running(marker):
                break
            time.sleep(0.1)
        assert not _payload_running(marker), f"{runtime}: the container survived teardown"
        assert done.wait(30), f"{runtime}: run_streaming never unwound"
    finally:
        # Unconditional, and before the join: a test that fails its readiness
        # gate still has a live container and a worker blocked on it, and
        # leaving those behind poisons every later run of this file (the
        # marker guard above would then fail for the wrong reason).
        terminate_all(reason="test cleanup")
        if runtime in ("docker", "podman"):
            subprocess.run([runtime, "rm", "-f", name], capture_output=True)
        thread.join(timeout=30)
        for _ in range(50):
            if not _payload_running(marker):
                break
            time.sleep(0.1)


@pytest.mark.parametrize("runtime", ["docker", "podman"])
def test_live_container_is_named_so_it_can_be_stopped(runtime):
    """docker/podman get a `--name` for exactly one reason: without a handle
    there is no way to stop a container that is not our descendant."""
    if not _has(runtime):
        pytest.skip(f"{runtime} (or {BUSYBOX}) not available")

    from shinobi.backends.container import DockerBackend, PodmanBackend, new_container_name
    from shinobi.loaders import build_model
    from shinobi.steps.schema import Cab

    backend = (DockerBackend if runtime == "docker" else PodmanBackend)(workdir=os.getcwd(), run_as_host_user=False)
    cab = Cab(name="t", command="true", image=BUSYBOX, inputs_model=build_model("In", {}), outputs_model=build_model("Out", {}))
    argv, _ = backend._wrap(cab, ["true"], {}, container_name=new_container_name())
    assert "--name" in argv
    assert argv[argv.index("--name") + 1].startswith("shinobi-")


def test_apptainer_likes_get_no_stopper():
    """They need no handle: the runtime parent and payload stay in our
    process group, where signalling the group does tear the container down."""
    assert container_stopper("apptainer", "shinobi-x") is None
    assert container_stopper("singularity", "shinobi-x") is None
    assert container_stopper("docker", "shinobi-x") is not None
    assert container_stopper("podman", "shinobi-x") is not None
    assert container_stopper("docker", None) is None
