"""Shared subprocess-running helper for backends that want live stdout/
stderr echo (`native`, `container`, and `steps.pyfunc`'s own inline
container-subprocess call for pysteps) without changing the
`Backend.run()` contract every caller depends on: a blocking call that
returns a complete `BackendRun(returncode, stdout, stderr)`.

`stream=True` adds a side channel (each line echoed to the terminal, via
`click.echo`, as it arrives, prefixed with a caller-supplied label) on top
of that same contract -- it does not change what's captured or returned.

What *is* capped is how much of that output is held in memory. Radio tools
are not shy: a single wsclean or CASA step emits hundreds of MB of
progress chatter, and a `list[str]` of every line of it is held for the
whole run, then again in the `StepResult`, then again in the recipe-level
aggregate. `LineBuffer` keeps the head and the tail of each stream and
elides the middle -- see its docstring for why the middle is the part you
can afford to lose, and for the one class of line it never drops.

`display_label` is the label callers should derive from a step's dotted
cache path -- see its own docstring.

This module is also where a step's work is torn down, because it is where the
*locally-executing* backends launch their processes: native, venv, container
and pystep all arrive here. `run_streaming` never returns while its child is
still alive, and never raises as though an interrupted step had stopped while
anything is left in its process group: if teardown cannot establish that, it
raises `TeardownIncomplete` instead. (An ordinary return leaves whatever the
tool left running to the tool.) `terminate_all` reaches every child of a run
at once -- which is what a Ctrl-C during a parallel recipe needs, since the
KeyboardInterrupt lands only in the main thread while the workers sit
blocked on their own children. See `_teardown` for why signalling a process
group is necessary but, for docker and podman, nowhere near sufficient.

"Stopped" means the whole process group, not just the process we launched: a
tool that obeys SIGTERM can leave behind something it started that does not
(an MPI rank, a backgrounded helper). The group id is recorded at launch,
because once the direct child is reaped its pid tells us nothing (see
`_Child`). An interrupt that lands while the child is being launched is held
until it is registered (see `_DeferredInterrupts`), since one let through in
between would unwind past a child nobody knows to stop.

The slurm backend hands work to a scheduler and polls it (`sbatch`/`sacct`),
so what needs stopping is a job on a cluster, not a child of this process.
Nothing here can signal one: the backend cancels its own job when it is
interrupted, and registers it (`track`) so that a job it could not confirm
stopped is reported like any other step still running.
"""

from __future__ import annotations

import logging
import os
import re
import signal
import subprocess
import threading
import time
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from types import FrameType
from typing import Any, Callable

import click

from shinobi.results import BackendRun

logger = logging.getLogger(__name__)

# How long a child gets to honour SIGTERM before SIGKILL, and how long we
# then wait for the kernel to finish with it. Module-level so tests can
# shorten them; a tool mid-write deserves the first, and the second is
# generous only because an uninterruptible (`D` state) process cannot die
# until its I/O completes no matter what we send.
TERM_GRACE_SECONDS = 10.0
KILL_GRACE_SECONDS = 5.0

# The longest a run waits on its steps before looking up. Python acts on a
# signal only between bytecodes, and relies on the signal breaking the wait to
# get there. One that arrives just before the wait begins breaks nothing, so an
# untimed wait would sit on it until the step ended by itself.
INTERRUPT_POLL_SECONDS = 0.5

# How long an interrupted run waits, once its step is confirmed stopped, for
# the threads reading the step's output to reach the end of it. Normally they
# are there at once: stopping the group closed every write end. A process that
# left the group (a daemon that called `setsid`) can still hold one open, and
# waiting for it would hold the interrupted run hostage to something it never
# promised to stop.
READER_DRAIN_SECONDS = 2.0

# Defaults for how much of a stream to keep. Deliberately generous: the
# point is to survive a tool that emits a progress line per millisecond,
# not to be frugal about a tool that emits a few thousand lines total. At
# ~100 bytes a line these bound a stream at roughly 1 MB, against the
# hundreds of MB an uncapped run can reach.
DEFAULT_HEAD_LINES = 5_000
DEFAULT_TAIL_LINES = 5_000

# The ceiling on retained *wrangler-matching* lines, deliberately independent
# of the two above. Derived from them (as this first was) it collapses to zero
# exactly when an operator sets both ends to 0 -- a configuration the docs
# bless as "hold nothing" -- and the lines that carry a step's output values
# would go with the chatter. Head and tail bound how much *context* is kept;
# this bounds how much *result* is, which is a different question and deserves
# its own answer.
DEFAULT_KEEP_MATCHED_LINES = 5_000

# The limits in force for this process, seeded from the defaults and
# replaced once per CLI invocation by `set_capture_limits`. Module state
# rather than a `run_streaming` argument because the alternative is
# threading two ints through `Backend.run()` -- a protocol five backends
# implement -- to reach a value that is the same for every step of a run.
# Dispatch resolves `AppConfig` once and workers never call `load()`, so
# reading config here instead is not an option either.
_head_limit = DEFAULT_HEAD_LINES
_tail_limit = DEFAULT_TAIL_LINES


def set_capture_limits(head: int, tail: int) -> None:
    """Set how many lines of each stream `run_streaming` retains, from
    `AppConfig.log.capture_head_lines` / `capture_tail_lines`.

    Called by the CLI alongside `logsetup.setup_file_logging`. A library
    caller that never calls it gets the module defaults.
    """
    global _head_limit, _tail_limit
    _head_limit = max(0, head)
    _tail_limit = max(0, tail)


# Descriptors every tool started here keeps open; see `children_inherit`.
_inherited_fds: tuple[int, ...] = ()


@contextmanager
def children_inherit(fd: int) -> Iterator[None]:
    """Have every tool `run_streaming` starts inherit `fd`, in this process.

    For a lock that must stay held while a tool runs, even one that outlives
    this process: the kernel drops it only with the last copy of `fd`. Process
    state for the same reason as the capture limits above.
    """
    global _inherited_fds
    previous, _inherited_fds = _inherited_fds, (fd,)
    try:
        yield
    finally:
        _inherited_fds = previous


def display_label(cache_path: str) -> str:
    """A step's dotted cache path as shown to a human, i.e. without its root
    scope name.

    The cache path is rooted at the top-level scope (`myrecipe.stepA.stepB`)
    because that is what keys the cache manifest, and it must stay that way.
    But the root segment is the *same on every line of a run*, and this
    prefix is repeated once per line of forwarded tool output -- so in a log
    it is pure column width. A 36-character root (caracal generates
    `caracal_pipeline_<sha256[:16]>` to keep two pipeline configs from
    colliding in one cache dir) pushed real content off the right of an
    80-column terminal entirely.

    A path with no dot is a step run outside any recipe: there is no root to
    drop, and it is returned unchanged.
    """
    root, dot, rest = cache_path.partition(".")
    return rest if dot else cache_path


@dataclass
class RuntimeStop:
    """How to stop work ninja cannot signal, and how to tell whether it
    worked.

    Both halves are required, and the second is not decoration. `docker rm
    -f` on a container that does not exist *yet* exits 0 -- so a teardown
    racing container creation gets a success it has not earned, the daemon
    goes on to start the container, and `--rm` being daemon-side means
    killing the client leaves it running. Measured: with a cold daemon that
    window is wide enough to leak a real container. `running()` is what turns
    "we asked" into "it is gone", and it is why `stop()` is retried rather
    than called once.

    `running()` must raise when it could not find out, never guess: `False`
    is taken as confirmation, and the workspace is deleted on the strength of
    it. `container` is the name to look for in the runtime, for the message
    about a container that could not be confirmed gone.
    """

    stop: Callable[[], None]
    running: Callable[[], bool]
    container: str | None = None


@dataclass
class _Child:
    """A live subprocess and everything needed to make it stop.

    `pgid` is taken when this is built, which must be while `proc` is still
    unreaped: `_pgid_of` will not look a reaped pid up, because the number may
    already belong to someone else. The group id, unlike the pid, stays ours
    for as long as the group has a member -- the kernel does not hand out a
    number still in use as a group id -- and that is exactly the case where it
    is needed: the tool obeyed SIGTERM and was reaped, and what it started did
    not and was not. Asked for *after* reaping, there is no group to find, and
    nothing left behind would ever be sent SIGKILL.

    Once the group has been seen empty that guarantee is gone, and its id may
    be handed to an unrelated process. `group_gone` records that it was, and
    nothing signals the group again.
    """

    proc: subprocess.Popen
    label: str
    # For a container that is not our descendant (docker/podman); None where
    # signalling the process group is enough (apptainer-likes, native, venv).
    runtime_stop: RuntimeStop | None
    # None when there is no group we may signal (see `_pgid_of`).
    pgid: int | None = field(init=False, default=None)
    group_gone: bool = field(init=False, default=False)
    # When `_group_alive` last scanned `/proc` for this child's group.
    scanned_at: float = field(init=False, default=float("-inf"))
    # When the child was first sent SIGTERM, which starts its one grace period
    # (see `_send_term`); None until then.
    term_sent_at: float | None = field(init=False, default=None)
    # Whether the log already says the runtime could not be asked about the
    # container. `_stopped` is polled, and would repeat it at every look.
    told_cannot_ask: bool = field(init=False, default=False)

    def __post_init__(self) -> None:
        self.pgid = _pgid_of(self.proc)


@dataclass(eq=False)
class RemoteWork:
    """Work a backend handed to something else to run, such as a Slurm job.

    `running()` raises when it could not find out, as `RuntimeStop.running`
    does and for the same reason.
    """

    label: str
    running: Callable[[], bool]


_LIVE: dict[int, _Child] = {}
# Re-entrant because the SIGTERM handler takes it, via `terminate_all`, on the
# main thread -- which may already hold it: a signal landing in
# `run_streaming`'s `finally` while it drops its child from `_LIVE` would
# otherwise have the handler wait forever on its own thread. Every section it
# guards leaves `_LIVE` consistent between statements, so a handler running
# inside one sees a state it can act on.
_LIVE_LOCK = threading.RLock()
# Children a teardown was asked for and has not confirmed stopped, by `id`.
# Not the same as `_LIVE`: a container can outlive its killed client, and the
# worker waiting on that client then returns and drops the child from `_LIVE`.
# Entered before the teardown rather than when it fails, so an interrupt that
# cuts one short leaves the child here. Touched only by single dict operations
# and never under a lock, because the signal handler runs on the main thread
# and would wait forever for a lock that thread already holds.
_UNCONFIRMED: dict[int, _Child] = {}
# Work running somewhere else for a step of this process, by `id` (see
# `track`). Single dict operations and no lock, as for `_UNCONFIRMED`.
_ELSEWHERE: dict[int, RemoteWork] = {}
# Set the moment teardown is *asked for*, not when it finishes: a second
# Ctrl-C arrives while the first teardown is still waiting out a SIGTERM
# grace, and that is precisely when the user wants the escalation. Set at the
# end, the flag could only ever be read by a teardown that no longer needed
# it. It skips the wait for a polite stop,
# never the one that confirms a kill (see `_teardown`).
_IMPATIENT = threading.Event()
# How many times teardown has been asked for. Only the transition past the
# first matters (see `terminate_all`); it is reset with `_IMPATIENT` when a
# fresh burst of work starts, so that in a long-lived process -- a notebook, a
# library caller -- one interrupted run does not permanently strip the
# SIGTERM grace from every run after it.
_TERMINATE_CALLS = 0
# The same count, never reset (see `termination_count`).
_TERMINATIONS = 0
# On a thread working for a recipe, `_TERMINATIONS` as it was when the
# outermost recipe started (see `run_for`). Unset on every other thread.
_WORKING_FOR = threading.local()


# Where the Linux process table is read; a module constant so tests can point
# it at fake stat files instead of having to stage a multi-threaded zombie.
# It must be the `/proc` of our own pid namespace, as a normal mount is: a
# foreign one answers for numbers that mean something else here.
_PROC = "/proc"

# How often a wait may scan `/proc` for a group that only zombies are holding
# up (see `_only_zombies`). A scan reads one file per process on the machine:
# a few milliseconds on a workstation, far more on a busy login node, and a
# wait polls every 50 ms. The last look of every wait still scans.
ZOMBIE_SCAN_SECONDS = 0.5


def _group_alive(child: _Child, *, throttle: bool = False, scan: bool = True) -> bool:
    """Is anything still running in the child's process group?

    Signal 0 is the standard existence probe. `PermissionError` means the
    group is there but no longer ours to signal, which for our purpose is
    still "alive": we have not established that the work stopped.

    The probe answers for whatever group holds the number now, so first rule
    out that it is someone else's. Once our child -- the group's leader, its
    pid the group's id -- is reaped, no process of ours has that number, and
    the kernel does not hand out a number still in use as a group id. So a
    process (or thread, which shares the numbering) with that number means
    our group emptied and the number was handed on. Where `/proc` cannot show
    that, as under `hidepid` for another user's process, the probe is all
    there is.

    A group whose every member has exited but not been reaped still answers
    the probe, and would never stop answering it where nobody reaps them:
    ninja as PID 1 of a container without an init inherits every orphan and
    reaps none. Such a group is doing no work, so `_only_zombies` lets it
    count as gone rather than have teardown report a stopped step as running.
    With `throttle`, that scan is skipped if this child had one within
    `ZOMBIE_SCAN_SECONDS`; the answer is then "alive", which a later look
    corrects. Without `scan` it is not made at all, for a caller that only
    needs to know whether the id is still ours. A scan that finds no live
    member but cannot vouch for the group is followed by a second probe,
    since the group may have emptied while it ran.

    An empty group is recorded on `child` (see `_Child`), and from then on is
    never probed again.
    """
    if child.pgid is None or child.group_gone:
        return False
    if child.proc.returncode is not None and child.pgid == child.proc.pid and os.path.exists(os.path.join(_PROC, str(child.pgid))):
        child.group_gone = True
        return False
    try:
        os.killpg(child.pgid, 0)
    except ProcessLookupError:
        child.group_gone = True
        return False
    except PermissionError:
        return True
    now = time.monotonic()
    if not scan or (throttle and now - child.scanned_at < ZOMBIE_SCAN_SECONDS):
        return True
    child.scanned_at = now
    if _only_zombies(child.pgid):
        child.group_gone = True
        return False
    # The scan finds no members at all in a group that has just emptied.
    try:
        os.killpg(child.pgid, 0)
    except ProcessLookupError:
        child.group_gone = True
        return False
    except PermissionError:
        pass
    return True


def _parse_stat(stat: bytes) -> tuple[str, int, int] | None:
    """`(state, process group, thread count)` from a `/proc/<pid>/stat` line,
    or `None` if it is not one.

    The command name is the second field, in parentheses, and may itself
    contain spaces and parentheses -- a process can name itself `a) (b` -- so
    the fields are counted from the *last* `)`, not split from the start.
    """
    _, paren, rest = stat.rpartition(b")")
    fields = rest.split()
    # After the name: state, ppid, pgrp, ... and num_threads 18th.
    if not paren or len(fields) < 18:
        return None
    try:
        return fields[0].decode("ascii"), int(fields[2]), int(fields[17])
    except (UnicodeDecodeError, ValueError):
        return None


def _proc_shows_everyone() -> bool:
    """Is `_PROC` mounted without `hidepid`, so that it lists every process?

    With `hidepid` it lists only our own, and a member of our group that runs
    as another user -- a setuid program the tool started -- is invisible to
    `_only_zombies` while our zombies keep the group answering. Read from the
    last mount at `_PROC` in `<_PROC>/self/mountinfo`, the one on top; `False`
    when that cannot be read or has no such mount, since then nothing says
    the listing is complete.
    """
    mount = None
    try:
        with open(os.path.join(_PROC, "self", "mountinfo"), encoding="utf-8", errors="replace") as fh:
            for line in fh:
                fields = line.split()
                # mount ID, parent ID, major:minor, root, mount point, ...,
                # "-", fs type, source, super options.
                if len(fields) > 4 and fields[4] == _PROC and "-" in fields:
                    mount = fields
    except OSError:
        return False
    if mount is None:
        return False
    tail = mount[mount.index("-") + 1 :]
    options = tail[2].split(",") if len(tail) > 2 else []
    return all(option.partition("=")[2] in ("0", "off") for option in options if option.startswith("hidepid="))


# How many times `_only_zombies` lists `/proc` before giving up on a group
# that keeps turning up new members.
_ZOMBIE_SCAN_ROUNDS = 10


def _only_zombies(pgid: int) -> bool:
    """Has every member of this process group exited, though not been reaped?

    Linux only, through `/proc`; `False` -- "not shown to be dead" -- wherever
    that cannot be read or parsed, may be hiding processes (`hidepid`), or
    when no member is found at all, so the caller falls back to the probe it
    already has. A member counts as dead only in state Z or X *and* with a
    single thread: the thread-group leader of a process shows Z as soon as its
    main thread exits, while its other threads may still be running.

    One listing is not enough. A member alive when `/proc` was listed can
    start another -- a SIGTERM trap that launches a cleanup, say -- and exit
    before its own entry is read, which then shows Z while the new member was
    never listed. So `/proc` is listed again, and the entries not seen before
    are read, until a round turns up no new member of the group. That is
    enough: every member seen was dead when read, and the dead start nothing,
    so a member missed by the last listing would need a parent that was
    itself never seen -- which, alive at that listing, would have been in it
    as a new member. New processes elsewhere on the machine add no round,
    only new members of this group do; a group that keeps producing them for
    `_ZOMBIE_SCAN_ROUNDS` rounds is not vouched for.
    """
    if not _proc_shows_everyone():
        return False
    seen: set[str] = set()
    members = 0
    for _ in range(_ZOMBIE_SCAN_ROUNDS):
        try:
            names = os.listdir(_PROC)
        except OSError:
            return False
        new_members = 0
        for name in names:
            if not name.isdigit() or name in seen:
                continue
            seen.add(name)
            try:
                with open(os.path.join(_PROC, name, "stat"), "rb") as fh:
                    parsed = _parse_stat(fh.read())
            except (FileNotFoundError, ProcessLookupError):
                continue  # exited since the listing
            except OSError:
                return False  # cannot see it, so cannot vouch for it
            if parsed is None:
                return False  # might be a member; cannot vouch for it
            if parsed[1] != pgid:
                continue
            state, _, threads = parsed
            if state not in ("Z", "X") or threads != 1:
                return False
            new_members += 1
        if not new_members:
            return members > 0
        members += new_members
    return False


def _signal_group(child: _Child, sig: int) -> None:
    """Send `sig` to the child's whole process group, falling back to the
    child alone where there is no group to signal (non-POSIX, or a child
    that shares ours).

    A group already seen empty is not signalled at all, not even through the
    fallback: its id may now be someone else's, and the child was a member,
    so it has exited too.

    Once the child is reaped nothing pins the id any more, so the group is
    looked at again right before it is signalled. The last look may be some
    time ago: `_try_runtime_stop` runs in between and can take seconds, and a
    group that emptied meanwhile may have had its id handed on. While the
    child is unreaped it is still a member, and the id cannot be reused.
    """
    if child.pgid is not None:
        if child.group_gone:
            return
        # Throttled: what matters here is whether the id is still ours, which
        # the zombie scan does not decide, and signalling zombies is harmless.
        if child.proc.returncode is not None and not _group_alive(child, throttle=True):
            return
        try:
            os.killpg(child.pgid, sig)
            return
        except ProcessLookupError:
            child.group_gone = True
            return
        except OSError:
            pass
    try:
        child.proc.send_signal(sig)
    except (ProcessLookupError, OSError):
        pass


def _stopped(child: _Child, *, throttle: bool = False) -> bool:
    """Has everything this child stands for actually stopped?

    Three questions, not one. The direct child must be reaped; its process
    group must be empty (reaping what we launched says nothing about what it
    left behind -- the group recorded at launch is asked, see `_Child`); and,
    where the work lives in a container we cannot signal, the runtime must
    agree the container is gone. Dropping the third is how a teardown that
    raced container creation reports success over a running container.

    `throttle` is passed on to `_group_alive`, for a caller that polls.
    """
    if child.proc.poll() is None or _group_alive(child, throttle=throttle):
        return False
    if child.runtime_stop is not None:
        try:
            return not child.runtime_stop.running()
        except Exception as exc:  # cannot ask -> cannot claim it stopped
            if not child.told_cannot_ask:
                child.told_cannot_ask = True
                logger.warning("teardown: could not ask the runtime whether %s's container is gone: %s", child.label, exc)
            return False
    return True


def _wait_stopped(child: _Child, seconds: float, *, full: bool = False) -> bool:
    """Poll `_stopped` until it holds or `seconds` elapse.

    Never lets `KeyboardInterrupt` out: a second Ctrl-C escaping this wait
    would unwind the whole teardown loop, abandoning every child not yet
    reached. It means "stop waiting" instead, and the caller escalates. That
    includes one landing inside `_stopped` itself, which a `/proc` scan makes
    a real target: the wait skips to its last look, and a last look that is
    interrupted is taken again rather than read as "not stopped".

    With `full`, an interrupt is recorded the same way but does not cut the
    wait short. That is for confirming a kill: there is nothing left to
    escalate to, and stopping early only reports a process the kernel has not
    finished with yet as one that could not be stopped.

    The polls in between are throttled (see `_group_alive`); the last look is
    not, so a wait never ends on a skipped scan.
    """
    deadline: float | None = None
    while True:
        try:
            if deadline is None:
                deadline = time.monotonic() + seconds
            last = time.monotonic() >= deadline
            if _stopped(child, throttle=not last):
                return True
            if last:
                return False
            time.sleep(0.05)
        except KeyboardInterrupt:
            _IMPATIENT.set()
            if not full:
                deadline = float("-inf")


def _pgid_of(proc: subprocess.Popen) -> int | None:
    """The child's process group, or `None` when there is none we may signal.

    Returns `None` for our *own* group as well: a child that failed to get
    its own session shares ours, and `killpg` there would take ninja -- and
    the user's whole shell job -- down with the step.

    Called once, when the `_Child` is built, and not again: it has to see the
    child unreaped, and teardown is exactly when it no longer is.
    """
    if proc.returncode is not None:
        # Already reaped. Its pid may since have been recycled onto an
        # unrelated process, and signalling that would be an unforced error.
        return None
    try:
        pgid = os.getpgid(proc.pid)
    except (ProcessLookupError, OSError, AttributeError):
        return None
    try:
        return None if pgid == os.getpgid(0) else pgid
    except (OSError, AttributeError):  # non-POSIX: no groups to compare
        return None


def _try_runtime_stop(child: _Child) -> bool:
    """Ask the runtime to stop the container. Returns whether the ask itself
    succeeded -- not whether the container is gone, which only
    `RuntimeStop.running` can answer."""
    if child.runtime_stop is None:
        return True
    try:
        child.runtime_stop.stop()
    except Exception as exc:
        logger.warning("teardown: stopping %s's container failed: %s", child.label, exc)
        return False
    return True


def _teardown(child: _Child) -> bool:
    """Stop a child and everything it started, and do not come back until
    that is a fact -- or report that it is beyond us.

    The order is deliberate and was arrived at empirically, per runtime:

    * **docker and podman**: the container is not a descendant of the client
      at all -- containerd-shim (root-owned, own session) or conmon supervises
      it. Signalling the client, its group, or anything else we can reach does
      **nothing**; the container keeps running. `RuntimeStop` (`<engine> rm
      -f`) is the only thing that stops it, which is why it goes first -- and
      why it is *repeated* at every rung rather than called once. `rm -f` on a
      container the daemon has not created yet exits 0, and a teardown that
      believed that exit code would leave the container running behind it.
    * **apptainer and singularity**: the runtime parent and the payload are in
      our process group, and killing the group does tear the container down --
      including a payload that ignores SIGINT and SIGTERM, which SIGINT alone
      demonstrably does not (a casacore call sits in C for minutes without
      Python ever running its handler, and the runtime parent then reparents
      to init and outlives the run).
    * **native and venv**: the plain case, where the group is the tool and
      whatever it forked.

    Returns:
        Whether the work is confirmed stopped. `False` is not advisory: the
        caller's workspace cleanup runs next, and deleting files out from
        under a process still writing them is the failure this whole path
        exists to prevent -- so a `False` here must suppress that cleanup.
    """
    _UNCONFIRMED[id(child)] = child
    _try_runtime_stop(child)
    # A moment for the runtime's stop to take -- unless the child has had
    # SIGTERM already (from `terminate_all`, or a teardown an interrupt cut
    # short), in which case the SIGTERM rung's wait below is that moment.
    if _wait_stopped(child, 0.5 if child.term_sent_at is None else 0.0):
        _UNCONFIRMED.pop(id(child), None)
        return True

    # Impatience (a second interrupt) skips the SIGTERM grace, which only
    # waits for the tool to stop by itself. It never skips the SIGKILL grace:
    # a killed process takes a moment to die and an orphan a moment to be
    # reaped, and a single look before then would report a step that is gone
    # a moment later as one that could not be stopped -- exit 1, workspace
    # kept. That wait ends as soon as the step is stopped, so a kill that
    # works costs nothing, and a further interrupt does not end it either.
    #
    # The SIGTERM grace is counted from the child's *first* SIGTERM, not from
    # this rung's: `terminate_all` sends every child one before tearing any
    # down, and a fresh grace each would stop N steps that ignore SIGTERM in
    # N graces rather than one.
    for kill in (False, True):
        # Re-ask the runtime each time round: the container may only have come
        # into existence since the last attempt (see the docstring).
        _try_runtime_stop(child)
        if kill:
            logger.info("teardown: %s did not stop on SIGTERM -- killing", child.label)
            _signal_group(child, getattr(signal, "SIGKILL", signal.SIGTERM))
            wait = KILL_GRACE_SECONDS
        else:
            _send_term(child)
            wait = 0.0 if _IMPATIENT.is_set() else max(0.0, child.term_sent_at + TERM_GRACE_SECONDS - time.monotonic())
        if _wait_stopped(child, wait, full=kill):
            _UNCONFIRMED.pop(id(child), None)
            return True

    what, check = _left_running(child)
    logger.error(
        "teardown: %s (%s) did NOT stop -- most likely blocked in uninterruptible I/O, or a container "
        "runtime that will not release it. Its workspace is being left as-is: deleting files a live process "
        "is still writing does not stop the writer, it just makes the result silently incomplete. "
        "Check %s before re-running.",
        child.label,
        what,
        check,
    )
    return False


def _send_term(child: _Child) -> None:
    """SIGTERM the child's group, starting its grace period if this is the
    first time. A repeat -- a second sweep, a restarted teardown -- does not
    start it again."""
    _signal_group(child, signal.SIGTERM)
    if child.term_sent_at is None:
        child.term_sent_at = time.monotonic()


def _left_running(child: _Child) -> tuple[str, str]:
    """What of a child that could not be stopped is still there, and how to
    look for it (a phrase, with any command already quoted, that points at the
    container runtime too wherever one is involved).

    Not always the pid we launched: when that exited and was reaped, the pid
    names nothing (or someone else). What is left is then the rest of its
    process group or, once that is gone too, a container the runtime has not
    confirmed gone -- which no pid of ours leads to. Not confirmed, rather
    than reported running: `_stopped` counts a runtime it could not ask (a
    hung daemon timing out `ps`, or a `ps` that fails) as not stopped.

    Both halves come from one look at the child: a worker polling it may mark
    its group gone at any moment, and a message assembled from two looks
    could name the group yet drop the runtime.
    """
    reaped, group_gone, in_a_container = child.proc.returncode is not None, child.pgid is None or child.group_gone, child.runtime_stop is not None
    name = child.runtime_stop.container if in_a_container else None
    runtime_too = (" and your container runtime" + (f" for {name}" if name else "")) if in_a_container else ""
    if reaped and not group_gone:
        return f"process group {child.pgid}, whose leader has exited", f"`pgrep -g {child.pgid}`{runtime_too}"
    if reaped and in_a_container:
        container = f"its container {name}" if name else "its container"
        return f"{container}, which the runtime has not confirmed gone", "your container runtime's `ps`"
    return f"pid {child.proc.pid}", f"`ps -p {child.proc.pid}`{runtime_too}"


def terminate_all(*, reason: str = "interrupted") -> int:
    """Tear down every child currently running under this process.

    The entry point for an interrupt: a `KeyboardInterrupt` is delivered to
    the main thread only, but a recipe's steps run on worker threads that are
    each blocked on a child of their own and will never see it. Without this,
    Ctrl-C during a parallel recipe stops the scheduler and leaves every
    in-flight container running.

    Signals go to every child *first*, and only then does anyone wait. Waiting
    out one child's full ladder before touching the next made Ctrl-C take
    `n * (TERM_GRACE + KILL_GRACE)` to respond across a wide recipe -- long
    enough that the user reasonably hits Ctrl-C again, which is the case that
    used to abandon the remainder. Sending first is only half of it: each
    child's SIGTERM grace is counted from this sweep, not from when its turn
    comes (see `_teardown`), so the children are torn down one by one but
    wait out a single grace between them. Calling this again does not restart
    that grace.

    Returns:
        How many children this was asked to stop (not how many complied --
        see `_teardown`'s return, which is logged per child).
    """
    global _TERMINATE_CALLS, _TERMINATIONS
    with _LIVE_LOCK:
        children = list(_LIVE.values())
        # A second request means the user asked twice: skip the SIGTERM grace
        # from here on. Counted under the lock and *before* any waiting, so it
        # is set by the time the first call's ladder reads it.
        _TERMINATE_CALLS += 1
        _TERMINATIONS += 1
        if _TERMINATE_CALLS > 1:
            _IMPATIENT.set()
    if not children:
        return 0
    # All of them now: an interrupt during one's teardown skips the rest.
    _UNCONFIRMED.update({id(child): child for child in children})
    logger.warning("%s -- stopping %d running step(s)", reason, len(children))
    for child in children:
        _try_runtime_stop(child)
        _send_term(child)
    # One at a time, but each counts its SIGTERM grace from the sweep above,
    # so by the time the first is through it, the rest are too.
    for child in children:
        _teardown(child)
    return len(children)


def termination_count() -> int:
    """How many times `terminate_all` was called in this process.

    It stops every child, so a run during which this changed was interrupted.
    On a worker thread nothing else shows that: the step it killed looks like
    one that ended by itself.
    """
    return _TERMINATIONS


class RunStopped(KeyboardInterrupt):
    """An interrupt that follows from a `terminate_all`, and so must not cause
    another: that would count as the user asking twice.

    Raised on a worker thread instead of starting work for a run that has been
    told to stop, or instead of the result of work that was stopped (see
    `refuse_if_stopped`); and on the main thread by the SIGTERM and SIGHUP
    handler, which has stopped everything by then. A `KeyboardInterrupt`,
    because that is what the unwinding of a run expects.
    """


def run_start() -> int:
    """`termination_count()` when the run this thread works for started.

    For a recipe about to start, which may be nested in one that has been told
    to stop since: taking the count afresh would make it look untouched.
    """
    return getattr(_WORKING_FOR, "start", _TERMINATIONS)


def run_for(start: int, function: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
    """Call `function` as part of the run that began at `start` (a
    `run_start()`), unless that run has been told to stop.

    What a recipe submits to its pool. `terminate_all` reaches the children
    that exist when it is called, and a worker still preparing a step has none
    yet. Knowing which run it works for is how the worker finds out before it
    starts one. The mark belongs to this thread: a thread the step's own code
    starts does not carry it.
    """
    outer = getattr(_WORKING_FOR, "start", None)
    _WORKING_FOR.start = start
    try:
        refuse_if_stopped()
        return function(*args, **kwargs)
    finally:
        if outer is None:
            del _WORKING_FOR.start
        else:
            _WORKING_FOR.start = outer


def refuse_if_stopped() -> None:
    """Raise `RunStopped` if the run this thread works for was told to stop.

    Called before anything that starts work, and before what a stopped child
    left is taken for a result. That means every recipe under way in this
    process, on whichever thread: `terminate_all` stops them all. Never raises on a thread that is
    not a recipe's worker: the main thread gets the interrupt itself.
    """
    if run_start() != _TERMINATIONS:
        raise RunStopped("the run was interrupted")


def stop_on_interrupt(reason: str) -> Callable[..., bool]:
    """An `ExitStack` exit callback that stops the work of an interrupted
    recipe before anyone waits for it to finish.

    An interrupt is delivered to the *main* thread only. Every worker is
    parked inside its own `run_streaming`, blocked on a child that knows
    nothing about it -- so whatever joins those threads would wait on
    containers nobody has told to stop. Push this *after* everything that
    waits for the workers, so that it runs before them (callbacks are LIFO).

    One sweep is enough. It stops the children that exist, and a worker that
    has yet to start one either sees that the run was stopped and does not, or
    stops it itself (see `run_streaming`).
    """

    def unwind(exc_type: type[BaseException] | None, exc: BaseException | None, tb: object) -> bool:
        if exc_type is not None and issubclass(exc_type, (KeyboardInterrupt, SystemExit)) and not issubclass(exc_type, RunStopped):
            terminate_all(reason=reason)
        return False  # never suppress; this is a hook, not a handler

    return unwind


def track(work: RemoteWork) -> None:
    """Have `still_running` report `work` until it is `untrack`ed: once it has
    ended by itself, or is confirmed stopped.

    For a backend whose work is not a child of this process. Stopping it is up
    to the backend, which hears of the interrupt from `refuse_if_stopped` on a
    recipe's worker and as a `KeyboardInterrupt` on the main thread, and which
    may cut its wait short once `_IMPATIENT` is set.
    """
    global _TERMINATE_CALLS
    _ELSEWHERE[id(work)] = work
    with _LIVE_LOCK:
        if not _LIVE and run_start() == _TERMINATIONS:
            # A fresh burst of work, as in `run_streaming`.
            _TERMINATE_CALLS = 0
            _IMPATIENT.clear()


def untrack(work: RemoteWork) -> None:
    _ELSEWHERE.pop(id(work), None)


def _maybe_running(work: RemoteWork) -> bool:
    try:
        return work.running()
    except Exception as exc:  # noqa: BLE001 -- not known to have stopped
        logger.warning("could not find out whether %s is still running: %s", work.label, exc)
        return True


def still_running() -> list[str]:
    """Labels of the children not confirmed stopped since `forget_unconfirmed`,
    and of the work still tracked elsewhere (see `track`).

    For the caller of `terminate_all` that has to say whether an interrupt
    worked: a recipe's steps run on worker threads, so one that could not be
    stopped raises nothing on the main thread. Each child is asked about
    again, and gets a moment because one just killed takes one to be reaped.
    """
    children = {**_UNCONFIRMED, **{id(child): child for child in list(_LIVE.values())}}
    left = [child.label for child in children.values() if not _wait_stopped(child, 0.5)]
    return left + [work.label for work in list(_ELSEWHERE.values()) if _maybe_running(work)]


def forget_unconfirmed() -> None:
    """Start a run's `still_running` afresh, so that a child an earlier run in
    this process left running is not reported as this one's.

    Called by the CLI at the start of a run. Not done when `_LIVE` empties, as
    `_IMPATIENT` is: that also happens between the steps of one run.
    """
    _UNCONFIRMED.clear()
    _ELSEWHERE.clear()


def install_signal_handlers() -> None:
    """Make SIGTERM and SIGHUP tear the run down, the way Ctrl-C does.

    Necessary *because* children now get their own session. Before that they
    shared ninja's process group -- the terminal's foreground group -- so a
    dropped ssh connection (SIGHUP) or a plain `kill <ninja-pid>` reached the
    tool as a side effect of reaching ninja. Isolating the child took that
    away: without these handlers ninja would die instantly, unwind nothing,
    and leave the container running, which is worse than what it replaced.

    SIGINT is deliberately not handled here: Python's default already raises
    `KeyboardInterrupt`, which the run paths catch and turn into teardown.
    Only the main thread may install handlers, so this is a no-op elsewhere
    (a library caller on a worker thread keeps whatever its host installed).

    `run_streaming` holds back all three for the few statements that launch
    and register a child on the main thread, then runs the handler installed
    here (or whichever is current) once that child can be found and stopped;
    see `_DeferredInterrupts`.
    """
    if threading.current_thread() is not threading.main_thread():
        return

    def _handler(signum, _frame):
        name = signal.Signals(signum).name
        terminate_all(reason=f"received {name}")
        # Re-raise as the interrupt the run paths already understand, so the
        # rest of the unwind (workspace cleanup, reservations, the snapshot
        # guard) is the same one Ctrl-C gets. That it is a `RunStopped` keeps
        # the unwind from repeating the sweep above.
        raise RunStopped(f"{name} received")

    for signame in ("SIGTERM", "SIGHUP"):
        sig = getattr(signal, signame, None)
        if sig is None:  # non-POSIX
            continue
        try:
            signal.signal(sig, _handler)
        except (ValueError, OSError):  # not the main thread, or not permitted
            pass


def elision_marker(count: int) -> str:
    """The single line standing in for `count` dropped lines.

    Deliberately unlike any tool's own output, and deliberately *not*
    silent: a truncated log that doesn't say it was truncated sends the
    next reader hunting for a step that looks like it stopped mid-run.
    """
    return f"... [shinobi] {count} line{'s' if count != 1 else ''} elided ..."


class LineBuffer:
    """A bounded, order-preserving record of one stream's lines.

    Keeps the first `head_max` lines and the last `tail_max`, which between
    them hold what output is actually read for: a tool's banner, its
    resolved parameters and its early failures live at the top; its result,
    its summary and the traceback that killed it live at the bottom. What
    gets dropped is the progress chatter in between -- the major/minor
    cycle counters and per-channel percentages that are only ever read as
    they scroll past, which `stream=True` has already echoed live.

    `keep_matching` is the exception that keeps truncation from changing a
    run's *results* rather than just its readability. A cab's wranglers
    (`shinobi.wranglers`) pull structured outputs out of console lines by
    regex, and dispatch applies them to the text this buffer returns -- so a
    dropped line that a wrangler would have matched silently costs an
    output value. Lines matching any `keep_matching` pattern are therefore
    retained wherever they occur, in position -- including when `head_max`
    and `tail_max` are both 0, since "hold no context" is not a request to
    lose output values. Backends pass their cab's wrangler patterns; a tool
    whose wranglers match nearly every line degrades to `keep_max` retained
    matches (`DEFAULT_KEEP_MATCHED_LINES` unless the caller says otherwise)
    and elides beyond that, which is reported like any other drop.

    Not thread-safe: one buffer belongs to one pump thread.
    """

    def __init__(
        self,
        *,
        head_max: int = DEFAULT_HEAD_LINES,
        tail_max: int = DEFAULT_TAIL_LINES,
        keep_matching: tuple[str, ...] = (),
        keep_max: int | None = None,
    ) -> None:
        self._head_max = max(0, head_max)
        self._tail_max = max(0, tail_max)
        # A wrangler pattern that doesn't compile is the cab author's bug
        # and `apply_wranglers` will raise on it soon enough with a better
        # message than a pump thread can give. Retention is best-effort:
        # skip it here rather than kill the thread reading the process.
        self._keep: list[re.Pattern[str]] = []
        for pattern in keep_matching:
            try:
                self._keep.append(re.compile(pattern))
            except re.error:
                continue
        self._keep_max = DEFAULT_KEEP_MATCHED_LINES if keep_max is None else max(0, keep_max)

        self._head: list[tuple[int, str]] = []
        self._tail: deque[tuple[int, str]] = deque(maxlen=self._tail_max) if self._tail_max else deque(maxlen=1)
        self._matched: list[tuple[int, str]] = []
        self._count = 0
        self._matches_dropped = False

    def append(self, line: str) -> None:
        index = self._count
        self._count += 1
        if index < self._head_max:
            self._head.append((index, line))
            return
        # Checked before the tail, not after: a line the tail will evict
        # later still has to be retained now, because eviction is silent.
        if self._keep and any(pattern.search(line) for pattern in self._keep):
            if len(self._matched) < self._keep_max:
                self._matched.append((index, line))
            else:
                self._matches_dropped = True
        if self._tail_max:
            self._tail.append((index, line))

    @property
    def total(self) -> int:
        """Every line seen, including those dropped."""
        return self._count

    def _retained(self) -> list[tuple[int, str]]:
        seen: dict[int, str] = {}
        for index, line in (*self._head, *self._matched, *(self._tail if self._tail_max else ())):
            seen[index] = line
        return sorted(seen.items())

    @property
    def dropped(self) -> int:
        """How many lines this buffer saw but will not return."""
        return self._count - len(self._retained())

    @property
    def matches_dropped(self) -> bool:
        """True when `keep_max` was hit, i.e. a line matching a caller's
        keep pattern was dropped anyway. The one drop that can change a
        run's outputs rather than just its readability.
        """
        return self._matches_dropped

    def text(self) -> str:
        """The retained lines, in order, with each run of dropped lines
        replaced by a single `elision_marker`.

        Line terminators are preserved as they arrived, so an uncapped
        stream returns byte-for-byte what it was given.
        """
        retained = self._retained()
        if not retained:
            return "" if not self._count else elision_marker(self._count) + "\n"
        out: list[str] = []
        expected = 0
        for index, line in retained:
            if index > expected:
                out.append(elision_marker(index - expected) + "\n")
            out.append(line)
            expected = index + 1
        if self._count > expected:
            out.append(elision_marker(self._count - expected) + "\n")
        return "".join(out)


def _pump(stream, sink: LineBuffer, *, label: str, err: bool, echo: bool, mute: threading.Event | None = None) -> None:
    """Read `stream` to its end into `sink`, echoing each line if `echo`.

    `mute` stops the echo, not the reading: it is set when `run_streaming`
    gives up on this reader and returns without it. Reading on keeps the pipe
    from filling under whoever still writes to it, but a daemon thread writing
    to the console while the interpreter shuts down can abort the process --
    and with it the exit status that says whether the run stopped cleanly.
    The check and the echo are not one step, so a line already being echoed
    when `mute` is set can still appear; nothing after it does.
    """
    for line in iter(stream.readline, ""):
        sink.append(line)
        if echo and not (mute is not None and mute.is_set()):
            click.echo(f"[{label}] {line.rstrip()}", err=err)
    stream.close()


# The signals whose handlers end a run (see `install_signal_handlers`).
_INTERRUPTS = tuple(sig for sig in (getattr(signal, name, None) for name in ("SIGINT", "SIGTERM", "SIGHUP")) if sig is not None)


# How many times `_DeferredInterrupts._restore` tries each handler before it
# gives up on it. Each retry needs another exception during the last attempt,
# so a few is plenty for interrupts and still ends a persistent error.
_RESTORE_ATTEMPTS = 5


class _DeferredInterrupts:
    """Hold back the run-ending signals over a block, then act on them.

    For the launch in `run_streaming`. A Python signal handler can raise
    between any two statements, and one that raised after `Popen` had started
    the child but before the child was registered would unwind past it: not in
    `_LIVE` for `terminate_all`, not yet known to the `except` that tears it
    down. Moving the launch into the `try` is not enough on its own: there
    remains the instant between `Popen` returning and its result being
    assigned, which no ordering of statements can close. Holding the signals
    over the launch is what closes it.

    While active, each Python handler for SIGINT, SIGTERM and SIGHUP is
    replaced by one that only records the signal. On exit the originals are put
    back, then each signal recorded is handed to its original handler, once,
    in the order it first arrived; the first to raise ends that, as it would
    have ended the block. By then the child is registered, so the handler's
    `KeyboardInterrupt` lands in the `try` with a child to stop. That holds
    when the block failed as well: a signal held over a launch that raised is
    still delivered, and its interrupt carries the launch's error as context.
    So it does when entering is itself interrupted part way, by a signal not
    yet wrapped: there is no child yet, but a held SIGTERM's handler still
    reaches every other child of the run.

    Holding interrupts has a price: while `Popen` runs, nothing interrupts
    it. A launch that hangs -- an `exec` on a hung filesystem -- cannot be
    interrupted until it returns or fails.

    Only Python-level handlers are wrapped. `SIG_DFL` and `SIG_IGN` are left
    alone -- deferring them would mean emulating them -- as is a handler
    installed from C, which `signal` cannot call. The CLI installs Python
    handlers for SIGTERM and SIGHUP, and SIGINT has Python's own unless it was
    started ignored; a library caller that left SIGTERM at `SIG_DFL` gets no
    deferral for it.

    Handlers belong to the main thread, which is also the only one they
    interrupt, so elsewhere this does nothing at all: a worker's launch is not
    interrupted by them in the first place. Its child, between `Popen` and
    registration, is just as invisible to a `terminate_all` the main thread
    runs meanwhile, which `run_streaming` deals with by looking, as it
    registers the child, whether there has been one.
    """

    def __init__(self) -> None:
        self._active = False
        self._saved: dict[int, Callable[[int, FrameType | None], Any]] = {}
        # Signal -> the frame it interrupted, in arrival order (dicts keep it).
        self._seen: dict[int, FrameType | None] = {}

    def __enter__(self) -> _DeferredInterrupts:
        if threading.current_thread() is not threading.main_thread():
            return self
        # Active before the first swap, so a signal arriving mid-way is
        # recorded by whichever wrapper is already in place.
        self._active = True
        try:
            for sig in _INTERRUPTS:
                previous = signal.getsignal(sig)
                if not callable(previous):
                    continue
                # Saved before the swap: a signal the new wrapper records and a
                # failure straight after must still find its handler in
                # `_finish`.
                self._saved[sig] = previous
                try:
                    signal.signal(sig, self._recorder(previous))
                except (ValueError, OSError):
                    del self._saved[sig]
        except BaseException:
            # A signal not yet wrapped raised in here: `__exit__` will not run,
            # so undo what was done, and hand on what the wrapped ones held
            # meanwhile, just as `__exit__` would.
            self._finish()
            raise
        return self

    def _recorder(self, previous: Callable[[int, FrameType | None], Any]) -> Callable[[int, FrameType | None], Any]:
        def record(signum: int, frame: FrameType | None) -> Any:
            if not self._active:
                # Between deactivation and restoration, or a copy of this
                # wrapper someone saved: behave as what it replaced.
                return previous(signum, frame)
            self._seen.setdefault(signum, frame)
            return None

        return record

    def _restore(self) -> None:
        """Put every saved handler back, even if a handler raises meanwhile.

        Once inactive, a signal reaching a wrapper not yet replaced is handed
        to the handler it stands in for, which may raise in the middle of this
        loop. A restore that is interrupted is done again -- `signal.signal`
        can be repeated -- and the first such exception is raised once every
        handler is back, rather than leave the rest wrapped.

        The retries are bounded, so an error that is `signal.signal`'s own and
        would recur every time cannot spin here; it is raised like the rest.
        A wrapper left in place by that is harmless: inactive, it hands every
        signal to the handler it replaced.
        """
        self._active = False
        raised: BaseException | None = None
        for sig, previous in self._saved.items():
            for _ in range(_RESTORE_ATTEMPTS):
                try:
                    signal.signal(sig, previous)
                    break
                except BaseException as exc:  # noqa: BLE001 -- re-raised below
                    raised = raised or exc
        if raised is not None:
            raise raised

    def __exit__(self, *exc_info: object) -> bool:
        self._finish()
        return False

    def _finish(self) -> None:
        """Put the handlers back, then hand each held signal to its own.

        What was held is handed on even if restoring raised -- an interrupt
        that arrived meanwhile, or `signal.signal` failing for good. Dropping
        a held SIGTERM would skip its handler's `terminate_all`, which reaches
        every other child of the run. An interrupt raised by the replay then
        supersedes the restore's error, which it carries as context.
        """
        try:
            self._restore()
        finally:
            seen, self._seen = self._seen, {}
            for signum, frame in seen.items():
                handler = self._saved.get(signum)
                if handler is not None:  # always, as `__enter__` orders it
                    handler(signum, frame)


def _drain_readers(threads: list[threading.Thread], label: str) -> None:
    """Give the output readers of a step just stopped a moment to finish.

    Called only once teardown has confirmed the step stopped, so the output's
    end is normally already there; this keeps its last lines in the result.
    It is not waited for indefinitely (`READER_DRAIN_SECONDS`): a process
    outside the step's process group can still hold the output open, and it
    was never this run's to stop. A further interrupt ends the wait early.
    """
    deadline = time.monotonic() + READER_DRAIN_SECONDS
    try:
        for thread in threads:
            if thread.is_alive():
                thread.join(max(0.0, deadline - time.monotonic()))
    except KeyboardInterrupt:
        return
    if any(thread.is_alive() for thread in threads):
        logger.warning("%s: its output is still held open by a process outside its process group; not waiting for it", label)


class TeardownIncomplete(BaseException):
    """Raised out of `run_streaming` when an interrupted child could not be
    confirmed stopped.

    A `BaseException`, deliberately: it must not be swallowed by the
    `except Exception` handlers that turn a step's failure into a tidy error
    message, because the thing it reports is that *the tool is still running*
    and nothing downstream may tidy up around it. It carries the interrupt it
    replaces as `__cause__`.
    """


def exception_chain(exc: BaseException) -> Iterator[BaseException]:
    """`exc` and everything that led to it, by cause or by context -- which
    `raise ... from None` hides but keeps.
    """
    pending: list[BaseException | None] = [exc]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        yield current
        seen.add(id(current))
        pending += [current.__context__, current.__cause__]


def exception_behind(exc: BaseException, kind: type[BaseException] | tuple[type[BaseException], ...]) -> BaseException | None:
    """The first `kind` in `exception_chain(exc)`."""
    return next((one for one in exception_chain(exc) if isinstance(one, kind)), None)


def run_streaming(
    argv: list[str],
    *,
    label: str,
    stream: bool,
    stop: RuntimeStop | None = None,
    keep_matching: tuple[str, ...] = (),
    head_lines: int | None = None,
    tail_lines: int | None = None,
    **popen_kwargs: Any,
) -> BackendRun:
    """Run `argv`, returning a `BackendRun` whose stdout/stderr are the
    captured output, capped at `head_lines` + `tail_lines` per stream.

    `stream=True` additionally echoes each line (prefixed `"[{label}] "`) to
    the terminal as it arrives. That echo is a side channel, not a buffer: a
    chatty tool still scrolls past in full whatever the caps say.

    Both modes run through `subprocess.Popen` with one reader thread per
    stream. `stream=False` used to be a plain
    `subprocess.run(capture_output=True)`, which holds the whole of stdout in
    memory with no ceiling -- the very thing being capped here, so it could
    not stay.

    Either way the child gets **its own session** (`start_new_session`), and
    is torn down before this function propagates an exception. (It returns
    only once the child has exited by itself; whatever the tool left running
    in its group then is the tool's business and is not stopped.) Both halves
    are load-bearing:

    * Its own session means the terminal's Ctrl-C no longer goes to the tool
      and to ninja simultaneously. That race is not theoretical -- SIGINT
      reaching a payload that does not handle it leaves the payload running
      and the container runtime waiting on it, while ninja unwinds and starts
      deleting the very directories that payload has open.
    * Tearing down first makes "the child is dead" a fact the caller can rely
      on, which is what lets `steps.pyfunc` keep using a plain
      `TemporaryDirectory` for the runner's I/O directory: by the time the
      `with` block exits, there is nothing left to pull the rug from under.
      Where that fact cannot be established, `TeardownIncomplete` says so
      instead of letting the unwind proceed on a false premise.

    On that path "the child" is its whole process group: what the tool
    started is stopped with it, even after the tool itself has exited. An
    interrupt that arrives while the child is being launched on the main
    thread is held until it is registered, then acted on (see
    `_DeferredInterrupts`). Only signals with a Python-level handler are held,
    which the CLI arranges; and while `Popen` itself runs, none interrupts it,
    so a launch that hangs is not interruptible until it returns. On a recipe's
    worker thread, which no signal interrupts, nothing is launched once the run
    has been told to stop, and a child whose launch was already under way is
    torn down as soon as it is registered.

    Once an interrupted child is confirmed stopped, its output is read to the
    end for at most `READER_DRAIN_SECONDS` more; a process that left its
    group and still holds that output open is warned about, not waited for,
    and what it writes is no longer echoed (beyond, at most, a line already
    being echoed at that moment).

    Args:
        argv: The command to run.
        label: Prefix for streamed output lines, and the name used in
            teardown diagnostics.
        stream: Whether to echo output live as it arrives.
        stop: How to stop, and check, work ninja cannot signal. Container
            backends whose containers are not our descendants (docker,
            podman) pass one; nothing else needs to.
        keep_matching: The cab's wrangler patterns. Lines matching them are
            never elided (see `LineBuffer`). Pass `()` where output is not
            wrangled.
        head_lines: Lines kept from the start of each stream. `None` takes
            the process-wide limit set by `set_capture_limits`.
        tail_lines: Lines kept from the end of each stream, likewise.
        **popen_kwargs: Forwarded to `subprocess.Popen` (`cwd`, `env`, ...).

    Returns:
        The completed `BackendRun`.

    Raises:
        TeardownIncomplete: If the run was interrupted and the child could
            not be confirmed stopped. Replaces the original interrupt (kept
            as `__cause__`) so that no caller unwinding past this point
            treats the workspace as safe to clean up.
        RunStopped: On a recipe's worker thread, if the run was told to stop
            before the child had exited, even if it then exited 0. Nothing is
            left running.
    """
    head = _head_limit if head_lines is None else head_lines
    tail = _tail_limit if tail_lines is None else tail_lines
    global _TERMINATE_CALLS

    def _buffer() -> LineBuffer:
        return LineBuffer(head_max=head, tail_max=tail, keep_matching=keep_matching)

    out_buf, err_buf = _buffer(), _buffer()
    # Set when this run returns without its readers (see `_pump`).
    mute = threading.Event()
    proc: subprocess.Popen | None = None
    child: _Child | None = None
    threads: list[threading.Thread] = []
    try:
        refuse_if_stopped()
        # Launched and registered inside the `try`, with interrupts held until
        # both are done: an interrupt in between would leave the child
        # running behind a run that reports it stopped.
        with _DeferredInterrupts():
            proc = subprocess.Popen(
                argv,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                # POSIX only; on anything else the child stays in our group and
                # teardown falls back to signalling the process itself.
                start_new_session=os.name == "posix",
                pass_fds=_inherited_fds,
                **popen_kwargs,
            )
            child = _Child(proc=proc, label=label, runtime_stop=stop)
            with _LIVE_LOCK:
                # `terminate_all` counts itself and lists the children under
                # this lock, so a child it did not list is one that finds the
                # count changed here, and nothing falls between the two. That
                # child has existed for an instant, so it does not matter that
                # `_IMPATIENT` may already be set and cost it the SIGTERM
                # grace -- but it must not count as a fresh burst of work.
                _LIVE[proc.pid] = child
                refuse_if_stopped()
                if len(_LIVE) == 1:
                    # A fresh burst of work: whatever happened to the last one,
                    # this run starts entitled to the full grace period again.
                    _TERMINATE_CALLS = 0
                    _IMPATIENT.clear()
        # Daemons, so that output held open by something teardown does not
        # own (see `_drain_readers`) cannot keep the interpreter from exiting.
        threads = [
            threading.Thread(target=_pump, args=(proc.stdout, out_buf), kwargs={"label": label, "err": False, "echo": stream, "mute": mute}, daemon=True),
            threading.Thread(target=_pump, args=(proc.stderr, err_buf), kwargs={"label": label, "err": True, "echo": stream, "mute": mute}, daemon=True),
        ]
        for t in threads:
            t.start()
        for t in threads:
            while t.is_alive():
                t.join(INTERRUPT_POLL_SECONDS)
        # Timed for a second reason: an untimed `wait` holds the lock `poll`
        # needs, so a teardown run by the signal handler meanwhile would never
        # see the child stop.
        returncode = None
        while returncode is None:
            try:
                returncode = proc.wait(INTERRUPT_POLL_SECONDS)
            except subprocess.TimeoutExpired:
                pass
        # Look at the group once now the child is reaped, so that if it is
        # empty a `terminate_all` racing this return finds it recorded as such
        # and does not signal an id that may have been handed on. Whether only
        # zombies are left does not matter for that, so no `/proc` scan.
        _group_alive(child, scan=False)
        # A tool can answer SIGTERM by exiting 0 with half its output written.
        # Only the worker knows it was told to stop, and returning that as a
        # success would have it cached. `terminate_all` counts itself before
        # it signals anyone, so this cannot miss one it stopped; a step that
        # finished by itself just then is given up with the rest of the run.
        refuse_if_stopped()
        return BackendRun(
            returncode=returncode,
            stdout=out_buf.text(),
            stderr=err_buf.text(),
            stdout_dropped=out_buf.dropped,
            stderr_dropped=err_buf.dropped,
            wrangler_lines_dropped=out_buf.matches_dropped or err_buf.matches_dropped,
        )
    except BaseException as exc:
        # BaseException, not Exception: KeyboardInterrupt is the case this
        # exists for, and it is not an Exception.
        if proc is None:
            # Nothing was started: `Popen` itself failed, or an interrupt
            # arrived before the launch began.
            raise
        if child is None:
            child = _Child(proc=proc, label=label, runtime_stop=stop)
        while True:
            try:
                stopped = _teardown(child)
                break
            except KeyboardInterrupt:
                # A further interrupt, outside the sleeps that absorb one. It
                # must not abandon the child half torn down, so start over --
                # impatiently, as the waits would have, and without the SIGTERM
                # grace already spent (see `_teardown`).
                _IMPATIENT.set()
                continue
        if not stopped:
            mute.set()
            what, check = _left_running(child)
            raise TeardownIncomplete(f"'{label}' could not be stopped ({what}; check {check}); leaving its workspace untouched. See the log above.") from exc
        _drain_readers(threads, label)
        # Whatever has not finished by now is left behind.
        mute.set()
        raise
    finally:
        if proc is not None:
            with _LIVE_LOCK:
                # Only this run's own entry: once the child is reaped its pid
                # can be reused by another worker's new child, whose entry
                # this must not drop from under `terminate_all`.
                if child is not None and _LIVE.get(proc.pid) is child:
                    del _LIVE[proc.pid]
            # A pipe whose reader never started is ours to close: an interrupt
            # replayed as the launch ends arrives before the readers exist.
            # One a reader has is the reader's, and it may still be reading.
            for pipe, reader in zip((proc.stdout, proc.stderr), threads or (None, None)):
                if pipe is not None and (reader is None or reader.ident is None):
                    pipe.close()
