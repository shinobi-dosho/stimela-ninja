"""Tests for cancelling a detached `--remote` run (`shinobi.offload.ssh.cancel_ssh`).

Most of these run the real launch and cancel shell text against real local
processes: `_ssh` is replaced by a local `bash -c`. What has to be shown is
which processes get signalled, and a mocked host cannot show that.
"""

from __future__ import annotations

import dataclasses
import os
import re
import select
import shlex
import shutil
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from click.testing import CliRunner

from shinobi.cli import main
from shinobi.exceptions import BackendError
from shinobi.offload import ssh, tracking
from shinobi.offload.ssh import WRAPPER_VERSION, RemoteSpec, cancel_command, cancel_ssh, launch_remote
from shinobi.offload.tracking import FINISHED, REQUESTED, STOPPED, CancelResult, Launch

# Some of these run ninja in a process of its own.
pytestmark = pytest.mark.usefixtures("child_home")

ID = "0b7c2f1e-5d8a-4c1b-9e3f-2a6d4b8c1e07"
OTHER = "11111111-2222-4333-8444-555555555555"
TOKEN = f": shinobi-launch={ID}; "
MARKER = "SHINOBI_CANCEL_TEST"

real_processes = pytest.mark.skipif(
    not (os.path.exists("/proc/self/cmdline") and hasattr(os, "pidfd_open") and shutil.which("setsid")),
    reason="needs /proc, pidfds and setsid",
)


# --- real processes -----------------------------------------------------------


def _wait_for(condition, what: str, timeout: float = 30.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if value := condition():
            return value
        time.sleep(0.02)
    pytest.fail(f"timed out waiting for {what}")


def _stat(pid: int) -> list[str] | None:
    """`/proc/<pid>/stat` from the state field on, or None if there is no such process."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rpartition(") ")[2].split()
    except (FileNotFoundError, ProcessLookupError):
        return None


def _alive(pid: int) -> bool:
    stat = _stat(pid)
    return stat is not None and stat[0] not in "ZX"


class _Processes:
    """Every process a test starts, told apart from all others by a marker in
    the environment they inherit, so none can outlive the test and nothing
    else can be signalled.
    """

    def __init__(self, marker: str):
        self.marker = f"{MARKER}={marker}".encode()
        self.children: list[subprocess.Popen] = []

    def spawn(self, argv: list[str], **kwargs) -> subprocess.Popen:
        proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **kwargs)
        self.children.append(proc)
        return proc

    def _ours(self, pid: int) -> bool:
        try:
            return self.marker in Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
        except OSError:
            return False

    def live(self) -> dict[int, str]:
        """Command name by pid of every live process the test started."""
        found = {}
        for entry in Path("/proc").iterdir():
            if entry.name.isdigit() and int(entry.name) != os.getpid() and self._ours(int(entry.name)) and _alive(int(entry.name)):
                try:
                    found[int(entry.name)] = (entry / "comm").read_text().strip()
                except OSError:
                    continue
        return found

    def sleeper(self, *, pgid: int | None = None) -> int | None:
        """The pid of a started `sleep`, the stand-in for a run's work."""
        for pid, name in self.live().items():
            if name == "sleep" and (pgid is None or (stat := _stat(pid)) and int(stat[2]) == pgid):
                return pid
        return None

    def kill(self) -> None:
        deadline = time.monotonic() + 30
        while live := self.live():
            for pid in live:
                try:
                    fd = os.pidfd_open(pid)
                except ProcessLookupError:
                    continue
                try:
                    # Checked again now the pidfd pins which process this is.
                    if self._ours(pid):
                        signal.pidfd_send_signal(fd, signal.SIGKILL)
                        select.select([fd], [], [], 5)
                except ProcessLookupError:
                    pass
                finally:
                    os.close(fd)
            assert time.monotonic() < deadline, f"could not stop {live}"
        for child in self.children:
            child.wait(timeout=10)


@pytest.fixture
def processes(monkeypatch, tmp_path):
    monkeypatch.setenv(MARKER, str(tmp_path))
    started = _Processes(str(tmp_path))
    yield started
    started.kill()


@pytest.fixture
def local_host(monkeypatch, processes):
    """Run what would go to the remote host in a local shell instead."""
    monkeypatch.setattr(ssh, "_ssh", lambda host, command: subprocess.run(["bash", "-c", command], capture_output=True, text=True, timeout=60))
    return processes


def _handle(pid: object, work: Path | str = "/nowhere", **extra) -> dict:
    return {
        "engine": "ssh",
        "host": "host",
        "path": str(work),
        "pid": str(pid),
        "log_file": "l.log",
        "exit_file": "e.exit",
        "launch_id": ID,
        "wrapper_version": WRAPPER_VERSION,
        **extra,
    }


def _script(path: Path, body: str) -> str:
    path.write_text(f"#!/bin/sh\n{body}\n")
    path.chmod(0o755)
    return str(path)


def _launch(work: Path, launcher: list[str], target: str = "target", argv: list[str] | None = None) -> dict:
    return dataclasses.asdict(launch_remote(RemoteSpec("host", str(work)), target, argv or [], venv="off", launcher=launcher, launch_id=ID))


def _wrapper_text(monkeypatch, work: Path, launcher: list[str]) -> str:
    """The `bash -c` text `launch_remote` detaches, for a test that has to be
    the wrapper's parent.
    """
    sent = []
    with monkeypatch.context() as patch:
        patch.setattr(ssh, "_ssh", lambda host, command: (sent.append(command), subprocess.CompletedProcess([], 0, "2\n", ""))[1])
        _launch(work, launcher)
    words = shlex.split(sent[0])
    start = words.index("setsid")
    assert words[start : start + 6] == ["setsid", "env", "-u", "POSIXLY_CORRECT", "bash", "-c"]
    return words[start + 6]


NINJA = "from shinobi.cli import main; main()"

TARGETS = """
from pathlib import Path

from pydantic import BaseModel

from shinobi.steps import Cab


class In(BaseModel):
    out: Path


class Out(BaseModel):
    out: Path


tool = Cab(name="tool", command=str(Path(__file__).with_name("tool.sh")), inputs_model=In, outputs_model=Out)
"""


def _launch_ninja(work: Path, processes: _Processes, *, tool: str) -> tuple[dict, int]:
    """Launch a real `ninja run` of a step running `tool`; its handle and the
    tool's pid once the tool has started.
    """
    (work / "targets.py").write_text(TARGETS)
    _script(work / "tool.sh", tool)
    handle = _launch(work, [sys.executable, "-c", NINJA, "--log-file", "ninja.log", "run"], "targets.py:tool", ["--static-target-only", "--out", str(work / "product.txt")])
    log, exit_file = work / handle["log_file"], work / handle["exit_file"]
    found = _wait_for(lambda: re.search(r"tool-pid=(\d+)$", log.read_text(), re.MULTILINE) or exit_file.exists(), "the tool to start", 60)
    assert found is not True, f"ninja exited early: {log.read_text()}"
    return handle, int(found.group(1))


@real_processes
def test_cancelling_a_real_ninja_run_stops_its_tool_and_releases_the_workspace(local_host, tmp_path):
    from shinobi.ownership import inspect_workspace

    work = tmp_path / "work"
    work.mkdir()
    handle, tool = _launch_ninja(work, local_host, tool='echo "tool-pid=$$"\nexec sleep 600')
    path = tracking.publish_handle(tmp_path, {**handle, "engine": "ssh", "name": "targets.tool"})
    assert _alive(tool) and os.getsid(tool) != int(handle["pid"])
    assert inspect_workspace(work) is not None

    launch = tracking.find("targets.tool", tmp_path, unique=True)
    assert tracking.cancel(launch) == CancelResult(STOPPED, 130)

    assert not _alive(tool)
    assert inspect_workspace(work) is None
    assert not local_host.live()
    state = tracking.probe_ssh(handle)
    assert (state.state, state.exit_code) == (tracking.FINISHED, 130)

    before = path.read_bytes()
    assert tracking.cancel(launch) == CancelResult(STOPPED, 130)
    assert path.read_bytes() == before


@real_processes
def test_cancelling_a_run_still_importing_its_target_is_a_clean_stop(local_host, tmp_path):
    (tmp_path / "targets.py").write_text("import time\nprint('importing', flush=True)\ntime.sleep(600)\n")
    handle = _launch(tmp_path, [sys.executable, "-c", NINJA, "run"], "targets.py:tool", ["--static-target-only"])
    log = tmp_path / handle["log_file"]
    _wait_for(lambda: "importing" in log.read_text(), "the target's import to start")
    assert cancel_ssh(handle, launch_id=ID) == CancelResult(STOPPED, 130)
    assert log.read_text() == "importing\n'targets.py:tool' interrupted\n"
    assert not local_host.live()


@real_processes
def test_a_second_cancel_cuts_short_the_grace_of_a_tool_that_ignores_sigterm(local_host, tmp_path):
    handle, tool = _launch_ninja(tmp_path, local_host, tool="trap '' TERM\necho \"tool-pid=$$\"\nexec sleep 600")
    assert cancel_ssh(handle, launch_id=ID, wait=0) == CancelResult(REQUESTED)
    _wait_for(lambda: "received SIGTERM" in (tmp_path / "ninja.log").read_text(), "ninja to begin its teardown")
    assert _alive(tool)

    begun = time.monotonic()
    assert cancel_ssh(handle, launch_id=ID) == CancelResult(STOPPED, 130)
    assert not _alive(tool)
    # The first cancel alone gives the tool ten seconds.
    assert time.monotonic() - begun < 8


@real_processes
def test_a_launcher_that_does_not_handle_sigterm_still_leaves_an_exit_status(local_host, tmp_path):
    """The wrapper survives the group signal to record 143; without its trap
    the run would end with no exit file and read as UNKNOWN.
    """
    work = tmp_path / "it's a run"
    work.mkdir()
    handle = _launch(work, [_script(work / "tool", "exec sleep 600")])
    _wait_for(local_host.sleeper, "the launcher to start")
    assert cancel_ssh(handle, launch_id=ID) == CancelResult(STOPPED, 143)
    assert not local_host.live()


def _launch_lingering(work: Path, code: int) -> tuple[dict, Path]:
    """Launch a run that notes each signal in `signals` and exits `code` only
    once the returned file exists.
    """
    release = work / "release"
    body = f"trap 'echo got >> signals' TERM\n: > ready\nuntil [ -e {release.name} ]; do sleep 0.05; done\nexit {code}"
    handle = _launch(work, [_script(work / "tool", body)])
    _wait_for((work / "ready").exists, "the launcher to start")
    return handle, release


def _recorded(work: Path, handle: dict) -> str:
    """What the run's exit file holds, once it holds something."""
    exit_file = work / handle["exit_file"]
    return _wait_for(lambda: exit_file.exists() and exit_file.read_text(), "the exit status")


@real_processes
def test_cancel_reports_a_request_until_the_run_records_an_exit_status(local_host, tmp_path):
    handle, release = _launch_lingering(tmp_path, 130)
    assert cancel_ssh(handle, launch_id=ID, wait=0) == CancelResult(REQUESTED)
    _wait_for((tmp_path / "signals").exists, "the launcher to be signalled")
    assert cancel_ssh(handle, launch_id=ID, wait=1) == CancelResult(REQUESTED)
    release.touch()
    assert _recorded(tmp_path, handle) == f"130 {ID} signalled\n"
    assert cancel_ssh(handle, launch_id=ID) == CancelResult(STOPPED, 130)


@real_processes
def test_a_retry_still_reports_a_run_that_may_have_left_a_step_running(local_host, tmp_path):
    """A caller that did not wait learns how the run ended only by asking again."""
    handle, release = _launch_lingering(tmp_path, 1)
    tracking.publish_handle(tmp_path, {**handle, "engine": "ssh", "name": "pipe"})

    def cancel(*options):
        return CliRunner().invoke(main, ["cancel", ID, "--workdir", str(tmp_path), *options])

    assert cancel("--wait", "0").exit_code == 0
    _wait_for((tmp_path / "signals").exists, "the launcher to be signalled")
    release.touch()
    _recorded(tmp_path, handle)
    for _ in range(2):
        again = cancel()
        assert again.exit_code == 1
        assert "ended with exit 1 after it was signalled" in again.output and "a step may still be running" in again.output


@real_processes
def test_a_run_that_failed_by_itself_is_reported_finished(local_host, tmp_path):
    handle, release = _launch_lingering(tmp_path, 1)
    release.touch()
    assert _recorded(tmp_path, handle) == f"1 {ID}\n"
    assert cancel_ssh(handle, launch_id=ID) == CancelResult(FINISHED, 1)


@real_processes
def test_the_wrapper_leaves_nothing_behind_and_lends_the_launcher_nothing(local_host, tmp_path):
    handle = _launch(tmp_path, [_script(tmp_path / "tool", "ls /proc/$$/fd > fds\nsleep 600 & echo $! > left")])
    _recorded(tmp_path, handle)
    assert "9" not in (tmp_path / "fds").read_text().split()
    left = int((tmp_path / "left").read_text())
    # What the launcher left running does not keep the wrapper's listener alive.
    _wait_for(lambda: list(local_host.live()) == [left], "the wrapper and its listener to exit")


@real_processes
@pytest.mark.parametrize(
    "launcher, code, logged",
    [
        (["tool", "run"], 0, "args=run target --a b c FROM_VENV=1"),
        (["env", "X=7", "tool"], 0, "X=7"),
        (["env", "RC=3", "tool"], 3, ""),
        (["self-kill"], 137, ""),
    ],
)
def test_the_wrapper_records_the_launchers_own_exit_status(local_host, tmp_path, launcher, code, logged):
    bin_dir = tmp_path / "venv" / "bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / "activate").write_text(f"export PATH='{bin_dir}':\"$PATH\" FROM_VENV=1\n")
    _script(bin_dir / "tool", 'echo "args=$* FROM_VENV=$FROM_VENV X=$X"\nexit ${RC:-0}')
    _script(bin_dir / "self-kill", "kill -9 $$")

    handle = launch_remote(RemoteSpec("host", str(tmp_path)), "target", ["--a", "b c"], launcher=launcher)
    assert _recorded(tmp_path, dataclasses.asdict(handle)) == f"{code} {handle.launch_id}\n"
    assert logged in (tmp_path / handle.log_file).read_text()
    state = tracking.probe_ssh(dataclasses.asdict(handle))
    assert (state.state, state.exit_code) == (tracking.FINISHED, code)
    assert state.finished_at == int((tmp_path / handle.exit_file).stat().st_mtime)


@real_processes
@pytest.mark.parametrize(
    "launcher",
    [
        ["no-such-launcher"],
        ["./not-executable"],
        ["-c", "tool"],
        # The documented exception: an `exec`ed launcher must be an executable.
        ["X=7", "tool"],
    ],
)
def test_launch_remote_refuses_unresolvable_launchers_before_detaching(local_host, tmp_path, launcher):
    bin_dir = tmp_path / "venv" / "bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / "activate").write_text(f"export PATH='{bin_dir}':\"$PATH\" FROM_VENV=1\n")
    _script(bin_dir / "tool", "exit 0")
    (tmp_path / "not-executable").write_text("#!/bin/sh\n")

    with pytest.raises(BackendError, match="not found in remote environment"):
        launch_remote(RemoteSpec("host", str(tmp_path)), "target", ["--a", "b c"], launcher=launcher)
    assert list(tmp_path.glob("*.log")) == []
    assert list(tmp_path.glob("*.exit")) == []


@real_processes
@pytest.mark.parametrize(
    "launcher, code, logged",
    [
        (["no-such-launcher"], 127, "not found"),
        (["./not-executable"], 126, "Permission denied"),
        (["-c", "tool"], 127, "not found"),
        (["X=7", "tool"], 127, "not found"),
    ],
)
def test_the_wrapper_records_exec_failure_if_launcher_fails_after_preflight(monkeypatch, local_host, tmp_path, launcher, code, logged):
    bin_dir = tmp_path / "venv" / "bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / "activate").write_text(f"export PATH='{bin_dir}':\"$PATH\" FROM_VENV=1\n")
    _script(bin_dir / "tool", "exit 0")
    (tmp_path / "not-executable").write_text("#!/bin/sh\n")

    sent: list[str] = []
    with monkeypatch.context() as patch:
        patch.setattr(ssh, "_ssh", lambda host, command: (sent.append(command), subprocess.CompletedProcess([], 0, "2\n", ""))[1])
        handle = launch_remote(RemoteSpec("host", str(tmp_path)), "target", ["--a", "b c"], launcher=launcher, launch_id=ID)

    words = shlex.split(sent[0])
    wrapped = words[words.index("setsid") + 6]
    log_path = tmp_path / handle.log_file
    with log_path.open("wb") as log:
        subprocess.run(["env", "-u", "POSIXLY_CORRECT", "bash", "-c", wrapped], stdout=log, stderr=subprocess.STDOUT, check=False)

    assert _recorded(tmp_path, dataclasses.asdict(handle)) == f"{code} {handle.launch_id}\n"
    assert logged in log_path.read_text()
    state = tracking.probe_ssh(dataclasses.asdict(handle))
    assert (state.state, state.exit_code) == (tracking.FINISHED, code)
    assert state.finished_at == int((tmp_path / handle.exit_file).stat().st_mtime)


_WORK = "sleep 600; :"
_WRAPPER = "trap : TERM; (exec sleep 600); echo $? > /dev/null"
_LEADER = {"start_new_session": True}

# Processes that are not this launch's wrapper, or not yet, with the reason given.
_NOT_THE_WRAPPER = {
    "id elsewhere in the text": (["bash", "-c", f"{_WORK} {TOKEN}"], _LEADER, "as this launch"),
    "space before the token": (["bash", "-c", f" {TOKEN}{_WRAPPER}"], _LEADER, "as this launch"),
    "token as a later argument": (["bash", "-c", _WORK, TOKEN], _LEADER, "as this launch"),
    "token as a script's argument": (["bash", "SCRIPT", TOKEN], _LEADER, "as this launch"),
    "another shell": (["sh", "-c", f"{TOKEN}{_WRAPPER}"], _LEADER, "as this launch"),
    "login shell": (["bash", "--noprofile", "-lc", f"{TOKEN}{_WRAPPER}"], _LEADER, "as this launch"),
    "another launch": (["bash", "-c", f": shinobi-launch={OTHER}; {_WRAPPER}"], _LEADER, "as this launch"),
    "a wrapper without a token": (["bash", "-c", _WRAPPER], _LEADER, "as this launch"),
    "the cancel command itself": (["bash", "-c", f"{_WORK} {cancel_command('2', ID, '/x', 0)}"], _LEADER, "as this launch"),
    "no trap installed yet": (["bash", "-c", f"{TOKEN}{_WORK} {_WRAPPER}"], _LEADER, "to handle SIGTERM"),
    "not a group leader": (["bash", "-c", f"{TOKEN}{_WRAPPER}"], {}, "to lead its own process group and session"),
    "a group leader in another session": (["bash", "-c", f"{TOKEN}{_WRAPPER}"], {"process_group": 0}, "to lead its own process group and session"),
}


@real_processes
@pytest.mark.parametrize("case", _NOT_THE_WRAPPER)
def test_a_process_that_is_not_verified_as_the_wrapper_is_never_signalled(local_host, tmp_path, case):
    argv, options, reason = _NOT_THE_WRAPPER[case]
    script = _script(tmp_path / "script", _WRAPPER)
    argv = [script if word == "SCRIPT" else word for word in argv]
    target = local_host.spawn(argv, **options)
    _wait_for(local_host.sleeper, "the target to start")
    before = local_host.live()

    with pytest.raises(BackendError, match=f"could not be confirmed {reason}.*Nothing was signalled"):
        cancel_ssh(_handle(target.pid, tmp_path), launch_id=ID, wait=0)
    assert local_host.live() == before


@real_processes
def test_a_subshell_sharing_the_wrappers_argv_is_not_signalled(local_host, tmp_path):
    wrapper = local_host.spawn(["bash", "-c", f"{TOKEN}trap : TERM; (trap : TERM; {_WORK}); :"], start_new_session=True)
    sleeper = _wait_for(local_host.sleeper, "the subshell to start its work")
    subshell = int(_stat(sleeper)[1])
    assert subshell != wrapper.pid
    assert Path(f"/proc/{subshell}/cmdline").read_bytes() == Path(f"/proc/{wrapper.pid}/cmdline").read_bytes()
    before = local_host.live()

    with pytest.raises(BackendError, match="to lead its own process group and session.*Nothing was signalled"):
        cancel_ssh(_handle(subshell, tmp_path), launch_id=ID, wait=0)
    assert local_host.live() == before


@real_processes
def test_another_users_process_is_refused_by_its_owner(local_host, tmp_path):
    """Only the refusal can be shown: without root nobody can start a process
    of another user's that would pass every other check.
    """

    def owned_by_another(pid: int) -> bool:
        try:
            return Path(f"/proc/{pid}").stat().st_uid != os.geteuid()
        except OSError:  # it exited during the scan
            return False

    # The lowest pid is the likeliest to outlive the test.
    foreign = next(filter(owned_by_another, sorted(int(entry.name) for entry in Path("/proc").iterdir() if entry.name.isdigit() and entry.name != "1")), None)
    if foreign is None:
        pytest.skip("no other user's process is visible")
    with pytest.raises(BackendError, match="to belong to the user you log in as.*Nothing was signalled"):
        cancel_ssh(_handle(foreign, tmp_path), launch_id=ID, wait=0)


@real_processes
def test_a_missing_process_is_reported_gone(local_host, tmp_path):
    # Above any pid the kernel hands out.
    with pytest.raises(BackendError, match="no process 2147483647 was found.*Nothing was signalled"):
        cancel_ssh(_handle(2**31 - 1, tmp_path), launch_id=ID, wait=0)


@real_processes
def test_a_killed_wrapper_is_reported_and_its_group_left_alone(monkeypatch, local_host, tmp_path):
    text = _wrapper_text(monkeypatch, tmp_path, [_script(tmp_path / "tool", "exec sleep 600")])
    wrapper = local_host.spawn(["bash", "-c", text], start_new_session=True)
    child = _wait_for(local_host.sleeper, "the launcher to start")
    wrapper.kill()
    wrapper.wait(timeout=10)

    with pytest.raises(BackendError, match="processes remain in the process group the run used.*Nothing was signalled"):
        cancel_ssh(_handle(wrapper.pid, tmp_path), launch_id=ID, wait=0)
    assert _alive(child)


# The request to the run's listener, the last step of the cancel command.
_REQUEST = "echo cancel"


def test_the_cancel_command_signals_nothing_itself():
    """A process can exit after it was checked and its number be reused, so
    the only `kill` is the harmless probe for a leftover group.
    """
    command = cancel_command("4242", ID, "/x", 30)
    assert re.findall(r"kill [^;&|]*", command) == ['kill -0 -- "-$p" 2>/dev/null ']
    assert command.count(_REQUEST) == 1


@real_processes
def test_a_wrapper_that_exits_after_it_was_verified_is_not_signalled_by_number(monkeypatch, local_host, tmp_path):
    """Its process group still exists here, standing in for one that reuses
    the number: what was verified is gone, so nothing may be signalled.
    """
    text = _wrapper_text(monkeypatch, tmp_path, [_script(tmp_path / "tool", "exec sleep 600")])
    wrapper = local_host.spawn(["bash", "-c", text], start_new_session=True)
    child = _wait_for(lambda: local_host.sleeper(pgid=wrapper.pid), "the launcher to start")
    verified, go = tmp_path / "verified", tmp_path / "go"
    pause = f": > {shlex.quote(str(verified))}; until [ -e {shlex.quote(str(go))} ]; do sleep 0.05; done; "
    monkeypatch.setattr(ssh, "cancel_command", lambda *args: cancel_command(*args).replace(_REQUEST, pause + _REQUEST))

    with ThreadPoolExecutor(1) as pool:
        cancelling = pool.submit(cancel_ssh, _handle(wrapper.pid, tmp_path), launch_id=ID, wait=1)
        _wait_for(verified.exists, "the wrapper to be verified")
        wrapper.kill()
        wrapper.wait(timeout=10)
        go.touch()
        with pytest.raises(BackendError, match="processes remain in the process group the run used.*Nothing was signalled"):
            cancelling.result(timeout=30)
    assert _alive(child)


def _listener(processes: _Processes, handle: dict) -> int:
    """The pid of the wrapper's child that reads cancel requests."""
    wrapper = int(handle["pid"])
    (listener,) = [pid for pid, name in processes.live().items() if name == "bash" and pid != wrapper and int(_stat(pid)[1]) == wrapper]
    return listener


@real_processes
def test_a_run_whose_listener_is_gone_is_reported_not_signalled(monkeypatch, local_host, tmp_path):
    handle, _ = _launch_lingering(tmp_path, 0)
    listener = _listener(local_host, handle)
    os.kill(listener, signal.SIGKILL)
    _wait_for(lambda: not _alive(listener), "the listener to die")
    with pytest.raises(BackendError, match=f"did not take the request to stop.*kill -- -{handle['pid']}.*Nothing was signalled"):
        cancel_ssh(handle, launch_id=ID)
    assert not (tmp_path / "signals").exists()


@real_processes
def test_a_request_the_listener_has_not_read_is_not_called_a_signal(local_host, tmp_path):
    handle, _ = _launch_lingering(tmp_path, 130)
    tracking.publish_handle(tmp_path, {**handle, "engine": "ssh", "name": "pipe"})
    listener = _listener(local_host, handle)
    os.kill(listener, signal.SIGSTOP)
    _wait_for(lambda: _stat(listener)[0] == "T", "the listener to pause")
    result = CliRunner().invoke(main, ["cancel", ID, "--workdir", str(tmp_path), "--wait", "0"])
    assert result.exit_code == 0
    assert result.output == f"asked pipe ({ID}) on host to stop; not waiting for it\n"
    assert not (tmp_path / "signals").exists()
    os.kill(listener, signal.SIGCONT)
    _wait_for((tmp_path / "signals").exists, "the launcher to be signalled")


@real_processes
@pytest.mark.parametrize("recorded, result", [("0 {id}\n", CancelResult(FINISHED, 0)), ("1 {id} signalled\n", CancelResult(STOPPED, 1))])
def test_a_recorded_exit_status_wins_over_another_process_with_the_pid(local_host, tmp_path, recorded, result):
    target = local_host.spawn(["bash", "-c", f": shinobi-launch={OTHER}; {_WRAPPER}"], start_new_session=True)
    _wait_for(local_host.sleeper, "the target to start")
    before = local_host.live()
    (tmp_path / "e.exit").write_text(recorded.format(id=ID))
    assert cancel_ssh(_handle(target.pid, tmp_path), launch_id=ID) == result
    assert local_host.live() == before


@real_processes
def test_an_exit_status_of_a_run_that_is_still_going_is_an_error(local_host, tmp_path):
    handle, _ = _launch_lingering(tmp_path, 0)
    (tmp_path / handle["exit_file"]).write_text(f"0 {ID}\n")
    with pytest.raises(BackendError, match=f"holds this launch's exit status, but its process {handle['pid']} is still running.*Nothing was signalled"):
        cancel_ssh(handle, launch_id=ID)
    assert _alive(int(handle["pid"])) and not (tmp_path / "signals").exists()


@real_processes
def test_a_wrapper_that_has_yet_to_exit_after_recording_is_waited_for(local_host, tmp_path):
    target = local_host.spawn(["bash", "-c", f"{TOKEN}trap : TERM; sleep 1.5; :"], start_new_session=True)
    _wait_for(local_host.sleeper, "the target to start")
    (tmp_path / "e.exit").write_text(f"0 {ID}\n")
    assert cancel_ssh(_handle(target.pid, tmp_path), launch_id=ID) == CancelResult(FINISHED, 0)
    assert not _alive(target.pid)


@real_processes
@pytest.mark.parametrize("recorded", [f"0 {OTHER}\n", "0\n", f"0 {ID[:8]}\n", f"0 {ID} signalled later\n", f"x {ID}\n", "\n", "\x1b]0;x\x07\n"])
def test_an_exit_file_that_is_not_this_launchs_is_an_error(local_host, tmp_path, recorded):
    handle, _ = _launch_lingering(tmp_path, 0)
    (tmp_path / handle["exit_file"]).write_text(recorded)
    for pid, state in ((handle["pid"], tracking.RUNNING), (str(2**31 - 1), tracking.UNKNOWN)):
        with pytest.raises(BackendError, match="does not hold an exit status of this launch.*Nothing was signalled"):
            cancel_ssh({**handle, "pid": pid}, launch_id=ID)
        # To `ninja status` it is no record at all, so a live run is followed on.
        assert tracking.probe_ssh({**handle, "pid": pid}).state == state
    assert not (tmp_path / "signals").exists()


@real_processes
@pytest.mark.parametrize("recorded, said", [(f"0 {OTHER}\n", "does not hold an exit status of this launch"), (f"0 {ID}\n", "is still running")])
def test_bad_evidence_after_the_signal_does_not_claim_nothing_was_signalled(local_host, tmp_path, recorded, said):
    handle, _ = _launch_lingering(tmp_path, 0)

    def write():
        _wait_for((tmp_path / "signals").exists, "the launcher to be signalled")
        (tmp_path / handle["exit_file"]).write_text(recorded)

    with ThreadPoolExecutor(1) as pool:
        writing = pool.submit(write)
        with pytest.raises(BackendError, match=f"asked the run on host to stop, but whether it did is not known.*{said}") as caught:
            cancel_ssh(handle, launch_id=ID, wait=20)
        writing.result(timeout=30)
    assert "othing was signalled" not in str(caught.value)


@real_processes
def test_a_login_profile_that_asks_for_posix_mode_does_not_reach_the_wrapper(monkeypatch, local_host, tmp_path):
    """Before bash 5.1 the wrapper is a syntax error in that mode."""
    monkeypatch.setenv("POSIXLY_CORRECT", "1")
    handle = _launch(tmp_path, [_script(tmp_path / "tool", "exec sleep 600")])
    _wait_for(local_host.sleeper, "the launcher to start")
    assert b"POSIXLY_CORRECT" not in Path(f"/proc/{handle['pid']}/environ").read_bytes()
    assert cancel_ssh(handle, launch_id=ID) == CancelResult(STOPPED, 143)


@real_processes
def test_a_relative_remote_path_is_relative_to_the_login_directory(monkeypatch, local_host, tmp_path):
    (tmp_path / "run").mkdir()
    monkeypatch.chdir(tmp_path)
    handle = _launch(Path("run"), [_script(tmp_path / "run" / "tool", "exec sleep 600")])
    _wait_for(local_host.sleeper, "the launcher to start")
    assert cancel_ssh(handle, launch_id=ID) == CancelResult(STOPPED, 143)


@real_processes
def test_handle_paths_are_data_not_shell(local_host, tmp_path):
    marker = tmp_path / "ran"
    hostile = f"/tmp/$(touch {marker})`touch {marker}`'; touch {marker}; '\"; touch {marker}; \""
    with pytest.raises(BackendError, match="no process"):
        cancel_ssh(_handle(2**31 - 1, hostile), launch_id=ID, wait=0)
    assert not marker.exists()


def _login_shell(monkeypatch, tmp_path: Path, profile: str) -> None:
    """Have the whole `_ssh` route run, with an `ssh` that hands its last
    argument to the login shell the way sshd does.
    """
    home, bin_dir = tmp_path / "home", tmp_path / "bin"
    home.mkdir()
    bin_dir.mkdir()
    (home / ".bash_profile").write_text(profile)
    (home / ".bash_logout").write_text("echo bye\n")
    _script(bin_dir / "ssh", '[ "$#" = 3 ] && [ "$1 $2" = "-- host" ] && exec sh -c "$3"')
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")


@real_processes
@pytest.mark.parametrize("profile", ["set -e\n", "set -eE\ntrap 'exit 3' ERR\n", "set -o pipefail -e -u -f -C\nIFS=:\n"])
def test_a_login_profile_that_changes_the_shell_does_not_change_the_answers(monkeypatch, processes, tmp_path, profile):
    _login_shell(monkeypatch, tmp_path, profile)
    handle, release = _launch_lingering(tmp_path, 130)
    assert tracking.probe_ssh(handle) == tracking.RunState(tracking.RUNNING)
    for pid, reason in ((str(2**31 - 1), "no process"), (str(_listener(processes, handle)), "to lead its own process group"), (str(os.getpid()), "as this launch")):
        with pytest.raises(BackendError, match=f"not cancelled on host: .*{reason}"):
            cancel_ssh({**handle, "pid": pid}, launch_id=ID)
    assert cancel_ssh(handle, launch_id=ID, wait=1) == CancelResult(REQUESTED)
    _wait_for((tmp_path / "signals").exists, "the launcher to be signalled")
    release.touch()
    _recorded(tmp_path, handle)
    assert cancel_ssh(handle, launch_id=ID) == CancelResult(STOPPED, 130)
    state = tracking.probe_ssh(handle)
    assert (state.state, state.exit_code) == (tracking.FINISHED, 130) and state.finished_at


@real_processes
def test_a_host_without_a_usable_stat_still_reports_a_state(monkeypatch, processes, tmp_path):
    _login_shell(monkeypatch, tmp_path, "set -e\n")
    _script(tmp_path / "bin" / "stat", "exit 1")
    handle = _launch(tmp_path, [_script(tmp_path / "tool", "exit 3")])
    _recorded(tmp_path, handle)
    assert tracking.probe_ssh(handle) == tracking.RunState(tracking.FINISHED, exit_code=3)


@real_processes
def test_an_exit_file_the_wrapper_could_not_write_is_no_exit_status(local_host, tmp_path):
    (tmp_path / "e.exit").touch()
    handle = _handle(2**31 - 1, tmp_path)
    assert "does not hold an exit status" in tracking.probe_ssh(handle).detail
    with pytest.raises(BackendError, match="no process 2147483647 was found"):
        cancel_ssh(handle, launch_id=ID)


@real_processes
def test_cancel_through_a_login_shell_with_a_noisy_profile(monkeypatch, processes, tmp_path):
    _login_shell(monkeypatch, tmp_path, "echo 'Welcome to shinobi-cancel: GONE'\n")
    wrapper = processes.spawn(["bash", "-c", _wrapper_text(monkeypatch, tmp_path, [_script(tmp_path / "tool", "exec sleep 600")])], start_new_session=True)
    _wait_for(processes.sleeper, "the launcher to start")
    exit_file = re.search(r"tool-run-\S+\.exit", wrapper.args[2]).group()
    assert cancel_ssh(_handle(wrapper.pid, tmp_path, exit_file=exit_file), launch_id=ID) == CancelResult(STOPPED, 143)


# --- what is refused before any ssh -------------------------------------------


@pytest.fixture
def no_ssh(monkeypatch):
    def refuse(host, command):
        pytest.fail("the host was contacted")

    monkeypatch.setattr(ssh, "_ssh", refuse)


@pytest.mark.parametrize("pid", ["1", "0", "-5", "01", "12 ", "12\n", "1;rm", "", "4294967297", "99999999999", "١٢", 12, None, True])
def test_a_malformed_pid_is_refused(no_ssh, pid):
    with pytest.raises(BackendError, match="malformed handle: 'pid'.*nothing was signalled"):
        cancel_ssh({**_handle(2), "pid": pid}, launch_id=ID)


@pytest.mark.parametrize(
    "field, value",
    [
        ("host", "-oProxyCommand=touch x"),
        ("host", "host\n"),
        ("host", ""),
        ("host", None),
        ("path", ""),
        ("path", None),
        ("path", "/a\0b"),
        ("exit_file", "../e.exit"),
        ("exit_file", "/e.exit"),
        ("exit_file", ".."),
        ("exit_file", "."),
        ("exit_file", ""),
        ("exit_file", "e\0"),
        ("exit_file", None),
        ("launch_id", OTHER),
        ("launch_id", None),
        ("wrapper_version", True),
        ("wrapper_version", "1"),
        ("wrapper_version", -1),
        ("wrapper_version", None),
    ],
)
def test_a_malformed_handle_is_refused(no_ssh, field, value):
    with pytest.raises(BackendError, match=f"malformed handle: '{field}'.*nothing was signalled"):
        cancel_ssh({**_handle(2), field: value}, launch_id=ID)


def test_a_run_launched_without_cancel_support_is_refused(no_ssh):
    old = _handle(2)
    del old["wrapper_version"]
    for handle in (old, {**old, "wrapper_version": 0}):
        with pytest.raises(BackendError, match="without support for being cancelled.*Nothing was signalled"):
            cancel_ssh(handle, launch_id=ID)


def test_a_run_launched_by_a_newer_ninja_is_refused(no_ssh):
    with pytest.raises(BackendError, match="newer stimela-ninja.*Nothing was signalled"):
        cancel_ssh(_handle(2, wrapper_version=WRAPPER_VERSION + 1), launch_id=ID)


def test_a_launch_id_that_is_not_a_uuid_is_refused(no_ssh):
    with pytest.raises(BackendError, match="'launch_id'"):
        cancel_ssh(_handle(2, launch_id="x; true"), launch_id="x; true")


@pytest.mark.parametrize("wait", [-1, 3601, 1.5, "5", True, None])
def test_an_unusable_wait_is_refused(no_ssh, wait):
    with pytest.raises(ValueError, match="wait must be"):
        cancel_ssh(_handle(2), launch_id=ID, wait=wait)


@pytest.mark.parametrize(
    "engine, hint",
    [("slurm", "scancel"), ("slurm-worker", "scancel"), ("argo", "engine is 'argo'. Nothing")],
)
def test_only_remote_launches_can_be_cancelled(no_ssh, monkeypatch, engine, hint):
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("a process was started"))
    for extra in ({}, {"mixed": True}):
        launch = Launch(name="pipe", handle_path=Path("h"), engine=engine, handle={"engine": engine, "jobs": {"a": "1"}, **extra}, launch_id=ID)
        with pytest.raises(BackendError, match=f"only `stimela-ninja run --remote` launches.*{hint}.*") as caught:
            tracking.cancel(launch)
        assert "Nothing was signalled" in str(caught.value)


def test_a_handle_without_a_usable_launch_id_is_refused(no_ssh, tmp_path):
    legacy = tmp_path / ".shinobi" / "my.run" / "handle.json"
    copied = tmp_path / "copy" / "handle.json"
    for path, text in ((legacy, '{"engine": "ssh"}'), (copied, f'{{"engine": "ssh", "launch_id": "{ID}"}}')):
        path.parent.mkdir(parents=True)
        path.write_text(text)
    with pytest.raises(BackendError, match="records no launch id.*Nothing was signalled"):
        tracking.cancel(tracking.find("my.run", tmp_path, unique=True))
    with pytest.raises(BackendError, match=f"records launch id '{ID}'.*copied or moved.*use the launch id from `stimela-ninja runs`.*Nothing was signalled"):
        tracking.cancel(tracking.find(str(copied), unique=True))


# --- reading the answer --------------------------------------------------------


def _answer(monkeypatch, stdout="", returncode=0, stderr=""):
    monkeypatch.setattr(ssh, "_ssh", lambda host, command: subprocess.CompletedProcess([], returncode, stdout, stderr))


@pytest.mark.parametrize(
    "stdout, result",
    [
        ("shinobi-cancel: STOPPED 130\n", CancelResult(STOPPED, 130)),
        ("shinobi-cancel: FINISHED 0\n", CancelResult(FINISHED, 0)),
        ("shinobi-cancel: REQUESTED\n", CancelResult(REQUESTED)),
        ("Welcome\nshinobi-cancel: STOPPED 130\nbye\n", CancelResult(STOPPED, 130)),
        ("see shinobi-cancel: GONE\nshinobi-cancel: STOPPED 130\n", CancelResult(STOPPED, 130)),
    ],
)
def test_the_answer_is_read_from_among_profile_output(monkeypatch, stdout, result):
    _answer(monkeypatch, stdout)
    assert cancel_ssh(_handle(2), launch_id=ID) == result


@pytest.mark.parametrize(
    "stdout, returncode",
    [
        ("", 255),
        ("", 0),
        ("Welcome\n", 0),
        ("shinobi-cancel: STOPPED\n", 0),
        ("shinobi-cancel: FINISHED garbage\n", 0),
        ("shinobi-cancel: MISMATCH\n", 0),
        ("shinobi-cancel: STOPPED 130\n", 255),
    ],
)
def test_no_usable_answer_leaves_open_whether_the_run_was_signalled(monkeypatch, stdout, returncode):
    _answer(monkeypatch, stdout, returncode, "client_loop: send disconnect:\n Broken pipe\n")
    with pytest.raises(BackendError) as caught:
        cancel_ssh(_handle(2), launch_id=ID)
    message = str(caught.value)
    assert "no usable answer from host" in message
    assert "client_loop: send disconnect: Broken pipe" in message
    assert "may or may not have been signalled" in message
    assert "`stimela-ninja status` shows what became of it" in message
    assert "nothing was signalled" not in message.lower() and "reach" not in message


def test_output_that_is_not_text_leaves_open_whether_the_run_was_signalled(monkeypatch):
    monkeypatch.setattr(ssh, "_ssh", lambda host, command: b"\xff".decode())
    with pytest.raises(BackendError, match="may or may not have been signalled"):
        cancel_ssh(_handle(2), launch_id=ID)


def test_a_missing_ssh_client_is_reported(monkeypatch):
    def missing(host, command):
        raise FileNotFoundError(2, "No such file or directory", "ssh")

    monkeypatch.setattr(ssh, "_ssh", missing)
    with pytest.raises(BackendError, match="could not run ssh.*nothing was signalled"):
        cancel_ssh(_handle(2), launch_id=ID)


@pytest.mark.parametrize("marker", ["GONE", "ORPHANED", "UNSUPPORTED", "UNHEARD", "CONFLICT", "MISRECORD", "MISMATCH owner", "MISMATCH argv", "MISMATCH leader", "MISMATCH trap"])
def test_every_refusal_says_nothing_was_signalled(monkeypatch, marker):
    _answer(monkeypatch, f"shinobi-cancel: {marker}\n")
    with pytest.raises(BackendError, match="not cancelled on host.*Nothing was signalled") as caught:
        cancel_ssh(_handle(2), launch_id=ID)
    # These two are also what a run still starting up answers.
    assert ("try again" in str(caught.value)) is (marker in ("MISMATCH argv", "MISMATCH trap"))
