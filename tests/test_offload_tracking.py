"""Tests for `shinobi.offload.tracking` -- discovering the runs a
workspace has offloaded, asking each engine what became of them, and
following a running one's remote log.

The engines are mocked throughout: `probe_ssh` is one `_ssh` round trip
and `follow` is one `ssh ... tail` child, so both are exercised by
substituting the subprocess layer rather than by needing a cluster.
"""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
import threading
import time

import pytest

from shinobi.exceptions import BackendError
from shinobi.offload import tracking
from shinobi.offload.tracking import (
    FINISHED,
    RUNNING,
    UNKNOWN,
    AmbiguousLaunchError,
    Launch,
    RunState,
    discover,
    find,
    new_launch_id,
    probe_all,
    probe_slurm,
    probe_ssh,
    publish_handle,
)

_SSH_HANDLE = {"engine": "ssh", "host": "host", "path": "/remote/path", "pid": "1", "log_file": "l.log", "exit_file": "e.exit"}


class _FakeProc:
    def __init__(self, returncode=0, stdout="", stderr=""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def _write_handle(base, name, handle):
    path = base / ".shinobi" / name / "handle.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(handle))
    return path


# --- discovery --------------------------------------------------------


def test_discover_finds_every_handle_in_the_launch_layout(tmp_path):
    _write_handle(tmp_path, "a.recipe", {**_SSH_HANDLE, "launched_at": 100})
    _write_handle(tmp_path, "b.recipe", {**_SSH_HANDLE, "launched_at": 200})
    launches = discover(tmp_path)
    assert [launch.name for launch in launches] == ["a.recipe", "b.recipe"]
    assert all(launch.engine == "ssh" for launch in launches)


def test_discover_orders_oldest_first(tmp_path):
    _write_handle(tmp_path, "newer", {**_SSH_HANDLE, "launched_at": 900})
    _write_handle(tmp_path, "older", {**_SSH_HANDLE, "launched_at": 100})
    assert [launch.name for launch in discover(tmp_path)] == ["older", "newer"]


def test_discover_skips_a_corrupt_handle_rather_than_failing(tmp_path):
    """One launch interrupted mid-write must not take down the listing of
    every other run -- the failure mode that makes a tracking command
    useless exactly when something has gone wrong.
    """
    _write_handle(tmp_path, "good", {**_SSH_HANDLE, "launched_at": 100})
    bad = tmp_path / ".shinobi" / "truncated" / "handle.json"
    bad.parent.mkdir(parents=True)
    bad.write_text('{"engine": "ssh", "host":')
    assert [launch.name for launch in discover(tmp_path)] == ["good"]


def test_discover_skips_a_handle_that_is_not_an_object(tmp_path):
    bad = tmp_path / ".shinobi" / "listy" / "handle.json"
    bad.parent.mkdir(parents=True)
    bad.write_text("[1, 2, 3]")
    assert discover(tmp_path) == []


def test_discover_on_an_empty_workspace_is_empty_not_an_error(tmp_path):
    assert discover(tmp_path) == []


def test_launched_at_prefers_the_recorded_field(tmp_path):
    _write_handle(tmp_path, "r", {**_SSH_HANDLE, "launched_at": 12345, "log_file": "ninja-run-99999.log"})
    assert discover(tmp_path)[0].launched_at == 12345


@pytest.mark.parametrize("log_file", ["ninja-run-1700000000.log", "ninja-run-1700000000-0123abcd.log"])
def test_launched_at_falls_back_to_the_log_filename_stamp(tmp_path, log_file):
    """Handles written before `launched_at` existed still carry the launch
    time -- `launch_remote` has always embedded it in the log filename,
    now followed by the launch id's first eight characters.
    """
    handle = dict(_SSH_HANDLE)
    handle["log_file"] = log_file
    _write_handle(tmp_path, "old", handle)
    assert discover(tmp_path)[0].launched_at == 1700000000


def test_launched_at_falls_back_to_the_handle_mtime(tmp_path):
    handle = dict(_SSH_HANDLE)
    handle["log_file"] = "no-timestamp-here.log"
    path = _write_handle(tmp_path, "older", handle)
    assert discover(tmp_path)[0].launched_at == pytest.approx(path.stat().st_mtime)


# --- resolving one launch ---------------------------------------------


def test_find_resolves_by_the_name_runs_lists(tmp_path):
    _write_handle(tmp_path, "my.recipe", _SSH_HANDLE)
    assert find("my.recipe", tmp_path).name == "my.recipe"


def test_find_resolves_by_handle_path(tmp_path):
    """`ninja status` takes a path and `ninja runs` prints a name; each
    command accepting the other's output is the point.
    """
    path = _write_handle(tmp_path, "my.recipe", _SSH_HANDLE)
    assert find(str(path)).name == "my.recipe"


def test_find_raises_lookuperror_for_an_unknown_name(tmp_path):
    _write_handle(tmp_path, "my.recipe", _SSH_HANDLE)
    with pytest.raises(LookupError):
        find("nope", tmp_path)


# --- versioned, unique handles ----------------------------------------


def _publish(base, name="my.recipe", launched_at=100.0, launch_id=None, **extra):
    return publish_handle(base, {**_SSH_HANDLE, "name": name, "launch_id": launch_id or new_launch_id(), "launched_at": launched_at, **extra})


def test_publish_handle_writes_a_unique_versioned_handle(tmp_path):
    launch_id = new_launch_id()
    path = _publish(tmp_path, launch_id=launch_id)
    assert path == tmp_path / ".shinobi" / launch_id / "handle.json"
    data = json.loads(path.read_text())
    assert data["schema_version"] == tracking.HANDLE_SCHEMA_VERSION == 2
    assert data["launch_id"] == launch_id
    assert data["name"] == "my.recipe"
    assert data["engine"] == "ssh"
    assert data["host"] == "host"
    assert data["launched_at"] == 100.0


def test_publish_handle_defaults_the_launch_time(tmp_path):
    before = time.time()
    path = publish_handle(tmp_path, {"engine": "slurm", "name": "pipe", "launch_id": new_launch_id(), "jobs": {}})
    assert json.loads(path.read_text())["launched_at"] >= before


def test_publish_handle_never_replaces_an_existing_handle(tmp_path):
    launch_id = new_launch_id()
    path = _publish(tmp_path, launch_id=launch_id, pid="1")
    with pytest.raises(FileExistsError):
        _publish(tmp_path, launch_id=launch_id, pid="2")
    assert json.loads(path.read_text())["pid"] == "1"


@pytest.mark.parametrize("launch_id", ["../x", "../../escape", "my.recipe", "", None, new_launch_id().upper(), f"{new_launch_id()}/.."])
def test_publish_handle_refuses_a_non_uuid_launch_id(tmp_path, launch_id):
    base = tmp_path / "work"
    base.mkdir()
    with pytest.raises(ValueError, match="launch_id"):
        publish_handle(base, {**_SSH_HANDLE, "name": "r", "launch_id": launch_id})
    # Refused before any path was built from it: nothing created anywhere.
    assert list(tmp_path.rglob("*")) == [base]


@pytest.mark.parametrize("missing", ["engine", "name"])
def test_publish_handle_requires_an_engine_and_a_name(tmp_path, missing):
    handle = {**_SSH_HANDLE, "name": "r", "launch_id": new_launch_id()}
    handle[missing] = ""
    with pytest.raises(ValueError, match=missing):
        publish_handle(tmp_path, handle)
    assert not (tmp_path / ".shinobi").exists()


def test_relaunching_the_same_name_keeps_both_handles(tmp_path):
    first = _publish(tmp_path, launched_at=100.0)
    second = _publish(tmp_path, launched_at=200.0)
    assert first != second and first.exists() and second.exists()
    launches = discover(tmp_path)
    assert [launch.name for launch in launches] == ["my.recipe", "my.recipe"]
    assert [launch.handle_path for launch in launches] == [first, second]
    assert [launch.launch_id for launch in launches] == [first.parent.name, second.parent.name]


def test_find_by_name_returns_the_latest_launch(tmp_path):
    _publish(tmp_path, launched_at=300.0, pid="new")
    _publish(tmp_path, launched_at=100.0, pid="old")
    assert find("my.recipe", tmp_path).handle["pid"] == "new"


def test_find_unique_refuses_a_shared_name(tmp_path):
    _publish(tmp_path, launched_at=100.0)
    _publish(tmp_path, launched_at=200.0)
    with pytest.raises(AmbiguousLaunchError) as caught:
        find("my.recipe", tmp_path, unique=True)
    assert caught.value.ref == "my.recipe"
    assert len(caught.value.candidates) == 2
    assert isinstance(caught.value, LookupError)


def test_find_unique_accepts_a_name_launched_once(tmp_path):
    path = _publish(tmp_path)
    assert find("my.recipe", tmp_path, unique=True).handle_path == path


def test_find_resolves_an_exact_launch_id(tmp_path):
    launch_id = new_launch_id()
    _publish(tmp_path, launch_id=launch_id, launched_at=100.0)
    _publish(tmp_path, launched_at=200.0)
    launch = find(launch_id, tmp_path)
    assert launch.launch_id == launch_id
    assert launch.short_id == launch_id[:8]


def test_find_resolves_a_unique_id_prefix(tmp_path):
    first = "aaaa1111-0000-4000-8000-000000000000"
    _publish(tmp_path, launch_id=first)
    _publish(tmp_path, launch_id="bbbb2222-0000-4000-8000-000000000000")
    assert find("aaaa", tmp_path).launch_id == first
    assert find("aaaa1111", tmp_path).launch_id == first


def test_find_refuses_a_prefix_shorter_than_the_minimum(tmp_path):
    _publish(tmp_path, launch_id="aaaa1111-0000-4000-8000-000000000000")
    with pytest.raises(LookupError) as caught:
        find("aaa", tmp_path)
    assert not isinstance(caught.value, AmbiguousLaunchError)


def test_find_refuses_an_ambiguous_id_prefix(tmp_path):
    _publish(tmp_path, launch_id="abcd1111-0000-4000-8000-000000000000")
    _publish(tmp_path, launch_id="abcd2222-0000-4000-8000-000000000000")
    with pytest.raises(AmbiguousLaunchError) as caught:
        find("abcd", tmp_path)
    assert caught.value.ref == "abcd"
    assert sorted(launch.launch_id for launch in caught.value.candidates) == ["abcd1111-0000-4000-8000-000000000000", "abcd2222-0000-4000-8000-000000000000"]


def test_an_exact_name_wins_over_an_id_prefix(tmp_path):
    _publish(tmp_path, name="other", launch_id="beef0000-0000-4000-8000-000000000000")
    named = _publish(tmp_path, name="beef")
    assert find("beef", tmp_path).handle_path == named


def test_find_accepts_a_launch_directory(tmp_path):
    path = _publish(tmp_path)
    assert find(str(path.parent)).handle_path == path
    assert find(str(path)).launch_id == path.parent.name


def test_a_legacy_named_handle_is_still_discovered_and_competes_by_launch_time(tmp_path):
    legacy = _write_handle(tmp_path, "my.recipe", {**_SSH_HANDLE, "launched_at": 500, "pid": "legacy"})
    before = legacy.read_bytes()
    _publish(tmp_path, launched_at=100.0, pid="v2")

    launches = discover(tmp_path)
    assert [launch.handle["pid"] for launch in launches] == ["v2", "legacy"]
    old = launches[-1]
    assert old.name == "my.recipe" and old.launch_id is None and old.short_id == "-"
    # The newer of the two wins a lookup by name, whichever layout it is in.
    assert find("my.recipe", tmp_path).handle["pid"] == "legacy"
    _publish(tmp_path, launched_at=900.0, pid="newest")
    assert find("my.recipe", tmp_path).handle["pid"] == "newest"
    # Read, never rewritten or moved.
    assert legacy.read_bytes() == before


def test_discover_skips_a_handle_whose_launch_id_disagrees_with_its_directory(tmp_path):
    directory = new_launch_id()
    _write_handle(tmp_path, directory, {**_SSH_HANDLE, "name": "moved", "launch_id": new_launch_id(), "launched_at": 1})
    good = _publish(tmp_path)
    assert [launch.handle_path for launch in discover(tmp_path)] == [good]
    with pytest.raises(LookupError):
        find("moved", tmp_path)


_MIXED = {"engine": "slurm", "mixed": True, "recipe": "noise", "submission": "/s", "jobs": {}, "launched_at": 5.0}


def test_a_mixed_pointer_has_a_workflow_id_and_no_launch_id(tmp_path):
    """The workflow id names the mixed submission; exposing it as a launch
    id would collapse two identities AGENTS.md keeps distinct.
    """
    workflow_id = new_launch_id()
    path = _write_handle(tmp_path, workflow_id, _MIXED)
    launch = find("noise", tmp_path)
    assert launch.handle_path == path
    assert launch.name == "noise"
    assert launch.launch_id is None
    assert launch.workflow_id == workflow_id
    assert launch.short_id == "-"
    assert launch.display_id == f"wf:{workflow_id[:8]}"
    # Resolved by its exact workflow id and by a unique prefix of it.
    assert find(workflow_id, tmp_path).handle_path == path
    assert find(workflow_id[:8], tmp_path).handle_path == path


def test_a_uuid_directory_without_a_recorded_launch_id_is_not_a_launch_id(tmp_path):
    directory = new_launch_id()
    _write_handle(tmp_path, directory, {**_SSH_HANDLE, "launched_at": 1})
    (launch,) = discover(tmp_path)
    assert launch.launch_id is None and launch.workflow_id is None
    assert launch.name == directory
    with pytest.raises(LookupError):
        find(directory[:8], tmp_path)


def test_an_exact_workflow_id_and_a_prefix_report_which_identity_matched(tmp_path):
    _publish(tmp_path, launch_id="cafe1111-0000-4000-8000-000000000000")
    _write_handle(tmp_path, "cafe2222-0000-4000-8000-000000000000", _MIXED)
    with pytest.raises(AmbiguousLaunchError) as caught:
        find("cafe", tmp_path)
    assert {(launch.launch_id, launch.workflow_id) for launch in caught.value.candidates} == {
        (None, "cafe2222-0000-4000-8000-000000000000"),
        ("cafe1111-0000-4000-8000-000000000000", None),
    }
    assert "cafe1111" in str(caught.value) and "wf:cafe2222" in str(caught.value)
    assert find("cafe2222-0000-4000-8000-000000000000", tmp_path).workflow_id == "cafe2222-0000-4000-8000-000000000000"


def test_the_wf_form_matches_workflow_ids_only(tmp_path):
    workflow_id = "beef2222-0000-4000-8000-000000000000"
    pointer = _write_handle(tmp_path, workflow_id, _MIXED)
    _publish(tmp_path, launch_id="beef1111-0000-4000-8000-000000000000")
    # `beef` alone is ambiguous across the two kinds; `wf:` picks the workflow.
    with pytest.raises(AmbiguousLaunchError):
        find("beef", tmp_path)
    for ref in (f"wf:{workflow_id}", "wf:beef2222", "wf:beef"):
        assert find(ref, tmp_path).handle_path == pointer
    # A launch id is never reached through `wf:`, and short prefixes are refused.
    for ref in ("wf:beef1111", "wf:bee", "wf:"):
        with pytest.raises(LookupError):
            find(ref, tmp_path)


def test_an_ambiguous_wf_prefix_is_refused(tmp_path):
    _write_handle(tmp_path, "abcd1111-0000-4000-8000-000000000000", _MIXED)
    _write_handle(tmp_path, "abcd2222-0000-4000-8000-000000000000", {**_MIXED, "recipe": "other"})
    with pytest.raises(AmbiguousLaunchError) as caught:
        find("wf:abcd", tmp_path)
    assert "wf:abcd1111" in str(caught.value) and "wf:abcd2222" in str(caught.value)


def test_an_undecodable_handle_is_skipped_by_discover_and_refused_by_path(tmp_path):
    bad = tmp_path / ".shinobi" / "binary" / "handle.json"
    bad.parent.mkdir(parents=True)
    bad.write_bytes(b"\xff\xfe{")
    good = _publish(tmp_path)
    assert [launch.handle_path for launch in discover(tmp_path)] == [good]
    with pytest.raises(LookupError, match="not a readable launch handle"):
        find(str(bad))


def test_a_truncated_handle_path_raises_lookuperror(tmp_path):
    """`find` promises `LookupError` for an unusable handle path, not a
    `JSONDecodeError` leaking out of the parser.
    """
    path = tmp_path / ".shinobi" / "cut" / "handle.json"
    path.parent.mkdir(parents=True)
    path.write_text('{"engine": "ssh", "host":')
    with pytest.raises(LookupError, match="not a readable launch handle"):
        find(str(path))


def test_find_by_path_reads_a_moved_handle_under_its_recorded_name_without_an_id(tmp_path):
    path = _write_handle(tmp_path, new_launch_id(), {**_SSH_HANDLE, "name": "moved", "launch_id": new_launch_id(), "launched_at": 1})
    launch = find(str(path))
    assert launch.name == "moved"
    assert launch.launch_id is None and launch.workflow_id is None


def test_a_same_second_relaunch_is_the_one_found_by_name(monkeypatch, tmp_path):
    """`launch_remote` used to record whole seconds, so two launches in one
    second tied and the random launch id decided which was "newest".
    """
    from shinobi.offload.ssh import RemoteSpec, launch_remote

    monkeypatch.setattr("shinobi.offload.ssh.subprocess.run", lambda *a, **k: _FakeProc(returncode=0, stdout="1\n"))
    clock = iter([1_765_360_000.1, 1_765_360_000.9])
    # Ids chosen so a tie broken by id would pick the *earlier* launch.
    ids = iter(["ffff0000-0000-4000-8000-000000000000", "0000ffff-0000-4000-8000-000000000000"])
    monkeypatch.setattr("shinobi.offload.ssh.time.time", lambda: next(clock))
    earlier, later = (launch_remote(RemoteSpec("host", "/p"), "r.py:t", [], venv="off", launch_id=next(ids)) for _ in range(2))
    paths = [publish_handle(tmp_path, {"engine": "ssh", "name": "r.t", **dataclasses.asdict(handle)}) for handle in (earlier, later)]
    # Same second in the file names, sub-second in the record.
    assert earlier.log_file.split("-")[2] == later.log_file.split("-")[2]
    assert (earlier.launched_at, later.launched_at) == (1_765_360_000.1, 1_765_360_000.9)
    # Equal publication stamps, so only the recorded launch time can decide.
    for path in paths:
        os.utime(path, ns=(1_000, 1_000))
    assert find("r.t", tmp_path).launch_id == later.launch_id


def test_equal_launch_times_are_ordered_by_publication(tmp_path):
    first = _publish(tmp_path, launch_id="ffff0000-0000-4000-8000-000000000000", launched_at=1_765_360_000.0)
    second = _publish(tmp_path, launch_id="0000ffff-0000-4000-8000-000000000000", launched_at=1_765_360_000.0)
    # Pin the publication order the filesystem would normally record, so the
    # test does not depend on the clock granularity of file timestamps.
    os.utime(first, ns=(1_000, 1_000))
    os.utime(second, ns=(2_000, 2_000))
    assert [launch.handle_path for launch in discover(tmp_path)] == [first, second]
    assert find("my.recipe", tmp_path).handle_path == second


# --- probing ssh ------------------------------------------------------


def test_probe_ssh_reports_running(monkeypatch):
    monkeypatch.setattr("shinobi.offload.ssh.subprocess.run", lambda *a, **k: _FakeProc(stdout="RUNNING\n"))
    assert probe_ssh(_SSH_HANDLE) == RunState(RUNNING)


def test_probe_ssh_reports_the_exit_code_and_the_finish_time(monkeypatch):
    monkeypatch.setattr("shinobi.offload.ssh.subprocess.run", lambda *a, **k: _FakeProc(stdout="137\n1700000000\n"))
    state = probe_ssh(_SSH_HANDLE)
    assert state.state == FINISHED
    assert state.exit_code == 137
    assert state.finished_at == 1700000000
    assert state.failed


def test_probe_ssh_tolerates_a_host_whose_stat_said_nothing(monkeypatch):
    """`stat -c` is GNU and `-f` is BSD; a host with neither still yields a
    perfectly good state, just no end time.
    """
    monkeypatch.setattr("shinobi.offload.ssh.subprocess.run", lambda *a, **k: _FakeProc(stdout="0\n"))
    state = probe_ssh(_SSH_HANDLE)
    assert state.state == FINISHED
    assert state.exit_code == 0
    assert state.finished_at is None


def test_probe_ssh_reports_unknown_when_nothing_wrote_an_exit_code(monkeypatch):
    """No exit file and no live process: the run was killed outright, and
    the shell that would have recorded the code died with it.
    """
    monkeypatch.setattr("shinobi.offload.ssh.subprocess.run", lambda *a, **k: _FakeProc(stdout="UNKNOWN\n"))
    state = probe_ssh(_SSH_HANDLE)
    assert state.state == UNKNOWN
    assert "no exit file" in state.detail


def test_probe_ssh_raises_when_the_host_is_unreachable(monkeypatch):
    """Not an UNKNOWN state: a cluster you cannot reach and a run that
    vanished are different facts and must not render identically.
    """
    monkeypatch.setattr("shinobi.offload.ssh.subprocess.run", lambda *a, **k: _FakeProc(returncode=255, stderr="no route to host"))
    with pytest.raises(BackendError, match="no route to host"):
        probe_ssh(_SSH_HANDLE)


def test_probe_ssh_asks_for_the_exit_code_and_mtime_in_one_round_trip(monkeypatch):
    calls = []

    def fake_run(args, **kwargs):
        calls.append(args)
        return _FakeProc(stdout="0\n123\n")

    monkeypatch.setattr("shinobi.offload.ssh.subprocess.run", fake_run)
    probe_ssh(_SSH_HANDLE)
    assert len(calls) == 1
    command = calls[0][-1]
    assert "/remote/path/e.exit" in command
    assert "stat -c %Y" in command and "stat -f %m" in command


# --- probing slurm ----------------------------------------------------


def test_probe_slurm_is_running_while_any_job_is_pending(monkeypatch):
    monkeypatch.setattr("shinobi.offload.slurm.status_slurm", lambda jobs: {"a": "COMPLETED", "b": "PENDING"})
    assert probe_slurm({"jobs": {"a": "1", "b": "2"}}).state == RUNNING


def test_probe_slurm_fails_if_any_job_did(monkeypatch):
    monkeypatch.setattr("shinobi.offload.slurm.status_slurm", lambda jobs: {"a": "COMPLETED", "b": "FAILED"})
    state = probe_slurm({"jobs": {"a": "1", "b": "2"}})
    assert state.failed
    assert "b=FAILED" in state.detail


def test_probe_slurm_succeeds_only_when_every_job_completed(monkeypatch):
    monkeypatch.setattr("shinobi.offload.slurm.status_slurm", lambda jobs: {"a": "COMPLETED", "b": "COMPLETED"})
    state = probe_slurm({"jobs": {"a": "1", "b": "2"}})
    assert state.state == FINISHED
    assert state.exit_code == 0


def test_probe_slurm_with_no_jobs_is_unknown(monkeypatch):
    assert probe_slurm({"jobs": {}}).state == UNKNOWN


# --- probing many -----------------------------------------------------


def test_probe_all_fills_in_every_state(monkeypatch, tmp_path):
    monkeypatch.setattr("shinobi.offload.ssh.subprocess.run", lambda *a, **k: _FakeProc(stdout="RUNNING\n"))
    _write_handle(tmp_path, "a", _SSH_HANDLE)
    _write_handle(tmp_path, "b", _SSH_HANDLE)
    launches = probe_all(discover(tmp_path))
    assert [launch.state.state for launch in launches] == [RUNNING, RUNNING]


def test_probe_all_turns_one_unreachable_host_into_a_row_not_a_crash(monkeypatch, tmp_path):
    """A single dead host must not empty the table -- the listing exists to
    show you the others.
    """

    def fake_run(args, **kwargs):
        return _FakeProc(returncode=255, stderr="unreachable") if "dead" in args[2] else _FakeProc(stdout="RUNNING\n")

    monkeypatch.setattr("shinobi.offload.ssh.subprocess.run", fake_run)
    _write_handle(tmp_path, "alive", {**_SSH_HANDLE, "host": "live", "launched_at": 1})
    _write_handle(tmp_path, "gone", {**_SSH_HANDLE, "host": "dead", "launched_at": 2})
    states = {launch.name: launch.state for launch in probe_all(discover(tmp_path))}
    assert states["alive"].state == RUNNING
    assert states["gone"].state == UNKNOWN
    assert "unreachable" in states["gone"].detail


def test_probe_all_on_nothing_does_nothing(monkeypatch):
    assert probe_all([]) == []


def test_probe_of_an_unknown_engine_says_so(tmp_path):
    launch = Launch(name="x", handle_path=tmp_path / "h.json", engine="argo", handle={"engine": "argo"})
    assert "argo" in tracking.probe(launch).detail


# --- rendering --------------------------------------------------------


@pytest.mark.parametrize(
    ("state", "expected"),
    [
        (RunState(RUNNING), "RUNNING"),
        (RunState(FINISHED, exit_code=0), "FINISHED (success)"),
        (RunState(FINISHED, exit_code=3), "FINISHED (exit 3)"),
        (RunState(UNKNOWN), "UNKNOWN"),
    ],
)
def test_describe_matches_what_ninja_status_has_always_printed(state, expected):
    assert state.describe() == expected


def test_launch_host_falls_back_for_slurm(tmp_path):
    launch = Launch(name="x", handle_path=tmp_path / "h.json", engine="slurm", handle={"engine": "slurm", "jobs": {}})
    assert launch.host == "(slurm)"
    assert launch.log_path is None


def test_a_hostless_engine_names_itself_not_slurm(tmp_path):
    """The fallback reports *this* launch's engine. Hardcoding `(slurm)` --
    true of the only hostless engine that exists today -- makes the host
    column state something false about the next one to arrive.
    """
    launch = Launch(name="x", handle_path=tmp_path / "h.json", engine="external", handle={"engine": "external"})
    assert launch.host == "(external)"


def test_launch_log_path_joins_the_remote_dir_and_filename(tmp_path):
    launch = Launch(name="x", handle_path=tmp_path / "h.json", engine="ssh", handle=_SSH_HANDLE)
    assert launch.log_path == "/remote/path/l.log"


# --- following --------------------------------------------------------


class _FakePopen:
    """A stand-in for the `ssh ... tail` child. `readline` blocks on a
    queue the way a real pipe blocks on a quiet log, so a test can prove
    the follower stops without waiting for a real timeout.
    """

    def __init__(self, lines, block=False):
        self._lines = list(lines)
        self._block = block
        self._terminated = threading.Event()
        self.stdout = self
        self.stderr = self
        self.returncode = None

    def readline(self):
        if self._lines:
            return self._lines.pop(0)
        if not self._block:
            return ""
        # Quiet log: block until something terminates the child, which is
        # exactly what a finished run's `tail -F` does.
        self._terminated.wait(10)
        return ""

    def close(self):
        pass

    def poll(self):
        return self.returncode

    def terminate(self):
        self.returncode = -15
        self._terminated.set()

    def kill(self):
        self.terminate()

    def wait(self, timeout=None):
        return self.returncode


def _ssh_launch(tmp_path):
    return Launch(name="x", handle_path=tmp_path / "h.json", engine="ssh", handle=_SSH_HANDLE)


def test_follow_yields_the_remote_log_lines(monkeypatch, tmp_path):
    monkeypatch.setattr(tracking.subprocess, "Popen", lambda *a, **k: _FakePopen(["one\n", "two\n"]))
    assert list(tracking.follow(_ssh_launch(tmp_path), wait=False)) == ["one", "two"]


def test_follow_asks_for_a_tail_of_the_right_file(monkeypatch, tmp_path):
    seen = {}

    def fake_popen(argv, **kwargs):
        seen["argv"] = argv
        return _FakePopen([])

    monkeypatch.setattr(tracking.subprocess, "Popen", fake_popen)
    list(tracking.follow(_ssh_launch(tmp_path), lines=7, wait=True))
    argv = seen["argv"]
    assert argv[:3] == ["ssh", "--", "host"]
    assert len(argv) == 4  # a single trailing arg, as offload.ssh._ssh does
    assert "tail -n 7" in argv[-1]
    assert "-F" in argv[-1]
    assert "/remote/path/l.log" in argv[-1]


def test_follow_without_wait_does_not_pass_dash_f(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(tracking.subprocess, "Popen", lambda argv, **k: (seen.__setitem__("argv", argv), _FakePopen([]))[1])
    list(tracking.follow(_ssh_launch(tmp_path), wait=False))
    assert "-F" not in seen["argv"][-1]


def test_setting_stop_ends_a_follow_of_a_quiet_log(monkeypatch, tmp_path):
    """The bug this exists to pin: a finished run's log goes quiet rather
    than closing, so `tail -F` waits forever and a flag checked between
    yields never gets a turn. `stop` must terminate the child.
    """
    proc = _FakePopen(["one\n"], block=True)
    monkeypatch.setattr(tracking.subprocess, "Popen", lambda *a, **k: proc)
    stop = threading.Event()
    threading.Timer(0.2, stop.set).start()

    started = time.monotonic()
    lines = list(tracking.follow(_ssh_launch(tmp_path), wait=True, stop=stop))
    elapsed = time.monotonic() - started

    assert lines == ["one"]
    assert elapsed < 5, "follow did not stop when its stop event was set"
    assert proc.returncode == -15


def test_follow_terminates_the_child_even_when_it_ends_normally(monkeypatch, tmp_path):
    proc = _FakePopen(["one\n"])
    monkeypatch.setattr(tracking.subprocess, "Popen", lambda *a, **k: proc)
    list(tracking.follow(_ssh_launch(tmp_path), wait=False))
    assert proc.returncode == -15


def test_a_child_that_floods_stderr_does_not_wedge_the_follow(monkeypatch, tmp_path):
    """Against a *real* child, because the bug is in the pipes and a fake
    that returns lines from a list cannot have it. Given a pipe of its own
    that nobody drains, ~64K of ssh warnings (or a chatty `/etc/profile`
    under `bash -lc`) blocks the child mid-write, and the follower waits
    forever on a stdout line that will never come.

    Run on a thread with a deadline so a regression fails the test instead
    of hanging the suite -- the failure mode being guarded against is
    precisely "never returns".
    """
    flood = "import sys\nsys.stderr.write('x' * 200_000 + '\\n')\nsys.stderr.flush()\nprint('log line', flush=True)\n"
    # Bound before the patch: `tracking.subprocess` *is* the subprocess
    # module, so a replacement that reached for `subprocess.Popen` by name
    # would find itself.
    real_popen = subprocess.Popen
    monkeypatch.setattr(tracking.subprocess, "Popen", lambda argv, **kwargs: real_popen([sys.executable, "-c", flood], **kwargs))

    lines: list[str] = []
    reader = threading.Thread(target=lambda: lines.extend(tracking.follow(_ssh_launch(tmp_path), wait=False)), daemon=True)
    reader.start()
    reader.join(timeout=30)

    assert not reader.is_alive(), "the follower never returned -- stderr filled its pipe and blocked the child"
    assert any("log line" in line for line in lines), "the line written after the flood never arrived"


def test_follow_refuses_an_engine_with_no_single_log(tmp_path):
    launch = Launch(name="x", handle_path=tmp_path / "h.json", engine="slurm", handle={"engine": "slurm", "jobs": {}})
    with pytest.raises(BackendError, match="no single log file"):
        list(tracking.follow(launch))
