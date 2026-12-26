"""Tests for `ninja runs` and `ninja logs` -- the plural half of run
tracking, alongside the single-handle `ninja status`.

The engine is mocked at the subprocess layer, as in
`test_offload_tracking`; what is under test here is what the commands
put on the terminal and what they do with a run that has already
finished.
"""

from __future__ import annotations

import json
import os
import threading

from click.testing import CliRunner

from shinobi.cli import main
from shinobi.offload import tracking

_HANDLE = {"engine": "ssh", "host": "cluster", "path": "/scratch/run", "pid": "1", "log_file": "l.log", "exit_file": "e.exit"}


class _FakeProc:
    def __init__(self, returncode=0, stdout="", stderr=""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def _write_handle(base, name, **extra):
    path = base / ".shinobi" / name / "handle.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**_HANDLE, **extra}))
    return path


def test_runs_lists_nothing_gracefully(tmp_path):
    result = CliRunner().invoke(main, ["runs", "--workdir", str(tmp_path)])
    assert result.exit_code == 0
    assert "no launches under" in result.output


def test_runs_tabulates_name_host_and_state(monkeypatch, tmp_path):
    monkeypatch.setattr("shinobi.offload.ssh.subprocess.run", lambda *a, **k: _FakeProc(stdout="RUNNING\n"))
    _write_handle(tmp_path, "my.selfcal", launched_at=1_700_000_000)
    result = CliRunner().invoke(main, ["runs", "--workdir", str(tmp_path)])
    assert result.exit_code == 0
    assert "my.selfcal" in result.output
    assert "cluster" in result.output
    assert "RUNNING" in result.output
    assert "1 launch, 1 running" in result.output


def test_runs_reports_a_failing_exit_code(monkeypatch, tmp_path):
    monkeypatch.setattr("shinobi.offload.ssh.subprocess.run", lambda *a, **k: _FakeProc(stdout="137\n1700000100\n"))
    _write_handle(tmp_path, "big.image", launched_at=1_700_000_000)
    result = CliRunner().invoke(main, ["runs", "--workdir", str(tmp_path)])
    assert "FINISHED (137)" in result.output
    # Measured to when it finished (100s), not to now -- otherwise the
    # number grows every time the table is drawn.
    assert "00:01:40" in result.output


def test_runs_json_carries_the_structured_state(monkeypatch, tmp_path):
    monkeypatch.setattr("shinobi.offload.ssh.subprocess.run", lambda *a, **k: _FakeProc(stdout="0\n1700000100\n"))
    _write_handle(tmp_path, "my.selfcal", launched_at=1_700_000_000)
    result = CliRunner().invoke(main, ["runs", "--workdir", str(tmp_path), "--json"])
    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert payload[0]["name"] == "my.selfcal"
    assert payload[0]["state"] == "FINISHED"
    assert payload[0]["exit_code"] == 0


def test_runs_no_probe_makes_no_ssh_calls(monkeypatch, tmp_path):
    """The offline listing: useful on a laptop with no route to the
    cluster, and it must genuinely not reach for one.
    """
    calls = []
    monkeypatch.setattr("shinobi.offload.ssh.subprocess.run", lambda *a, **k: calls.append(a) or _FakeProc())
    _write_handle(tmp_path, "my.selfcal", launched_at=1_700_000_000)
    result = CliRunner().invoke(main, ["runs", "--workdir", str(tmp_path), "--no-probe"])
    assert result.exit_code == 0
    assert calls == []
    assert "my.selfcal" in result.output


def test_runs_survives_one_unreachable_host(monkeypatch, tmp_path):
    monkeypatch.setattr("shinobi.offload.ssh.subprocess.run", lambda *a, **k: _FakeProc(returncode=255, stderr="no route"))
    _write_handle(tmp_path, "my.selfcal", launched_at=1_700_000_000)
    result = CliRunner().invoke(main, ["runs", "--workdir", str(tmp_path)])
    assert result.exit_code == 0
    assert "UNKNOWN" in result.output


def test_logs_names_an_unknown_run_helpfully(tmp_path):
    result = CliRunner().invoke(main, ["logs", "nope", "--workdir", str(tmp_path)])
    assert result.exit_code != 0
    assert "no launch named 'nope'" in result.output
    assert "stimela-ninja runs" in result.output


def test_logs_prints_a_header_and_the_tail(monkeypatch, tmp_path):
    monkeypatch.setattr("shinobi.offload.ssh.subprocess.run", lambda *a, **k: _FakeProc(stdout="0\n1700000100\n"))

    class _Tail:
        stdout = stderr = None

        def __init__(self):
            self._lines = ["first line\n", "second line\n"]
            self.returncode = None
            self.stdout = self
            self.stderr = self

        def readline(self):
            return self._lines.pop(0) if self._lines else ""

        def close(self):
            pass

        def poll(self):
            return self.returncode

        def terminate(self):
            self.returncode = -15

        def kill(self):
            self.terminate()

        def wait(self, timeout=None):
            return self.returncode

    monkeypatch.setattr(tracking.subprocess, "Popen", lambda *a, **k: _Tail())
    _write_handle(tmp_path, "my.selfcal", launched_at=1_700_000_000)
    result = CliRunner().invoke(main, ["logs", "my.selfcal", "--workdir", str(tmp_path)])
    assert result.exit_code == 0
    assert "my.selfcal" in result.output
    assert "cluster" in result.output
    assert "first line" in result.output
    assert "second line" in result.output


def test_logs_follow_of_a_finished_run_does_not_wait(monkeypatch, tmp_path):
    """`--follow` on a run that already ended must print its tail and
    return. A `tail -F` of a file nobody will append to again never ends
    on its own, so this is the difference between a command and a hang.
    """
    monkeypatch.setattr("shinobi.offload.ssh.subprocess.run", lambda *a, **k: _FakeProc(stdout="0\n1700000100\n"))
    seen = {}

    class _Tail:
        def __init__(self):
            self._lines = ["done\n"]
            self.returncode = None
            self.stdout = self
            self.stderr = self

        def readline(self):
            return self._lines.pop(0) if self._lines else ""

        def close(self):
            pass

        def poll(self):
            return self.returncode

        def terminate(self):
            self.returncode = -15

        def kill(self):
            self.terminate()

        def wait(self, timeout=None):
            return self.returncode

    def fake_popen(argv, **kwargs):
        seen["argv"] = argv
        return _Tail()

    monkeypatch.setattr(tracking.subprocess, "Popen", fake_popen)
    _write_handle(tmp_path, "my.selfcal", launched_at=1_700_000_000)

    finished = threading.Event()

    def _run():
        try:
            return CliRunner().invoke(main, ["logs", "my.selfcal", "--follow", "--workdir", str(tmp_path)])
        finally:
            finished.set()

    result_box = {}
    thread = threading.Thread(target=lambda: result_box.update(r=_run()), daemon=True)
    thread.start()
    assert finished.wait(20), "`logs --follow` hung on a run that had already finished"

    result = result_box["r"]
    assert result.exit_code == 0
    assert "already finished" in result.output
    # No `-F`: there is nothing left to wait for.
    assert "-F" not in seen["argv"][-1]


# --- unique launches --------------------------------------------------


_FIRST = "1111aaaa-0000-4000-8000-000000000000"
_SECOND = "2222bbbb-0000-4000-8000-000000000000"


def _publish(base, launch_id, name="my.selfcal", **extra):
    return tracking.publish_handle(base, {**_HANDLE, "name": name, "launch_id": launch_id, **extra})


class _Tail:
    def __init__(self, lines=()):
        self._lines = list(lines)
        self.returncode = None
        self.stdout = self
        self.stderr = self

    def readline(self):
        return self._lines.pop(0) if self._lines else ""

    def close(self):
        pass

    def poll(self):
        return self.returncode

    def terminate(self):
        self.returncode = -15

    def kill(self):
        self.terminate()

    def wait(self, timeout=None):
        return self.returncode


def test_runs_shows_an_id_column_and_lists_every_relaunch(tmp_path):
    _publish(tmp_path, _FIRST, launched_at=1_700_000_000)
    _publish(tmp_path, _SECOND, launched_at=1_700_000_100)
    _write_handle(tmp_path, "legacy.run", launched_at=1_600_000_000)
    result = CliRunner().invoke(main, ["runs", "--workdir", str(tmp_path), "--no-probe"])
    assert result.exit_code == 0, result.output
    assert result.output.splitlines()[0].split()[:2] == ["ID", "NAME"]
    lines = [line for line in result.output.splitlines() if "my.selfcal" in line]
    assert [line.split()[0] for line in lines] == ["1111aaaa", "2222bbbb"]
    legacy = next(line for line in result.output.splitlines() if "legacy.run" in line)
    assert legacy.split()[0] == "-"
    assert "3 launches" in result.output


_WORKFLOW = "3333cccc-0000-4000-8000-000000000000"


def _write_mixed_pointer(base):
    path = base / ".shinobi" / _WORKFLOW / "handle.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"engine": "slurm", "mixed": True, "recipe": "noise", "submission": "/s", "jobs": {}, "launched_at": 1_650_000_000}))
    return path


def test_runs_json_carries_the_launch_id(tmp_path):
    _publish(tmp_path, _FIRST, launched_at=1_700_000_000)
    _write_handle(tmp_path, "legacy.run", launched_at=1_600_000_000)
    _write_mixed_pointer(tmp_path)
    result = CliRunner().invoke(main, ["runs", "--workdir", str(tmp_path), "--json", "--no-probe"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert [(row["name"], row["id"], row["workflow_id"]) for row in payload] == [
        ("legacy.run", None, None),
        ("noise", None, _WORKFLOW),
        ("my.selfcal", _FIRST, None),
    ]


def test_runs_marks_a_mixed_workflow_id_as_not_a_launch_id(tmp_path):
    _write_mixed_pointer(tmp_path)
    result = CliRunner().invoke(main, ["runs", "--workdir", str(tmp_path), "--no-probe"])
    assert result.exit_code == 0, result.output
    row = next(line for line in result.output.splitlines() if "noise" in line)
    assert row.split()[0] == "wf:3333cccc"


def test_logs_by_name_follows_the_latest_launch(monkeypatch, tmp_path):
    monkeypatch.setattr("shinobi.offload.ssh.subprocess.run", lambda *a, **k: _FakeProc(stdout="0\n1700000100\n"))
    seen = {}

    def fake_popen(argv, **kwargs):
        seen["argv"] = argv
        return _Tail(["done\n"])

    monkeypatch.setattr(tracking.subprocess, "Popen", fake_popen)
    _publish(tmp_path, _FIRST, launched_at=1_700_000_000, log_file="old.log")
    _publish(tmp_path, _SECOND, launched_at=1_700_000_050, log_file="new.log")
    result = CliRunner().invoke(main, ["logs", "my.selfcal", "--workdir", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert "/scratch/run/new.log" in seen["argv"][-1]
    assert "old.log" not in seen["argv"][-1]


def test_logs_reports_an_ambiguous_id_prefix(tmp_path):
    _publish(tmp_path, "abcd1111-0000-4000-8000-000000000000", name="one")
    _publish(tmp_path, "abcd2222-0000-4000-8000-000000000000", name="two")
    result = CliRunner().invoke(main, ["logs", "abcd", "--workdir", str(tmp_path)])
    assert result.exit_code != 0
    assert "'abcd' matches 2 launches" in result.output
    assert "abcd1111" in result.output and "abcd2222" in result.output
    assert "Traceback" not in result.output


def test_status_accepts_a_name_or_an_id_as_well_as_a_path(monkeypatch, tmp_path):
    monkeypatch.setattr("shinobi.offload.ssh.subprocess.run", lambda *a, **k: _FakeProc(stdout="RUNNING\n"))
    path = _publish(tmp_path, _FIRST, launched_at=1_700_000_000)
    for ref in (str(path), str(path.parent), "my.selfcal", _FIRST, _FIRST[:8]):
        result = CliRunner().invoke(main, ["status", ref, "--workdir", str(tmp_path)])
        assert result.exit_code == 0, (ref, result.output)
        assert result.output.strip() == "RUNNING"


def test_status_names_an_unknown_run_helpfully(tmp_path):
    result = CliRunner().invoke(main, ["status", "nope", "--workdir", str(tmp_path)])
    assert result.exit_code != 0
    assert "no launch named 'nope'" in result.output


# --- handle data is data, not markup ------------------------------------


_MARKUP = "a[/x]b[bold]c"


def test_runs_prints_markup_in_handle_data_literally(tmp_path):
    """A `[` in a handle's name or host used to be parsed as rich markup,
    and a closing tag with no opener crashed the whole listing.
    """
    _publish(tmp_path, _FIRST, name=_MARKUP, host="h[/y]", launched_at=1_700_000_000)
    result = CliRunner().invoke(main, ["runs", "--workdir", str(tmp_path), "--no-probe"])
    assert result.exit_code == 0, result.output
    assert _MARKUP in result.output
    assert "h[/y]" in result.output


def test_logs_prints_markup_in_handle_data_literally(monkeypatch, tmp_path):
    monkeypatch.setattr("shinobi.offload.ssh.subprocess.run", lambda *a, **k: _FakeProc(stdout="0\n1700000100\n"))
    monkeypatch.setattr(tracking.subprocess, "Popen", lambda *a, **k: _Tail(["done\n"]))
    _publish(tmp_path, _FIRST, name=_MARKUP, host="h[/y]", path="/p[/z]", log_file="l[/w].log", launched_at=1_700_000_000)
    result = CliRunner().invoke(main, ["logs", _FIRST[:8], "--workdir", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert _MARKUP in result.output
    assert "h[/y]" in result.output
    assert "/p[/z]/l[/w].log" in result.output


# --- the wf: form ---------------------------------------------------------


def test_status_and_logs_accept_the_wf_form_runs_displays(monkeypatch, tmp_path):
    monkeypatch.setattr("shinobi.offload.mixed.mixed_status", lambda handle: tracking.RunState(tracking.RUNNING, detail="d"))
    _write_mixed_pointer(tmp_path)
    shown = CliRunner().invoke(main, ["runs", "--workdir", str(tmp_path), "--no-probe"])
    displayed = next(line for line in shown.output.splitlines() if "noise" in line).split()[0]
    assert displayed == "wf:3333cccc"
    for ref in (displayed, "wf:3333", f"wf:{_WORKFLOW}"):
        result = CliRunner().invoke(main, ["status", ref, "--workdir", str(tmp_path)])
        assert result.exit_code == 0, (ref, result.output)
        assert "RUNNING" in result.output


# --- undecodable handles ----------------------------------------------------


def _write_undecodable(base):
    path = base / ".shinobi" / "binary" / "handle.json"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"\xff\xfe{")
    return path


def test_runs_skips_an_undecodable_handle(tmp_path):
    _write_undecodable(tmp_path)
    _publish(tmp_path, _FIRST, launched_at=1_700_000_000)
    result = CliRunner().invoke(main, ["runs", "--workdir", str(tmp_path), "--no-probe"])
    assert result.exit_code == 0, result.output
    assert "my.selfcal" in result.output
    assert "1 launch," in result.output


def test_status_and_logs_report_an_undecodable_handle_path(tmp_path):
    path = _write_undecodable(tmp_path)
    for command in ("status", "logs"):
        result = CliRunner().invoke(main, [command, str(path)])
        assert result.exit_code == 1, (command, result.output)
        assert f"cannot read handle {str(path)!r}" in result.output
        assert "Traceback" not in result.output


# --- terminal control characters in handle data ---------------------------------


_ESCAPED_NAME = "\x1b[31mred\x9b2J"


def _assert_no_controls(output, *shown):
    assert "\x1b" not in output and "\x9b" not in output and "\x07" not in output
    for text in shown:
        assert text in output


def test_handle_data_cannot_send_terminal_escapes(monkeypatch, tmp_path):
    """rich `Text` passes ESC sequences through untouched; a handle's strings
    are shown with control characters escaped instead of acted on.
    """
    monkeypatch.setattr("shinobi.offload.ssh.subprocess.run", lambda *a, **k: _FakeProc(stdout="1\n1700000100\n"))
    monkeypatch.setattr(tracking.subprocess, "Popen", lambda *a, **k: _Tail(["done\n"]))
    _publish(tmp_path, _FIRST, name=_ESCAPED_NAME, host="h\x1b]0;title\x07", path="/p\x1b[2J", log_file="l.log", launched_at=1_700_000_000)

    runs = CliRunner().invoke(main, ["runs", "--workdir", str(tmp_path), "--no-probe"])
    assert runs.exit_code == 0, runs.output
    _assert_no_controls(runs.output, "\\x1b[31mred\\x9b2J", "h\\x1b]0;title\\x07")

    logs = CliRunner().invoke(main, ["logs", _FIRST[:8], "--workdir", str(tmp_path)])
    assert logs.exit_code == 0, logs.output
    _assert_no_controls(logs.output, "\\x1b[31mred\\x9b2J", "h\\x1b]0;title\\x07", "/p\\x1b[2J/l.log")

    status = CliRunner().invoke(main, ["status", _FIRST, "--workdir", str(tmp_path)])
    assert status.exit_code == 0, status.output
    _assert_no_controls(status.output, "FINISHED (exit 1) -- see /p\\x1b[2J/l.log")

    # `--json` is left alone: JSON escaping already makes it inert.
    as_json = CliRunner().invoke(main, ["runs", "--workdir", str(tmp_path), "--no-probe", "--json"])
    assert json.loads(as_json.output)[0]["name"] == _ESCAPED_NAME


def test_ambiguity_listing_escapes_handle_names(tmp_path):
    _publish(tmp_path, "abcd1111-0000-4000-8000-000000000000", name=_ESCAPED_NAME)
    _publish(tmp_path, "abcd2222-0000-4000-8000-000000000000", name="two")
    result = CliRunner().invoke(main, ["logs", "abcd", "--workdir", str(tmp_path)])
    assert result.exit_code == 1
    _assert_no_controls(result.output, "\\x1b[31mred\\x9b2J")


# --- worker submissions and plain Slurm handles ----------------------------


_WORKER_WF = "4444dddd-0000-4000-8000-000000000000"


def _write_worker_pointer(base, **extra):
    path = base / ".shinobi" / _WORKER_WF / "handle.json"
    path.parent.mkdir(parents=True)
    record = {
        "schema_version": 1,
        "engine": "slurm-worker",
        "workflow_id": _WORKER_WF,
        "recipe": "worker-pipe",
        "submission": f"/shared/submissions/{_WORKER_WF}",
        "launched_at": 1_650_000_000,
        "jobs": {},
    }
    path.write_text(json.dumps({**record, **extra}))
    return path


def _worker_status(monkeypatch, state):
    seen = []

    def status(handle, *, workflow_id=None):
        seen.append(workflow_id)
        return state

    monkeypatch.setattr("shinobi.offload.worker.worker_status", status)
    return seen


def test_runs_lists_a_worker_submission_by_its_workflow_id(monkeypatch, tmp_path):
    seen = _worker_status(monkeypatch, tracking.RunState(tracking.RUNNING, detail="write=RUNNING"))
    path = _write_worker_pointer(tmp_path)
    table = CliRunner().invoke(main, ["runs", "--workdir", str(tmp_path)])
    assert table.exit_code == 0, table.output
    row = next(line for line in table.output.splitlines() if "worker-pipe" in line).split()
    assert row[:4] == ["wf:4444dddd", "worker-pipe", "(slurm-worker)", "RUNNING"]
    as_json = CliRunner().invoke(main, ["runs", "--workdir", str(tmp_path), "--json"])
    (record,) = json.loads(as_json.output)
    assert record["id"] is None
    assert record["workflow_id"] == _WORKER_WF
    assert record["engine"] == "slurm-worker"
    assert record["handle"] == str(path)
    assert record["state"] == "RUNNING" and record["detail"] == "write=RUNNING"
    assert seen == [_WORKER_WF, _WORKER_WF]


def test_status_of_a_worker_prints_the_state_and_escaped_detail(monkeypatch, tmp_path):
    seen = _worker_status(monkeypatch, tracking.RunState(tracking.UNKNOWN, detail="write=\x1b[2JCOMPLETED; run: env x"))
    _write_worker_pointer(tmp_path)
    result = CliRunner().invoke(main, ["status", "wf:4444dddd", "--workdir", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert result.output.splitlines() == ["UNKNOWN", "write=\\x1b[2JCOMPLETED; run: env x"]
    _assert_no_controls(result.output)
    assert seen == [_WORKER_WF]


def test_status_of_a_submission_from_before_pointers_by_its_directory(monkeypatch, tmp_path):
    seen = _worker_status(monkeypatch, tracking.RunState(tracking.FINISHED, exit_code=0, detail="write=succeeded"))
    submission = tmp_path / "submissions" / _WORKER_WF
    submission.mkdir(parents=True)
    (submission / "handle.json").write_text(
        json.dumps({"schema_version": 1, "engine": "slurm-worker", "recipe": "worker-pipe", "submission": str(submission), "jobs": {"write": "1"}})
    )
    for ref in (str(submission), str(submission / "handle.json")):
        result = CliRunner().invoke(main, ["status", ref])
        assert result.exit_code == 0, result.output
        assert result.output.splitlines() == ["FINISHED (success)", "write=succeeded"]
    assert seen == [_WORKER_WF, _WORKER_WF]


def test_plain_slurm_status_reports_each_job(monkeypatch, tmp_path):
    monkeypatch.setattr("shinobi.offload.slurm.query_job_states", lambda jobs: dict.fromkeys(jobs, "PENDING"))
    _write_handle(tmp_path, "pipe", engine="slurm", jobs={"make": "101", "use": "102"})
    result = CliRunner().invoke(main, ["status", "pipe", "--workdir", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert result.output.splitlines() == ["make: PENDING", "use: PENDING"]


def test_plain_slurm_status_with_a_malformed_handle_is_an_error_not_a_traceback(monkeypatch, tmp_path):
    def refuse(*args, **kwargs):
        raise AssertionError("no scheduler command for a malformed handle")

    monkeypatch.setattr("subprocess.run", refuse)
    for jobs in ({"make": "-j"}, ["101"], {}, None):
        path = _write_handle(tmp_path, "pipe", engine="slurm", jobs=jobs)
        result = CliRunner().invoke(main, ["status", str(path)])
        assert result.exit_code == 1, (jobs, result.output)
        assert "cannot read handle" in result.output
        assert "Traceback" not in result.output
        assert isinstance(result.exception, SystemExit)  # a ClickException, not an escaped error


def test_logs_of_a_worker_print_lines_prefixed_with_their_file(monkeypatch, tmp_path):
    _worker_status(monkeypatch, tracking.RunState(tracking.RUNNING))
    seen = []

    def follow_worker(handle, *, workflow_id=None, lines=40, wait=True, stop=None):
        seen.append((workflow_id, wait))
        yield "[write.out] hello"
        yield "[finalize.err] done"

    monkeypatch.setattr("shinobi.offload.worker.follow_worker", follow_worker)
    _write_worker_pointer(tmp_path)
    result = CliRunner().invoke(main, ["logs", "wf:4444", "--workdir", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert "[write.out] hello" in result.output
    assert "[finalize.err] done" in result.output
    assert seen == [(_WORKER_WF, False)]


def test_logs_follow_of_a_worker_ends_itself_without_a_second_watcher(monkeypatch, tmp_path):
    """The follower checks the run, so the CLI must not poll it as well, and
    lines written as the run ends must still be shown.
    """
    from shinobi.offload import worker

    log = tmp_path / "write.out"
    log.write_text("one\n")
    probes = []

    def status(handle, *, workflow_id=None):
        probes.append(threading.current_thread())
        if len(probes) < 3:
            return tracking.RunState(tracking.RUNNING)
        if len(probes) == 3:
            with log.open("a") as stream:
                stream.write("last\n")
        return tracking.RunState(tracking.FINISHED, exit_code=0)

    passes = []

    def paths():
        passes.append(1)
        assert len(passes) < 1000, "the follow never noticed that the run ended"
        return [log]

    def follow_worker(handle, *, workflow_id=None, lines=40, wait=True, stop=None):
        return tracking.follow_files(paths, root=tmp_path, lines=lines, wait=wait, stop=stop, state=lambda: worker.worker_status(handle), poll=0.01, recheck=0.05)

    monkeypatch.setattr(worker, "worker_status", status)
    monkeypatch.setattr(worker, "follow_worker", follow_worker)
    started = []
    thread = threading.Thread
    monkeypatch.setattr(threading, "Thread", lambda *args, **kwargs: started.append(kwargs) or thread(*args, **kwargs))
    _write_worker_pointer(tmp_path)
    result = CliRunner().invoke(main, ["logs", "wf:4444", "--follow", "--workdir", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert "[write.out] one" in result.output and "[write.out] last" in result.output
    assert "FINISHED (0)" in result.output
    assert started == []
    # Header, two checks while following, and the final state.
    assert len(probes) == 4


def test_status_follows_a_symlink_the_operator_made_to_a_handle(monkeypatch, tmp_path):
    monkeypatch.setattr("shinobi.offload.ssh.subprocess.run", lambda *a, **k: _FakeProc(stdout="RUNNING\n"))
    link = tmp_path / "my-run.json"
    link.symlink_to(_write_handle(tmp_path, "pipe"))
    result = CliRunner().invoke(main, ["status", str(link)])
    assert result.exit_code == 0, result.output
    assert result.output.strip() == "RUNNING"


def test_status_of_a_planted_fifo_is_an_error_not_a_hang(tmp_path):
    from tests._bounded import bounded

    (tmp_path / "planted").mkdir()
    fifo = tmp_path / "planted" / "handle.json"
    os.mkfifo(fifo)
    for ref in (fifo, fifo.parent):
        result = bounded(lambda ref=ref: CliRunner().invoke(main, ["status", str(ref), "--workdir", str(tmp_path)]))
        assert result.exit_code == 1
        assert "cannot read handle" in result.output


def test_runs_lists_every_launch_beside_hostile_handles(monkeypatch, tmp_path):
    """Each of these once ended the whole listing with a traceback."""
    monkeypatch.setattr("shinobi.offload.ssh.subprocess.run", lambda *a, **k: _FakeProc(stdout="RUNNING\n"))
    _write_handle(tmp_path, "good")
    hostile = {
        "path": '{"engine": "ssh", "host": "h", "path": 5, "pid": "1", "exit_file": "e"}',
        "huge-time": '{"engine": "ssh", "host": "h", "path": "/p", "pid": "1", "exit_file": "e", "launched_at": %s}' % ("9" * 400),
        "infinite": '{"engine": "ssh", "host": "h", "path": "/p", "pid": "1", "exit_file": "e", "launched_at": -1e999}',
        "surrogate": '{"engine": "slurm-worker", "recipe": "\\ud800"}',
    }
    for name, text in hostile.items():
        (tmp_path / ".shinobi" / name).mkdir()
        (tmp_path / ".shinobi" / name / "handle.json").write_text(text)
    for extra in ([], ["--no-probe"], ["--json"]):
        result = CliRunner().invoke(main, ["runs", "--workdir", str(tmp_path), *extra])
        assert result.exit_code == 0, (extra, result.exception)
        assert "good" in result.output
    table = CliRunner().invoke(main, ["runs", "--workdir", str(tmp_path)]).output
    assert "5 launches" in table
    assert "\\ud800" in table


def test_status_of_a_malformed_ssh_handle_says_so(tmp_path):
    path = tmp_path / "handle.json"
    path.write_text('{"engine": "ssh", "host": "h"}')
    result = CliRunner().invoke(main, ["status", str(path)])
    assert result.exit_code == 0, result.exception
    assert "UNKNOWN" in result.output and "malformed handle" in result.output


def test_logs_follow_of_an_unknown_run_does_not_claim_it_finished(monkeypatch, tmp_path):
    _worker_status(monkeypatch, tracking.RunState(tracking.UNKNOWN, detail="incomplete"))
    monkeypatch.setattr("shinobi.offload.worker.follow_worker", lambda *args, **kwargs: (line for line in ["[write.out] hi"]))
    _write_worker_pointer(tmp_path)
    result = CliRunner().invoke(main, ["logs", "wf:4444", "--follow", "--workdir", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert "finished" not in result.output
    assert "state is unknown" in result.output


def test_logs_follow_reports_an_unreachable_scheduler_at_the_end_without_a_traceback(monkeypatch, tmp_path):
    from shinobi.exceptions import BackendError

    answers = [tracking.RunState(tracking.RUNNING)]

    def status(handle, *, workflow_id=None):
        if answers:
            return answers.pop()
        raise BackendError("could not query Slurm: down")

    monkeypatch.setattr("shinobi.offload.worker.worker_status", status)
    monkeypatch.setattr("shinobi.offload.worker.follow_worker", lambda *args, **kwargs: (line for line in ["[write.out] hi"]))
    _write_worker_pointer(tmp_path)
    result = CliRunner().invoke(main, ["logs", "wf:4444", "--follow", "--workdir", str(tmp_path)])
    assert result.exit_code == 1
    assert "[write.out] hi" in result.output
    assert "could not query Slurm" in result.output
    assert isinstance(result.exception, SystemExit)
