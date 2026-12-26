"""Tests for `ninja cancel`: which launch a reference means, and what is said
and returned for each outcome. The host's answer is mocked here; what it does
to real processes is in `test_offload_cancel.py`.
"""

from __future__ import annotations

import subprocess

import pytest
from click.testing import CliRunner

from shinobi.cli import main
from shinobi.offload import tracking

FIRST = "1111aaaa-0000-4000-8000-000000000000"
SECOND = "2222bbbb-0000-4000-8000-000000000000"
NAME = "my.selfcal"


class _Host:
    """Stands in for `_ssh`, answering every cancel with `answer`."""

    def __init__(self):
        self.answer = "shinobi-cancel: STOPPED 130\n"
        self.returncode = 0
        self.stderr = ""
        self.commands: list[str] = []

    def __call__(self, host, command):
        self.commands.append(command)
        return subprocess.CompletedProcess([], self.returncode, self.answer, self.stderr)

    def cancelled(self) -> list[str]:
        """The launch each command named."""
        return [launch_id for command in self.commands for launch_id in (FIRST, SECOND) if f": shinobi-launch={launch_id}; " in command]


@pytest.fixture
def host(monkeypatch):
    fake = _Host()
    monkeypatch.setattr("shinobi.offload.ssh._ssh", fake)
    return fake


def _publish(base, launch_id=FIRST, name=NAME, **extra):
    record = {"engine": "ssh", "host": "cluster", "path": "/scratch/run", "pid": "4242", "log_file": "l.log", "exit_file": "e.exit", "wrapper_version": 1}
    return tracking.publish_handle(base, {**record, "name": name, "launch_id": launch_id, **extra})


def _cancel(base, *args):
    result = CliRunner().invoke(main, ["cancel", *args, "--workdir", str(base)])
    assert "Traceback" not in result.output
    return result


# --- which launch ---------------------------------------------------------------


def test_cancel_accepts_an_id_a_prefix_a_name_or_a_path(host, tmp_path):
    path = _publish(tmp_path)
    _publish(tmp_path, SECOND, name="other")
    references = (FIRST, FIRST[:8], FIRST[:4], NAME, str(path), str(path.parent))
    for reference in references:
        result = _cancel(tmp_path, reference)
        assert result.exit_code == 0, (reference, result.output)
        assert result.output == f"stopped {NAME} ({FIRST}) on cluster: exit 130\n"
    assert host.cancelled() == [FIRST] * len(references)


def test_cancel_refuses_a_name_several_launches_share(host, tmp_path):
    _publish(tmp_path, FIRST, launched_at=100.0)
    _publish(tmp_path, SECOND, launched_at=200.0)
    result = _cancel(tmp_path, NAME)
    assert result.exit_code == 1
    assert f"'{NAME}' matches 2 launches" in result.output
    assert FIRST in result.output and SECOND in result.output
    assert "give the full launch id, or --latest for the newest" in result.output
    assert host.commands == []


def test_latest_cancels_the_newest_of_a_shared_name(host, tmp_path):
    _publish(tmp_path, SECOND, launched_at=200.0)
    _publish(tmp_path, FIRST, launched_at=100.0)
    result = _cancel(tmp_path, NAME, "--latest")
    assert result.exit_code == 0, result.output
    assert host.cancelled() == [SECOND]


@pytest.mark.parametrize("options", [[], ["--latest"]])
def test_cancel_refuses_a_name_that_spells_another_launchs_id(host, tmp_path, options):
    _publish(tmp_path, FIRST, launched_at=100.0)
    _publish(tmp_path, SECOND, name=FIRST[:8], launched_at=200.0)
    result = _cancel(tmp_path, FIRST[:8], *options)
    assert result.exit_code == 1
    assert FIRST in result.output and SECOND in result.output
    assert "give the full launch id" in result.output and "--latest" not in result.output
    assert host.commands == []


@pytest.mark.parametrize("options", [[], ["--latest"]])
@pytest.mark.parametrize("second", ["1111bbbb-0000-4000-8000-000000000000", SECOND])
def test_cancel_refuses_a_shared_name_that_spells_one_of_their_own_ids(host, tmp_path, options, second):
    _publish(tmp_path, FIRST, name="1111", launched_at=100.0)
    _publish(tmp_path, second, name="1111", launched_at=200.0)
    result = _cancel(tmp_path, "1111", *options)
    assert result.exit_code == 1
    assert FIRST in result.output and second in result.output
    assert "give the full launch id" in result.output and "--latest" not in result.output
    assert host.commands == []


def test_latest_accepts_a_shared_name_too_short_to_be_an_id_prefix(host, tmp_path):
    _publish(tmp_path, FIRST, name="111", launched_at=100.0)
    _publish(tmp_path, SECOND, name="111", launched_at=200.0)
    assert _cancel(tmp_path, "111", "--latest").exit_code == 0
    assert host.cancelled() == [SECOND]


@pytest.mark.parametrize("options", [[], ["--latest"]])
def test_cancel_refuses_an_ambiguous_id_prefix(host, tmp_path, options):
    _publish(tmp_path, "abcd1111-0000-4000-8000-000000000000", name="one")
    _publish(tmp_path, "abcd2222-0000-4000-8000-000000000000", name="two")
    result = _cancel(tmp_path, "abcd", *options)
    assert result.exit_code == 1
    assert "'abcd' matches 2 launches" in result.output and "--latest" not in result.output
    assert host.commands == []


def test_cancel_names_an_unknown_run_helpfully(host, tmp_path):
    result = _cancel(tmp_path, "nope")
    assert result.exit_code == 1
    assert "no launch named 'nope'" in result.output


def test_cancel_refuses_a_copied_handle(host, tmp_path):
    copied = tmp_path / "copy.json"
    copied.write_bytes(_publish(tmp_path).read_bytes())
    result = _cancel(tmp_path, str(copied))
    assert result.exit_code == 1
    assert f"records launch id '{FIRST}'" in result.output and "use the launch id from `stimela-ninja runs`" in result.output
    assert host.commands == []


def test_cancel_refuses_a_slurm_launch(host, tmp_path):
    tracking.publish_handle(tmp_path, {"engine": "slurm", "name": "pipe", "launch_id": FIRST, "jobs": {"a": "1"}})
    result = _cancel(tmp_path, "pipe")
    assert result.exit_code == 1
    assert "only `stimela-ninja run --remote` launches can be cancelled" in result.output and "scancel" in result.output
    assert host.commands == []


# --- what is said about the outcome -----------------------------------------------


@pytest.mark.parametrize(
    "answer, options, exit_code, said",
    [
        ("STOPPED 130", [], 0, "stopped {what}: exit 130"),
        (
            "STOPPED 143",
            [],
            0,
            "stopped {what}: exit 143. Either stimela-ninja had not started yet, or its launcher does not handle SIGTERM and may have left steps running; `stimela-ninja logs {same}`",
        ),
        ("STOPPED 0", [], 0, "{what} exited 0 after it was signalled\n"),
        (
            "STOPPED 1",
            [],
            1,
            "Error: {what} ended with exit 1 after it was signalled, not as an interrupted run does; a step may still be running. Read `stimela-ninja logs {same}`",
        ),
        ("STOPPED 137", [], 1, "Error: {what} ended with exit 137 after it was signalled"),
        ("FINISHED 0", [], 0, "{what} had already finished (exit 0); nothing to cancel"),
        ("FINISHED 1", [], 0, "{what} had already finished (exit 1); nothing to cancel"),
        ("REQUESTED", ["--wait", "0"], 0, "asked {what} to stop; not waiting for it"),
        (
            "REQUESTED",
            ["--wait", "5"],
            1,
            "Error: asked {what} to stop, but it had recorded no exit status after 5 s: it may still be stopping, or may have missed the signal. Check `stimela-ninja status {same}`. Cancelling again repeats the signal",
        ),
        ("GONE", [], 1, "Error: not cancelled on cluster: no process 4242 was found there"),
    ],
)
def test_cancel_reports_each_outcome(host, tmp_path, answer, options, exit_code, said):
    _publish(tmp_path)
    host.answer = f"shinobi-cancel: {answer}\n"
    result = _cancel(tmp_path, FIRST, *options)
    assert result.exit_code == exit_code
    assert result.output.startswith(said.format(what=f"{NAME} ({FIRST}) on cluster", same=f"{FIRST} --workdir {tmp_path}"))


def test_cancel_suggests_commands_that_find_the_same_launch(host, tmp_path, monkeypatch):
    """A bare launch id is looked up in the current directory only."""
    base = tmp_path / "a b"
    handle = _publish(base)
    host.answer = "shinobi-cancel: STOPPED 1\n"
    monkeypatch.chdir(tmp_path)
    for args, same in (
        ([FIRST, "--workdir", "a b"], f"{FIRST} --workdir 'a b'"),
        ([str(handle)], f"'{handle}'"),
        ([str(handle.parent.relative_to(tmp_path))], f"'a b/.shinobi/{FIRST}'"),
    ):
        assert f"Read `stimela-ninja logs {same}`" in CliRunner().invoke(main, ["cancel", *args]).output
    monkeypatch.chdir(base)
    assert f"Read `stimela-ninja logs {FIRST}`" in CliRunner().invoke(main, ["cancel", NAME]).output


def test_cancel_passes_the_wait_to_the_host(host, tmp_path):
    _publish(tmp_path)
    _cancel(tmp_path, FIRST)
    _cancel(tmp_path, FIRST, "--wait", "7")
    assert "; t=30; " in host.commands[0] and "; t=7; " in host.commands[1]


@pytest.mark.parametrize("wait", ["-1", "3601", "soon"])
def test_cancel_refuses_an_unusable_wait(host, tmp_path, wait):
    _publish(tmp_path)
    assert _cancel(tmp_path, FIRST, "--wait", wait).exit_code == 2
    assert host.commands == []


def test_cancel_does_not_claim_to_know_what_a_lost_connection_did(host, tmp_path):
    _publish(tmp_path)
    host.answer, host.returncode, host.stderr = "", 255, "Connection to cluster closed by remote host.\n"
    result = _cancel(tmp_path, FIRST)
    assert result.exit_code == 1
    assert "Connection to cluster closed by remote host." in result.output
    assert "may or may not have been signalled" in result.output
    assert "`stimela-ninja status` shows what became of it" in result.output


def test_interrupting_a_cancel_says_what_is_not_known(monkeypatch, tmp_path):
    _publish(tmp_path)

    def interrupted(host, command):
        raise KeyboardInterrupt

    monkeypatch.setattr("shinobi.offload.ssh._ssh", interrupted)
    result = _cancel(tmp_path, FIRST)
    assert result.exit_code == 130
    assert (
        result.output
        == f"interrupted while cancelling {NAME} ({FIRST}) on cluster; the run may or may not have been signalled. Check it with `stimela-ninja status {FIRST} --workdir {tmp_path}`\n"
    )


def test_cancel_escapes_control_characters_in_handle_data(host, tmp_path):
    _publish(tmp_path, FIRST, name="\x1b[31mred", launched_at=100.0)
    _publish(tmp_path, SECOND, name="\x1b[31mred", launched_at=200.0)
    shared = _cancel(tmp_path, "\x1b[31mred")
    stopped = _cancel(tmp_path, FIRST)
    host.answer = "shinobi-cancel: GONE\n"
    _publish(tmp_path, "3333cccc-0000-4000-8000-000000000000", name="gone", path="/p\x1b[2J")
    gone = _cancel(tmp_path, "gone")
    for result in (shared, stopped):
        assert "\x1b" not in result.output and "\\x1b[31mred" in result.output
    assert gone.exit_code == 1
    assert "\x1b" not in gone.output and "/p\\x1b[2J" in gone.output
