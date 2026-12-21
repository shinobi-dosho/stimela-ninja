import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from shinobi.backends import _stream
from shinobi.backends.slurm import SlurmBackend
from shinobi.backends.slurm_script import build_sbatch_script, sbatch_resource_opts
from shinobi.exceptions import BackendError
from shinobi.loaders import build_model
from shinobi.resources import Resources
from shinobi.steps.schema import Cab


def make_cab(**kwargs) -> Cab:
    kwargs.setdefault("name", "tool")
    kwargs.setdefault("command", "tool")
    kwargs.setdefault("inputs_model", build_model("In", {}))
    kwargs.setdefault("outputs_model", build_model("Out", {}))
    return Cab(**kwargs)


def test_script_contains_sbatch_directives_and_command():
    backend = SlurmBackend(container_runtime=None, workdir="/work", sbatch_opts={"time": "01:00:00"})
    script = backend._script(make_cab(), ["tool", "--x", "1"], {}, Path("/tmp/out.log"), Path("/tmp/err.log"))
    assert script.startswith("#!/bin/bash\n")
    assert "#SBATCH --job-name=tool" in script
    assert "#SBATCH --chdir=/work" in script
    assert "#SBATCH --output=/tmp/out.log" in script
    assert "#SBATCH --error=/tmp/err.log" in script
    assert "#SBATCH --time=01:00:00" in script
    assert script.strip().endswith("tool --x 1")


def test_unsafe_cab_name_is_rejected():
    """Regression test: the backend used to interpolate `cab.name` (which
    can come from an untrusted YAML cab definition) straight into a `#SBATCH` line
    with no charset check, unlike the offload compiler's `_safe` -- a
    newline in the name could inject arbitrary further directives. Now both
    go through the same `shinobi.backends.slurm_script.safe_slurm_name`.
    """
    backend = SlurmBackend(container_runtime=None, workdir="/work")
    with pytest.raises(BackendError, match="unsafe"):
        backend._script(make_cab(name="tool\ninjected"), ["tool"], {}, Path("/tmp/o"), Path("/tmp/e"))


def test_unsafe_sbatch_option_key_is_rejected():
    backend = SlurmBackend(container_runtime=None, workdir="/work", sbatch_opts={"time\ninjected": "1"})
    with pytest.raises(BackendError, match="unsafe"):
        backend._script(make_cab(), ["tool"], {}, Path("/tmp/o"), Path("/tmp/e"))


def test_script_wraps_command_in_apptainer_when_cab_has_image():
    backend = SlurmBackend(workdir="/work")
    script = backend._script(make_cab(image="tool:latest"), ["tool"], {}, Path("/tmp/o"), Path("/tmp/e"))
    assert "apptainer exec" in script
    assert "tool:latest" in script


def test_script_exports_thread_env_for_containerised_step(no_thread_env):
    """The job's container is told its core count just as a local one is."""
    backend = SlurmBackend(workdir="/work")
    cab = make_cab(image="tool:latest", resources=Resources(cpus=2.5))
    script = backend._script(cab, ["tool"], {}, Path("/tmp/o"), Path("/tmp/e"))
    assert "#SBATCH --cpus-per-task=3" in script
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        assert f"--env {var}=3" in script


def test_forwarded_host_value_is_quoted_in_the_script(no_thread_env, monkeypatch):
    """A forwarded value is the user's text, not ours: it must reach the job
    script as one shell word, never as script syntax.
    """
    import shlex

    odd = "4; touch /tmp/pwned $(id) 'q'"
    monkeypatch.setenv("OMP_NUM_THREADS", odd)
    backend = SlurmBackend(workdir="/work")
    cab = make_cab(image="tool:latest", resources=Resources(cpus=2))
    script = backend._script(cab, ["tool"], {}, Path("/tmp/o"), Path("/tmp/e"))
    assert shlex.quote(f"OMP_NUM_THREADS={odd}") in script
    command = next(line for line in script.splitlines() if line.startswith("exec apptainer ")).removeprefix("exec ")
    words = shlex.split(command)
    assert words[words.index(f"OMP_NUM_THREADS={odd}") - 1] == "--env"


def test_slurm_backend_takes_the_runs_config(no_thread_env, tmp_path):
    from shinobi.backends import get_backend
    from shinobi.config import AppConfig, ExecutionConfig

    backend = get_backend("slurm", config=AppConfig(execution=ExecutionConfig(limit_threads=False)), workdir="/work")
    cab = make_cab(image="tool:latest", resources=Resources(cpus=2))
    script = backend._script(cab, ["tool"], {}, Path("/tmp/o"), Path("/tmp/e"))
    assert "--cpus 2" in script
    assert "OMP_NUM_THREADS" not in script


def test_submit_returns_bare_job_id(monkeypatch):
    backend = SlurmBackend()

    def fake_run(argv, **kwargs):
        assert argv[0] == "sbatch"
        return subprocess.CompletedProcess(argv, 0, stdout="12345;cluster\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert backend._submit(Path("/tmp/job.sh")) == ("12345", "cluster")


def test_submit_names_no_cluster_for_a_local_job(monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda argv, **kwargs: subprocess.CompletedProcess(argv, 0, stdout="12345\n", stderr=""))
    assert SlurmBackend()._submit(Path("/tmp/job.sh")) == ("12345", None)


def test_submit_failure_raises_backend_error(monkeypatch):
    backend = SlurmBackend()
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda argv, **kwargs: subprocess.CompletedProcess(argv, 1, stdout="", stderr="bad script"),
    )
    with pytest.raises(BackendError):
        backend._submit(Path("/tmp/job.sh"))


def test_wait_ignores_batch_and_extern_steps_and_returns_exit_code(monkeypatch):
    backend = SlurmBackend(poll_interval=0)
    calls = {"n": 0}

    def fake_run(argv, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            out = "42|RUNNING|0:0\n42.batch|RUNNING|0:0\n42.extern|RUNNING|0:0\n"
        else:
            out = "42|COMPLETED|3:0\n42.batch|COMPLETED|3:0\n42.extern|COMPLETED|0:0\n"
        return subprocess.CompletedProcess(argv, 0, stdout=out, stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr("shinobi.backends.slurm.time.sleep", lambda s: None)
    assert backend._wait("42") == 3
    assert calls["n"] == 2


def test_run_end_to_end_returns_backendrun(monkeypatch):
    backend = SlurmBackend(container_runtime=None, poll_interval=0)
    cab = make_cab()

    def fake_run(argv, **kwargs):
        if argv[0] == "sbatch":
            script_text = Path(argv[-1]).read_text()
            out_path = next(line.split("=", 1)[1] for line in script_text.splitlines() if line.startswith("#SBATCH --output="))
            Path(out_path).write_text("answer=99\n")
            return subprocess.CompletedProcess(argv, 0, stdout="7;cluster\n", stderr="")
        if argv[0] == "sacct":
            return subprocess.CompletedProcess(argv, 0, stdout="7|COMPLETED|0:0\n", stderr="")
        raise AssertionError(f"unexpected command {argv}")

    monkeypatch.setattr(subprocess, "run", fake_run)
    run = backend.run(cab, ["tool"], {})
    assert run.success
    assert "answer=99" in run.stdout


# -- declared resource limits --


def test_script_emits_sbatch_directives_from_declaration():
    backend = SlurmBackend(container_runtime=None, workdir="/work")
    cab = make_cab(resources=Resources(cpus=4, memory="8GiB"))
    script = backend._script(cab, ["tool"], {}, Path("/tmp/out.log"), Path("/tmp/err.log"))
    assert "#SBATCH --cpus-per-task=4" in script
    assert f"#SBATCH --mem={8 * 1024}M" in script


def test_explicit_sbatch_opts_win_over_the_declaration():
    """An operator who has configured --mem for their cluster keeps it."""
    backend = SlurmBackend(container_runtime=None, workdir="/work", sbatch_opts={"mem": "64G"})
    cab = make_cab(resources=Resources(memory="8GiB"))
    script = backend._script(cab, ["tool"], {}, Path("/tmp/out.log"), Path("/tmp/err.log"))
    assert "#SBATCH --mem=64G" in script
    assert f"--mem={8 * 1024}M" not in script


def test_fractional_cpus_and_partial_megabytes_round_up():
    """Rounding down would allocate less than the local scheduler admitted."""
    assert sbatch_resource_opts(Resources(cpus=2.5)) == {"cpus-per-task": "3"}
    assert sbatch_resource_opts(Resources(memory=1024**2 + 1)) == {"mem": "2M"}
    assert sbatch_resource_opts(None) == {}
    assert sbatch_resource_opts(Resources()) == {}


# -- an interrupted step cancels its job --


class FakeSlurm:
    """Job 42, which is interrupted as soon as it is first polled.

    After `scancel` it takes `completing` looks of `squeue` to go away, while
    `sacct` calls it cancelled from the start, as the real one does.
    """

    def __init__(self, completing=2, sbatch="42\n", scancel=(0,), squeue_error=None, on_sbatch=None):
        self.calls = []
        self.completing, self.sbatch, self.scancel, self.squeue_error, self.on_sbatch = completing, sbatch, list(scancel), squeue_error, on_sbatch
        self.cancelled = False

    def named(self, command):
        return [argv for argv in self.calls if argv[0] == command]

    def run(self, argv, **kwargs):
        self.calls.append(argv)
        code, out, err = 0, "", ""
        if argv[0] == "sbatch":
            out = self.sbatch
            if self.on_sbatch is not None:
                self.on_sbatch()
        elif argv[0] == "sacct":
            if not self.cancelled:
                _stream.terminate_all()
            out = f"42|{'CANCELLED by 0' if self.cancelled else 'RUNNING'}|0:0\n"
        elif argv[0] == "scancel":
            code = self.scancel.pop(0) if len(self.scancel) > 1 else self.scancel[0]
            err = "no" if code else ""
            self.cancelled = self.cancelled or code == 0
        elif self.squeue_error is not None:
            code, err = 1, self.squeue_error
        elif not self.cancelled:
            out = "RUNNING\n"
        elif self.completing > 0:
            self.completing -= 1
            out = "COMPLETING\n"
        return subprocess.CompletedProcess(argv, code, out, err)


@pytest.fixture
def interrupted(monkeypatch):
    """Run a step on a recipe's worker against a `FakeSlurm`; what it raised."""
    monkeypatch.setattr("shinobi.backends.slurm.time.sleep", lambda s: None)
    monkeypatch.setattr("shinobi.backends.slurm.CANCEL_SECONDS", 0.2)
    monkeypatch.setattr(_stream, "_TERMINATE_CALLS", 0)
    _stream._IMPATIENT.clear()
    _stream.forget_unconfirmed()

    def run(fake):
        monkeypatch.setattr("shinobi.backends.slurm.subprocess.run", fake.run)
        with pytest.raises(BaseException) as caught:
            _stream.run_for(_stream.run_start(), SlurmBackend(container_runtime=None, workdir="/work").run, make_cab(), ["tool"], {}, label="r.tool")
        return caught.value

    yield run
    _stream._IMPATIENT.clear()
    _stream.forget_unconfirmed()


def test_an_interrupted_step_cancels_its_job_and_waits_until_it_is_gone(interrupted):
    slurm = FakeSlurm(completing=3)
    assert isinstance(interrupted(slurm), _stream.RunStopped)
    assert slurm.named("scancel") == [["scancel", "42"]]
    assert len(slurm.named("squeue")) == 4, "it did not wait for squeue to stop listing the job"
    assert _stream.still_running() == []


def test_a_job_that_does_not_end_is_reported(interrupted, caplog):
    slurm = FakeSlurm(completing=10**9)
    error = interrupted(slurm)
    assert isinstance(error, _stream.TeardownIncomplete) and "Slurm job 42" in str(error)
    assert "was cancelled but has not ended yet" in caplog.text
    assert _stream.still_running() == ["r.tool (Slurm job 42)"]


def test_a_failed_scancel_is_repeated(interrupted):
    slurm = FakeSlurm(scancel=(1, 1, 0))
    assert isinstance(interrupted(slurm), _stream.RunStopped)
    assert len(slurm.named("scancel")) == 3


def test_a_job_that_cannot_be_cancelled_is_reported(interrupted, caplog):
    assert isinstance(interrupted(FakeSlurm(scancel=(1,))), _stream.TeardownIncomplete)
    assert "could NOT be cancelled" in caplog.text


def test_not_being_able_to_ask_slurm_is_not_confirmation(interrupted):
    slurm = FakeSlurm(squeue_error="slurm_load_jobs error: Unable to contact slurm controller (connect failure)")
    assert isinstance(interrupted(slurm), _stream.TeardownIncomplete)
    assert _stream.still_running() == ["r.tool (Slurm job 42)"]


def test_a_job_the_controller_has_forgotten_is_over(interrupted):
    assert isinstance(interrupted(FakeSlurm(squeue_error="slurm_load_jobs error: Invalid job id specified")), _stream.RunStopped)


def test_a_job_on_another_cluster_is_cancelled_there(interrupted):
    """The same id may be a different job on the local one."""
    slurm = FakeSlurm(sbatch="42;far\n")
    assert isinstance(interrupted(slurm), _stream.RunStopped)
    assert slurm.named("scancel") == [["scancel", "--clusters=far", "42"]]
    assert all("--clusters=far" in argv for argv in slurm.named("squeue"))


def test_a_second_interrupt_ends_the_wait_for_the_job(interrupted, monkeypatch):
    monkeypatch.setattr("shinobi.backends.slurm.CANCEL_SECONDS", 3600)
    slurm = FakeSlurm(completing=10**9)
    monkeypatch.setattr("shinobi.backends.slurm.time.sleep", lambda s: slurm.cancelled and _stream.terminate_all())
    assert isinstance(interrupted(slurm), _stream.TeardownIncomplete)
    assert len(slurm.named("squeue")) <= 3


def test_an_interrupt_during_the_submission_still_cancels_the_job(monkeypatch, interrupted):
    """Raised at once, it would leave a job whose id nobody has read."""
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    slurm = FakeSlurm(on_sbatch=lambda: os.kill(os.getpid(), signal.SIGINT))
    monkeypatch.setattr("shinobi.backends.slurm.subprocess.run", slurm.run)
    try:
        with pytest.raises(KeyboardInterrupt):
            SlurmBackend(container_runtime=None, workdir="/work").run(make_cab(), ["tool"], {})
    finally:
        signal.signal(signal.SIGINT, previous)
    assert slurm.named("sacct") == [] and slurm.named("scancel") == [["scancel", "42"]]
    assert _stream.still_running() == []


def test_only_a_blocking_job_replaces_its_shell():
    """Slurm then kills a tool that ignores SIGTERM. A detached worker needs
    longer than Slurm would give it, to stop its own steps."""
    assert SlurmBackend(container_runtime=None, workdir="/work")._script(make_cab(), ["a b"], {}, Path("o"), Path("e")).endswith("\nexec 'a b'\n")
    detached = build_sbatch_script(job_name="n", chdir="/", stdout_path=Path("o"), stderr_path=Path("e"), sbatch_opts={}, argv=["a b"])
    assert detached.endswith("\n'a b'\n")


FAKE_COMMANDS = {
    "sbatch": "echo $$",  # unique among the jobs of a run
    "sacct": 'echo "$2|RUNNING|0:0"; touch "$FAKE/polled.$2"',
    "scancel": 'date +%s.%N > "$FAKE/cancelled.$1"',
    "squeue": 'for a; do case $a in [0-9]*) j=$a;; esac; done; [ -e "$FAKE/cancelled.$j" ] && [ -z "$FAKE_STUCK" ] || echo RUNNING',
}

SLURM_TARGETS = """
from pydantic import BaseModel

from shinobi.steps import Cab, Recipe, StepRef


class Nothing(BaseModel):
    pass


tool = Cab(name="tool", command="tool", inputs_model=Nothing, outputs_model=Nothing)
one = Recipe(name="one", inputs_model=Nothing, outputs_model=Nothing, steps=[StepRef(name="a", step=tool)])
three = Recipe(name="three", inputs_model=Nothing, outputs_model=Nothing, max_workers=3, steps=[StepRef(name=n, step=tool) for n in "abc"])
"""


@pytest.mark.parametrize("target, jobs", [("tool", 1), ("three", 3)])
@pytest.mark.parametrize("stuck, code", [(False, 130), (True, 1)], ids=["ends", "stuck"])
@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
@pytest.mark.usefixtures("child_home")
def test_interrupted_ninja_run_cancels_its_jobs(tmp_path, monkeypatch, target, jobs, stuck, code, signum):
    fake = tmp_path / "bin"
    fake.mkdir()
    for name, body in FAKE_COMMANDS.items():
        (fake / name).write_text(f"#!/bin/bash\n{body}\n")
        (fake / name).chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE", str(tmp_path))
    monkeypatch.setenv("FAKE_STUCK", "1" if stuck else "")
    (tmp_path / "targets.py").write_text(SLURM_TARGETS)
    run = (
        "import signal; signal.signal(signal.SIGINT, signal.default_int_handler)\n"
        "from shinobi.backends import slurm; slurm.CANCEL_SECONDS = 2.0\n"
        "from shinobi.cli import main; main()"
    )
    ninja = subprocess.Popen(
        [sys.executable, "-c", run, "--backend", "slurm", "run", f"{tmp_path / 'targets.py'}:{target}"], cwd=tmp_path, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    try:
        deadline = time.monotonic() + 60
        while len(list(tmp_path.glob("polled.*"))) < jobs:
            assert time.monotonic() < deadline and ninja.poll() is None, "the jobs were never polled"
            time.sleep(0.05)
        ninja.send_signal(signum)
        said, _ = ninja.communicate(timeout=60)
    finally:
        if ninja.poll() is None:
            ninja.kill()
            ninja.wait()
    assert ninja.returncode == code, said
    cancelled = [path.suffix[1:] for path in tmp_path.glob("cancelled.*")]
    assert len(cancelled) == jobs, said
    assert all(f"cancelling Slurm job {job}\n" in said for job in cancelled), said
    assert ("could not be stopped" in said) == stuck
    if stuck:
        assert all(f"Slurm job {job}" in said for job in cancelled), said
