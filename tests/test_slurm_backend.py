import subprocess
from pathlib import Path

import pytest

from shinobi.backends.slurm import SlurmBackend
from shinobi.backends.slurm_script import sbatch_resource_opts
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
    command = next(line for line in script.splitlines() if line.startswith("apptainer "))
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
    assert backend._submit(Path("/tmp/job.sh")) == "12345"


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


def test_an_interrupted_recipe_does_not_wait_for_its_job(monkeypatch, caplog):
    """No signal reaches a worker's sleep, and the recipe waits for the worker."""
    from shinobi.backends import _stream

    polled = []

    def fake_run(argv, **kwargs):
        if argv[0] == "sbatch":
            return subprocess.CompletedProcess(argv, 0, "42\n", "")
        polled.append(argv)
        _stream.terminate_all()
        return subprocess.CompletedProcess(argv, 0, "42|RUNNING|0:0\n", "")

    monkeypatch.setattr("shinobi.backends.slurm.subprocess.run", fake_run)
    monkeypatch.setattr("shinobi.backends.slurm.time.sleep", lambda s: pytest.fail("slept after the interrupt"))
    backend = SlurmBackend(container_runtime=None, workdir="/work")
    with pytest.raises(_stream.RunStopped):
        _stream.run_for(_stream.run_start(), backend.run, make_cab(), ["tool"], {})
    assert len(polled) == 1
    assert "scancel 42" in caplog.text
