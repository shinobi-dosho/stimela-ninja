"""Slurm backend: submits a cab as a batch job via sbatch, blocks until it
finishes, then returns a Result exactly like every other backend does.
Blocking (rather than fire-and-forget) matches every other backend here,
because recipes are plain Python -- the next line of a recipe usually
needs this step's Result before it can run.

Shells out to sbatch/sacct, matching the "shell out to the runtime CLI,
not an SDK" convention used by the container backends. On a real cluster,
a cab with an image normally still needs a container runtime to actually
execute it -- Slurm schedules compute, it doesn't run containers itself --
so this reuses the container backend's own argv-wrapping (apptainer by
default, the common choice on HPC clusters that also run Slurm).

Verified against a real Slurm cluster. Note where that verification
lives: the automated in-repo coverage is `tests/test_slurm_backend.py`,
which mocks the `sbatch`/`sacct` calls, and the throwaway cluster in
`tests/slurm_live/` drives the *offload* path (`shinobi.offload.slurm`),
not this backend. So `pytest` alone re-checks the argv and parsing, not
the scheduler interaction -- re-run against a cluster when changing how
this submits or polls.
"""

from __future__ import annotations

import contextlib
import logging
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import click

from shinobi.backends import Backend, register
from shinobi.backends._stream import (
    _IMPATIENT,
    INTERRUPT_POLL_SECONDS,
    RemoteWork,
    TeardownIncomplete,
    _DeferredInterrupts,
    refuse_if_stopped,
    track,
    untrack,
)
from shinobi.backends.container import build_container_argv
from shinobi.backends.slurm_script import build_sbatch_script, parse_sbatch_cluster, parse_sbatch_job_id, sacct_job_fields, sbatch_resource_opts
from shinobi.config import AppConfig
from shinobi.exceptions import BackendError
from shinobi.results import BackendRun
from shinobi.steps.schema import Cab

logger = logging.getLogger(__name__)

# How long a cancelled job gets to end before it is reported as still running.
# Slurm itself sends SIGKILL `KillWait` after the SIGTERM, 30 s by default.
CANCEL_SECONDS = 60.0
# How long one `scancel` or `squeue` may take. Slurm's own tools give up on an
# unreachable controller after about 20 s by default.
_COMMAND_SECONDS = 30.0

# sacct job states that mean the job is done and won't change again.
# ExitCode is only meaningful once a job reaches one of these.
_TERMINAL_STATES = {
    "COMPLETED",
    "FAILED",
    "CANCELLED",
    "TIMEOUT",
    "OUT_OF_MEMORY",
    "NODE_FAIL",
    "BOOT_FAIL",
    "DEADLINE",
}


def _on(cluster: str | None) -> list[str]:
    """The option that addresses `cluster` rather than the local one."""
    return [f"--clusters={cluster}"] if cluster else []


@register
class SlurmBackend(Backend):
    """Backend that runs cabs as blocking Slurm batch jobs via `sbatch`."""

    name = "slurm"
    takes_config = True

    def __init__(
        self,
        *,
        container_runtime: str | None = "apptainer",
        workdir: str | None = None,
        sbatch_opts: dict[str, str] | None = None,
        poll_interval: float = 5.0,
        config: AppConfig | None = None,
    ):
        """Initialize the backend.

        Args:
            container_runtime: Container runtime used to wrap cabs that
                declare an image (e.g. `"apptainer"`). Set to `None` to run
                the cab's argv directly, without a container.
            workdir: Working directory the job runs in. Defaults to the
                current working directory.
            sbatch_opts: Extra `#SBATCH` options to include in the job script.
            poll_interval: Seconds to wait between `sacct` status polls.
            config: The run's configuration, whose execution settings shape
                a containerised job's argv (`build_container_argv`). When
                None they come from the default config file and environment.
        """
        self.container_runtime = container_runtime
        self.workdir = workdir or os.getcwd()
        self.sbatch_opts = sbatch_opts or {}
        self.poll_interval = poll_interval
        self.execution = config.execution if config is not None else None

    def _inner_argv(self, cab: Cab, argv: list[str], inputs: dict[str, Any], *, pin: bool = False) -> tuple[list[str], str | None]:
        """The argv the job runs, and the pinned image digest (or `None` for
        a non-container or unpinned run). Digest resolution is memoized, so
        resolving it here and again in `run` is a single registry round-trip.
        """
        if cab.image and self.container_runtime:
            # runs_here=False: the job runs on a compute node, so this host's
            # cgroup delegation says nothing about what it can enforce.
            return build_container_argv(self.container_runtime, cab, argv, inputs, self.workdir, pin=pin, runs_here=False, execution=self.execution)
        return argv, None

    def _script(
        self,
        cab: Cab,
        argv: list[str],
        inputs: dict[str, Any],
        stdout_path: Path,
        stderr_path: Path,
        *,
        pin: bool = False,
    ) -> str:
        return build_sbatch_script(
            job_name=cab.name,
            chdir=self.workdir,
            stdout_path=stdout_path,
            stderr_path=stderr_path,
            # Derived limits go *under* the configured options, so an
            # operator's explicit --mem/--cpus-per-task always wins over
            # whatever the cab declared.
            sbatch_opts={**sbatch_resource_opts(cab.resources), **self.sbatch_opts},
            argv=self._inner_argv(cab, argv, inputs, pin=pin)[0],
            error=BackendError,
            replace_shell=True,
        )

    def _submit(self, script_path: Path) -> tuple[str, str | None]:
        """Submit the script; returns the job id and, if Slurm names one, its cluster."""
        # In a session of its own, so that a terminal's Ctrl-C does not kill
        # `sbatch` after it submitted the job and before it said which.
        proc = subprocess.run(["sbatch", "--parsable", str(script_path)], capture_output=True, text=True, start_new_session=True)
        if proc.returncode != 0:
            raise BackendError(f"sbatch failed: {proc.stderr.strip()}")
        return parse_sbatch_job_id(proc.stdout), parse_sbatch_cluster(proc.stdout)

    def _ended(self, job_id: str, cluster: str | None = None) -> bool:
        """Whether nothing of the job is running any more.

        Asks `squeue`, which lists a cancelled job as COMPLETING until its
        processes are gone. `sacct` calls it CANCELLED at once, while they may
        run on for `KillWait`.

        Raises:
            BackendError: If Slurm could not be asked.
        """
        # `SQUEUE_STATES` and its like would change which jobs are listed.
        env = {name: value for name, value in os.environ.items() if not name.startswith("SQUEUE_")}
        try:
            proc = subprocess.run(
                ["squeue", *_on(cluster), "--noheader", "--jobs", job_id, "--format=%T"],
                capture_output=True,
                text=True,
                timeout=_COMMAND_SECONDS,
                start_new_session=True,
                env=env,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise BackendError(f"squeue failed: {exc}") from exc
        if proc.returncode != 0:
            # A job that ended is forgotten by the controller after a while.
            if "Invalid job id" in proc.stderr:
                return True
            raise BackendError(f"squeue failed: {proc.stderr.strip()}")
        return not [line for line in proc.stdout.splitlines() if line.strip() and not line.startswith("CLUSTER:")]

    def _cancel(self, job_id: str, cluster: str | None, label: str) -> bool:
        """Cancel a job and wait for it to end.

        A further interrupt ends the wait, after one more look: Slurm has been
        told by then and kills the job without our help.

        Returns:
            Whether the job is confirmed over.
        """
        logger.warning("%s: interrupted -- cancelling Slurm job %s", label, job_id)
        # On the terminal too, or a wait this long looks like a hang. The
        # terminal may be what went away (SIGHUP); the job is still cancelled.
        with contextlib.suppress(OSError, ValueError):
            click.echo(f"[{label}] cancelling Slurm job {job_id}", err=True)
        deadline = time.monotonic() + CANCEL_SECONDS
        told = False
        pause = 0.25
        while True:
            try:
                last = _IMPATIENT.is_set() or time.monotonic() >= deadline
                try:
                    if not told:
                        proc = subprocess.run(["scancel", *_on(cluster), job_id], capture_output=True, text=True, timeout=_COMMAND_SECONDS, start_new_session=True)
                        told = proc.returncode == 0
                        if not told:
                            logger.warning("%s: scancel %s failed: %s", label, job_id, proc.stderr.strip())
                    # Even if it was not told: the job may have just ended.
                    if self._ended(job_id, cluster):
                        return True
                except (OSError, subprocess.TimeoutExpired, BackendError) as exc:
                    logger.warning("%s: cancelling Slurm job %s: %s", label, job_id, exc)
                if last:
                    break
                time.sleep(pause)
                pause = min(pause * 2, 2.0)
            except KeyboardInterrupt:
                _IMPATIENT.set()
        logger.error(
            "%s: Slurm job %s %s. It may still be writing to the workspace; check `squeue -j %s` before re-running.",
            label,
            job_id,
            "was cancelled but has not ended yet" if told else "could NOT be cancelled",
            job_id,
        )
        return False

    def _wait(self, job_id: str) -> int:
        while True:
            refuse_if_stopped()
            proc = subprocess.run(
                ["sacct", "-j", job_id, "--format=JobID,State,ExitCode", "--noheader", "--parsable2"],
                capture_output=True,
                text=True,
            )
            fields = sacct_job_fields(proc.stdout, job_id)
            if fields and len(fields) >= 3:
                state = fields[1].strip().split()[0]  # strip suffixes e.g. "CANCELLED by 1000"
                if state in _TERMINAL_STATES:
                    return int(fields[2].split(":")[0])
            # In short turns: on a recipe's worker thread no signal cuts a
            # sleep short, and the interrupted recipe waits for this thread.
            left = self.poll_interval
            while left > 0:
                refuse_if_stopped()
                time.sleep(min(left, INTERRUPT_POLL_SECONDS))
                left -= INTERRUPT_POLL_SECONDS

    def run(
        self,
        cab: Cab,
        argv: list[str],
        inputs: dict[str, Any],
        *,
        label: str = "",
        stream: bool = True,
        pin: bool = False,
        cwd: str | None = None,  # accepted for the Backend protocol; the job runs in Slurm's own cwd
        dataset_plan: Any | None = None,  # strict routes are capability-refused before submission
    ) -> BackendRun:
        """Submit a cab as a Slurm job and block until it terminates.

        Args:
            cab: The cab being executed.
            argv: Resolved command-line arguments to run in the job.
            inputs: Prepared inputs dict used to derive container bind mounts,
                if `container_runtime` and `cab.image` are both set.
            label: Unused; slurm has no log-tailing/streaming support.
            stream: Unused; slurm has no log-tailing/streaming support.
            pin: Digest-pin the container image before submitting (pinning on).
            cwd: Unused; a sandboxed step degrades to an unsandboxed run here
                (see `Backend.run`).

        Returns:
            A `BackendRun` with the job's exit code and captured stdout/stderr.

        Raises:
            BackendError: If `sbatch` submission fails.
            KeyboardInterrupt: If the run was interrupted while the job was
                pending or running. The job has been cancelled and has ended.
            TeardownIncomplete: If it was interrupted and the job could not be
                confirmed over.
        """
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            script_path = tmp_path / "job.sh"
            stdout_path = tmp_path / "stdout.log"
            stderr_path = tmp_path / "stderr.log"
            script_path.write_text(self._script(cab, argv, inputs, stdout_path, stderr_path, pin=pin))

            work: RemoteWork | None = None
            shown = label or cab.name
            try:
                # Interrupts are held until the job is known: one in between
                # would leave a job nobody can name. `sbatch` is not
                # interruptible meanwhile, for as long as Slurm keeps it.
                with _DeferredInterrupts():
                    job_id, cluster = self._submit(script_path)
                    work = RemoteWork(f"{shown} (Slurm job {job_id})", lambda: not self._ended(job_id, cluster))
                    track(work)
                returncode = self._wait(job_id)
            except KeyboardInterrupt as exc:
                if work is None:
                    raise
                if not self._cancel(job_id, cluster, shown):
                    raise TeardownIncomplete(f"'{shown}' could not be stopped (Slurm job {job_id}; check `squeue -j {job_id}`). See the log above.") from exc
                untrack(work)
                raise
            untrack(work)

            stdout = stdout_path.read_text() if stdout_path.exists() else ""
            stderr = stderr_path.read_text() if stderr_path.exists() else ""

        # Memoized, so this doesn't re-hit the registry after _script's call.
        _, image_digest = self._inner_argv(cab, argv, inputs, pin=pin)
        containerized = bool(cab.image and self.container_runtime)
        return BackendRun(
            returncode=returncode,
            stdout=stdout,
            stderr=stderr,
            image_digest=image_digest,
            containerized=containerized,
        )
