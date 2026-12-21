"""Shared sbatch-script grammar for `shinobi.backends.slurm` (blocking, one
job at a time) and `shinobi.offload.slurm` (compiles a whole recipe graph
into a workflow of scripts and detaches). Both submit the exact same kind
of script; unifying the grammar here means the security-hardening around
what may be interpolated into it can't drift between the two the way it
had -- the offload compiler charset-validated `cab.name`/sbatch-option
keys before writing them into a `#SBATCH` line, the backend didn't, so a
cab name from an untrusted YAML cab definition (see SECURITY.md's "never eval()/
exec()" note) could smuggle a newline into a real Slurm submission that
never goes through the offload compiler.
"""

from __future__ import annotations

import math
import re
import shlex
from pathlib import Path

from shinobi.resources import Resources

_SAFE_NAME = re.compile(r"^[A-Za-z0-9._-]+$")
_JOB_ID = re.compile(r"\A[0-9]+\Z")

# One vocabulary for Slurm job states, shared by run tracking, worker
# finalization and ownership reconciliation so they cannot disagree about
# whether a job is still going. Active states are the ones `squeue` can
# report for a job that has not ended; a job in any of them may still run
# (or run again) and must never be read as finished.
SLURM_ACTIVE_STATES = frozenset(
    {
        "PENDING",
        "RUNNING",
        "CONFIGURING",
        "COMPLETING",
        "REQUEUED",
        "RESIZING",
        "SUSPENDED",
        "STOPPED",
        "REQUEUE_HOLD",
        "REQUEUE_FED",
        "RESV_DEL_HOLD",
        "SIGNALING",
        "STAGE_OUT",
    }
)
# Terminal states that are failures. `CANCELLED` is matched by prefix
# (`slurm_state_name` already drops `by <uid>`), and `COMPLETED` is the one
# terminal success; anything else is unrecognised, which no caller may treat
# as finished.
SLURM_FAILED_STATES = frozenset(
    {
        "FAILED",
        "TIMEOUT",
        "NODE_FAIL",
        "OUT_OF_MEMORY",
        "PREEMPTED",
        "BOOT_FAIL",
        "DEADLINE",
        "REVOKED",
        "SPECIAL_EXIT",
    }
)


def slurm_state_name(text: str) -> str:
    """The bare state name in Slurm's state text: upper-cased, its first
    word only (`CANCELLED by 1000` is `CANCELLED`) and without a `+` suffix
    (`sacct` reports a requeued job as `REQUEUED+`). Empty text is `UNKNOWN`.
    """
    return (str(text).strip().upper().split() or ["UNKNOWN"])[0].split("+")[0] or "UNKNOWN"


def is_slurm_job_id(value: object) -> bool:
    """Whether `value` is spelled as a plain Slurm job id: a string of ASCII
    digits and nothing else. Checked before an id read from a handle or
    record reaches a `sacct`/`squeue` argv, so a recorded value can never
    become an option, a list or an array expression.
    """
    return isinstance(value, str) and _JOB_ID.match(value) is not None


def sbatch_resource_opts(resources: Resources | None) -> dict[str, str]:
    """Slurm's spelling of a declared resource footprint.

    Lives here rather than in `shinobi.resources` for the same reason the
    rest of this module does: it is sbatch grammar, and both the blocking
    backend and the offload compiler need exactly one copy of it.

    Slurm wants whole cores and (by default) megabytes, so both values are
    rounded **up** -- asking for less than was declared would quietly make
    the cluster's allocation smaller than the budget the local scheduler
    admitted against.

    Args:
        resources: The step's declared footprint, or None.

    Returns:
        `#SBATCH` options as `{option: value}`, empty when nothing is
        declared. Callers merge this *under* any explicitly-configured
        `sbatch_opts`, so an operator's own `--mem` always wins.
    """
    if resources is None:
        return {}
    opts: dict[str, str] = {}
    # `whole_cpus` (built on `enforceable_cpus`), so a step declaring "all"
    # asks for the partition default rather than a core count derived from
    # the submitting host -- which says nothing about the compute node the
    # job lands on.
    cpus = resources.whole_cpus
    if cpus is not None:
        opts["cpus-per-task"] = str(cpus)
    if resources.memory is not None:
        opts["mem"] = f"{max(1, math.ceil(resources.memory / 1024**2))}M"
    return opts


def safe_slurm_name(name: str, kind: str, *, error: type[Exception] = ValueError) -> str:
    """A name interpolated into a generated `#SBATCH` line or job-name must
    not be able to smuggle in a newline (which would inject further
    directives) -- keep it to a strict, obviously-safe charset. `error` lets
    each caller surface its own exception type (`BackendError` for the
    blocking backend, `OffloadCompileError` for the offload compiler) around
    this one shared rule.
    """
    if not _SAFE_NAME.match(name):
        raise error(f"{kind} {name!r} contains characters unsafe for a Slurm script (allowed: letters, digits, '.', '_', '-')")
    return name


def safe_slurm_value(value: str, kind: str, *, error: type[Exception] = ValueError) -> str:
    """Reject line breaks in values interpolated into ``#SBATCH`` directives."""
    value = str(value)
    if "\n" in value or "\r" in value:
        raise error(f"{kind} {value!r} contains a line break unsafe for a Slurm script")
    return value


def build_sbatch_script(
    *,
    job_name: str,
    chdir: str,
    stdout_path: Path,
    stderr_path: Path,
    sbatch_opts: dict[str, str],
    argv: list[str],
    error: type[Exception] = ValueError,
    skip_if_exists: str | None = None,
    replace_shell: bool = False,
) -> str:
    """The one sbatch script grammar shared by the blocking backend and the
    offload compiler: a `#!/bin/bash` header, `#SBATCH` directives (job
    name/chdir/output/error, then any extra `sbatch_opts`), then the
    exec-form argv (`shlex.join`, never a shell template).

    `skip_if_exists` compiles an unrolled loop's short-circuit (see
    `Recipe.add_loop`): if that path exists, an earlier iteration already
    converged, so this job exits 0 without running -- satisfying the
    `afterok` dependency so the rest of the chain proceeds. It is the exact
    same predicate `shinobi.steps.loops.should_skip` applies locally, which
    is why the sentinel is a path rather than a bool.

    `replace_shell` makes the command the job's own process instead of a child
    of its shell. `scancel` sends SIGTERM to all of them and SIGKILL only to
    what Slurm still knows of; once the shell has died of the SIGTERM, Slurm
    can consider the job over while a command that ignored it runs on (seen
    with `proctrack/linuxproc`). Not the default: a detached worker stops its
    own steps on SIGTERM and would be given `KillWait` to finish doing so.

    A skipped job needs to materialise nothing: every path an offloaded loop
    can carry resolves to the same string in every iteration (a body whose
    outputs are named *per* iteration cannot be statically resolved at all,
    and `compile_slurm` rejects it outright), so the names a downstream job
    was compiled against already point at the converged iteration's files.
    """
    job_name = safe_slurm_name(job_name, "job name", error=error)
    lines = [
        "#!/bin/bash",
        f"#SBATCH --job-name={job_name}",
        f"#SBATCH --chdir={chdir}",
        f"#SBATCH --output={stdout_path}",
        f"#SBATCH --error={stderr_path}",
    ]
    for key, value in sbatch_opts.items():
        key = safe_slurm_name(key, "sbatch option", error=error)
        value = safe_slurm_value(value, f"sbatch option {key!r} value", error=error)
        lines.append(f"#SBATCH --{key}={value}")
    lines.append("")
    if skip_if_exists:
        lines.append(f"if [ -e {shlex.quote(skip_if_exists)} ]; then")
        lines.append("  exit 0")
        lines.append("fi")
        lines.append("")
    command = shlex.join(argv)  # exec-form argv; never a shell template
    lines.append(f"exec {command}" if replace_shell else command)
    return "\n".join(lines) + "\n"


def parse_sbatch_job_id(stdout: str) -> str:
    """`sbatch --parsable`'s stdout is `<jobid>` or `<jobid>;<cluster>` --
    the job id is always the first `;`-separated field.
    """
    return stdout.strip().split(";")[0]


def parse_sbatch_cluster(stdout: str) -> str | None:
    """The cluster in `sbatch --parsable`'s `<jobid>;<cluster>`, or `None`.

    Slurm names one when the job may not be on the local cluster, where the
    same job id can be a different job.
    """
    return stdout.strip().partition(";")[2] or None


def sacct_job_fields(stdout: str, job_id: str) -> list[str] | None:
    """Parse `sacct --noheader --parsable2` output (whose first requested
    `--format` column must be `JobID`) and return the pipe-split fields of
    the row for `job_id` itself.

    `sacct -j <job_id>` also reports sub-step rows (`<job_id>.batch`,
    `<job_id>.extern`) alongside the bare job id row -- only the bare row
    reflects the job's own overall state, so this matches on it by exact
    field equality rather than assuming it's positionally first (a real
    backend query and the offload compiler's status check used to disagree
    on this: one filtered by exact match, the other just took `lines[0]`).
    Returns `None` if no row for `job_id` is present yet (e.g. the job
    hasn't reached the accounting database).
    """
    for line in stdout.strip().splitlines():
        fields = line.split("|")
        if fields and fields[0] == job_id:
            return fields
    return None
