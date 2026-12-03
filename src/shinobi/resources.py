"""Declared resource footprints, the machine's real budget, and the
admission control that keeps the two consistent.

`_run_recipe` (`steps/dispatch.py`) schedules by counting slots: a step is
"running" or "not running", and `max_workers` bounds how many run at once.
That is fine when steps are cheap and interchangeable. It is not fine for
radio-astronomy pipelines, where a single `wsclean`/DDFacet/QuartiCal step
is routinely sized to use most of one machine on its own -- five of those
running concurrently because five slots were free will oversubscribe the
CPU and blow through a memory cap, and the step that gets OOM-killed takes
its innocent siblings' shared memory down with it.

So a `Scope` may declare a `Resources` footprint, and the scheduler admits
work against a `Budget` instead of a slot count. Three properties are worth
stating up front, because they are what make this honest rather than
decorative:

**An undeclared step is free.** Nothing declares a footprint by default, so
a recipe that declares nothing is admitted exactly as before. A declaration
is only ever as good as its coverage -- this models what you tell it, and
tells you nothing you did not.

**The budget comes from the cgroup, not from `/proc/meminfo`.** This is the
whole point. A tool that sizes itself from `/proc/meminfo` sees the host's
memory, not the slice quota it is actually confined to, and cannot
self-limit even if it wants to -- DDFacet on a 251.7 GiB-capped user slice
of a much larger box is the motivating case. `detect_budget` walks the
**full cgroup ancestor chain**, because the cap that matters is almost never
on the leaf cgroup a process is in (see its docstring).

**The declaration is not enforcement.** Locally, shinobi decides *whether to
start* a step; it cannot hold a running process to its word. Container and
cluster backends do enforce it (`--memory`/`--cpus`, `#SBATCH --mem`), which
is a real difference -- a containerised runaway
dies in its own cgroup instead of eating the shared slice. A native or venv
step has no such backstop at all. Enforcement is also *per dimension*: a
rootless runtime can only apply the controllers systemd delegated to the
session, so see `delegated_controllers` for what is actually enforceable
here, and note that it is a strictly weaker question than what the budget
above says you may use. A cap is also invisible to the tool it caps: a
container's runtime is additionally told the declared core count through
the thread-pool variables in `THREAD_POOL_VARS` (see `thread_pool_env`), so
an OpenMP/BLAS pool is sized to the quota rather than the host's cores.
"""

from __future__ import annotations

import logging
import math
import os
import re
import threading
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, field_validator

logger = logging.getLogger(__name__)

# Decimal (SI) and binary (IEC) suffixes. `GB` is 1000^3 and `GiB` is 1024^3,
# per the standards -- deliberately not docker's convention (where `200g` means
# GiB), because everything here converts to bytes immediately and each backend
# emitter re-formats into its own grammar, so there is no reason to inherit any
# one tool's ambiguity. Write `GiB` when you mean 1024^3.
_SIZE_UNITS = {
    "": 1,
    "b": 1,
    "kb": 1000,
    "mb": 1000**2,
    "gb": 1000**3,
    "tb": 1000**4,
    "pb": 1000**5,
    "k": 1000,
    "m": 1000**2,
    "g": 1000**3,
    "t": 1000**4,
    "p": 1000**5,
    "kib": 1024,
    "mib": 1024**2,
    "gib": 1024**3,
    "tib": 1024**4,
    "pib": 1024**5,
}

_SIZE_RE = re.compile(r"^\s*([0-9]*\.?[0-9]+)\s*([a-zA-Z]*)\s*$")

# cgroup v1 writes a near-`INT64_MAX` sentinel rather than a word when a
# controller is unlimited; anything this large is not a real quota.
_V1_UNLIMITED = 1 << 62

# The systemd user manager's own cgroup: the boundary a rootless runtime's
# scope is created inside, and so the level whose delegated controller set
# decides what that runtime can enforce (see `delegated_controllers`).
_USER_MANAGER_RE = re.compile(r"^user@\d+\.service$")

# The per-user slice the manager lives in, alongside the login sessions.
# The uid is captured because that is what names the manager beside them.
_USER_SLICE_RE = re.compile(r"^user-(\d+)\.slice$")


def parse_size(value: float | str) -> int:
    """Parse a byte size: a bare number, or a number with a unit suffix.

    Args:
        value: An int/float count of bytes, or a string like `"200GB"`,
            `"250 GiB"`, `"2T"`, `"1024"`.

    Returns:
        The size in bytes.

    Raises:
        ValueError: If the string is not a number with an optional known
            unit suffix, or the size is negative.
    """
    # bool is an int subclass, so `memory=True` would otherwise parse as one
    # byte. ValueError rather than the TypeError this arguably is: pydantic
    # only converts ValueError/AssertionError from a validator into a clean
    # ValidationError, and a raw TypeError escaping model construction would
    # be a worse experience than a slightly mislabelled exception.
    if isinstance(value, bool):
        raise ValueError(f"invalid size {value!r}: expected a number or a size string, not a bool")  # noqa: TRY004
    if isinstance(value, (int, float)):
        size = int(value)
    else:
        match = _SIZE_RE.match(value)
        if match is None:
            raise ValueError(f"invalid size {value!r} (expected a number with an optional unit, e.g. '200GB', '250GiB', '2T')")
        number, unit = match.groups()
        multiplier = _SIZE_UNITS.get(unit.lower())
        if multiplier is None:
            raise ValueError(f"invalid size unit {unit!r} in {value!r} (known units: {', '.join(sorted(u for u in _SIZE_UNITS if u))})")
        size = int(float(number) * multiplier)
    if size < 0:
        raise ValueError(f"invalid size {value!r}: must not be negative")
    return size


def format_size(size: int) -> str:
    """Render a byte count for humans, in binary units.

    For log lines and error messages only -- every backend wants its own
    grammar (docker takes raw bytes, Slurm megabytes), so this is deliberately
    not the shared emitter for those.

    Args:
        size: Size in bytes.

    Returns:
        A string like `"251.7GiB"`.
    """
    for unit, scale in (("PiB", 1024**5), ("TiB", 1024**4), ("GiB", 1024**3), ("MiB", 1024**2), ("KiB", 1024)):
        if size >= scale:
            return f"{size / scale:.1f}{unit}"
    return f"{size}B"


class Resources(BaseModel):
    """A declared resource footprint: what one step needs to run.

    Both fields default to `None`, meaning "undeclared" -- which the
    scheduler reads as *free*, not as *unknown-so-assume-the-worst*.
    Assuming the worst would serialise every undeclared recipe, i.e. punish
    everyone who has not opted in; free keeps the feature genuinely additive
    at the cost of being only as complete as your declarations.

    `cpus` also takes `"all"`, for the very common tool that is simply told
    to use every core it can see (wsclean's default, `-j 0`, `nproc`). That
    step is the opposite of free and must not read as undeclared, but the
    number it stands for is not knowable where recipes are *built*: a recipe
    is a static, machine-independent declaration, and probing the builder's
    core count would bake one host's answer into a job that may run on
    another (and, for a caller whose builder is not allowed to touch the
    filesystem at all, is not available even in principle). So it stays
    symbolic until `Budget` resolves it against the live pool, on the host
    that is actually admitting the work. See `resolved_against`.

    Shaped so a third dimension (`gpus`) can be added later without a schema
    break -- but not added speculatively.
    """

    cpus: Literal["all"] | float | None = None
    memory: int | None = None

    @field_validator("cpus")
    @classmethod
    def _finite_cpus(cls, value: object) -> object:
        """Refuse an infinite or NaN core count: neither is a footprint, and
        every consumer that rounds it to whole cores (`whole_cpus`) would
        fail far from the declaration that caused it.
        """
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"cpus must be a finite number of cores or 'all', not {value}")
        return value

    @field_validator("memory", mode="before")
    @classmethod
    def _parse_memory(cls, value: object) -> int | None:
        """Accept `"200GB"`-style strings for `memory`, storing bytes."""
        return None if value is None else parse_size(value)  # type: ignore[arg-type]

    def is_empty(self) -> bool:
        """True when nothing is declared, i.e. this step costs the scheduler
        nothing and is admitted on slot count alone.
        """
        return self.cpus is None and self.memory is None

    @property
    def enforceable_cpus(self) -> float | None:
        """The core count a *backend* can cap this step at, or None.

        None for `"all"` as well as for undeclared: a runtime limit of "the
        whole machine" is not a limit, and no backend should invent a number
        for it -- a container flag would be a no-op at best and the building
        host's core count at worst, while a batch script would be asking a
        scheduler for a node size it cannot know. `"all"` is a claim on the
        local pool, and the local scheduler is where it is honoured.
        """
        return None if isinstance(self.cpus, str) else self.cpus

    @property
    def whole_cpus(self) -> int | None:
        """`enforceable_cpus` rounded up to whole cores, at least one; or None.

        The one rounding rule for every consumer that needs an integer core
        count: Slurm's `--cpus-per-task` and the thread-pool variables a
        container is given (`thread_pool_env`) agree by construction, so a
        step declaring `cpus=1.5` asks the cluster for two cores and runs two
        threads. Rounding up, not down, because asking for less than was
        declared would undercut the budget the scheduler admitted against.
        """
        cpus = self.enforceable_cpus
        return None if cpus is None else max(1, math.ceil(cpus))

    def resolved_against(self, total: Resources) -> Resources:
        """This footprint with `cpus="all"` replaced by `total`'s own count.

        Resolution has to happen against the very total that admission is
        decided against, or the two disagree: resolving to anything *larger*
        would trip `_exceeds_total` and be waved through unconstrained --
        turning the strongest declaration into the weakest, which is the
        opposite of what it says.

        An unconstrained dimension resolves to `None` (undeclared): if the
        pool has no CPU total then nothing can exhaust it, so there is
        nothing for this step to be held back by.

        Args:
            total: The pool's resolved totals.

        Returns:
            `self` unchanged unless `cpus` is `"all"`.
        """
        return self if self.cpus != "all" else self.model_copy(update={"cpus": total.cpus})

    def describe(self) -> str:
        """A short human rendering for log lines (`"cpus=4, memory=200.0GiB"`)."""
        parts = []
        if self.cpus is not None:
            parts.append(f"cpus={self.cpus}" if isinstance(self.cpus, str) else f"cpus={self.cpus:g}")
        if self.memory is not None:
            parts.append(f"memory={format_size(self.memory)}")
        return ", ".join(parts) if parts else "unbounded"


# The thread-pool variables a containerised step is given, set to its
# declared core count (`thread_pool_env`). A cgroup CPU quota is invisible to
# the runtimes that size a pool from the visible core count, so without these
# an OpenMP or BLAS pool spawns one thread per *host* core and is throttled
# almost every CFS period: a CASA tclean pystep capped at one core ran ~440
# threads and took 57 minutes over a PSF that takes ~5 s uncapped.
#
# The same trio dask's nanny sets before spawning a worker. OMP_NUM_THREADS
# sets only the *initial* pool size, so a tool that asks for a number itself
# (`omp_set_num_threads`, a `num_threads` clause -- WSClean `-j`, DDFacet
# `NCPU`) still gets it. Deliberately left out:
#
# - VECLIB_MAXIMUM_THREADS: Accelerate is macOS-only, and no image runs it.
# - BLIS_NUM_THREADS, NUMEXPR_NUM_THREADS: both fall back to OMP_NUM_THREADS.
# - NUMEXPR_MAX_THREADS, OMP_THREAD_LIMIT: ceilings, not defaults -- they
#   would override a tool's explicit request instead of informing it.
# - NUMBA_NUM_THREADS: a hard ceiling too; `numba.set_num_threads(n)` raises
#   for any n above it.
THREAD_POOL_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def thread_pool_env(resources: Resources | None) -> dict[str, str]:
    """The thread-pool variables matching a declared footprint.

    Backend-neutral defaults only: how a user's own setting of one of these
    takes precedence depends on how a runtime delivers environment, and is
    the container backend's business (`shinobi.backends.container`).

    Args:
        resources: The step's declared footprint, or None.

    Returns:
        Every name in `THREAD_POOL_VARS` mapped to the declared
        `whole_cpus`, as a string; empty when no numeric `cpus` is declared
        (including `"all"`, which has no number to give).
    """
    n = None if resources is None else resources.whole_cpus
    return {} if n is None else dict.fromkeys(THREAD_POOL_VARS, str(n))


class ResourceBudget(BaseModel):
    """Config-side total: how much of the machine a recipe may occupy.

    `"auto"` (the default) detects the real limit, cgroup-aware;
    `"unbounded"` disables that dimension; anything else is an explicit
    value. Note `None` is deliberately *not* the "unbounded" spelling --
    everywhere else in `shinobi.config` `None` means "unset / fall back /
    off", and quietly inverting that here would be a trap.
    """

    cpus: Literal["auto", "unbounded"] | float | int = "auto"
    memory: Literal["auto", "unbounded"] | int | str = "auto"

    @field_validator("cpus")
    @classmethod
    def _cpus_number(cls, value: object) -> object:
        """An infinite core count is a spelling of `"unbounded"`, and is
        stored as that -- it meant no CPU limit before `Resources` refused
        non-finite counts, and the resolved budget must stay a valid
        `Resources`. NaN and negative infinity mean nothing, so they are
        refused here, naming the setting, rather than surfacing later as a
        `Resources` error about a declaration nobody wrote.
        """
        if isinstance(value, float) and not math.isfinite(value):
            if value == math.inf:
                return "unbounded"
            raise ValueError(f"execution.resources.cpus must be a number of cores, 'auto' or 'unbounded', not {value}")
        return value

    def resolve(self, root: str | Path = "/") -> tuple[Resources, str]:
        """Resolve to concrete totals, detecting only if something asks for it.

        Args:
            root: Filesystem root to detect against. A test seam; `"/"` in
                real use.

        Returns:
            `(totals, source)` -- the resolved budget and a short description
            of where each value came from, for the one log line the scheduler
            emits. Whether the number came from the cgroup or from
            `/proc/meminfo` is exactly the thing worth being able to check.
        """
        detected: Resources | None = None
        detected_source = ""

        def detect() -> Resources:
            nonlocal detected, detected_source
            if detected is None:
                detected, detected_source = detect_budget(root)
            return detected

        cpus = None if self.cpus == "unbounded" else (detect().cpus if self.cpus == "auto" else float(self.cpus))
        memory = None if self.memory == "unbounded" else (detect().memory if self.memory == "auto" else parse_size(self.memory))

        sources = []
        sources.append(f"cpus={'detected via ' + detected_source if self.cpus == 'auto' else 'config'}")
        sources.append(f"memory={'detected via ' + detected_source if self.memory == 'auto' else 'config'}")
        return Resources(cpus=cpus, memory=memory), ", ".join(sources)


def _read_first_line(path: Path) -> str | None:
    """Read one line from a `/proc` or `/sys` file, or None if unreadable."""
    try:
        return path.read_text().splitlines()[0].strip()
    except (OSError, IndexError):
        return None


def _cgroup_paths(root: Path, controller: str) -> list[str] | None:
    """The cgroup-relative path components for `controller`, from
    `/proc/self/cgroup`.

    Args:
        root: Filesystem root (test seam).
        controller: `""` for the unified (v2) hierarchy, otherwise a v1
            controller name such as `"memory"` or `"cpu"`.

    Returns:
        The path split into components (`[]` means the cgroup root), or None
        if this controller has no entry.
    """
    content = None
    try:
        content = (root / "proc/self/cgroup").read_text()
    except OSError:
        return None
    for line in content.splitlines():
        # Format: hierarchy-ID:controller-list:cgroup-path
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        _, controllers, cgroup_path = parts
        names = controllers.split(",") if controllers else []
        if (controller == "" and controllers == "") or (controller and controller in names):
            return [p for p in cgroup_path.split("/") if p]
    return None


def _walk_limits(base: Path, components: list[str], filename: str, parse) -> int | float | None:
    """Read `filename` at every level from the cgroup root down to the leaf,
    returning the tightest (minimum) real limit found.

    **Walking the whole chain is the entire point.** `/proc/self/cgroup`
    names the *leaf*, and the cap that actually kills your job is almost
    never there: a fair-share memory quota is typically set on
    `user.slice/user-<uid>.slice`, which can be half a dozen levels above
    the leaf a login shell ends up in. Reading only the leaf finds `"max"`,
    falls through to `/proc/meminfo`, and reports the host's full memory --
    silently reproducing the very bug this module exists to prevent.

    Args:
        base: The controller's mount point.
        components: Cgroup path components from the root to the leaf.
        filename: The limit file to read at each level.
        parse: Callable turning the file's contents into a limit, or None
            for "no constraint at this level".

    Returns:
        The minimum limit found, or None if no level constrains anything.
    """
    limits = []
    for depth in range(len(components) + 1):
        raw = _read_first_line(base.joinpath(*components[:depth]) / filename)
        if raw is None:
            continue
        try:
            limit = parse(raw)
        except (ValueError, ZeroDivisionError):
            continue
        if limit is not None:
            limits.append(limit)
    return min(limits) if limits else None


def _parse_v2_memory(raw: str) -> int | None:
    """cgroup v2 `memory.max`: a byte count, or the word `max`."""
    return None if raw == "max" else int(raw)


def _parse_v2_cpu(raw: str) -> float | None:
    """cgroup v2 `cpu.max`: `"<quota> <period>"`, quota `max` when unset."""
    quota, _, period = raw.partition(" ")
    return None if quota == "max" else int(quota) / int(period or 100000)


def _parse_v1_memory(raw: str) -> int | None:
    """cgroup v1 `memory.limit_in_bytes`: a huge sentinel when unlimited."""
    value = int(raw)
    return None if value >= _V1_UNLIMITED else value


@lru_cache(maxsize=None)
def delegated_controllers(root: str = "/") -> frozenset[str] | None:
    """Which cgroup v2 controllers this user session may actually apply limits
    with -- i.e. what a *rootless* container runtime can enforce here.

    Detection is the other half of enforcement. `detect_budget` asks "how much
    of this machine am I allowed to use"; this asks "which of those dimensions
    can I hold a child process to". They are different questions, and on a
    shared box the answer to the second is routinely *some of them*: systemd
    delegates only what `Delegate=` names, so a session can easily have
    `memory pids` and no `cpu`. A runtime handed `--cpus` there cannot create
    `cpu.max` in its new scope and the container never starts -- taking the
    memory limit, which was perfectly enforceable, down with it.

    **What is read, and why that one file.** A rootless runtime does not put
    its scope next to the calling process -- it asks the systemd *user
    manager* to create one, so the scope lands under `user@<uid>.service`
    and inherits whatever that cgroup makes available. That is the
    delegation boundary, and its `cgroup.controllers` is the honest answer.

    The obvious cheaper proxy -- this process's own cgroup -- is measurably
    wrong: on the machine this was developed on, `user@1000.service` has
    `cpu memory pids` and apptainer applies `--cpus` fine, while the calling
    shell sits several levels down under `app.slice` with only `memory
    pids`, because that intermediate slice never enabled `cpu` in its
    `subtree_control`. Reading the caller's cgroup would have dropped a CPU
    limit that works -- silently losing enforcement, which is the one error
    direction worth engineering against here. Over-estimating merely fails
    loudly, exactly as it did before this probe existed.

    Args:
        root: Filesystem root to probe against. A test seam; `"/"` in real
            use. Cached per root -- delegation does not change within a run.

    **The caller is not always inside the manager it will ask.** An `ssh`
    login lands in `/user.slice/user-<uid>.slice/session-<n>.scope` -- a
    *sibling* of `user@<uid>.service`, not a descendant -- so the path walk
    below finds no manager even though one is running and its delegation is
    sitting there to be read. Returning "couldn't tell" for that shape means
    emitting `--cpus` on a host known not to delegate `cpu`, which is the
    abort this probe exists to prevent, and `ssh` is how batch runs are
    started. So a session that names its user slice is resolved through
    `_user_manager_beside`.

    Args:
        root: Filesystem root to probe against. A test seam; `"/"` in real
            use. Cached per root -- delegation does not change within a run.

    Returns:
        The delegated controller names, or `None` when this cannot be
        determined -- no cgroup v2, no unified entry in `/proc/self/cgroup`,
        or neither a user manager in this process's cgroup path nor one
        beside it (a container, or a session systemd never took charge of).
        Callers must read `None` as "assume everything works" and keep
        failing loudly, never as "nothing works".
    """
    base = Path(root) / "sys/fs/cgroup"
    if not (base / "cgroup.controllers").exists():
        return None  # cgroup v1, or no cgroupfs in view: no delegation model to read
    components = _cgroup_paths(Path(root), "")
    if components is None:
        return None
    # Innermost user manager first -- nesting is unusual, but the scope would
    # be created in the closest one.
    for depth in range(len(components), 0, -1):
        if not _USER_MANAGER_RE.match(components[depth - 1]):
            continue
        raw = _read_first_line(base.joinpath(*components[:depth]) / "cgroup.controllers")
        return None if raw is None else frozenset(raw.split())
    return _user_manager_beside(base, components)


def _user_manager_beside(base: Path, components: list[str]) -> frozenset[str] | None:
    """Delegation read from the user manager *next to* the caller's cgroup.

    For a login session (`user-<uid>.slice/session-<n>.scope`) the runtime
    still asks `user@<uid>.service` for its scope, so that manager's
    `cgroup.controllers` is the same honest answer it is for a caller
    already inside it -- it is simply one level across rather than up.

    The uid comes from the *observed* slice name rather than from `geteuid`,
    so this only ever reads the manager of the user whose slice this process
    is genuinely in. A container with its own cgroup namespace names no user
    slice and still gets `None`.

    Args:
        base: The cgroup v2 mount point (`<root>/sys/fs/cgroup`).
        components: The caller's cgroup path, already split.

    Returns:
        The delegated controller names, or `None` if no user slice is named
        or no manager exists beside the caller (`Delegate=` unset, or a
        `user@.service` that is not running).
    """
    for depth in range(len(components), 0, -1):
        match = _USER_SLICE_RE.match(components[depth - 1])
        if match is None:
            continue
        manager = base.joinpath(*components[:depth], f"user@{match.group(1)}.service")
        raw = _read_first_line(manager / "cgroup.controllers")
        return None if raw is None else frozenset(raw.split())
    return None


def detect_budget(root: str | Path = "/") -> tuple[Resources, str]:
    """Detect how much CPU and memory this process may actually use.

    Tried in order, most authoritative first: cgroup v2, cgroup v1, then the
    host's own totals. The cgroup tiers walk the full ancestor chain (see
    `_walk_limits`) and take the tightest limit at any level.

    Args:
        root: Filesystem root to detect against. A test seam; `"/"` in real
            use.

    Returns:
        `(budget, source)`, where an unset field means "nothing constrains
        this dimension". `source` names the tier that answered, so the
        scheduler's log line can say whether the number is a real cgroup
        quota or just the host's size.
    """
    root = Path(root)
    cpus: float | None = None
    memory: int | None = None
    source = "host"

    v2_base = root / "sys/fs/cgroup"
    if (v2_base / "cgroup.controllers").exists():
        components = _cgroup_paths(root, "")
        if components is not None:
            memory = _walk_limits(v2_base, components, "memory.max", _parse_v2_memory)
            cpus = _walk_limits(v2_base, components, "cpu.max", _parse_v2_cpu)
            if memory is not None or cpus is not None:
                source = "cgroup v2"
    if memory is None and cpus is None:
        mem_components = _cgroup_paths(root, "memory")
        if mem_components is not None:
            memory = _walk_limits(root / "sys/fs/cgroup/memory", mem_components, "memory.limit_in_bytes", _parse_v1_memory)
        cpu_components = _cgroup_paths(root, "cpu")
        if cpu_components is not None:
            cpu_base = root / "sys/fs/cgroup/cpu"
            quota = _walk_limits(cpu_base, cpu_components, "cpu.cfs_quota_us", lambda raw: None if int(raw) <= 0 else int(raw))
            period = _read_first_line(cpu_base.joinpath(*cpu_components) / "cpu.cfs_period_us")
            if quota is not None and period:
                cpus = quota / int(period)
        if memory is not None or cpus is not None:
            source = "cgroup v1"

    # Host fallbacks, per dimension: a cgroup may cap memory but not CPU.
    if memory is None:
        meminfo = None
        try:
            meminfo = (root / "proc/meminfo").read_text()
        except OSError:
            pass
        if meminfo:
            for line in meminfo.splitlines():
                if line.startswith("MemTotal:"):
                    memory = int(line.split()[1]) * 1024  # MemTotal is in kB
                    break
    if cpus is None:
        # sched_getaffinity, not cpu_count: it respects taskset/cpuset pinning.
        try:
            cpus = float(len(os.sched_getaffinity(0)))
        except AttributeError:  # pragma: no cover -- non-Linux
            cpus = float(os.cpu_count() or 1)

    return Resources(cpus=cpus, memory=memory), source


class Budget:
    """Admission control over a shared pool of CPU and memory.

    One `Budget` is created per top-level run and **shared by every nested
    recipe's scheduler** (threaded down like `AppConfig`). That sharing is
    the point: caracal-shaped pipelines nest each worker as its own `Recipe`,
    so a budget scoped to one `_run_recipe` invocation would leave every
    branch free to independently decide it owns the machine -- exactly the
    failure this is meant to stop.

    Not a pydantic model: this is live mutable state guarded by one
    `threading.Condition`. Every method below takes that lock; nothing reads
    the totals outside it.

    ## The wake protocol

    A scheduler that is refused must park until something changes, but it
    cannot park while holding the lock inside `try_acquire` (it still has
    futures to reap). So refusal and parking are two separate lock
    acquisitions -- and a `release` landing in the window between them would
    be a lost wakeup and a permanent hang. `_generation`, bumped under the
    lock by every `release`, closes that window: `try_acquire` hands back the
    generation it decided at, and `wait_for_change` returns immediately if
    anything has happened since. This is reachable in the ordinary case (one
    recipe is refused at the instant a sibling finishes), not a theoretical
    race.

    ## Fairness

    Admission is strictly FIFO by ticket. Within one recipe, draining in
    declaration order already prevents starvation; across sibling recipes
    sharing this budget it does not -- four branches running a steady stream
    of small steps can hold the reserved total above zero indefinitely, and a
    branch needing 200 of 250 GiB would never be admitted. A refused
    scheduler takes a ticket, and no later arrival is admitted ahead of it,
    so current holders drain and the large step runs. This costs some
    utilisation, and is the same trade "block in declaration order" already
    makes, extended across recipes.

    ## Backfill

    Blocking on the head costs more than "some" utilisation when the head is
    large: a 200 GiB step at the front of the queue idles a machine with
    room for the 2-core steps behind it. `try_backfill` recovers that
    without giving the guarantee up, by admitting a trailing unit only when
    the parked head would still fit alongside it -- and alongside every
    earlier backfill still running -- once the work reserved *now* drains.
    The head's start time is therefore unchanged: it waits for exactly the
    work it was already waiting for, and nothing new.

    That test has to be cumulative. Bounding each grant against the total on
    its own admits two 30 GiB units in a 100 GiB budget behind a 70 GiB
    head, and the head then cannot start when the original holder finishes.
    See `_leaves_room_for`.

    ## Why this cannot deadlock

    - A reservation is only ever held by a step that is *running*; a parked
      scheduler holds a ticket, which reserves nothing.
    - A step holding a reservation never re-enters `_run_recipe` (the
      scheduler skips demand for nested-`Recipe` steps), so no reservation
      can be waiting on itself.
    - Every running step terminates, and `_run_recipe` releases its
      reservation on every exit path including exceptions.

    Given those, some reservation always eventually releases and bumps the
    generation, and FIFO guarantees the oldest waiter is the one served. A
    demand larger than the whole budget never waits at all -- it is granted
    immediately, since no amount of waiting could ever make it fit.
    """

    def __init__(self, total: Resources) -> None:
        """Create a budget with `total` available.

        Args:
            total: The resolved totals. An unset field means that dimension
                is unconstrained.
        """
        self.total = total
        self._cond = threading.Condition()
        self._cpus_used = 0.0
        self._memory_used = 0
        self._generation = 0
        self._next_ticket = 0
        # Of what is reserved above, how much was granted by `try_backfill`.
        # Tracked separately because the backfill test is cumulative: a new
        # grant has to leave room for the parked head alongside every earlier
        # backfill still running, not merely alongside itself.
        self._backfilled_cpus = 0.0
        self._backfilled_memory = 0
        # Waiting schedulers, by thread. A recipe's scheduler loop runs on
        # one thread for its whole life, so the thread *is* the waiter
        # identity -- no ticket needs plumbing through the call site.
        self._waiters: dict[int, int] = {}

    @property
    def reserved(self) -> Resources:
        """What is currently reserved. For tests and diagnostics."""
        with self._cond:
            return Resources(cpus=self._cpus_used, memory=self._memory_used)

    def _dimensions(self, demand: Resources) -> Iterator[tuple[float, float, float]]:
        """`(reserved, requested, total)` for each dimension that can
        actually refuse this demand.

        A dimension the budget doesn't constrain, or that the step doesn't
        declare, is skipped -- neither can ever be the reason something is
        held back, so both admission questions below reduce to one loop over
        the dimensions that count.
        """
        if self.total.cpus is not None and demand.cpus is not None:
            yield self._cpus_used, demand.cpus, self.total.cpus
        if self.total.memory is not None and demand.memory is not None:
            yield self._memory_used, demand.memory, self.total.memory

    def _fits(self, demand: Resources) -> bool:
        """Whether `demand` fits in what is currently unreserved."""
        return all(reserved + requested <= total for reserved, requested, total in self._dimensions(demand))

    def _leaves_room_for(self, demand: Resources, behind: Resources) -> bool:
        """Whether granting `demand` still leaves `behind` able to start as
        soon as the work running *now* drains.

        The three-term test `_dimensions` cannot express: once everything
        currently reserved finishes, what remains is the outstanding backfill
        grants plus this one, so `behind` fits iff

            behind + already_backfilled + demand <= total

        holds in every dimension. Bounding each grant against `total` on its
        own is not enough and was a real bug in an earlier draft: two 30 GiB
        grants each satisfy `70 + 30 <= 100` individually, and together leave
        a 70 GiB head unable to start in a 100 GiB budget.

        A dimension the *candidate* leaves unset contributes nothing and is
        skipped -- work that consumes no CPU cannot delay anyone on CPU, and
        `behind + already_backfilled <= total` is already true there by
        induction over the grants that got us here.

        Both `demand` and `behind` must already be `resolved_against` this
        budget's totals; the callers do that, so `"all"` never reaches the
        arithmetic here as a string.
        """
        pairs = (
            (behind.cpus, self._backfilled_cpus, demand.cpus, self.total.cpus),
            (behind.memory, self._backfilled_memory, demand.memory, self.total.memory),
        )
        return all((held or 0) + outstanding + requested <= total for held, outstanding, requested, total in pairs if total is not None and requested is not None)

    def _exceeds_total(self, demand: Resources) -> bool:
        """Whether `demand` could never fit, even in a completely idle budget."""
        return any(requested > total for _, requested, total in self._dimensions(demand))

    def _reserve(self, demand: Resources) -> None:
        """Add `demand` to the reserved totals. Caller holds the lock."""
        self._cpus_used += demand.cpus or 0.0
        self._memory_used += demand.memory or 0

    def try_acquire(self, demand: Resources, label: str = "") -> tuple[bool, int]:
        """Reserve `demand` if it is admissible right now. Never blocks.

        Args:
            demand: What the step declared. An empty `Resources` always
                succeeds and reserves nothing.
            label: Step name, used only in the over-budget warning.

        Returns:
            `(granted, generation)`. On refusal the caller should reap any
            in-flight work and, if it has nothing else to do, park in
            `wait_for_change(generation)` -- passing back the generation
            returned here is what makes the wait race-free.
        """
        demand = demand.resolved_against(self.total)
        with self._cond:
            if demand.is_empty():
                return True, self._generation
            ident = threading.get_ident()
            # Larger than the entire budget: waiting could never make it fit,
            # so grant it now rather than hang. It is still reserved, which
            # pushes the reserved total over the budget and blocks every
            # later admission until it finishes -- it does not get to run
            # alongside anything that starts after it.
            if self._exceeds_total(demand):
                logger.warning(
                    "step %s declares %s, more than the whole budget (%s) -- running it anyway, unconstrained",
                    label or "<unnamed>",
                    demand.describe(),
                    self.total.describe(),
                )
                self._waiters.pop(ident, None)
                self._reserve(demand)
                return True, self._generation
            my_ticket = self._waiters.get(ident)
            oldest = min(self._waiters.values(), default=None)
            ahead_of_us = oldest is not None and (my_ticket is None or oldest < my_ticket)
            if not ahead_of_us and self._fits(demand):
                self._waiters.pop(ident, None)
                self._reserve(demand)
                return True, self._generation
            if my_ticket is None:
                self._waiters[ident] = self._next_ticket
                self._next_ticket += 1
            return False, self._generation

    def _backfill_operands(self, demand: Resources, behind: Resources) -> tuple[Resources, Resources] | None:
        """Both footprints resolved against this pool, or `None` when the
        candidate reserves nothing and is therefore admissible outright.

        The shared preamble of `can_backfill` and `try_backfill`. Kept in one
        place because it encodes two decisions those two must never disagree
        on: that a `cpus="all"` footprint is measured against *this* total
        before any arithmetic, and that an empty demand short-circuits to
        "yes" -- it cannot delay anything it is not competing for.
        """
        demand = demand.resolved_against(self.total)
        if demand.is_empty():
            return None
        return demand, behind.resolved_against(self.total)

    def _backfillable(self, demand: Resources, behind: Resources) -> bool:
        """Whether `demand` could be backfilled past a head needing `behind`.
        Both already resolved; caller holds the lock.
        """
        oldest = min(self._waiters.values(), default=None)
        my_ticket = self._waiters.get(threading.get_ident())
        if oldest is not None and (my_ticket is None or oldest < my_ticket):
            return False  # a sibling recipe is queued ahead of us
        return self._fits(demand) and self._leaves_room_for(demand, behind)

    def can_backfill(self, demand: Resources, behind: Resources) -> bool:
        """Whether `try_backfill` would grant `demand` right now, without
        reserving anything.

        For deciding whether a candidate is worth the work of preparing --
        the scheduler resolves a step's wiring before it has a unit to
        admit, and that is wasted (and surfaces errors early) for a step
        that could not be admitted anyway. Advisory by nature: capacity can
        change before the real `try_backfill`, which simply refuses then.
        """
        operands = self._backfill_operands(demand, behind)
        if operands is None:
            return True
        with self._cond:
            return self._backfillable(*operands)

    def try_backfill(self, demand: Resources, behind: Resources, label: str = "") -> bool:
        """Reserve `demand` only if doing so cannot delay a unit needing
        `behind`. Never blocks, never queues.

        Admission blocks on the head of the queue so a large step is never
        starved by a stream of small ones -- but a head that does not fit
        also stops everything behind it, idling a machine that has room for
        work the head will not use anyway. This is the escape hatch, and it
        is deliberately *not* `try_acquire` with a flag:

        - `try_acquire` refuses on FIFO fairness as well as capacity, and a
          backfill must keep honouring that (jumping a sibling recipe's older
          ticket is exactly the cross-recipe starvation the tickets prevent);
        - but a `try_acquire` **grant pops the caller's ticket**, and the
          caller here is the very scheduler thread whose head is parked. It
          would give up the queue position it is holding on the head's behalf.

        So this grants without ever touching `_waiters`: no ticket is taken,
        and none is dropped.

        Args:
            demand: What the candidate unit reserves while it runs.
            behind: What the parked head unit needs. The grant must leave
                room for it -- see `_leaves_room_for`.
            label: Step name, for logging.

        Returns:
            Whether `demand` was reserved. On `True` the caller must later
            `release(demand, backfilled=True)`.

        Note:
            Only correct when called *after* this thread's own `try_acquire`
            refusal in the same pass: that refusal is what registers the
            ticket which makes the fairness check below read as "we are the
            oldest waiter" rather than "someone is ahead of us".
        """
        operands = self._backfill_operands(demand, behind)
        if operands is None:
            return True  # reserves nothing, so it can never delay anything
        demand, behind = operands
        with self._cond:
            if not self._backfillable(demand, behind):
                return False
            self._reserve(demand)
            self._backfilled_cpus += demand.cpus or 0.0
            self._backfilled_memory += demand.memory or 0
            logger.debug("backfilled step %s (%s) past a parked head needing %s", label or "<unnamed>", demand.describe(), behind.describe())
            return True

    def release(self, demand: Resources, *, backfilled: bool = False) -> None:
        """Return `demand` to the budget and wake every parked scheduler.

        Args:
            demand: Exactly what `try_acquire` or `try_backfill` was granted
                for this unit -- passed as *declared*, `"all"` and all; it is
                resolved here the same way, against the same total, so what
                is returned is exactly what was reserved.
            backfilled: Whether this reservation came from `try_backfill`.
                Must match how it was granted -- the outstanding-backfill
                total it feeds is what keeps the cumulative admission test
                honest, and a missed decrement makes backfill quietly
                refuse everything for the rest of the run.
        """
        if demand.is_empty():
            return
        demand = demand.resolved_against(self.total)
        with self._cond:
            self._cpus_used = max(0.0, self._cpus_used - (demand.cpus or 0.0))
            self._memory_used = max(0, self._memory_used - (demand.memory or 0))
            if backfilled:
                self._backfilled_cpus = max(0.0, self._backfilled_cpus - (demand.cpus or 0.0))
                self._backfilled_memory = max(0, self._backfilled_memory - (demand.memory or 0))
            self._generation += 1
            self._cond.notify_all()

    def wait_for_change(self, since: int, timeout: float | None = None) -> None:
        """Park until the budget changes.

        Args:
            since: The generation `try_acquire` refused at. If anything has
                been released since then this returns immediately, which is
                what makes refusal-then-park race-free.
            timeout: Optional cap on the wait, in seconds.
        """
        with self._cond:
            if self._generation != since:
                return
            self._cond.wait(timeout)

    def abandon(self) -> None:
        """Give up this thread's place in the queue.

        A scheduler that stops waiting -- because it failed, or finished --
        must not leave a ticket behind: strict FIFO means a stale ticket
        from a dead scheduler would block every later arrival forever.
        Called from `_run_recipe`'s exit path.
        """
        with self._cond:
            if self._waiters.pop(threading.get_ident(), None) is not None:
                self._generation += 1
                self._cond.notify_all()
