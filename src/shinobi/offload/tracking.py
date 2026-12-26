"""Finding, querying and following the runs `stimela-ninja` has offloaded.

`stimela-ninja status HANDLE` answers one question about one handle you already
know the path of. That is the whole of run tracking today, which is thin
for a tool whose runs last hours: a `--remote` launch prints a handle
path and an `ssh host tail -f ...` line, and from then on keeping track
of what is running where is the operator's problem.

This module is the plural version. It publishes a launch's handle
(`publish_handle`), discovers the handles a workspace has accumulated
(`discover`), resolves one by name or id (`find`), asks each engine what
became of its run (`probe`), and streams a running one's log locally
(`follow`, over ssh for `--remote` and from the shared filesystem for
mixed and worker submissions). Presentation lives in the CLI; nothing here
imports `rich` or `click`.

Each `stimela-ninja run --remote` and `stimela-ninja compile --submit` writes a new
version-2 handle at `.shinobi/<launch_id>/handle.json`, published
no-replace, so relaunching a target never overwrites the handle of a run
that may still be going. The launch id is a UUID4 minted per hand-off.
It identifies the *hand-off* and nothing else: it is not the dispatch
run id a manifest records, not a worker attempt id, not a mixed
submission's workflow id and not a scheduler job id, and must never be
reused as any of them. A handle also records the `name` an operator
types (`<file stem>.<target>` for `--remote`, the recipe name for
Slurm); several launches may share a name, and the newest wins when one
is asked for by name.

Handles written before version 2 live at `.shinobi/<name>/handle.json`
and are read as they always were: the directory is the name and there is
no launch id. They are never rewritten or moved. A mixed or worker
submission's pointer lives at `pointer_path(base, workflow_id)` and is
named after its recipe; it has a workflow id and no launch id, and the
two are never conflated.

Every handle lives on storage other people may be able to write, so each
field is validated before it reaches a path, a scheduler argv or the
terminal, and a malformed handle becomes an `UNKNOWN` state rather than a
crash. Probing is observational: it reads records and asks the scheduler,
and never finalizes, releases or rewrites anything. `cancel` acts on the
run itself, but it does not rewrite the handle either.

The contract `shinobi.offload` established for status holds throughout:
state is reconstructed *fresh* on every call, from the handle plus one
round trip to the engine. No daemon, no local state file that can
disagree with the cluster, nothing to leave running. A `stimela-ninja runs` on a
laptop that has been asleep for two days is as accurate as one issued a
second after launch.
"""

from __future__ import annotations

import json
import math
import os
import re
import shlex
import subprocess
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from shinobi.backends.slurm_script import SLURM_ACTIVE_STATES, SLURM_FAILED_STATES, is_slurm_job_id, slurm_state_name
from shinobi.exceptions import BackendError
from shinobi.storage import open_regular_file, publish_new_file, read_regular_file

# The timestamp `launch_remote` embeds in `stimela-ninja-run-<ts>[-<id8>].log` (and legacy `ninja-run-...`), for
# handles written before `launched_at` was recorded as a field of its own.
_LOG_TS = re.compile(r"-run-(\d+)(?:-[0-9a-f]{8})?\.log\Z")

# Version 2 handles carry `schema_version`, `launch_id`, `name` and
# `launched_at` beside each engine's own fields, which are unchanged so an
# older `stimela-ninja status <path>` still reads them.
HANDLE_SCHEMA_VERSION = 2
# The largest handle file that will be read. A handle holds a few strings and
# at most one short `step: job id` entry per step, so this leaves room for tens
# of thousands of steps while a planted huge file costs a listing nothing.
MAX_HANDLE_BYTES = 4 * 1024**2
# The shortest launch-id prefix `find` will resolve. Shorter prefixes would
# match by accident far too often to be worth the typing they save.
MIN_ID_PREFIX = 4
# The canonical lowercase spelling `str(uuid.UUID)` produces. Anything else is
# refused as a launch id before it can become part of a path.
_LAUNCH_ID = re.compile(r"\A[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\Z")

_EXIT_STATUS = re.compile(r"\A[0-9]{1,3}\Z")

RUNNING = "RUNNING"
FINISHED = "FINISHED"
UNKNOWN = "UNKNOWN"

# `cancel` outcomes, beside `FINISHED`. These are not run states: a run that
# was signalled is `FINISHED` with its exit status like any other.
STOPPED = "STOPPED"
REQUESTED = "REQUESTED"


@dataclass
class RunState:
    """What an engine says about one offloaded run, right now.

    Attributes:
        state: `RUNNING`, `FINISHED` or `UNKNOWN`.
        exit_code: The run's exit status, when it finished and the engine
            could report one. `None` while running, and for a finished run
            whose exit file never appeared.
        detail: Engine-specific extra, e.g. the per-step Slurm states
            behind an aggregate, or why a probe came back `UNKNOWN`.
        finished_at: Unix time the run ended, where the engine could say.
            Without it a finished run's "elapsed" counts to *now*, which
            grows every time you list it and describes your own patience
            rather than how long the job took.
    """

    state: str
    exit_code: int | None = None
    detail: str = ""
    finished_at: float | None = None

    @property
    def running(self) -> bool:
        return self.state == RUNNING

    @property
    def failed(self) -> bool:
        return self.state == FINISHED and self.exit_code not in (0, None)

    def describe(self) -> str:
        """One-line rendering, matching what `stimela-ninja status` has always
        printed for an ssh handle so the existing command's output does
        not shift under anyone parsing it.
        """
        if self.state == RUNNING:
            return RUNNING
        if self.state == FINISHED:
            return "FINISHED (success)" if self.exit_code == 0 else f"FINISHED (exit {self.exit_code})"
        return UNKNOWN


@dataclass
class CancelResult:
    """What became of a `cancel` request.

    Attributes:
        outcome: `STOPPED` when the run ended after it was signalled, by this
            request or an earlier one, `FINISHED` when it ended without being
            signalled, or `REQUESTED` when it was asked to stop and had recorded
            no exit status within the wait. The run signals itself on that
            request, so `REQUESTED` does not say that it already has.
        exit_code: The recorded exit status; `None` for `REQUESTED`.
            `STOPPED` alone does not mean an orderly stop: `stimela-ninja run` exits
            130 when interrupted and 1 when a step could not be stopped.
    """

    outcome: str
    exit_code: int | None = None


@dataclass
class Launch:
    """A discovered handle, its identity, and the state of the run behind
    it. `state` is None until something probes it -- `discover` is cheap
    and offline by design, so a caller that only wants to list what exists
    never pays for a round trip per launch.

    `launch_id` is the hand-off's UUID, set only for a version-2 handle
    whose recorded `launch_id` is its directory. It is not a run id,
    attempt id, workflow id or job id. `workflow_id` is set only for a
    mixed or worker submission's pointer (or a submission's own
    `handle.json`, read by path) whose directory is a canonical UUID; such
    a handle has no launch id. A handle written before version 2 under
    `.shinobi/<name>/` has neither.
    """

    name: str
    handle_path: Path
    engine: str
    handle: dict[str, Any] = field(default_factory=dict)
    launched_at: float | None = None
    state: RunState | None = None
    launch_id: str | None = None
    workflow_id: str | None = None

    @property
    def short_id(self) -> str:
        """The first eight characters of the launch id, or `-` when there
        is none. Enough to type back to `find`.
        """
        return self.launch_id[:8] if self.launch_id else "-"

    @property
    def display_id(self) -> str:
        """`short_id`, or `wf:<first eight>` for a submission pointer, so a
        listing never shows a workflow id as though it were a launch id.
        Either prefix (without `wf:`) can be typed back to `find`.
        """
        if self.launch_id:
            return self.launch_id[:8]
        if self.workflow_id:
            return f"wf:{self.workflow_id[:8]}"
        return "-"

    @property
    def host(self) -> str:
        """Where the run went. A slurm handle names no host -- the scheduler
        chose the nodes -- so it reports its engine instead, and so does any
        other engine that turns out not to have one. Naming *slurm*
        specifically (as this first did) would have printed `(slurm)` in the
        host column of the first non-ssh engine to arrive, which is a wrong
        answer rather than a missing one.
        """
        return str(self.handle.get("host") or f"({self.engine})")

    @property
    def log_path(self) -> str | None:
        """Remote path of the combined stdout/stderr log, for engines that
        have one. Slurm's output is per-job, so there is no single file to
        point at; `follow` streams a mixed or worker submission's logs from
        its submission directory instead.
        """
        path, log_file = self.handle.get("path"), self.handle.get("log_file")
        if not (isinstance(path, str) and path and isinstance(log_file, str) and log_file):
            return None
        return f"{path.rstrip('/')}/{log_file}"


def new_launch_id() -> str:
    """Mint the id of one hand-off: a fresh UUID4 in canonical form.

    Minted per `stimela-ninja run --remote` or `stimela-ninja compile --submit`, never
    derived from anything else and never reused as a run id, attempt id,
    workflow id or job id.
    """
    return str(uuid.uuid4())


def is_launch_id(value: object) -> bool:
    """Whether `value` is spelled as a launch id: a canonical lowercase
    UUID, the only form accepted before an id becomes part of a path.
    """
    return isinstance(value, str) and _LAUNCH_ID.match(value) is not None


def handle_path(base: Path | str, launch_id: str) -> Path:
    """Where the handle of launch `launch_id` lives under `base`.

    Raises `ValueError` for anything but a canonical UUID, before a path is
    built from it, so an id cannot address anything outside `.shinobi`.
    """
    if not is_launch_id(launch_id):
        raise ValueError(f"launch_id must be a canonical lowercase UUID, got {launch_id!r}")
    return Path(base) / ".shinobi" / launch_id / "handle.json"


def pointer_path(base: Path | str, workflow_id: str) -> Path:
    """Where a mixed or worker submission's pointer for `workflow_id` lives
    under `base`: `<base>/.shinobi/<workflow_id>/handle.json`.

    Deliberately separate from `handle_path`, although the layout matches:
    a workflow id and a launch id are different identities and never share
    an API. Raises `ValueError` for anything but a canonical lowercase
    UUID, before a path is built from it.
    """
    if not is_launch_id(workflow_id):
        raise ValueError(f"workflow_id must be a canonical lowercase UUID, got {workflow_id!r}")
    return Path(base) / ".shinobi" / workflow_id / "handle.json"


def publish_handle(base: Path | str, handle: Mapping[str, Any]) -> Path:
    """Write `handle` as a new version-2 handle under `base` and return its path.

    The handle lands at `handle_path(base, launch_id)` and is published
    no-replace by `storage.publish_new_file`: an existing handle is never
    overwritten, and a clash raises `FileExistsError`. Only the directories
    this call creates and the handle's own directory are synced, never the
    ancestors of `base`. A launch directory that already exists is not
    re-synced: a caller that creates it first (as `stimela-ninja compile --submit`
    does, for its job logs) must create it with `storage.ensure_directory`.
    On a filesystem without hard links the handle is created exclusively
    instead. An `OSError` raised after the link (a
    failed directory sync) leaves the handle visible but of uncertain
    durability, so a caller must not assume no handle exists.

    `handle` must carry a non-empty `engine` and `name` and a canonical
    UUID `launch_id`. `schema_version` is set here and `launched_at`
    defaults to now.
    """
    launch_id = handle.get("launch_id")
    path = handle_path(base, launch_id)
    for key in ("engine", "name"):
        value = handle.get(key)
        if not isinstance(value, str) or not value:
            raise ValueError(f"a launch handle needs a non-empty string {key!r}, got {value!r}")
    record: dict[str, Any] = {"schema_version": HANDLE_SCHEMA_VERSION, **{key: value for key, value in handle.items() if key != "schema_version"}}
    if not record.get("launched_at"):
        record["launched_at"] = time.time()
    payload = json.dumps(record, indent=2).encode()
    # Readable as a handle always was (umask-filtered 0666), unlike worker records.
    return publish_new_file(path, lambda stream: stream.write(payload), durability="parent", exclusive_fallback=True, mode=0o666)


# A worker submission's pointer, whoever runs its steps: the compiled Slurm
# jobs, or an engine given its exported commands. A tuple, because a handle's
# `engine` can be any JSON value and a set cannot be asked about a list.
WORKER_ENGINES = ("slurm-worker", "worker")


def _is_submission_pointer(data: dict[str, Any]) -> bool:
    """A mixed submission's handle, or a worker submission's pointer or its
    in-submission `handle.json` -- each named by its recipe, never by a
    launch id.
    """
    return (data.get("engine") == "slurm" and bool(data.get("mixed"))) or data.get("engine") in WORKER_ENGINES


def _handle_name(data: dict[str, Any], directory: str) -> str:
    """The name an operator types for a handle: a submission's recipe, or
    the recorded `name`, falling back to the handle's directory.
    """
    if _is_submission_pointer(data):
        return str(data.get("recipe") or directory)
    return str(data.get("name") or directory)


def _launch_from(path: Path, data: Any) -> Launch | None:
    """The `Launch` a parsed handle at `path` describes, or None to skip it.

    A handle has a launch id only when it records `launch_id` and that is
    its own directory; its name is the recorded `name`. A handle whose
    recorded `launch_id` disagrees with its directory was copied or moved
    and is skipped rather than resolved under an identity it does not
    claim. A mixed or worker submission's pointer records no launch id: it
    is named by its `recipe` and, when its directory is a canonical UUID,
    carries that directory as its `workflow_id` -- never as a launch id. A
    pointer that records a `workflow_id` (as a worker pointer does) is
    skipped by the same rule unless that is its own directory. A worker
    submission's own `handle.json` records none and is read the same way,
    its directory being the submission's. Anything else is a handle from
    before version 2, named by its directory exactly as such handles were
    always read.
    """
    if not isinstance(data, dict):
        return None
    directory = path.parent.name
    launch_id = workflow_id = None
    recorded = data.get("launch_id")
    if recorded is not None:
        if recorded != directory or not is_launch_id(recorded):
            return None
        name, launch_id = str(data.get("name") or directory), recorded
    elif _is_submission_pointer(data):
        recorded_workflow = data.get("workflow_id")
        if recorded_workflow is not None and (recorded_workflow != directory or not is_launch_id(recorded_workflow)):
            return None
        name = _handle_name(data, directory)
        workflow_id = directory if is_launch_id(directory) else None
    else:
        name = directory
    return Launch(
        name=name,
        handle_path=path,
        engine=str(data.get("engine", UNKNOWN)),
        handle=data,
        launched_at=_launched_at(data, path),
        launch_id=launch_id,
        workflow_id=workflow_id,
    )


def read_handle(path: Path, *, follow_symlinks: bool = False) -> Any:
    """Parse the handle file at `path` as JSON, whatever it turns out to hold.

    Only a regular file of at most `MAX_HANDLE_BYTES` is read, so a FIFO or
    an enormous file cannot hang or exhaust a listing. `follow_symlinks` is
    for a path the operator typed. Raises `OSError` if it cannot be opened
    and `ValueError` if it is not such a file, not UTF-8 or not JSON.
    """
    payload, _info = read_regular_file(path, limit=MAX_HANDLE_BYTES, follow_symlinks=follow_symlinks)
    try:
        return json.loads(payload.decode())
    except RecursionError:
        raise ValueError(f"{path} is nested too deeply to be a handle") from None


def discover(base: Path | str | None = None) -> list[Launch]:
    """Every launch handle under `base`, oldest first.

    Handles live at `.shinobi/<launch_id>/handle.json` -- the layout
    `stimela-ninja run --remote` and `stimela-ninja compile --submit` write and
    `stimela-ninja clean --launches` removes -- beside older handles at
    `.shinobi/<name>/handle.json` and mixed and worker submissions'
    pointers at `.shinobi/<workflow_id>/handle.json` (see `_launch_from`
    and `pointer_path`). Each launch has a name an operator can type; a
    version-2 handle also has a launch id that tells relaunches of one name
    apart, and a submission pointer a workflow id. A handle whose recorded
    `launch_id` or `workflow_id` is not its own directory is skipped.

    Ordered by launch time, so the newest launch of a name is the last one
    listed. Equal launch times are broken by publication order (the handle
    file's modification time in nanoseconds; a handle is written once and
    never touched again), then by id or name so the order is total.

    A handle that will not parse is skipped rather than fatal: one
    truncated file (a launch interrupted mid-write) must not take down the
    listing of every other run. So is one that is not a regular file or is
    a symlink: `stimela-ninja` only ever publishes regular files there, and nobody
    chose this path by hand.
    """
    root = Path(base) if base is not None else Path.cwd()
    launches: list[Launch] = []
    for path in sorted(root.glob(".shinobi/*/handle.json")):
        try:
            data = read_handle(path)
        except (OSError, ValueError):  # unreadable, not a regular file, undecodable or not JSON
            continue
        launch = _launch_from(path, data)
        if launch is not None:
            launches.append(launch)
    launches.sort(key=_launch_order)
    return launches


def _launch_order(launch: Launch) -> tuple[float, int, str]:
    try:
        published = launch.handle_path.stat().st_mtime_ns
    except OSError:
        published = 0
    return (launch.launched_at or 0.0, published, launch.launch_id or launch.workflow_id or launch.name)


def _timestamp(value: object) -> float | None:
    """`value` as a Unix time, or None unless it is a finite, non-negative
    number. JSON can spell an infinity or an integer no float holds, and
    neither may reach the arithmetic behind a listing.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        stamp = float(value)
    except OverflowError:
        return None
    return stamp if math.isfinite(stamp) and stamp >= 0 else None


def _launched_at(handle: dict[str, Any], path: Path) -> float | None:
    """When the run was launched, best-effort, in three descending orders
    of directness: the field `launch_remote` records, the timestamp it
    embeds in the log filename (for handles written before that field
    existed), and failing both the handle file's own mtime -- which is
    written once, at launch, and never touched again. A recorded time that
    is not a usable number is passed over like a missing one.
    """
    stamp = _timestamp(handle.get("launched_at"))
    if stamp is not None:
        return stamp
    match = _LOG_TS.search(str(handle.get("log_file", "")))
    stamp = _timestamp(float(match.group(1))) if match else None
    if stamp is not None:
        return stamp
    try:
        return path.stat().st_mtime
    except OSError:
        return None


class AmbiguousLaunchError(LookupError):
    """A run reference matched more than one launch.

    Attributes:
        ref: The reference as typed.
        candidates: Every launch it matched, oldest first. Its `launch_id`
            or `workflow_id` says which identity matched; the message uses
            `Launch.display_id`, which shows a launch id as its first eight
            characters and marks only a workflow id, as `wf:<first eight>`.
        name_only: Whether `ref` can only mean a name the candidates share,
            and not also the start of one of their ids.
    """

    def __init__(self, ref: str, candidates: list[Launch], *, name_only: bool = False):
        self.ref = ref
        self.candidates = candidates
        self.name_only = name_only
        super().__init__(f"{ref!r} matches {len(candidates)} launches: {', '.join(launch.display_id for launch in candidates)}")


# The marker `Launch.display_id` puts before a workflow id, accepted back by
# `find` so a listing's ID column can be typed as shown.
_WORKFLOW_PREFIX = "wf:"


def _match_ids(ref: str, launches: list[Launch], ids) -> Launch | None:
    """The one launch whose id (from `ids`) is `ref`, or the one whose id
    starts with a `ref` of at least `MIN_ID_PREFIX` characters; None if
    there is none, `AmbiguousLaunchError` if a prefix matches several.
    """
    for launch in launches:
        if ids(launch) == ref:
            return launch
    if len(ref) < MIN_ID_PREFIX:
        return None
    prefixed = [launch for launch in launches if (ids(launch) or "").startswith(ref)]
    if len(prefixed) > 1:
        raise AmbiguousLaunchError(ref, prefixed)
    return prefixed[0] if prefixed else None


def find(name_or_path: str, base: Path | str | None = None, *, unique: bool = False) -> Launch:
    """Resolve one launch from a run reference, so `stimela-ninja runs`,
    `stimela-ninja status` and `stimela-ninja logs` accept each other's output.

    In order, the reference is: the path of an existing handle file or of
    a launch directory holding one (including a worker submission
    directory, whose own `handle.json` is read); an exact launch id; an
    exact submission workflow id; an exact name, of which the newest launch wins (see
    `discover` for the order); and a prefix of at least `MIN_ID_PREFIX`
    characters matching exactly one launch id or workflow id. An exact
    name therefore wins over an id prefix that happens to spell it.

    `wf:<id>` -- the form `stimela-ninja runs` shows for a submission pointer -- is
    matched against workflow ids only, exactly or by a prefix of at least
    `MIN_ID_PREFIX` characters.

    Raises `AmbiguousLaunchError` (a `LookupError`) when a prefix matches
    several launches, or with `unique=True` when several launches share
    the name, or the name also spells the start of another launch's id --
    for a caller about to act on one rather than read it -- and
    `LookupError` when nothing matches, including a handle path whose
    contents are not text, not valid JSON or not a JSON object.
    """
    candidate = Path(name_or_path)
    if candidate.is_dir() and (candidate / "handle.json").is_file():
        candidate = candidate / "handle.json"
    if candidate.is_file():
        try:
            # The operator typed this path, so a symlink to a handle is followed.
            data = read_handle(candidate, follow_symlinks=True)
        except ValueError as exc:  # not text, or not JSON (e.g. truncated)
            raise LookupError(f"{candidate} is not a readable launch handle: {exc}") from None
        if not isinstance(data, dict):
            raise LookupError(f"{candidate} does not hold a launch handle")
        # A handle named by path is read as it stands, as handle paths always
        # were, even one `discover` skips because its recorded id disagrees
        # with its directory: the operator chose this file, not an identity.
        # It keeps its recorded name but claims no launch or workflow id.
        return _launch_from(candidate, data) or Launch(
            name=_handle_name(data, candidate.parent.name),
            handle_path=candidate,
            engine=str(data.get("engine", UNKNOWN)),
            handle=data,
            launched_at=_launched_at(data, candidate),
        )
    launches = discover(base)
    if name_or_path.startswith(_WORKFLOW_PREFIX):
        match = _match_ids(name_or_path[len(_WORKFLOW_PREFIX) :], launches, lambda launch: launch.workflow_id)
        if match is None:
            raise LookupError(name_or_path)
        return match
    for launch in launches:
        if launch.launch_id == name_or_path:
            return launch
    for launch in launches:
        if launch.workflow_id == name_or_path:
            return launch
    named = [launch for launch in launches if launch.name == name_or_path]
    if named:
        if unique:
            # Anyone who can write the workspace can name a launch after the
            # start of another's id, so here the name must not win over it.
            def spelled(launch: Launch) -> bool:
                return len(name_or_path) >= MIN_ID_PREFIX and (launch.launch_id or launch.workflow_id or "").startswith(name_or_path)

            matches = [launch for launch in launches if launch.name == name_or_path or spelled(launch)]
            if len(matches) > 1:
                raise AmbiguousLaunchError(name_or_path, matches, name_only=not any(map(spelled, matches)))
        return named[-1]
    match = _match_ids(name_or_path, launches, lambda launch: launch.launch_id or launch.workflow_id)
    if match is None:
        raise LookupError(name_or_path)
    return match


def probe(launch: Launch) -> RunState:
    """Ask `launch`'s engine what became of it. One round trip; raises
    `BackendError` if the engine could not be reached at all, since a
    silent `UNKNOWN` for an unreachable cluster is indistinguishable from
    a run that genuinely vanished.
    """
    if launch.engine == "ssh":
        return probe_ssh(launch.handle)
    if launch.engine == "slurm":
        return probe_slurm(launch.handle)
    if launch.engine in WORKER_ENGINES:
        from shinobi.offload.worker import worker_status

        return worker_status(launch.handle, workflow_id=launch.workflow_id)
    return RunState(UNKNOWN, detail=f"unknown engine {launch.engine!r}")


def cancel(launch: Launch, *, wait: int = 30) -> CancelResult:
    """Ask `launch`'s run to stop, waiting up to `wait` seconds for it to
    record an exit status.

    Only a `--remote` (ssh) launch with a launch id can be cancelled; see
    `offload.ssh.cancel_ssh` for how its process is verified first. Raises
    `BackendError` for any other launch, for a run that cannot be verified
    and for a host that gives no usable answer.
    """
    if launch.engine != "ssh":
        hint = "; cancel its jobs with `scancel`" if launch.engine in ("slurm", "slurm-worker") else ""
        raise BackendError(f"only `stimela-ninja run --remote` launches can be cancelled, and this one's engine is {launch.engine!r}{hint}. Nothing was signalled")
    if launch.launch_id is None:
        recorded = launch.handle.get("launch_id")
        if recorded is None:
            raise BackendError(
                "this handle records no launch id (it was launched before handles carried one), so its process cannot be verified; stop it on the host yourself. Nothing was signalled"
            )
        raise BackendError(
            f"this handle records launch id {recorded!r} but was not read from a directory of that name, as a copied or moved handle is not; use the launch id from `stimela-ninja runs`. Nothing was signalled"
        )
    from shinobi.offload.ssh import cancel_ssh

    return cancel_ssh(launch.handle, launch_id=launch.launch_id, wait=wait)


def probe_all(launches: list[Launch], *, max_workers: int = 8) -> list[Launch]:
    """Probe every launch concurrently, filling in `state` in place.

    Concurrent because each probe is an ssh round trip that is almost
    entirely latency: a serial sweep of a dozen launches against a
    cluster on the other side of an ocean takes long enough that the
    listing feels broken. A probe that raises becomes an `UNKNOWN` row
    carrying the reason -- one unreachable host, or one handle whose
    fields are not what its engine expects, must not empty the table.
    """
    if not launches:
        return launches

    def _one(launch: Launch) -> None:
        try:
            launch.state = probe(launch)
        except (BackendError, OSError) as exc:
            launch.state = RunState(UNKNOWN, detail=str(exc))
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            # A malformed handle: a missing or mistyped field.
            launch.state = RunState(UNKNOWN, detail=f"malformed handle: {type(exc).__name__}: {exc}")

    with ThreadPoolExecutor(max_workers=min(max_workers, len(launches))) as pool:
        list(pool.map(_one, launches))
    return launches


def _recorded_status(line: str, handle: Mapping[str, Any]) -> int | None:
    """The exit status in `line`, the first of an exit file, or None if it is
    not one of `handle`'s launch.

    A launch with a `wrapper_version` records `<status> <launch id>[ signalled]`
    and only its own full id will do. An older one records only the status.
    """
    status, _, owner = line.partition(" ")
    if not _EXIT_STATUS.match(status):
        return None
    owner = owner.removesuffix(" signalled")
    launch_id = handle.get("launch_id")
    if handle.get("wrapper_version", 0) == 0:
        if not owner:
            return int(status)
        # A caller may keep only the fields a probe needs, and then there is no
        # id to compare with.
        launch_id = launch_id or owner
    return int(status) if is_launch_id(owner) and owner == launch_id else None


def probe_ssh(handle: dict[str, Any]) -> RunState:
    """Structured form of `offload.ssh.status_ssh`: same single round trip
    and the same shell test, returning the state rather than a sentence
    about it, so a table can align on it and a follower can wait for it. A
    handle with a missing or mistyped field is `UNKNOWN` without any ssh.

    An exit file that does not hold an exit status of this launch says nothing
    about it, so the run is then `RUNNING` if its process is there, as it is
    with no exit file, and otherwise `UNKNOWN`.
    """
    from shinobi.offload.ssh import _ssh

    for key in ("host", "path", "pid", "exit_file"):
        value = handle.get(key)
        if not isinstance(value, str) or not value:
            return RunState(UNKNOWN, detail=f"malformed handle: {key!r} must be a non-empty string, got {value!r}")
    host, path, pid = handle["host"], handle["path"], handle["pid"]
    exit_path = f"{path.rstrip('/')}/{handle['exit_file']}"
    quoted = shlex.quote(exit_path)
    # The exit file's mtime is when the run ended -- it is written once, by
    # the shell wrapper, immediately after the recipe returns. Asked for in
    # the same round trip as the exit code, and tolerant of failure: `-c` is
    # GNU stat and `-f` is BSD's, and a host with neither still gets a
    # perfectly good state, just no end time.
    check = (
        f"if [ -f {quoted} ]; then head -n 1 {quoted}; stat -c %Y {quoted} 2>/dev/null || stat -f %m {quoted} 2>/dev/null || :; fi; "
        f"kill -0 {shlex.quote(pid)} 2>/dev/null && echo RUNNING || echo UNKNOWN"
    )
    proc = _ssh(host, check)
    if proc.returncode != 0:
        raise BackendError(f"could not query status on {host}: {proc.stderr.strip()}")
    lines = proc.stdout.splitlines()
    exit_code = _recorded_status(lines[0], handle) if lines else None
    if exit_code is not None:
        stamp = lines[1] if len(lines) > 1 and lines[1].isdigit() else None
        return RunState(FINISHED, exit_code=exit_code, finished_at=_timestamp(float(stamp)) if stamp else None)
    if lines and lines[-1] == RUNNING:
        return RunState(RUNNING)
    if len(lines) > 1:
        return RunState(UNKNOWN, detail=f"exit file {exit_path} does not hold an exit status of this launch, and there is no live process")
    # No exit file and no live process. The usual cause is a run killed
    # outright -- OOM, node reboot, `scancel` -- which writes no exit code
    # because the shell that would have written it died too.
    return RunState(UNKNOWN, detail="no exit file and no live process")


def _handle_jobs(handle: Mapping[str, Any]) -> dict[str, str]:
    """A plain Slurm handle's `jobs`, checked: a non-empty object mapping
    step names to plain numeric job ids.

    Raises `ValueError` otherwise, before any id can reach a scheduler
    argv: a handle is a file on shared storage, not a trusted record.
    """
    jobs = handle.get("jobs")
    if not isinstance(jobs, dict) or not jobs:
        raise ValueError(f"'jobs' must be a non-empty object of step name to Slurm job id, got {jobs!r}")
    for name, job_id in jobs.items():
        if not isinstance(name, str) or not is_slurm_job_id(job_id):
            raise ValueError(f"'jobs' entry {name!r}: {job_id!r} is not a Slurm job id")
    return dict(jobs)


# Per-job verdicts, in aggregate precedence: one running job keeps the
# whole workflow running, an unaccounted one makes it unknown, and only
# then does a failure decide it.
_JOB_RUNNING, _JOB_UNKNOWN, _JOB_FAILED, _JOB_COMPLETED = range(4)


def _job_verdict(state: str) -> int:
    name = slurm_state_name(state)
    if name in SLURM_ACTIVE_STATES:
        return _JOB_RUNNING
    if name == "COMPLETED":
        return _JOB_COMPLETED
    if name.startswith("CANCELLED") or name in SLURM_FAILED_STATES:
        return _JOB_FAILED
    # Not yet in accounting, or a state this vocabulary does not know:
    # never a finished run.
    return _JOB_UNKNOWN


def probe_slurm(handle: dict[str, Any]) -> RunState:
    """Aggregate a compiled DAG's per-job Slurm states into one row.

    A submitted recipe is many jobs; a listing has one line. Precedence is
    RUNNING, then UNKNOWN, then FINISHED (failure), then FINISHED
    (success): pending or running anywhere means the workflow is still
    going; a job neither `sacct` nor `squeue` can account for means nobody
    can say; any failure means it failed (an `afterok` chain will not
    proceed past one anyway); and only all-`COMPLETED` is success. A
    handle whose `jobs` are malformed is `UNKNOWN` without asking the
    scheduler anything.
    """
    if handle.get("mixed"):
        from shinobi.offload.mixed import mixed_status

        return mixed_status(handle)
    try:
        jobs = _handle_jobs(handle)
    except ValueError as exc:
        return RunState(UNKNOWN, detail=f"malformed handle: {exc}")
    from shinobi.offload.slurm import query_job_states

    states = query_job_states(jobs)
    detail = ", ".join(f"{name}={state}" for name, state in states.items())
    verdict = min(_job_verdict(state) for state in states.values())
    if verdict == _JOB_RUNNING:
        return RunState(RUNNING, detail=detail)
    if verdict == _JOB_UNKNOWN:
        return RunState(UNKNOWN, detail=detail)
    return RunState(FINISHED, exit_code=1 if verdict == _JOB_FAILED else 0, detail=detail)


# How many rechecks in a row may say `UNKNOWN` before a follow believes it.
# One is not evidence that a run ended: accounting lags, a queue query times
# out, a record is not visible over NFS yet. At the default interval this is
# half a minute.
_UNKNOWN_RECHECKS = 7

# Indirection for tests, which drive the recheck throttle with a fake clock.
_clock = time.monotonic
_sleep = time.sleep


def _read_regular(path: Path, offset: int | None, lines: int) -> tuple[list[str], int | None]:
    """New lines of `path` since byte `offset` (the last `lines` of it when
    `offset` is None) and the offset to resume from.

    Only an existing regular file is read (`open_regular_file`): one not
    there yet returns no lines and None, and a symlink, FIFO or device is
    skipped, so a planted log path cannot redirect the follower or block it
    on a pipe.
    """
    try:
        stream = open_regular_file(path)
    except (OSError, ValueError):
        return [], offset
    with stream:
        if offset is not None and os.fstat(stream.fileno()).st_size < offset:
            offset = 0  # truncated or replaced: start again
        if offset is None:
            # Bounded: a multi-gigabyte log is scanned, never held.
            emitted = list(deque(stream, maxlen=max(lines, 0)))
        else:
            stream.seek(offset)
            emitted = stream.readlines()
        offset = stream.tell()
    return [line.decode(errors="replace").rstrip("\n") for line in emitted], offset


def follow_files(
    paths: Callable[[], Iterable[Path]],
    *,
    root: Path,
    lines: int = 40,
    wait: bool = True,
    stop: threading.Event | None = None,
    state: Callable[[], RunState] | None = None,
    poll: float = 0.5,
    recheck: float = 5.0,
) -> Iterator[str]:
    """Yield the lines of a set of local (shared-filesystem) log files as
    they are written, each prefixed `[<path relative to root>] `.

    `paths` is called on every pass, so files that appear later -- the
    log of a job that has only just started -- are picked up; one not
    there yet is skipped until it is. A file there at the start begins
    `lines` back from its end; one that appears later is read from its
    beginning, since all of it was written during the follow.

    `wait=False` reads once and returns. Otherwise the follow ends when
    `stop` is set or when `state()` says the run has ended, whichever comes
    first, and after one more read either way, so lines written just before
    the end are not lost. `state` is consulted at most once per `recheck`
    seconds, since it may be a scheduler round trip. `FINISHED` ends the
    follow at once; `UNKNOWN` only when `_UNKNOWN_RECHECKS` checks in a row
    say so, since a brief outage looks the same. If `state` raises
    `BackendError` the engine could not be asked, which is not evidence
    either way: the follow goes on and asks again later.
    """
    offsets: dict[Path, int | None] = {}
    start: int | None = None  # the tail, on the first pass only

    def read() -> Iterator[str]:
        for path in paths():
            offset = offsets.get(path)
            emitted, offsets[path] = _read_regular(path, start if offset is None else offset, lines)
            if not emitted:
                continue
            try:
                label = str(path.relative_to(root))
            except ValueError:
                label = str(path)
            if not label.isprintable():  # a file name is not ours to trust on a terminal
                label = ascii(label)[1:-1]
            for line in emitted:
                yield f"[{label}] {line}"

    checked: float | None = None
    unknowns = 0
    while True:
        # Sampled before the read, so a `stop` set at any point is always
        # followed by one complete read before the follow ends.
        stopped = stop is not None and stop.is_set()
        yield from read()
        start = 0
        if not wait or stopped:
            return
        if state is not None:
            now = _clock()
            if checked is None or now - checked >= recheck:
                checked = now
                try:
                    observed = state()
                except BackendError:
                    pass
                else:
                    unknowns = unknowns + 1 if observed.state == UNKNOWN else 0
                    if observed.state == FINISHED or unknowns >= _UNKNOWN_RECHECKS:
                        yield from read()
                        return
        if stop is not None:
            stop.wait(poll)
        else:
            _sleep(poll)


def follow(launch: Launch, *, lines: int = 40, wait: bool = True, stop: threading.Event | None = None) -> Iterator[str]:
    """Yield the remote log of `launch`, line by line, as it is written.

    A mixed or worker submission's logs live on the shared filesystem
    under its submission directory and are read from there instead
    (`follow_files`), each line prefixed with the file it came from. A
    plain Slurm launch has no log to follow.

    Starts `lines` back from the end so a follower joining a run in
    progress sees context rather than an empty screen until the tool next
    speaks. `wait=False` prints that tail and returns, which is the right
    default for a run that has already finished.

    The `tail -F` (not `-f`) is deliberate: a log that is rotated or
    replaced under a long run is exactly the case a plain `-f` silently
    keeps reading the wrong inode for.

    `stop` is how a caller ends a follow that would otherwise never end. A
    finished run's log does not close its stream, it just goes quiet, and
    `tail -F` will wait on it forever; meanwhile this generator is blocked
    inside `readline`, where checking a flag between yields never gets a
    turn. Setting the event therefore *terminates the ssh child*, which
    ends the read with EOF and the iteration with it. Nothing short of
    that interrupts a blocking read on a pipe nobody is writing to.
    """
    if launch.handle.get("mixed"):
        from shinobi.offload.mixed import follow_mixed

        yield from follow_mixed(launch.handle, lines=lines, wait=wait, stop=stop)
        return
    if launch.engine in WORKER_ENGINES:
        from shinobi.offload.worker import follow_worker

        yield from follow_worker(launch.handle, workflow_id=launch.workflow_id, lines=lines, wait=wait, stop=stop)
        return
    log_path = launch.log_path
    if log_path is None:
        raise BackendError(f"{launch.name}: this launch has no single log file to follow (engine {launch.engine!r})")
    host = launch.handle.get("host")
    if not isinstance(host, str) or not host:
        raise BackendError(f"{launch.name}: malformed handle: 'host' must be a non-empty string, got {host!r}")
    remote_cmd = f"tail -n {int(lines)} {'-F ' if wait else ''}{shlex.quote(log_path)}"
    # `--` and the single pre-joined trailing argument for the same reasons
    # `offload.ssh._ssh` uses them: ssh concatenates every trailing element
    # with a space before the remote shell sees it, and a `--` keeps an
    # option-shaped host from being read as an option. Not routed through
    # `_ssh` itself because that one blocks on `subprocess.run`, and the
    # whole point here is to read the pipe while it fills.
    argv = ["ssh", "--", host, f"bash -lc {shlex.quote(remote_cmd)}"]
    # stderr is folded into stdout, not given a pipe of its own. Nothing here
    # ever reads a second pipe -- the loop below is parked in `stdout.readline`
    # for the life of the follow -- so a separate stderr pipe is one that only
    # ever fills: ~64K of ssh warnings, a chatty `/etc/profile` under `bash
    # -lc`, or a remote `tail` complaining, and the child blocks on the write
    # with the follower waiting on a stdout line that can no longer come.
    # Folding it in also puts ssh's own failure text where the operator is
    # already looking, instead of discarding it into a pipe nobody drains.
    proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    def _end() -> None:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()

    closer: threading.Thread | None = None
    if stop is not None:
        closer = threading.Thread(target=lambda: (stop.wait(), _end()), daemon=True)
        closer.start()

    try:
        assert proc.stdout is not None
        for line in iter(proc.stdout.readline, ""):
            yield line.rstrip("\n")
    finally:
        # Release the closer thread whether we got here by exhaustion, by
        # the caller closing the generator, or by an exception -- it is
        # parked on an event that may never be set otherwise.
        if stop is not None:
            stop.set()
        _end()
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.stderr is not None:
            proc.stderr.close()
        if closer is not None:
            closer.join(timeout=6)
