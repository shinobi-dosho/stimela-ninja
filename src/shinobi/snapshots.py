"""Tier 1: point-in-time snapshots of paths a step rewrites in place, so a
mutation chain can be rolled back to the state each step's position in the
DAG actually calls for.

Read `shinobi.cache` first -- this is built on top of it and changes none
of it. The skip cache already models in-place mutation correctly *as a
key*: a wired path is identified by the cache key of the step that
produced it, so a consumer's key names which state of a
repeatedly-rewritten MS it consumed. What it cannot do is put that state
back on disk, and it says so (`cache.py`: "if a consumer of a mid-chain
path does re-run on its own account, it reads whatever is on disk now").
That gap is two wrong-science bugs, not two slow runs:

- **Re-run with changed params.** Chain `split -> flag -> cal`, all three
  rewriting one MS. Change `flag`'s params and re-run: `flag` misses and
  re-executes -- against an MS that holds *post-`cal`* state, because
  that is what is on disk. Its output is garbage that looks finished.
- **Resume after a mid-mutation failure.** `cal` is killed halfway
  through rewriting the MS. A mutated path is content-blind to the cache
  by construction (it is dropped from the key, or the step would never
  look unchanged), so nothing can see the corruption, and the re-run of
  `cal` executes against its own half-written output.

The fix is to give each state of a mutated path a *name*, snapshot it
under that name, and restore it before a step that needs it re-runs.

**States are named `(producing step's cache key, producing output field,
optional list element index)`**
-- see `cache.ProvenanceKey` for why the field is needed (a step with two
mutated outputs produces two states in one run and both resolve to its one
cache key). Scalar provenance preserves its historical hashed key
material; indexed provenance also hashes its element address. A boundary path with no in-recipe producer gets a generation-0
name derived from its content fingerprint at first mutation.

**The journal** (`snapshots/chains.json`) is a new naming authority, and
the design admits it rather than pretending otherwise: generation 0 cannot
be recomputed at restore time, because by then only the post-chain state is
on disk. Per tracked path it holds the chain of generations, the current
head, the head's *status*, an in-flight marker, and the state each
consumer last consumed.

**A head is trusted or untrusted.** `UNTRUSTED` means a step was killed
mid-mutation, so the disk holds a partial write of a state we *can* name
(or the user ran `cache invalidate`). Forcing a restore is right there, and
is the whole mid-mutation recovery story. A write we cannot name is a
different problem and gets a different mechanism:

**Unnamed writes are recorded positionally, as a taint.** Some writer the
journal cannot name will legitimately advance the disk: an uncached
mutating step (caching is per-scope, so a chain can be partly cached), a
step whose mutated field Tier 1 had to exclude, or an out-of-band
replacement of the tree. The disk then holds *good* state under no name,
and every generation recorded before that write is missing it. Rolling
back to one of those would revert real work -- worse than the shipped
behaviour this is supposed to improve on.

So the chain records `tainted_through`: the newest generation known to
predate an unnamed write. A restore whose target is at or behind that
point refuses and runs against live disk, exactly as shipped. Generations
*after* it are unaffected, because they were snapshotted from a disk that
already contained the write.

This is deliberately a position and not a chain-wide flag, for two
reasons. A flag is all-or-nothing, so it throws away protection for states
that are perfectly restorable. And a flag has to be cleared by something:
the obvious candidate is the next successful mutator, but the unnamed
writer usually *cache-hits* on the following run and never re-raises it --
so the flag would be gone exactly when the restore that needs it comes
around. A position is cumulative and never needs clearing.

**The explicit result record is the success oracle.** Nothing here infers
"the step finished" from journal state. For local dispatch that record is a
manifest entry stamped with this run id. For a detached worker it is the
immutable final attempt record named by the marker; the mutable manifest is
only a reusable index. An entry from an earlier run is never enough: a step
that re-ran (because some other declared output was deleted) and was then
killed mid-mutation must not find its own stale entry and conclude it had
succeeded -- a durable false cache hit over corrupt content, which is the
exact bug class this module exists to kill.

**Never worse than shipped.** Any field this module cannot name or vouch
for -- a keyless producer, a scattered or many-valued mutated field, a
space preflight refusal, a missing snapshot, a tainted generation -- degrades
to precisely the shipped behaviour (proceed against live disk) plus a
warning. It never degrades to a restore it cannot justify.

Detached workers enter the same guard through ``_dispatch``.  Their immutable
final attempt record, rather than the mutable cache manifest, is the success
oracle recorded in the in-flight marker; it is published at S3 before the
cache index and before trash/marker cleanup.  The capacity store
(cross-workspace reuse, column stripping, cold tiers) remains Tier 2 and is
not approved for implementation.
"""

from __future__ import annotations

from contextlib import contextmanager

import fcntl
import hashlib
import json
import logging
import os
import shutil
import threading
import time
import uuid
from dataclasses import dataclass, field as dataclass_field
from enum import Enum
from pathlib import Path
from typing import Any, Callable

from shinobi._strict_profiles import FITS_BYTE_PROFILE, commit_protocols, strict_profile, strict_profiles
from shinobi.cache import ProvenanceKey, _hash_path
from shinobi.clonefs import CloneTier, can_afford, clone_tree, probe, tree_size
from shinobi.exceptions import DatasetLifecycleUnavailableError
from shinobi.storage import JsonFileStore, SharedFileLock
from shinobi.steps.schema import InputRef, Scope, StepRef, mutated_path_fields

logger = logging.getLogger("shinobi.snapshots")


TRASH_SUFFIX = ".shinobi-trash."


class HeadStatus(str, Enum):
    """What the journal is willing to claim about the disk at a path."""

    # The head names the state on disk, and vouches for it.
    TRUSTED = "trusted"
    # The disk holds something we did not put there and cannot vouch for --
    # a partial write from an interrupted step, or a state the user
    # explicitly invalidated. Either way: force a restore before re-running.
    UNTRUSTED = "untrusted"


class _Faults:
    """Fault-injection points between the post-success stages.

    The post-success sequence is a five-stage commit and every gap in it is
    a crash window with its own correct recovery. Tests need to stop the
    sequence at each gap exactly, and doing that by patching internals
    would pin the implementation rather than the behaviour -- so the gaps
    are named and callable, and empty in production.
    """

    def __init__(self) -> None:
        self.hooks: dict[str, Callable[[], None]] = {}

    def __call__(self, stage: str) -> None:
        hook = self.hooks.get(stage)
        if hook is not None:
            hook()


faults = _Faults()


def _sanitize(name: str) -> str:
    """A field name reduced to something safe as a directory name."""
    return "".join(char if char.isalnum() or char in "-_" else "_" for char in name)


def state_name(cache_key: str, producer_field: str, element_index: int | None = None) -> str:
    """The directory name for a produced state.

    The full 64-hex key, never truncated: these names are the only thing
    standing between a restore and the wrong data, and a birthday collision
    on a shortened key would be both silent and catastrophic.
    """
    if producer_field.startswith("__derived."):
        return f"{cache_key}__derived.{producer_field.removeprefix('__derived.')}"
    if element_index is not None:
        if isinstance(element_index, bool) or not isinstance(element_index, int) or element_index < 0:
            raise ValueError("state element index must be a non-negative integer")
        return f"{cache_key}__list.{hashlib.sha256(producer_field.encode()).hexdigest()}.{element_index}"
    return f"{cache_key}__{_sanitize(producer_field)}"


def gen0_name(path: Path, fingerprint: Any) -> str:
    """The name of a boundary path's pre-chain state.

    Hashed, because the fingerprint of an MS is thousands of entries and
    unusable as a filename. The path string is hashed in alongside the
    content for the same reason `compute_cache_key` keeps it: `cp -a` and
    `tar -x` preserve mtimes, so two copies of one MS fingerprint
    identically, and two chains must not share a generation 0 by accident.
    """
    blob = json.dumps([str(path), fingerprint], sort_keys=True, default=str)
    return f"gen0__{hashlib.sha256(blob.encode()).hexdigest()[:32]}"


def remove_snapshot_path(path, *, ignore_errors=False):
    """Remove a file, symlink or tree without following its top-level link."""
    try:
        if Path(path).is_symlink() or not Path(path).is_dir():
            Path(path).unlink(missing_ok=True)
        else:
            shutil.rmtree(path)
    except OSError:
        if not ignore_errors:
            raise


def _replace_tree_from_snapshot(path: Path, source: Path, run_id: str, *, force_copy: bool = False) -> None:
    """Atomically replace ``path`` from ``source``, restoring it on error."""

    failed = path.with_name(path.name + TRASH_SUFFIX + run_id + "-failed")
    if failed.exists():
        remove_snapshot_path(failed)
    present = path.exists()
    if present:
        os.rename(path, failed)
    tier = CloneTier.COPY if force_copy else probe(path.parent)
    try:
        clone_tree(source, path, tier=tier)
    except BaseException:
        if path.exists():
            remove_snapshot_path(path, ignore_errors=True)
        if present:
            os.rename(failed, path)
        raise
    if present:
        remove_snapshot_path(failed, ignore_errors=True)


@dataclass
class Generation:
    """One named state of a tracked path."""

    name: str
    size: int = 0
    snapshot_present: bool = True
    # A strict MSv2 guard's structural signature of this state (see
    # `dataset_lifecycle.structural_signature`). Cheap structure only -- it
    # can refuse an incompatible tree, never vouch for visibility values.
    structural_signature: str | None = None
    # A strict guard's member-file fingerprint of this state (relative path,
    # size and mtime of every table file). The signature cannot see an
    # in-place cell write; this can, because casacore rewrites the file.
    content_fingerprint: str | None = None
    # The state this one was produced from, recorded by a strict guard so
    # reuse can ask whether the live head *descends* from a state (see
    # `strict_reuse_issue`). The generation list is commit order, not lineage.
    parent: str | None = None
    identity_profile: str | None = None
    fits_commit: dict[str, Any] | None = None

    def __post_init__(self):
        for name, protocol in commit_protocols():
            reference = getattr(self, protocol.field)
            if reference is not None:
                try:
                    reference = protocol.model.model_validate(reference).model_dump(mode="json")
                except ValueError as exc:
                    raise DatasetLifecycleUnavailableError(f"{strict_profiles()[name].format_name} generation commit reference is malformed") from exc
                setattr(self, protocol.field, reference)

    def as_json(self) -> dict[str, Any]:
        data: dict[str, Any] = {"name": self.name, "size": self.size, "snapshot_present": self.snapshot_present}
        # Written only when present, so a non-strict journal is unchanged.
        if self.structural_signature is not None:
            data["structural_signature"] = self.structural_signature
        if self.content_fingerprint is not None:
            data["content_fingerprint"] = self.content_fingerprint
        if self.parent is not None:
            data["parent"] = self.parent
        if self.identity_profile is not None:
            data["identity_profile"] = self.identity_profile
        for _, protocol in commit_protocols():
            reference = getattr(self, protocol.field)
            if reference is not None:
                data[protocol.field] = reference
        return data


@dataclass
class Marker:
    """The in-flight record: a step is mutating this path right now.

    Written before the mutation starts and cleared last, so a crash
    anywhere in the step or in the post-success sequence leaves it set and
    reconciliation gets to decide conservatively. `cache_key` is `None` for
    an uncached mutator, which has no name for what it is producing but
    must still be noticed if it dies. ``success_record`` names the immutable
    worker attempt record that is authoritative for detached execution.  A
    local run leaves it unset and continues to use its cache-manifest entry
    as the success oracle.
    """

    step_path: str
    field: str
    cache_key: str | None
    run_id: str
    started_at: float
    success_record: str | None = None
    success_step_path: str | None = None
    path_was_absent: bool = False
    # Which record type `success_record` names. ``None`` keeps the original
    # meaning, a detached worker's `AttemptRecord`; ``"dataset-lifecycle"``
    # names a strict MSv2 attempt whose committed mutation entry is the
    # oracle (see `dataset_lifecycle.mutation_committed`).
    success_kind: str | None = None
    worker_identity: dict[str, str] | None = None
    # Strict lifecycles must recover without reconstructing the original
    # SnapshotGuard (notably in a detached finalizer). This is the exact
    # named state a failed/interrupted mutation must put back.
    strict_rollback_state: str | None = None
    strict_predecessor_state: str | None = None
    strict_group: list[dict[str, Any]] | None = None
    strict_rollback_source: str | None = None
    strict_rollback_signature: str | None = None
    strict_rollback_fingerprint: str | None = None
    identity_profile: str | None = None

    def as_json(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "step_path": self.step_path,
            "field": self.field,
            "cache_key": self.cache_key,
            "run_id": self.run_id,
            "started_at": self.started_at,
            "success_record": self.success_record,
            "success_step_path": self.success_step_path,
            "path_was_absent": self.path_was_absent,
        }
        if self.worker_identity is not None:
            data["worker_identity"] = self.worker_identity
        if self.identity_profile is not None:
            data["identity_profile"] = self.identity_profile
        if self.success_kind is not None:
            data["success_kind"] = self.success_kind
        if self.strict_rollback_state is not None:
            data["strict_rollback_state"] = self.strict_rollback_state
        if self.strict_predecessor_state is not None:
            data["strict_predecessor_state"] = self.strict_predecessor_state
        if self.strict_group is not None:
            data["strict_group"] = self.strict_group
        if self.strict_rollback_source is not None:
            data.update(
                strict_rollback_source=self.strict_rollback_source,
                strict_rollback_signature=self.strict_rollback_signature,
                strict_rollback_fingerprint=self.strict_rollback_fingerprint,
            )
        return data


@dataclass
class Chain:
    """Everything the journal knows about one tracked path."""

    dev: int
    ino: int
    ctime_ns: int
    path: str
    generations: list[Generation] = dataclass_field(default_factory=list)
    head: str | None = None
    status: HeadStatus = HeadStatus.TRUSTED
    marker: Marker | None = None
    consumed: dict[str, str] = dataclass_field(default_factory=dict)
    # The newest generation known to predate a write this journal could not
    # name (see the module docstring). Anything at or behind it is missing
    # that write; anything after it was snapshotted from a disk that already
    # contained it. `None` means no such write is known.
    tainted_through: str | None = None

    def as_json(self) -> dict[str, Any]:
        return {
            "dev": self.dev,
            "ino": self.ino,
            "ctime_ns": self.ctime_ns,
            "path": self.path,
            "generations": [g.as_json() for g in self.generations],
            "head": self.head,
            "status": self.status.value,
            "marker": self.marker.as_json() if self.marker else None,
            "consumed": dict(self.consumed),
            "tainted_through": self.tainted_through,
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "Chain":
        marker = data.get("marker")
        result = cls(
            dev=data["dev"],
            ino=data["ino"],
            ctime_ns=data.get("ctime_ns", 0),
            path=data.get("path", ""),
            generations=[Generation(**g) for g in data.get("generations", [])],
            head=data.get("head"),
            status=HeadStatus(data.get("status", HeadStatus.TRUSTED.value)),
            marker=Marker(**marker) if marker else None,
            consumed=dict(data.get("consumed", {})),
            tainted_through=data.get("tainted_through"),
        )

        for name, protocol in commit_protocols():
            for generation in result.generations:
                reference = getattr(generation, protocol.field)
                if reference is None:
                    continue
                own = protocol.model.model_validate(reference).participant
                if (
                    generation.identity_profile != name
                    or str(own.root) != result.path
                    or own.successor != generation.name
                    or own.signature != generation.structural_signature
                    or own.fingerprint != generation.content_fingerprint
                ):
                    raise DatasetLifecycleUnavailableError(f"{strict_profiles()[name].format_name} generation reference contradicts its journal binding")
        return result

    def generation(self, name: str) -> Generation | None:
        return next((g for g in self.generations if g.name == name), None)

    def taint_blocks(self, required: str) -> bool:
        """Whether restoring to `required` would discard an unnamed write.

        True when `required` is at or behind the taint. An unknown name on
        either side answers True as well: the comparison is positional, so
        if it cannot be made the honest answer is "cannot vouch for this",
        and refusing costs a re-run against live disk while allowing costs
        somebody's data.
        """
        if self.tainted_through is None:
            return False
        order = {generation.name: index for index, generation in enumerate(self.generations)}
        taint, target = order.get(self.tainted_through), order.get(required)
        if taint is None or target is None:
            return True
        return target <= taint


def chain_id(path: Path) -> str:
    """The journal's key for a tracked path: its canonical path string.

    Keying by inode instead is tempting -- it is what distinguishes two
    workspaces reaching one physical MS through a symlink or a bind mount
    -- but it cannot work here, because the central operation *replaces the
    inode*. A restore renames the live tree aside and clones a snapshot
    into its place, which is a freshly created directory with a new inode
    number. Keyed by inode, every restore would orphan the chain it was
    restoring and start an empty one, so the step after a rollback would
    find no generations, no head and no snapshots -- protection silently
    switching itself off precisely when it had just been used.

    The aliasing hazard the inode was meant to catch is handled where it
    actually belongs, by `aliased_chain`: two chains resolving to one live
    inode are refused, rather than each being left believing it owns the
    head.
    """
    return str(Path(os.path.abspath(os.path.normpath(path))))


def aliased_chain(chains: dict[str, "Chain"], cid: str, dev: int, ino: int) -> str | None:
    """Another chain naming the same live inode as `cid`, if there is one.

    Two workspaces reaching one physical MS through a symlink, a bind mount
    or a hardlinked tree canonicalize to different strings, and each chain
    would believe it owned the head -- so a restore in one would silently
    revert the other. Detected here and refused rather than papered over.
    """
    for other, chain in chains.items():
        if other == cid:
            continue
        try:
            st = os.stat(chain.path)
        except OSError:
            continue
        if (st.st_dev, st.st_ino) == (dev, ino):
            return other
    return None


class ChainJournal(JsonFileStore):
    """`snapshots/chains.json` -- the per-path chain of named states.

    Shares `CacheManifest`'s cross-process transaction and atomic-publication
    discipline through `storage.JsonFileStore`. This short metadata lock is
    separate from ownership of the scientific path represented by a chain.

    The journal and the snapshot directory are one unit, created and
    destroyed together. A partial clean is worse than either alone: a
    generation-0 name is re-derived from live disk state, so a journal
    surviving without its snapshots would let the *post*-chain state be
    named under the position the pre-chain state used to hold.
    """

    def __init__(self, root: Path):
        super().__init__(root / "chains.json")
        self.root = root
        self._batch = threading.local()

    def snapshot_dir(self, name: str) -> Path:
        return self.root / "states" / name

    @property
    def recovery_lock_path(self) -> Path:
        """Persistent lock inode serializing physical recovery operations."""

        return SharedFileLock(self.root / "recovery").path

    @staticmethod
    def _load(data: dict[str, Any]) -> dict[str, Chain]:
        return {cid: Chain.from_json(value) for cid, value in data.items()}

    def all_chains(self) -> dict[str, Chain]:
        return self._load(self.read())

    def get(self, cid: str) -> Chain | None:
        return self._load(self.read()).get(cid)

    def update_chain(self, cid: str, mutate: Callable[[Chain | None], Chain | None]) -> None:
        """Read-modify-write one chain under the lock.

        Every journal write goes through here so that no caller can read a
        chain, decide something, and write back over a change made in
        between.
        """

        pending = getattr(self._batch, "pending", None)
        if pending is not None:
            pending.append((cid, mutate))
            return
        self.update_chains([(cid, mutate)])

    def update_chains(self, changes) -> None:
        """Apply independent chain updates in one durable metadata transaction."""

        def update_data(data: dict[str, Any]) -> None:
            for cid, mutate in changes:
                current = Chain.from_json(data[cid]) if cid in data else None
                result = mutate(current)
                if result is None:
                    data.pop(cid, None)
                else:
                    data[cid] = result.as_json()

        super().update(update_data)

    @contextmanager
    def batch_updates(self):
        """Batch existing shared chain mutators without weakening atomicity."""
        if getattr(self._batch, "pending", None) is not None:
            raise RuntimeError("nested journal batches are unsupported")
        pending = self._batch.pending = []
        try:
            yield
            self.update_chains(pending)
        finally:
            self._batch.pending = None


_journals: dict[str, ChainJournal] = {}


def get_journal(cache_dir: str) -> ChainJournal:
    """One `ChainJournal` instance per cache directory.

    Independently constructed instances and processes are also serialized by
    the shared-filesystem transaction lock.
    """
    root = Path(cache_dir) / "snapshots"
    key = str(root.resolve())
    if key not in _journals:
        _journals[key] = ChainJournal(root)
    return _journals[key]


def new_run_id() -> str:
    """An identifier for one top-level dispatch.

    Not the pid: pids recycle, and the two things this names -- trash
    directories left by a crash, and "was it *this* run that recorded that
    manifest entry" -- are both cross-run questions where a recycled pid
    silently answers wrong.
    """
    return uuid.uuid4().hex[:16]


# --- eligibility ----------------------------------------------------------


@dataclass(frozen=True)
class Excluded:
    """A mutated field Tier 1 will not handle, and why. Reported once."""

    field: str
    reason: str


def mutation_paths(scope: Scope, prepared: dict[str, Any]) -> dict[str, tuple[Path, ...]]:
    """Concrete paths written through every declared in-place mutation.

    Eligibility may later reject a shape for snapshot naming, but recovery
    and tainting still need the complete path set.  Keeping this extraction
    beside :func:`eligible_fields` prevents worker recovery and local
    dispatch from growing separate interpretations of a mutation field.
    """
    paths: dict[str, tuple[Path, ...]] = {}
    for name in sorted(mutated_path_fields(scope)):
        value = prepared.get(name)
        if value is None:
            continue
        values = value if isinstance(value, (list, tuple)) else (value,)
        concrete = tuple(Path(one) for one in values if one is not None)
        if concrete:
            paths[name] = concrete
    return paths


def _single_key(key: Any) -> ProvenanceKey | None:
    """The one `ProvenanceKey` in `key`, if there is exactly one.

    List wiring gives a list of keys, one per source. A single-element list
    names exactly one state, so it is unwrapped and treated like a scalar --
    the same allowance `eligible_fields` makes for a single-element path
    list, and for the same reason.
    """
    if isinstance(key, ProvenanceKey):
        return key
    if isinstance(key, (list, tuple)) and len(key) == 1 and isinstance(key[0], ProvenanceKey):
        return key[0]
    return None


def singleton_boundary_fields(ref: StepRef) -> frozenset[str]:
    """Fields assembled from exactly one declared recipe input reference."""
    return frozenset(field for field, source in ref.wiring.items() if isinstance(source, list) and len(source) == 1 and isinstance(source[0], InputRef))


def eligible_fields(
    scope: Scope,
    prepared: dict[str, Any],
    input_keys: dict[str, Any] | None,
    wired_fields: set[str] | None,
    is_scatter_slice: bool,
    *,
    boundary_fields: frozenset[str] = frozenset(),
    assembled_boundary_fields: frozenset[str] = frozenset(),
) -> tuple[dict[str, Path], list[Excluded]]:
    """Split `scope`'s mutated path fields into the ones Tier 1 protects and
    the ones it loudly declines to.

    The mutated set comes from `schema.mutated_path_fields`, the very same
    computation `compute_cache_key` uses to decide what to drop from the
    key -- shared rather than reimplemented, because a snapshotter and a
    keyer that disagreed about what "mutated" means would roll back content
    the key still vouched for.

    Explicit top-level recipe inputs are boundary paths, including a whole
    singleton container or a singleton assembled from one recipe input.
    They use the same naming as paths passed directly to a step.

    Exclusions, all of them loud:

    - **Scattered steps with mutated scatter fields.** Per-slice names would
      work for the produced state, but the *consumed* name needs the slice
      index threaded down into `_dispatch`, and scatter-plus-mutation is not
      the shape this is for (a caracal-style pipeline mutates one MS through
      a linear chain and parallelises by nesting recipes).
    - **Mutated fields wired to a *gathered* producer**, for the same reason
      reached from the other side. A scattered step's slices are gathered
      into one `StepResult` carrying one key per output field, and that key
      is handed identically to every slice of a downstream scattered
      consumer (they share a single `sub_input_keys`). It stands for all the
      slices at once, so it names no one state -- `state_name` on it would
      give every target the same name in a flat snapshot namespace, and one
      target's tree would be restored over another's. Such a key carries no
      `producer_field`, which is what says "keyed, but names no state": it
      still identifies the consumed *content* for the skip cache, and only
      Tier 1 declines. Protecting this shape properly is the same deferred
      work as the scattered-mutation case above.
    - **Many-valued mutated fields.** One `(key, field)` name cannot stand
      for N paths. A wrong restore here is catastrophic rather than merely
      wasteful, so the shape is refused rather than misnamed. A *single*-
      element list is not that shape and is protected: `["/x/obs.ms"]` has
      exactly one path, so the name is unambiguous. This is not a corner
      case -- it is how an imager taking `List[MS]` is invoked on one
      measurement set, which is the common caracal shape.
    - **Wired but keyless.** The producer is uncached or uncacheable, so
      there is no name for the state this step is about to consume. Snapshot
      it under the head and a later restore would reinstate the wrong thing.
    """
    protected: dict[str, Path] = {}
    excluded: list[Excluded] = []
    keys = input_keys or {}
    for name, paths in mutation_paths(scope, prepared).items():
        if is_scatter_slice:
            excluded.append(Excluded(name, "the step is scattered, and a scattered mutation has no single consumed state to name"))
            continue
        if len(paths) != 1:
            excluded.append(Excluded(name, f"the field holds {len(paths)} paths, and one (key, field) name cannot stand for several"))
            continue
        value = paths[0]
        wired = name in wired_fields if wired_fields is not None else name in keys
        key = _single_key(keys.get(name))
        if wired and key is None:
            # Count validated values here, since mutation_paths drops None.
            supplied = prepared[name]
            container = isinstance(supplied, (list, tuple))
            if name in boundary_fields or name in assembled_boundary_fields:
                if container and len(supplied) != 1:
                    excluded.append(Excluded(name, "the boundary field is a container with more than one element"))
                    continue
                if name in assembled_boundary_fields and not container:
                    excluded.append(Excluded(name, "the assembled boundary field did not validate as a singleton container"))
                    continue
            else:
                excluded.append(Excluded(name, "wired to a producer with no cache key (uncached or uncacheable), so the state it consumes has no name"))
                continue
        if key is not None and key.producer_field is None:
            excluded.append(Excluded(name, "wired to a scattered producer, whose gathered key stands for every slice at once and so names no one state"))
            continue
        protected[name] = Path(value)
    return protected, excluded


# --- the per-step guard ---------------------------------------------------


@dataclass(frozen=True)
class StateIdentity:
    """What a strict guard records about one named state of a dataset.

    Two identities, neither standing in for the other: the structural
    signature (schema, rows, closure membership -- no values) and the member
    fingerprint (each table file's relative path, size and mtime). The
    fingerprint is metadata, not a content hash: it detects a write through
    the filesystem, which is what an in-place cell update is, but not a
    deliberate mtime reset.
    """

    signature: str
    fingerprint: str


@dataclass(frozen=True)
class StrictMutation:
    """Exact-recovery obligations of one strict MSv2 mutation.

    Tier 1's default contract is *never worse than shipped*: anything it
    cannot name degrades to running against live disk with a warning. A
    strict MSv2 contract promises exact predecessor recovery instead, so
    under this policy every such degradation is a refusal before launch,
    failure rolls the dataset back to its predecessor immediately, and each
    named state carries a `StateIdentity` that a restore or reuse must
    match.

    `identity` observes one dataset root (`dataset_lifecycle` supplies it,
    so this module stays free of casacore). `create_fields` are the guard's
    CREATE targets, whose predecessor is absence by contract.
    """

    identity: Callable[[Path], StateIdentity]
    create_fields: frozenset[str] = frozenset()
    profiles: dict[str, str] = dataclass_field(default_factory=dict)
    predecessors: dict[str, str] = dataclass_field(default_factory=dict)
    predecessor_identities: dict[str, StateIdentity] = dataclass_field(default_factory=dict)


@dataclass
class _FieldPlan:
    """One target: a typed address, diagnostic label, and exact root."""

    field: str
    path: Path
    address: Any = None
    cid: str | None = None
    required: str | None = None  # R: the state name this step's position calls for
    trash: Path | None = None
    restored: bool = False
    skip: bool = False
    path_was_absent: bool = False
    # Strict mode only: whether the restore was forced (the pre-run disk was
    # an untrusted partial write), the observed predecessor identity, the
    # head the run found (what a failed re-run returns to), and what finally
    # happened to the path.
    forced: bool = False
    marked: bool = False
    predecessor: StateIdentity | None = None
    pre_run_head: str | None = None
    rollback_state: str | None = None
    rollback_source: Path | None = None
    rollback_identity: StateIdentity | None = None
    rollback_references: dict[str, dict[str, Any]] = dataclass_field(default_factory=dict)
    outcome: str = "pending"


class SnapshotGuard:
    """Tier 1 for one step: restore before, snapshot after, roll back on
    failure.

    Created by `_dispatch` after a cache miss and before the step body
    runs. A step whose fields are all excluded, or which mutates nothing,
    gets no guard at all.
    """

    def __init__(
        self,
        journal: ChainJournal,
        step_path: str,
        cache_key: str | None,
        run_id: str,
        fields: dict[str, Path],
        input_keys: dict[str, Any] | None,
        wired_fields: set[str] | None,
        force_copy: bool = False,
        tainting: dict[str, tuple[Path, ...]] | None = None,
        success_record: Path | None = None,
        success_step_path: str | None = None,
        strict: StrictMutation | None = None,
        success_kind: str | None = None,
        addresses: dict[str, Any] | None = None,
        worker_identity: dict[str, str] | None = None,
    ):
        if strict is not None and (cache_key is None or tainting):
            # Both are "no name for a write" -- the exact shapes strict
            # recovery exists to refuse. The caller refuses first with a
            # better message; this is the invariant, not the diagnostic.
            raise DatasetLifecycleUnavailableError("strict MSv2 mutation requires a cache key and no unprotected mutated fields")
        self.strict = strict
        self.success_kind = success_kind
        self.worker_identity = worker_identity
        # Set by the lifecycle after postcondition validation, before S1.
        self.successor_identities: dict[str, StateIdentity] = {}
        self.journal = journal
        self.step_path = step_path
        self.cache_key = cache_key
        self.run_id = run_id
        self.input_keys = input_keys or {}
        self.wired_fields = wired_fields
        self.force_copy = force_copy
        self.success_record = success_record
        self.success_step_path = success_step_path
        from shinobi.dataset_access import DatasetAddress

        self.plans = [_FieldPlan(field=name, path=path, address=(addresses or {}).get(name, DatasetAddress(name))) for name, path in fields.items()]
        self.oracle_durable = False
        self.oracle_unknown = False
        # Mutated fields Tier 1 declined to protect. It cannot snapshot them,
        # but it must still record that they *wrote*, or a later restore
        # would roll the path back over work nothing will regenerate.
        self.tainting = dict(tainting or {})

    def _identity(self, plan, path):
        profile = self.strict.profiles.get(plan.field)
        if profile is not None:
            from shinobi.derived import profile_identity

            return profile_identity(path, profile)
        return self.strict.identity(path)

    # -- pre-run ----------------------------------------------------------

    def before_run(self) -> None:
        """Prepare the exact states consumed by this invocation.

        Ordinary Tier 1 retains its historical prepare/restore/marker/Rule A
        ordering and warning fallbacks. Strict preparation resolves every plan,
        verifies exact predecessors and rollback sources, preflights aggregate
        copies and snapshots trusted live heads before moving any tree. One
        journal transaction then freezes every participant's marker. Restores
        and predecessor verification follow under those fences; a preparation
        failure has the same joint rollback obligations as a tool failure.

        A mutation contributes only its declared path value to the cache key,
        so restoration cannot move the already-computed key.
        """
        if self.strict is None:
            for plan in self.plans:
                self._prepare(plan)
            for plan in self.plans:
                if not plan.skip:
                    self._restore(plan)
            for plan in self.plans:
                if not plan.skip:
                    self._mark_in_flight(plan)
            for plan in self.plans:
                if not plan.skip:
                    self._rule_a(plan)
            return
        try:
            for plan in self.plans:
                self._prepare(plan)
            self._freeze_strict_predecessors()
            with self.journal.batch_updates():
                for plan in self.plans:
                    self._mark_in_flight(plan)
            for plan in self.plans:
                plan.marked = True
            faults("P_MARKED")
            for plan in self.plans:
                self._restore(plan)
                faults("P_RESTORE")
            for plan in self.plans:
                self._verify_predecessor(plan)
            faults("P_RESTORED")
            for plan in self.plans:
                self._rule_a(plan)
        except BaseException as exc:
            if any(plan.marked for plan in self.plans):
                self.after_failure()
            else:
                self._abort_before_launch(exc)
            if isinstance(exc, DatasetLifecycleUnavailableError):
                raise
            raise DatasetLifecycleUnavailableError(f"strict MSv2 mutation refused before launch: {type(exc).__name__}: {exc}") from exc

    def _freeze_strict_predecessors(self) -> None:
        """Verify exact rollback sources before publishing fences or moving roots."""
        assert self.strict is not None
        estimates: dict[int, tuple[int, int]] = {}

        def reserve(source, destination, copies=1):
            destination.mkdir(parents=True, exist_ok=True)
            tier = CloneTier.COPY if self.force_copy else probe(destination)
            _, needed, available = can_afford(source, destination, tier=tier)
            device = destination.stat().st_dev
            previous, free = estimates.get(device, (0, available))
            estimates[device] = (previous + needed * copies, min(free, available))

        self.journal.root.mkdir(parents=True, exist_ok=True)
        for plan in self.plans:
            if plan.path_was_absent:
                continue
            chain = self.journal.get(plan.cid)
            if chain is not None and chain.marker is not None:
                self._refuse(plan, "an earlier in-flight mutation must be reconciled before preparation")
            if plan.required is None:
                self._refuse(plan, "no exact predecessor state is named")
            trusted = chain is None or chain.status is HeadStatus.TRUSTED
            live_state = chain.head if chain is not None else plan.required
            plan.rollback_state = live_state if trusted else plan.required
            for name in {plan.required, plan.rollback_state}:
                if name is None:
                    self._refuse(plan, "no rollback state is named")
                if chain is not None and chain.taint_blocks(name):
                    self._refuse(plan, f"state {name} predates an unnamed write")
                source = self.journal.snapshot_dir(name)
                if not source.exists():
                    if not trusted or name != live_state:
                        self._refuse(plan, f"exact snapshot {name} is missing")
                    reserve(plan.path, self.journal.root)
                else:
                    generation = chain.generation(name) if chain is not None else None
                    if generation is None:
                        self._refuse(plan, f"snapshot {name} has no journal identity")
                    identity = self._identity(plan, source)
                    if generation.structural_signature != identity.signature or generation.content_fingerprint != identity.fingerprint:
                        self._refuse(plan, f"snapshot {name} does not match its journal identity")
            reserve(plan.path, self.journal.root)  # successor estimate
            if plan.rollback_state == state_name(self.cache_key, plan.address.field, plan.address.element_index):
                reserve(plan.path, self.journal.root)  # same-key rollback backup
            if chain is not None and (chain.head != plan.required or not trusted):
                reserve(self.journal.snapshot_dir(plan.required), plan.path.parent)
        for needed, available in estimates.values():
            if needed > available:
                raise DatasetLifecycleUnavailableError(f"strict mutation group needs {needed} bytes with only {available} available")
        for plan in self.plans:
            if plan.path_was_absent:
                continue
            chain = self.journal.get(plan.cid)
            trusted = chain is None or chain.status is HeadStatus.TRUSTED
            live_state = chain.head if chain is not None else plan.required
            if trusted:
                identity = self._identity(plan, plan.path)
                if chain is None:
                    st = plan.path.stat()
                    self.journal.update_chain(plan.cid, lambda _, plan=plan, st=st: Chain(dev=st.st_dev, ino=st.st_ino, ctime_ns=st.st_ctime_ns, path=str(plan.path)))
                original = plan.predecessor
                plan.predecessor = identity
                self._take(plan, live_state, "A")
                plan.predecessor = original

                def adopt(chain, live_state=live_state):
                    if chain is not None and chain.head is None:
                        chain.head = live_state
                    return chain

                self.journal.update_chain(plan.cid, adopt)
        for plan in self.plans:
            if plan.path_was_absent:
                continue
            frozen_chain = self.journal.get(plan.cid)
            frozen_generation = frozen_chain.generation(plan.rollback_state) if frozen_chain else None
            if frozen_generation is not None:
                plan.rollback_references = {
                    protocol.field: reference for _, protocol in commit_protocols() if (reference := getattr(frozen_generation, protocol.field)) is not None
                }
            plan.rollback_source = self.journal.snapshot_dir(plan.rollback_state)
            plan.rollback_identity = self._identity(plan, plan.rollback_source)
            if plan.rollback_state == state_name(self.cache_key, plan.address.field, plan.address.element_index):
                backup = _rollback_backup(self.journal, self.run_id, plan.path)
                backup.parent.mkdir(parents=True, exist_ok=True)
                tier = CloneTier.COPY if self.force_copy else probe(backup.parent)
                original = plan.rollback_source
                plan.rollback_source = backup
                clone_tree(original, backup, tier=tier)
                if self._identity(plan, backup) != plan.rollback_identity:
                    self._refuse(plan, "same-key rollback backup does not preserve the frozen identity")
        profiles = [strict_profile(self.strict.profiles.get(plan.field)) for plan in self.plans]
        self.group = (
            [self._group_participant(plan) for plan in self.plans] if len(self.plans) > 1 or any(profile is not None and profile.always_grouped for profile in profiles) else None
        )

    def _group_participant(self, plan: _FieldPlan) -> dict[str, Any]:
        profile_name = self.strict.profiles.get(plan.field)
        profile = strict_profile(profile_name)
        item = {
            "path": str(plan.path),
            "field": plan.address.field,
            "element_index": plan.address.element_index,
            "label": plan.field,
            "rollback": plan.rollback_state,
            "predecessor": plan.required,
            "rollback_source": str(plan.rollback_source) if plan.rollback_source is not None else None,
            "rollback_signature": plan.rollback_identity.signature if plan.rollback_identity is not None else None,
            "rollback_fingerprint": plan.rollback_identity.fingerprint if plan.rollback_identity is not None else None,
        }
        if profile is not None and profile.commit is not None:
            item[profile.commit.rollback_field] = plan.rollback_references.get(profile.commit.field)
        item.update(absent=plan.path_was_absent, successor=state_name(self.cache_key, plan.address.field, plan.address.element_index))
        if plan.field in self.strict.profiles:
            item["identity_profile"] = profile_name
            if profile is not None and profile.address_key == "dataset_address":
                item[profile.address_key] = {"field": plan.address.field, "element_index": plan.address.element_index}
            else:
                item["derived_address"] = plan.address.model_dump(mode="json")
        return item

    def _refuse(self, plan: _FieldPlan, reason: str) -> None:
        """A strict guard's replacement for "warn and run against live disk"."""
        profile = strict_profile(self.strict.profiles.get(plan.field)) if self.strict else None
        format_name = profile.format_name if profile is not None else strict_profiles()[None].format_name
        raise DatasetLifecycleUnavailableError(f"strict {format_name} mutation of '{plan.field}' at {plan.path} refused before launch: {reason}")

    def _verify_predecessor(self, plan: _FieldPlan) -> None:
        """Strict: the disk must structurally be the state this step consumes."""
        assert self.strict is not None
        if plan.path_was_absent:
            return
        if plan.required is None:
            self._refuse(plan, "the journal names no predecessor state for this dataset (an uncached writer detached its chain)")
        identity = self._identity(plan, plan.path)
        expected = self.strict.predecessor_identities.get(plan.field)
        if expected is not None and expected != identity:
            self._refuse(plan, "restored auxiliary predecessor differs from the frozen cache identity")
        chain = self.journal.get(plan.cid) if plan.cid is not None else None
        generation = chain.generation(plan.required) if chain is not None and plan.required is not None else None
        if generation is not None and generation.structural_signature is not None and generation.structural_signature != identity.signature:
            self._refuse(
                plan,
                f"its live structure ({identity.signature[:12]}) differs from the structure recorded for predecessor state {plan.required} "
                f"({generation.structural_signature[:12]}); the dataset changed outside this journal or its snapshot is not that state",
            )
        if generation is not None and generation.content_fingerprint is not None and generation.content_fingerprint != identity.fingerprint:
            self._refuse(
                plan,
                f"its table files differ from those recorded for predecessor state {plan.required}; the dataset changed outside this journal or its snapshot is not that state",
            )
        plan.predecessor = identity

    def _abort_before_launch(self, exc: BaseException) -> None:
        """Undo a strict `before_run` that refused: nothing has executed."""
        for plan in self.plans:
            if plan.trash is not None:
                try:
                    if plan.path.exists():
                        remove_snapshot_path(plan.path)
                    os.rename(plan.trash, plan.path)
                    plan.trash = None
                    self._refresh_identity(plan)
                except OSError as undo_exc:
                    exc.add_note(f"could not swap {plan.path} back from {plan.trash}: {undo_exc}; the pre-run tree is still there")
                    logger.exception("step %s: could not undo a refused restore of %s", self.step_path, plan.path)
            if plan.marked and plan.cid is not None:

                def unmark(chain: Chain | None) -> Chain | None:
                    if chain is None:
                        return None
                    # An absent CREATE target's placeholder chain names nothing.
                    if not chain.generations and chain.head is None:
                        return None
                    chain.marker = None
                    return chain

                self.journal.update_chain(plan.cid, unmark)
                plan.marked = False
            _discard_rollback_backup(self.journal, self.run_id, plan.path, plan.rollback_source)
            plan.rollback_source = None
            plan.outcome = "refused"

    def _prepare(self, plan: _FieldPlan) -> None:
        """Resolve the chain and compute R, the state name this step needs."""
        plan.cid = chain_id(plan.path)
        if self.strict is not None and plan.field in self.strict.predecessor_identities and self.journal.get(plan.cid) is None:
            if self._identity(plan, plan.path) != self.strict.predecessor_identities[plan.field]:
                self._refuse(plan, "auxiliary predecessor changed after cache identity was frozen")
        try:
            st = plan.path.stat()
        except OSError:
            # Acquire-and-mutate: the path does not exist yet, so there is
            # nothing to stat, nothing to restore and no generation 0. The
            # chain starts at Rule B when the step succeeds.  A placeholder
            # marker still has to be written before execution: if the creator
            # dies halfway through, recovery must restore the pre-run absence
            # rather than accepting the partial tree as a new generation 0.
            existing = self.journal.get(plan.cid)
            if existing is None:
                plan.path_was_absent = True
            elif self.strict is not None and plan.field in self.strict.create_fields:
                # A strict CREATE's predecessor is absence by contract, so a
                # chain left by an earlier instance of this path (created,
                # then deleted by the user) names states of a dataset that
                # no longer exists. Its snapshots stay on disk for eviction;
                # only the journal's claim to the path is dropped.
                if existing.marker is not None:
                    self._refuse(plan, "an earlier attempt's in-flight marker on this path has not been reconciled")
                logger.info("step %s: %s is absent; starting a fresh chain for the new dataset", self.step_path, plan.path)
                self.journal.update_chain(plan.cid, lambda _chain: None)
                plan.path_was_absent = True
            elif self.strict is not None:
                self._refuse(plan, "the dataset is absent but the journal records states for it, so its exact predecessor is gone")
            else:
                # Preserve the established missing-path behaviour for an
                # existing chain.  That is a missing durable product, not an
                # acquire-and-mutate first generation.
                plan.skip = True
            return
        if self.strict is not None and plan.field in self.strict.create_fields:
            self._refuse(plan, "a CREATE target already exists; replacement is not an exact-create lifecycle")
        chains = self.journal.all_chains()
        chain = chains.get(plan.cid)
        if chain is not None and chain.marker is not None and chain.marker.strict_group is not None:
            raise DatasetLifecycleUnavailableError(f"{plan.path} belongs to an unresolved strict mutation group; reconcile every exact participant first")

        alias = aliased_chain(chains, plan.cid, st.st_dev, st.st_ino)
        if alias is not None and self.strict is not None:
            self._refuse(plan, f"it is the same tree as journal chain {alias}, and two histories for one dataset cannot both be exact")
        if alias is not None:
            logger.warning(
                "step %s: %s and %s are the same tree reached by two paths; snapshot protection is refused for '%s' because two chains over one inode would each roll the other back",
                self.step_path,
                plan.path,
                alias,
                plan.field,
            )
            plan.skip = True
            return

        moved = chain is not None and bool(chain.ctime_ns) and chain.ctime_ns != st.st_ctime_ns
        if moved and self.strict is not None:
            assert chain is not None
            if chain.marker is None and chain.status is HeadStatus.TRUSTED:
                self._refuse(
                    plan,
                    "its root metadata changed since the journal last recorded it, so a write outside this pipeline may postdate every recorded state; "
                    "inspect it, then 'stimela-ninja cache invalidate' the chain to start from the current contents",
                )
            # An interrupted or reconciled chain is already known not to hold
            # its head, and the forced restore below replaces the tree
            # exactly; the moved root is that interruption, not a new write.
            moved = False
        if self.strict is not None and chain is not None and chain.marker is None and chain.status is HeadStatus.TRUSTED and chain.head is not None:
            # The root's ctime does not move when casacore rewrites a table
            # file in place, so a trusted head is also checked member by
            # member. A mismatch is a write this journal never saw.
            head = chain.generation(chain.head)
            if head is not None and head.content_fingerprint is not None and head.content_fingerprint != self._identity(plan, plan.path).fingerprint:
                self._refuse(
                    plan,
                    f"its table files changed since the journal recorded head state {chain.head}, so a write outside this pipeline "
                    "postdates every recorded state; inspect it, then 'stimela-ninja cache invalidate' the chain to start from the current contents",
                )
        if chain is not None:
            plan.pre_run_head = chain.head
        if moved:
            assert chain is not None
            # The tree's root metadata moved since our last recorded step:
            # entries added, removed or renamed by something that is not in
            # this journal. That is how an inode reuse looks, and how an
            # out-of-band replacement looks -- and, in practice, how a step
            # that writes a new column into an MS without declaring it looks.
            # Whatever it was, every generation up to here predates it.
            logger.warning(
                "step %s: %s was modified outside this pipeline (tree identity changed); states up to %s can no longer be restored, because they predate that write",
                self.step_path,
                plan.path,
                (chain.head or "the start of the chain"),
            )
            self._taint(plan.cid, chain.head)
            chain = self.journal.get(plan.cid)

        plan.required = self._required_state(plan, chain, st)

    def _required_state(self, plan: _FieldPlan, chain: Chain | None, st: os.stat_result) -> str | None:
        """R: the name of the state this step's DAG position calls for."""
        if self.strict is not None and plan.field in self.strict.predecessors:
            return self.strict.predecessors[plan.field]
        raw_key = self.input_keys.get(plan.address.field)
        if plan.address.element_index is not None:
            key = raw_key[plan.address.element_index] if isinstance(raw_key, list) else None
        else:
            key = _single_key(raw_key)
        if key is not None and key.producer_field is not None:
            return state_name(str(key), key.producer_field, key.element_index)
        if chain is not None:
            # A boundary path. What this step consumed last time it
            # succeeded is the honest answer; failing that the head, which is
            # the mid-first-mutation recovery case -- the *live* fingerprint
            # would name the corruption itself.
            consumed = chain.consumed.get(f"{self.step_path}::{plan.address.field}")
            if consumed is not None:
                return consumed
            return chain.head
        return gen0_name(plan.path, _hash_path(plan.path))

    def _restore(self, plan: _FieldPlan) -> None:
        """Put the state named by R back on disk, if it is not there already."""
        assert plan.cid is not None
        chain = self.journal.get(plan.cid)
        if chain is None:
            return  # first mutation ever: nothing to roll back to
        if plan.required is None:
            return

        forced = (chain.marker is not None and chain.marker.run_id != self.run_id) or chain.status is HeadStatus.UNTRUSTED
        if not forced and chain.head == plan.required:
            return  # the disk already holds what this step needs
        plan.forced = forced

        if self.strict is not None:
            if chain.taint_blocks(plan.required):
                self._refuse(plan, f"predecessor state {plan.required} predates a write this journal could not name, so restoring it would discard real work")
            if not self.journal.snapshot_dir(plan.required).exists():
                self._refuse(plan, f"predecessor state {plan.required} has no snapshot to restore")
            self._quarantine_and_swap(plan)
            if not plan.restored:
                self._refuse(plan, f"predecessor state {plan.required} could not be restored")
            return

        if chain.taint_blocks(plan.required):
            if forced:
                # The disk is a partial write, so there is no "leave it
                # alone" option that is safe -- proceeding would re-run the
                # step against corruption, which is the failure this module
                # exists to prevent. Roll back and say plainly what it costs.
                logger.warning(
                    "step %s: restoring '%s' at %s to %s to recover from an interrupted run, but that state predates a write this journal could not name (an uncached or undeclared mutator). Anything that write produced is being discarded and will not be regenerated unless its step re-runs.",
                    self.step_path,
                    plan.field,
                    plan.path,
                    plan.required,
                )
            else:
                logger.warning(
                    "step %s: not restoring '%s' at %s to %s -- that state predates a write this journal could not name (an uncached or undeclared mutator), so rolling back to it would silently discard work nothing will regenerate. Running against live disk instead, exactly as an uncached run would.",
                    self.step_path,
                    plan.field,
                    plan.path,
                    plan.required,
                )
                return

        # Whether a state can be restored is a fact about the snapshot
        # directory, not about what the journal remembers recording. The two
        # come apart whenever something removed a snapshot behind the
        # journal's back -- eviction, a partial `stimela-ninja clean`, a user with
        # rm -rf -- and trusting the journal there turns a recoverable
        # "warn and proceed" into a crash mid-restore.
        if not self.journal.snapshot_dir(plan.required).exists():
            generation = chain.generation(plan.required)
            logger.warning(
                "step %s: '%s' needs state %s at %s but %s -- running against whatever is on disk, exactly as an uncached run would. %s",
                self.step_path,
                plan.field,
                plan.required,
                plan.path,
                "that snapshot was never taken (a space preflight refused it)" if generation is not None and not generation.snapshot_present else "no snapshot of it exists",
                "The previous run was interrupted, so that content may be a partial write." if forced else "The path holds a later state in its chain.",
            )
            return

        self._quarantine_and_swap(plan)

    def _quarantine_and_swap(self, plan: _FieldPlan) -> None:
        """Move the live tree aside, clone the snapshot in, keep the trash.

        The trash is retained until the *step* finishes, not until the swap
        finishes: a step that fails after a restore must leave the workspace
        exactly as it found it, or a failed re-run would destroy the
        calibrated tip and leave an under-processed MS sitting at a
        finished-looking path.
        """
        assert plan.required is not None
        source = self.journal.snapshot_dir(plan.required)
        tier = CloneTier.COPY if self.force_copy else probe(plan.path.parent)
        affordable, needed, available = can_afford(source, plan.path.parent, tier=tier)
        if not affordable and self.strict is not None:
            self._refuse(plan, f"restoring predecessor state {plan.required} needs {needed} bytes and only {available} are free")
        if not affordable:
            logger.warning(
                "step %s: refusing to restore '%s' at %s -- a full copy needs %d bytes and only %d are free. Running against live disk instead (as an uncached run would); free space or enable a clone-capable filesystem to restore.",
                self.step_path,
                plan.field,
                plan.path,
                needed,
                available,
            )
            return

        trash = plan.path.with_name(plan.path.name + TRASH_SUFFIX + self.run_id)
        os.rename(plan.path, trash)
        try:
            clone_tree(source, plan.path, tier=tier)
        except Exception:
            # Never leave the workspace without its tree because a restore
            # failed halfway.
            if plan.path.exists():
                remove_snapshot_path(plan.path, ignore_errors=True)
            os.rename(trash, plan.path)
            raise
        plan.trash = trash
        plan.restored = True
        # The swap just replaced the tree, so the identity we recorded is
        # stale by construction. Refresh it now, or the *next* step would
        # read our own restore as an out-of-band replacement and detach the
        # chain.
        self._refresh_identity(plan)
        logger.info("step %s: restored '%s' at %s to state %s", self.step_path, plan.field, plan.path, plan.required)

    def _refresh_identity(self, plan: _FieldPlan) -> None:
        """Re-record the tree identity after we ourselves replaced it."""
        if plan.cid is None:
            return
        try:
            st = plan.path.stat()
        except OSError:
            return

        def mutate(chain: Chain | None) -> Chain | None:
            if chain is not None:
                chain.dev, chain.ino, chain.ctime_ns = st.st_dev, st.st_ino, st.st_ctime_ns
            return chain

        self.journal.update_chain(plan.cid, mutate)

    def _mark_in_flight(self, plan: _FieldPlan) -> None:
        """Record that a mutation is starting, before it starts.

        Written for uncached mutators too (with a null key). They cannot
        name what they are about to produce, but a crash still has to be
        visible to whatever runs next.
        """
        assert plan.cid is not None
        marker = Marker(
            step_path=self.step_path,
            field=plan.field,
            cache_key=self.cache_key,
            run_id=self.run_id,
            started_at=time.time(),
            success_record=str(self.success_record) if self.success_record is not None else None,
            success_step_path=self.success_step_path,
            path_was_absent=plan.path_was_absent,
            success_kind=self.success_kind,
            worker_identity=self.worker_identity,
            strict_rollback_state=plan.rollback_state if self.strict is not None else None,
            strict_predecessor_state=plan.required if self.strict is not None else None,
            strict_group=getattr(self, "group", None),
            identity_profile=self.strict.profiles.get(plan.field) if self.strict else None,
            strict_rollback_source=str(plan.rollback_source) if plan.rollback_source is not None else None,
            strict_rollback_signature=plan.rollback_identity.signature if plan.rollback_identity is not None else None,
            strict_rollback_fingerprint=plan.rollback_identity.fingerprint if plan.rollback_identity is not None else None,
        )
        if plan.path_was_absent:

            def mark_absent(chain: Chain | None) -> Chain:
                if chain is None:
                    chain = Chain(dev=0, ino=0, ctime_ns=0, path=str(plan.path))
                chain.marker = marker
                return chain

            self.journal.update_chain(plan.cid, mark_absent)
            return
        try:
            st = plan.path.stat()
        except OSError:
            return

        def mutate(chain: Chain | None) -> Chain:
            if chain is None:
                chain = Chain(dev=st.st_dev, ino=st.st_ino, ctime_ns=st.st_ctime_ns, path=str(plan.path))
            chain.marker = marker
            return chain

        self.journal.update_chain(plan.cid, mutate)

    def _rule_a(self, plan: _FieldPlan) -> None:
        """Rule A -- snapshot the state this step is *consuming*, before it
        overwrites it.

        Skip-if-the-name-already-exists, so on a clone-capable filesystem
        this usually dedups for free against the previous step's Rule B,
        which wrote the same state under the same name.
        """
        if plan.required is None or self.cache_key is None:
            return
        self._take(plan, plan.required, "A")
        if self.strict is not None and plan.cid is not None:
            required = plan.required

            def adopt(chain: Chain | None) -> Chain | None:
                # A first mutation's chain has no head yet. The strict guard
                # has just verified and snapshotted the live tree as
                # `required`, so that state *is* the head -- without it a
                # failed first mutation would leave a retry nothing to name.
                if chain is not None and chain.head is None:
                    chain.head = required
                    chain.status = HeadStatus.TRUSTED
                return chain

            self.journal.update_chain(plan.cid, adopt)

    # -- post-run ---------------------------------------------------------

    def after_success(self, record: Callable[[], None]) -> None:
        """The five-stage commit, in the one order that survives a crash at
        every gap.

        - **S1** Rule B: snapshot the state this step just produced.
        - **S2** journal: append the generation, move the head, mark it
          trusted, record what was consumed.
        - **S3** publish the caller's explicit success oracle (and only then
          any reusable cache index).
        - **S4** delete the trash.
        - **S5** clear the marker.

        Two orderings are the point. S1 precedes S3, or a committed result
        could name a state with no snapshot of its tip. And the marker clears
        *last*, so a crash anywhere in here leaves the path in-flight and
        reconciliation decides conservatively.
        """
        publication_started = False
        try:
            for plan in self.plans:
                if not plan.skip:
                    self._rule_b(plan) if self.strict is None else self._strict_rule_b(plan)
            faults("S1")
            with self.journal.batch_updates():
                for plan in self.plans:
                    if not plan.skip:
                        self._commit_generation(plan)
            self._taint_excluded()
            faults("S2")
            publication_started = True
            record()
            self.oracle_durable = True
            faults("S3")
        except BaseException as exc:
            if self.strict is not None:
                # A publication callback can fail after its durable link (or
                # before it). Only the marker's actual oracle decides.
                if publication_started and not self.oracle_durable:
                    try:
                        from shinobi.cache import get_cache_manifest

                        manifest = get_cache_manifest(str(self.journal.root.parent))
                        markers = [self.journal.get(plan.cid).marker for plan in self.plans]
                        self.oracle_durable = bool(markers) and all(marker is not None and _marker_completed(marker, manifest, strict=True) for marker in markers)
                    except BaseException as oracle_exc:
                        self.oracle_unknown = True
                        exc.add_note(f"could not verify the success oracle: {oracle_exc}")
                if not self.oracle_durable and not self.oracle_unknown:
                    try:
                        self.after_failure()
                    except BaseException as rollback_exc:
                        exc.add_note(f"could not finish strict rollback: {rollback_exc}")
            raise
        for plan in self.plans:
            self._discard_trash(plan)
        faults("S4")
        with self.journal.batch_updates():
            for plan in self.plans:
                if not plan.skip:
                    self._clear_marker(plan)
        for plan in self.plans:
            plan.outcome = "committed"
        faults("S5")

    def _strict_rule_b(self, plan: _FieldPlan) -> None:
        """Rule B under a strict policy: the snapshot must *be* this successor.

        The default Rule B skips a name that already exists, which is right
        when the name alone identifies the content. A strict re-run with an
        unchanged key (after a rollback, a lost manifest entry, or a
        rejected reuse) re-executes the tool, and a nondeterministic tool
        can write different cells under the same key. The old snapshot is
        then not the state now on disk, and a later restore would reinstate
        cells nothing downstream consumed. The structural signature cannot
        detect that -- it deliberately excludes cell values -- so an
        existing snapshot is always replaced, atomically with respect to a
        failure to take the new one. This path only runs when a step
        actually executed, and on a clone-capable filesystem it is cheap.
        """
        assert self.cache_key is not None
        name = state_name(self.cache_key, plan.address.field, plan.address.element_index)
        if self.successor_identities.get(plan.field) is None:
            raise DatasetLifecycleUnavailableError(f"strict MSv2 mutation of '{plan.field}' has no validated successor observation")
        dest = self.journal.snapshot_dir(name)
        stale = None
        if dest.exists():
            stale = dest.with_name(dest.name + ".stale." + self.run_id)
            os.rename(dest, stale)
        try:
            self._take(plan, name, "B")
        except BaseException:
            if stale is not None and not dest.exists():
                os.rename(stale, dest)
            raise
        if stale is not None:
            remove_snapshot_path(stale, ignore_errors=True)

    def _rule_b(self, plan: _FieldPlan) -> None:
        """Rule B -- snapshot the state this step produced.

        Without it a chain's final state exists only at the workspace path,
        and the first restore that touches that path destroys it.
        """
        if self.cache_key is None:
            return
        self._take(plan, state_name(self.cache_key, plan.address.field, plan.address.element_index), "B")

    def _take(self, plan: _FieldPlan, name: str, rule: str) -> None:
        """Snapshot `plan.path` under `name`, unless that name already exists.

        A preflight refusal is recorded as `snapshot_present: false` on the
        generation rather than silently skipped, so a later restore can say
        precisely why it has nothing rather than reporting a generic miss.
        """
        dest = self.journal.snapshot_dir(name)
        identity = plan.predecessor if rule == "A" else None
        if dest.exists():
            if identity is not None:
                self._record_generation(plan, name, size=tree_size(dest), present=True, identity=identity)
            return
        tier = CloneTier.COPY if self.force_copy else probe(self.journal.root)
        affordable, needed, available = can_afford(plan.path, self.journal.root, tier=tier)
        if not affordable and self.strict is not None:
            raise DatasetLifecycleUnavailableError(
                f"strict MSv2 mutation of '{plan.field}' at {plan.path}: rule {rule} snapshot {name} needs {needed} bytes and only {available} are free"
            )
        if not affordable:
            logger.warning(
                "step %s: rule %s could not snapshot '%s' as %s -- needs %d bytes, %d free. The chain is incomplete at this generation; a later rollback to it will refuse rather than restore the wrong thing.",
                self.step_path,
                rule,
                plan.field,
                name,
                needed,
                available,
            )
            self._record_generation(plan, name, size=0, present=False)
            return
        dest.parent.mkdir(parents=True, exist_ok=True)
        staging = dest.with_name(dest.name + ".partial." + self.run_id)
        if staging.exists():
            remove_snapshot_path(staging, ignore_errors=True)
        try:
            clone_tree(plan.path, staging, tier=tier)
            # Rename last, so the name only ever appears over a complete
            # tree: a half-written snapshot under a durable name is
            # indistinguishable from a good one at restore time.
            os.rename(staging, dest)
        except Exception:
            remove_snapshot_path(staging, ignore_errors=True)
            raise
        if rule == "A":
            # Apparent size, recorded once at insert -- eviction must never
            # `du` a snapshot directory to decide what to drop.
            self._record_generation(plan, name, size=tree_size(dest), present=True, identity=identity)

    def _record_generation(self, plan: _FieldPlan, name: str, size: int, present: bool, identity: StateIdentity | None = None) -> None:
        if plan.cid is None:
            return

        def mutate(chain: Chain | None) -> Chain | None:
            if chain is None:
                return None
            for gen in chain.generations:
                if gen.name == name:
                    gen.snapshot_present = gen.snapshot_present or present
                    if identity is not None and gen.structural_signature is None:
                        gen.structural_signature = identity.signature
                    if identity is not None and gen.content_fingerprint is None:
                        gen.content_fingerprint = identity.fingerprint
                    return chain
            chain.generations.append(
                Generation(
                    name=name,
                    size=size,
                    snapshot_present=present,
                    identity_profile=self.strict.profiles.get(plan.field) if self.strict else None,
                    structural_signature=identity.signature if identity is not None else None,
                    content_fingerprint=identity.fingerprint if identity is not None else None,
                )
            )
            return chain

        self.journal.update_chain(plan.cid, mutate)

    def _commit_generation(self, plan: _FieldPlan) -> None:
        """S2 -- the head now names what is on disk, and vouches for it.

        For an uncached mutator (rule 1 of the never-worse rules) there is
        no name to move the head to, so the chain is *detached* instead: it
        keeps its snapshots, gives up restore until a cached step
        re-establishes a head, and never lets a later step trust a stale
        name over work it cannot see.
        """
        assert plan.cid is not None
        try:
            st = plan.path.stat()
        except OSError:
            return
        produced = state_name(self.cache_key, plan.address.field, plan.address.element_index) if self.cache_key else None
        consumed_key = f"{self.step_path}::{plan.address.field}"
        consumed_name = plan.required
        successor = self.successor_identities.get(plan.field)
        profile = strict_profile(self.strict.profiles.get(plan.field)) if self.strict else None
        protocol = profile.commit if profile is not None else None
        reference = protocol.make_reference(self, plan) if protocol is not None else None

        def mutate(chain: Chain | None) -> Chain:
            if chain is None:
                chain = Chain(dev=st.st_dev, ino=st.st_ino, ctime_ns=st.st_ctime_ns, path=str(plan.path))
            chain.dev, chain.ino, chain.ctime_ns = st.st_dev, st.st_ino, st.st_ctime_ns
            if produced is None:
                # An uncached mutator: it just advanced the disk to a state
                # it cannot name, so every generation up to here is missing
                # that work and must not be restored over it.
                if chain.head is not None and (chain.tainted_through is None or not chain.taint_blocks(chain.head)):
                    chain.tainted_through = chain.head
                return chain
            generation = chain.generation(produced)
            parent = consumed_name if self.strict is not None else None
            if generation is None:
                snapshot = self.journal.snapshot_dir(produced)
                chain.generations.append(
                    Generation(
                        name=produced,
                        size=tree_size(snapshot),
                        snapshot_present=snapshot.exists(),
                        structural_signature=successor.signature if successor is not None else None,
                        content_fingerprint=successor.fingerprint if successor is not None else None,
                        parent=parent,
                        identity_profile=self.strict.profiles.get(plan.field) if self.strict else None,
                        **({protocol.field: reference} if protocol is not None else {}),
                    )
                )
            elif self.strict is not None:
                generation.structural_signature = successor.signature if successor is not None else None
                generation.content_fingerprint = successor.fingerprint if successor is not None else None
                generation.parent = parent
                for _, entry in commit_protocols():
                    setattr(generation, entry.field, reference if entry is protocol else None)
            chain.head = produced
            chain.status = HeadStatus.TRUSTED
            if consumed_name is not None:
                chain.consumed[consumed_key] = consumed_name
            return chain

        self.journal.update_chain(plan.cid, mutate)

    def _taint_excluded(self) -> None:
        """Record the writes this step made through fields Tier 1 excluded.

        The taint lands at the chain's *current* head, which is the newest
        state that predates this write. It is written even though nothing
        was snapshotted, and that is the whole point: an excluded field is
        invisible to every other mechanism here, so without this a later
        restore happily rolls back over it. A path with no chain yet is
        skipped -- there is no earlier generation for the write to invalidate.
        """
        for field, paths in self.tainting.items():
            for path in paths:
                cid = chain_id(path)
                chain = self.journal.get(cid)
                if chain is None or chain.head is None:
                    continue
                logger.info(
                    "step %s: '%s' wrote to %s without snapshot protection; states up to %s can no longer be restored, because they predate that write",
                    self.step_path,
                    field,
                    path,
                    chain.head,
                )
                self._taint(cid, chain.head)

    def after_failure(self) -> None:
        """The step failed (non-zero, or an exception). Put back what we moved.

        The workspace keeps its pre-run state, and the marker is left *set*
        on purpose: the next run's restore then forces a rollback from R
        before re-executing, which is the mid-mutation recovery case. No
        reconciliation is needed for this path -- the journal is already
        honest about it.

        A strict guard does not defer that rollback. It returns each dataset
        to its exact predecessor now -- a failed or postcondition-violating
        successor must not sit at the claimed path looking finished -- and
        clears the marker only once the rollback itself succeeded. A rollback
        that fails leaves the marker set and the head untrusted, so the next
        strict run restores before anything else touches the path.
        """
        if self.oracle_durable or self.oracle_unknown:
            return
        if self.strict is not None:
            self._rollback_group()
            return
        for plan in self.plans:
            if plan.path_was_absent:
                if plan.outcome in {"absent-restored", "refused"}:
                    continue
                try:
                    if plan.path.is_symlink() or plan.path.is_file():
                        plan.path.unlink(missing_ok=True)
                    elif plan.path.exists():
                        remove_snapshot_path(plan.path)
                except OSError:
                    plan.outcome = "untrusted"
                    logger.exception("step %s: could not restore the pre-run absence of %s", self.step_path, plan.path)
                else:
                    if plan.cid is not None:
                        self.journal.update_chain(plan.cid, lambda _chain: None)
                    plan.outcome = "absent-restored"
                    logger.info("step %s: removed newly-created '%s' at %s after failure", self.step_path, plan.field, plan.path)
                continue
            if plan.trash is None:
                continue
            try:
                if plan.path.exists():
                    remove_snapshot_path(plan.path, ignore_errors=True)
                os.rename(plan.trash, plan.path)
                logger.info("step %s: rolled '%s' at %s back to its pre-run state after failure", self.step_path, plan.field, plan.path)
            except OSError:
                logger.exception("step %s: could not restore %s from %s -- the pre-run tree is still there", self.step_path, plan.path, plan.trash)
            finally:
                plan.trash = None

    def _rollback_group(self) -> None:
        """Restore all frozen sources; clear no fence until every root verifies."""
        if not any(plan.marked for plan in self.plans):
            return
        failed = False
        for plan in self.plans:
            try:
                if plan.path_was_absent:
                    if plan.path.is_symlink() or plan.path.is_file():
                        plan.path.unlink()
                    elif plan.path.exists():
                        remove_snapshot_path(plan.path)
                    plan.outcome = "absent-restored"
                else:
                    _replace_tree_from_snapshot(plan.path, plan.rollback_source, self.run_id, force_copy=self.force_copy)
                    if self._identity(plan, plan.path) != plan.rollback_identity:
                        raise DatasetLifecycleUnavailableError("rollback did not restore frozen identity")
                    original = self.journal.snapshot_dir(plan.rollback_state)
                    if plan.rollback_source != original:
                        _replace_tree_from_snapshot(original, plan.rollback_source, self.run_id, force_copy=self.force_copy)
                    plan.outcome = "pre-run-restored" if plan.rollback_state != plan.required else "rolled-back"
            except BaseException:
                failed = True
                plan.outcome = "untrusted"
                logger.exception("strict group rollback failed for %s; all participant fences remain", plan.path)
        if failed:
            with self.journal.batch_updates():
                for plan in self.plans:

                    def untrusted(chain):
                        if chain is not None:
                            chain.status = HeadStatus.UNTRUSTED
                        return chain

                    self.journal.update_chain(plan.cid, untrusted)
            return
        changes = []
        for plan in self.plans:
            if plan.path_was_absent:
                changes.append((plan.cid, lambda _: None))
            else:
                st = plan.path.stat()

                def settle(chain, plan=plan, st=st):
                    chain.dev, chain.ino, chain.ctime_ns = st.st_dev, st.st_ino, st.st_ctime_ns
                    chain.head, chain.status, chain.marker = plan.rollback_state, HeadStatus.TRUSTED, None
                    generation = chain.generation(plan.rollback_state)
                    generation.structural_signature = plan.rollback_identity.signature
                    generation.content_fingerprint = plan.rollback_identity.fingerprint
                    for _, protocol in commit_protocols():
                        setattr(generation, protocol.field, plan.rollback_references.get(protocol.field))
                    generation.snapshot_present = True
                    return chain

                changes.append((plan.cid, settle))
        self.journal.update_chains(changes)
        for plan in self.plans:
            self._discard_trash(plan)
            plan.marked = False

    def _replace_from_snapshot(self, plan: _FieldPlan, name: str) -> None:
        """Replace the live tree with snapshot `name`, keeping it on failure."""
        source = self.journal.snapshot_dir(name)
        if not source.exists():
            raise DatasetLifecycleUnavailableError(f"snapshot {name} is missing")
        _replace_tree_from_snapshot(plan.path, source, self.run_id, force_copy=self.force_copy)

    def _discard_trash(self, plan: _FieldPlan) -> None:
        _discard_rollback_backup(self.journal, self.run_id, plan.path, plan.rollback_source)
        plan.rollback_source = None
        if plan.trash is not None:
            remove_snapshot_path(plan.trash, ignore_errors=True)
            plan.trash = None

    def _clear_marker(self, plan: _FieldPlan) -> None:
        if plan.cid is None:
            return

        def mutate(chain: Chain | None) -> Chain | None:
            if chain is not None:
                chain.marker = None
            return chain

        self.journal.update_chain(plan.cid, mutate)

    def _taint(self, cid: str, through: str | None) -> None:
        """Record that a write this journal cannot name landed after `through`.

        The taint only ever moves *forward*: two unnamed writes at different
        points in a chain both have to be honoured, and the later one
        subsumes the earlier.

        `through=None` -- an unnamed write with no generation before it --
        is a no-op, and deliberately so. Every generation this chain goes on
        to record will be snapshotted from a disk that already contains that
        write, so there is nothing for a taint to protect.
        """
        if through is None:
            return

        def mutate(chain: Chain | None) -> Chain | None:
            if chain is None:
                return None
            # `taint_blocks(through)` is true when `through` is at or behind
            # the taint already recorded, i.e. the existing one is stricter.
            if chain.tainted_through is None or not chain.taint_blocks(through):
                chain.tainted_through = through
            return chain

        self.journal.update_chain(cid, mutate)


def required_predecessor(journal, step_path, derived_read):
    """Inspect a regular-file predecessor without changing disk or journal."""
    from shinobi.derived import regular_file_identity

    path, address = derived_read.path, derived_read.address
    identity = regular_file_identity(path)
    chain = journal.get(chain_id(path))
    if chain is None:
        return gen0_name(path, ["file", identity.fingerprint]), identity
    if chain.marker is not None or chain.status is not HeadStatus.TRUSTED or chain.head is None:
        raise DatasetLifecycleUnavailableError(f"auxiliary file {path} has unresolved or untrusted history; inspect and reconcile it first")
    head = chain.generation(chain.head)
    if head is None or head.identity_profile != "regular-file/v1" or head.content_fingerprint != identity.fingerprint:
        raise DatasetLifecycleUnavailableError(f"auxiliary file {path} changed outside this pipeline; inspect it, then 'stimela-ninja cache invalidate' before rerunning")
    selected = chain.consumed.get(f"{step_path}::{address.field}", chain.head)
    generation = chain.generation(selected)
    if generation is None or generation.identity_profile != "regular-file/v1" or chain.taint_blocks(selected):
        raise DatasetLifecycleUnavailableError(f"auxiliary file {path} has no trustworthy predecessor identity")
    source = journal.snapshot_dir(selected)
    _verify_strict_snapshot_identity(journal, chain, selected, source)
    return selected, StateIdentity(generation.structural_signature, generation.content_fingerprint)


def strict_reuse_issue(journal: ChainJournal, path: Path, produced: str, live: StateIdentity) -> str | None:
    """Why a strict writer's skip-cache hit must not be reused, or ``None``.

    The skip cache proves the step's inputs and declared outputs are
    unchanged; it cannot see that an in-place dataset has since moved to a
    state that does not contain this step's work. A same-key re-run of an
    *upstream* mutator does exactly that: the head moves back to a state
    this step's product was derived from, yet every downstream key still
    matches. So a hit is reused only when the journal vouches for the live
    tree (no marker, trusted head, unchanged root identity, matching
    structure and matching member files) and the head is `produced` or
    descends from it through the strict parent links. The member check is
    what catches an ordinary in-place write: it moves neither the root's
    ctime nor the structure.
    """
    cid = chain_id(path)
    chain = journal.get(cid)
    if chain is None:
        return "the journal has no history for this dataset"
    if chain.marker is not None:
        return "an in-flight marker is set"
    if chain.status is not HeadStatus.TRUSTED or chain.head is None:
        return "the journal does not vouch for the live dataset"
    try:
        st = path.stat()
    except OSError:
        return "the dataset is absent"
    if chain.ctime_ns and chain.ctime_ns != st.st_ctime_ns:
        return "the dataset's root identity changed outside the journal"
    head = chain.generation(chain.head)
    if head is None or head.structural_signature is None or head.content_fingerprint is None:
        return "the live head has no recorded structural signature and member fingerprint"
    if head.structural_signature != live.signature:
        return "the live structure differs from the structure recorded for the head state"
    if head.content_fingerprint != live.fingerprint:
        return "the live table files differ from those recorded for the head state (changed outside this journal)"
    seen: set[str] = set()
    current: Generation | None = head
    while current is not None and current.name not in seen:
        if current.name == produced:
            return None
        seen.add(current.name)
        current = chain.generation(current.parent) if current.parent is not None else None
    return f"the live head {chain.head} does not descend from this step's state {produced}"


# --- who else is running --------------------------------------------------


class RunPresence:
    """Which shinobi processes are alive on one cache directory.

    This exists for exactly one decision: whether it is safe to *reconcile*.
    Reconciliation reads an in-flight marker with no matching manifest entry
    as "that run died" and rolls the workspace back to the quarantined tree
    -- which is right for a corpse and catastrophic for a run that is simply
    still going. A second shinobi starting while the first is mid-step would
    otherwise delete the first's work out from under it, mid-write.

    Each run announces itself by taking an exclusive `flock` on its own
    `locks/<run_id>.lock`, held for as long as the process lives. "Am I
    alone" is then answered by trying to lock everyone *else's* file: a file
    that locks is a corpse's, a file that refuses is a live run's. Per-run
    files rather than one shared lock, because a single lock would have to
    be converted between shared and exclusive to re-ask the question, and
    `flock(2)` does not promise conversion is atomic -- the gap would be
    exactly the window this is meant to close.

    **Best-effort, and deliberately so.** `flock` is unreliable on precisely
    the filesystems A1 names: it needs the `flock` mount option on Lustre and
    can otherwise fail *or silently no-op*, and on NFS it depends on the
    protocol version and a healthy lock daemon. It also occupies a different
    kernel lock table from an NFS client's POSIX-emulated `flock` when the NFS
    server accesses the export locally, as the M2 physical probe demonstrated.
    So this never claims safety
    it cannot demonstrate -- anything it cannot establish reads as "not
    alone", and reconciliation is skipped.

    Skipping is the safe direction, which is what makes a best-effort guard
    worth having. Reconciliation is a repair, not a prerequisite: leaving a
    marker set makes the next restore *force* a rollback (branch 1), so
    crash recovery still happens through the normal path. What is deferred
    is only the tidying -- quarantined trees stay on disk, where
    `stimela-ninja cache check` reports them.

    Making concurrent runs actually *work*, rather than merely not corrupt
    each other, needs a path-scoped lock held across the mutating window and
    a probe that verifies locking functions at all on the filesystem in use.
    That is a bigger piece of work and is not this.
    """

    def __init__(self, root: Path, run_id: str):
        self.root = root
        self.run_id = run_id
        self._path = root / "locks" / f"{run_id}.lock"
        self._fd: int | None = None
        self.announced = False

    def announce(self) -> None:
        """Register this process as live, if the filesystem lets us."""
        if self._fd is not None:
            return
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(self._path, os.O_RDWR | os.O_CREAT, 0o644)
        except OSError:
            return
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            return
        self._fd = fd
        self.announced = True

    def alone(self) -> bool:
        """Whether no *other* live process is using this cache directory.

        `False` whenever that cannot be established -- including when we
        could not announce ourselves, since a process invisible to everyone
        else has no business making destructive decisions about their state.
        """
        if not self.announced:
            return False
        try:
            others = [entry for entry in (self.root / "locks").iterdir() if entry != self._path]
        except OSError:
            return False
        for other in others:
            try:
                fd = os.open(other, os.O_RDWR)
            except OSError:
                continue
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                return False  # somebody still holds it: a live run
            finally:
                os.close(fd)
            # Lockable, so its owner is gone. Left on disk rather than
            # unlinked: a run that has just created its file but not yet
            # flocked it also looks lockable, and deleting it there would
            # make a live run invisible -- the very failure this prevents.
        return True

    def release(self) -> None:
        """Stop advertising this process, and remove its lock file."""
        if self._fd is None:
            return
        os.close(self._fd)  # releases the flock
        self._fd = None
        self.announced = False
        try:
            self._path.unlink()
        except OSError:
            pass


_presences: dict[str, RunPresence] = {}
_presences_lock = threading.Lock()


def announce_run(cache_dir: str, run_id: str) -> RunPresence:
    """The `RunPresence` for this cache directory, announced on first use.

    One per cache directory per process: a process that dispatches twice is
    the same live process both times, and re-announcing would leave it
    holding two lock files and treating its own first one as a corpse.
    """
    root = Path(cache_dir) / "snapshots"
    key = str(root.resolve())
    with _presences_lock:
        presence = _presences.get(key)
        if presence is None:
            presence = _presences[key] = RunPresence(root, run_id)
        presence.announce()
        return presence


def release_runs() -> None:
    """Drop every announcement this process holds. For tests, and for
    long-lived embedders that want to stop advertising between pipelines.
    """
    with _presences_lock:
        for presence in _presences.values():
            presence.release()
        _presences.clear()


# --- crash reconciliation -------------------------------------------------


def _rollback_backup(journal, run_id, path):
    return journal.root / "rollbacks" / f"{run_id}.{hashlib.sha256(str(path).encode()).hexdigest()}"


def _discard_rollback_backup(journal, run_id, path, source):
    """Delete only a settled invocation's explicitly frozen backup address."""
    backup = _rollback_backup(journal, run_id, Path(path))
    if source is not None and Path(source) == backup and backup.exists():
        remove_snapshot_path(backup)


def _frozen_rollback_source(journal, marker, item):
    """Validate a frozen physical source independently of mutable generations."""
    source = Path(item["rollback_source"])
    expected = journal.snapshot_dir(item["rollback"])
    if source not in (expected, _rollback_backup(journal, marker.run_id, Path(item["path"]))):
        raise DatasetLifecycleUnavailableError("strict group rollback source is not its exact frozen path")
    from shinobi.derived import profile_identity

    observed = profile_identity(source, item.get("identity_profile"))
    if observed.signature != item["rollback_signature"] or observed.fingerprint != item["rollback_fingerprint"]:
        raise DatasetLifecycleUnavailableError("strict group rollback source does not match its frozen identity")
    return source


def _verify_strict_snapshot_identity(journal, chain, name, path, identity=None):
    """Verify one exact source/live restore against its recorded identities."""
    generation = chain.generation(name) if chain is not None else None
    if generation is None or not generation.snapshot_present or not journal.snapshot_dir(name).exists():
        raise DatasetLifecycleUnavailableError(f"strict recovery has no exact journalled snapshot {name}")
    if identity is None:
        from shinobi.derived import profile_identity

        def identity(path):
            return profile_identity(path, generation.identity_profile)

    observed = identity(path)
    if generation.structural_signature != observed.signature or generation.content_fingerprint != observed.fingerprint:
        raise DatasetLifecycleUnavailableError(f"strict recovery identity for {path} does not match state {name}")


def _validate_group_evidence(leaf, participants):
    from shinobi.dataset_lifecycle import DatasetMutationOutcome

    mutations = leaf.mutations
    auxiliary = getattr(leaf, "auxiliary_mutations", ())
    if len(mutations) + len(auxiliary) != len(participants):
        return False
    expected = {
        (
            item["label"],
            item["element_index"],
            item["path"],
            item["successor"],
            item.get("identity_profile"),
            json.dumps(item.get("dataset_address", item.get("derived_address")), sort_keys=True),
        )
        for item in participants
    }
    actual = set()
    for item in mutations:
        if item.outcome is not DatasetMutationOutcome.COMMITTED:
            continue
        profile_name = getattr(item, "profile", None)
        profile = strict_profile(profile_name)
        address = None
        if profile is not None and profile.address_key == "dataset_address":
            address = {"field": item.field.removesuffix(f"[{item.element_index}]"), "element_index": item.element_index}
        actual.add((item.field, item.element_index, str(item.root), item.successor_state, profile_name, json.dumps(address, sort_keys=True)))
    actual.update(
        (item.address.field, None, str(item.path), item.successor_state, item.profile, json.dumps(item.address.model_dump(mode="json"), sort_keys=True))
        for item in auxiliary
        if item.outcome is DatasetMutationOutcome.COMMITTED
    )
    return actual == expected and len(actual) == len(mutations) + len(auxiliary)


def _marker_completed(marker: Marker, manifest, *, strict: bool = False) -> bool:
    """Whether the marker's own success oracle committed this invocation.

    Local dispatch has historically used the cache manifest.  A detached
    worker instead records the absolute path of its immutable final attempt
    record in the marker.  That record is the worker protocol's sole success
    oracle; the mutable cache manifest is only an index and cannot turn a
    missing attempt result into success.
    """
    oracle = next((profile.mutation_committed for profile in strict_profiles().values() if profile.success_kind == marker.success_kind), None)
    if strict and marker.success_kind is not None and oracle is None:
        raise DatasetLifecycleUnavailableError("strict success oracle kind is unknown")
    if marker.success_record is None:
        if strict and marker.strict_group is not None:
            raise DatasetLifecycleUnavailableError("strict group has no exact success oracle path")
        entry = manifest.entry(marker.step_path)
        return entry is not None and entry.get("cache_key") == marker.cache_key and marker.cache_key is not None and entry.get("run_id") == marker.run_id

    if oracle is not None:
        return oracle(
            Path(marker.success_record),
            attempt_id=marker.run_id,
            step_path=marker.success_step_path or marker.step_path,
            cache_key=marker.cache_key,
            participants=marker.strict_group,
            strict=strict,
        )

    try:
        from shinobi.offload.records import AttemptRecord

        record = AttemptRecord.model_validate_json(Path(marker.success_record).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return False
    except (OSError, ValueError) as exc:
        if strict:
            raise DatasetLifecycleUnavailableError("strict success oracle is unreadable or malformed") from exc
        return False
    if marker.worker_identity is not None:
        profile = strict_profile(marker.identity_profile)
        if profile is None or profile.commit is None:
            # The original detached worker identity field denotes FITS evidence.
            profile = strict_profiles()[FITS_BYTE_PROFILE]
        try:
            record = profile.commit.read_worker_oracle(
                Path(marker.success_record), identity=marker.worker_identity, attempt_id=marker.run_id, step_path=marker.success_step_path or marker.step_path
            )
        except (OSError, ValueError) as exc:
            raise DatasetLifecycleUnavailableError(f"{profile.format_name} detached oracle identity is invalid") from exc
    expected_step_path = marker.success_step_path or marker.step_path
    committed = record.committed and str(record.attempt_id) == marker.run_id and record.step_path == expected_step_path and record.cache_key == marker.cache_key
    if strict and record.committed and not committed and marker.strict_group is not None:
        raise DatasetLifecycleUnavailableError("strict group success oracle lacks complete matching participant evidence")
    if committed and marker.strict_group is not None:
        lifecycle = record.lifecycle
        leaf = next((leaf for leaf in lifecycle.leaves if leaf.step_path == marker.step_path), None) if lifecycle is not None else None
        complete = leaf is not None and _validate_group_evidence(leaf, marker.strict_group)
        if strict and not complete:
            raise DatasetLifecycleUnavailableError("strict group success oracle lacks complete matching participant evidence")
        return complete
    return committed


def reconcile(cache_dir: str, manifest, *, paths: set[Path] | None = None, exact: bool = False) -> list[str]:
    """Decide what a crashed run left behind, once per cache directory per
    process.

    A SIGKILL, an OOM or a node eviction leaves no process to roll anything
    back, so the marker survives and this is what reads it. The decision is
    made against the marker's explicit success oracle: the cache manifest
    for a local dispatch, or the immutable final attempt record for a
    detached worker.  In either case it must belong to this exact run; an
    earlier success with the same key cannot vouch for an interrupted
    rewrite.

    That distinction is not hypothetical. Delete some unrelated declared
    output of a step that mutates an MS: the outputs-exist check misses, the
    step re-runs, and if it is killed mid-rewrite a run-blind oracle would
    find the old entry, call the step complete, drop the trash and leave the
    head trusted -- a permanent cache hit over a half-written MS.

    ``exact=True`` is the strict-dataset form: a missing oracle is recovered
    immediately to the rollback state frozen in the marker. It never leaves
    live partial bytes merely marked for a later retry. A marker that froze
    no rollback state is reconciled exactly as without ``exact``.

    Recovery includes filesystem replacement outside the journal's short
    metadata transaction.  A persistent shared lock therefore covers the
    complete read/replace/journal-update sequence, so two finalizers cannot
    act on the same marker and trash path concurrently.

    Returns a human-readable line per decision, for `stimela-ninja cache check`.
    """
    journal = get_journal(cache_dir)
    with SharedFileLock(journal.root / "recovery"):
        return _reconcile_locked(journal, manifest, paths=paths, exact=exact)


def _reconcile_group(journal, manifest, chains, group, selected, exact):
    """Prevalidate exact authority and every participant before moving any tree."""
    if not exact or selected is None:
        raise DatasetLifecycleUnavailableError("grouped strict mutation requires exact participant paths for recovery")
    required = {"path", "field", "element_index", "label", "rollback", "rollback_source", "rollback_signature", "rollback_fingerprint", "absent", "successor"}
    rollback_protocols = {protocol.rollback_field: name for name, protocol in commit_protocols()}
    optional = {"predecessor", "identity_profile", "derived_address", "dataset_address", *rollback_protocols}
    if not isinstance(group, list) or not group or any(not isinstance(item, dict) or not required <= set(item) or set(item) - required - optional for item in group):
        raise DatasetLifecycleUnavailableError("strict mutation group participant payload is malformed")
    if len(group) == 1:
        profile = strict_profile(group[0].get("identity_profile"))
        if profile is None or not profile.always_grouped:
            raise DatasetLifecycleUnavailableError("strict mutation group participant payload is malformed")
    from shinobi.dataset_access import DatasetAddress
    from shinobi.derived import DerivedAddress

    for item in group:
        profile_name = item.get("identity_profile")
        profile = strict_profile(profile_name)
        for field in rollback_protocols.keys() & item.keys():
            name = rollback_protocols[field]
            if profile_name != name:
                raise DatasetLifecycleUnavailableError(f"{strict_profiles()[name].format_name} rollback reference on an incompatible participant")
        if "identity_profile" in item:
            if profile is not None and profile.address_key == "dataset_address":
                if profile.commit is not None and (frozen := item.get(profile.commit.rollback_field)) is not None:
                    own = profile.commit.model.model_validate(frozen).participant
                    if (
                        str(own.root) != item["path"]
                        or own.successor != item["rollback"]
                        or own.fingerprint != item["rollback_fingerprint"]
                        or own.signature != item["rollback_signature"]
                    ):
                        raise DatasetLifecycleUnavailableError(f"{profile.format_name} frozen reference contradicts rollback identity")
                address = item.get(profile.address_key)
                if (
                    not isinstance(address, dict)
                    or set(address) != {"field", "element_index"}
                    or address != {"field": item["field"], "element_index": item["element_index"]}
                    or "derived_address" in item
                ):
                    raise DatasetLifecycleUnavailableError(f"invalid {profile.format_name} mutation profile/address")
            elif (
                profile is None
                or profile.address_key != "derived_address"
                or "dataset_address" in item
                or DerivedAddress.model_validate(item.get(profile.address_key)).field != item["field"]
            ):
                raise DatasetLifecycleUnavailableError("invalid auxiliary mutation profile/address")
        if (
            not isinstance(item["path"], str)
            or not isinstance(item["field"], str)
            or not isinstance(item["absent"], bool)
            or DatasetAddress(item["field"], item["element_index"]).label != item["label"]
        ):
            raise DatasetLifecycleUnavailableError("strict mutation group contains a malformed typed address")
    cids = [chain_id(Path(item["path"])) for item in group]
    if len(set(cids)) != len(cids) or not set(cids) <= selected:
        raise DatasetLifecycleUnavailableError("strict mutation group recovery requires every exact participant path: " + ", ".join(item["path"] for item in group))
    members = []
    oracle = None
    for item, cid in zip(group, cids):
        path = Path(item["path"])
        if not path.is_absolute() or path.resolve() != path:
            raise DatasetLifecycleUnavailableError("strict mutation group contains a noncanonical root")
        chain = chains.get(cid)
        marker = chain.marker if chain is not None else None
        if chain is None or marker is None or chain.path != item["path"] or marker.strict_group != group:
            raise DatasetLifecycleUnavailableError(f"strict mutation group participant {path} has missing or contradictory marker evidence")
        frozen = (marker.run_id, marker.step_path, marker.cache_key, marker.success_record, marker.success_kind, marker.success_step_path, marker.worker_identity)
        if oracle is not None and frozen != oracle:
            raise DatasetLifecycleUnavailableError("strict mutation group has contradictory invocation/oracle identities")
        oracle = frozen
        if (
            marker.identity_profile != item.get("identity_profile")
            or marker.field != item["label"]
            or marker.strict_predecessor_state != item.get("predecessor")
            or marker.strict_rollback_state != item["rollback"]
            or marker.path_was_absent != item["absent"]
            or item["successor"] != state_name(marker.cache_key, item["field"], item["element_index"])
        ):
            raise DatasetLifecycleUnavailableError("strict mutation group participant address/rollback evidence disagrees")
        if not item["absent"]:
            name = item["rollback"]
            if not name:
                raise DatasetLifecycleUnavailableError(f"strict group rollback for {path} is missing")
            if (
                item["rollback_source"] != marker.strict_rollback_source
                or item["rollback_signature"] != marker.strict_rollback_signature
                or item["rollback_fingerprint"] != marker.strict_rollback_fingerprint
            ):
                raise DatasetLifecycleUnavailableError("strict group frozen source evidence disagrees")
        members.append((cid, chain, marker, item))
    marker = members[0][2]
    completed = _marker_completed(marker, manifest, strict=True)
    for cid, chain, _, item in members:
        if completed:
            generation = chain.generation(item["successor"])
            profile = strict_profile(item.get("identity_profile"))
            if profile is not None and (protocol := profile.commit) is not None:
                requires_reference = marker.worker_identity is not None or protocol.rollback_field in item or protocol.requires_reference(marker)
                reference_present = generation is not None and getattr(generation, protocol.field) is not None
                if not reference_present and requires_reference:
                    raise DatasetLifecycleUnavailableError(f"committed {profile.format_name} successor is missing its required exact generation reference")
                if reference_present:
                    reference, _ = protocol.committed_generation(
                        generation, Path(chain.path), workspace=Path(marker.worker_identity["workspace"]) if marker.worker_identity else Path(marker.success_record).parents[2]
                    )
                    expected = {(one["path"], one["label"], one["element_index"], one["successor"]) for one in group}
                    actual = {(str(one.root), one.label, one.element_index, one.successor) for one in reference.participants}
                    if (
                        expected != actual
                        or reference.attempt_id != marker.run_id
                        or reference.oracle != Path(marker.success_record)
                        or reference.step_path != (marker.success_step_path or marker.step_path)
                        or reference.cache_key != marker.cache_key
                    ):
                        raise DatasetLifecycleUnavailableError(f"{profile.format_name} successor reference contradicts exact recovery invocation")
            _verify_strict_snapshot_identity(journal, chain, item["successor"], journal.snapshot_dir(item["successor"]))
            _verify_strict_snapshot_identity(journal, chain, item["successor"], Path(chain.path))
    if not completed:
        for _, chain, participant_marker, item in members:
            if not item["absent"]:
                if chain.taint_blocks(item["rollback"]):
                    raise DatasetLifecycleUnavailableError("strict group rollback state predates an unnamed write")
                _frozen_rollback_source(journal, participant_marker, item)
    return members, completed


def _settle_group(journal, manifest, members, completed):
    marker = members[0][2]
    if not completed:
        entry = manifest.entry(marker.step_path)
        if entry is not None and entry.get("cache_key") == marker.cache_key:
            manifest.remove({marker.step_path})
        # All fences remain even if a later physical replacement fails.
        for _, chain, _, item in members:
            path = Path(chain.path)
            if item["absent"]:
                if path.is_symlink() or path.is_file():
                    path.unlink()
                elif path.exists():
                    remove_snapshot_path(path)
            else:
                source = _frozen_rollback_source(journal, marker, item)
                _replace_tree_from_snapshot(path, source, marker.run_id)
                from shinobi.derived import profile_identity

                live = profile_identity(path, item.get("identity_profile"))
                if live.signature != item["rollback_signature"] or live.fingerprint != item["rollback_fingerprint"]:
                    raise DatasetLifecycleUnavailableError("strict group live restore did not match frozen identity")
                original = journal.snapshot_dir(item["rollback"])
                if source != original:
                    _replace_tree_from_snapshot(original, source, marker.run_id)
    changes = []
    for cid, chain, _, item in members:
        path = Path(chain.path)
        trash = _trash_for(path, marker.run_id)
        if trash is not None:
            remove_snapshot_path(trash)
        if not completed and item["absent"]:
            changes.append((cid, lambda _: None))
        else:
            st = path.stat()

            def settle(chain, item=item, st=st):
                chain.dev, chain.ino, chain.ctime_ns = st.st_dev, st.st_ino, st.st_ctime_ns
                chain.head = item["successor"] if completed else item["rollback"]
                chain.status, chain.marker = HeadStatus.TRUSTED, None
                if not completed:
                    generation = chain.generation(item["rollback"])
                    generation.structural_signature = item["rollback_signature"]
                    generation.content_fingerprint = item["rollback_fingerprint"]
                    profile = strict_profile(item.get("identity_profile"))
                    if profile is not None and (protocol := profile.commit) is not None:
                        setattr(generation, protocol.field, item.get(protocol.rollback_field))
                    generation.snapshot_present = True
                return chain

            changes.append((cid, settle))
    journal.update_chains(changes)
    for _, chain, _, item in members:
        _discard_rollback_backup(journal, marker.run_id, chain.path, item["rollback_source"])
    return [f"{chain.path}: strict group {'committed; cleanup complete' if completed else 'restored exact rollback state'}" for _, chain, _, _ in members], {
        member[0] for member in members
    }


def _reconcile_locked(journal: ChainJournal, manifest, *, paths: set[Path] | None, exact: bool) -> list[str]:
    selected = {chain_id(path) for path in paths} if paths is not None else None
    notes: list[str] = []
    chains = journal.all_chains()
    settled = set()
    groups = []
    for cid, chain in chains.items():
        if chain.marker is None or chain.marker.strict_group is None or cid in settled or (selected is not None and cid not in selected):
            continue
        members, completed = _reconcile_group(journal, manifest, chains, chain.marker.strict_group, selected, exact)
        groups.append((members, completed))
        settled.update(member[0] for member in members)
    # Validate every selected group before the first physical change.
    for members, completed in groups:
        group_notes, _ = _settle_group(journal, manifest, members, completed)
        notes.extend(group_notes)
    for cid, chain in chains.items():
        if cid in settled:
            continue
        if selected is not None and cid not in selected:
            continue
        marker = chain.marker
        if marker is None:
            continue
        completed = _marker_completed(marker, manifest, strict=exact and marker.strict_rollback_state is not None)
        trash = _trash_for(Path(chain.path), marker.run_id)

        if completed:
            # Crashed in S4/S5, after the step had really finished and
            # recorded. S1-before-S3 guarantees its tip snapshot exists.
            if trash is not None:
                remove_snapshot_path(trash, ignore_errors=True)
            notes.append(f"{chain.path}: run {marker.run_id} of '{marker.step_path}' completed and recorded; discarded its trash")

            def clear(c: Chain | None) -> Chain | None:
                if c is not None:
                    c.marker = None
                return c

            journal.update_chain(cid, clear)
            _discard_rollback_backup(journal, marker.run_id, chain.path, marker.strict_rollback_source)
            continue

        # No success record from this run: the step did not finish. Remove a
        # same-key cache entry as well: it may be the stale entry that caused
        # this invocation to re-run after another declared output vanished,
        # and a partial rewrite may already have recreated that output.  A
        # later cache check must not turn the interrupted invocation into a
        # hit merely because every output path now exists again.
        entry = manifest.entry(marker.step_path)
        if entry is not None and entry.get("cache_key") == marker.cache_key:
            manifest.remove({marker.step_path})

        # If the crash fell
        # between S2 and S3 this re-runs a step that actually succeeded --
        # bounded waste in a narrow window, taken deliberately over the
        # alternative, which is a false hit over content nothing verified.
        if marker.path_was_absent:
            path = Path(chain.path)
            try:
                if path.is_symlink() or path.is_file():
                    path.unlink(missing_ok=True)
                elif path.exists():
                    remove_snapshot_path(path)
                notes.append(f"{chain.path}: run {marker.run_id} of '{marker.step_path}' did not complete; restored its pre-run absence")
                journal.update_chain(cid, lambda _chain: None)
            except OSError:
                notes.append(f"{chain.path}: could not restore its pre-run absence -- left the partial path in place for inspection")
            continue
        # A marker without a frozen rollback state predates strict recovery
        # (a plain Tier 1 run, or a strict run from before the field existed)
        # and takes the ordinary path below; the strict guard that follows
        # still restores or refuses whatever state that leaves.
        rollback = marker.strict_rollback_state if exact else None
        if rollback is not None:
            if chain.taint_blocks(rollback):
                raise DatasetLifecycleUnavailableError(f"strict recovery for {chain.path} cannot restore {rollback}: it predates an unnamed write")
            source = journal.snapshot_dir(rollback)
            if marker.strict_rollback_source is not None:
                item = {
                    "path": chain.path,
                    "rollback": rollback,
                    "rollback_source": marker.strict_rollback_source,
                    "rollback_signature": marker.strict_rollback_signature,
                    "rollback_fingerprint": marker.strict_rollback_fingerprint,
                }
                source = _frozen_rollback_source(journal, marker, item)
            if chain.generation(rollback) is None or not source.exists():
                raise DatasetLifecycleUnavailableError(f"strict recovery for {chain.path} cannot restore missing snapshot {rollback}")
            path = Path(chain.path)
            _replace_tree_from_snapshot(path, source, marker.run_id)
            if source != journal.snapshot_dir(rollback):
                _replace_tree_from_snapshot(journal.snapshot_dir(rollback), source, marker.run_id)
            if trash is not None:
                remove_snapshot_path(trash, ignore_errors=True)
            st = path.stat()

            def recovered(c: Chain | None) -> Chain | None:
                if c is not None:
                    c.dev, c.ino, c.ctime_ns = st.st_dev, st.st_ino, st.st_ctime_ns
                    c.head = rollback
                    if marker.strict_rollback_source is not None:
                        generation = c.generation(rollback)
                        generation.structural_signature = marker.strict_rollback_signature
                        generation.content_fingerprint = marker.strict_rollback_fingerprint
                    c.marker = None
                    c.status = HeadStatus.TRUSTED
                return c

            journal.update_chain(cid, recovered)
            _discard_rollback_backup(journal, marker.run_id, chain.path, marker.strict_rollback_source)
            notes.append(f"{chain.path}: run {marker.run_id} of '{marker.step_path}' did not complete; restored exact state {rollback}")
            continue
        if trash is not None:
            try:
                if Path(chain.path).exists():
                    remove_snapshot_path(chain.path, ignore_errors=True)
                os.rename(trash, chain.path)
                notes.append(f"{chain.path}: run {marker.run_id} of '{marker.step_path}' did not complete; rolled back to its pre-run state")
            except OSError:
                notes.append(f"{chain.path}: could not roll back from {trash} -- left in place for inspection")
        else:
            notes.append(f"{chain.path}: run {marker.run_id} of '{marker.step_path}' did not complete; the path is a partial write and will be restored before the step re-runs")

        def interrupted(c: Chain | None) -> Chain | None:
            if c is not None:
                c.marker = None
                c.status = HeadStatus.UNTRUSTED
            return c

        journal.update_chain(cid, interrupted)
    return notes


def _trash_for(path: Path, run_id: str) -> Path | None:
    candidate = path.with_name(path.name + TRASH_SUFFIX + run_id)
    return candidate if candidate.exists() else None


def orphan_trash(cache_dir: str) -> list[Path]:
    """Trash directories with no marker to explain them.

    Never swapped back automatically: without its marker there is nothing
    to say what a quarantined tree was quarantined *for*, and reinstating it
    blindly is as likely to revert good work as to recover from a crash.
    Reported here, removed by `stimela-ninja clean --force`.
    """
    journal = get_journal(cache_dir)
    chains = journal.all_chains().values()
    live = {str(_trash_for(Path(c.path), c.marker.run_id)) for c in chains if c.marker and _trash_for(Path(c.path), c.marker.run_id)}
    found: list[Path] = []
    for chain in chains:
        path = Path(chain.path)
        if not path.parent.is_dir():
            continue
        for sibling in path.parent.glob(path.name + TRASH_SUFFIX + "*"):
            if str(sibling) not in live:
                found.append(sibling)
    return sorted(set(found))


# --- capacity -------------------------------------------------------------


def _protected_names(chains: dict[str, Chain]) -> set[str]:
    """Every state name some chain still needs.

    A live head, and every recorded consumed state. Deleting a generation
    mid-chain makes every restore through it impossible, and on a
    clone-capable filesystem reclaims almost nothing anyway (its blocks are
    shared with the workspace tree and with its neighbours), so the trade is
    bad in both directions.

    The consumed-record rule is what protects generation 0 automatically:
    the first mutator in a chain records it as what it consumed, and keeps
    doing so for as long as that step's last run consumed it.
    """
    protected: set[str] = set()
    for chain in chains.values():
        if chain.head is not None:
            protected.add(chain.head)
        if chain.tainted_through is not None:
            # The taint is a *position*, resolved by looking its name up
            # among the generations. Evict it and the comparison loses its
            # anchor, at which point every restore on the chain refuses.
            protected.add(chain.tainted_through)
        protected.update(chain.consumed.values())
        if chain.marker is not None:
            if chain.marker.strict_rollback_state is not None:
                protected.add(chain.marker.strict_rollback_state)
            if chain.marker.strict_predecessor_state is not None:
                protected.add(chain.marker.strict_predecessor_state)
            for item in chain.marker.strict_group or ():
                if item["rollback"] is not None:
                    protected.add(item["rollback"])
                protected.add(item["successor"])
                if item.get("predecessor") is not None:
                    protected.add(item["predecessor"])
    return protected


def evict(cache_dir: str, target_bytes: int) -> list[tuple[str, int]]:
    """Free up to `target_bytes` of snapshot space, safest candidates first.

    Two passes, in order:

    1. **Superseded generations** -- named by no live head and no consumed
       record -- newest first. These are states nothing can still ask for.
    2. **Dead chains only** (the workspace path no longer exists), oldest
       first. A dead chain's tip is not a tip anyone can roll back to,
       because there is nothing left at the path to roll back.

    A live chain's tip is never evicted, which is not the same rule as
    "never evict a tip": for a live chain the tip *is* the head, and the
    head is what the next run's restore is most likely to need.

    Sizes come from the journal, recorded when each snapshot was taken --
    walking the snapshot directory at eviction time to decide what to delete
    would make the cheap operation the expensive one.

    Returns the `(name, bytes)` pairs actually removed.
    """
    journal = get_journal(cache_dir)
    chains = journal.all_chains()
    live = {cid: chain for cid, chain in chains.items() if Path(chain.path).exists()}
    # Only a *live* chain can protect a name: protection means "some future
    # restore might need this", and a chain whose workspace path is gone has
    # nothing left to restore to.
    protected = _protected_names({cid: chain for cid, chain in chains.items() if cid in live or chain.marker is not None})
    removed: list[tuple[str, int]] = []
    freed = 0

    def age(name: str) -> float:
        snapshot = journal.snapshot_dir(name)
        return snapshot.stat().st_mtime if snapshot.exists() else 0.0

    # Pass 1: superseded generations of live chains, newest first -- the
    # oldest states in a chain are the ones a rollback is most likely to
    # reach back for. `generations` is append-ordered, so later is newer.
    superseded: list[tuple[str, int]] = []
    for chain in live.values():
        for gen in reversed(chain.generations):
            if gen.snapshot_present and gen.name not in protected:
                superseded.append((gen.name, gen.size))

    # Pass 2: dead chains entirely, oldest-accessed first.
    dead: list[tuple[float, str, int]] = []
    for cid, chain in chains.items():
        if cid in live:
            continue
        for gen in chain.generations:
            if gen.snapshot_present and gen.name not in protected:
                dead.append((age(gen.name), gen.name, gen.size))

    seen: set[str] = set()
    for name, size in superseded + [(name, size) for _age, name, size in sorted(dead)]:
        if freed >= target_bytes:
            break
        if name in seen:
            continue
        seen.add(name)
        remove_snapshot_path(journal.snapshot_dir(name), ignore_errors=True)
        removed.append((name, size))
        freed += size

    dropped = {name for name, _ in removed}
    if dropped:

        def prune(chain: Chain | None) -> Chain | None:
            if chain is not None:
                for gen in chain.generations:
                    if gen.name in dropped:
                        gen.snapshot_present = False
            return chain

        for cid in chains:
            journal.update_chain(cid, prune)
    return removed


def invalidate(cache_dir: str, step_path: str, manifest) -> list[str]:
    """Drop a step's cached result *and* its Tier 1 state, together.

    Removing only the manifest entry is not enough, and the reason is
    specific: Rule B makes whatever a zero-returncode run produced into a
    durable named state, and restore reinstates it faithfully. So a step
    that "succeeded" while writing garbage leaves that garbage named,
    snapshotted, and reachable -- and the escape hatch has to reach it.

    So this also rolls the head back to the previous generation and marks
    it untrusted. The rollback alone would not be enough either: without the
    untrusted mark the *disk* still holds the post-invalidation state while
    the head names the rolled-back one, so the next miss compares them,
    finds head == R, and no-ops -- re-executing against exactly the content
    the invalidation was meant to escape.
    """
    journal = get_journal(cache_dir)
    notes: list[str] = []

    # Read the entry before removing it: its cache key is what names the
    # generations this step produced (`state_name(key, field)`), which is the
    # only link from a step path to a state name.
    entry = manifest.entry(step_path)
    cache_key = entry.get("cache_key") if entry else None
    for chain in journal.all_chains().values():
        if (
            chain.marker is not None
            and chain.marker.strict_group is not None
            and (chain.marker.step_path == step_path or any(gen.name.startswith(f"{cache_key}__") for gen in chain.generations))
        ):
            raise DatasetLifecycleUnavailableError("cannot invalidate an in-flight strict mutation group; settle its exact participant paths first")
    if manifest.remove({step_path}):
        notes.append(f"removed the manifest entry for '{step_path}'")
    if cache_key is None:
        return notes

    for cid, chain in journal.all_chains().items():
        order = {gen.name: index for index, gen in enumerate(chain.generations)}
        produced = {gen.name for gen in chain.generations if gen.name.startswith(f"{cache_key}__")}
        if not produced:
            continue
        first = min(order[name] for name in produced)

        # Every step downstream of the invalidated one has to re-run too, and
        # the skip cache will not make it: the invalidated step re-executes
        # with the same params and so produces the *same* key, which means
        # its consumers' keys do not move either. They would cache-hit over a
        # tree that has just been rolled back, leaving the chain stopped
        # mid-way with a manifest claiming it finished. Downstream is read off
        # the consumed records -- a step that consumed the invalidated
        # generation or anything after it is downstream of it; one that
        # consumed something earlier is not, and is left alone.
        downstream = {key.split("::")[0] for key, record in chain.consumed.items() if order.get(record, -1) >= first}
        dropped_steps = manifest.remove(downstream)
        for name in sorted(dropped_steps):
            notes.append(f"removed the manifest entry for '{name}', downstream of '{step_path}' on {chain.path}")

        for name in produced:
            remove_snapshot_path(journal.snapshot_dir(name), ignore_errors=True)
        surviving = [gen for gen in chain.generations if gen.name not in produced]
        previous = surviving[-1].name if surviving else None

        def roll_back(c: Chain | None, previous=previous, produced=produced) -> Chain | None:
            if c is None:
                return None
            c.generations = [g for g in c.generations if g.name not in produced]
            if c.head in produced:
                c.head = previous
            c.consumed = {key: record for key, record in c.consumed.items() if record not in produced}
            c.status = HeadStatus.UNTRUSTED
            return c

        journal.update_chain(cid, roll_back)
        notes.append(f"rolled {chain.path} back to {previous or 'no generation'} and marked it untrusted, so the next run restores it before re-running")
    return notes


def check(cache_dir: str, manifest) -> dict[str, list[str]]:
    """Everything `stimela-ninja cache check` reports, gathered in one pass.

    The point of reporting the capability-ladder decisions alongside the
    chain state is that when the space arithmetic looks wrong on some future
    Lustre or ZFS deployment, the answer should be in a report rather than
    in a re-run with debug logging.
    """
    from shinobi.clonefs import decisions

    journal = get_journal(cache_dir)
    chains = journal.all_chains()
    report: dict[str, list[str]] = {"off_tip": [], "unreconciled": [], "orphan_trash": [], "disagreements": [], "missing_snapshots": [], "unprotected": [], "capabilities": []}

    for chain in chains.values():
        if chain.marker is not None:
            report["unreconciled"].append(f"{chain.path}: '{chain.marker.step_path}' (run {chain.marker.run_id}) never finished")
        if chain.status is HeadStatus.UNTRUSTED:
            report["off_tip"].append(f"{chain.path}: head {chain.head} is not vouched for; the next run restores before re-running")
        if chain.tainted_through is not None:
            report["unprotected"].append(
                f"{chain.path}: states up to {chain.tainted_through} cannot be restored -- a write this journal could not name (an uncached or undeclared mutator) landed after them"
            )
        if not Path(chain.path).exists():
            report["disagreements"].append(f"{chain.path}: tracked but no longer on disk")
        for gen in chain.generations:
            if not gen.snapshot_present:
                report["missing_snapshots"].append(f"{chain.path}: generation {gen.name} was never snapshotted (a space preflight refused it)")
            elif not journal.snapshot_dir(gen.name).exists():
                report["disagreements"].append(f"{chain.path}: generation {gen.name} is recorded present but its snapshot is gone")
        for key, record in chain.consumed.items():
            step_path = key.split("::")[0]
            if manifest.entry(step_path) is None:
                report["disagreements"].append(f"{chain.path}: '{step_path}' has a consumed record ({record}) but no manifest entry")

    report["orphan_trash"] = [str(path) for path in orphan_trash(cache_dir)]
    report["capabilities"] = [f"{d.mountpoint or '?'} ({d.fstype}): {d.tier.value} -- {d.reason}" for d in decisions()]
    return report
