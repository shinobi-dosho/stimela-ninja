"""Contained read and mutation lifecycles for strict MSv2 contracts.

This module deliberately implements two small capabilities: a flat workflow
may read, and (with exact recovery) write or create, ordinary directory-backed
MSv2 datasets. Local dispatch and short-lived detached workers each run the
controller in the same namespace as their tool adapter. Backend adapters
separately prove how each execution route sees that contained closure: native
and virtualenv processes share the controller's namespace, while local
containers receive explicit identity binds. The access planner remains
authoritative for resource
identities,
:mod:`shinobi.ownership` remains authoritative for exclusion, and
:mod:`shinobi.snapshots` remains authoritative for naming, snapshotting and
restoring states.  The lifecycle adds durable observations and declared
postconditions around those mechanisms; it is not a second planner, lock
hierarchy or snapshot store.

**Four identities, deliberately kept apart** in every mutation record:

- *physical snapshot identity* -- the snapshot directory holding an exact
  copy of a state's closure (``predecessor_snapshot``/``successor_snapshot``);
- *observed state* -- :func:`structural_signature`, a hash of the bounded
  ``msv2-structural/v1`` observation (row count, column, keyword and subtable
  names, closure membership, table files and storage managers), plus
  :func:`member_fingerprint`, each table file's relative path, size and
  mtime. The signature refuses an incompatible tree; the fingerprint catches
  an in-place cell write, which moves neither the structure nor the root
  directory. Neither is a content hash or proves visibility values;
- *logical cache identity* -- the step's skip-cache key, which names the
  state it produces;
- *provenance lineage* -- the journal state names (``predecessor_state`` and
  ``successor_state``), i.e. which step and output field produced a state.

A future MSv4/Zarr reusable-state tier adds its own logical-state identity;
it is not any of these and must never replace the native predecessor
snapshot as the exact rollback source.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
import re
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from shinobi._lifecycle_route import LifecycleFamily
from shinobi.derived import DerivedAddress, derived_reads, read_fingerprint, profile_identity
from shinobi.dataset_access import DatasetAccessError, DatasetFallback, DatasetMode, DatasetTable, ResolvedDatasetAccess, plan_recipe_accesses, resolve_scope_dataset_accesses
from shinobi.dataset_backends import DATASET_MUTATION_CAPABILITY, DATASET_READ_CAPABILITY, DatasetBackendCapability
from shinobi.dataset_closure import DATASET_CLOSURE_PROFILE, ClosureStatus, DatasetClosure, resolve_dataset_closure
from shinobi.datasets import DatasetDescriptor, DatasetStatus, MSV2_STRUCTURAL_PROFILE, inspect_casa_table, inspect_measurement_set_v2
from shinobi.exceptions import DatasetLifecycleUnavailableError
from shinobi.ownership import WorkspaceOwner
from shinobi.storage import JsonFileStore, SharedStorageError
from shinobi.steps.schema import Recipe, Scope


STRUCTURAL_SIGNATURE_VERSION = "msv2-structural-signature/v1"
# What a structural signature covers, recorded beside every use of one so no
# record can be read as a content identity.
STRUCTURAL_SIGNATURE_COVERAGE = (
    "MAIN row count; MAIN column, keyword and subtable names; closure membership, "
    "table files and storage managers. Cell values, keyword values and visibility data are not examined."
)
MEMBER_FINGERPRINT_VERSION = "msv2-member-fingerprint/v1"
MEMBER_FINGERPRINT_COVERAGE = (
    "Relative path, size and mtime of every regular file in the closure's tables. Detects writes through the "
    "filesystem, including in-place cell updates; not a content hash, so a deliberately restored mtime is not detected."
)


class DatasetLifecyclePhase(str, Enum):
    """Durable phases of one strict dataset attempt."""

    PLANNED = "planned"
    CLAIMED = "claimed"
    REVALIDATED = "revalidated"
    EXECUTING = "executing"
    VALIDATED = "validated"
    COMMITTED = "committed"
    REFUSED = "refused"
    FAILED = "failed"


class DatasetLifecycleEvent(BaseModel):
    """One append-only phase observation in an attempt record."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    phase: DatasetLifecyclePhase
    observed_at: float
    reason: str


class DatasetFileObservation(BaseModel):
    """Cheap metadata identity for one declared CASA table member."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    path: Path
    device: int
    inode: int
    mode: int
    size: int
    mtime_ns: int
    ctime_ns: int


class DatasetObservation(BaseModel):
    """Serializable structural, closure and member observation of one MSv2.

    Supported subtable columns are supplemental postcondition evidence;
    historical observations may omit them, and signature v1 excludes them.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    structural_profile: Literal["msv2-structural/v1"] = MSV2_STRUCTURAL_PROFILE
    closure_profile: Literal["msv2-dataset-closure/v1", "msv2-dataset-closure/v2"] = DATASET_CLOSURE_PROFILE
    root: Path
    descriptor: DatasetDescriptor
    closure: DatasetClosure
    files: tuple[DatasetFileObservation, ...]
    # Supplemental evidence, deliberately excluded from the frozen v1 signature.
    # Empty historical observations must keep their original serialized identity.
    table_columns: dict[str, tuple[str, ...]] = Field(default_factory=dict, exclude_if=lambda value: not value)


class DatasetLifecycleSnapshot(BaseModel):
    """One complete access-plan and on-disk observation.

    ``absent_roots`` are CREATE targets, observed as absent: their
    predecessor is absence by contract.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    accesses: tuple[ResolvedDatasetAccess, ...]
    observations: tuple[DatasetObservation, ...]
    absent_roots: tuple[Path, ...] = ()
    # Provisional CREATE replay: root, exact verified rollback source, marker.
    # These are pending recovery authorities, never live observations.
    pending_recoveries: tuple[tuple[Path, Path, str], ...] = ()


def dataset_observation_matches(before: DatasetObservation | None, after: DatasetObservation | None) -> bool:
    """Match unchanged datasets using only mutually known supplemental schemas.

    Evidence availability alone is not mutation. All original structural,
    closure, root and file evidence remains exact, including absence.
    """
    if before is None or after is None:
        return before == after
    known_tables = before.table_columns.keys() & after.table_columns.keys()
    comparable_before = before.model_copy(update={"table_columns": {name: before.table_columns[name] for name in known_tables}})
    comparable_after = after.model_copy(update={"table_columns": {name: after.table_columns[name] for name in known_tables}})
    return comparable_before == comparable_after


def dataset_snapshot_matches(before: DatasetLifecycleSnapshot, after: DatasetLifecycleSnapshot) -> bool:
    """Match exact access/absence plans and ordered dataset observations."""
    return (
        before.accesses == after.accesses
        and before.absent_roots == after.absent_roots
        and before.pending_recoveries == after.pending_recoveries
        and len(before.observations) == len(after.observations)
        and all(dataset_observation_matches(left, right) for left, right in zip(before.observations, after.observations))
    )


def _structural_signature_document(observation: DatasetObservation) -> dict:
    """Build the exact frozen structural-signature v1 hash document."""

    root = observation.root
    descriptor = observation.descriptor
    resources = []
    for resource in observation.closure.resources:
        resources.append(
            {
                "path": str(resource.path.relative_to(root)) if resource.path.is_relative_to(root) else str(resource.path),
                "members": sorted(resource.members),
                "files": sorted(resource.table_files),
                "managers": sorted(resource.storage_managers),
                "external": resource.external_to_root,
            }
        )
    blob = {
        "version": STRUCTURAL_SIGNATURE_VERSION,
        "structural_profile": observation.structural_profile,
        "closure_profile": observation.closure_profile,
        "status": descriptor.status.value,
        "nrows": descriptor.nrows,
        "columns": sorted(descriptor.columns),
        "keywords": sorted(descriptor.keywords),
        "subtables": sorted(descriptor.subtables),
        "resources": sorted(resources, key=lambda item: item["path"]),
    }
    return blob


def structural_signature(observation: DatasetObservation) -> str:
    """The structural identity of one observed MSv2 closure.

    Paths are recorded relative to the root and stat metadata is excluded, so
    an exact snapshot restored at the same path, or the same state observed
    through an alias, has the same signature. See
    :data:`STRUCTURAL_SIGNATURE_COVERAGE` for what it does *not* cover.
    """

    return hashlib.sha256(json.dumps(_structural_signature_document(observation), sort_keys=True).encode()).hexdigest()


class DatasetMutationOutcome(str, Enum):
    """What finally happened to one strict dataset a leaf wrote or created."""

    PENDING = "pending"
    COMMITTED = "committed"
    # Failure: the dataset is exactly its predecessor again.
    ROLLED_BACK = "rolled-back"
    # Failure of a re-run that had restored an older predecessor over the
    # trusted head: the dataset is exactly that head again, the state the
    # run found. ``predecessor_state`` is what the step consumed, not this.
    PRE_RUN_RESTORED = "pre-run-restored"
    ABSENT_RESTORED = "absent-restored"
    # Failure whose rollback also failed: the journal marks the dataset for
    # restore before anything else may use it.
    UNTRUSTED = "untrusted"
    REFUSED = "refused"


class DatasetMutationRecord(BaseModel):
    """Predecessor/successor evidence for one strict write or create.

    The four identities in the module docstring are separate fields here on
    purpose; none of them stands in for another.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    field: str
    element_index: int | None = Field(default=None, strict=True, ge=0, exclude_if=lambda value: value is None)
    mode: DatasetMode
    root: Path
    predecessor_state: str | None
    predecessor_signature: str | None
    predecessor_snapshot: Path | None
    successor_state: str
    predecessor_fingerprint: str | None = None
    successor_signature: str | None = None
    successor_fingerprint: str | None = None
    successor_snapshot: Path | None = None
    signature_coverage: str = STRUCTURAL_SIGNATURE_COVERAGE
    fingerprint_coverage: str = MEMBER_FINGERPRINT_COVERAGE
    outcome: DatasetMutationOutcome = DatasetMutationOutcome.PENDING
    # The named state the dataset holds after a failure: the predecessor for
    # ``rolled-back``, the head the run found for ``pre-run-restored``.
    restored_state: str | None = None


class DatasetCacheDecision(BaseModel):
    """Which identity and fingerprint coverage one leaf's cache decision used."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    decision: Literal["hit", "miss", "rejected-hit", "disabled"]
    cache_key: str | None
    identity: str
    dataset_coverage: tuple[str, ...]
    reason: str


class AuxiliaryMutationRecord(BaseModel):
    """Regular-file participants in the existing strict mutation group."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    schema_version: Literal[1] = 1
    profile: Literal["regular-file/v1"] = "regular-file/v1"
    address: DerivedAddress
    path: Path
    predecessor_state: str
    predecessor_signature: str
    predecessor_fingerprint: str
    predecessor_snapshot: Path
    successor_state: str
    successor_signature: str | None = None
    successor_fingerprint: str | None = None
    successor_snapshot: Path | None = None
    outcome: DatasetMutationOutcome = DatasetMutationOutcome.PENDING
    restored_state: str | None = None


class DatasetLeafAttempt(BaseModel):
    """One atomic step's strict observations under the workflow's claim."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    step_path: str
    accesses: tuple[ResolvedDatasetAccess, ...]
    cache: DatasetCacheDecision | None = None
    pre_observations: tuple[DatasetObservation, ...] = ()
    absent_before: tuple[Path, ...] = ()
    post_observations: tuple[DatasetObservation, ...] = ()
    mutations: tuple[DatasetMutationRecord, ...] = ()
    auxiliary_mutations: tuple[AuxiliaryMutationRecord, ...] = Field(default=(), exclude_if=lambda value: not value)
    outcome: Literal["pending", "validated", "committed", "reused", "failed", "refused"] = "pending"
    reason: str = ""


class DatasetOverwrite(BaseModel):
    """One CREATE target an explicit ``overwrite`` deleted before planning."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    step: str
    field: str
    path: Path
    existed: bool
    invalidated: tuple[str, ...]


class DatasetLifecycleAttempt(BaseModel):
    """Versioned durable provenance for one contained strict workflow.

    Schema 1 is the historical read-only baseline. Schema 2 adds per-leaf
    records for readers and writers, and is required for mutation capability.
    ``backend_capabilities`` records the versioned namespace/lifecycle
    decision for every effective backend in the claimed flat workflow.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1, 2] = 1
    attempt_id: str
    scope: str
    workspace: Path
    phase: DatasetLifecyclePhase
    events: tuple[DatasetLifecycleEvent, ...]
    backends: tuple[str, ...]
    backend_capabilities: tuple[DatasetBackendCapability, ...] = ()
    capability: Literal["contained-native-msv2-read/v1", "contained-native-msv2-mutation/v1"] = DATASET_READ_CAPABILITY
    capability_supported: bool
    planned_accesses: tuple[ResolvedDatasetAccess, ...] = ()
    claim: WorkspaceOwner | None = None
    pre_observations: tuple[DatasetObservation, ...] = ()
    post_observations: tuple[DatasetObservation, ...] = ()
    absent_roots: tuple[Path, ...] = ()
    leaves: tuple[DatasetLeafAttempt, ...] = ()
    recovery: tuple[str, ...] = ()
    overwrites: tuple[DatasetOverwrite, ...] = ()
    outcome: Literal["pending", "committed", "refused", "failed"] = "pending"
    reason: str

    @model_validator(mode="after")
    def _consistent(self) -> "DatasetLifecycleAttempt":
        if self.schema_version == 1 and (self.capability != DATASET_READ_CAPABILITY or self.leaves or self.absent_roots or self.recovery or self.overwrites):
            raise ValueError("dataset lifecycle schema 1 records only the contained read capability")
        if not self.events or self.events[-1].phase is not self.phase:
            raise ValueError("dataset lifecycle phase must match the last event")
        if self.events[0].phase is not DatasetLifecyclePhase.PLANNED:
            raise ValueError("dataset lifecycle must begin in the planned phase")
        allowed = {
            DatasetLifecyclePhase.PLANNED: {
                DatasetLifecyclePhase.PLANNED,
                DatasetLifecyclePhase.CLAIMED,
                DatasetLifecyclePhase.REFUSED,
            },
            DatasetLifecyclePhase.CLAIMED: {
                DatasetLifecyclePhase.REVALIDATED,
                DatasetLifecyclePhase.REFUSED,
            },
            DatasetLifecyclePhase.REVALIDATED: {
                DatasetLifecyclePhase.EXECUTING,
                DatasetLifecyclePhase.REFUSED,
            },
            DatasetLifecyclePhase.EXECUTING: {
                DatasetLifecyclePhase.VALIDATED,
                DatasetLifecyclePhase.FAILED,
            },
            DatasetLifecyclePhase.VALIDATED: {
                DatasetLifecyclePhase.COMMITTED,
                DatasetLifecyclePhase.FAILED,
            },
            DatasetLifecyclePhase.COMMITTED: set(),
            DatasetLifecyclePhase.REFUSED: set(),
            DatasetLifecyclePhase.FAILED: set(),
        }
        for previous, current in zip(self.events, self.events[1:]):
            if current.phase not in allowed[previous.phase]:
                raise ValueError(f"invalid dataset lifecycle transition {previous.phase.value!r} -> {current.phase.value!r}")
        if self.reason != self.events[-1].reason:
            raise ValueError("dataset lifecycle reason must match the last event")
        expected = {
            DatasetLifecyclePhase.COMMITTED: "committed",
            DatasetLifecyclePhase.REFUSED: "refused",
            DatasetLifecyclePhase.FAILED: "failed",
        }.get(self.phase, "pending")
        if self.outcome != expected:
            raise ValueError(f"dataset lifecycle outcome {self.outcome!r} disagrees with phase {self.phase.value!r}")
        return self


def dataset_attempt_path(workspace: Path, attempt_id: str) -> Path:
    """Return the durable local attempt-record path."""

    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", attempt_id) is None:
        raise ValueError(f"invalid dataset lifecycle attempt id {attempt_id!r}")
    return workspace.resolve() / ".shinobi" / "dataset-attempts" / f"{attempt_id}.json"


class _MissingDatasetAttempt(DatasetLifecycleUnavailableError):
    """The authoritative store has no logical attempt record."""


class DatasetLifecycleStore(JsonFileStore):
    record_model = DatasetLifecycleAttempt
    """Transactionally update one lifecycle attempt."""

    def create(self, record: DatasetLifecycleAttempt) -> None:
        def update(data: dict[str, Any]) -> None:
            if "record" in data:
                raise DatasetLifecycleUnavailableError(f"dataset lifecycle attempt {record.attempt_id} already exists")
            data["record"] = record.model_dump(mode="json")

        self.update(update)

    def attempt(self) -> DatasetLifecycleAttempt:
        data = self.read()
        if not isinstance(data, dict):
            raise DatasetLifecycleUnavailableError(f"dataset lifecycle attempt store is not a mapping: {self.path}")
        if "record" not in data:
            raise _MissingDatasetAttempt(f"dataset lifecycle attempt record is missing: {self.path}")
        return self.record_model.model_validate(data["record"])

    def replace(self, record: DatasetLifecycleAttempt) -> None:
        self.update(lambda data: data.__setitem__("record", record.model_dump(mode="json")))


def read_dataset_attempt(path: Path) -> DatasetLifecycleAttempt:
    """Read and validate one durable lifecycle attempt record."""

    return DatasetLifecycleStore(path).attempt()


def mutation_committed(path: Path, *, attempt_id: str, step_path: str, cache_key: str | None, participants: list[dict[str, Any]] | None = None, strict: bool = False) -> bool:
    """Whether a strict attempt record committed this exact leaf invocation.

    This is the success oracle a strict mutation's in-flight marker names
    (``Marker.success_kind == "dataset-lifecycle"``). The leaf entry is
    written at S3, after the successor snapshot and journal commit, so a
    crash on either side of it is decided correctly by reconciliation. An
    unreadable record is not success. Strict recovery also refuses to decide
    noncommit from unreadable evidence, retaining the in-flight fences.
    """

    try:
        # Replay the authoritative transaction log. The materialized JSON
        # can be absent, stale or corrupt without changing the commit.
        record = DatasetLifecycleStore(path).attempt()
    except _MissingDatasetAttempt:
        return False
    except (OSError, ValueError, SharedStorageError, DatasetLifecycleUnavailableError) as exc:
        if strict:
            raise DatasetLifecycleUnavailableError("strict success oracle is unreadable or malformed") from exc
        return False
    from shinobi.snapshots import _validate_group_evidence

    leaves = [leaf for leaf in record.leaves if leaf.step_path == step_path and leaf.outcome == "committed"]
    committed = record.attempt_id == attempt_id and cache_key is not None
    matched = [leaf for leaf in leaves if committed and leaf.cache is not None and leaf.cache.cache_key == cache_key]
    complete = any(participants is None or _validate_group_evidence(leaf, participants) for leaf in matched)
    if strict and participants is not None and leaves and not complete:
        raise DatasetLifecycleUnavailableError("strict group success oracle lacks complete matching participant evidence")
    return complete


class DatasetLifecycle:
    """Mutable controller whose persisted state is an immutable model.

    Leaves of a flat recipe may run concurrently and each amends its own
    entry, so every update is a read-modify-write under one lock.
    """

    record_model = DatasetLifecycleAttempt
    kind = LifecycleFamily.MSV2

    def __init__(self, store: DatasetLifecycleStore, record: DatasetLifecycleAttempt, *, workspace: Path | None = None):
        self.store = store
        self.record = record
        self.workspace = (workspace or record.workspace).resolve()
        self._lock = threading.RLock()

    @property
    def mutation(self) -> bool:
        return self.record.capability == DATASET_MUTATION_CAPABILITY

    @classmethod
    def start(
        cls,
        *,
        workspace: Path,
        attempt_id: str,
        scope: str,
        backends: tuple[str, ...],
        mutation: bool = False,
        store_path: Path | None = None,
    ) -> "DatasetLifecycle":
        """Create one durable lifecycle controller.

        Local dispatch uses the workspace attempt store.  A detached worker
        supplies its per-invocation shared-submission path so retries cannot
        overwrite one another and the final immutable worker record can embed
        the exact evidence it observed.
        """
        reason = f"strict MSv2 {'mutation' if mutation else 'read'} lifecycle planning started"
        event = DatasetLifecycleEvent(phase=DatasetLifecyclePhase.PLANNED, observed_at=time.time(), reason=reason)
        record = DatasetLifecycleAttempt(
            schema_version=2 if mutation else 1,
            attempt_id=attempt_id,
            scope=scope,
            workspace=workspace.resolve(),
            phase=DatasetLifecyclePhase.PLANNED,
            events=(event,),
            backends=backends,
            capability=DATASET_MUTATION_CAPABILITY if mutation else DATASET_READ_CAPABILITY,
            capability_supported=False,
            reason=reason,
        )
        store = DatasetLifecycleStore(store_path or dataset_attempt_path(workspace, attempt_id))
        store.create(record)
        return cls(store, record, workspace=workspace)

    def _publish(self, update: dict[str, Any]) -> None:
        record = self.record.model_copy(update=update)
        # model_copy does not re-run validators; round-trip before publication.
        record = self.record_model.model_validate(record.model_dump())
        self.store.replace(record)
        self.record = record

    def preview(self, phase: DatasetLifecyclePhase, reason: str, **changes: Any) -> DatasetLifecycleAttempt:
        """Return the validated record `transition` would publish, unpublished.

        A detached worker embeds its COMMITTED evidence in the immutable
        attempt record, so that evidence must exist before the record is
        linked -- but persisting it first would claim a commit that a failed
        link never made.  `adopt` publishes the previewed record afterwards.
        """
        outcome = {
            DatasetLifecyclePhase.COMMITTED: "committed",
            DatasetLifecyclePhase.REFUSED: "refused",
            DatasetLifecyclePhase.FAILED: "failed",
        }.get(phase, "pending")
        with self._lock:
            event = DatasetLifecycleEvent(phase=phase, observed_at=time.time(), reason=reason)
            record = self.record.model_copy(
                update={
                    "phase": phase,
                    "events": (*self.record.events, event),
                    "outcome": outcome,
                    "reason": reason,
                    **changes,
                }
            )
            return self.record_model.model_validate(record.model_dump())

    def adopt(self, record: DatasetLifecycleAttempt) -> None:
        """Publish a record previewed from the current one."""

        with self._lock:
            if record.events[: len(self.record.events)] != self.record.events:
                raise ValueError("an adopted dataset lifecycle record must extend the current one")
            self.store.replace(record)
            self.record = record

    def transition(self, phase: DatasetLifecyclePhase, reason: str, **changes: Any) -> None:
        with self._lock:
            self.adopt(self.preview(phase, reason, **changes))

    def amend(self, **changes: Any) -> None:
        """Update evidence without a phase transition (e.g. recovery notes)."""

        with self._lock:
            self._publish(changes)

    def record_leaf(self, leaf: DatasetLeafAttempt) -> None:
        """Insert or replace the entry for ``leaf.step_path``."""

        with self._lock:
            leaves = [existing for existing in self.record.leaves if existing.step_path != leaf.step_path]
            self._publish({"schema_version": 2, "leaves": (*leaves, leaf)})

    def leaf(self, step_path: str) -> DatasetLeafAttempt | None:
        with self._lock:
            return next((leaf for leaf in self.record.leaves if leaf.step_path == step_path), None)


def _model_values(model: BaseModel) -> dict[str, Any]:
    values = {name: getattr(model, name) for name in type(model).model_fields}
    values.update(model.model_extra or {})
    return values


def _file_observation(path: Path) -> DatasetFileObservation:
    try:
        stat = path.lstat()
    except OSError as exc:
        raise DatasetLifecycleUnavailableError(f"cannot observe declared MSv2 member {path}: {type(exc).__name__}: {exc}") from exc
    return DatasetFileObservation(
        path=path,
        device=stat.st_dev,
        inode=stat.st_ino,
        mode=stat.st_mode,
        size=stat.st_size,
        mtime_ns=stat.st_mtime_ns,
        ctime_ns=stat.st_ctime_ns,
    )


def _observe_root(root: Path, workspace: Path) -> DatasetObservation:
    closure = resolve_dataset_closure(root, storage_namespace=workspace)
    if closure.status is not ClosureStatus.VALID or closure.root is None:
        raise DatasetLifecycleUnavailableError(f"contained MSv2 refused: closure revalidation returned {closure.status.value}: {closure.message}")
    external = tuple(resource.path for resource in closure.resources if resource.external_to_root)
    if external:
        raise DatasetLifecycleUnavailableError("contained MSv2 refused: external closure resources are not supported: " + ", ".join(map(str, external)))
    descriptor = inspect_measurement_set_v2(closure.root)
    if descriptor.status is not DatasetStatus.VALID:
        raise DatasetLifecycleUnavailableError(f"contained MSv2 refused: structural validation returned {descriptor.status.value}: {descriptor.message}")
    table_columns: dict[str, tuple[str, ...]] = {}
    supported = {table.value for table in DatasetTable} - {"MAIN"}
    for resource in closure.resources:
        members = supported.intersection(resource.members)
        if members:
            observed = inspect_casa_table(resource.path)
            if observed.status is not DatasetStatus.VALID:
                # Supplemental evidence must not strengthen the frozen dataset
                # profile. Unknown metadata is omitted; applicable writers
                # fail closed when checking their target's postconditions.
                continue
            for member in members:
                table_columns[member] = observed.columns
    paths: set[Path] = set()
    for resource in closure.resources:
        paths.add(resource.path)
        paths.update(resource.path / name for name in resource.table_files)
    files = tuple(_file_observation(path) for path in sorted(paths, key=str))
    return DatasetObservation(root=closure.root, descriptor=descriptor, closure=closure, closure_profile=closure.profile, files=files, table_columns=table_columns)


def observe_dataset(root: Path, workspace: Path) -> DatasetObservation:
    """Observe one contained ordinary MSv2, refusing anything else."""

    return _observe_root(root, workspace.resolve())


def dataset_signature(root: Path, workspace: Path) -> str:
    """:func:`structural_signature` of a freshly observed root."""

    return structural_signature(observe_dataset(root, workspace))


def member_fingerprint(observation: DatasetObservation) -> str:
    """The member-file identity of one observed MSv2 closure.

    Every regular table file's path (relative to the root), size and mtime.
    Directories and inode/ctime are excluded: an exact snapshot restored at
    the same path has new inodes and directory times but, because the clone
    ladder preserves file mtimes, the same fingerprint. See
    :data:`MEMBER_FINGERPRINT_COVERAGE` for what it does not cover.
    """

    import stat

    root = observation.root
    entries = sorted(
        (str(item.path.relative_to(root)) if item.path.is_relative_to(root) else str(item.path), item.size, item.mtime_ns) for item in observation.files if stat.S_ISREG(item.mode)
    )
    blob = {"version": MEMBER_FINGERPRINT_VERSION, "files": entries}
    return hashlib.sha256(json.dumps(blob, sort_keys=True).encode()).hexdigest()


def dataset_identity(root: Path, workspace: Path) -> Any:
    """One observation's `shinobi.snapshots.StateIdentity`."""

    from shinobi.snapshots import StateIdentity

    observation = observe_dataset(root, workspace)
    return StateIdentity(signature=structural_signature(observation), fingerprint=member_fingerprint(observation))


def observe_roots(roots: tuple[Path, ...], workspace: Path) -> tuple[tuple[DatasetObservation, ...], tuple[Path, ...]]:
    """Observe existing roots; report the rest as absent."""

    observations: list[DatasetObservation] = []
    absent: list[Path] = []
    for root in roots:
        if not root.exists() and not root.is_symlink():
            absent.append(root)
        else:
            observations.append(_observe_root(root, workspace))
    return tuple(observations), tuple(absent)


def observe_access_roots(accesses: tuple[ResolvedDatasetAccess, ...], roots: tuple[Path, ...], workspace: Path) -> tuple[tuple[DatasetObservation, ...], tuple[Path, ...]]:
    """Observe under every applicable declaration, without widening authority.

    An external READ grants only the concrete MS root. Another declaration of
    the same root must independently satisfy its own namespace boundary.
    """
    from shinobi.dataset_access import access_storage_namespace

    observations = []
    absent = []
    for root in roots:
        if not root.exists() and not root.is_symlink():
            absent.append(root)
            continue
        namespaces = {access_storage_namespace(access.declaration, root, workspace) for access in accesses if access.root == root}
        if not namespaces:
            namespaces = {workspace.resolve()}
        observed = None
        for namespace in sorted(namespaces, key=str):
            observed = _observe_root(root, namespace)
        observations.append(observed)
    return tuple(observations), tuple(absent)


def _validate_disjoint_roots(roots: tuple[Path, ...], prefix: str) -> None:
    for index, left in enumerate(roots):
        for right in roots[index + 1 :]:
            if left.is_relative_to(right) or right.is_relative_to(left):
                raise DatasetLifecycleUnavailableError(f"{prefix}: dataset roots {left} and {right} are nested")


def _validate_observed_resources(accesses, observations, prefix: str) -> None:
    for observation in observations:
        observed = {resource.path for resource in observation.closure.resources}
        planned = {resource for access in accesses if access.root == observation.root for resource in access.resources}
        if observed != planned:
            raise DatasetLifecycleUnavailableError(f"{prefix}: access plan and closure observation disagree for {observation.root}")


def resolve_lifecycle_snapshot(
    scope: Scope,
    values: BaseModel,
    *,
    workspace: Path,
    validated_steps: dict[int, tuple[BaseModel, bool]] | None = None,
    mutation: bool = False,
) -> DatasetLifecycleSnapshot:
    """Resolve the shared access plan and inspect its contained MSv2 roots.

    Both lifecycles accept pairwise-disjoint contained roots. A mutation
    lifecycle observes a CREATE target as absent.
    """

    if mutation:
        return _resolve_mutation_snapshot(scope, values, workspace=workspace.resolve(), validated_steps=validated_steps)
    workspace = workspace.resolve()
    if isinstance(scope, Recipe):
        plan = plan_recipe_accesses(
            scope,
            values,
            workspace=workspace,
            validated_steps=validated_steps,
            validated_inputs=values,
        )
        accesses = tuple(access for ref in scope.steps for access in plan.accesses.get(ref.name, ()))
    else:
        accesses = resolve_scope_dataset_accesses(scope, _model_values(values), workspace=workspace)
    if not accesses:
        raise DatasetLifecycleUnavailableError("contained MSv2 read refused: no concrete dataset access was resolved")
    if any(access.mode is not DatasetMode.READ for access in accesses):
        modes = ", ".join(sorted({access.mode.value for access in accesses if access.mode is not DatasetMode.READ}))
        raise DatasetLifecycleUnavailableError(f"contained MSv2 read refused: {modes} access requires mutation recovery, which is not available")
    if any(not access.path_known or access.root is None or access.closure_status is not ClosureStatus.VALID for access in accesses):
        raise DatasetLifecycleUnavailableError("contained MSv2 read refused: every access must resolve to a validated local closure")
    roots = tuple(sorted({access.root for access in accesses if access.root is not None}, key=str))
    _validate_disjoint_roots(roots, "contained MSv2 read refused")
    observations, _ = observe_access_roots(accesses, roots, workspace)
    _validate_observed_resources(accesses, observations, "contained MSv2 read refused")
    return DatasetLifecycleSnapshot(accesses=accesses, observations=observations)


def _resolve_mutation_snapshot(
    scope: Scope,
    values: BaseModel,
    *,
    workspace: Path,
    validated_steps: dict[int, tuple[BaseModel, bool]] | None,
) -> DatasetLifecycleSnapshot:
    prefix = "contained MSv2 mutation refused"
    from shinobi._required_cache import clear_pending_create_recoveries

    clear_pending_create_recoveries()
    if isinstance(scope, Recipe):
        plan = plan_recipe_accesses(scope, values, workspace=workspace, validated_steps=validated_steps, validated_inputs=values)
        accesses = tuple(access for ref in scope.steps for access in plan.accesses.get(ref.name, ()))
    else:
        accesses = resolve_scope_dataset_accesses(scope, _model_values(values), workspace=workspace)
    if not accesses:
        raise DatasetLifecycleUnavailableError(f"{prefix}: no concrete dataset access was resolved")
    created = {access.root for access in accesses if access.mode is DatasetMode.CREATE and access.root is not None}
    for access in accesses:
        if not access.path_known or access.root is None:
            raise DatasetLifecycleUnavailableError(f"{prefix}: dataset field {access.field!r} has no path known at the claim boundary")
        if access.closure_status is not ClosureStatus.VALID and access.root not in created:
            raise DatasetLifecycleUnavailableError(f"{prefix}: dataset field {access.field!r} does not resolve to a validated local closure")
    roots = tuple(sorted({access.root for access in accesses if access.root is not None}, key=str))
    _validate_disjoint_roots(roots, prefix)
    # The shared access resolver has already proved exact prior CREATE
    # authority for an existing target. Observe it as present, never absent.
    from shinobi._required_cache import pending_create_recoveries

    pending = pending_create_recoveries(created)
    pending_roots = {root for root, _source, _marker in pending}
    existing = tuple(root for root in roots if (root not in created or root.exists()) and root not in pending_roots)
    observations, _ = observe_access_roots(accesses, existing, workspace)
    created = {root for root in created if not root.exists()}
    _validate_observed_resources(accesses, observations, prefix)
    return DatasetLifecycleSnapshot(accesses=accesses, observations=observations, absent_roots=tuple(sorted(created, key=str)), pending_recoveries=pending)


def _claimed_for(owner: WorkspaceOwner, resource: Path, writes: bool) -> bool:
    """Whether ``owner`` holds ``resource`` at least as strongly as needed.

    Containment counts: a CREATE target is claimed at its root before its
    subtables exist, and a write claim satisfies a read of the same bytes.
    """

    for access in owner.accesses:
        claimed = Path(access.path)
        if (resource == claimed or resource.is_relative_to(claimed)) and (access.writes or not writes):
            return True
    return False


def claim_covers_accesses(owner: WorkspaceOwner, accesses: tuple[ResolvedDatasetAccess, ...]) -> tuple[Path, ...]:
    """Resources ``accesses`` need that ``owner`` does not cover (empty = covered)."""

    return tuple(sorted({resource for access in accesses for resource in access.resources if not _claimed_for(owner, resource, access.requires_exclusive)}, key=str))


def resolve_claimed_leaf_accesses(
    lifecycle: DatasetLifecycle,
    scope: Scope,
    prepared: dict[str, Any],
    *,
    planned_roots: dict[Path, tuple[Path, ...]] | None = None,
) -> tuple[ResolvedDatasetAccess, ...]:
    """Resolve a leaf's current inputs and require coverage by its workflow claim.

    Backend mount planning may reuse already observed closure resources via
    ``planned_roots``. Leaf bookkeeping otherwise resolves the full closure.
    Unannotated leaves still require the enclosing workflow's claim.
    """

    from shinobi.dataset_access import scope_has_dataset_contract

    authority = getattr(lifecycle, "required_cache_authority", None)
    from contextlib import nullcontext

    with authority.activate() if authority is not None else nullcontext():
        accesses = resolve_scope_dataset_accesses(scope, prepared, workspace=lifecycle.workspace, planned_roots=planned_roots) if scope_has_dataset_contract(scope) else ()
    claim = lifecycle.record.claim
    if claim is None:
        raise DatasetLifecycleUnavailableError(f"strict leaf {scope.name!r} has no workflow claim")
    uncovered = claim_covers_accesses(claim, accesses)
    if uncovered:
        raise DatasetLifecycleUnavailableError(f"strict leaf {scope.name!r} needs dataset resources its workflow claim does not cover: {', '.join(map(str, uncovered))}")
    return accesses


# -- strict leaves ---------------------------------------------------------


class LeafMutationError(DatasetLifecycleUnavailableError):
    """A strict leaf's shape cannot receive exact mutation recovery."""


def strict_mutation_targets(scope: Scope, accesses: tuple[ResolvedDatasetAccess, ...]) -> tuple[dict[str, Path], frozenset[str]]:
    """The guarded ``{field: root}`` of one leaf, and which are CREATE targets.

    Refuses the shapes whose predecessor or successor would have no single
    name: a write addressed through a subtable path, several fields writing
    one root, or a writer whose field is not in the shared mutated set (the
    cache key and the snapshotter would then disagree about it).
    """

    from shinobi.steps.schema import mutated_path_fields

    mutated = mutated_path_fields(scope)
    fields: dict[str, Path] = {}
    creates: set[str] = set()
    for access in accesses:
        if not access.writes:
            continue
        assert access.root is not None and access.requested_path is not None
        if access.requested_path != access.root:
            raise LeafMutationError(
                f"strict MSv2 mutation of {scope.name!r} field {access.field!r} addresses {access.requested_path}, not its dataset root {access.root}; "
                "declare the subtable with DatasetAccess.table and pass the MS root"
            )
        if access.mode is DatasetMode.WRITE and access.declaration.field not in mutated:
            raise LeafMutationError(f"strict MSv2 write field {access.field!r} of {scope.name!r} is not an in-place mutation input")
        previous = fields.get(access.field)
        if previous is not None and previous != access.root:
            raise LeafMutationError(f"strict MSv2 field {access.field!r} of {scope.name!r} resolves to two roots")
        fields[access.field] = access.root
        if access.mode is DatasetMode.CREATE:
            creates.add(access.field)
    roots = list(fields.values())
    if len(set(roots)) != len(roots):
        raise LeafMutationError(f"strict MSv2 mutation of {scope.name!r}: several fields write one dataset root; one field per written dataset is supported")
    return fields, frozenset(creates)


def _changed_tables(pre: DatasetObservation, post: DatasetObservation) -> set[str]:
    """Closure members whose own backing files changed between observations."""

    def by_resource(observation: DatasetObservation) -> dict[str, dict[Path, DatasetFileObservation]]:
        grouped: dict[str, dict[Path, DatasetFileObservation]] = {}
        for resource in observation.closure.resources:
            own = {item.path: item for item in observation.files if item.path == resource.path or item.path.parent == resource.path and item.path.name in resource.table_files}
            for member in resource.members:
                grouped[member] = own
        return grouped

    def content(files: dict[Path, DatasetFileObservation]) -> dict[Path, tuple[int, int, int, int]]:
        # ctime is excluded: it also moves for a mere chmod or link change.
        return {path: (item.size, item.mtime_ns, item.inode, item.mode) for path, item in files.items()}

    before, after = by_resource(pre), by_resource(post)
    changed: set[str] = set()
    for member in set(before) | set(after):
        left, right = before.get(member), after.get(member)
        if left is None or right is None or content(left) != content(right):
            changed.add(member)
    return changed


def _present_subtable_rewrites(
    writers: list[ResolvedDatasetAccess],
    before: DatasetObservation | None,
    after: DatasetObservation,
) -> tuple[set[str], set[str]]:
    """Return pre-execution grant targets and members still at the same path.

    The restored predecessor's closure is the authority for this grant, not
    the planning observation. MAIN and opaque members are never targets.
    Column evidence is required for every target; only stable targets gain
    backing-file rewrite permission. Table schema authority stays explicit.
    """
    if before is None or not any(access.declaration.allow_present_subtable_rewrite for access in writers):
        return set(), set()
    supported = {table.value for table in DatasetTable if table is not DatasetTable.MAIN}
    old = {member: resource.path for resource in before.closure.resources for member in resource.members if member in supported}
    new = {member: resource.path for resource in after.closure.resources for member in resource.members}
    return set(old), {member for member, path in old.items() if new.get(member) == path}


def _table_column_issues(
    label: str,
    writers: list[ResolvedDatasetAccess],
    before: DatasetObservation | None,
    after: DatasetObservation,
) -> list[str]:
    """Validate column promises and schema permissions independently per table.

    Missing evidence on a present target is unknown, never an empty schema.
    A present-subtable rewrite grant requires evidence but adds no schema
    authority. Only a genuinely undeclared writer applies to every table.
    """
    issues: list[str] = []
    before_members = {member for resource in before.closure.resources for member in resource.members} if before else set()
    after_members = {member for resource in after.closure.resources for member in resource.members}
    grant_targets, _ = _present_subtable_rewrites(writers, before, after)
    for table in DatasetTable:
        target = table.value
        applicable = [access for access in writers if access.declaration.table is table or access.fallback is DatasetFallback.UNDECLARED]
        declared_create = {
            name for access in applicable if access.declaration.table is table and access.declaration.columns is not None for name in access.declaration.columns.create
        }
        declared_remove = {
            name for access in applicable if access.declaration.table is table and access.declaration.columns is not None for name in access.declaration.columns.remove
        }
        old = before.descriptor.columns if before and table is DatasetTable.MAIN else before.table_columns.get(target) if before else None
        new = after.descriptor.columns if table is DatasetTable.MAIN else after.table_columns.get(target)
        old_present = table is DatasetTable.MAIN and before is not None or target in before_members
        new_present = table is DatasetTable.MAIN or target in after_members
        if (old_present and old is None) or (new_present and new is None):
            if applicable or target in grant_targets:
                issues.append(f"{label}: {target} column metadata evidence is missing")
            continue
        old_columns, new_columns = set(old or ()), set(new or ())
        missing = declared_create - new_columns
        lingering = declared_remove & new_columns
        if missing:
            issues.append(f"{label}: {target} declared created column(s) absent: {', '.join(sorted(missing))}")
        if lingering:
            issues.append(f"{label}: {target} declared removed column(s) still present: {', '.join(sorted(lingering))}")
        # A new dataset has no predecessor schema; table membership changes are
        # checked separately under the existing closure contract.
        if before is None or not (old_present and new_present):
            continue
        added, removed = new_columns - old_columns, old_columns - new_columns
        allow_schema = any(access.declaration.allow_schema_change for access in applicable)
        if (added or removed) and not allow_schema:
            issues.append(
                f"{label}: {target} columns changed without allow_schema_change (added: {', '.join(sorted(added)) or 'none'}; removed: {', '.join(sorted(removed)) or 'none'})"
            )
        elif allow_schema and all(access.declaration.columns is not None and access.fallback is not DatasetFallback.UNDECLARED for access in applicable):
            if added - declared_create:
                issues.append(f"{label}: {target} undeclared column(s) created: {', '.join(sorted(added - declared_create))}")
            if removed - declared_remove:
                issues.append(f"{label}: {target} undeclared column(s) removed: {', '.join(sorted(removed - declared_remove))}")
    return issues


def leaf_postcondition_issues(
    accesses: tuple[ResolvedDatasetAccess, ...],
    pre: dict[Path, DatasetObservation],
    post: dict[Path, DatasetObservation | None],
) -> list[str]:
    """Every way one leaf's observed change exceeds its declared contract.

    Per dataset root: a pure reader must leave the observation identical; a
    CREATE must produce a valid contained MSv2 carrying its declared
    columns; a writer may change row count, schema (columns, subtables,
    closure membership) and MAIN keyword names only where its declarations
    permit, may add/remove only declared columns when its columns are
    known, and may touch only the tables it declares or stable present
    subtables covered by its rewrite grant -- unless it was an undeclared
    whole-dataset writer, for which any table is in scope.

    These are structural checks. Which *cells* a writer changed is not
    observable here, so declared column writes are recorded, not verified.
    """

    issues: list[str] = []
    roots = {access.root for access in accesses if access.root is not None}
    for root in sorted(roots, key=str):
        mine = [access for access in accesses if access.root == root]
        writers = [access for access in mine if access.writes]
        before, after = pre.get(root), post.get(root)
        label = root.name or str(root)
        if not writers:
            if not dataset_observation_matches(before, after):
                issues.append(f"{label}: read-only access changed the dataset")
            continue
        if after is None:
            issues.append(f"{label}: the dataset is absent after the step")
            continue
        creates = [access for access in writers if access.mode is DatasetMode.CREATE]
        issues.extend(_table_column_issues(label, writers, before, after))
        if creates:
            if before is not None:
                issues.append(f"{label}: CREATE target existed before the step")
            continue
        if before is None:
            issues.append(f"{label}: written dataset was absent before the step")
            continue
        allow_rows = any(access.declaration.allow_row_count_change for access in writers)
        allow_schema = any(access.declaration.allow_schema_change for access in writers)
        allow_keywords = any(access.declaration.allow_keyword_change for access in writers)
        allowed_subtables = {name for access in writers for name in access.declaration.allow_subtable_change}
        if not allow_rows and before.descriptor.nrows != after.descriptor.nrows:
            issues.append(f"{label}: MAIN row count changed {before.descriptor.nrows} -> {after.descriptor.nrows} without allow_row_count_change")
        subtables_changed = set(before.descriptor.subtables) ^ set(after.descriptor.subtables)
        if subtables_changed and not allow_schema:
            issues.append(f"{label}: subtable set changed without allow_schema_change")
        before_members = {member: resource.path for resource in before.closure.resources for member in resource.members}
        after_members = {member: resource.path for resource in after.closure.resources for member in resource.members}
        linked_subtables_changed = (set(before_members) ^ set(after_members)) - {"MAIN"}
        before_members = {member: path for member, path in before_members.items() if member not in allowed_subtables}
        after_members = {member: path for member, path in after_members.items() if member not in allowed_subtables}
        if before_members != after_members and not allow_schema:
            issues.append(f"{label}: closure membership changed without allow_schema_change")
        # A subtable is linked by a MAIN keyword of the same name, so that
        # part of a keyword change is the schema change judged above.
        keywords_changed = (set(before.descriptor.keywords) ^ set(after.descriptor.keywords)) - subtables_changed - linked_subtables_changed
        if keywords_changed and not allow_keywords:
            issues.append(f"{label}: MAIN keyword name(s) changed without allow_keyword_change: {', '.join(sorted(keywords_changed))}")
        changed_tables = _changed_tables(before, after)
        opaque_changes = changed_tables - {table.value for table in DatasetTable} - allowed_subtables
        if opaque_changes:
            issues.append(f"{label}: opaque subtable(s) changed without allow_subtable_change: {', '.join(sorted(opaque_changes))}")
        if not any(access.fallback is DatasetFallback.UNDECLARED for access in writers):
            _, stable_grants = _present_subtable_rewrites(writers, before, after)
            declared_tables = {access.declaration.table.value for access in writers} | allowed_subtables | stable_grants
            touched = sorted(changed_tables - declared_tables)
            if touched:
                issues.append(f"{label}: undeclared table(s) changed: {', '.join(touched)} (declared: {', '.join(sorted(declared_tables))})")
    return issues


class StrictLeaf:
    """One strict leaf's observations and records inside a dataset lifecycle.

    Created by dispatch for every leaf that carries a dataset contract. The
    call order is fixed: :meth:`decide_reuse` on a cache hit, otherwise
    :meth:`policy` for a writer's snapshot guard, :meth:`observe_before`
    after any predecessor restore, :meth:`validate` after the tool exits zero,
    :meth:`commit` before success publication, and :meth:`fail` on any other
    ending. Readers receive no mutation or recovery authority.
    """

    def __init__(self, lifecycle: DatasetLifecycle, step_path: str, scope: Scope, prepared: dict[str, Any]):
        self.lifecycle = lifecycle
        self.step_path = step_path
        self.scope = scope
        self.accesses: tuple[ResolvedDatasetAccess, ...] = ()
        self.cache_key: str | None = None
        self.pre: dict[Path, DatasetObservation] = {}
        self.absent: tuple[Path, ...] = ()
        self.cache: DatasetCacheDecision | None = None
        self.mutations: dict[str, DatasetMutationRecord] = {}
        self.auxiliary_mutations: dict[str, AuxiliaryMutationRecord] = {}
        try:
            accesses = resolve_claimed_leaf_accesses(lifecycle, scope, prepared)
        except BaseException as exc:
            try:
                self._record("refused", f"access resolution refused before launch: {type(exc).__name__}: {exc}")
            except BaseException as record_exc:
                exc.add_note(f"recording refused dataset leaf also failed: {type(record_exc).__name__}: {record_exc}")
            raise
        self.accesses = accesses
        self.fields, self.creates = strict_mutation_targets(scope, self.accesses)
        self.dataset_fields = dict(self.fields)
        self.derived = derived_reads(scope, prepared, lifecycle.workspace)
        self.auxiliary = {}
        self.selected_predecessors = {}
        self.selected_identities = {}
        self.derived_before = {}
        for read in self.derived:
            fingerprint = read_fingerprint(read, require=True)
            self.derived_before[read.address.field] = fingerprint
            if read.mutable:
                if read.member != "file" or fingerprint is None:
                    raise DatasetLifecycleUnavailableError("strict derived mutation requires an existing regular file; directory mutation is unsupported")
                self.auxiliary[read.address.field] = read
                self.fields[read.address.field] = read.path
        if self.auxiliary and not lifecycle.mutation:
            raise DatasetLifecycleUnavailableError("auxiliary mutation requires an existing strict mutation lifecycle")
        for read in self.derived:
            if any(read.path == resource or read.path.is_relative_to(resource) or resource.is_relative_to(read.path) for access in self.accesses for resource in access.resources):
                raise DatasetLifecycleUnavailableError("derived reads overlap a strict dataset closure")
        self.addresses = {access.field: access.address for access in self.accesses if access.writes}
        self.addresses.update({field: read.address for field, read in self.auxiliary.items()})
        from shinobi.datasets import executable_dataset_list_fields

        self.list_output_fields = executable_dataset_list_fields(scope.outputs_model)
        from shinobi.datasets import executable_dataset_fields

        output_fields = set(executable_dataset_fields(scope.outputs_model)) | {
            access.field for access in scope.dataset_accesses if access.field in scope.outputs_model.model_fields
        }
        self.output_paths = {
            field: tuple(path for _, path in sorted({access.element_index: access.requested_path for access in self.accesses if access.declaration.field == field}.items()))
            for field in output_fields
        }
        self.roots = tuple(sorted({access.root for access in self.accesses if access.root is not None}, key=str))

    @property
    def writes(self) -> bool:
        return bool(self.fields)

    def policy(self) -> Any:
        from shinobi.snapshots import StrictMutation

        workspace = self.lifecycle.workspace
        return StrictMutation(
            identity=lambda path: dataset_identity(path, workspace),
            create_fields=self.creates,
            profiles=dict.fromkeys(self.auxiliary, "regular-file/v1"),
            predecessors=self.selected_predecessors,
            predecessor_identities=self.selected_identities,
        )

    def select_derived_states(self, journal):
        from shinobi.snapshots import required_predecessor

        identities = []
        for read in self.derived:
            if read.mutable:
                state, identity = required_predecessor(journal, self.step_path, read)
                self.selected_predecessors[read.address.field] = state
                self.selected_identities[read.address.field] = identity
                physical = ["file", identity.fingerprint]
            else:
                physical = read_fingerprint(read, require=True)
            identities.append([read.address.model_dump(mode="json"), str(read.path), physical])
        return identities

    def coverage(self, input_keys: dict[str, Any] | None) -> tuple[str, ...]:
        """How each dataset field entered the cache key -- stated, not implied."""

        from shinobi.steps.schema import mutated_path_fields

        mutated = mutated_path_fields(self.scope)
        keys = input_keys or {}
        lines = []
        for access in self.accesses:
            if access.declaration.field in mutated or access.mode is DatasetMode.CREATE:
                lines.append(
                    f"{access.field}: {access.mode.value} target; path string only (content excluded from the key), "
                    "its state tracked by the snapshot journal with a structural signature"
                )
            elif access.declaration.field in keys:
                lines.append(f"{access.field}: wired; identified by producer lineage {keys[access.declaration.field]}")
            else:
                lines.append(f"{access.field}: unwired boundary; path plus per-file (relative path, mtime_ns, size) fingerprint")
        return tuple(dict.fromkeys(lines))

    def decide_reuse(self, cache_key: str, input_keys: dict[str, Any] | None, journal: Any) -> bool:
        """Accept or reject a skip-cache hit, recording which and why."""

        from shinobi.snapshots import state_name, strict_reuse_issue

        self.cache_key = cache_key
        problems = []
        for field, root in sorted(self.fields.items()):
            try:
                live = profile_identity(root, "regular-file/v1") if field in self.auxiliary else dataset_identity(root, self.lifecycle.workspace)
            except DatasetLifecycleUnavailableError as exc:
                problems.append(f"{field}: {exc}")
                continue
            issue = strict_reuse_issue(journal, root, state_name(cache_key, self.addresses[field].field, self.addresses[field].element_index), live)
            if issue is not None:
                problems.append(f"{field}: {issue}")
        accepted = not problems
        self.cache = DatasetCacheDecision(
            decision="hit" if accepted else "rejected-hit",
            cache_key=cache_key,
            identity="skip-cache key: tool identity, effective parameters and upstream provenance",
            dataset_coverage=self.coverage(input_keys),
            reason=("skip-cache hit; the journal vouches for every written dataset" if self.writes else "skip-cache hit; reader inputs match under the workflow read claim")
            if accepted
            else "; ".join(problems),
        )
        self._record("reused" if accepted else "pending", self.cache.reason)
        return accepted

    def decide_run(self, cache_key: str | None, input_keys: dict[str, Any] | None, *, cacheable: bool, automatic: bool = False) -> None:
        self.cache_key = cache_key
        if self.cache is not None and self.cache.decision == "rejected-hit":
            return
        reason = "no reusable entry for this key" if cacheable else "caching is disabled for this step"
        if automatic:
            reason += " (caching enabled automatically: a strict writer's states are named by cache key)"
        self.cache = DatasetCacheDecision(
            decision="miss" if cacheable else "disabled",
            cache_key=cache_key,
            identity="skip-cache key: tool identity, effective parameters and upstream provenance" if cacheable else "none",
            dataset_coverage=self.coverage(input_keys),
            reason=reason,
        )

    def observe_before(self, guard: Any | None) -> None:
        """The predecessor, observed after any restore and before launch."""

        from shinobi.snapshots import state_name

        observations, absent = observe_access_roots(self.accesses, self.roots, self.lifecycle.workspace)
        self.pre = {observation.root: observation for observation in observations}
        self.absent = absent
        unexpected = sorted(set(absent) - {self.fields[field] for field in self.creates}, key=str)
        if unexpected:
            raise DatasetLifecycleUnavailableError(f"strict leaf {self.step_path!r}: dataset(s) absent before launch: {', '.join(map(str, unexpected))}")
        plans = {plan.field: plan for plan in guard.plans} if guard is not None else {}
        for field, root in sorted(self.dataset_fields.items()):
            plan = plans.get(field)
            required = plan.required if plan is not None else None
            before = self.pre.get(root)
            assert self.cache_key is not None
            self.mutations[field] = DatasetMutationRecord(
                field=field,
                element_index=self.addresses[field].element_index,
                mode=DatasetMode.CREATE if field in self.creates else DatasetMode.WRITE,
                root=root,
                predecessor_state=required,
                predecessor_signature=structural_signature(before) if before is not None else None,
                predecessor_fingerprint=member_fingerprint(before) if before is not None else None,
                predecessor_snapshot=guard.journal.snapshot_dir(required) if guard is not None and required is not None else None,
                successor_state=state_name(self.cache_key, self.addresses[field].field, self.addresses[field].element_index),
            )
        for field, read in self.auxiliary.items():
            plan = plans[field]
            identity = profile_identity(read.path, "regular-file/v1")
            self.auxiliary_mutations[field] = AuxiliaryMutationRecord(
                address=read.address,
                path=read.path,
                predecessor_state=plan.required,
                predecessor_signature=identity.signature,
                predecessor_fingerprint=identity.fingerprint,
                predecessor_snapshot=guard.journal.snapshot_dir(plan.required),
                successor_state=state_name(self.cache_key, read.address.field),
            )
        self._record("pending", "predecessor observed under the workflow claim")

    def output_path_issues(self, outputs: BaseModel | None) -> tuple[str, ...]:
        """Bind returned and cached dataset outputs to the resolved claim."""

        if outputs is None:
            return ("missing declared dataset output model",) if self.output_paths else ()
        issues = []
        for field, original in self.output_paths.items():
            actual = getattr(outputs, field)
            values = actual if field in self.list_output_fields else (actual,)
            canonical = tuple((path if path.is_absolute() else self.lifecycle.workspace / path).resolve() for path in (values or ()) if path is not None)
            if original != canonical or (field in self.list_output_fields and not original and actual is not None):
                rule = "list output must preserve exact ordered input roots" if field in self.list_output_fields else "dataset output must preserve its claimed path"
                issues.append(f"{field}: {rule}")
        return tuple(issues)

    def validate_output_paths(self, outputs: BaseModel | None) -> None:
        from shinobi.exceptions import DatasetLifecycleViolationError

        issues = self.output_path_issues(outputs)
        if issues:
            raise DatasetLifecycleViolationError("; ".join(issues))

    def validate(self, guard: Any | None, outputs: BaseModel | None = None) -> None:
        """Declared postconditions; hands successor signatures to the guard."""

        from shinobi.exceptions import DatasetLifecycleViolationError

        post: dict[Path, DatasetObservation | None] = {}
        failures: list[str] = []
        for root in self.roots:
            if not root.exists() and not root.is_symlink():
                post[root] = None
                continue
            try:
                observations, _ = observe_access_roots(self.accesses, (root,), self.lifecycle.workspace)
                post[root] = observations[0]
            except DatasetLifecycleUnavailableError as exc:
                failures.append(f"{root.name or root}: {exc}")
                post[root] = None
        # A root that exists but cannot be observed is reported once, by
        # its observation failure, not again as "absent".
        unobservable = {root for root in self.roots if post[root] is None and (root.exists() or root.is_symlink())}
        judged = tuple(access for access in self.accesses if access.root not in unobservable)
        issues = failures + leaf_postcondition_issues(judged, self.pre, post)
        issues.extend(self.output_path_issues(outputs))
        observed = tuple(observation for observation in post.values() if observation is not None)
        if issues:
            reason = "postcondition failed: " + "; ".join(issues)
            self._record("failed", reason, post=observed)
            raise DatasetLifecycleViolationError(f"strict MSv2 step {self.step_path!r} broke its declared contract: " + "; ".join(issues))
        for field, root in self.dataset_fields.items():
            observation = post[root]
            assert observation is not None
            from shinobi.snapshots import StateIdentity

            identity = StateIdentity(signature=structural_signature(observation), fingerprint=member_fingerprint(observation))
            if guard is not None:
                guard.successor_identities[field] = identity
            record = self.mutations[field]
            self.mutations[field] = record.model_copy(
                update={
                    "successor_signature": identity.signature,
                    "successor_fingerprint": identity.fingerprint,
                    "successor_snapshot": guard.journal.snapshot_dir(record.successor_state) if guard is not None else None,
                }
            )
        for read in self.derived:
            if read.mutable:
                identity = profile_identity(read.path, "regular-file/v1")
                guard.successor_identities[read.address.field] = identity
                record = self.auxiliary_mutations[read.address.field]
                self.auxiliary_mutations[read.address.field] = record.model_copy(
                    update={
                        "successor_signature": identity.signature,
                        "successor_fingerprint": identity.fingerprint,
                        "successor_snapshot": guard.journal.snapshot_dir(record.successor_state),
                    }
                )
            elif read_fingerprint(read, require=True) != self.derived_before[read.address.field]:
                raise DatasetLifecycleViolationError(f"read-only derived dependency changed during execution: {read.path}")
        self._post = observed
        self._record("validated", "declared postconditions hold", post=observed)

    def commit(self) -> None:
        for field, record in self.auxiliary_mutations.items():
            self.auxiliary_mutations[field] = record.model_copy(update={"outcome": DatasetMutationOutcome.COMMITTED})
        for field, record in self.mutations.items():
            self.mutations[field] = record.model_copy(update={"outcome": DatasetMutationOutcome.COMMITTED})
        reason = (
            "successor snapshotted and journalled; this record is the success oracle"
            if self.writes
            else "declared read postconditions hold; this record precedes success publication"
        )
        self._record("committed", reason, post=getattr(self, "_post", ()))

    def fail(self, guard: Any | None, reason: str, *, refused: bool = False) -> None:
        plans = {plan.field: plan for plan in guard.plans} if guard is not None else {}
        for field, record in self.mutations.items():
            plan = plans.get(field)
            outcome = DatasetMutationOutcome.REFUSED if refused else DatasetMutationOutcome(plan.outcome) if plan is not None and plan.outcome != "pending" else record.outcome
            restored = {
                DatasetMutationOutcome.ROLLED_BACK: record.predecessor_state,
                DatasetMutationOutcome.PRE_RUN_RESTORED: plan.pre_run_head if plan is not None else None,
            }.get(outcome)
            self.mutations[field] = record.model_copy(update={"outcome": outcome, "restored_state": restored})
        for field, record in self.auxiliary_mutations.items():
            plan = plans.get(field)
            outcome = DatasetMutationOutcome.REFUSED if refused else DatasetMutationOutcome(plan.outcome) if plan is not None and plan.outcome != "pending" else record.outcome
            self.auxiliary_mutations[field] = record.model_copy(
                update={
                    "outcome": outcome,
                    "restored_state": record.predecessor_state
                    if outcome is DatasetMutationOutcome.ROLLED_BACK
                    else plan.pre_run_head
                    if plan is not None and outcome is DatasetMutationOutcome.PRE_RUN_RESTORED
                    else None,
                }
            )
        self._record("refused" if refused else "failed", reason, post=getattr(self, "_post", ()))

    def _record(self, outcome: str, reason: str, *, post: tuple[DatasetObservation, ...] = ()) -> None:
        self.lifecycle.record_leaf(
            DatasetLeafAttempt(
                step_path=self.step_path,
                accesses=self.accesses,
                cache=self.cache,
                pre_observations=tuple(self.pre.values()),
                absent_before=self.absent,
                post_observations=post,
                mutations=tuple(self.mutations[field] for field in sorted(self.mutations)),
                auxiliary_mutations=tuple(self.auxiliary_mutations[field] for field in sorted(self.auxiliary_mutations)),
                outcome=outcome,  # type: ignore[arg-type]
                reason=reason,
            )
        )


def overwrite_created_datasets(
    scope: Scope,
    values: BaseModel,
    steps: tuple[str, ...],
    *,
    workspace: Path,
    cache_dir: str,
    run_id: str,
) -> tuple[DatasetOverwrite, ...]:
    """Delete the existing CREATE targets of ``steps`` and invalidate downstream.

    A strict ``create`` may reuse a verified cache hit, but cannot execute
    against an existing target. This is the explicit regeneration path: for
    each named step, its existing targets are deleted under a short
    exclusive claim of their own, and the skip-cache entries of the step and
    everything downstream of it -- wiring, ``after`` and access-hazard edges
    alike -- are removed, so nothing reuses a product derived from the
    deleted dataset. The workflow's own lifecycle then plans from scratch
    and acquires its normal claim; a target recreated by someone else in
    between is refused by that planning, not overwritten.

    Only a CASA table (a directory with ``table.dat``) is deleted, and never
    one that is a symlink or contains the workspace or the cache directory:
    the path comes from a parameter, and a mistyped one must fail rather
    than remove something that is not the product. An interrupted strict
    mutation on the target is reconciled first, and the target's journal
    history is dropped because it describes a dataset that no longer
    exists; its snapshots stay on disk for ``stimela-ninja cache evict``.
    """

    import os
    import shutil
    import stat

    from shinobi.cache import get_cache_manifest
    from shinobi.ownership import acquire_workspace, ownership_workspace
    from shinobi.snapshots import TRASH_SUFFIX, chain_id, get_journal, reconcile

    workspace = workspace.resolve()
    requested = tuple(dict.fromkeys(steps))
    if isinstance(scope, Recipe):
        names = [ref.name for ref in scope.steps]
        unknown = sorted(set(requested) - set(names))
        if unknown:
            raise DatasetLifecycleUnavailableError(f"overwrite names unknown step(s) of {scope.name!r}: {', '.join(unknown)} (steps: {', '.join(names)})")
        try:
            plan = plan_recipe_accesses(scope, values, workspace=workspace, validated_inputs=values, overwrite_steps=frozenset(requested))
        except DatasetAccessError as exc:
            raise DatasetLifecycleUnavailableError(f"overwrite refused: {exc}") from exc
        per_step = {name: plan.accesses.get(name, ()) for name in requested}
        dependents = plan.graph.dependents
        index = {name: position for position, name in enumerate(names)}
    else:
        if requested != (scope.name,):
            raise DatasetLifecycleUnavailableError(f"overwrite names unknown step(s) {', '.join(requested)}; this target is the single step {scope.name!r}")
        try:
            per_step = {scope.name: resolve_scope_dataset_accesses(scope, _model_values(values), workspace=workspace, allow_existing_create=True)}
        except DatasetAccessError as exc:
            raise DatasetLifecycleUnavailableError(f"overwrite refused: {exc}") from exc
        dependents, index, names = [set()], {scope.name: 0}, [scope.name]

    targets: list[tuple[str, ResolvedDatasetAccess]] = []
    for name in requested:
        creates = [access for access in per_step[name] if access.mode is DatasetMode.CREATE and access.requested_path is not None]
        if not creates:
            raise DatasetLifecycleUnavailableError(f"overwrite names step {name!r}, which creates no strict MeasurementSetV2 at a known path")
        targets.extend((name, access) for access in creates)

    cache_root = Path(cache_dir).resolve()

    def deletable(name: str, path: Path) -> bool:
        """Whether ``path`` exists and may be deleted; refuse if it must not be.

        ``lstat`` rather than ``stat``: whatever occupies the final
        component now is what ``os.rename`` would move.
        """
        try:
            mode = os.lstat(path).st_mode
        except FileNotFoundError:
            return False
        if stat.S_ISLNK(mode):
            raise DatasetLifecycleUnavailableError(f"overwrite refused for step {name!r}: {path} is a symlink; remove or replace it yourself")
        if workspace.is_relative_to(path) or cache_root.is_relative_to(path):
            raise DatasetLifecycleUnavailableError(f"overwrite refused for step {name!r}: {path} contains the workspace or the cache directory")
        if not stat.S_ISDIR(mode) or not (path / "table.dat").is_file():
            raise DatasetLifecycleUnavailableError(f"overwrite refused for step {name!r}: {path} is not a CASA table; delete it yourself if it is meant to go")
        return True

    # Checked now to fail before taking any claim, and again under it: the
    # path may change in between, and reconciliation under the claim may
    # itself move a quarantined tree back into place.
    for name, access in targets:
        assert access.requested_path is not None
        deletable(name, access.requested_path)

    downstream: set[int] = set()
    frontier = [index[name] for name in requested]
    while frontier:
        current = frontier.pop()
        if current in downstream:
            continue
        downstream.add(current)
        frontier.extend(dependents[current])
    prefix = f"{scope.name}." if isinstance(scope, Recipe) else ""
    invalidated = tuple(f"{prefix}{names[position]}" if prefix else names[position] for position in sorted(downstream))

    paths = [access.requested_path for _name, access in targets if access.requested_path is not None]
    lease = acquire_workspace(ownership_workspace(workspace, paths), f"{run_id}-overwrite", kind="local", accesses=[(path, True) for path in paths])
    records: list[DatasetOverwrite] = []
    try:
        manifest = get_cache_manifest(cache_dir)
        reconcile(cache_dir, manifest, paths=set(paths))
        journal = get_journal(cache_dir)
        for name, access in targets:
            assert access.requested_path is not None
            deletable(name, access.requested_path)
        for name, access in targets:
            path = access.requested_path
            assert path is not None
            existed = deletable(name, path)
            if existed:
                aside = path.with_name(path.name + TRASH_SUFFIX + run_id + "-overwrite")
                if aside.exists():
                    shutil.rmtree(aside)
                os.rename(path, aside)
                # rmtree refuses a symlink, so even a swap after the check
                # above cannot turn this into deleting a link's target.
                shutil.rmtree(aside)
            journal.update_chain(chain_id(path), lambda _chain: None)
            records.append(DatasetOverwrite(step=name, field=access.field, path=path, existed=existed, invalidated=invalidated))
        manifest.remove(set(invalidated))
    finally:
        lease.release()
    return tuple(records)


def claim_covers_snapshot(owner: WorkspaceOwner, snapshot: DatasetLifecycleSnapshot) -> bool:
    """Whether the claim covers every resource at the required strength."""

    return not claim_covers_accesses(owner, snapshot.accesses)


def pending_dataset_recovery(cache_dir: str, snapshot: DatasetLifecycleSnapshot) -> tuple[Path, ...]:
    """Dataset resources carrying an unresolved mutation marker.

    Reconciliation can restore or delete the live path.  A contained reader
    holds only a shared read claim over its closure, so it must never perform
    that recovery itself; it refuses until an exclusive writer or an operator
    reconciles the marker.
    """

    from shinobi.snapshots import get_journal
    from shinobi.steps.schema import paths_overlap

    resources = {resource for access in snapshot.accesses for resource in access.resources}
    pending = {
        Path(chain.path)
        for chain in get_journal(cache_dir).all_chains().values()
        if chain.marker is not None and any(paths_overlap(Path(chain.path), resource) for resource in resources)
    }
    return tuple(sorted(pending, key=str))


__all__ = [
    "DATASET_MUTATION_CAPABILITY",
    "DATASET_READ_CAPABILITY",
    "STRUCTURAL_SIGNATURE_COVERAGE",
    "STRUCTURAL_SIGNATURE_VERSION",
    "DatasetCacheDecision",
    "DatasetFileObservation",
    "DatasetLeafAttempt",
    "DatasetLifecycle",
    "DatasetLifecycleAttempt",
    "DatasetLifecycleEvent",
    "DatasetLifecyclePhase",
    "DatasetLifecycleSnapshot",
    "DatasetLifecycleStore",
    "DatasetMutationOutcome",
    "DatasetMutationRecord",
    "DatasetObservation",
    "DatasetOverwrite",
    "LeafMutationError",
    "MEMBER_FINGERPRINT_COVERAGE",
    "MEMBER_FINGERPRINT_VERSION",
    "StrictLeaf",
    "claim_covers_accesses",
    "claim_covers_snapshot",
    "dataset_attempt_path",
    "dataset_identity",
    "dataset_observation_matches",
    "dataset_snapshot_matches",
    "dataset_signature",
    "leaf_postcondition_issues",
    "member_fingerprint",
    "mutation_committed",
    "observe_dataset",
    "observe_roots",
    "overwrite_created_datasets",
    "pending_dataset_recovery",
    "read_dataset_attempt",
    "resolve_lifecycle_snapshot",
    "resolve_claimed_leaf_accesses",
    "strict_mutation_targets",
    "structural_signature",
]
