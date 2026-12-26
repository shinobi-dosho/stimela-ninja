"""Short-lived compute worker for frozen shared-storage submissions.

Each invocation executes exactly one declared step.  It never reconstructs a
recipe from mutable user source: schemas and wiring come from ``bundle.json``
and pystep code is imported only from the source snapshot staged beside it.
Strict dataset leaves additionally re-resolve the frozen shared-storage plan,
observe and recover on the compute node, and embed terminal lifecycle evidence
in the immutable attempt record before ownership can be released.

The plan's `engine` says who starts the steps. For ``slurm-worker`` the
scheduler's records are the evidence that they have stopped. For ``worker``
another engine runs exported commands (`shinobi.offload.commands`) and the
evidence is `run_lock`: every step command, and the tool it starts, holds it
shared while it runs, and the finalizer settles the run only while holding it
exclusively.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import logging
import os
import platform
import shlex
import sys
import threading
import time
import traceback
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal
from uuid import UUID, uuid5

from pydantic import Field, model_serializer, model_validator

from shinobi import __version__
from shinobi._lifecycle_route import LifecycleFamily
from shinobi.backends._stream import TeardownIncomplete, children_inherit, install_signal_handlers
from shinobi.backends.container import _DOCKER_LIKE
from shinobi.backends.slurm_script import SLURM_ACTIVE_STATES, SLURM_FAILED_STATES, is_slurm_job_id, safe_slurm_name, slurm_state_name
from shinobi.cache import ExecutionIdentity, get_cache_manifest, resolve_input_keys
from shinobi.config import AppConfig
from shinobi.dataset_access import DatasetFallback, ResolvedDatasetAccess
from shinobi.dataset_backends import (
    DatasetBackendCapability,
    DatasetBackendStatus,
    SharedStorageQualification,
    load_shared_storage_qualification,
    worker_dataset_backend_capability,
)
from shinobi.fits_access import ResolvedFITSAccess
from shinobi.fits_lifecycle import FITSBackendCapability, FITSSnapshot, worker_fits_backend_capability
from shinobi.dataset_lifecycle import DatasetLifecycleSnapshot
from shinobi.offload._codec import BundleError, WireModel, unpack
from shinobi.offload.bundle import FrozenStep, RecipeBundle, Submission, write_new
from shinobi.offload.code import source_tree_digest
from shinobi.offload.records import AttemptRecord, attempt_record_version, lifecycle_fields
from shinobi.ownership import WorkspaceAccess
from shinobi.provenance import RunManifest, build_manifest
from shinobi.results import StepResult
from shinobi.snapshots import faults, mutation_paths, reconcile, singleton_boundary_fields
from shinobi.storage import SharedFileLock, SharedLockMissingError, SharedStorageError, lock_held, read_regular_file
from shinobi.steps.dispatch import _dispatch, _prepare_inputs
from shinobi.steps.loops import passthrough_result, should_skip
from shinobi.steps.pyfunc import PystepCallable, _make_adapter
from shinobi.steps.schema import InputRef, OutputRef, Scope, StepRef, declared_output_dirs

if TYPE_CHECKING:
    from shinobi.offload.tracking import RunState

logger = logging.getLogger(__name__)


class PlannedAttempt(WireModel):
    """Immutable invocation-zero identity and namespace for later retries."""

    step_path: str
    attempt_id: UUID


class AttemptInvocation(WireModel):
    """The distinct identity selected for one scheduler invocation."""

    schema_version: Literal[1] = 1
    planned_attempt_id: UUID
    attempt_id: UUID
    restart_count: int


class WorkerEnvironment(WireModel):
    python: str
    source: str
    source_digest: str
    shinobi_version: str = __version__
    python_version: str
    platform: str
    distributions_digest: str | None = None


class DatasetStepPlan(WireModel):
    """Frozen dataset accesses assigned to one declared worker leaf."""

    step_path: str
    accesses: tuple[ResolvedDatasetAccess, ...]


class DatasetWorkerPlan(WireModel):
    """Compute-side lifecycle contract for one shared-storage workflow."""

    route: ClassVar[LifecycleFamily] = LifecycleFamily.MSV2
    schema_version: Literal[1] = 1
    storage_namespace: str
    qualification: SharedStorageQualification
    qualification_path: str
    qualification_digest: str
    mutation: bool
    capability: DatasetBackendCapability
    tool_capabilities: tuple[DatasetBackendCapability, ...]
    initial_snapshot: DatasetLifecycleSnapshot
    steps: tuple[DatasetStepPlan, ...]
    cache_dir: str

    @model_validator(mode="after")
    def _consistent(self) -> "DatasetWorkerPlan":
        namespace = Path(self.storage_namespace)
        if not namespace.is_absolute():
            raise BundleError("a dataset worker plan needs an absolute shared-storage namespace")
        root = self.qualification.storage_root.resolve()
        qualification_path = Path(self.qualification_path)
        cache_dir = Path(self.cache_dir)
        for label, path in (
            ("storage namespace", namespace),
            ("qualification file", qualification_path),
            ("cache directory", cache_dir),
        ):
            if not path.is_absolute() or (path.resolve() != root and not path.resolve().is_relative_to(root)):
                raise BundleError(f"dataset worker {label} {path} is outside qualified shared-storage root {root}")
        if len(self.qualification_digest) != 64 or any(character not in "0123456789abcdef" for character in self.qualification_digest):
            raise BundleError("dataset worker qualification digest is not a lowercase sha256")
        capability_fn = worker_fits_backend_capability if self.route is LifecycleFamily.FITS else worker_dataset_backend_capability
        expected_capability = capability_fn(mutation=self.mutation, qualification=self.qualification)
        expected = expected_capability.lifecycle
        if self.capability != expected_capability or self.capability.lifecycle != expected:
            raise BundleError("dataset worker plan has no tested compute-side lifecycle capability")
        if any(capability.lifecycle != expected or capability.status is not DatasetBackendStatus.TESTED for capability in self.tool_capabilities):
            raise BundleError("dataset worker plan contains an untested tool-backend route")
        if len(self.tool_capabilities) != len(self.steps):
            raise BundleError("worker needs one tool capability per frozen step")
        names = [step.step_path for step in self.steps]
        if len(names) != len(set(names)):
            raise BundleError("dataset worker plan repeats a logical step")
        planned = tuple(access for step in self.steps for access in step.accesses)
        if planned != self.initial_snapshot.accesses:
            raise BundleError("per-step dataset accesses disagree with the frozen workflow snapshot")
        outside = sorted(
            {
                path.resolve()
                for access in planned
                for path in ((access.root,) if access.root is not None else ()) + access.resources
                if path.resolve() != root and not path.resolve().is_relative_to(root)
            },
            key=str,
        )
        if outside:
            raise BundleError("dataset worker plan contains paths outside qualified shared storage: " + ", ".join(map(str, outside)))
        return self

    def step(self, step_path: str) -> DatasetStepPlan:
        try:
            return next(item for item in self.steps if item.step_path == step_path)
        except StopIteration as exc:
            raise BundleError(f"step {step_path!r} is not in the dataset worker plan") from exc


class FITSStepPlan(WireModel):
    step_path: str
    accesses: tuple[ResolvedFITSAccess, ...]


class FITSWorkerPlan(DatasetWorkerPlan):
    """FITS-specific transport sharing qualification and identity checks."""

    route: ClassVar[LifecycleFamily] = LifecycleFamily.FITS
    capability: FITSBackendCapability
    tool_capabilities: tuple[FITSBackendCapability, ...]
    initial_snapshot: FITSSnapshot
    steps: tuple[FITSStepPlan, ...]


# Who starts a submission's step commands: the compiled Slurm jobs, or an
# engine given the exported commands.
WorkerEngine = Literal["slurm-worker", "worker"]


class ExecutionPlan(WireModel):
    schema_version: Literal[1, 2, 3] = 1
    workflow_id: UUID
    bundle_digest: str
    worker: WorkerEnvironment
    attempts: tuple[PlannedAttempt, ...]
    ownership_required: bool = False
    ownership_workspace: str | None = None
    ownership_registry: str | None = None
    accesses: tuple[WorkspaceAccess, ...] = ()
    execution_blocked_reason: str | None = None
    dataset_lifecycle: DatasetWorkerPlan | None = None
    fits_lifecycle: FITSWorkerPlan | None = None
    product_candidates: dict[str, dict[str, tuple[str, ...]]] = Field(default_factory=dict)
    engine: WorkerEngine = "slurm-worker"
    # Each step's predecessors, inferred ones included, for the step command
    # to check. Slurm enforces them itself, so its plans record none.
    dependencies: dict[str, tuple[str, ...]] = Field(default_factory=dict)

    @model_serializer(mode="wrap")
    def _omit_empty_product_candidates(self, serializer):
        data = serializer(self)
        if self.fits_lifecycle is None:
            data.pop("fits_lifecycle", None)
        if not self.product_candidates:
            data.pop("product_candidates", None)
        if self.engine == "slurm-worker":
            data.pop("engine", None)
            data.pop("dependencies", None)
        return data

    @model_validator(mode="after")
    def _engine_contract(self) -> "ExecutionPlan":
        if self.engine == "slurm-worker":
            if self.dependencies:
                raise BundleError("a Slurm execution plan leaves its dependencies to the scheduler")
            return self
        if self.lifecycle is not None:
            raise BundleError("a dataset worker lifecycle requires the Slurm worker route")
        planned = {attempt.step_path for attempt in self.attempts}
        if self.dependencies.keys() != planned or any(not planned.issuperset(parents) or step in parents for step, parents in self.dependencies.items()):
            raise BundleError("execution-plan dependencies disagree with its planned steps")
        return self

    @model_validator(mode="after")
    def _dataset_contract(self) -> "ExecutionPlan":
        if self.dataset_lifecycle is not None and self.fits_lifecycle is not None:
            raise BundleError("MS and FITS authoritative lifecycles are mutually exclusive")
        expected = 3 if self.fits_lifecycle is not None else 2 if self.dataset_lifecycle is not None else 1
        if self.schema_version != expected:
            raise BundleError("lifecycle evidence requires matching execution-plan version")
        if self.lifecycle is not None:
            if self.execution_blocked_reason is not None:
                raise BundleError("an executable dataset worker plan cannot also be marked blocked")
            if not self.ownership_required:
                raise BundleError("dataset worker lifecycle requires durable workflow ownership")
            root = self.lifecycle.qualification.storage_root.resolve()
            paths = [self.ownership_workspace, self.ownership_registry, *(access.path for access in self.accesses)]
            if any(raw is None or not Path(raw).is_absolute() or not Path(raw).resolve().is_relative_to(root) for raw in paths):
                raise BundleError("worker ownership/access paths are outside qualified storage")
        return self

    @property
    def lifecycle(self):
        return self.fits_lifecycle or self.dataset_lifecycle

    def attempt(self, step_path: str) -> PlannedAttempt:
        try:
            return next(item for item in self.attempts if item.step_path == step_path)
        except StopIteration as exc:
            raise BundleError(f"step {step_path!r} is not in the execution plan") from exc


class SubmittedJob(WireModel):
    schema_version: Literal[1] = 1
    workflow_id: UUID
    bundle_digest: str
    step_path: str
    # The immutable planned identity. A requeued invocation publishes its
    # derived identity below attempts/<this id>/restart-*.json.
    attempt_id: UUID
    job_id: str


class SubmissionClaim(WireModel):
    """One-shot proof that scheduler handoff has begun for this workflow."""

    schema_version: Literal[1] = 1
    workflow_id: UUID
    bundle_digest: str


class SubmittedFinalizer(WireModel):
    schema_version: Literal[1] = 1
    workflow_id: UUID
    bundle_digest: str
    job_id: str


class WorkerHandleRecord(WireModel):
    schema_version: Literal[1] = 1
    engine: Literal["slurm-worker"] = "slurm-worker"
    recipe: str
    submission: str
    jobs: dict[str, str]
    finalizer: str | None = None


class WorkerPointer(WireModel):
    """The discoverable pointer to a worker submission, published at
    `tracking.pointer_path(<workspace>, workflow_id)` before the first
    `sbatch`, or before exported commands are returned, so `stimela-ninja runs` lists
    the submission even if the submitter dies part-way.

    It names the submission and nothing more: state always comes from the
    submission's own records (`worker_status`). `jobs` is always empty; it
    is present only so an older `stimela-ninja status <pointer>`, which indexes
    `jobs` for every `slurm-worker` handle, does not fail on it.
    """

    schema_version: Literal[1] = 1
    engine: WorkerEngine = "slurm-worker"
    workflow_id: UUID
    recipe: str
    submission: str
    launched_at: float = Field(default_factory=time.time)
    jobs: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _checked(self) -> "WorkerPointer":
        if not Path(self.submission).is_absolute():
            raise ValueError("a worker pointer's submission must be an absolute path")
        if self.jobs:
            raise ValueError("a worker pointer records no jobs; they live in the submission")
        return self


def _worker_argv(worker: WorkerEnvironment, command: str, submission_dir: Path) -> list[str]:
    return ["env", f"PYTHONPATH={worker.source}", worker.python, "-m", "shinobi.offload.worker", command, "--submission", str(submission_dir)]


def step_argv(worker: WorkerEnvironment, submission_dir: Path, attempt: PlannedAttempt) -> list[str]:
    """The exec-form argv that executes one planned step with the staged
    worker: what a compiled Slurm job runs, and what another engine is given.
    """
    return [*_worker_argv(worker, "run", submission_dir), "--step", attempt.step_path, "--attempt-id", str(attempt.attempt_id)]


def finalizer_argv(worker: WorkerEnvironment, submission_dir: Path) -> list[str]:
    """The exec-form argv that finalizes `submission_dir` with its staged
    worker: the command the detached finalizer job runs, and the one
    `worker_status` suggests when no finalization has been published. One
    definition, so the two cannot drift.
    """
    return _worker_argv(worker, "finalize", submission_dir)


def checked_job_records(jobs: Iterable[SubmittedJob], *, workflow_id: UUID, bundle_digest: str, attempts: Iterable[PlannedAttempt]) -> dict[str, SubmittedJob]:
    """Accepted-job records keyed by planned step, after checking each one
    belongs to this workflow: its identity, at most one record per step, no
    unplanned step, the planned attempt id, and a plain numeric Slurm job
    id. Raises `ValueError` on the first record that fails.

    Shared by ownership reconciliation and `worker_status`, which read the
    same `jobs/*.json` evidence and must reject the same forgeries.
    """
    jobs = list(jobs)
    planned = {attempt.step_path: attempt for attempt in attempts}
    if any(job.workflow_id != workflow_id or job.bundle_digest != bundle_digest for job in jobs):
        raise ValueError(f"a submitted-job record does not belong to workflow {workflow_id}")
    recorded = {job.step_path: job for job in jobs}
    if len(recorded) != len(jobs):
        raise ValueError("submission has duplicate scheduler records for one planned step")
    if recorded.keys() - planned.keys():
        raise ValueError("submission has scheduler records for an unplanned step")
    if any(job.attempt_id != planned[name].attempt_id for name, job in recorded.items()):
        raise ValueError("a submitted-job record has the wrong planned attempt identity")
    if any(not is_slurm_job_id(job.job_id) for job in jobs):
        raise ValueError("a submitted-job record does not hold a Slurm job id")
    return recorded


class FinalizedStep(WireModel):
    step_path: str
    attempt_id: UUID
    job_id: str | None = None
    scheduler_state: str = "UNKNOWN"
    state: Literal["running", "succeeded", "failed", "cancelled", "cached", "skipped", "unknown"]
    record: str | None = None


class Finalization(WireModel):
    schema_version: Literal[1] = 1
    workflow_id: UUID
    bundle_digest: str
    complete: bool
    steps: tuple[FinalizedStep, ...]
    manifest: str | None = None


class DatasetSettlement(WireModel):
    """Durable authority for releasing a terminal dataset workflow claim."""

    schema_version: Literal[1] = 1
    workflow_id: UUID
    bundle_digest: str
    attempts: tuple[UUID, ...]


def worker_platform(
    *,
    platform_name: str | None = None,
    machine: str | None = None,
    libc: tuple[str, str] | None = None,
) -> str:
    """Stable compatibility tag that does not include the host kernel name."""
    libc_name, libc_version = libc or platform.libc_ver()
    return f"{platform_name or sys.platform}-{machine or platform.machine()}-{libc_name}-{libc_version}"


def _load_identity(submission_dir: Path) -> tuple[Submission, RecipeBundle, ExecutionPlan]:
    submission_dir = submission_dir.resolve()
    submission = Submission.model_validate_json((submission_dir / "submission.json").read_text())
    bundle = RecipeBundle.read(submission_dir / "bundle.json")
    plan = ExecutionPlan.model_validate_json((submission_dir / "execution.json").read_text())
    identity = (submission.workflow_id, submission.bundle_digest)
    if identity != (plan.workflow_id, plan.bundle_digest) or submission.bundle_digest != bundle.digest:
        raise BundleError("submission, execution plan and bundle identities disagree")
    return submission, bundle, plan


def verify_worker_environment(worker: WorkerEnvironment) -> None:
    if worker.shinobi_version != __version__:
        raise BundleError(f"worker/bundle environment mismatch: staged worker is {worker.shinobi_version}, running worker is {__version__}")
    if worker.python_version != platform.python_version() or worker.platform != worker_platform():
        raise BundleError("running worker platform does not match the staged worker environment")
    if worker.distributions_digest is not None:
        from shinobi.backends.venv import digest_of_dists, freeze_dists

        distributions = freeze_dists(Path(sys.executable))
        if distributions is None or digest_of_dists(distributions) != worker.distributions_digest:
            raise BundleError("running worker dependencies do not match the staged worker environment")
    if source_tree_digest(Path(worker.source)) != worker.source_digest:
        raise BundleError("staged worker source no longer matches its recorded digest")


def _verify_environment(bundle: RecipeBundle, plan: ExecutionPlan) -> None:
    verify_worker_environment(plan.worker)
    for step in bundle.steps:
        image = unpack(step.scope.settings["image"]) if "image" in step.scope.settings else None
        if image and step.backend in ("docker", "podman", "apptainer") and step.image_digest is None:
            raise BundleError(f"step {step.name!r}: worker execution refuses an image without a submission-time pin")


def _verify_tool_environment(frozen) -> None:
    """Verify only this allocation's tool environment.

    A changed environment on one branch must not prevent an unrelated branch
    from reaching its own cache decision or running successfully.
    """
    if frozen.backend == "venv":
        from shinobi.backends.venv import inspect_venv_digest

        actual = inspect_venv_digest(Path(frozen.tool_venv))
        if frozen.tool_venv_digest is None or actual != frozen.tool_venv_digest:
            raise BundleError(f"step {frozen.name!r}: tool venv no longer matches its submission-time fingerprint")


def _load(submission_dir: Path) -> tuple[Submission, RecipeBundle, ExecutionPlan]:
    submission, bundle, plan = _load_identity(submission_dir)
    if plan.execution_blocked_reason is not None:
        raise BundleError(plan.execution_blocked_reason)
    _verify_environment(bundle, plan)
    return submission, bundle, plan


def _record_path(submission_dir: Path, attempt_id: UUID, phase: str = "final") -> Path:
    return submission_dir / "attempts" / str(attempt_id) / f"{phase}.json"


def _read_record(submission_dir: Path, plan: ExecutionPlan, planned: PlannedAttempt, phase: str = "final") -> AttemptRecord:
    return AttemptRecord.read(
        _record_path(submission_dir, planned.attempt_id, phase),
        workflow_id=plan.workflow_id,
        attempt_id=planned.attempt_id,
        step_path=planned.step_path,
        bundle_digest=plan.bundle_digest,
    )


def _entries(submission_dir: Path, *below: str) -> set[str]:
    """The names in a directory of a submission, empty if it does not exist.

    Lists every directory from the submission down, where `exists()` would do
    locally: an NFS client may answer that from a cached failed lookup and miss
    a record another node has just published, or the directory holding it.
    Opening a directory makes the client revalidate it.
    """
    directory, names = submission_dir, set(os.listdir(submission_dir))
    for name in below:
        if name not in names:
            return set()
        directory /= name
        names = set(os.listdir(directory))
    return names


def _recorded(submission_dir: Path, attempts: Iterable[PlannedAttempt]) -> dict[str, set[str]]:
    """The names in each planned attempt's directory, by step.

    Looks as `_entries` does, but lists the directories all attempts share
    once, not once per attempt: `attempts/` has an entry for every step.
    """
    present = _entries(submission_dir, "attempts")
    return {planned.step_path: set(os.listdir(submission_dir / "attempts" / str(planned.attempt_id))) if str(planned.attempt_id) in present else set() for planned in attempts}


def _final_records(submission_dir: Path, plan: ExecutionPlan, attempts: Iterable[PlannedAttempt]) -> dict[str, AttemptRecord | None]:
    """Each planned attempt's terminal record by step, None where it has none."""
    recorded = _recorded(submission_dir, attempts)
    return {step: _read_record(submission_dir, plan, plan.attempt(step)) if "final.json" in names else None for step, names in recorded.items()}


def _reached_phases(submission_dir: Path, attempts: Iterable[PlannedAttempt]) -> dict[str, str | None]:
    """The strongest record of each externally run step, None where it has none.

    A duplicate's `requeue.json` does not count: it sits beside the original's
    `started.json`, and the run lock shows whether either is alive.
    """
    recorded = _recorded(submission_dir, attempts)
    return {step: next((phase for phase in ("final", "publication-error", "started") if f"{phase}.json" in names), None) for step, names in recorded.items()}


def _runs_in_daemon_container(frozen: FrozenStep) -> bool:
    """Whether a step's tool is a Docker or Podman container: no descendant of
    the step command, so neither its signals nor the run lock reach it.
    """
    return frozen.image_digest is not None and frozen.backend in _DOCKER_LIKE


def _dataset_record_path(submission_dir: Path, attempt_id: UUID) -> Path:
    return submission_dir / "attempts" / str(attempt_id) / "dataset-lifecycle.json"


def run_lock(submission_dir: Path, **options) -> SharedFileLock:
    """The lock that tells whether an externally run submission has a live
    step command, or tool of one. The kernel drops a hold when the last process
    sharing it ends, however it ends, so nobody has to promise that the engine
    has stopped. A helper started without its parent's descriptors does not
    share it, and is not seen once the tool that started it has ended.
    """
    return SharedFileLock(submission_dir / "run", **options)


def _require_exact_owner(submission_dir: Path, plan: ExecutionPlan):
    """Return the exact live owner frozen for this submission."""

    ownership_path = submission_dir / "ownership.json"
    if plan.ownership_required and not ownership_path.exists():
        raise BundleError("write- or dataset-declaring detached workflow has no immutable workspace-ownership requirement")
    if not ownership_path.exists():
        return None
    from shinobi.ownership import WorkspaceOwner, require_workspace_owner

    required = WorkspaceOwner.model_validate_json(ownership_path.read_text())
    ownership_workspace = Path(plan.ownership_workspace) if plan.ownership_workspace is not None else None
    if (
        required.workflow_id != str(plan.workflow_id)
        or ownership_workspace is None
        or Path(required.workspace) != ownership_workspace
        or plan.ownership_registry is None
        or Path(required.registry) != Path(plan.ownership_registry)
        or required.accesses != plan.accesses
    ):
        raise BundleError("workspace-ownership requirement disagrees with the execution plan")
    live = require_workspace_owner(ownership_workspace, str(plan.workflow_id))
    if live != required:
        raise BundleError("live workspace owner differs from the immutable submission claim")
    return live


def _planned_access_matches(planned: ResolvedDatasetAccess, actual: ResolvedDatasetAccess) -> bool:
    """Allow provisional closures and whole-dataset column reservations to refine."""

    if isinstance(planned, ResolvedFITSAccess):
        return planned == actual
    if planned.fallback is DatasetFallback.UNKNOWN_COLUMNS and actual.columns_known and actual.fallback is None:
        # A producer may supply this step's column input only at execution.
        # Narrowing its whole-dataset reservation keeps the same claims;
        # every other declaration and identity must still match below.
        actual = actual.model_copy(
            update={
                "declaration": actual.declaration.model_copy(update={"columns": None}),
                "whole_dataset": True,
                "columns_known": False,
                "fallback": planned.fallback,
                "reason": planned.reason,
            }
        )

    if planned == actual:
        return True
    if planned.closure_status is not None or actual.closure_status is None:
        return False
    stable = (
        "field",
        "element_index",
        "declaration",
        "requested_path",
        "root",
        "mode",
        "whole_dataset",
        "path_known",
        "columns_known",
        "fallback",
    )
    if any(getattr(planned, name) != getattr(actual, name) for name in stable):
        return False
    root = actual.root
    return root is not None and all(resource == root or resource.is_relative_to(root) for resource in actual.resources)


def _require_current_invocation(submission_dir: Path, plan: ExecutionPlan, planned: PlannedAttempt, attempt_id: UUID) -> None:
    if _latest_attempt(submission_dir, planned) != attempt_id:
        raise BundleError(f"attempt {attempt_id} for {planned.step_path!r} was superseded by a newer scheduler invocation")


def _attempt_id_for_restart(planned_attempt_id: UUID, restart_count: int) -> UUID:
    return planned_attempt_id if restart_count == 0 else uuid5(planned_attempt_id, f"slurm-restart:{restart_count}")


def _invocation_attempt(submission_dir: Path, planned: PlannedAttempt) -> UUID:
    """Return and publish the attempt identity for this Slurm invocation.

    Slurm reuses the submitted script and job id on requeue, but increments
    ``SLURM_RESTART_COUNT``.  Deriving a UUID from that durable generation
    gives every invocation a fresh success oracle without mutating the frozen
    execution plan.
    """
    raw = os.environ.get("SLURM_RESTART_COUNT", "0")
    try:
        restart_count = int(raw)
    except ValueError as exc:
        raise BundleError(f"invalid SLURM_RESTART_COUNT {raw!r}") from exc
    if restart_count < 0:
        raise BundleError(f"invalid SLURM_RESTART_COUNT {raw!r}")
    attempt_id = _attempt_id_for_restart(planned.attempt_id, restart_count)
    if restart_count:
        invocation = AttemptInvocation(planned_attempt_id=planned.attempt_id, attempt_id=attempt_id, restart_count=restart_count)
        path = submission_dir / "attempts" / str(planned.attempt_id) / f"restart-{restart_count:08d}.json"
        try:
            write_new(path, invocation)
        except FileExistsError:
            existing = AttemptInvocation.model_validate_json(path.read_text())
            if existing != invocation:
                raise BundleError(f"restart generation {restart_count} for {planned.step_path!r} has conflicting identity")
    return attempt_id


def _latest_attempt(submission_dir: Path, planned: PlannedAttempt) -> UUID:
    """Newest published invocation for a planned step."""
    latest = (0, planned.attempt_id)
    root = submission_dir / "attempts" / str(planned.attempt_id)
    for path in sorted(root.glob("restart-*.json")):
        invocation = AttemptInvocation.model_validate_json(path.read_text())
        if invocation.planned_attempt_id != planned.attempt_id:
            raise BundleError(f"attempt invocation {path} does not belong to {planned.step_path!r}")
        expected = _attempt_id_for_restart(planned.attempt_id, invocation.restart_count)
        expected_name = f"restart-{invocation.restart_count:08d}.json"
        if invocation.attempt_id != expected or path.name != expected_name or invocation.restart_count <= 0:
            raise BundleError(f"attempt invocation {path} has an invalid retry identity")
        if invocation.restart_count > latest[0]:
            latest = (invocation.restart_count, invocation.attempt_id)
    return latest[1]


def _result_for(submission_dir: Path, bundle: RecipeBundle, plan: ExecutionPlan, step_path: str) -> StepResult:
    index = next((i for i, step in enumerate(bundle.steps) if step.name == step_path), None)
    if index is None:
        raise BundleError(f"unknown producing step {step_path!r}")
    planned = plan.attempt(step_path)
    attempt_id = _latest_attempt(submission_dir, planned)
    record = AttemptRecord.read(
        _record_path(submission_dir, attempt_id),
        workflow_id=plan.workflow_id,
        attempt_id=attempt_id,
        step_path=step_path,
        bundle_digest=plan.bundle_digest,
    )
    if not record.committed:
        raise BundleError(f"upstream step {step_path!r} has no committed result")
    return record.result(bundle.steps[index].scope.restore())


def _callable(submission_dir: Path, index: int, bundle: RecipeBundle):
    frozen = bundle.steps[index]
    if frozen.code is None:
        return None
    source_root = submission_dir / "code" / str(index)
    for file in frozen.code.files:
        if (source_root / file.path).read_text(encoding="utf-8") != file.source:
            raise BundleError(f"staged pystep source {file.path!r} no longer matches the frozen bundle")
    if source_tree_digest(source_root) != frozen.code.source_digest:
        raise BundleError("staged pystep source tree contains files outside the frozen bundle")
    sys.path.insert(0, str(source_root))
    importlib.invalidate_caches()
    module = importlib.import_module(frozen.code.module)
    obj = module
    for part in frozen.code.qualname.split("."):
        obj = getattr(obj, part)
    if isinstance(obj, StepRef):
        if not isinstance(obj.func, PystepCallable):
            raise BundleError(f"staged pystep {frozen.code.module}.{frozen.code.qualname} is not a declared Python computation")
        # Importing a module-level @pystep binds a StepRef, while the bundle
        # captures its original function. Rebuild only the runtime adapter;
        # the frozen scope remains authoritative for backend and schemas.
        obj = obj.func.__wrapped__
    if not callable(obj):
        raise BundleError(f"staged pystep {frozen.code.module}.{frozen.code.qualname} is not callable")
    setattr(obj, "__shinobi_staged_code_root__", str(source_root))
    scope = frozen.scope.restore()
    return _make_adapter(obj, scope.outputs_model, bool(frozen.pystep_is_empty), bool(frozen.pystep_wants_ctx))


def _resolved_inputs(submission_dir: Path, bundle: RecipeBundle, plan: ExecutionPlan, index: int) -> tuple[dict, dict[str, StepResult], dict]:
    frozen = bundle.steps[index]
    recipe_inputs = unpack(bundle.inputs)
    kwargs = dict(unpack(frozen.params))
    loaded: dict[str, StepResult] = {}

    def one(source: InputRef | OutputRef):
        if isinstance(source, InputRef):
            return recipe_inputs[source.field]
        if source.step not in loaded:
            loaded[source.step] = _result_for(submission_dir, bundle, plan, source.step)
        result = loaded[source.step]
        from shinobi.products import resolve_reference

        return resolve_reference(getattr(result.outputs, source.field), source.selection)

    ref = frozen.declaration()
    for field, source in ref.wiring.items():
        kwargs[field] = [one(item) for item in source] if isinstance(source, list) else one(source)
    if ref.loop is not None:
        for related in (ref.loop.sentinel_step, ref.loop.prev_step):
            if related and related not in loaded:
                loaded[related] = _result_for(submission_dir, bundle, plan, related)
    return kwargs, loaded, resolve_input_keys(ref, {}, loaded)


def _check_scratch_filesystems(scope: Scope, prepared: dict, workspace: Path) -> None:
    """Refuse absolute declared scratch on another filesystem in M1."""
    workspace_device = workspace.stat().st_dev
    for directory, source in declared_output_dirs(scope, prepared):
        if not source.startswith("scratch pattern") or not directory.is_absolute():
            continue
        existing = directory
        while not existing.exists() and existing.parent != existing:
            existing = existing.parent
        if existing.stat().st_dev != workspace_device:
            raise BundleError(
                f"{source} resolves through {directory}, which is on a different filesystem from the shared workspace; "
                "node-local/cross-filesystem scratch is not supported by the M1 worker"
            )


class _WorkerDatasetLifecycle:
    """Compute-side controller around one frozen worker leaf.

    The submission plan supplies identities and the durable workflow claim;
    observations and recovery are always repeated by the allocation that is
    about to execute the tool.  Construction only opens the lifecycle record;
    `establish` does the checks, so a refusal there is still recorded as
    terminal evidence by `fail`.
    """

    def __init__(
        self,
        *,
        submission_dir: Path,
        plan: ExecutionPlan,
        attempt_id: UUID,
        step_path: str,
        backend: str,
        cache_step_path: str,
    ) -> None:

        contract = plan.lifecycle
        assert contract is not None
        qualification, digest = load_shared_storage_qualification(Path(contract.qualification_path))
        if qualification != contract.qualification or digest != contract.qualification_digest:
            raise BundleError("compute-node shared-storage qualification differs from the immutable execution plan")
        qualified_root = qualification.storage_root.resolve()
        if submission_dir != qualified_root and not submission_dir.is_relative_to(qualified_root):
            raise BundleError(f"submission directory {submission_dir} is outside qualified shared-storage root {qualified_root}")
        from shinobi.offload.lifecycle import LifecycleOperations

        self.ops = LifecycleOperations(contract.route)
        self.contract = contract
        self.workspace = Path(contract.storage_namespace)
        self.cache_dir = contract.cache_dir
        self.step_path = step_path
        self.cache_step_path = cache_step_path
        self.backend = backend
        self.expected = contract.step(step_path).accesses
        # Observe this leaf's own roots and those no leaf in the workflow
        # writes.  A root only a *sibling* writes may legitimately change
        # while this leaf runs (independent writers are not ordered), and the
        # sibling's own lifecycle is what vouches for it.
        workflow_written = {access.root for access in contract.initial_snapshot.accesses if access.writes and access.root is not None}
        own = {access.root for access in self.expected if access.root is not None}
        every = {access.root for access in contract.initial_snapshot.accesses if access.root is not None}
        self.roots = tuple(sorted(own | (every - workflow_written), key=str))
        self.written_roots: set[Path] = set()
        self.lifecycle = self.ops.lifecycle.start(
            workspace=self.workspace,
            attempt_id=str(attempt_id),
            scope=step_path,
            backends=("slurm-worker", backend),
            mutation=contract.mutation,
            store_path=_dataset_record_path(submission_dir, attempt_id),
        )
        if self.ops.route is LifecycleFamily.FITS:
            self.lifecycle.worker_identity = {"workflow_id": str(plan.workflow_id), "bundle_digest": plan.bundle_digest, "workspace": str(self.workspace)}

    def establish(self, *, scope: Scope, prepared: dict, owner) -> None:
        from shinobi.dataset_lifecycle import (
            DatasetLifecyclePhase,
            claim_covers_accesses,
            pending_dataset_recovery,
        )

        contract = self.contract
        step_path = self.step_path
        if self.ops.route is LifecycleFamily.MSV2 and self.roots:
            from shinobi import datasets

            noun = "write" if any(access.writes for access in self.expected) else "read"
            datasets.require_msv2_inspector(f"step {step_path!r}: detached MSv2 {noun} refused on the compute node")
        actual_tool = self.ops.capability(self.backend, mutation=contract.mutation)
        expected_tool = contract.tool_capabilities[next(i for i, item in enumerate(contract.steps) if item.step_path == step_path)]
        if actual_tool != expected_tool:
            raise BundleError(f"step {step_path!r}: compute-node tool-backend capability differs from the frozen submission plan")

        values = scope.inputs_model(**prepared)
        self.leaf_snapshot = (
            self.ops.resolve(scope, values, workspace=self.workspace, mutation=contract.mutation, cache_dir=self.cache_dir, producer_step_path=self.cache_step_path)
            if self.expected
            else self.ops.snapshot(accesses=(), observations=())
        )
        if len(self.expected) != len(self.leaf_snapshot.accesses) or any(
            not _planned_access_matches(expected, actual) for expected, actual in zip(self.expected, self.leaf_snapshot.accesses)
        ):
            raise BundleError(f"step {step_path!r}: compute-node dataset resolution differs from the frozen access plan")
        uncovered = claim_covers_accesses(owner, self.leaf_snapshot.accesses)
        if uncovered:
            raise BundleError(f"step {step_path!r}: live workflow claim does not cover dataset resources: {', '.join(map(str, uncovered))}")

        self.baseline = self._observe(skip_pending=True)
        self.lifecycle.transition(
            DatasetLifecyclePhase.PLANNED,
            "compute worker re-resolved the frozen shared-storage dataset plan",
            backends=("slurm-worker", self.backend),
            backend_capabilities=(contract.capability, actual_tool),
            capability_supported=True,
            planned_accesses=contract.initial_snapshot.accesses,
            pre_observations=self.baseline.observations,
            absent_roots=self.baseline.absent_roots if contract.mutation else (),
        )
        self.lifecycle.transition(
            DatasetLifecyclePhase.CLAIMED,
            "verified the exact live detached workflow claim and registry entry",
            claim=owner,
        )

        # Re-resolve after reading the claim.  The first observation never
        # authorizes execution by itself.
        second_leaf = (
            self.ops.resolve(scope, values, workspace=self.workspace, mutation=contract.mutation, cache_dir=self.cache_dir, producer_step_path=self.cache_step_path)
            if self.expected
            else self.leaf_snapshot
        )
        if not self.ops.module.dataset_snapshot_matches(self.leaf_snapshot, second_leaf) or not self.ops.module.dataset_snapshot_matches(
            self.baseline, self._observe(skip_pending=True)
        ):
            raise BundleError(f"step {step_path!r}: dataset plan or observation changed while establishing the compute-side lifecycle")

        self.written_roots = {access.root for access in self.leaf_snapshot.accesses if access.writes and access.root is not None}
        recovery_roots = {
            access.root
            for access in self.leaf_snapshot.accesses
            if access.root is not None and any(candidate.root == access.root and candidate.writes for candidate in contract.initial_snapshot.accesses)
        }
        notes = reconcile(self.cache_dir, get_cache_manifest(self.cache_dir), paths=recovery_roots, exact=True) if contract.mutation and recovery_roots else []
        if notes:
            self.baseline = self._observe()
            self.lifecycle.amend(
                recovery=(*self.lifecycle.record.recovery, *notes),
                pre_observations=self.baseline.observations,
                absent_roots=self.baseline.absent_roots,
            )
        pending = pending_dataset_recovery(self.cache_dir, self.leaf_snapshot)
        if pending:
            raise BundleError(f"step {step_path!r}: unresolved dataset mutation recovery remains: {', '.join(map(str, pending))}")
        self.lifecycle.transition(
            DatasetLifecyclePhase.REVALIDATED,
            "compute-side access plan and observations match under the detached claim",
        )
        self.lifecycle.transition(
            DatasetLifecyclePhase.EXECUTING,
            "entering detached worker dispatch under the durable workflow claim",
        )

    @property
    def evidence(self):
        return self.lifecycle.record

    def _observe(self, *, skip_pending=False):

        own_roots = {access.root for access in self.expected}
        accesses = (*self.expected, *(access for access in self.contract.initial_snapshot.accesses if access.root not in own_roots))
        roots = self.roots
        if self.ops.route is LifecycleFamily.FITS and skip_pending:
            from shinobi.dataset_lifecycle import pending_dataset_recovery

            pending = set(pending_dataset_recovery(self.cache_dir, self.leaf_snapshot))
            roots = tuple(root for root in roots if root not in pending)
        observations, absent = self.ops.observe(accesses, roots, self.workspace)
        return self.ops.snapshot(
            accesses=self.contract.initial_snapshot.accesses,
            observations=observations,
            absent_roots=absent,
        )

    def _read_only_changed(self, post) -> tuple[Path, ...]:

        written = self.written_roots
        before = {item.root: item for item in self.baseline.observations}
        after = {item.root: item for item in post.observations}
        return tuple(
            root
            for root in self.roots
            if root not in written
            and (not self.ops.module.dataset_observation_matches(before.get(root), after.get(root)) or (root in self.baseline.absent_roots) != (root in post.absent_roots))
        )

    def validate(self):
        """Observe now and refuse any change to a root this leaf only reads.

        Called before S1 (so a violating writer is rolled back by its guard
        before anything is snapshotted or committed) and again at
        publication, since the dataset is not frozen in between.
        """
        from shinobi.exceptions import DatasetLifecycleViolationError

        post = self._observe()
        changed = self._read_only_changed(post)
        if changed:
            raise DatasetLifecycleViolationError(f"detached {self.ops.route.format_name} worker changed a read-only dataset: " + ", ".join(map(str, changed)))
        return post

    def finish(self, result: StepResult):
        """Validate a successful leaf; return its unpublished COMMITTED record.

        The caller embeds that record in the immutable attempt record and
        adopts it only once the attempt record is linked.  Until then the
        persisted phase stays VALIDATED, so a failed link is still a failure
        `fail` recovers from.  A failed leaf is recovered here and returns
        ``None``.
        """
        from shinobi.dataset_lifecycle import DatasetLifecyclePhase

        if not result.success:
            self._recover_failure(f"worker returned non-zero status {result.returncode}")
            return None
        post = self.validate()
        if self.lifecycle.record.phase is DatasetLifecyclePhase.EXECUTING:
            self.lifecycle.transition(
                DatasetLifecyclePhase.VALIDATED,
                "compute-side declared postconditions hold",
                post_observations=post.observations,
            )
        elif self.lifecycle.record.phase is not DatasetLifecyclePhase.VALIDATED:
            raise BundleError(
                f"step {self.step_path!r}: detached dataset lifecycle is {self.lifecycle.record.phase.value!r}, expected 'executing' or 'validated' before publication"
            )
        return self.lifecycle.preview(DatasetLifecyclePhase.COMMITTED, "immutable detached attempt is ready for publication")

    def _recover_failure(self, reason: str) -> None:
        from shinobi.dataset_lifecycle import DatasetLifecyclePhase

        notes = reconcile(self.cache_dir, get_cache_manifest(self.cache_dir), paths=self.written_roots, exact=True) if self.contract.mutation and self.written_roots else []
        post = self._observe()
        changed = self._read_only_changed(post)
        detail = reason
        if notes:
            detail += "; recovery: " + "; ".join(notes)
        if changed:
            detail += "; unrecovered read-only change: " + ", ".join(map(str, changed))
        self.lifecycle.transition(
            DatasetLifecyclePhase.FAILED,
            detail,
            post_observations=post.observations,
            recovery=(*self.lifecycle.record.recovery, *notes),
        )

    def fail(self, exc: BaseException) -> None:
        from shinobi.dataset_lifecycle import DatasetLifecyclePhase

        if self.lifecycle.record.phase in {
            DatasetLifecyclePhase.COMMITTED,
            DatasetLifecyclePhase.REFUSED,
            DatasetLifecyclePhase.FAILED,
        }:
            return
        if self.lifecycle.record.phase in {DatasetLifecyclePhase.EXECUTING, DatasetLifecyclePhase.VALIDATED}:
            self._recover_failure(f"execution raised {type(exc).__name__}: {exc}")
        else:
            self.lifecycle.transition(DatasetLifecyclePhase.REFUSED, f"{type(exc).__name__}: {exc}")


def execute_step(submission_dir: Path, step_path: str, attempt_id: UUID) -> int:
    """Execute one planned step and atomically publish its terminal record."""
    submission_dir = submission_dir.resolve()
    submission, bundle, plan = _load_identity(submission_dir)
    planned = plan.attempt(step_path)
    if planned.attempt_id != attempt_id:
        raise BundleError(f"attempt id for {step_path!r} does not match the execution plan")
    if plan.engine == "worker":
        return _execute_external_step(submission_dir, submission, bundle, plan, planned)
    attempt_id = _invocation_attempt(submission_dir, planned)
    if plan.lifecycle is None:
        return _execute_step_invocation(submission_dir, step_path, attempt_id, submission, bundle, plan, planned)
    # A requeue publishes its newer identity before waiting here.  The old
    # invocation will then fail its publication fence and roll itself back
    # while still holding this lock; only after it exits may the replacement
    # inspect/recover the marker and launch.  This removes the overlap window
    # in which the stale rollback could otherwise revert the new invocation.
    invocation_lock = submission_dir / "attempts" / str(planned.attempt_id) / "invocation"
    with SharedFileLock(invocation_lock):
        return _execute_step_invocation(submission_dir, step_path, attempt_id, submission, bundle, plan, planned)


def _execute_external_step(submission_dir: Path, submission: Submission, bundle: RecipeBundle, plan: ExecutionPlan, planned: PlannedAttempt) -> int:
    """Execute a step another engine started, at most once per submission.

    The run lock is held until the step is over, and everything is decided
    under it: once the finalizer has held it exclusively the run is closed,
    and `finalization.json` refuses this step for good. The tool inherits it,
    and so keeps it when this process is killed. The invocation lock excludes a
    simultaneous copy of this command and is not inherited. A refusal records
    nothing, so a step started before its predecessors committed can still
    run later. Slurm's requeue generation is ignored: a surrounding
    allocation's says nothing about this step.
    """
    step, attempt_id = planned.step_path, planned.attempt_id
    with contextlib.ExitStack() as held:
        try:
            lock = held.enter_context(run_lock(submission_dir, shared=True))
            held.enter_context(SharedFileLock(submission_dir / "attempts" / str(attempt_id) / "invocation", lock_timeout=0))
        except SharedStorageError as exc:
            logger.error("step %r was not run: another copy of its command is running, or the run is being finalized or cannot be locked: %s", step, exc)
            return 1
        record = _final_records(submission_dir, plan, [planned])[step]
        if record is not None:
            logger.warning("step %r already has a %s result; it was not run again", step, record.state)
            return 0 if record.committed else 1
        if "finalization.json" in _entries(submission_dir):
            refusal = "the run has been finalized"
        elif "started.json" in _entries(submission_dir, "attempts", str(attempt_id)):
            refusal = "it was already started; finalize this run and export the recipe again to retry it"
        else:
            parents = _final_records(submission_dir, plan, [plan.attempt(name) for name in plan.dependencies[step]])
            waiting = [name for name, parent in parents.items() if parent is None or not parent.committed]
            refusal = f"it must follow {', '.join(waiting)}, which has no committed result" if waiting else None
        if refusal is None:
            try:
                _require_exact_owner(submission_dir, plan)
            except Exception as exc:  # noqa: BLE001 -- whatever the reason, the claim is not shown to be held
                refusal = f"its workspace claim is not confirmed: {exc}"
        if refusal is not None:
            logger.error("step %r was not run: %s", step, refusal)
            return 1
        with children_inherit(lock.fileno()):
            code = _execute_step_invocation(submission_dir, step, attempt_id, submission, bundle, plan, planned)
        phase = _reached_phases(submission_dir, [planned])[step]
        if code and phase in ("final", "publication-error"):
            logger.error("step %r failed; see its record %s", step, _record_path(submission_dir, attempt_id, phase))
        return code


def _execute_step_invocation(
    submission_dir: Path,
    step_path: str,
    attempt_id: UUID,
    submission: Submission,
    bundle: RecipeBundle,
    plan: ExecutionPlan,
    planned: PlannedAttempt,
) -> int:
    index = next(i for i, step in enumerate(bundle.steps) if step.name == step_path)
    frozen = bundle.steps[index]
    job_id = os.environ.get("SLURM_JOB_ID")
    # Attempts never share a scratch root. Besides making provenance exact
    # under concurrent Slurm jobs, this gives later retry work a natural
    # ownership boundary without changing the sandbox implementation.
    sandbox_root = submission_dir / "sandboxes" / str(attempt_id)
    final_path = _record_path(submission_dir, attempt_id)
    common = {
        "workflow_id": submission.workflow_id,
        "attempt_id": attempt_id,
        "step_path": step_path,
        "bundle_digest": bundle.digest,
        "job_id": job_id,
        "code_digest": frozen.code.digest if frozen.code else None,
        "worker_digest": plan.worker.source_digest,
    }
    dataset_runtime: _WorkerDatasetLifecycle | None = None
    precommitted_result: StepResult | None = None

    def publish_failure(exc: BaseException, *, phase: str = "final") -> None:
        diagnostic = "".join(traceback.format_exception(exc))
        lifecycle = None
        if dataset_runtime is not None and dataset_runtime.evidence.outcome in ("failed", "refused"):
            lifecycle = dataset_runtime.evidence
        failure = AttemptRecord(
            schema_version=attempt_record_version(lifecycle),
            state="failed",
            error=str(exc),
            stderr=diagnostic,
            sandbox=retained_sandbox(),
            **lifecycle_fields(lifecycle),
            **common,
        )
        try:
            _require_current_invocation(submission_dir, plan, planned, attempt_id)
            _require_exact_owner(submission_dir, plan)
        except BaseException as fence_exc:
            failure = failure.model_copy(
                update={
                    "error": f"{failure.error}; terminal publication refused: {fence_exc}",
                    "stderr": failure.stderr + "\nPublication fence:\n" + "".join(traceback.format_exception(fence_exc)),
                }
            )
            phase = "publication-error"
        path = _record_path(submission_dir, attempt_id, phase)
        try:
            write_new(path, failure)
        except FileExistsError:
            # A concurrently-published terminal record always wins. Preserve
            # the diagnostic separately when possible, never overwrite it.
            if phase == "final":
                _write_or_read(_record_path(submission_dir, attempt_id, "publication-error"), failure)

    def retained_sandbox() -> str | None:
        if not sandbox_root.is_dir():
            return None
        candidates = list(sandbox_root.iterdir())
        return str(candidates[0]) if len(candidates) == 1 else None

    def precommit_result(result: StepResult) -> None:
        """Fence the invocation and all pinned identities before S1/S2."""

        nonlocal precommitted_result
        _require_current_invocation(submission_dir, plan, planned, attempt_id)
        _require_exact_owner(submission_dir, plan)
        result.sandbox_path = result.sandbox_path or retained_sandbox()
        if frozen.image_digest is not None and result.image_digest != frozen.image_digest:
            raise BundleError(f"step {step_path!r}: executed image digest {result.image_digest!r} does not match submission pin {frozen.image_digest!r}")
        if frozen.tool_venv_digest is not None and result.venv_digest != frozen.tool_venv_digest:
            raise BundleError(f"step {step_path!r}: executed tool venv digest {result.venv_digest!r} does not match submission fingerprint {frozen.tool_venv_digest!r}")
        if result.success and dataset_runtime is not None:
            dataset_runtime.validate()
        result.code_digest = common["code_digest"]
        result.worker_digest = common["worker_digest"]
        result.job_id = job_id
        precommitted_result = result

    def commit_result(result: StepResult, record_cache) -> None:
        """Publish the worker success oracle before updating its cache index.

        SnapshotGuard invokes this between journal commit and trash/marker
        cleanup.  Once the immutable attempt record is visible, a cache-index
        failure may cost a future rerun but cannot revoke completed scientific
        work or turn it into an ambiguous attempt.
        """
        if precommitted_result is not result:
            precommit_result(result)
        committed_lifecycle = dataset_runtime.finish(result) if dataset_runtime is not None else None
        terminal = AttemptRecord.from_result(
            result,
            sandbox=result.sandbox_path,
            dataset_lifecycle=committed_lifecycle or (dataset_runtime.evidence if dataset_runtime is not None else None),
            **common,
        )
        try:
            terminal.write(submission_dir.parent)
        except BaseException as publication_exc:
            if not final_path.exists():
                raise
            try:
                visible = AttemptRecord.read(
                    final_path,
                    workflow_id=plan.workflow_id,
                    attempt_id=attempt_id,
                    step_path=step_path,
                    bundle_digest=plan.bundle_digest,
                )
            except (OSError, ValueError) as oracle_exc:
                publication_exc.add_note(f"could not verify the published terminal oracle: {oracle_exc}")
                raise publication_exc
            if visible != terminal:
                raise
            # The atomic link is visible and contains the exact terminal
            # record. Avoid reporting a failed Slurm job beside that commit;
            # a later disappearance is still handled as unknown, never success.
            logger.warning("terminal record %s is visible but its directory sync could not be confirmed", final_path)
        if committed_lifecycle is not None:
            try:
                dataset_runtime.lifecycle.adopt(committed_lifecycle)
            except BaseException:  # noqa: BLE001 -- the attempt record is the oracle and embeds this evidence
                logger.exception("step %s committed, but its dataset lifecycle file could not be advanced to committed", step_path)
        if terminal.committed:
            faults("W_RESULT")
            try:
                record_cache()
            except BaseException:  # noqa: BLE001 -- the attempt already committed
                logger.exception("step %s committed, but its reusable cache index could not be updated", step_path)
            faults("W_CACHE")

    try:
        owner = _require_exact_owner(submission_dir, plan)
        _require_current_invocation(submission_dir, plan, planned, attempt_id)
        _verify_environment(bundle, plan)
        _verify_tool_environment(frozen)
        if Path(bundle.workspace).stat().st_dev != submission_dir.stat().st_dev:
            raise BundleError("submission sandboxes and workspace are on different filesystems; node-local staging is not supported")
    except BaseException as exc:
        publish_failure(exc)
        return 1

    if final_path.exists():
        logger.error("attempt %s for step %r already has a terminal record; refusing to execute it again", attempt_id, step_path)
        return 1
    running = AttemptRecord(state="running", sandbox=str(sandbox_root), **common)
    try:
        running.write(submission_dir.parent)
    except FileExistsError:
        exc = BundleError(f"attempt {attempt_id} for step {step_path!r} has already started; a requeue requires a new attempt identity")
        publish_failure(exc, phase="requeue")
        return 1

    try:
        old_cwd = Path.cwd()
        os.chdir(bundle.workspace)
        try:
            restored = frozen.scope.restore()
            scope = restored.model_copy(update={"backend": frozen.backend, "venv": frozen.tool_venv or restored.venv})
            func = _callable(submission_dir, index, bundle)
            kwargs, upstream, input_keys = _resolved_inputs(submission_dir, bundle, plan, index)
            ref = frozen.declaration()
            prepared = _prepare_inputs(scope, kwargs)
            planned_inputs = None
            if plan.lifecycle is not None or any(meta.family for meta in scope.field_meta.values()):
                from shinobi.ownership import planned_leaf_inputs

                declaration = bundle.declaration()
                snapshots = planned_leaf_inputs(declaration, unpack(bundle.inputs), workspace=Path(bundle.workspace))
                planned_inputs = snapshots.get(id(declaration.steps[index]))
                if planned_inputs is not None:
                    from shinobi.steps.dispatch import _snapshot_product_inputs

                    planned_inputs = _snapshot_product_inputs(scope, planned_inputs, workspace=Path(bundle.workspace))
                    if planned_inputs is not None and any(meta.family for meta in scope.field_meta.values()):
                        planned_inputs = replace(
                            planned_inputs, candidate_paths={name: frozenset(Path(path) for path in paths) for name, paths in plan.product_candidates.get(step_path, {}).items()}
                        )
            config = AppConfig.model_validate({name: unpack(value) for name, value in bundle.config.items()})
            recipe = bundle.recipe.restore()
            cache_enabled = (
                bundle.cache_override
                if bundle.cache_override is not None
                else scope.cache
                if scope.cache is not None
                else recipe.cache
                if recipe.cache is not None
                else config.cache.enabled
            )
            cache_dir = bundle.cache_dir_override or scope.cache_dir or recipe.cache_dir or config.cache.dir
            snapshots_active = config.cache.snapshots.mode != "off" and (cache_enabled or bool(recipe.cache) or config.cache.enabled)
            if plan.lifecycle is not None:
                resolved_cache_dir = Path(cache_dir)
                if not resolved_cache_dir.is_absolute():
                    resolved_cache_dir = Path(bundle.workspace) / resolved_cache_dir
                if resolved_cache_dir.resolve() != Path(plan.lifecycle.cache_dir):
                    raise BundleError("worker cache directory differs from the frozen strict-dataset recovery store")
                dataset_runtime = _WorkerDatasetLifecycle(
                    submission_dir=submission_dir,
                    plan=plan,
                    attempt_id=attempt_id,
                    step_path=step_path,
                    backend=frozen.backend,
                    cache_step_path=f"{recipe.name}.{step_path}",
                )
                dataset_runtime.establish(scope=scope, prepared=prepared, owner=owner)
            if snapshots_active and plan.lifecycle is None:
                paths = {path for values in mutation_paths(scope, prepared).values() for path in values}
                if paths:
                    # Slurm's inferred mutation dependencies ensure no live
                    # sibling can be writing these same paths. Reconcile
                    # before the loop skip decision as well: pass-through
                    # must not leave a prior interrupted rewrite unresolved.
                    reconcile(cache_dir, get_cache_manifest(cache_dir), paths=paths)
            if should_skip(ref, upstream):
                result = passthrough_result(ref, upstream[ref.loop.prev_step], scope.inputs_model(**prepared))
                precommit_result(result)
                commit_result(result, lambda: None)
            else:
                _check_scratch_filesystems(scope, prepared, Path(bundle.workspace))
                config.sandbox.enabled = True
                config.sandbox.dir = str(sandbox_root)
                config.provenance.enabled = True
                result = _dispatch(
                    scope,
                    func,
                    backend=frozen.backend,
                    cache=bundle.cache_override,
                    cache_dir=bundle.cache_dir_override,
                    provenance=True,
                    sandbox=True,
                    stream=False,
                    _recipe_cache=recipe.cache,
                    _recipe_cache_dir=recipe.cache_dir,
                    _cache_path=f"{recipe.name}.{step_path}",
                    _config=config,
                    _run_id=str(attempt_id),
                    _input_keys=input_keys,
                    _wired_fields=set(ref.wiring),
                    _boundary_fields=frozenset(field for field, source in ref.wiring.items() if isinstance(source, InputRef)),
                    _boundary_elements=frozenset(
                        (field, index) for field, source in ref.wiring.items() if isinstance(source, list) for index, one in enumerate(source) if isinstance(one, InputRef)
                    ),
                    _assembled_boundary_fields=singleton_boundary_fields(ref),
                    _execution_identity=ExecutionIdentity(
                        code_digest=frozen.code.execution_digest if frozen.code else None,
                        image_digest=frozen.image_digest,
                        venv=frozen.tool_venv,
                        venv_digest=frozen.tool_venv_digest,
                    ),
                    _snapshot_success_record=final_path,
                    _snapshot_success_step_path=step_path,
                    _result_precommit=precommit_result,
                    _result_commit=commit_result,
                    _workspace_claimed=dataset_runtime is not None,
                    _dataset_lifecycle=dataset_runtime.lifecycle if dataset_runtime is not None else None,
                    _planned_inputs=planned_inputs,
                    **kwargs,
                )
        finally:
            os.chdir(old_cwd)
        if result.success:
            try:
                sandbox_root.rmdir()
            except OSError:
                pass
        return 0 if result.success else max(1, abs(result.returncode))
    except BaseException as exc:
        # Check the oracle first: once the immutable record is committed,
        # rolling the dataset back would revert work it vouches for.
        try:
            visible = AttemptRecord.read(
                final_path,
                workflow_id=plan.workflow_id,
                attempt_id=attempt_id,
                step_path=step_path,
                bundle_digest=plan.bundle_digest,
            )
        except FileNotFoundError:
            visible = None
        except (OSError, ValueError) as oracle_exc:
            exc.add_note(f"terminal success oracle is unavailable; retaining dataset fences: {oracle_exc}")
            logger.exception("step %s raised and its terminal oracle is unreadable; preserving the original error and pending recovery", step_path)
            return 1
        if visible is not None and visible.committed:
            # The immutable result is the success oracle. A crash or
            # cleanup error after that point may leave a snapshot marker
            # for reconciliation, but must not publish a contradictory
            # failure or make Slurm discard successful dependants.
            logger.exception("step %s raised after its terminal result committed; preserving the committed result", step_path)
            return 0
        if plan.engine == "worker" and isinstance(exc, TeardownIncomplete) and _runs_in_daemon_container(frozen):
            # `started.json` without a terminal record is what keeps the
            # finalizer from settling over a container nothing else shows.
            logger.error("step %s: its container may still be running, so no result is recorded: %s", step_path, exc)
            return 1
        if dataset_runtime is not None:
            try:
                dataset_runtime.fail(exc)
            except BaseException as lifecycle_exc:
                exc.add_note(f"dataset lifecycle failure handling also failed: {type(lifecycle_exc).__name__}: {lifecycle_exc}")
        publish_failure(exc)
        return 1


def _write_or_read(
    path: Path,
    model: WireModel | RunManifest,
    *,
    compare_exclude: frozenset[str] = frozenset(),
):
    try:
        return write_new(path, model)
    except FileExistsError:
        existing = type(model).model_validate_json(path.read_text())
        if existing.model_dump(mode="json", exclude=compare_exclude) != model.model_dump(mode="json", exclude=compare_exclude):
            raise BundleError(f"existing {path.name} disagrees with reconstructed finalization") from None
        return path


def _scheduler_attempt_state(state: str) -> tuple[str, bool]:
    """Map volatile Slurm text to a typed observation and terminality."""
    normalized = slurm_state_name(state)
    if normalized.startswith("CANCELLED"):
        return "cancelled", True
    if normalized in SLURM_FAILED_STATES:
        return "failed", True
    if normalized == "COMPLETED":
        # Scheduler success is never a Shinobi commit.
        return "unknown", True
    if normalized in SLURM_ACTIVE_STATES:
        return "running", False
    return "unknown", False


def _settle_dataset_submission(
    submission_dir: Path,
    bundle: RecipeBundle,
    plan: ExecutionPlan,
    jobs: dict[str, SubmittedJob],
) -> bool:
    """Recover terminal dataset attempts and publish durable failures.

    Scheduler terminality is only the caller's precondition.  Ownership may
    be released after this function returns true because every mutation
    marker has been reconciled and every non-committed invocation either has
    terminal lifecycle evidence or provably never entered the lifecycle.
    """

    contract = plan.lifecycle
    if contract is None:
        return True
    settlement_path = submission_dir / "dataset-settlement.json"
    current_attempts = tuple(_latest_attempt(submission_dir, planned) for planned in plan.attempts)
    expected_settlement = DatasetSettlement(
        workflow_id=plan.workflow_id,
        bundle_digest=plan.bundle_digest,
        attempts=current_attempts,
    )
    if settlement_path.exists():
        try:
            return DatasetSettlement.model_validate_json(settlement_path.read_text()) == expected_settlement
        except (OSError, ValueError):
            return False
    try:
        _require_exact_owner(submission_dir, plan)
    except BaseException:
        logger.exception("dataset finalization cannot verify the exact live workflow claim")
        return False

    from shinobi.dataset_lifecycle import (
        DatasetLifecyclePhase,
    )
    from shinobi.snapshots import HeadStatus, chain_id, get_journal

    from shinobi.offload.lifecycle import LifecycleOperations

    ops = LifecycleOperations(contract.route)

    written_roots = {access.root for access in contract.initial_snapshot.accesses if access.writes and access.root is not None}
    try:
        if contract.mutation and written_roots:
            notes = reconcile(contract.cache_dir, get_cache_manifest(contract.cache_dir), paths=written_roots, exact=True)
            for note in notes:
                logger.warning("dataset finalizer recovery: %s", note)
        journal = get_journal(contract.cache_dir)
        for root in written_roots:
            chain = journal.get(chain_id(root))
            if chain is not None and (chain.marker is not None or chain.status is not HeadStatus.TRUSTED):
                raise BundleError(f"dataset recovery for {root} did not reach a trusted marker-free state")
    except BaseException:
        logger.exception("dataset finalization could not complete mutation recovery")
        return False

    frozen_by_name = {step.name: step for step in bundle.steps}
    safe = True
    for planned in plan.attempts:
        attempt_id = _latest_attempt(submission_dir, planned)
        final_path = _record_path(submission_dir, attempt_id)
        lifecycle_path = _dataset_record_path(submission_dir, attempt_id)
        if final_path.exists():
            try:
                record = AttemptRecord.read(
                    final_path,
                    workflow_id=plan.workflow_id,
                    attempt_id=attempt_id,
                    step_path=planned.step_path,
                    bundle_digest=plan.bundle_digest,
                )
            except BaseException:
                logger.exception("dataset finalization cannot validate %s", final_path)
                safe = False
                continue
            if record.committed:
                if record.lifecycle is None or record.lifecycle.outcome != "committed":
                    safe = False
                continue

        lifecycle = None
        if lifecycle_path.exists():
            try:
                store = ops.store(lifecycle_path)
                lifecycle = ops.lifecycle(store, store.attempt(), workspace=Path(contract.storage_namespace))
                record = lifecycle.record
                relevant_roots = {access.root for access in contract.step(planned.step_path).accesses if access.root is not None}
                observations, absent = ops.observe(contract.step(planned.step_path).accesses, tuple(sorted(relevant_roots, key=str)), Path(contract.storage_namespace))
                before = {item.root: item for item in record.pre_observations if item.root in relevant_roots}
                after = {item.root: item for item in observations}
                expected_absent = set(record.absent_roots) & relevant_roots

                def matches(root: Path) -> bool:
                    left, right = before.get(root), after.get(root)
                    if left is None or right is None:
                        return left is right
                    if root in written_roots:
                        return ops.recovery_matches(left, right)
                    return left == right

                # An attempt refused before EXECUTING never launched its tool,
                # so there is nothing of its own to have recovered (and it may
                # have been refused before recording any pre-observation).
                executed = any(event.phase is DatasetLifecyclePhase.EXECUTING for event in record.events)
                if executed and (any(not matches(root) for root in relevant_roots - expected_absent) or set(absent) != expected_absent):
                    raise BundleError(f"dataset attempt {planned.step_path!r} did not recover to its recorded predecessor")
                if record.phase not in {
                    DatasetLifecyclePhase.COMMITTED,
                    DatasetLifecyclePhase.REFUSED,
                    DatasetLifecyclePhase.FAILED,
                }:
                    phase = DatasetLifecyclePhase.FAILED if record.phase in {DatasetLifecyclePhase.EXECUTING, DatasetLifecyclePhase.VALIDATED} else DatasetLifecyclePhase.REFUSED
                    lifecycle.transition(
                        phase,
                        "detached finalizer observed terminal scheduler state and verified dataset recovery",
                        post_observations=observations,
                        recovery=(*record.recovery, "detached finalizer verified the recorded predecessor"),
                    )
            except BaseException:
                logger.exception("dataset finalization cannot establish terminal lifecycle evidence for %s", planned.step_path)
                safe = False
                continue

        if final_path.exists():
            # A worker-published failure is already immutable. Recovery above
            # is the additional condition needed for ownership release.
            continue
        if lifecycle is None and not _record_path(submission_dir, attempt_id, "started").exists():
            # The worker never started (e.g. a dependant Slurm cancelled), so
            # it touched nothing; leave it to scheduler state as "cancelled"
            # rather than inventing a failure for it.
            continue
        frozen = frozen_by_name[planned.step_path]
        job = jobs.get(planned.step_path)
        lifecycle_evidence = lifecycle.record if lifecycle is not None and lifecycle.record.outcome in ("failed", "refused") else None
        failure = AttemptRecord(
            schema_version=attempt_record_version(lifecycle_evidence),
            workflow_id=plan.workflow_id,
            attempt_id=attempt_id,
            step_path=planned.step_path,
            bundle_digest=plan.bundle_digest,
            state="failed",
            error="scheduler became terminal before the worker published a final result; dataset recovery was verified",
            job_id=job.job_id if job is not None else None,
            code_digest=frozen.code.digest if frozen.code else None,
            worker_digest=plan.worker.source_digest,
            **lifecycle_fields(lifecycle_evidence),
        )
        try:
            failure.write(submission_dir.parent)
        except FileExistsError:
            try:
                AttemptRecord.read(
                    final_path,
                    workflow_id=plan.workflow_id,
                    attempt_id=attempt_id,
                    step_path=planned.step_path,
                    bundle_digest=plan.bundle_digest,
                )
            except BaseException:
                safe = False
    if safe:
        try:
            _write_or_read(settlement_path, expected_settlement)
        except BaseException:
            logger.exception("dataset finalization could not publish release authority")
            return False
    return safe


def _published_finalization(submission_dir: Path, plan: ExecutionPlan) -> Finalization | None:
    """The canonical finalization, if one has been published."""
    path = submission_dir / "finalization.json"
    if not path.exists():
        return None
    existing = Finalization.model_validate_json(path.read_text())
    if (existing.workflow_id, existing.bundle_digest) != (plan.workflow_id, plan.bundle_digest):
        raise BundleError("finalization record has the wrong workflow identity")
    if existing.manifest is not None:
        RunManifest.model_validate_json((submission_dir / existing.manifest).read_text())
    return existing


def finalize_submission(submission_dir: Path) -> Finalization:
    """Reconstruct ordered status and, for a complete success, a run manifest.

    The result is canonical once `finalization.json` exists, and only an
    observation until then.
    """
    submission_dir = submission_dir.resolve()
    submission, bundle, plan = _load(submission_dir)
    existing = _published_finalization(submission_dir, plan)
    if existing is not None:
        return existing
    if plan.engine == "worker":
        return _finalize_external(submission_dir, bundle, plan)
    from shinobi.offload.slurm import status_slurm

    jobs: dict[str, SubmittedJob] = {}
    for path in sorted((submission_dir / "jobs").glob("*.json")):
        job = SubmittedJob.model_validate_json(path.read_text())
        if (job.workflow_id, job.bundle_digest) != (submission.workflow_id, bundle.digest):
            raise BundleError(f"submitted-job record {path} has the wrong workflow identity")
        jobs[job.step_path] = job
    scheduler = status_slurm({name: job.job_id for name, job in jobs.items()}) if jobs else {}
    finalizer_record_path = submission_dir / "finalizer-job.json"
    terminal_context = False
    if finalizer_record_path.exists():
        finalizer_job = SubmittedFinalizer.model_validate_json(finalizer_record_path.read_text())
        if (finalizer_job.workflow_id, finalizer_job.bundle_digest) != (submission.workflow_id, bundle.digest):
            raise BundleError("submitted-finalizer record has the wrong workflow identity")
        terminal_context = os.environ.get("SLURM_JOB_ID") == finalizer_job.job_id
        if not terminal_context:
            finalizer_state = status_slurm({"__finalizer__": finalizer_job.job_id}).get("__finalizer__", "UNKNOWN")
            _outcome, terminal_context = _scheduler_attempt_state(finalizer_state)
    jobs_terminal = len(jobs) == len(bundle.steps)
    for frozen in bundle.steps:
        _outcome, terminal = _scheduler_attempt_state(scheduler.get(frozen.name, "UNKNOWN"))
        jobs_terminal = jobs_terminal and (terminal or terminal_context)
    dataset_settled = not jobs_terminal or _settle_dataset_submission(submission_dir, bundle, plan, jobs)
    finalized: list[FinalizedStep] = []
    results: dict[str, StepResult] = {}
    all_committed = len(jobs) == len(bundle.steps)
    # A missing job record is not proof that sbatch never accepted the job:
    # the submitter can die between scheduler acceptance and durable publish.
    # Neither finalizer context nor terminal state for the recorded subset may
    # turn that ambiguity into permission to release workspace ownership.
    settled = len(jobs) == len(bundle.steps) and dataset_settled
    for index, frozen in enumerate(bundle.steps):
        planned = plan.attempt(frozen.name)
        attempt_id = _latest_attempt(submission_dir, planned)
        final_path = _record_path(submission_dir, attempt_id)
        started_path = _record_path(submission_dir, attempt_id, "started")
        diagnostic_paths = [
            _record_path(submission_dir, attempt_id, "publication-error"),
            _record_path(submission_dir, attempt_id, "requeue"),
        ]
        job = jobs.get(frozen.name)
        scheduler_state = scheduler.get(frozen.name, "UNKNOWN")
        _scheduler_outcome, terminal = _scheduler_attempt_state(scheduler_state)
        if not terminal and terminal_context:
            terminal = True
        settled = settled and terminal
        diagnostic_path = next((path for path in diagnostic_paths if path.exists()), None)
        chosen_path = diagnostic_path or (final_path if final_path.exists() else None)
        if chosen_path is not None:
            record = AttemptRecord.read(chosen_path, workflow_id=plan.workflow_id, attempt_id=attempt_id, step_path=frozen.name, bundle_digest=plan.bundle_digest)
            state = record.state
            record_path: Path | None = chosen_path
            if diagnostic_path is not None:
                # A duplicate/publication diagnostic can be evidence of an
                # unrecorded concurrent invocation. Never release ownership
                # automatically from that ambiguous state.
                settled = False
        else:
            state = _scheduler_outcome
            record = None
            record_path = started_path if started_path.exists() else None
        all_committed = all_committed and record is not None and record.committed
        if record is not None and record.committed:
            result = record.result(frozen.scope.restore())
            result.scheduler_state = scheduler_state
            result.job_id = job.job_id if job else result.job_id
            results[frozen.name] = result
        finalized.append(
            FinalizedStep(
                step_path=frozen.name,
                attempt_id=attempt_id,
                job_id=job.job_id if job else None,
                scheduler_state=scheduler_state,
                state=state,
                record=str(record_path.relative_to(submission_dir)) if record_path is not None else None,
            )
        )

    return _publish_finalization(submission_dir, bundle, plan, tuple(finalized), results, complete=all_committed and settled, settled=settled)


# How long the finalizer waits for the run lock: enough to outlast a status
# probe, which holds it for an instant, not to wait for a step.
_RUN_LOCK_WAIT = 5.0


def _finalize_external(submission_dir: Path, bundle: RecipeBundle, plan: ExecutionPlan) -> Finalization:
    """Settle a submission whose steps another engine ran.

    Holding the run lock exclusively proves that no step command is alive,
    and publishing `finalization.json` under it stops any from starting.
    """
    # Never created here: a new inode excludes nobody who holds the lost one.
    lock = run_lock(submission_dir, lock_timeout=_RUN_LOCK_WAIT, create=False)
    try:
        lock.acquire()
    except SharedLockMissingError as exc:
        raise BundleError(f"{lock.path} is missing, so nothing can show that this run's step commands have ended") from exc
    except SharedStorageError as exc:
        logger.error(
            "workflow %s was not settled: a step command, or a process it started, is still running, or the run lock cannot be checked (%s). "
            "Nothing was changed; run this command again once they have all ended",
            plan.workflow_id,
            exc,
        )
        return _external_observation(submission_dir, bundle, plan)
    try:
        existing = _published_finalization(submission_dir, plan)
        if existing is not None:
            return existing
        contained = [plan.attempt(frozen.name) for frozen in bundle.steps if _runs_in_daemon_container(frozen)]
        adrift = [step for step, phase in _reached_phases(submission_dir, contained).items() if phase == "started"]
        if adrift and plan.ownership_required:
            from shinobi.ownership import inspect_workspace

            workspace = plan.ownership_workspace or bundle.workspace
            if inspect_workspace(Path(workspace), str(plan.workflow_id)) is not None:
                logger.error(
                    "workflow %s was not settled: step(s) %s were interrupted, and their container may still be running on the node that ran them. "
                    "Nothing was changed; check there that it is gone, run `%s`, then run this command again",
                    plan.workflow_id,
                    ", ".join(adrift),
                    _force_release_command(workspace, plan.workflow_id),
                )
                return _external_observation(submission_dir, bundle, plan)
        steps, results = _external_steps(submission_dir, bundle, plan, quiescent=True)
        return _publish_finalization(submission_dir, bundle, plan, steps, results, complete=len(results) == len(steps), settled=True)
    finally:
        lock.release()


def _external_observation(submission_dir: Path, bundle: RecipeBundle, plan: ExecutionPlan) -> Finalization:
    """What an unsettled submission shows so far; never published."""
    steps, _results = _external_steps(submission_dir, bundle, plan, quiescent=False)
    return Finalization(workflow_id=plan.workflow_id, bundle_digest=plan.bundle_digest, complete=False, steps=steps)


def _external_steps(submission_dir: Path, bundle: RecipeBundle, plan: ExecutionPlan, *, quiescent: bool) -> tuple[tuple[FinalizedStep, ...], dict[str, StepResult]]:
    """Each step's state from its own records, and the committed results.

    `quiescent` says that the caller holds the run lock exclusively: then a
    step without a terminal record was interrupted or will never start.
    """
    steps: list[FinalizedStep] = []
    results: dict[str, StepResult] = {}
    phases = _reached_phases(submission_dir, plan.attempts)
    for frozen in bundle.steps:
        planned, phase = plan.attempt(frozen.name), phases[frozen.name]
        if phase in ("final", "publication-error"):
            record = _read_record(submission_dir, plan, planned, phase)
            state = record.state
            if record.committed:
                results[frozen.name] = record.result(frozen.scope.restore())
        elif phase == "started":
            state = "unknown" if quiescent else "running"
        else:
            state = "cancelled" if quiescent else "unknown"
        steps.append(
            FinalizedStep(
                step_path=frozen.name,
                attempt_id=planned.attempt_id,
                state=state,
                record=str(_record_path(submission_dir, planned.attempt_id, phase).relative_to(submission_dir)) if phase is not None else None,
            )
        )
    return tuple(steps), results


def _publish_finalization(
    submission_dir: Path,
    bundle: RecipeBundle,
    plan: ExecutionPlan,
    finalized: tuple[FinalizedStep, ...],
    results: Mapping[str, StepResult],
    *,
    complete: bool,
    settled: bool,
) -> Finalization:
    """Write the manifest of a complete run and, once settled, release
    workspace ownership and publish the canonical finalization."""
    manifest_name = None
    if complete:
        recipe = bundle.declaration()
        from shinobi.products import resolve_reference

        output_values = {name: resolve_reference(getattr(results[binding.step].outputs, binding.field), binding.selection) for name, binding in recipe.output_wiring.items()}
        root = StepResult(
            name=recipe.name,
            returncode=0,
            inputs=recipe.inputs_model(**unpack(bundle.inputs)),
            outputs=recipe.outputs_model(**output_values),
            kind="recipe",
            backend=plan.engine,
            sub_results={step.name: results[step.name] for step in bundle.steps},
        )
        manifest = build_manifest(root, backend=plan.engine)
        manifest_path = submission_dir / "manifest.json"
        # ``generated_at`` is publication time, not run identity. Independent
        # finalizers reconstruct identical run content at different instants;
        # whichever atomically publishes first supplies the canonical time.
        _write_or_read(manifest_path, manifest, compare_exclude=frozenset({"generated_at"}))
        manifest_name = manifest_path.name
    finalization = Finalization(workflow_id=plan.workflow_id, bundle_digest=plan.bundle_digest, complete=complete, steps=finalized, manifest=manifest_name)
    # An early status observation is deliberately not canonical: scheduler
    # state changes and an absent final record may appear moments later. Once
    # every attempt is terminal, persist exactly one stable reconstruction.
    if settled:
        from shinobi.ownership import inspect_workspace, release_workspace

        if plan.ownership_required:
            ownership_workspace = Path(plan.ownership_workspace or bundle.workspace)
            owner = inspect_workspace(ownership_workspace)
            if owner is not None and owner.workflow_id == str(plan.workflow_id):
                release_workspace(ownership_workspace, str(plan.workflow_id))
            elif owner is not None:
                logger.warning("not releasing workspace ownership held by newer workflow %s", owner.workflow_id)
        _write_or_read(submission_dir / "finalization.json", finalization)
    return finalization


# The largest submission record status will read. `execution.json` is the big
# one: it lists every planned attempt and every declared path access, at a few
# hundred bytes each, so this allows a plan with well over a hundred thousand
# entries. Exceeding it only makes the status `UNKNOWN`; the run is unaffected.
MAX_STATUS_RECORD_BYTES = 64 * 1024**2


def _status_record(path: Path) -> tuple[bytes, os.stat_result]:
    """One submission record as status reads it, and the stat of that file.

    Records are published as regular files by a hard link, so a symlink is
    refused along with a FIFO, a device or an oversized file: none can hang
    or redirect a listing. A missing record stays `FileNotFoundError`.
    """
    return read_regular_file(path, limit=MAX_STATUS_RECORD_BYTES)


def _job_record_paths(directory: Path) -> list[Path]:
    """The `jobs/*.json` records, empty only if `jobs/` does not exist. Not
    `glob`, which reports a directory it may not list as an empty one, and
    so would turn missing permission into a missing submission.
    """
    try:
        return sorted(path for path in (directory / "jobs").iterdir() if path.suffix == ".json")
    except FileNotFoundError:
        return []


def _status_identity(handle: Mapping[str, Any], workflow_id: str | None) -> tuple[Path, Submission, ExecutionPlan]:
    """The submission a worker handle points at, after checking it is the
    one the handle claims: an absolute directory named by a canonical
    workflow UUID that agrees with the pointer's recorded `workflow_id`,
    the caller's `workflow_id`, `submission.json` and `execution.json`.

    Raises `ValueError` (or `OSError` for an unreadable record). Reads only
    `submission.json` and `execution.json`, never the bundle.
    """
    from shinobi.offload.tracking import is_launch_id

    raw = handle.get("submission")
    if not isinstance(raw, str) or not Path(raw).is_absolute():
        raise ValueError(f"malformed handle: 'submission' must be an absolute path, got {raw!r}")
    directory = Path(raw)
    name = directory.name
    if not is_launch_id(name):
        raise ValueError(f"malformed handle: submission directory {name!r} is not a workflow id")
    for label, claimed in (("the handle", handle.get("workflow_id")), ("the run reference", workflow_id)):
        if claimed is not None and claimed != name:
            raise ValueError(f"{label} names workflow {claimed!r}, but the submission is {name}")
    submission = Submission.model_validate_json(_status_record(directory / "submission.json")[0])
    if str(submission.workflow_id) != name:
        raise ValueError(f"submission.json records workflow {submission.workflow_id}, not {name}")
    plan = ExecutionPlan.model_validate_json(_status_record(directory / "execution.json")[0])
    if (plan.workflow_id, plan.bundle_digest) != (submission.workflow_id, submission.bundle_digest):
        raise ValueError("execution.json does not belong to the submission's workflow")
    return directory, submission, plan


def _force_release_command(workspace: str, workflow_id: UUID) -> str:
    return f"stimela-ninja workspace release --workdir {shlex.quote(workspace)} --workflow-id {workflow_id} --force"


def worker_status(handle: Mapping[str, Any], *, workflow_id: str | None = None) -> RunState:
    """What became of a worker submission, observed and never acted on.

    `handle` is a worker pointer or a submission's own `handle.json`;
    `workflow_id` is the identity the handle was found under, if any. The
    published `finalization.json` is the only source of `FINISHED`: with it
    the answer needs no scheduler. Without it, the accepted-job and
    finalizer records are queried once (`query_job_states`): any job still
    active is `RUNNING`, and otherwise the state is `UNKNOWN` with a hint
    saying what is missing -- a part-way submission, a job with no terminal
    state in accounting, or a finalization nobody has published.

    For a plan another engine runs there are no jobs to query: it is
    `RUNNING` while a step command, or its tool, holds the run lock, and
    otherwise `UNKNOWN` with each step's progress and the finalize command.

    Reads only `submission.json`, `execution.json` and `finalization.json`,
    then `jobs/*.json` and `finalizer-job.json`, or for a plan another engine
    runs which attempt records exist and the run lock; never the bundle, and
    never finalizes, releases ownership or writes anything. A record that
    does not belong to this workflow, will not parse, is not a regular file
    or may not be read by this user is `UNKNOWN` with the reason. Only an
    unreachable scheduler raises (`BackendError`).
    """
    from shinobi.offload.slurm import query_job_states
    from shinobi.offload.tracking import FINISHED, RUNNING, UNKNOWN, RunState

    try:
        directory, submission, plan = _status_identity(handle, workflow_id)
        identity = (submission.workflow_id, submission.bundle_digest)
        try:
            published = _status_record(directory / "finalization.json")
        except FileNotFoundError:
            published = None
        if published is not None:
            payload, info = published
            final = Finalization.model_validate_json(payload)
            if (final.workflow_id, final.bundle_digest) != identity:
                return RunState(UNKNOWN, detail=f"finalization.json does not belong to workflow {submission.workflow_id}")
            return RunState(
                FINISHED,
                exit_code=0 if final.complete else 1,
                detail=", ".join(f"{step.step_path}={step.state}" for step in final.steps),
                finished_at=info.st_mtime,
            )
        if plan.engine == "worker":
            return _external_status(directory, plan)
        jobs = checked_job_records(
            (SubmittedJob.model_validate_json(_status_record(path)[0]) for path in _job_record_paths(directory)),
            workflow_id=submission.workflow_id,
            bundle_digest=submission.bundle_digest,
            attempts=plan.attempts,
        )
        finalizer = None
        try:
            finalizer = SubmittedFinalizer.model_validate_json(_status_record(directory / "finalizer-job.json")[0])
        except FileNotFoundError:
            pass
        if finalizer is not None:
            if (finalizer.workflow_id, finalizer.bundle_digest) != identity:
                raise ValueError(f"finalizer-job.json does not belong to workflow {submission.workflow_id}")
            if not is_slurm_job_id(finalizer.job_id):
                raise ValueError("finalizer-job.json does not hold a Slurm job id")
    except PermissionError as exc:
        # The pointer is readable by others, the records are not.
        return RunState(UNKNOWN, detail=f"the submission's records are not readable by this user, so its state cannot be shown: {exc}")
    except (OSError, ValueError) as exc:
        return RunState(UNKNOWN, detail=str(exc))

    queried = {f"step {name}": job.job_id for name, job in jobs.items()}
    if finalizer is not None:
        queried["finalizer"] = finalizer.job_id
    states = query_job_states(queried) if queried else {}
    step_states = {attempt.step_path: states.get(f"step {attempt.step_path}") for attempt in plan.attempts}
    finalizer_state = states.get("finalizer")
    shown = [f"{name}={state if state is not None else 'no job record'}" for name, state in step_states.items()]
    shown.append(f"finalize={finalizer_state if finalizer_state is not None else 'no job record'}")
    detail = ", ".join(shown)
    observed = [state for state in (*step_states.values(), finalizer_state) if state is not None]
    if any(slurm_state_name(state) in SLURM_ACTIVE_STATES for state in observed):
        return RunState(RUNNING, detail=detail)
    missing = [name for name, state in step_states.items() if state is None]
    # Finalization settles a step on the same terminality rule, so a state it
    # would not accept -- unreported or simply unfamiliar -- must not be
    # answered with "run finalize".
    unsettled = [f"{name} ({state})" for name, state in step_states.items() if state is not None and not _scheduler_attempt_state(state)[1]]
    if missing:
        hint = (
            f"incomplete submission: {len(missing)} of {len(plan.attempts)} planned job(s) have no durable scheduler record; the submitter may "
            "still be submitting them, so check that first. If it stopped part-way, look for the workflow's jobs, named after its steps, with "
            "squeue/sacct and cancel any that remain"
        )
        if plan.ownership_required:
            workspace = plan.ownership_workspace or str(directory)
            hint += (
                f", then `stimela-ninja workspace inspect --workdir {shlex.quote(workspace)} --workflow-id {submission.workflow_id}` and, once nothing is left running, "
                f"`{_force_release_command(workspace, submission.workflow_id)}`"
            )
    elif unsettled:
        hint = f"Slurm reports no recognised terminal state for {', '.join(unsettled)}; accounting must report one for every step before finalizing"
    else:
        hint = f"finalization.json not published; run: {shlex.join(finalizer_argv(plan.worker, directory))}"
    return RunState(UNKNOWN, detail=f"{detail}; {hint}")


def _external_status(directory: Path, plan: ExecutionPlan) -> RunState:
    """The unfinalized state of a submission another engine runs, from its
    attempt records and run lock; there is no scheduler to ask.
    """
    from shinobi.offload.tracking import RUNNING, UNKNOWN, RunState

    progress = {"final": "finished", "publication-error": "failed", "started": "started", None: "not started"}
    detail = ", ".join(f"{step}={progress[phase]}" for step, phase in _reached_phases(directory, plan.attempts).items())
    held = lock_held(run_lock(directory).path)
    if held:
        return RunState(RUNNING, detail=detail)
    running = "no step command is running" if held is False else "the run lock cannot be checked"
    command = shlex.join(finalizer_argv(plan.worker, directory))
    return RunState(UNKNOWN, detail=f"{detail}; {running}; finalization.json not published; once the engine will start no more steps, run: {command}")


def follow_worker(
    handle: Mapping[str, Any],
    *,
    workflow_id: str | None = None,
    lines: int = 40,
    wait: bool = True,
    stop: threading.Event | None = None,
) -> Iterator[str]:
    """Stream a worker submission's Slurm logs from the shared filesystem.

    The files are exactly `logs/<step>.out` and `logs/<step>.err` for each
    planned step, then `logs/finalize.out` and `logs/finalize.err` -- the
    paths the compiled scripts write. Nothing is globbed, and a step whose
    recorded name is not a safe Slurm name is skipped, never opened. Ends
    as `tracking.follow_files` does, with `worker_status` as its liveness
    check. Raises `BackendError` when the handle does not identify a
    submission.
    """
    from shinobi.exceptions import BackendError
    from shinobi.offload.tracking import follow_files

    try:
        directory, _submission, plan = _status_identity(handle, workflow_id)
    except (OSError, ValueError) as exc:
        raise BackendError(f"cannot follow worker submission: {exc}") from None
    if plan.engine == "worker":
        raise BackendError(f"this run has no log files: each step's output is in its record, {directory}/attempts/<attempt-id>/final.json")
    logs = directory / "logs"
    names: list[str] = []
    for attempt in plan.attempts:
        try:
            safe_slurm_name(attempt.step_path, "step name")
        except ValueError:
            continue
        if "\n" not in attempt.step_path:  # `$` in the shared pattern also matches before a final newline
            names.append(attempt.step_path)
    paths = list(dict.fromkeys(logs / f"{name}{suffix}" for name in (*names, "finalize") for suffix in (".out", ".err")))
    yield from follow_files(
        lambda: paths,
        root=logs,
        lines=lines,
        wait=wait,
        stop=stop,
        state=lambda: worker_status(handle, workflow_id=workflow_id),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m shinobi.offload.worker")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--submission", type=Path, required=True)
    run.add_argument("--step", required=True)
    run.add_argument("--attempt-id", type=UUID, required=True)
    final = sub.add_parser("finalize")
    final.add_argument("--submission", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "run":
        plan = ExecutionPlan.model_validate_json((args.submission / "execution.json").read_text())
        if plan.engine == "worker":
            # The tool has its own session, so an engine that cancels this
            # command would leave it running and the run open. Slurm kills
            # everything in a job itself.
            install_signal_handlers()
        return execute_step(args.submission, args.step, args.attempt_id)
    finalized = finalize_submission(args.submission)
    return 0 if finalized.complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
