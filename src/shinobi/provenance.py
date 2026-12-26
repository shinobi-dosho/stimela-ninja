"""Run manifest: a static, self-contained record of a run.

Emitted once per top-level run, the manifest freezes everything reproducible
about that run -- every step's resolved inputs and outputs, the backend, and,
when pinning is on, the digest of each container image that actually executed
(pin-then-run guarantees the recorded digest is the one that ran; see
`backends.container._pin_image`).

`pinned` is True only when every containerized step ran a digest-resolved
image. A run that can't honestly claim reproducibility -- a native step, an
unpinnable local-built image, an offline resolution -- reports `pinned:
false` rather than implying a reproducibility it doesn't have.

A recipe that fails, unless it was interrupted, normally leaves a *partial*
manifest: its returncode is non-zero, only the steps that produced a result
are in it (see `steps.dispatch._attach_partial_result`), and `error` says
what the run raised and which step ended it.
"""

from __future__ import annotations

import json
import os
import secrets
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, computed_field

from shinobi import __version__ as _shinobi_version
from shinobi.resources import Resources
from shinobi.results import StepResult
from shinobi.storage import publish_new_file

if TYPE_CHECKING:
    from shinobi.config import AppConfig
    from shinobi.steps.schema import Scope


def _jsonable(model: BaseModel) -> dict[str, Any]:
    """Dump a pydantic model to JSON-safe primitives, degrading anything not
    natively serializable (e.g. a MUTABLE input field holding a live Python
    object) to its `str` form instead of failing the whole manifest.
    """
    return json.loads(json.dumps(model.model_dump(mode="python"), default=str))


class StepRecord(BaseModel):
    """One step's frozen contribution to a run: its resolved inputs and
    outputs plus the container provenance (`kind` stamped explicitly at the
    source, never inferred). `steps` holds a recipe's sub-steps in
    declaration order.
    """

    name: str
    kind: str
    returncode: int
    cached: bool
    # True for an unrolled loop iteration that ran after the loop had
    # converged. Defaulted so manifests written before loops existed still
    # load. This is what makes the manifest an exact record of how many
    # cycles a run actually performed, as opposed to how many it declared.
    skipped: bool = False
    backend: str | None = None
    image: str | None = None
    image_digest: str | None = None
    containerized: bool = False
    # The venv this step ran in and its version-parity digest. A step with
    # `venv` set is always reported unpinned (`RunManifest.pinned`) -- the
    # digest is informational, not an OS-level pin. Defaulted so manifests
    # written before the venv backend existed still load.
    venv: str | None = None
    venv_digest: str | None = None
    sandboxed: bool = False
    sandbox_path: str | None = None
    code_digest: str | None = None
    worker_digest: str | None = None
    job_id: str | None = None
    scheduler_state: str | None = None
    # What the step declared it needed, if anything. Purely diagnostic: it is
    # what turns a post-mortem `returncode -9` into "SIGKILL, and it had
    # declared 200GiB". Deliberately NOT restored by `apply_manifest_pins` --
    # a footprint describes the box a run happened on, not the run itself, so
    # replaying it elsewhere should use that machine's own declaration.
    resources: Resources | None = None
    inputs: dict[str, Any]
    outputs: dict[str, Any]
    steps: list["StepRecord"] = []
    container_tmp_host: str | None = None
    container_tmp_inside: str | None = None


class RunError(BaseModel):
    """What a failed recipe raised, for its partial manifest.

    `type` is the exception's class name and `message` its `str`. `step` is
    the path of step names from the root recipe to the step whose failure
    ended the run, as the `StepRecord` names spell it, with a scatter slice
    written `name[3]`; it is None when no step failed, as when the recipe's
    own outputs did not validate. The step may be absent from the records: a
    step that raised has none.
    """

    type: str
    message: str
    step: list[str] | None = None


class RunManifest(BaseModel):
    """The whole run, frozen. `stimela_version` and `cab_repo_commit` are
    nullable and only populated once those provenance sources are wired --
    they are honest nulls, never fabricated. `target` records the CLI target
    string ('path/to/file.py:name' or 'pkg.mod:name') that produced the run,
    so `stimela-ninja replay` can find the recipe again; it is null for programmatic
    runs and manifests written before the field existed. `error` is set only
    by a recipe that failed (see `RunError`); it is additive, so manifests
    written before it existed still load.
    """

    schema_version: int = 1
    shinobi_version: str
    stimela_version: str | None = None
    cab_repo_commit: str | None = None
    target: str | None = None
    builder_origin: dict[str, Any] | None = None
    generated_at: datetime
    backend: str
    returncode: int
    root: StepRecord
    error: RunError | None = None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def pinned(self) -> bool:
        """False if any step that ran *inside a container* lacks a resolved
        image digest, or ran in a *venv* at all. Keyed on `containerized`
        (not the backend name) so Slurm-under-apptainer counts, and a native
        cab whose image is mere metadata does not. A venv step is always
        unpinned: its `venv_digest` is version-parity, not an OS-level image
        pin, so it never earns the reproducibility claim a pinned container
        does (see `backends.venv`).
        """

        def ok(record: StepRecord) -> bool:
            self_ok = ((not record.containerized) or record.image_digest is not None) and record.venv is None
            return self_ok and all(ok(child) for child in record.steps)

        return ok(self.root)

    def write(self, path: Path) -> Path:
        """Publish the manifest at `path` (parent dirs created), returning it.

        The file never replaces another: an existing `path` raises
        `FileExistsError`. It appears complete or not at all, except on a
        filesystem without hard links, where it is written in place (see
        `storage.publish_new_file`'s `exclusive_fallback`).
        """
        payload = self.model_dump_json(indent=2).encode()
        return publish_new_file(path, lambda stream: stream.write(payload), durability="parent", exclusive_fallback=True, mode=0o666)


def _record(result: StepResult, name: str | None = None, *, recursive: bool = True) -> StepRecord:
    """Walk a `StepResult` (and its `sub_results`) into a `StepRecord` tree.

    `name` overrides `result.name`: a recipe's `sub_results` are keyed by the
    *step* name (the `StepRef.name` replay matches on), while each value's
    own `.name` is the underlying cab's -- ambiguous when one cab backs
    several steps.
    """
    return StepRecord(
        name=name or result.name,
        kind=result.kind,
        returncode=result.returncode,
        cached=result.cached,
        skipped=result.skipped,
        backend=result.backend,
        image=result.image,
        image_digest=result.image_digest,
        containerized=result.containerized,
        venv=result.venv,
        venv_digest=result.venv_digest,
        sandboxed=result.sandboxed,
        sandbox_path=result.sandbox_path,
        container_tmp_host=result.container_tmp_host,
        container_tmp_inside=result.container_tmp_inside,
        code_digest=result.code_digest,
        worker_digest=result.worker_digest,
        job_id=result.job_id,
        scheduler_state=result.scheduler_state,
        resources=result.resources,
        inputs=_jsonable(result.inputs),
        outputs=_jsonable(result.outputs),
        steps=[_record(sub, name=key) for key, sub in (result.sub_results or {}).items()] if recursive else [],
    )


def build_manifest(result: StepResult, *, backend: str, target: str | None = None, builder_origin: dict[str, Any] | None = None, error: RunError | None = None) -> RunManifest:
    """Build a `RunManifest` freezing the `result` of a top-level run, which is
    a partial one, with its `error`, if a recipe failed.
    """
    return RunManifest(
        shinobi_version=_shinobi_version,
        target=target,
        builder_origin=builder_origin,
        generated_at=datetime.now(timezone.utc),
        backend=backend,
        returncode=result.returncode,
        root=_record(result),
        error=error,
    )


def load_manifest(path: Path) -> RunManifest:
    """Read and validate a run manifest from `path`."""
    return RunManifest.model_validate_json(path.read_text())


def unpinned_steps(record: StepRecord) -> list[str]:
    """Names of every step in `record`'s tree that makes `RunManifest.pinned`
    false -- ran containerized but has no resolved image digest, or ran in a
    venv (always unpinned) -- named so a refusal to replay can say which ones.
    """
    names: list[str] = []
    if (record.containerized and record.image_digest is None) or record.venv is not None:
        names.append(record.name)
    for child in record.steps:
        names.extend(unpinned_steps(child))
    return names


def apply_manifest_pins(scope: "Scope", record: StepRecord) -> "Scope":
    """Return a copy of `scope` with every containerized step's image forced
    to the `repo@sha256:...` its manifest `record` recorded, so a replay runs
    exactly the images of the original run (an already-digest-pinned ref
    passes through pin-then-run without a registry round-trip). A venv step is
    likewise forced to the venv `record` recorded, so a replay runs the venv
    that originally ran rather than whatever the current declaration carries
    (a venv is always unpinned, so this only takes effect under
    `--allow-unpinned`).

    Recipe sub-steps are matched to `record.steps` by name; any shape
    difference -- the recipe changed since the manifest was written, or the
    recorded run stopped before finishing -- raises `ReplayError` rather than
    replaying something other than what the manifest froze. Never mutates
    `scope`, and every node of the returned tree is a fresh instance (even
    steps left unchanged), so the pinned tree shares no Scope objects with
    the original.
    """
    from shinobi.backends.container import _with_digest
    from shinobi.exceptions import ReplayError
    from shinobi.steps.schema import Recipe

    if isinstance(scope, Recipe) != (record.kind == "recipe"):
        raise ReplayError(
            f"step {record.name!r}: manifest records a {record.kind}, but the target "
            f"now resolves to a {type(scope).__name__} -- the code has changed shape "
            "since this manifest was written"
        )
    if isinstance(scope, Recipe):
        by_name = {rec.name: rec for rec in record.steps}
        current = {ref.name for ref in scope.steps}
        if extra := sorted(set(by_name) - current):
            raise ReplayError(f"manifest step(s) {extra} no longer exist in recipe {scope.name!r} -- the recipe has changed since this manifest was written")
        if missing := sorted(current - set(by_name)):
            raise ReplayError(
                f"recipe {scope.name!r} step(s) {missing} are not in the manifest -- "
                "either the recipe gained steps since the manifest was written, or the "
                "recorded run failed/stopped before reaching them; such a run cannot "
                "be replayed exactly"
            )
        new_steps = [ref.model_copy(update={"step": apply_manifest_pins(ref.step, by_name[ref.name])}) for ref in scope.steps]
        # `output_wiring` is the rest of Recipe's mutable builder surface --
        # give the copy its own dict so `set_output` on one can't leak into
        # the other.
        return scope.model_copy(update={"steps": new_steps, "output_wiring": dict(scope.output_wiring)})
    updates: dict[str, Any] = {}
    if record.venv is not None:
        # Replay a venv step using the venv that originally ran, not whatever
        # the current scope declaration happens to carry.
        updates["venv"] = record.venv
    if record.containerized and record.image_digest and record.image:
        if not record.image.endswith(".sif"):
            updates["image"] = _with_digest(record.image, record.image_digest)
        # A .sif's recorded digest is a content hash of the local file, not a
        # registry ref -- the path already names the exact image, so there is
        # nothing to rewrite.
    return scope.model_copy(update=updates)


def run_manifest_path(config: "AppConfig", name: str) -> Path:
    """Destination for a run's manifest: `{provenance.dir}/{name}.{utc}.{random}.run.json`.
    The random part is fresh on every call, so no two runs share a name,
    whatever process or host they ran in. Within one second the names are
    therefore in no particular order; `generated_at` is.
    """
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return Path(config.provenance.dir) / f"{name}.{ts}.{secrets.token_hex(8)}.run.json"


def emit_run_manifest(
    result: StepResult,
    config: "AppConfig",
    *,
    backend: str,
    target: str | None = None,
    builder_origin: dict[str, Any] | None = None,
    error: RunError | None = None,
) -> Path | None:
    """Write the manifest of a top-level run, returning its path.

    The one place a run manifest is built and written. Callers gate on the
    resolved `ProvenanceMode.manifest`; this stays best-effort -- a provenance
    failure warns and returns None but never fails the run.
    """
    path = None
    try:
        manifest = build_manifest(result, backend=backend, target=target, builder_origin=builder_origin, error=error)
        path = run_manifest_path(config, result.name)
        return manifest.write(path)
    except Exception as exc:  # noqa: BLE001 -- provenance must not break a run
        # `publish_new_file` raises a failed sync after the link like any
        # other failure. The name is fresh, so a file there now is this one.
        if path is not None and not isinstance(exc, FileExistsError) and os.path.lexists(path):
            warnings.warn(f"run manifest for {result.name!r} was written to {path} but may not be durable: {exc}", stacklevel=2)
        else:
            warnings.warn(f"failed to write run manifest for {result.name!r}: {exc}", stacklevel=2)
        return None
