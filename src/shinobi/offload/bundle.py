"""Experimental M1 plan protocol; no scheduler submission or worker execution.

A bundle is a frozen declaration, not evidence that any step ran. Reading
one reconstructs only framework schemas, never imports its captured code.
Paths remain relative to the recorded shared workspace, not the bundle dir.
Dataset-bearing bundles retain a preparation marker until the side-effecting
Slurm preparation stage freezes their compute-side lifecycle contract.
"""

from __future__ import annotations

from shinobi.products import Coordinate

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import Field, model_serializer, JsonValue, ValidationError, model_validator

from shinobi import __version__
from shinobi.backends.venv import resolve_venv
from shinobi.config import AppConfig
from shinobi.dataset_access import scope_tree_has_dataset_contract
from shinobi.fits_access import scope_tree_has_fits_contract
from shinobi.graph import check_offloadable
from shinobi.offload._codec import BundleError, ModelSpec, WireModel, pack, unpack
from shinobi.offload.code import CodeBundle, capture_code
from shinobi.storage import publish_new_file
from shinobi.steps.dispatch import _prepare_inputs
from shinobi.steps.pyfunc import PystepCallable
from shinobi.steps.schema import Cab, InputRef, LoopIteration, OutputRef, Recipe, ScatterSpec, SlurmPlacement, Scope, StepRef


def fingerprint(model: WireModel) -> str:
    """Canonical content identity, independent of dictionary insertion order."""
    data = json.dumps(model.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def write_new(path: Path, model: WireModel) -> Path:
    """Publish a complete, fsynced JSON file without replacing another record.

    The temporary inode and final link live on the same shared filesystem.
    Readers see no final file until its content is complete. A crash before
    publication leaves no committed record, never an inferred success.
    All parent entries are synced before returning, including directories
    created by this call or by submission staging. Sync failures propagate.
    """
    return write_new_stream(path, lambda stream: stream.write(model.model_dump_json(indent=2).encode()))


def write_new_stream(path: Path, writer) -> Path:
    """Publish writer-produced bytes with the same no-replace durability contract.

    The shared primitive `shinobi.storage.publish_new_file` with its
    ``"ancestry"`` policy: the whole parent chain is synced after the link,
    and there is no fallback when hard links are unavailable.
    """
    return publish_new_file(path, writer, durability="ancestry")


class ScopeSpec(WireModel):
    kind: Literal["cab", "pyfunc", "recipe"]
    inputs: ModelSpec
    outputs: ModelSpec
    settings: dict[str, JsonValue]
    cab_semantics: JsonValue = Field(default=None, exclude_if=lambda value: value is None)

    @classmethod
    def capture(cls, scope: Scope) -> ScopeSpec:
        from shinobi.derived import validate_derived_read_scope

        validate_derived_read_scope(scope)
        kinds = {Cab: "cab", Scope: "pyfunc", Recipe: "recipe"}
        if type(scope) not in kinds:
            raise BundleError(f"custom scope {type(scope).__name__!r} cannot be frozen")
        settings = scope.model_dump(mode="python", exclude={"inputs_model", "outputs_model", "steps", "output_wiring", "max_workers"})
        # ``model_dump`` recursively turns these public contract models into
        # plain dictionaries. Preserve their type at the closed codec boundary
        # so restore can validate them as DatasetAccess rather than transport
        # their Enum values as arbitrary Python objects.
        settings["dataset_accesses"] = scope.dataset_accesses
        settings.pop("fits_accesses", None)
        if scope.fits_accesses:
            settings["fits_accesses"] = scope.fits_accesses
        from shinobi.cache import cab_semantic_identity

        return cls(
            cab_semantics=cab_semantic_identity(scope) if type(scope) is Cab else None,
            kind=kinds[type(scope)],
            inputs=ModelSpec.capture(scope.inputs_model),
            outputs=ModelSpec.capture(scope.outputs_model),
            settings={k: pack(v) for k, v in settings.items()},
        )

    def restore(self) -> Scope:
        constructor = {"cab": Cab, "pyfunc": Scope, "recipe": Recipe}[self.kind]
        forbidden = {"inputs_model", "outputs_model", "steps", "output_wiring", "max_workers"}
        unknown = self.settings.keys() - (constructor.model_fields.keys() - forbidden)
        if unknown:
            raise BundleError(f"unsupported scope settings: {sorted(unknown)}")
        scope = constructor(inputs_model=self.inputs.restore(), outputs_model=self.outputs.restore(), **{k: unpack(v) for k, v in self.settings.items()})
        if self.kind == "cab" and self.cab_semantics is not None:
            from shinobi.cache import cab_semantic_identity

            if cab_semantic_identity(scope) != self.cab_semantics:
                raise BundleError("cab schema/formatter semantics differ from the frozen bundle")
        return scope


class Binding(WireModel):
    """An explicit recipe-input or producing-step output address."""

    field: str
    step: str | None = None
    selection: dict[str, Coordinate] | None = None

    @model_serializer(mode="wrap")
    def _old_shape(self, handler):
        values = handler(self)
        if self.selection is None:
            values.pop("selection", None)
        return values

    @classmethod
    def capture(cls, ref: InputRef | OutputRef) -> Binding:
        return cls(field=ref.field, step=ref.step if isinstance(ref, OutputRef) else None, selection=ref.selection if isinstance(ref, OutputRef) else None)

    def restore(self) -> InputRef | OutputRef:
        return InputRef(field=self.field) if self.step is None else OutputRef(step=self.step, field=self.field, selection=self.selection)


class FrozenStep(WireModel):
    name: str
    scope: ScopeSpec
    params: JsonValue
    wiring: dict[str, Binding | tuple[Binding, ...]]
    after: tuple[str, ...]
    loop: LoopIteration | None = None
    backend: Literal["native", "docker", "podman", "apptainer", "venv"]
    tool_venv: str | None = None
    tool_venv_digest: str | None = None
    image_digest: str | None = None
    code: CodeBundle | None = None
    pystep_is_empty: bool | None = None
    pystep_wants_ctx: bool | None = None

    children: tuple[FrozenStep, ...] | None = Field(default=None, exclude_if=lambda value: value is None)
    output_wiring: dict[str, Binding] | None = Field(default=None, exclude_if=lambda value: value is None)
    max_workers: int | None = Field(default=None, exclude_if=lambda value: value is None)
    scatter: ScatterSpec | None = Field(default=None, exclude_if=lambda value: value is None)
    placement: SlurmPlacement | None = Field(default=None, exclude_if=lambda value: value is None)

    def declaration(self) -> StepRef:
        """Reconstruct graph data only. A pystep here is NOT executable."""
        scope = self.scope.restore()
        if isinstance(scope, Recipe):
            scope.steps = [child.declaration() for child in self.children or ()]
            scope.output_wiring = {k: v.restore() for k, v in (self.output_wiring or {}).items()}
            scope.max_workers = self.max_workers
        return StepRef(
            name=self.name,
            step=scope,
            params=unpack(self.params),
            wiring={k: [b.restore() for b in v] if isinstance(v, tuple) else v.restore() for k, v in self.wiring.items()},
            after=list(self.after),
            loop=self.loop,
            scatter=self.scatter,
            placement=self.placement,
        )


class RecipeBundle(WireModel):
    schema_version: Literal[1, 2, 3, 4] = 1
    worker_protocol: Literal[1] = 1
    shinobi_version: str = __version__
    workspace: str
    recipe: ScopeSpec
    inputs: JsonValue
    config: dict[str, JsonValue]
    cache_override: bool | None = None
    cache_dir_override: str | None = None
    steps: tuple[FrozenStep, ...]
    output_wiring: dict[str, Binding]
    max_workers: int | None = None
    execution_blocked_reason: str | None = None

    @model_validator(mode="after")
    def _validate_plan(self) -> RecipeBundle:
        if not Path(self.workspace).is_absolute() or self.recipe.kind != "recipe":
            raise BundleError("a bundle needs an absolute shared workspace and a recipe root")
        recipe = self.declaration()
        family_features = uses_products(recipe)
        cab_scopes = [step.scope for step in self.steps if step.scope.kind == "cab"]
        if self.schema_version == 4:
            pass  # recursive declarations are validated below
        elif self.schema_version == 3:
            if not cab_scopes or any(scope.cab_semantics is None for scope in cab_scopes):
                raise BundleError("bundle schema version 3 requires frozen semantics for every cab")
        elif any(scope.cab_semantics is not None for scope in cab_scopes):
            raise BundleError("frozen cab semantics require bundle schema version 3")
        elif self.schema_version != (2 if family_features else 1):
            raise BundleError("family declarations/selections require bundle schema version 2; ordinary historical bundles retain version 1")
        has_datasets = scope_tree_has_dataset_contract(recipe) or scope_tree_has_fits_contract(recipe)
        if has_datasets != (self.execution_blocked_reason is not None):
            raise BundleError("dataset-bearing bundles must carry their compute-lifecycle preparation marker")
        for value in self.config.values():
            unpack(value)  # also validate tagged/finite configuration on read
        # Do not apply legacy eligibility: declarations intentionally have
        # no live Python adapters, including for captured pysteps.
        from shinobi.graph import build_graph

        build_graph(recipe)
        _prepare_inputs(recipe, unpack(self.inputs))
        for step in walk_frozen(self.steps):
            if self.schema_version != 4 and (
                step.children is not None or step.scatter is not None or step.placement is not None or step.output_wiring is not None or step.max_workers is not None
            ):
                raise BundleError("recursive declarations require bundle schema version 4")
            if (step.scope.kind == "pyfunc") != (step.code is not None):
                raise BundleError(f"step {step.name!r}: pystep code and scope kind disagree")
            if (step.code is not None) != (step.pystep_is_empty is not None and step.pystep_wants_ctx is not None):
                raise BundleError(f"step {step.name!r}: pystep adapter metadata and code disagree")
            if step.scope.kind == "recipe":
                if self.schema_version != 4 or step.children is None or step.output_wiring is None:
                    raise BundleError("nested recipes require recursive bundle schema version 4")
            elif step.children is not None or step.output_wiring is not None:
                raise BundleError("only recipe nodes can contain children")
            if self.schema_version == 4 and step.scope.kind == "cab" and step.scope.cab_semantics is None:
                raise BundleError("recursive cabs require frozen semantics")
            if step.backend == "venv" and (not step.tool_venv or not Path(step.tool_venv).is_absolute()):
                raise BundleError(f"step {step.name!r}: venv execution needs a resolved shared tool environment")
            if step.tool_venv_digest is not None and step.backend != "venv":
                raise BundleError(f"step {step.name!r}: tool-venv digest does not describe venv execution")
            image = unpack(step.scope.settings["image"]) if "image" in step.scope.settings else None
            if step.image_digest is not None and (not image or step.backend not in ("docker", "podman", "apptainer") or not step.image_digest.startswith("sha256:")):
                raise BundleError(f"step {step.name!r}: image digest does not describe its container execution")
            if self.schema_version != 4 and step.code is not None and step.backend != "venv" and (step.backend == "native" or not image):
                raise BundleError(f"step {step.name!r}: a pystep must execute in an image or venv, never in-process")
        return self

    def declaration(self) -> Recipe:
        recipe = self.recipe.restore()
        if not isinstance(recipe, Recipe):
            raise BundleError("bundle root is not a Recipe")
        recipe.steps = [step.declaration() for step in self.steps]
        recipe.output_wiring = {k: b.restore() for k, b in self.output_wiring.items()}
        recipe.max_workers = self.max_workers
        return recipe

    @property
    def digest(self) -> str:
        return fingerprint(self)

    @classmethod
    def read(cls, path: Path) -> RecipeBundle:
        return cls.model_validate_json(path.read_text(encoding="utf-8"))

    def stage(self, root: Path) -> Path:
        """Create a unique submission directory; never name it from user steps.

        No runtime or image is resolved here yet. Submission preparation
        must provision the matching worker and verify tool environments. The
        newly allocated UUID directory is transactional: any staging failure
        removes it. The shared ``root`` may remain as an empty directory.
        """
        # Revalidate after any accidental edits to nested Python dictionaries.
        snapshot = type(self).model_validate_json(self.model_dump_json())
        digest = snapshot.digest  # validate the full identity before any writes
        root.mkdir(parents=True, exist_ok=True)
        workflow_id = uuid4()
        directory = root / str(workflow_id)
        directory.mkdir()
        try:
            for index, step in enumerate(walk_frozen(snapshot.steps)):
                if step.code is not None:
                    step.code.write(directory / "code" / str(index))
            write_new(directory / "bundle.json", snapshot)
            write_new(directory / "submission.json", Submission(workflow_id=workflow_id, bundle_digest=digest))
        except BaseException:
            shutil.rmtree(directory)
            raise
        return directory


# Entries whose presence marks a directory as a staged submission: `stage`
# always writes the first two; worker and mixed preparation and submission
# add the rest. Cleanup that removes launch directories must leave any
# directory holding one of these alone -- it is the frozen record of a
# submission, not a disposable launch handle.
SUBMISSION_RECORDS = frozenset({"bundle.json", "submission.json", "execution.json", "mixed.json", "submission-claim.json", "launch.json", "jobs"})


class Submission(WireModel):
    schema_version: Literal[1] = 1
    workflow_id: UUID
    bundle_digest: str
    worker_protocol: Literal[1] = 1
    worker_version: str = __version__


def freeze_recipe(
    recipe: Recipe,
    inputs: dict[str, Any],
    *,
    config: AppConfig,
    workspace: Path,
    code_roots: tuple[Path, ...] = (),
    include_modules: tuple[str, ...] = (),
    cache: bool | None = None,
    cache_dir: str | None = None,
) -> RecipeBundle:
    """Freeze declarations without writing files, running tools or resolving pins.

    Configuration is explicit so compilation never consults a new ambient
    config. All schemas are checked before input validation can run a user
    validator or default factory. Wired values are fully validated later,
    when their producers have committed; known inputs are validated here.
    """
    check_offloadable(recipe, worker=True, allow_dataset_planning=True)
    root = ScopeSpec.capture(recipe)
    scopes = [ScopeSpec.capture(ref.step) for ref in recipe.steps]
    prepared = _prepare_inputs(recipe, inputs)
    steps = []
    for ref, spec in zip(recipe.steps, scopes):
        backend = ref.step.backend or recipe.backend or config.backend.default
        if backend not in ("native", "docker", "podman", "apptainer", "venv"):
            raise BundleError(f"step {ref.name!r}: unsupported worker tool backend {backend!r}")
        venv = resolve_venv(ref.step.venv, config) if backend == "venv" else None
        if backend == "venv" and venv is None:
            raise BundleError(f"step {ref.name!r}: no tool venv declared; native fallback is forbidden")
        known = dict(ref.params)
        deferred = set()
        for name, source in ref.wiring.items():
            refs = source if isinstance(source, list) else [source]
            if any(isinstance(r, OutputRef) for r in refs):
                deferred.add(name)
                known.pop(name, None)
            else:
                values = [prepared[r.field] for r in refs]
                known[name] = values if isinstance(source, list) else values[0]
        try:
            ref.step.inputs_model(**known)
        except ValidationError as exc:
            # A not-yet-produced value may be missing, but no other input
            # failure is deferred. Aliases are intentionally reported by
            # their pydantic location, rather than guessed from names.
            if any(e["type"] != "missing" or len(e["loc"]) != 1 or e["loc"][0] not in deferred for e in exc.errors()):
                raise BundleError(f"step {ref.name!r}: invalid known inputs: {exc}") from exc
        code = capture_code(ref.func.__wrapped__, roots=code_roots, include=include_modules) if isinstance(ref.func, PystepCallable) else None
        pystep = ref.func if isinstance(ref.func, PystepCallable) else None
        steps.append(
            FrozenStep(
                name=ref.name,
                scope=spec,
                params=pack(ref.params),
                wiring={k: tuple(Binding.capture(b) for b in v) if isinstance(v, list) else Binding.capture(v) for k, v in ref.wiring.items()},
                after=tuple(ref.after),
                loop=ref.loop.model_copy(deep=True) if ref.loop else None,
                backend=backend,
                tool_venv=str(venv) if venv else None,
                code=code,
                pystep_is_empty=pystep.is_empty if pystep else None,
                pystep_wants_ctx=pystep.wants_ctx if pystep else None,
            )
        )
    blocked = (
        "MSv2 dataset contracts require compute-side lifecycle preparation before submission"
        if scope_tree_has_dataset_contract(recipe) or scope_tree_has_fits_contract(recipe)
        else None
    )
    family_features = uses_products(recipe)
    return RecipeBundle(
        schema_version=3 if any(scope.kind == "cab" for scope in scopes) else 2 if family_features else 1,
        workspace=str(workspace.resolve()),
        recipe=root,
        inputs=pack(prepared),
        config={k: pack(v) for k, v in config.model_dump(mode="python").items()},
        cache_override=cache,
        cache_dir_override=cache_dir,
        steps=tuple(steps),
        output_wiring={k: Binding.capture(v) for k, v in recipe.output_wiring.items()},
        max_workers=recipe.max_workers,
        execution_blocked_reason=blocked,
    )


def uses_products(recipe):
    from shinobi.products import framework_type
    from shinobi._annotations import walk_model_annotations

    scopes = [recipe, *(ref.step for ref in recipe.steps)]
    return (
        any(meta.family for scope in scopes for meta in scope.field_meta.values())
        or any(framework_type(node.annotation) for scope in scopes for model in (scope.inputs_model, scope.outputs_model) for node in walk_model_annotations(model))
        or any(ref.selection is not None for ref in recipe.output_wiring.values())
        or any(
            getattr(source, "selection", None) is not None
            for ref in recipe.steps
            for sources in ref.wiring.values()
            for source in (sources if isinstance(sources, list) else [sources])
        )
    )


def walk_frozen(steps):
    """Stable preorder addresses for frozen source trees."""
    for step in steps:
        yield step
        yield from walk_frozen(step.children or ())
