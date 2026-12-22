"""Dispatch for the step model.

`_dispatch` is the single entry point (used by `Scope.__call__`,
`StepRef.__call__`, and `_run_recipe` for sub-steps). It builds an
`ExecContext`, runs the orchestration function (if any), and enforces the
strict return contract. `ExecContext.run` merges overrides, validates and
mutability-processes the inputs, resolves the backend, and executes via
`_run_cab`/`_run_recipe`.

Backend resolution priority: explicit `backend` arg > the scope's own
`backend` > the enclosing recipe's backend > `AppConfig.load().backend.default`.
"""

from __future__ import annotations

import builtins
import copy
import heapq
import importlib
import logging
import threading
import warnings
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import ExitStack
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, Callable, Sequence

from pydantic import BaseModel, Field, ValidationError, create_model
from shinobi._input_schema import validate_input_model, validate_scope_input_models
from shinobi.backends._stream import (
    INTERRUPT_POLL_SECONDS,
    TeardownIncomplete,
    display_label,
    exception_chain,
    refuse_if_stopped,
    run_for,
    run_start,
    stop_on_interrupt,
    termination_count,
)
from shinobi.cache import (
    ExecutionIdentity,
    ProvenanceKey,
    combine_keys,
    compute_cache_key,
    product_contract,
    get_cache_manifest,
    invalidate_path_hashes,
    resolve_input_keys,
    set_content_sample,
)
from shinobi.snapshots import SnapshotGuard, announce_run, eligible_fields, get_journal, mutation_paths, new_run_id, reconcile, singleton_boundary_fields
from shinobi.config import AppConfig
from shinobi.exceptions import BackendError, CabRunError, DatasetLifecycleUnavailableError, DatasetLifecycleViolationError, ParameterError, ShinobiError, StepError
from shinobi.graph import build_graph
from shinobi.policies import build_argv, is_executable_flavour, require_executable_flavour, require_executable_steps
from shinobi.provenance import RunError, emit_run_manifest
from shinobi.resources import Budget, Resources
from shinobi.results import BackendRun, StepResult, explain_returncode
from shinobi.sandbox import (
    ProductCapture,
    absolutize_path_inputs,
    clear_stale_outputs,
    create_sandbox,
    discard_sandbox,
    harvest_outputs,
    prepare_output_parents,
    observe_prepared_parents,
    prune_unused_parents,
    relativize_path_outputs,
    validate_harvest_paths,
)
from shinobi.steps.loops import passthrough_result, should_skip
from shinobi.steps.schema import _ProductReservations, _slice_descendants, Cab, InputRef, Mutability, OutputRef, Recipe, Scope, StepRef, validate_declared_writes, write_path_fields
from shinobi.wranglers import apply_wranglers

if TYPE_CHECKING:
    from shinobi.dataset_backends import DatasetBackendCapability
    from shinobi.fits_lifecycle import FITSBackendCapability

# Run-log records (step lifecycle + captured tool output) go through the
# `shinobi` logger hierarchy; nothing prints unless a handler is attached
# (the CLI attaches a file handler via shinobi.logsetup when
# AppConfig.log.file is set).
logger = logging.getLogger("shinobi.run")

# Instance-override registry: lets tests register a specific backend
# instance (e.g. a RecordingBackend) under a name. Anything not overridden
# here is resolved through shinobi.backends.get_backend (the real,
# class-based registry).
_STEP_BACKENDS: dict[str, Any] = {}

# Shared "this step declares nothing" footprint. Reserving it is a no-op, so
# an undeclared step never touches the budget's lock.
_NO_RESOURCES = Resources()


def _admission_demand(scope: Scope) -> Resources:
    """Reserve atomic work only; composite leaves share the same budget.

    Reserving for a Recipe as well would double-count its leaves and could
    deadlock while they wait for resources held by their parent.
    """
    return _NO_RESOURCES if isinstance(scope, Recipe) or scope.resources is None else scope.resources


# Slice index standing for "this unit is a whole step, not a scatter slice",
# used only inside the scheduler's `pending` heap. Heap entries must be
# order-comparable and `None` cannot be ordered against an int, so the
# sentinel is a number that sorts before every real slice index.
_NOT_A_SLICE = -1

# How far past a budget-blocked head the scheduler will look for work that
# fits alongside it. Purely a **performance** bound, not a correctness one:
# it stops a wide fan-out turning every refusal into a scan of the whole
# ready set. Nothing is lost by the cut-off, because the head is retried on
# every pass and the ready set is re-scanned from the front each time, so a
# candidate beyond the window is simply reconsidered on a later pass.
_BACKFILL_LOOKAHEAD = 8


def _scope_dataset_declarations(scope: Scope, prefix: str = "") -> list[str]:
    """Describe strict dataset fields in a scope tree without inspecting I/O."""

    from shinobi.dataset_access import scope_has_dataset_contract
    from shinobi.fits_access import scope_has_fits_contract

    declarations = []
    if scope_has_dataset_contract(scope):
        declarations.append(f"{prefix}{scope.name}: CASA/MS dataset contract")
    if scope_has_fits_contract(scope):
        declarations.append(f"{prefix}{scope.name}: FITS dataset contract")
    if isinstance(scope, Recipe):
        for ref in scope.steps:
            declarations.extend(_scope_dataset_declarations(ref.step, f"{prefix}{ref.name}/"))
    return declarations


def _require_scalar_fits_inputs(scope: Scope, func: Callable | None) -> None:
    from shinobi.fits_access import FITS_KINDS
    from shinobi.datasets import dataset_declarations as discover_datasets
    from shinobi.products import framework_type
    from shinobi._annotations import walk_annotation

    for name, field in scope.inputs_model.model_fields.items():
        if any(framework_type(node.annotation) for node in walk_annotation(field.annotation, descend_models=False)) and any(
            one.kind in FITS_KINDS for qualified, one in discover_datasets(scope.inputs_model).items() if qualified.split(".")[0] == name
        ):
            # Preserve the flavour refusal when previewing a bare cab that
            # also declares a FITS product family as input.
            require_executable_steps(scope, func)
            raise DatasetLifecycleUnavailableError("FITS family inputs require selecting members into declared scalar or list accesses")


def _dataset_fits_route(scope: Scope) -> bool:
    from shinobi.dataset_access import scope_tree_has_dataset_contract
    from shinobi.fits_access import scope_tree_has_fits_contract

    fits_route = scope_tree_has_fits_contract(scope)
    if fits_route and scope_tree_has_dataset_contract(scope):
        raise DatasetLifecycleUnavailableError("mixed strict FITS and MS lifecycle accesses are unsupported")
    return fits_route


def _refuse_unenforced_datasets(scope: Scope) -> None:
    declarations = _scope_dataset_declarations(scope)
    if declarations:
        raise DatasetLifecycleUnavailableError(
            "strict CASA/MSv2 dataset annotations are declarative in this release and cannot execute until "
            "validation, staging and recovery enforce the same lifecycle contract; use Path or the legacy loader "
            f"dtype 'MS' for current execution. Declared field(s): {', '.join(declarations)}"
        )


def _leaf_dataset_writes(scope: Scope) -> set[str]:
    """Dataset fields a leaf writes or creates, from declarations alone.

    Declared ``write``/``create`` accesses, plus the inferred shapes that
    access resolution would also treat as writes: an annotated output that
    is not an input (a create), and an annotated field in the shared
    mutated/write-path sets.
    """

    from shinobi.dataset_access import non_fits_dataset_writes
    from shinobi.fits_access import fits_writes, scope_has_fits_contract

    return fits_writes(scope) if scope_has_fits_contract(scope) else non_fits_dataset_writes(scope)


def _scope_tree_writes_datasets(scope: Scope) -> bool:
    if isinstance(scope, Recipe):
        return any(_scope_tree_writes_datasets(ref.step) for ref in scope.steps)
    return bool(_leaf_dataset_writes(scope))


def _strict_mutation_cache_issues(scope: Scope, cache: bool | None, recipe_cache: bool | None, cache_dir: str | None, recipe_cache_dir: str | None, config: AppConfig) -> list[str]:
    """Why a strict mutation workflow cannot name or recover its dataset states.

    Exact recovery names every predecessor and successor by the writing
    step's cache key (`shinobi.snapshots`). Caching is therefore turned on
    automatically for a strict writer -- whatever the configured default --
    and only an *explicit* ``cache=False`` refuses: the call argument
    (``ninja run --no-cache``), the writer's own ``Scope.cache`` or an
    enclosing recipe's, with the same precedence as `_dispatch`. Snapshots
    must not be ``off``, which is an explicit escape hatch rather than a
    default. Every writer must also share the workflow's cache directory:
    that is the one journal the workflow reconciles under its claim, and a
    writer journalling elsewhere would leave an interruption nobody
    recovers.
    """

    if config.cache.snapshots.mode == "off":
        return ["cache.snapshots.mode is 'off'; exact MSv2 mutation recovery needs 'auto' or 'copy'"]
    # None = nobody said; a strict writer then caches automatically.
    root = cache if cache is not None else scope.cache if scope.cache is not None else recipe_cache
    root_dir = cache_dir or scope.cache_dir or recipe_cache_dir or config.cache.dir
    issues: list[str] = []

    def visit(current: Scope, inherited: bool | None, prefix: str) -> None:
        if isinstance(current, Recipe):
            for ref in current.steps:
                child = ref.step
                # An explicit call-level disable outranks every step's own
                # setting, exactly as dispatch applies it.
                effective = False if cache is False else child.cache if child.cache is not None else inherited
                visit(child, effective, f"{prefix}{ref.name}")
            return
        if not _leaf_dataset_writes(current):
            return
        label = prefix or current.name
        if inherited is False:
            issues.append(f"writing step {label!r} has caching explicitly disabled; exact MSv2 mutation recovery names dataset states by cache key (drop --no-cache/cache=False)")
        # A child's own directory beats the recipe's resolved one in
        # `_dispatch`; only the root scope sees the explicit argument.
        if current is not scope and current.cache_dir is not None and Path(current.cache_dir).resolve() != Path(root_dir).resolve():
            issues.append(
                f"writing step {label!r} uses cache_dir {current.cache_dir!r}, not the workflow's {root_dir!r}; its journal would be outside the recovery the workflow performs"
            )

    visit(scope, root, "")
    return issues


def _dataset_execution_backends(scope: Scope, func: Callable | None, inherited: str, *, fits_route: bool) -> tuple[str, ...]:
    """Validate the deliberately small contained execution shape.

    Backend namespace/recovery support is decided separately by
    :func:`shinobi.dataset_backends.dataset_backend_capability`, so this
    walker has one job: validate the atomic/flat shape and report every
    effective route under the lifecycle, including unannotated siblings.
    Writes and creates are admitted here; whether the workflow can promise
    exact recovery for them is decided by the mutation lifecycle.
    """

    from shinobi.dataset_access import scope_has_dataset_contract, scope_tree_has_dataset_contract
    from shinobi.datasets import DatasetKind, executable_dataset_fields
    from shinobi.steps.pyfunc import PystepCallable

    from shinobi.fits_access import scope_tree_has_fits_contract, scope_has_fits_contract, FITS_KINDS

    format_name = "FITS" if fits_route else "MSv2"
    backends: set[str] = set()

    def visit(current: Scope, current_func: Callable | None, backend_name: str, *, nested: bool = False) -> None:
        has_contract = scope_has_dataset_contract(current) or scope_has_fits_contract(current)
        if isinstance(current, Recipe):
            # Recipe boundary annotations describe values crossing the
            # boundary; access contracts still belong to the atomic leaves.
            # ``Recipe`` validation already rejects recipe-level accesses.
            if current_func is not None and (scope_tree_has_dataset_contract(current) or scope_tree_has_fits_contract(current)):
                raise DatasetLifecycleUnavailableError(f"contained {format_name} execution refused: recipe orchestration functions are not an ordinary dataset route")
            for ref in current.steps:
                child_has_contract = scope_tree_has_dataset_contract(ref.step) or scope_tree_has_fits_contract(ref.step)
                if isinstance(ref.step, Recipe) and child_has_contract:
                    raise DatasetLifecycleUnavailableError(f"contained {format_name} execution refused: step {ref.name!r} is a nested dataset recipe; flatten it")
                if ref.scatter is not None and child_has_contract:
                    from shinobi.dataset_access import validate_dataset_scatter

                    validate_dataset_scatter(ref.step, error_type=DatasetLifecycleUnavailableError)
                visit(ref.step, ref.func, ref.step.backend or backend_name, nested=True)
            return
        # One outer lifecycle claim covers the whole flat recipe, not merely
        # the annotated leaves. Record every route so the capability adapter
        # can refuse an unproven sibling before any leaf starts.
        backends.add(backend_name)
        if not has_contract:
            return
        if nested and isinstance(current, Recipe):
            raise DatasetLifecycleUnavailableError(f"contained {format_name} execution refused: nested dataset recipes are not supported")
        if isinstance(current, Cab):
            if current_func is not None:
                raise DatasetLifecycleUnavailableError(f"contained {format_name} execution refused: cab orchestration functions are not an ordinary dataset route")
            if not is_executable_flavour(current):
                raise DatasetLifecycleUnavailableError(f"contained {format_name} execution refused: cab flavour {current.flavour!r} is not the supported binary route")
        elif not isinstance(current_func, PystepCallable):
            raise DatasetLifecycleUnavailableError(
                "strict dataset annotations remain declarative for manual Scope execution; use a Cab or @pystep for the contained native lifecycle"
            )
        input_declarations = executable_dataset_fields(current.inputs_model, error=DatasetLifecycleUnavailableError)
        output_declarations = executable_dataset_fields(current.outputs_model, error=DatasetLifecycleUnavailableError)
        unsupported = sorted(
            {
                name
                for fields in (input_declarations, output_declarations)
                for name, declaration in fields.items()
                if declaration.declaration.kind not in (FITS_KINDS if fits_route else (DatasetKind.MEASUREMENT_SET_V2, *FITS_KINDS))
            }
        )
        if unsupported:
            raise DatasetLifecycleUnavailableError(
                "strict dataset contract cannot execute until validation, staging and recovery support this route; "
                "the contained lifecycle accepts only MeasurementSetV2 fields, not " + ", ".join(unsupported)
            )

    visit(scope, func, inherited)
    return tuple(sorted(backends))


def _dataset_execution_capabilities(
    scope: Scope, func: Callable | None, backend: str, *, fits_route: bool, mutation: bool
) -> tuple[tuple[str, ...], tuple[DatasetBackendCapability | FITSBackendCapability, ...]]:
    backends = _dataset_execution_backends(scope, func, backend, fits_route=fits_route)
    if fits_route:
        from shinobi.fits_lifecycle import fits_backend_capability

        return backends, tuple(fits_backend_capability(name, mutation=mutation) for name in backends)
    from shinobi.dataset_backends import dataset_backend_capability

    return backends, tuple(dataset_backend_capability(name, mutation=mutation) for name in backends)


def _require_dataset_backend_capabilities(capabilities: tuple[DatasetBackendCapability | FITSBackendCapability, ...], *, format_name: str, noun: str) -> None:
    from shinobi.dataset_backends import DatasetBackendStatus, DatasetNamespaceMode

    unavailable = tuple(
        capability for capability in capabilities if capability.status is not DatasetBackendStatus.TESTED or capability.namespace_mode is DatasetNamespaceMode.REMOTE_DELEGATED
    )
    if unavailable:
        raise DatasetLifecycleUnavailableError(
            f"contained {format_name} {noun} refused by backend capability {unavailable[0].profile}: "
            + "; ".join(f"{capability.backend} is {capability.status.value}: {capability.reason}" for capability in unavailable)
        )


def _any_resources(recipe: Recipe) -> bool:
    """Whether anything in `recipe`, at any nesting depth, declares a
    resource footprint -- i.e. whether admission control is worth building.

    Recurses into nested recipes because that is where the footprints
    actually live: a caracal-shaped pipeline declares nothing at the top
    level and everything two levels down.
    """
    for ref in recipe.steps:
        scope = ref.step
        if isinstance(scope, Recipe):
            if _any_resources(scope):
                return True
        elif scope.resources is not None:
            return True
    return False


def register_step_backend(name: str, backend: Any) -> None:
    """Register a backend *instance* under `name`, overriding the real
    class-based registry. Mainly for tests.
    """
    _STEP_BACKENDS[name] = backend


def get_step_backend(name: str, config: AppConfig | None = None) -> Any:
    """Resolve a backend instance by name, checking test overrides first.

    Args:
        name: Backend name, e.g. `"native"`, `"slurm"`, or a name registered
            via `register_step_backend`.
        config: The run's configuration, handed to a backend that takes one
            (see `shinobi.backends.get_backend`). Not applied to a
            registered instance, which was configured when it was built.

    Returns:
        The backend instance registered under `name` in `_STEP_BACKENDS`,
        else a fresh instance from `shinobi.backends.get_backend`.
    """
    if name in _STEP_BACKENDS:
        return _STEP_BACKENDS[name]
    from shinobi.backends import get_backend

    return get_backend(name, config=config)


def _local_execution_identity(scope: Scope, ctx: "ExecContext", *, pinned: bool, func=None) -> ExecutionIdentity | None:
    """Resolve cache-relevant software facts for an in-process dispatch.

    ``None`` means the selected environment could not be fingerprinted, in
    which case the caller executes without reading or writing a reusable
    cache entry.  A cache optimization must never turn an unknown mutable
    environment into a hit.
    """
    backend = ctx.resolve_backend_name()
    from shinobi.backends.container import CONTAINER_RUNTIMES

    image_digest = scope._mixed_image_digest if backend in CONTAINER_RUNTIMES else None
    if pinned and scope.image:
        from shinobi.backends.container import CONTAINER_RUNTIMES, _pin_image

        if backend in CONTAINER_RUNTIMES:
            _pinned_ref, image_digest = _pin_image(backend, scope.image)
            if image_digest is None:
                return None

    resolved_venv = None
    resolved_venv_digest = None
    if backend == "venv":
        from shinobi.backends.venv import resolve_venv, venv_digest

        resolved = resolve_venv(scope.venv, ctx._config)
        if resolved is not None:
            resolved_venv = str(resolved)
            resolved_venv_digest = venv_digest(resolved)
            if resolved_venv_digest is None:
                return None
    from shinobi.backends.container import CONTAINER_RUNTIMES
    from shinobi.steps.pyfunc import PystepCallable

    isolated_pystep = bool(
        isinstance(func, PystepCallable) and scope.image and backend in CONTAINER_RUNTIMES and getattr(func.__wrapped__, "__shinobi_staged_code_root__", None) is None
    )
    helper_source = None
    if isolated_pystep:
        from shinobi.source_helpers import resolve_source_helpers

        helper_source = resolve_source_helpers(func)
        ctx._source_helpers = helper_source
        ctx._source_helpers_resolved = True
    return ExecutionIdentity(
        code_digest=getattr(func, "mixed_code_digest", None),
        isolated_container_pystep=isolated_pystep,
        source_helpers=helper_source,
        image_digest=image_digest,
        venv=resolved_venv,
        venv_digest=resolved_venv_digest,
    )


def _prepare_inputs(scope: Scope, kwargs: dict[str, Any], *, validated: Any = None) -> dict[str, Any]:
    """Validate kwargs through inputs_model, then deep-copy every field
    not explicitly marked MUTABLE -- the actual enforcement mechanism.
    Re-validating an already-validated instance of the exact type through
    pydantic does NOT itself copy it (revalidate_instances="never" by
    default), so the deepcopy step below is load-bearing, not redundant.

    Constructing `scope.inputs_model(**kwargs)` is used for validation
    (missing/wrong-type fields raise here, before anything runs), but its
    *values* can't be used for MUTABLE fields even to skip a copy: pydantic
    already reconstructs container fields (e.g. list) during validation,
    so `validated.some_list is kwargs["some_list"]` is False even though
    nothing was meant to copy it. MUTABLE fields therefore read the
    caller's original object straight out of `kwargs`, bypassing the
    validated instance entirely -- true pass-by-reference, not "pydantic's
    copy, but we chose not to make a second one."

    `validated` lets a caller that already validated this exact `kwargs`
    (e.g. `ExecContext.__init__`, when `run()` is called with no overrides)
    pass that instance through instead of paying a second full pydantic
    validation pass for no new information.
    """
    if validated is None:
        validated = _validate_inputs(scope, kwargs)
    from shinobi.derived import validate_derived_read_scope

    validate_derived_read_scope(scope)
    prepared: dict[str, Any] = {}
    for name in type(validated).model_fields:
        if scope.mutability_of(name) is Mutability.MUTABLE:
            value = kwargs[name] if name in kwargs else getattr(validated, name)
        else:
            value = copy.deepcopy(getattr(validated, name))
        prepared[name] = value
    # Dynamically-named params and typos alike land in model_extra when the
    # inputs model allows extras. Carry both through (immutable), but do not
    # describe every extra as pattern-matched: build_argv emits only names a
    # Cab's input_patterns actually admit.
    extras = validated.model_extra or {}
    if extras:
        if isinstance(scope, Cab):
            matched = sorted(name for name in extras if scope.match_pattern(name) is not None)
            unmatched = sorted(set(extras) - set(matched))
        else:
            matched = []
            unmatched = sorted(extras)
        if matched:
            warnings.warn(
                f"'{scope.name}': parameter(s) {matched} matched a dynamic "
                "parameter pattern and are passed through to the tool as-is -- "
                "shinobi has no declared field for them, so it cannot type/range-"
                "check them the way it does for the cab's declared parameters.",
                stacklevel=2,
            )
        if unmatched:
            if isinstance(scope, Cab):
                detail = "they are retained in the prepared inputs but are not passed to the tool command line."
            else:
                detail = "they are retained in the prepared inputs but are not treated as dynamic tool parameters."
            warnings.warn(
                f"'{scope.name}': extra parameter(s) {unmatched} were accepted by the input model but did not match a dynamic parameter pattern; " + detail,
                stacklevel=2,
            )
    for name, value in extras.items():
        prepared[name] = copy.deepcopy(value)
    return prepared


def _validate_inputs(scope: Scope, kwargs: dict[str, Any]) -> BaseModel:
    """Validate one raw input mapping with dispatch's public error contract."""
    try:
        # Scope definitions are checked too, but trusted construction can
        # replace a model via assignment or model_copy before execution.
        validate_input_model(scope.inputs_model)
        validated = scope.inputs_model(**kwargs)
    except ValueError as exc:
        raise ParameterError(f"{scope.name}: parameter validation failed:\n{exc}") from exc
    from shinobi.derived import validate_derived_read_scope

    validate_derived_read_scope(scope)
    return validated


def _validate_dataset_inputs(scope: Scope, kwargs: dict[str, Any], *, fits_route: bool, noun: str, validated: BaseModel | None = None) -> BaseModel:
    if validated is None:
        validated = _validate_inputs(scope, kwargs)
    if not fits_route:
        from shinobi.datasets import require_msv2_inspector

        # Check before planning or deleting any output on --overwrite.
        require_msv2_inspector(f"contained MSv2 {noun} refused on the driver")
    return validated


def _prepare_step_preview(scope: Scope, func: Callable | None, kwargs: dict[str, Any], *, backend: str | None, config: AppConfig) -> dict[str, Any]:
    """Prepare an atomic CLI preview, applying strict refusals without a lifecycle attempt."""
    _require_scalar_fits_inputs(scope, func)
    if not _scope_dataset_declarations(scope):
        return _prepare_inputs(scope, kwargs)

    from shinobi.ownership import scope_path_accesses

    require_executable_steps(scope, func)
    fits_route = _dataset_fits_route(scope)
    mutation = _scope_tree_writes_datasets(scope)
    format_name = "FITS" if fits_route else "MSv2"
    noun = "mutation" if mutation else "read"
    _, capabilities = _dataset_execution_capabilities(scope, func, backend or scope.backend or config.backend.default, fits_route=fits_route, mutation=mutation)
    _require_dataset_backend_capabilities(capabilities, format_name=format_name, noun=noun)
    validated = _validate_dataset_inputs(scope, kwargs, fits_route=fits_route, noun=noun)
    scope_path_accesses(scope, validated, workspace=Path.cwd().resolve())
    return _prepare_inputs(scope, kwargs, validated=validated)


def _snapshot_product_inputs(scope: Scope, inputs: BaseModel | dict[str, Any] | _ProductReservations | None, *, workspace: Path | None = None) -> _ProductReservations | None:
    """Freeze declarations and inputs without changing execution mutability."""
    if inputs is None:
        return None
    try:
        if isinstance(inputs, _ProductReservations):
            return inputs.with_inputs(copy.deepcopy(inputs.inputs))
        if not (scope.harvest or scope.scratch or scope.derived_reads or write_path_fields(scope) or any(meta.family for meta in scope.field_meta.values())):
            return None
        from shinobi.ownership import _model_values, ordinary_creator_paths

        values = _model_values(inputs) if isinstance(inputs, BaseModel) else inputs
        from shinobi.products import family_plans

        plans = family_plans(scope, values, workspace or Path.cwd(), best_effort=True)
        candidates = {name: frozenset(candidate.path.resolve() for candidate in plan.candidates) for name, plan in plans.items()}
        relative = {
            name: tuple(
                (candidate.path.resolve(), Path(plan.spec.root.format(**values)) / candidate.declaration_path(values), candidate.rule.path, tuple(candidate.axis_suffixes.items()))
                for candidate in plan.candidates
                if candidate.is_relative(plan.spec, values)
            )
            for name, plan in plans.items()
        }
        return _ProductReservations(
            tuple(scope.harvest),
            tuple(scope.scratch),
            copy.deepcopy(values),
            copy.deepcopy({name: meta.family for name, meta in scope.field_meta.items() if meta.family}),
            copy.deepcopy(scope.derived_reads),
            candidates,
            relative,
            ordinary_creator_paths(scope, values, workspace=workspace or Path.cwd(), dataset_resources=set(), include_absent=True),
            ordinary_creator_paths(scope, values, workspace=workspace or Path.cwd(), dataset_resources=set(), require_echo=False, include_absent=True),
        )
    except Exception as exc:
        raise DatasetLifecycleUnavailableError(f"scope {scope.name!r} cannot freeze product directory reservation inputs: {exc}") from exc


def _snapshot_product_leaf_inputs(
    scope: Scope, leaf_inputs: dict[int | tuple[int, ...], tuple[BaseModel, bool] | dict[str, Any]] | None, *, under_scatter: bool = False
) -> dict[int | tuple[int, ...], _ProductReservations]:
    """Capture every patterned descendant before any recipe callback runs."""
    snapshots: dict[int | tuple[int, ...], _ProductReservations] = {}
    if isinstance(scope, Recipe) and leaf_inputs is not None:
        for ref in scope.steps:
            if ref.scatter is not None:
                for key, prior in leaf_inputs.items():
                    if isinstance(key, tuple) and len(key) == 2 and key[0] == id(ref):
                        frozen = _snapshot_product_inputs(ref.step, prior[0] if isinstance(prior, tuple) else prior)
                        if frozen is not None:
                            _require_finite_scatter_reservations(ref.step, frozen)
                            snapshots[key] = frozen
                        nested = _slice_descendants(leaf_inputs, *key)
                        snapshots.update(
                            {
                                (*key, *(nested_key if isinstance(nested_key, tuple) else (nested_key,))): value
                                for nested_key, value in _snapshot_product_leaf_inputs(ref.step, nested, under_scatter=True).items()
                            }
                        )
                continue
            prior = leaf_inputs.get(id(ref))
            frozen = _snapshot_product_inputs(ref.step, prior[0] if isinstance(prior, tuple) else prior) if prior is not None else None
            if frozen is not None:
                if under_scatter:
                    _require_finite_scatter_reservations(ref.step, frozen)
                snapshots[id(ref)] = frozen
            snapshots.update(_snapshot_product_leaf_inputs(ref.step, leaf_inputs, under_scatter=under_scatter))
    return snapshots


def _snapshot_scatter_accesses(scope: Scope, known_steps: dict[int | tuple[int, ...], dict[str, Any]] | None) -> dict[tuple[int, int], frozenset[tuple[Path, bool]]]:
    """Freeze strict slices independently of their optional product plans."""
    from shinobi.dataset_access import scope_has_dataset_contract
    from shinobi.steps.schema import path_accesses

    snapshots = {}
    if isinstance(scope, Recipe):
        for ref in scope.steps:
            if ref.scatter is not None and not isinstance(ref.step, Recipe) and scope_has_dataset_contract(ref.step):
                for key, inputs in (known_steps or {}).items():
                    if isinstance(key, tuple) and len(key) == 2 and key[0] == id(ref):
                        snapshots[key] = frozenset(path_accesses(ref.step, inputs, workspace=Path.cwd()))
    return snapshots


def _require_finite_scatter_reservations(scope: Scope, frozen: _ProductReservations) -> None:
    from shinobi.steps.schema import _finite_family_fields

    unknown = _finite_family_fields(scope) - (frozen.candidate_paths or {}).keys()
    if unknown:
        raise DatasetLifecycleUnavailableError(f"scope {scope.name!r}: finite-family scatter has unresolved candidate paths before dispatch: {', '.join(sorted(unknown))}")


class ExecContext:
    """Live execution state, created by `_dispatch`. `inputs` is a
    validated snapshot for inspection; the raw caller kwargs are kept
    separately because MUTABLE fields must reach the backend as the
    caller's original objects.
    """

    def __init__(
        self,
        scope: Scope,
        raw_inputs: dict[str, Any],
        *,
        backend_override: str | None = None,
        recipe_backend: str | None = None,
        config: AppConfig | None = None,
        cache_enabled: bool = False,
        cache_forced_off: bool = False,
        cache_dir: str = "",
        cache_path: str = "",
        stream: bool = True,
        pin: bool = False,
        sandbox_root: str | None = None,
        clear_outputs: bool = True,
        input_keys: dict[str, Any] | None = None,
        budget: Budget | None = None,
        run_id: str = "",
        validated_inputs: BaseModel | None = None,
        planned_inputs: BaseModel | dict[str, Any] | _ProductReservations | None = None,
        planned_leaf_inputs: dict[int | tuple[int, ...], _ProductReservations] | None = None,
        scatter_accesses: dict[tuple[int, int], frozenset[tuple[Path, bool]]] | None = None,
        leaf_inputs: dict[int | tuple[int, ...], tuple[BaseModel, bool]] | None = None,
        dataset_lifecycle: Any | None = None,
        publication_gate: Callable[[Callable[[], None]], None] | None = None,
    ):
        """Initialize execution state for one dispatched step.

        Args:
            scope: The Cab or Recipe being executed.
            raw_inputs: The caller's raw kwargs, validated against
                `scope.inputs_model`.
            backend_override: Explicit backend name for this call, highest
                priority in `resolve_backend_name`.
            recipe_backend: Backend name inherited from the enclosing
                recipe, used if nothing more specific is set.
            config: App configuration to fall back on; loaded fresh if not
                given.
            cache_enabled: Whether step-level result caching is active.
            cache_dir: Directory the cache manifest lives in.
            cache_path: Dotted step path used as this run's cache/log label.
            stream: Whether to stream the step's stdout/stderr live.
            sandbox_root: Scratch root for sandboxed execution
                (`shinobi.sandbox`), or `None` when this step runs
                unsandboxed -- the root doubles as the enabled flag.
            clear_outputs: Whether a re-run deletes the previous run's
                product from each declared output path the tool writes
                directly (`sandbox.clear_stale_outputs`).
            input_keys: Per-input-field cache keys of the steps that
                produced this step's wired inputs (see `shinobi.cache`).
                Only an enclosing recipe can know these; a top-level call
                has none.
            budget: Admission control shared with the enclosing run, if any
                (see `shinobi.resources`). Only a `Recipe` scope uses it, by
                forwarding it to its own `_run_recipe` -- which is the whole
                point: every nested recipe's scheduler admits against the
                *same* budget, so branches cannot each independently decide
                they own the machine.
            validated_inputs: An already-validated instance for this exact
                raw input mapping. Internal callers use it to share one
                default/default-factory evaluation with ownership discovery.
            leaf_inputs: Claim-time validated inputs for a recipe's steps,
                keyed by StepRef identity (see `scope_path_accesses`), plus
                whether each model is fully knowable and can be reused as-is.
        """
        self.scope = scope
        self._raw = raw_inputs
        self.inputs = validated_inputs if validated_inputs is not None else _validate_inputs(scope, raw_inputs)
        from shinobi.derived import validate_derived_read_scope

        validate_derived_read_scope(scope)
        self.outputs = None
        self._backend_override = backend_override
        self._recipe_backend = recipe_backend
        self._config = config
        self._cache_enabled = cache_enabled
        # An explicit call-level `cache=False` (`ninja run --no-cache`) is
        # authoritative for the whole tree, over every step's own setting.
        self._cache_forced_off = cache_forced_off
        self._cache_dir = cache_dir
        self._cache_path = cache_path
        self._stream = stream
        # Whether to digest-pin container images (pin-then-run). Read by
        # the pystep container path and threaded to backends via ctx.run().
        self._pin = pin
        # Sandbox scratch root, or None when unsandboxed. Read by the pystep
        # container path and threaded to _run_cab/_run_recipe via ctx.run().
        self._sandbox_root = sandbox_root
        # Whether a re-run clears the previous product from the declared
        # output paths the tool writes directly (sandbox.clear_stale_outputs).
        # Read by the pystep paths and threaded to _run_cab via ctx.run().
        self._clear_outputs = clear_outputs
        # Upstream provenance for this step's wired inputs. A Recipe scope is
        # never cached itself, so it doesn't consume these -- it forwards them
        # to _run_recipe, which resolves each sub-step's InputRef wiring
        # against them (see shinobi.cache).
        self._input_keys = input_keys
        self._budget = budget
        # Step-level validated inputs resolved during ownership discovery.
        # A Recipe forwards them to `_run_recipe`; fully knowable steps reuse
        # the exact model, while runtime-dependent ones reuse only defaults.
        self._leaf_inputs = leaf_inputs
        # Original ownership/order inputs remain authoritative when runtime
        # wiring or ctx.run overrides select another product directory.
        self._planned_inputs = (
            _snapshot_product_inputs(scope, planned_inputs if planned_inputs is not None or not scope.derived_reads else self.inputs)
            if dataset_lifecycle is not None or scope.derived_reads or any(meta.family for meta in scope.field_meta.values())
            else None
        )
        self._planned_leaf_inputs = planned_leaf_inputs if planned_leaf_inputs is not None else _snapshot_product_leaf_inputs(scope, leaf_inputs)
        self._scatter_accesses = scatter_accesses
        # Non-None only for leaves executing under the top-level contained
        # MSv2 read lifecycle and its already-acquired shared claim.
        self._dataset_lifecycle = dataset_lifecycle
        # The strict dataset wrapper queues every leaf's cache/snapshot and
        # run-manifest publication here until its outer postcondition passes.
        self._publication_gate = publication_gate
        # Identifies the whole top-level dispatch, threaded down like
        # `_config` so every step of one run agrees on it. Names trash
        # directories and stamps manifest entries, both of which are read
        # across runs -- which is why it is a uuid and not a pid.
        self._run_id = run_id

    def prepare_inputs(self) -> dict[str, Any]:
        """Validated + mutability-processed inputs, with no overrides applied
        -- for a plain-function step's own function to call the underlying
        function with (see `steps/pyfunc.py`'s adapter, and the manual
        bare-`Scope` pattern documented on `Scope`/`StepRef`). Reuses the
        already-validated `self.inputs` snapshot rather than re-validating.
        """
        return _prepare_inputs(self.scope, self._raw, validated=self.inputs)

    def resolve_backend_name(self, override: str | None = None) -> str:
        """Resolve the effective backend name using the standard priority
        chain. Exposed so orchestration functions (e.g. the pystep
        adapter) can inspect which backend is active without duplicating
        the precedence logic.
        """
        return override or self._backend_override or self.scope.backend or self._recipe_backend or (self._config or AppConfig.load()).backend.default

    def validate_contained_inputs(self, prepared: dict[str, Any] | None = None) -> None:
        """Check every leaf launcher, including native and manual functions."""
        resources = self.workflow_dataset_resources()
        if (resources or any(meta.family for meta in self.scope.field_meta.values())) and not isinstance(self.scope, Recipe):
            from shinobi.ownership import validate_contained_execution

            validate_contained_execution(
                self.scope,
                self.prepare_inputs() if prepared is None else prepared,
                workspace=self._dataset_lifecycle.workspace if self._dataset_lifecycle is not None else Path.cwd(),
                dataset_resources=resources,
                planned_inputs=self._planned_inputs,
            )

    def workflow_dataset_resources(self) -> set[Path]:
        """Every protected resource, including other leaves and planned creates."""
        if self._dataset_lifecycle is None:
            return set()
        return {resource for access in self._dataset_lifecycle.record.planned_accesses for resource in access.resources}

    def dataset_backend_plan(self, backend_name: str, prepared: dict[str, Any] | None = None) -> Any | None:
        """Prepared namespace plan for an atomic leaf under a strict lifecycle.

        The outer lifecycle has already resolved and claimed the workflow's
        authoritative access set.  Resolving this leaf again from the exact
        prepared values checks that an annotated leaf receives only paths
        covered by that claim. Every workflow root is then re-asserted
        read-only for the container, upgraded only for roots this leaf
        declares write/create access to; an unannotated leaf gets no upgrade.
        The strict-leaf wrapper uses the same resolution and claim helper
        for its bookkeeping. Keeping plan construction here gives cab
        and pystep container launchers one shared adapter.
        """

        if self._dataset_lifecycle is None or isinstance(self.scope, Recipe):
            return None
        if getattr(self._dataset_lifecycle, "kind", None) == "fits":
            from shinobi.fits_lifecycle import plan_fits_backend

            accesses = self._dataset_lifecycle.resolve_claimed_leaf_accesses(self.scope, prepared if prepared is not None else self.prepare_inputs())
            return plan_fits_backend(
                backend_name,
                self._dataset_lifecycle.record.planned_accesses,
                workspace=self._dataset_lifecycle.workspace,
                mutation=self._dataset_lifecycle.mutation,
                leaf_accesses=accesses,
            )
        from shinobi.dataset_backends import plan_dataset_backend
        from shinobi.dataset_lifecycle import resolve_claimed_leaf_accesses

        workflow_accesses = self._dataset_lifecycle.record.planned_accesses
        values = prepared if prepared is not None else self.prepare_inputs()
        planned_roots = {access.root: access.resources for access in workflow_accesses if access.root is not None}
        accesses = resolve_claimed_leaf_accesses(self._dataset_lifecycle, self.scope, values, planned_roots=planned_roots)
        return plan_dataset_backend(
            backend_name,
            workflow_accesses,
            workspace=self._dataset_lifecycle.workspace,
            mutation=self._dataset_lifecycle.mutation,
            leaf_accesses=accesses,
        )

    def import_callable(self, name: str, module: str | None = None) -> Callable:
        """Import and return a callable by name.

        If `module` is None, looks up `name` in builtins (e.g. ``print``,
        ``len``). Otherwise imports `module` -- which may be a dotted path of
        any depth (``"astropy.io.fits"``) -- and returns
        `getattr(module, name)`.

        Useful for pysteps that invoke container-only callables (e.g. CASA
        tasks) without triggering linter warnings about missing imports on
        the host.

        **Callable, not function**, and the distinction is not pedantry: what
        a pystep asks for here is a *class* about as often as it is a
        function (``casacore.tables.table``, ``astropy.wcs.WCS``,
        ``astropy.coordinates.SkyCoord``), and numpy hands back neither --
        ``numpy.log10`` is a ``ufunc`` and ``numpy.linspace`` an
        ``_ArrayFunctionDispatcher``. The one property all of them share is
        the one the caller is about to rely on, so that is the one checked.

        **The check is what makes the split point safe.** This always returns
        an *attribute of* a module, never a module: name the full dotted path
        in `module` and the attribute in `name`. Splitting it at the wrong
        point asks for a submodule as though it were an attribute of its
        parent, and whether that raises depends on the package --
        ``("ndimage", "scipy")`` quietly returns the *module* on any scipy new
        enough to expose its subpackages lazily, while ``("tables",
        "casacore")`` and ``("fits", "astropy.io")`` raise `AttributeError`.
        Version-dependent luck is a bad way to learn the path was wrong, so a
        non-callable result is a `TypeError` here rather than a mystery at the
        first call site. Use `import_module` when the step wants the module.
        """
        obj = getattr(builtins, name) if module is None else getattr(importlib.import_module(module), name)
        if not callable(obj):
            where = f"{module}.{name}" if module else f"builtins.{name}"
            hint = (
                f' -- it is a module, so the dotted path is split one segment too early: ask for it with ctx.import_module("{where}"),'
                " or name the attribute you actually want and put the rest in the module argument"
                if isinstance(obj, ModuleType)
                else ""
            )
            raise TypeError(f"import_callable({name!r}, {module!r}) returned {type(obj).__name__}, which is not callable{hint}")
        return obj

    def import_func(self, func: str, module: str | None = None) -> Callable:
        """Deprecated alias for `import_callable`.

        Kept because it is what every existing pystep calls, and renaming a
        method a container shim lifts by source is not a change worth
        breaking a caller over. The name was wrong -- half of what real
        pysteps ask for is a class, not a function -- but the behaviour is
        `import_callable`'s, including its callability check, so there is
        exactly one implementation to reason about.
        """
        return self.import_callable(func, module)

    def import_module(self, module: str) -> ModuleType:
        """Import and return a module by its full dotted path.

        The companion to `import_callable` for the case where a pystep wants
        the module itself rather than one of its attributes -- ``np =
        ctx.import_module("numpy")``, ``fits =
        ctx.import_module("astropy.io.fits")``. `import_callable` cannot
        express this: its one-argument form is a builtins lookup, and its
        two-argument form ends in a `getattr`, which does not reach a
        submodule (`import_module` does not bind one onto its parent
        package) -- and now rejects the module it would occasionally have
        returned by accident.

        Kept as a separate name rather than folded into `import_callable`'s
        one-argument form so the return type stays predictable per method
        instead of varying with whatever the name happens to resolve to.
        """
        return importlib.import_module(module)

    def run(self, *, backend: str | None = None, **overrides: Any) -> StepResult:
        """Run the underlying Cab or Recipe with optional input overrides.

        Args:
            backend: Backend name to use for this run, taking priority
                over the scope's own/recipe-inherited/config default.
            **overrides: Input values to override on top of the raw inputs
                this context was created with.

        Returns:
            The step's `StepResult`. Also stored on `self.outputs`.

        Raises:
            TypeError: If `self.scope` is neither a `Cab` nor a `Recipe`
                (a plain-function step must return its result directly
                instead of calling `ctx.run()`).
        """
        raw = {**self._raw, **overrides}
        # No overrides -> `raw` is exactly what `self.inputs` already
        # validated in __init__; reuse it instead of re-validating.
        validated = self.inputs if not overrides else None
        prepared = _prepare_inputs(self.scope, raw, validated=validated)
        self.validate_contained_inputs(prepared)
        backend_name = self.resolve_backend_name(backend)
        if isinstance(self.scope, Cab):
            dataset_plan = self.dataset_backend_plan(backend_name, prepared)
            result = _run_cab(
                self.scope,
                prepared,
                backend_name,
                label=display_label(self._cache_path),
                stream=self._stream,
                pin=self._pin,
                sandbox_root=self._sandbox_root,
                clear_outputs=self._clear_outputs,
                dataset_plan=dataset_plan,
                dataset_resources=self.workflow_dataset_resources(),
                planned_inputs=self._planned_inputs,
                product_captures=getattr(self, "_product_captures", None),
                config=self._config,
            )
        elif isinstance(self.scope, Recipe):
            result = _run_recipe(
                self.scope,
                prepared,
                backend_name,
                self._config,
                self._cache_enabled,
                self._cache_dir,
                self._cache_path,
                self._stream,
                pin=self._pin,
                sandbox=self._sandbox_root is not None,
                input_keys=self._input_keys,
                budget=self._budget,
                run_id=self._run_id,
                leaf_inputs=self._leaf_inputs,
                planned_leaf_inputs=self._planned_leaf_inputs,
                scatter_accesses=self._scatter_accesses,
                validated_inputs=validated,
                dataset_lifecycle=self._dataset_lifecycle,
                publication_gate=self._publication_gate,
                cache_forced_off=self._cache_forced_off,
            )
        else:
            raise TypeError(
                f"{type(self.scope).__name__} scope has no ctx.run() support -- a "
                "plain-function step's own function must return its StepResult "
                "directly instead of calling ctx.run() (see Scope's docstring)"
            )
        self.outputs = result.outputs
        return result


# Set by `_attach_partial_result` on the exception a failed recipe raises,
# which then needs no other type, message or cause: a `_PartialRun`, or the
# mark of a run that must leave no record.
_PARTIAL_RESULT = "_shinobi_partial_result"
_INTERRUPTED = "_shinobi_interrupted"


class _PartialRun:
    """What a failed recipe completed: the recipe, its partial result, and
    the path of the step whose failure ended the run, as `RunError.step`
    spells it.

    It holds live objects, such as models generated at run time, that need
    not pickle, while the exception carrying it may have to, to leave a
    process pool. So a pickled copy is empty, and belongs to no recipe: the
    record is for the top-level run in this process.
    """

    __slots__ = ("recipe", "result", "step")

    def __init__(self, recipe: Recipe | None = None, result: StepResult | None = None, step: list[str] | None = None) -> None:
        self.recipe = recipe
        self.result = result
        self.step = step

    def __reduce__(self) -> tuple[type, tuple[()]]:
        return (_PartialRun, ())


def _interrupted(exc: BaseException) -> bool:
    """Whether the run `exc` comes from was interrupted, or may have left work
    running. Such a run leaves no partial manifest.

    A `KeyboardInterrupt` -- which is what Shinobi makes of SIGINT and
    SIGTERM -- or `TeardownIncomplete` counts anywhere behind `exc`. A
    `SystemExit` counts only as `exc` itself: a step body that caught one,
    say from a CLI's `main()` it wraps, and raised another exception failed
    in an ordinary way. One that escaped a step is an entry of its recipe's
    errors, and so the mark of every recipe it went through.

    The mark is for a scheduler that reported an ordinary failure while a
    sibling was the one interrupted: nothing behind `exc` shows that.
    """
    return isinstance(exc, SystemExit) or any(isinstance(one, (KeyboardInterrupt, TeardownIncomplete)) or hasattr(one, _INTERRUPTED) for one in exception_chain(exc))


def _partial_run(exc: BaseException | None, scope: Scope | None) -> _PartialRun | None:
    """What `scope` completed before failing with `exc`, if that is known.

    `scope` must be the very recipe that failed: a step's body may call
    another recipe directly, and that one's failure passes through here too.
    """
    partial = getattr(exc, _PARTIAL_RESULT, None)
    if not isinstance(partial, _PartialRun) or partial.recipe is None or partial.recipe is not scope or _interrupted(exc):
        return None
    return partial


def _attach_partial_result(
    exc: BaseException,
    recipe: Recipe,
    prepared: dict[str, Any],
    results: dict[str, StepResult],
    slices: dict[int, tuple[dict[str, Any], list[StepResult | None]]],
    errors: list[tuple[int, int | None, Scope, BaseException]],
    *,
    terminations: int,
    failed: tuple[int, int | None, Scope | None, BaseException | None] | None,
) -> None:
    """Leave what `recipe` completed on `exc`, the failure about to be raised,
    for `_partial_run`.

    A step is recorded if it produced a result, whatever its returncode. One
    that raised has none, except a nested recipe, which is recorded as its own
    partial result; a scattered step is recorded as the slices that have one.
    `exc` may have no step to blame: the recipe's own outputs may not have
    validated after every step succeeded.

    Args:
        exc: The exception the scheduler raises.
        recipe: The recipe as it was dispatched.
        prepared: Its prepared inputs.
        results: The steps that finished, by name.
        slices: By step index, the inputs and the results so far of scattered
            steps that did not finish.
        errors: Everything that raised: step index, slice index, the scope
            dispatched, and the exception.
        terminations: `run_start()` when the recipe started.
        failed: The step whose failure `exc` reports, as an entry of `errors`
            or, for a step that exited non-zero, with neither scope nor
            exception; None if no step failed.

    If any of `errors` was an interrupt, or the run's children have been told
    to stop, `exc` is marked `_INTERRUPTED` and nothing is recorded.
    """
    try:
        if termination_count() != terminations or any(_interrupted(error) for *_, error in errors):
            setattr(exc, _INTERRUPTED, True)
            return
        raised = {(index, slice_idx): partial.result for index, slice_idx, scope, error in errors if (partial := _partial_run(error, scope)) is not None}
        completed: dict[str, StepResult] = {}
        for index, ref in enumerate(recipe.steps):
            if ref.name in results:
                completed[ref.name] = results[ref.name]
            elif (index, None) in raised:
                completed[ref.name] = raised[index, None]
            elif index in slices:
                values, children = slices[index]
                present = {n: one for n, child in enumerate(children) if (one := raised.get((index, n)) if child is None else child) is not None}
                if present:
                    completed[ref.name] = _aggregate_scatter_results(ref.step, ref.scatter.fields, values, list(present.values()), indices=list(present))
        step = None
        if failed is not None:
            index, slice_idx, scope, error = failed
            name = recipe.steps[index].name
            step = [name if slice_idx is None else f"{name}[{slice_idx}]"]
            inner = _partial_run(error, scope)  # a nested recipe's own
            if inner is not None and inner.step:
                step += inner.step
        partial = StepResult(
            name=recipe.name,
            returncode=next((sub.returncode for sub in completed.values() if sub.returncode != 0), 1),
            outputs=recipe.outputs_model.model_construct(),
            inputs=recipe.inputs_model(**prepared),
            kind="recipe",
            sub_results=completed,
        )
        setattr(exc, _PARTIAL_RESULT, _PartialRun(recipe, partial, step))
    except Exception:  # noqa: BLE001 -- must not replace the failure being raised
        logger.warning("recipe %s: its failure leaves no run manifest", recipe.name, exc_info=True)


def _emit_partial_manifest(partial: _PartialRun, exc: BaseException, config: AppConfig, **kwargs: Any) -> None:
    """`emit_run_manifest` for the failed run `partial`, recording `exc`, the
    failure about to be raised. Even with warnings turned into errors, `exc`
    is the one to raise.
    """
    try:
        error = RunError(type=type(exc).__name__, message=str(exc), step=partial.step)
        emit_run_manifest(partial.result, config, error=error, **kwargs)
    except Warning as warning:
        logger.warning("%s", warning)
    except Exception:  # noqa: BLE001 -- must not replace the failure being raised
        logger.warning("recipe %s: its failure leaves no run manifest", partial.result.name, exc_info=True)


_snapshot_warned: set[tuple[str, str]] = set()


def _snapshot_guard(
    scope: Scope,
    ctx: "ExecContext",
    cache_dir: str,
    cache_path: str,
    cache_key: str | None,
    run_id: str,
    input_keys: dict[str, Any] | None,
    wired_fields: set[str] | None,
    slice_index: int | None,
    config: AppConfig,
    success_record: Path | None,
    success_step_path: str | None,
    *,
    boundary_fields: frozenset[str],
    assembled_boundary_fields: frozenset[str],
) -> SnapshotGuard | None:
    """A `SnapshotGuard` for this step, or `None` if it mutates nothing.

    A step whose mutated fields are *all* excluded still gets a guard, and
    that is deliberate. It cannot be snapshotted, but it does write, and
    something has to record that -- otherwise the write is invisible to the
    journal and a later restore rolls the path back over it, discarding work
    that nothing will regenerate because the step that made it cache-hits.

    Every field it declines is warned about exactly once per process --
    these are properties of a recipe's shape, not of a run, so repeating
    them per step per run would bury the ones that matter.
    """
    prepared = ctx.prepare_inputs()
    from shinobi.derived import derived_reads

    if (
        ctx._dataset_lifecycle is not None
        and ctx._planned_inputs is not None
        and not any(read.mutable for read in derived_reads(scope, prepared, ctx._dataset_lifecycle.workspace))
    ):
        from shinobi.ownership import ordinary_creator_paths
        from shinobi.steps.schema import mutated_path_fields

        creators = ordinary_creator_paths(scope, ctx._planned_inputs.inputs, workspace=ctx._dataset_lifecycle.workspace, dataset_resources=ctx.workflow_dataset_resources())
        if creators and mutated_path_fields(scope) <= creators.keys() and all(ctx._planned_inputs.ordinary_paths.get(name) == path for name, path in creators.items()):
            return None
    protected, excluded = eligible_fields(
        scope, prepared, input_keys, wired_fields, slice_index is not None, boundary_fields=boundary_fields, assembled_boundary_fields=assembled_boundary_fields
    )
    for exclusion in excluded:
        if (cache_path, exclusion.field) not in _snapshot_warned:
            _snapshot_warned.add((cache_path, exclusion.field))
            logger.warning(
                "step %s: no snapshot protection for mutated input '%s' -- %s. This step runs against live disk, exactly as it would with snapshots off.",
                cache_path,
                exclusion.field,
                exclusion.reason,
            )
    # Paths written through an excluded field: unprotectable, but not
    # unrecordable (see `SnapshotGuard._taint_excluded`).
    all_mutations = mutation_paths(scope, prepared)
    tainting = {exclusion.field: all_mutations[exclusion.field] for exclusion in excluded if exclusion.field in all_mutations}
    if not protected and not tainting:
        return None
    return SnapshotGuard(
        journal=get_journal(cache_dir),
        step_path=cache_path,
        cache_key=cache_key,
        run_id=run_id,
        fields=protected,
        input_keys=input_keys,
        wired_fields=wired_fields,
        force_copy=config.cache.snapshots.mode == "copy",
        tainting=tainting,
        success_record=success_record,
        success_step_path=success_step_path,
    )


def _strict_snapshot_guard(
    scope: Scope,
    ctx: "ExecContext",
    leaf: Any,
    cache_dir: str,
    cache_path: str,
    cache_key: str,
    run_id: str,
    input_keys: dict[str, Any] | None,
    wired_fields: set[str] | None,
    boundary_fields: frozenset[str],
    boundary_elements: frozenset[tuple[str, int]],
    slice_index: int | None,
    config: AppConfig,
    success_record: Path | None,
    success_step_path: str | None,
) -> SnapshotGuard:
    """Tier 1 under a strict MSv2 policy for one writing leaf.

    Uses the same eligibility rules as `_snapshot_guard`, but a strict field
    Tier 1 would decline is refused rather than run unprotected. A field
    wired from the top-level recipe's own input is a boundary path, exactly
    as if the dataset had been passed to the step directly.
    """

    from shinobi.dataset_lifecycle import LeafMutationError

    wired = set(wired_fields or ()) - set(boundary_fields) if wired_fields is not None else None
    from shinobi.datasets import executable_dataset_list_fields
    from shinobi.cache import ProvenanceKey

    list_fields = executable_dataset_list_fields(scope.inputs_model)
    _protected, excluded = eligible_fields(scope, ctx.prepare_inputs(), input_keys, wired, slice_index is not None)
    blocked = [exclusion for exclusion in excluded if exclusion.field in leaf.fields and exclusion.field not in list_fields]
    issues = [f"'{exclusion.field}' cannot be protected: {exclusion.reason}" for exclusion in blocked]
    keys = input_keys or {}
    for label, address in leaf.addresses.items():
        if address.element_index is None:
            continue
        key_list = keys.get(address.field)
        values = ctx.prepare_inputs()[address.field]
        if key_list is not None and (not isinstance(key_list, list) or len(key_list) != len(values)):
            issues.append(f"'{address.field}' producer keys must match list cardinality")
            continue
        key = key_list[address.element_index] if key_list is not None else None
        boundary = address.field in boundary_fields or (address.field, address.element_index) in boundary_elements
        if slice_index is not None:
            issues.append(f"'{label}' is scattered")
        elif key is not None and (not isinstance(key, ProvenanceKey) or key.producer_field is None):
            issues.append(f"'{label}' producer key names no exact state")
        elif key is None and address.field in (wired or ()) and not boundary:
            issues.append(f"'{label}' is wired to a producer with no cache key")
    if issues:
        format_name = "FITS" if getattr(leaf.lifecycle, "kind", None) == "fits" else "MSv2"
        raise LeafMutationError(f"strict {format_name} mutation of {cache_path!r} refused before launch: " + "; ".join(issues))
    detached_oracle = success_record is not None
    return SnapshotGuard(
        journal=get_journal(cache_dir),
        step_path=cache_path,
        cache_key=cache_key,
        run_id=run_id,
        fields=dict(leaf.fields),
        addresses=leaf.addresses,
        input_keys=input_keys,
        wired_fields=wired,
        force_copy=config.cache.snapshots.mode == "copy",
        success_record=success_record or leaf.lifecycle.store.path,
        success_step_path=success_step_path or cache_path,
        strict=leaf.policy(),
        success_kind=None if detached_oracle else getattr(leaf.lifecycle, "success_kind", "dataset-lifecycle"),
        worker_identity=getattr(leaf.lifecycle, "worker_identity", None),
    )


def _dispatch(
    scope: Scope,
    func: Callable | None,
    *,
    backend: str | None = None,
    cache: bool | None = None,
    cache_dir: str | None = None,
    stream: bool | None = None,
    provenance: bool | None = None,
    sandbox: bool | None = None,
    _recipe_backend: str | None = None,
    _recipe_cache: bool | None = None,
    _recipe_cache_dir: str | None = None,
    _recipe_stream: bool | None = None,
    _recipe_pin: bool | None = None,
    _recipe_sandbox: bool | None = None,
    _cache_path: str | None = None,
    _config: AppConfig | None = None,
    _provenance_target: str | None = None,
    _builder_origin: dict[str, Any] | None = None,
    _input_keys: dict[str, Any] | None = None,
    _wired_fields: set[str] | None = None,
    _budget: Budget | None = None,
    _run_id: str | None = None,
    _slice_index: int | None = None,
    _execution_identity: ExecutionIdentity | None = None,
    _snapshot_success_record: Path | None = None,
    _snapshot_success_step_path: str | None = None,
    _result_precommit: Callable[[StepResult], None] | None = None,
    _result_commit: Callable[[StepResult, Callable[[], None]], None] | None = None,
    _publication_gate: Callable[[Callable[[], None]], None] | None = None,
    _workspace_claimed: bool = False,
    _dataset_lifecycle: Any | None = None,
    _validated_inputs: BaseModel | None = None,
    _planned_inputs: BaseModel | dict[str, Any] | _ProductReservations | None = None,
    _planned_leaf_inputs: dict[int | tuple[int, ...], _ProductReservations] | None = None,
    _scatter_accesses: dict[tuple[int, int], frozenset[tuple[Path, bool]]] | None = None,
    _leaf_inputs: dict[int | tuple[int, ...], tuple[BaseModel, bool]] | None = None,
    _boundary_fields: frozenset[str] = frozenset(),
    _boundary_elements: frozenset[tuple[str, int]] = frozenset(),
    _assembled_boundary_fields: frozenset[str] = frozenset(),
    overwrite_steps: Sequence[str] = (),
    **kwargs: Any,
) -> StepResult:
    try:
        validate_scope_input_models(scope)
    except ValueError as exc:
        raise ParameterError(f"{scope.name}: parameter validation failed:\n{exc}") from exc
    from shinobi.derived import validate_derived_read_scope

    validate_derived_read_scope(scope)
    # Before any claim, lifecycle, cache or filesystem work: a cab that can
    # never run must not get as far as deleting or creating anything.
    require_executable_steps(scope, func)
    _require_scalar_fits_inputs(scope, func)
    config = _config or AppConfig.load()
    run_id = _run_id or new_run_id()
    if isinstance(scope, Recipe) and _cache_path is None:
        from shinobi.offload.mixed import has_placement, run_local_mixed

        if has_placement(scope):
            if overwrite_steps:
                raise StepError("overwrite selections on placed recipes are not yet supported")
            return run_local_mixed(
                scope,
                kwargs,
                config=config,
                budget=_budget,
                cache=cache,
                cache_dir=cache_dir,
                backend=backend,
                stream=stream,
                provenance=provenance,
                sandbox=sandbox,
                input_keys=_input_keys,
                target=_provenance_target,
                builder_origin=_builder_origin,
            )
    dataset_declarations = _scope_dataset_declarations(scope)
    required_authority = None
    if _cache_path is None and _dataset_lifecycle is None and (config.cache.required or dataset_declarations):
        from shinobi._required_cache import RequiredCacheAuthority

        required_authority = RequiredCacheAuthority(
            scope,
            config.cache.required,
            cache_dir or scope.cache_dir or _recipe_cache_dir or config.cache.dir,
            Path.cwd(),
            resume_creates=True,
            overwrite_steps=overwrite_steps,
        )

        def check_required_enabled(node, path, inherited):
            effective = False if cache is False else node.cache if node.cache is not None else inherited
            if isinstance(node, Recipe):
                for ref in node.steps:
                    check_required_enabled(ref.step, path + "." + ref.name, effective)
            elif path in config.cache.required and (effective is False or (effective is None and not config.cache.enabled and not _leaf_dataset_writes(node))):
                raise DatasetLifecycleUnavailableError(f"required cache {path!r} is disabled")

        check_required_enabled(scope, scope.name, cache if cache is not None else _recipe_cache)
        required_authority.preflight()
    if overwrite_steps and (_dataset_lifecycle is not None or _cache_path is not None):
        raise DatasetLifecycleUnavailableError(
            "overwrite applies only to a top-level workflow whose steps create a strict MeasurementSetV2; declare the created field as MeasurementSetV2"
        )
    if dataset_declarations and _dataset_lifecycle is None:
        # Strict execution enters only through this top-level wrapper.  A
        # nested invocation without its parent's lifecycle token would be an
        # unclaimed reader and remains refused.
        if _cache_path is not None or _workspace_claimed:
            _refuse_unenforced_datasets(scope)
        from shinobi.dataset_lifecycle import (
            DatasetLifecycle,
            DatasetLifecyclePhase,
            claim_covers_accesses,
            claim_covers_snapshot,
            dataset_observation_matches,
            dataset_snapshot_matches,
            observe_access_roots,
            overwrite_created_datasets,
            pending_dataset_recovery,
            resolve_lifecycle_snapshot,
        )

        fits_route = _dataset_fits_route(scope)
        format_name = "FITS" if fits_route else "MSv2"
        if fits_route:
            from shinobi.fits_lifecycle import (
                FITSLifecycle as DatasetLifecycle,
                dataset_observation_matches,
                dataset_snapshot_matches,
                resolve_lifecycle_snapshot,
                observe_current_accesses,
            )
        from shinobi.ownership import (
            WorkspaceOwnershipError,
            acquire_workspace,
            contained_access_issues,
            ownership_workspace,
            scope_path_accesses,
        )

        launch_workspace = Path.cwd().resolve()
        root_backend = backend or scope.backend or _recipe_backend or config.backend.default
        # One skeleton, two capabilities: a workflow in which any leaf writes
        # or creates a strict dataset runs the mutation lifecycle (exclusive
        # claim, recovery, per-leaf postconditions); otherwise the read one.
        mutation = _scope_tree_writes_datasets(scope)
        noun = "mutation" if mutation else "read"
        lifecycle = DatasetLifecycle.start(
            workspace=launch_workspace,
            attempt_id=run_id,
            scope=scope.name,
            backends=(root_backend,),
            mutation=mutation,
        )
        lease = None
        executing = False
        primary_error: BaseException | None = None
        validated_inputs = None
        leaf_inputs = None
        planned = None
        pending_publications: list[Callable[[], None]] = []
        publication_lock = threading.Lock()

        def hold_publication(action: Callable[[], None]) -> None:
            with publication_lock:
                pending_publications.append(action)

        def publish_validated_result() -> None:
            with publication_lock:
                actions = tuple(pending_publications)
                pending_publications.clear()
            for action in actions:
                action()

        def transition_preserving(
            phase: DatasetLifecyclePhase,
            reason: str,
            primary: BaseException,
            **changes: Any,
        ) -> None:
            try:
                lifecycle.transition(phase, reason, **changes)
            except BaseException as transition_exc:
                primary.add_note(
                    f"dataset lifecycle record update also failed: {type(transition_exc).__name__}: {transition_exc}; inspect the pending attempt record before recovery"
                )
                logger.exception("contained %s %s failed and its lifecycle record update also failed", format_name, noun)

        def resolve_snapshot():
            return resolve_lifecycle_snapshot(
                scope,
                validated_inputs,
                workspace=launch_workspace,
                validated_steps=leaf_inputs,
                mutation=mutation,
                **({"cache_dir": effective_cache_dir} if fits_route else {}),
            )

        authority_context = required_authority.activate() if required_authority is not None else None
        if authority_context is not None:
            authority_context.__enter__()
        lifecycle.required_cache_authority = required_authority
        try:
            backends, backend_capabilities = _dataset_execution_capabilities(scope, func, root_backend, fits_route=fits_route, mutation=mutation)
            lifecycle.amend(backends=backends, backend_capabilities=backend_capabilities)
            _require_dataset_backend_capabilities(backend_capabilities, format_name=format_name, noun=noun)
            validated_inputs = _validate_dataset_inputs(scope, kwargs, fits_route=fits_route, noun=noun, validated=_validated_inputs)
            effective_cache_dir = cache_dir or scope.cache_dir or _recipe_cache_dir or config.cache.dir
            if mutation:
                cache_issues = _strict_mutation_cache_issues(scope, cache, _recipe_cache, cache_dir, _recipe_cache_dir, config)
                if cache_issues:
                    raise DatasetLifecycleUnavailableError(f"contained {format_name} mutation refused: " + "; ".join(cache_issues))
            overwrite_graph = None
            if overwrite_steps:
                from shinobi._overwrite import overwrite_cached_steps
                from shinobi.dataset_access import DatasetMode, plan_recipe_accesses, resolve_scope_dataset_accesses

                try:
                    # Validate every selector before deleting any CREATE output.
                    overwrite_cached_steps(scope, overwrite_steps, effective_cache_dir, validate_only=True)
                    if isinstance(scope, Recipe):
                        overwrite_plan = plan_recipe_accesses(
                            scope,
                            validated_inputs,
                            workspace=launch_workspace,
                            validated_inputs=validated_inputs,
                            overwrite_steps=frozenset(overwrite_steps),
                        )
                        overwrite_graph = overwrite_plan.graph
                        selected_accesses = overwrite_plan.accesses
                    else:
                        selected_accesses = {
                            scope.name: resolve_scope_dataset_accesses(
                                scope,
                                validated_inputs.model_dump(),
                                workspace=launch_workspace,
                                allow_existing_create=True,
                            )
                        }
                except ValueError as exc:
                    raise DatasetLifecycleUnavailableError(f"overwrite refused: {exc}") from exc
                creators = tuple(name for name in overwrite_steps if any(access.mode is DatasetMode.CREATE for access in selected_accesses.get(name, ())))
                if creators:
                    overwrites = overwrite_created_datasets(
                        scope,
                        validated_inputs,
                        creators,
                        workspace=launch_workspace,
                        cache_dir=effective_cache_dir,
                        run_id=run_id,
                    )
                    for record in overwrites:
                        if record.existed:
                            logger.warning("overwrite: deleted %s (step %s, field %s)", record.path, record.step, record.field)
                    lifecycle.amend(overwrites=overwrites)
            known_steps: dict[int | tuple[int, ...], dict[str, Any]] = {}
            accesses, leaf_inputs = scope_path_accesses(scope, validated_inputs, workspace=launch_workspace, known_steps=known_steps)
            planned_leaf_inputs = _snapshot_product_leaf_inputs(scope, known_steps)
            planned_inputs = _snapshot_product_inputs(scope, validated_inputs, workspace=launch_workspace) if not isinstance(scope, Recipe) else None
            scatter_accesses = _snapshot_scatter_accesses(scope, known_steps)
            planned = resolve_snapshot()
            lifecycle.transition(
                DatasetLifecyclePhase.PLANNED,
                (
                    f"resolved {len(planned.observations) + len(planned.absent_roots) + len(getattr(planned, 'pending_recoveries', ()))} contained ordinary {format_name} root(s) for mutation"
                    if mutation
                    else f"resolved {len(planned.observations)} contained ordinary {format_name} read root(s)"
                ),
                backends=backends,
                backend_capabilities=backend_capabilities,
                capability_supported=True,
                planned_accesses=planned.accesses,
                pre_observations=planned.observations,
                **({"absent_roots": planned.absent_roots} if mutation else {}),
            )
            resources = {resource for access in planned.accesses for resource in access.resources}
            access_issues = contained_access_issues(
                scope,
                validated_inputs,
                workspace=launch_workspace,
                dataset_resources=resources,
                validated_steps=leaf_inputs,
            )
            if access_issues:
                raise DatasetLifecycleUnavailableError(f"contained {format_name} {noun} refused: " + "; ".join(access_issues))
            writable_paths = [path for path, writes in accesses if writes]
            claim_workspace = ownership_workspace(launch_workspace, writable_paths) if writable_paths else launch_workspace
            lease = acquire_workspace(
                claim_workspace,
                run_id,
                kind="local",
                accesses=accesses,
            )
            lifecycle.transition(
                DatasetLifecyclePhase.CLAIMED,
                "acquired ownership covering every closure resource at its declared strength" if mutation else "acquired ownership covering every read-only closure resource",
                claim=lease.owner,
            )
            # CREATE destinations may have no host parent yet. Materialize
            # only those declared parents after acquiring their authority,
            # then repeat the same snapshot/path proof before tool dispatch.
            from shinobi.dataset_access import DatasetMode

            for access in planned.accesses:
                if access.mode is DatasetMode.CREATE and access.root is not None:
                    access.root.parent.mkdir(parents=True, exist_ok=True)
            revalidated = resolve_snapshot()
            covered = not claim_covers_accesses(lease.owner, revalidated.accesses) if mutation else claim_covers_snapshot(lease.owner, revalidated)
            if not dataset_snapshot_matches(planned, revalidated) or not covered:
                raise DatasetLifecycleUnavailableError(f"contained {format_name} {noun} refused before backend execution: the access plan or observation changed after claim")
            if mutation:
                # Crash recovery for the datasets this workflow writes, under
                # its exclusive claim -- which is what makes it safe without
                # the best-effort "am I alone" probe: no cooperating writer
                # can hold these paths now. Roots it only reads stay under a
                # shared claim and are left to the check below.
                written_roots = {access.root for access in revalidated.accesses if access.writes and access.root is not None}
                from shinobi.derived import derived_reads
                from shinobi.ownership import _resolved_leaf_inputs
                from shinobi.dataset_lifecycle import _claimed_for

                for leaf, values, unresolved in _resolved_leaf_inputs(
                    scope, validated_inputs, step_inputs={}, validated_steps=leaf_inputs, known_steps=known_steps, workspace=launch_workspace
                ):
                    # The same reads the claim resolved; contained_access_issues
                    # has already refused any that a runtime-dependent input defers.
                    known = {name: value for name, value in values.items() if name not in unresolved}
                    for read in derived_reads(leaf, known, launch_workspace, defer_unresolved=True):
                        if read.mutable and read.member == "file":
                            if not _claimed_for(lease.owner, read.path, True):
                                raise DatasetLifecycleUnavailableError(f"auxiliary recovery requires an exclusive claim for {read.path}")
                            written_roots.add(read.path)
                notes = reconcile(effective_cache_dir, get_cache_manifest(effective_cache_dir), paths=written_roots, exact=True) if written_roots else []
                if notes:
                    for note in notes:
                        logger.warning("dataset recovery: %s", note)
                    lifecycle.amend(recovery=(*lifecycle.record.recovery, *notes))
            # An interrupted writer may have left a journal while snapshots were
            # enabled previously.  The current snapshot policy cannot make that
            # pending mutation safe to recover under a shared read claim.
            pending = pending_dataset_recovery(effective_cache_dir, revalidated)
            if pending:
                raise DatasetLifecycleUnavailableError(
                    f"contained {format_name} {noun} refused before backend execution: pending mutation recovery requires an exclusive writer claim: "
                    + ", ".join(map(str, pending))
                )
            if mutation and (notes or getattr(revalidated, "pending_recoveries", ())):
                # Recovery may have rolled a dataset back; the baseline the
                # workflow runs against is the recovered one.
                revalidated = resolve_snapshot()
                if getattr(revalidated, "pending_recoveries", ()):
                    raise DatasetLifecycleUnavailableError("provisional CREATE replay remains pending after exclusive recovery")
                if claim_covers_accesses(lease.owner, revalidated.accesses):
                    raise DatasetLifecycleUnavailableError("post-recovery dataset resources exceed the exclusive workflow claim")
                lifecycle.amend(pre_observations=revalidated.observations)
                planned = revalidated
            lifecycle.transition(
                DatasetLifecyclePhase.REVALIDATED,
                "post-claim access plan and observation match the claimed baseline",
            )
            if overwrite_steps:
                # Read-only imaging invalidation also runs under the workflow's
                # claim. Match scattered cache instances, not only their parent.
                for note in overwrite_cached_steps(scope, overwrite_steps, effective_cache_dir, root_graph=overwrite_graph):
                    logger.warning("overwrite: %s", note)
            lifecycle.transition(
                DatasetLifecyclePhase.EXECUTING,
                f"entering contained local dispatch under the {'exclusive' if mutation else 'shared read'} claim",
            )
            planned_roots = tuple(sorted({access.root for access in planned.accesses if access.root is not None}, key=str))
            executing = True
            try:
                result = _dispatch(
                    scope,
                    func,
                    backend=backend,
                    cache=cache,
                    cache_dir=cache_dir,
                    stream=stream,
                    provenance=provenance,
                    sandbox=sandbox,
                    _recipe_backend=_recipe_backend,
                    _recipe_cache=_recipe_cache,
                    _recipe_cache_dir=_recipe_cache_dir,
                    _recipe_stream=_recipe_stream,
                    _recipe_pin=_recipe_pin,
                    _recipe_sandbox=_recipe_sandbox,
                    _cache_path=_cache_path,
                    _config=config,
                    _provenance_target=_provenance_target,
                    _builder_origin=_builder_origin,
                    _input_keys=_input_keys,
                    _wired_fields=_wired_fields,
                    _budget=_budget,
                    _run_id=run_id,
                    _slice_index=_slice_index,
                    _execution_identity=_execution_identity,
                    _snapshot_success_record=_snapshot_success_record,
                    _snapshot_success_step_path=_snapshot_success_step_path,
                    _result_precommit=_result_precommit,
                    _result_commit=_result_commit,
                    # A mutation workflow validates and publishes per leaf:
                    # each writer's successor must be committed before the
                    # next leaf consumes it, so nothing can wait for the end.
                    _publication_gate=None if mutation else hold_publication,
                    _workspace_claimed=True,
                    _dataset_lifecycle=lifecycle,
                    _validated_inputs=validated_inputs,
                    _planned_inputs=planned_inputs,
                    _planned_leaf_inputs=planned_leaf_inputs,
                    _scatter_accesses=scatter_accesses,
                    _leaf_inputs=leaf_inputs,
                    **kwargs,
                )
            except BaseException as exc:
                if mutation:
                    # Each leaf has already validated, rolled back or marked
                    # its own datasets; the workflow record states the end.
                    try:
                        final, _absent = (
                            observe_current_accesses(planned.accesses, lifecycle, effective_cache_dir)
                            if fits_route
                            else observe_access_roots(planned.accesses, planned_roots, launch_workspace)
                        )
                    except BaseException as observe_exc:
                        exc.add_note(f"final dataset observation also failed: {type(observe_exc).__name__}: {observe_exc}")
                        final = ()
                    transition_preserving(
                        DatasetLifecyclePhase.FAILED,
                        f"execution raised {type(exc).__name__}: {exc}",
                        exc,
                        post_observations=final,
                    )
                    raise
                try:
                    post = resolve_lifecycle_snapshot(
                        scope,
                        validated_inputs,
                        workspace=launch_workspace,
                        validated_steps=leaf_inputs,
                    )
                except BaseException as observe_exc:
                    violation = DatasetLifecycleViolationError(f"strict {format_name} reader failed and its read-only postcondition could not be established")
                    transition_preserving(
                        DatasetLifecyclePhase.FAILED,
                        f"execution raised {type(exc).__name__}; post-execution observation failed: {type(observe_exc).__name__}: {observe_exc}",
                        violation,
                    )
                    raise violation from exc
                if not dataset_snapshot_matches(planned, post):
                    violation = DatasetLifecycleViolationError(f"strict {format_name} reader changed its dataset before failing")
                    transition_preserving(
                        DatasetLifecyclePhase.FAILED,
                        f"execution raised {type(exc).__name__} and the {format_name} changed",
                        violation,
                        post_observations=post.observations,
                    )
                    raise violation from exc
                transition_preserving(
                    DatasetLifecyclePhase.FAILED,
                    f"execution raised {type(exc).__name__}: {exc}",
                    exc,
                    post_observations=post.observations,
                )
                raise
            if mutation:
                try:
                    final, _absent = (
                        observe_current_accesses(planned.accesses, lifecycle, effective_cache_dir)
                        if fits_route
                        else observe_access_roots(planned.accesses, planned_roots, launch_workspace)
                    )
                except BaseException as exc:
                    violation = DatasetLifecycleViolationError(f"strict {format_name} workflow completed but its final dataset observation could not be established")
                    transition_preserving(DatasetLifecyclePhase.FAILED, f"final observation failed: {type(exc).__name__}: {exc}", violation)
                    raise violation from exc
                # Written roots were validated leaf by leaf; a root nothing
                # declared a write to must be exactly as planned.
                written = {access.root for access in planned.accesses if access.writes}
                baseline = {observation.root: observation for observation in planned.observations}
                changed = sorted(
                    (observation.root for observation in final if observation.root not in written and not dataset_observation_matches(baseline.get(observation.root), observation)),
                    key=str,
                )
                if changed:
                    violation = DatasetLifecycleViolationError(f"strict {format_name} workflow changed a dataset it declared only as read: " + ", ".join(map(str, changed)))
                    transition_preserving(DatasetLifecyclePhase.FAILED, str(violation), violation, post_observations=final)
                    raise violation
                lifecycle.transition(
                    DatasetLifecyclePhase.VALIDATED,
                    "every leaf's declared postconditions held and read-only roots are unchanged",
                    post_observations=final,
                )
                if result.success:
                    lifecycle.transition(DatasetLifecyclePhase.COMMITTED, f"contained local {format_name} mutation workflow committed")
                else:
                    lifecycle.transition(DatasetLifecyclePhase.FAILED, f"native workflow returned non-zero status {result.returncode}")
                return result
            try:
                post = resolve_lifecycle_snapshot(
                    scope,
                    validated_inputs,
                    workspace=launch_workspace,
                    validated_steps=leaf_inputs,
                )
            except BaseException as exc:
                violation = DatasetLifecycleViolationError(f"strict {format_name} reader completed but its read-only postcondition could not be established")
                transition_preserving(
                    DatasetLifecyclePhase.FAILED,
                    f"post-execution observation failed: {type(exc).__name__}: {exc}",
                    violation,
                )
                raise violation from exc
            if not dataset_snapshot_matches(planned, post):
                violation = DatasetLifecycleViolationError(f"strict {format_name} reader changed its dataset")
                transition_preserving(
                    DatasetLifecyclePhase.FAILED,
                    f"read-only postcondition failed: the {format_name} access plan or observation changed during execution",
                    violation,
                    post_observations=post.observations,
                )
                raise violation
            lifecycle.transition(
                DatasetLifecyclePhase.VALIDATED,
                "read-only postcondition matches the claimed baseline",
                post_observations=post.observations,
            )
            publish_validated_result()
            if result.success:
                lifecycle.transition(DatasetLifecyclePhase.COMMITTED, f"contained local {format_name} read committed")
            else:
                lifecycle.transition(
                    DatasetLifecyclePhase.FAILED,
                    f"native reader returned non-zero status {result.returncode}",
                )
            return result
        except BaseException as exc:
            primary_error = exc
            if lifecycle.record.phase not in {
                DatasetLifecyclePhase.COMMITTED,
                DatasetLifecyclePhase.REFUSED,
                DatasetLifecyclePhase.FAILED,
            }:
                phase = DatasetLifecyclePhase.FAILED if executing else DatasetLifecyclePhase.REFUSED
                transition_preserving(phase, f"{type(exc).__name__}: {exc}", exc)
            if isinstance(exc, WorkspaceOwnershipError):
                wrapped = DatasetLifecycleUnavailableError(f"contained {format_name} {noun} claim refused: {exc}")
                primary_error = wrapped
                raise wrapped from exc
            raise
        finally:
            if authority_context is not None:
                authority_context.__exit__(None, None, None)
            if lease is not None:
                try:
                    lease.release()
                except BaseException as cleanup_exc:
                    if primary_error is None:
                        raise
                    primary_error.add_note(
                        f"workspace lease cleanup also failed: {type(cleanup_exc).__name__}: {cleanup_exc}; the exact claim remains for inspection/reconciliation"
                    )
                    logger.exception("contained %s %s failed and its workspace lease cleanup also failed", format_name, noun)
    if dataset_declarations and _dataset_lifecycle is None:
        _refuse_unenforced_datasets(scope)
    if _cache_path is None and not _workspace_claimed:
        from shinobi.ownership import acquire_workspace, ownership_workspace, scope_declares_writes, scope_path_accesses, scope_requires_ownership

        if scope_requires_ownership(scope):
            # Ownership must see exactly the values execution will see,
            # including defaults and default factories. Validate once and
            # thread that instance into ExecContext: validating separately
            # could claim one factory-produced path and execute with another.
            validated_inputs = _validated_inputs if _validated_inputs is not None else _validate_inputs(scope, kwargs)
            launch_workspace = Path.cwd()
            known_steps: dict[int | tuple[int, ...], dict[str, Any]] = {}
            accesses, leaf_inputs = scope_path_accesses(scope, validated_inputs, workspace=launch_workspace, known_steps=known_steps)
            planned_leaf_inputs = _snapshot_product_leaf_inputs(scope, known_steps)
            scatter_accesses = _snapshot_scatter_accesses(scope, known_steps)
            writes = [path for path, writes in accesses if writes]
            if writes:
                workspace = ownership_workspace(launch_workspace, writes)
            elif scope_declares_writes(scope):
                workspace = launch_workspace.resolve()
                accesses.append((workspace, True))
            else:
                workspace = launch_workspace.resolve()
            lease = acquire_workspace(
                workspace,
                run_id,
                kind="local",
                accesses=accesses,
            )
            try:
                return _dispatch(
                    scope,
                    func,
                    backend=backend,
                    cache=cache,
                    cache_dir=cache_dir,
                    stream=stream,
                    provenance=provenance,
                    sandbox=sandbox,
                    _recipe_backend=_recipe_backend,
                    _recipe_cache=_recipe_cache,
                    _recipe_cache_dir=_recipe_cache_dir,
                    _recipe_stream=_recipe_stream,
                    _recipe_pin=_recipe_pin,
                    _recipe_sandbox=_recipe_sandbox,
                    _cache_path=_cache_path,
                    _config=config,
                    _provenance_target=_provenance_target,
                    _builder_origin=_builder_origin,
                    _input_keys=_input_keys,
                    _wired_fields=_wired_fields,
                    _budget=_budget,
                    _run_id=run_id,
                    _slice_index=_slice_index,
                    _execution_identity=_execution_identity,
                    _snapshot_success_record=_snapshot_success_record,
                    _snapshot_success_step_path=_snapshot_success_step_path,
                    _result_precommit=_result_precommit,
                    _result_commit=_result_commit,
                    _publication_gate=_publication_gate,
                    _workspace_claimed=True,
                    _boundary_fields=_boundary_fields,
                    _assembled_boundary_fields=_assembled_boundary_fields,
                    overwrite_steps=overwrite_steps,
                    _dataset_lifecycle=_dataset_lifecycle,
                    _validated_inputs=validated_inputs,
                    _leaf_inputs=leaf_inputs,
                    _planned_inputs=validated_inputs if not isinstance(scope, Recipe) else None,
                    _planned_leaf_inputs=planned_leaf_inputs,
                    _scatter_accesses=scatter_accesses,
                    **kwargs,
                )
            finally:
                lease.release()
    if overwrite_steps and not dataset_declarations:
        from shinobi._overwrite import overwrite_cached_steps

        for note in overwrite_cached_steps(scope, overwrite_steps, cache_dir or scope.cache_dir or _recipe_cache_dir or config.cache.dir):
            logger.warning("overwrite: %s", note)
    if _cache_path is None:
        # Top-level entry: the start of a run, and the memoized boundary-path
        # hashes and execution-environment identities must not outlive one.
        # Anything could have happened to the workspace, a mutable image tag,
        # or a venv between two runs sharing a process, and none of it went
        # through the post-execution invalidation below.
        invalidate_path_hashes()
        from shinobi.backends.container import clear_image_pin_cache
        from shinobi.backends.venv import venv_digest

        clear_image_pin_cache()
        venv_digest.cache_clear()
        # Whether boundary fingerprints carry a content sample is a property
        # of the workspace, not of a step, so it is set once per run rather
        # than passed down (see `cache.set_content_sample`).
        set_content_sample(config.cache.content_sample)
    cache_enabled = cache if cache is not None else scope.cache if scope.cache is not None else _recipe_cache if _recipe_cache is not None else config.cache.enabled
    # A strict MSv2 writer caches automatically: its dataset states are
    # named by cache key. The workflow has already refused any *explicit*
    # disable on its path (`_strict_mutation_cache_issues`), so the only
    # value overridden here is an inherited or configured default.
    strict_cache_auto = (
        _dataset_lifecycle is not None
        and getattr(_dataset_lifecycle, "mutation", False)
        and not isinstance(scope, Recipe)
        and cache is None
        and scope.cache is None
        and not cache_enabled
        and bool(_leaf_dataset_writes(scope))
    )
    if strict_cache_auto:
        cache_enabled = True
    cache_dir_value = cache_dir or scope.cache_dir or _recipe_cache_dir or config.cache.dir
    cache_path = _cache_path or scope.name
    stream_enabled = stream if stream is not None else _recipe_stream if _recipe_stream is not None else config.log.stream
    # Manifest emission and image pinning resolve highest-priority-first like
    # cache: explicit arg (CLI --provenance, sets both) > inherited-from-recipe
    # (pinning only) > config default.
    provenance_mode = config.provenance.resolve(provenance, inherited_pin=_recipe_pin)
    manifest_backend = backend or scope.backend or _recipe_backend or config.backend.default
    # Sandbox resolves like cache: explicit arg > the scope's own value >
    # inherited-from-recipe > config default. The resolved switch travels as
    # the scratch root itself (None = disabled).
    sandbox_enabled = sandbox if sandbox is not None else scope.sandbox if scope.sandbox is not None else _recipe_sandbox if _recipe_sandbox is not None else config.sandbox.enabled
    # A Recipe-shaped scope is never itself cached -- its own sub-steps
    # each get their own cache check via their own recursive _dispatch
    # call (see shinobi.cache's module docstring for why).
    cacheable = cache_enabled and not isinstance(scope, Recipe)
    # Input factories can change the scope declaration. Validate once and
    # recheck support before announcing this run or recovering snapshots.
    if _validated_inputs is None:
        _validated_inputs = _validate_inputs(scope, kwargs)
    validate_derived_read_scope(scope)
    # Mutation-chain snapshots (shinobi.snapshots) ride on caching being on
    # *somewhere* in the effective chain, not on this scope being cacheable.
    # An uncached mutating step inside an otherwise-cached recipe still has
    # to dirty the journal, or a cached consumer downstream would restore
    # over work it cannot see -- see the never-worse rules.
    # Two different questions, and conflating them silently disabled crash
    # recovery for every real pipeline. Whether Tier 1 is *active for this
    # run* has nothing to do with the shape of the scope being dispatched;
    # whether *this scope* gets a snapshot guard does, because a Recipe is
    # never itself cached and mutates nothing of its own -- its leaves do.
    # A top-level target is almost always a Recipe, so gating reconciliation
    # on the leaf-level answer meant it never ran outside the tests that
    # called it directly.
    snapshots_active = config.cache.snapshots.mode != "off" and (cache_enabled or bool(_recipe_cache) or config.cache.enabled)
    snapshots_enabled = snapshots_active and not isinstance(scope, Recipe)
    if _cache_path is None and snapshots_active:
        # Crash recovery, before any step of this run looks at the disk --
        # but only once we can show no other shinobi is live on this cache
        # directory. Reconciliation reads "marker set, no manifest entry" as
        # a corpse and rolls the workspace back; against a run that is merely
        # still going, that deletes its work mid-write. When we cannot
        # establish we are alone we skip, which is safe: the marker stays
        # set, so the next restore still forces a rollback (branch 1), and
        # only the tidying waits.
        from shinobi.ownership import partitioned_write_paths

        reconcile_paths = partitioned_write_paths()
        if _dataset_lifecycle is not None:
            claim = _dataset_lifecycle.record.claim
            reconcile_paths = {Path(access.path) for access in claim.accesses if access.writes} if claim is not None else set()
        presence = announce_run(cache_dir_value, run_id)
        alone = presence.alone()
        if alone and (reconcile_paths is None or reconcile_paths):
            for note in reconcile(
                cache_dir_value,
                get_cache_manifest(cache_dir_value),
                paths=reconcile_paths,
                exact=_dataset_lifecycle is not None or partitioned_write_paths() is not None,
            ):
                logger.warning("cache: %s", note)
        elif not alone:
            logger.warning(
                "cache: not reconciling %s -- another shinobi process appears to be using it (or this filesystem does not support locking). Interrupted steps still recover on their own; run 'ninja cache check' when the other run has finished.",
                cache_dir_value,
            )

    ctx = ExecContext(
        scope,
        kwargs,
        backend_override=backend,
        recipe_backend=_recipe_backend,
        config=_config,
        cache_enabled=cache_enabled,
        cache_forced_off=cache is False,
        cache_dir=cache_dir_value,
        cache_path=cache_path,
        stream=stream_enabled,
        pin=provenance_mode.pin,
        sandbox_root=config.sandbox.dir if sandbox_enabled else None,
        clear_outputs=config.execution.clear_stale_outputs,
        input_keys=_input_keys,
        budget=_budget,
        run_id=run_id,
        validated_inputs=_validated_inputs,
        planned_inputs=_planned_inputs,
        planned_leaf_inputs=_planned_leaf_inputs,
        scatter_accesses=_scatter_accesses,
        leaf_inputs=_leaf_inputs,
        dataset_lifecycle=_dataset_lifecycle,
        publication_gate=_publication_gate,
    )

    ctx.validate_contained_inputs()

    def validate_ordinary_outputs(result):
        if result.success:
            validate_dataset_outputs = getattr(strict_leaf, "validate_output_paths", None)
            if validate_dataset_outputs is not None:
                validate_dataset_outputs(result.outputs)
            from shinobi.ownership import validate_ordinary_creator_outputs

            validate_ordinary_creator_outputs(
                scope,
                result.outputs,
                workspace=_dataset_lifecycle.workspace if _dataset_lifecycle is not None else Path.cwd(),
                dataset_resources=ctx.workflow_dataset_resources(),
                planned_inputs=ctx._planned_inputs,
            )

    manifest = None
    cache_key = None

    def publish(action: Callable[[], None]) -> None:
        if _publication_gate is None:
            action()
        else:
            _publication_gate(action)

    # A leaf carrying a strict dataset contract inside a dataset lifecycle:
    # it records its own cache decision, observations and outcomes.
    strict_leaf = None
    if _dataset_lifecycle is not None and not isinstance(scope, Recipe):
        from shinobi.dataset_access import scope_has_dataset_contract

        from shinobi.fits_access import scope_has_fits_contract

        if getattr(_dataset_lifecycle, "kind", None) == "fits" and scope_has_fits_contract(scope):
            from shinobi.fits_lifecycle import StrictFITSLeaf

            strict_leaf = StrictFITSLeaf(_dataset_lifecycle, cache_path, scope, ctx.prepare_inputs())
        elif scope_has_dataset_contract(scope):
            from shinobi.dataset_lifecycle import StrictLeaf

            strict_leaf = StrictLeaf(_dataset_lifecycle, cache_path, scope, ctx.prepare_inputs())

    if cacheable:
        execution_identity = _execution_identity or _local_execution_identity(scope, ctx, pinned=provenance_mode.pin, func=func)
        if execution_identity is None:
            logger.warning("step %s: cache disabled -- selected execution environment could not be fingerprinted", cache_path)
            cacheable = False
    if strict_leaf is not None and strict_leaf.writes and not (cacheable and snapshots_enabled):
        format_name = "FITS" if getattr(strict_leaf.lifecycle, "kind", None) == "fits" else "MSv2"
        reason = f"exact {format_name} mutation recovery names states by cache key and needs Tier 1 snapshots, but " + (
            "this step is not cacheable (disabled, or its execution environment could not be fingerprinted)" if not cacheable else "snapshots are off"
        )
        strict_leaf.fail(None, reason, refused=True)
        raise DatasetLifecycleUnavailableError(f"strict {format_name} mutation of {cache_path!r} refused before launch: {reason}")
    required_key = config.cache.required.get(cache_path)
    if required_key is None and strict_leaf is not None:
        authority = getattr(strict_leaf.lifecycle, "required_cache_authority", None)
        if authority is not None:
            # Planning admitted this existing CREATE target only as a replay.
            # It must pass the ordinary key/output/lineage checks below; never
            # fall through to launching a creator against an existing MS.
            required_key = authority.replayed.get(cache_path)
    if required_key is not None and not cacheable:
        raise DatasetLifecycleUnavailableError(f"required cache {cache_path!r} unavailable: caching is disabled or execution identity is unknown")
    if cacheable:
        manifest = get_cache_manifest(cache_dir_value)
        prepared_for_key = ctx.prepare_inputs()
        derived_identity = strict_leaf.select_derived_states(get_journal(cache_dir_value)) if strict_leaf is not None else None
        cache_key = compute_cache_key(scope, func, prepared_for_key, _input_keys, execution_identity, derived_identity)
        if required_key is not None and cache_key != required_key:
            raise DatasetLifecycleUnavailableError(f"required cache {cache_path!r} key mismatch: expected {required_key}, computed {cache_key}")
        if required_key is None and strict_leaf is not None and getattr(strict_leaf.lifecycle, "kind", None) == "fits":
            strict_leaf.repair_cache(manifest, cache_key, scope, prepared_for_key, defer_fits_fields=strict_leaf.deferred_output_fields() if _cache_path is not None else ())
        hit = manifest.check(
            cache_path,
            cache_key,
            scope,
            prepared_for_key,
            defer_fits_fields=strict_leaf.deferred_output_fields()
            if _cache_path is not None and strict_leaf is not None and getattr(strict_leaf.lifecycle, "kind", None) == "fits"
            else (),
        )
        if hit is not None and strict_leaf is not None and not strict_leaf.decide_reuse(cache_key, _input_keys, get_journal(cache_dir_value)):
            # The key and outputs match, but the dataset has moved on to a
            # state that does not contain this step's work (see
            # `snapshots.strict_reuse_issue`). Re-run it: the guard restores
            # its exact predecessor first.
            logger.warning("step %s: cache hit rejected for strict dataset reuse -- %s", cache_path, strict_leaf.cache.reason)
            hit = None
        if hit is not None:
            validate_ordinary_outputs(hit)
            # A hit stands in for the run that first produced this key, so it
            # must advertise the same provenance -- otherwise dependents would
            # see the producer's key vanish and their own keys would flip
            # between runs purely on whether the producer hit or ran.
            hit.cache_key = cache_key
            if hit.venv_digest is None and execution_identity.venv_digest is not None:
                # The key embeds this fingerprint, so a match proves it even
                # when the recording run did not pin (and so stored none).
                # Venv steps stay unpinned in the manifest either way.
                hit.venv_digest = execution_identity.venv_digest
            logger.info("step %s: cache hit -- skipping run", cache_path)

            def publish_hit() -> None:
                if _result_precommit is not None:
                    _result_precommit(hit)
                validate_ordinary_outputs(hit)
                if _result_commit is not None:
                    _result_commit(hit, lambda: None)
                if _cache_path is None and provenance_mode.manifest:
                    emit_run_manifest(hit, config, backend=manifest_backend, target=_provenance_target, builder_origin=_builder_origin)

            publish(publish_hit)
            return hit

    if required_key is not None:
        raise DatasetLifecycleUnavailableError(f"required cache {cache_path!r} has no valid reusable hit; refusing before launch or snapshot restore")

    logger.info(
        "step %s: starting%s",
        cache_path,
        " (sandboxed)" if sandbox_enabled else "",
    )
    # Tier 1's pre-run hooks: roll the mutated paths back to the states this
    # step's DAG position calls for, then mark them in flight, then snapshot
    # what is being consumed. All of it after the cache key is computed --
    # which is safe because a mutated path contributes only its path string
    # to the key, so no restore can move it (see `snapshots.before_run`).
    if strict_leaf is not None:
        strict_leaf.decide_run(cache_key, _input_keys, cacheable=cacheable, automatic=strict_cache_auto)
    if strict_leaf is not None and strict_leaf.writes:
        assert cache_key is not None
        try:
            guard = _strict_snapshot_guard(
                scope,
                ctx,
                strict_leaf,
                cache_dir_value,
                cache_path,
                cache_key,
                run_id,
                _input_keys,
                _wired_fields,
                _boundary_fields,
                _boundary_elements,
                _slice_index,
                config,
                _snapshot_success_record,
                _snapshot_success_step_path,
            )
            guard.before_run()
        except BaseException as exc:
            strict_leaf.fail(None, f"refused before launch: {exc}", refused=True)
            raise
    else:
        guard = (
            _snapshot_guard(
                scope,
                ctx,
                cache_dir_value,
                cache_path,
                cache_key,
                run_id,
                _input_keys,
                _wired_fields,
                _slice_index,
                config,
                _snapshot_success_record,
                _snapshot_success_step_path,
                boundary_fields=_boundary_fields,
                assembled_boundary_fields=_assembled_boundary_fields,
            )
            if snapshots_enabled
            else None
        )
        if guard is not None and _publication_gate is not None:
            raise DatasetLifecycleUnavailableError("contained MSv2 read refused: a lifecycle leaf requires mutation recovery, which only the mutation lifecycle provides")
        if guard is not None:
            guard.before_run()
    if strict_leaf is not None:
        try:
            if getattr(strict_leaf.lifecycle, "kind", None) == "fits":
                strict_leaf.materialize_reads(cache_dir_value, _input_keys, cache_key, run_id, force_copy=config.cache.snapshots.mode == "copy")
            strict_leaf.observe_before(guard)
        except BaseException as exc:
            if guard is not None:
                guard.after_failure()
            strict_leaf.fail(guard, f"predecessor observation failed: {type(exc).__name__}: {exc}", refused=True)
            raise
    # Retain each result with its inventory: a callback may discard an earlier
    # execution before returning another result, and object IDs can be reused.
    ctx._product_captures = {} if cacheable else None
    products = None
    contract = None
    try:
        if cacheable:
            contract = product_contract(scope, prepared_for_key)
            fallback_capture = ProductCapture(scope, ctx.prepare_inputs(), Path.cwd())
        # The run may have been stopped while this step was being prepared. A
        # function body runs in this process, where nothing could stop it.
        refuse_if_stopped()
        if func is None:
            result = ctx.run()
        else:
            result = func(ctx)
            if result is None:
                result = ctx.run()
            elif not isinstance(result, StepResult):
                raise TypeError(f"step function {getattr(func, '__name__', func)!r} must return StepResult or None, got {type(result).__name__}")
        validate_ordinary_outputs(result)
        if result.success:
            from shinobi.fits_products import validate_fits_outputs

            validate_fits_outputs(scope, result.outputs)
        if cacheable and result.success:
            captured = ctx._product_captures.get(id(result))
            products = captured[1] if captured is not None else fallback_capture.finish(result.outputs)
    except BaseException as step_exc:
        # BaseException, not Exception: an interrupt is now an orderly unwind
        # (the child is stopped first), so the step's workspace needs the same
        # rollback any other failure gets. Catching only Exception left an
        # interrupted step relying on the marker-plus-reconcile path alone.
        logger.exception("step %s: raised", cache_path)
        if guard is not None:
            # The workspace goes back to exactly what it was before this step
            # touched it. The marker stays set on purpose -- the next run then
            # forces a rollback before re-executing.
            guard.after_failure()
        if strict_leaf is not None:
            strict_leaf.fail(guard, f"step raised {type(step_exc).__name__}: {step_exc}")
        # A worker's attempt has a publication protocol of its own for
        # failures, so only an ordinary local run records one here.
        if _cache_path is None and provenance_mode.manifest and _result_precommit is None and _result_commit is None:
            partial = _partial_run(step_exc, scope)
            if partial is not None:
                # Bound now: the name is gone once this block ends, and a
                # gate may hold the action until then.
                publish(lambda exc=step_exc: _emit_partial_manifest(partial, exc, config, backend=manifest_backend, target=_provenance_target, builder_origin=_builder_origin))
        raise
    finally:
        # This step may have written to the workspace -- including to an
        # unwired boundary path a *later* step reads, whose memoized content
        # hash would otherwise be pre-mutation and produce a false cache hit.
        # In the `finally` because a step that raised part-way through has
        # still had the chance to write. See `cache._hash_path`.
        invalidate_path_hashes()

    if strict_leaf is not None and result.success:
        # Exit status zero is not success for a strict step: its declared
        # postconditions decide, before anything names or publishes the
        # successor. A violating writer is rolled back to its predecessor.
        try:
            strict_leaf.validate(guard, result.outputs)
        except BaseException as exc:
            if guard is not None:
                guard.after_failure()
            strict_leaf.fail(guard, f"{type(exc).__name__}: {exc}")
            raise

    # A recipe's stdout/stderr aggregate its sub-steps', and each sub-step
    # already logged its own via its recursive _dispatch -- re-logging the
    # aggregate would duplicate every line.
    if result.kind != "recipe":
        # `display_label`, not `cache_path`: this prefix is repeated once per
        # line of the step's output, and the root scope name in it is constant
        # for the whole run. The lifecycle records below keep the full path --
        # they are one line per step, and there the identity is the point.
        shown = display_label(cache_path)
        for line in result.stdout.splitlines():
            logger.info("[%s] %s", shown, line)
        for line in result.stderr.splitlines():
            logger.info("[%s] %s", shown, line)
    if result.success:
        logger.info("step %s: finished (returncode 0)", cache_path)
    else:
        logger.error("step %s: failed (returncode %s)", cache_path, explain_returncode(result.returncode))

    if cacheable:
        result.cache_key = cache_key

    def publish_result() -> None:
        if result.success:
            try:
                if _result_precommit is not None:
                    _result_precommit(result)
                validate_ordinary_outputs(result)
            except BaseException as exc:
                if guard is not None:
                    guard.after_failure()
                if strict_leaf is not None:
                    strict_leaf.fail(guard, f"publication fence failed: {type(exc).__name__}: {exc}")
                raise

            # The five-stage commit lives in the guard so its ordering
            # constraints are enforced in one place -- above all that the tip
            # snapshot (S1) precedes the explicit success oracle (S3), or a
            # committed result could name a state with nothing snapshotted.
            def _record_cache() -> None:
                if cacheable:
                    manifest.record(cache_path, cache_key, result, run_id=run_id, product_contract=contract, products=products)

            def _commit() -> None:
                if strict_leaf is not None and getattr(strict_leaf.lifecycle, "kind", None) == "fits" and cacheable:
                    strict_leaf.freeze_publication(result, run_id, contract, products)
                if _result_commit is None:
                    if strict_leaf is not None:
                        # Local strict dispatch retains the lifecycle leaf as
                        # its explicit success oracle.
                        strict_leaf.commit()
                    _record_cache()
                else:
                    if strict_leaf is not None:
                        # Detached execution uses the immutable AttemptRecord
                        # as its oracle.  Commit lifecycle evidence first so
                        # that record can embed it; the reusable cache index
                        # still follows the immutable record.
                        strict_leaf.commit()
                    _result_commit(result, _record_cache)

            if guard is not None:
                try:
                    guard.after_success(_commit)
                except BaseException as exc:
                    # Before S3 the guard has rolled back; after it, the
                    # committed oracle stands and only tidying failed.
                    if strict_leaf is not None and not guard.oracle_durable and not guard.oracle_unknown:
                        strict_leaf.fail(guard, f"commit failed: {type(exc).__name__}: {exc}")
                    raise
            else:
                _commit()
        else:
            if guard is not None:
                guard.after_failure()
            if strict_leaf is not None:
                strict_leaf.fail(guard, f"step returned non-zero status {result.returncode}")
            if _result_precommit is not None:
                _result_precommit(result)
            if _result_commit is not None:
                _result_commit(result, lambda: None)
        if _cache_path is None and provenance_mode.manifest:
            emit_run_manifest(result, config, backend=manifest_backend, target=_provenance_target, builder_origin=_builder_origin)

    publish(publish_result)
    return result


def _fill_outputs(cab: Cab, prepared: dict[str, Any], run, wrangled: dict[str, Any]):
    """Fill the cab's outputs_model by priority: wrangler value >
    same-named final input > reserved run field (returncode/stdout/stderr)
    > `ParamMeta.implicit` template/constant > field default.

    An `implicit` string containing `{...}` placeholders is resolved as a
    `str.format` template against `prepared` (the step's own validated
    input values) -- e.g. wsclean's `implicit="{prefix}-MFS-image.fits"`
    derives its output path from the `prefix` input. A plain string with
    no placeholders is used as-is, same as an input field's `implicit`.
    """
    from shinobi.steps.schema import StaticOutputResolutionError, static_output_values

    reserved = {"returncode": run.returncode, "stdout": run.stdout, "stderr": run.stderr}
    # Higher-priority runtime sources must also suppress evaluation of a
    # lower-priority implicit template.  A wrangler (or reserved backend
    # result without a same-named input) is sufficient even when that unused
    # template cannot be formatted from the prepared inputs.
    skip_static = set(wrangled) | {name for name in reserved if name not in prepared}
    try:
        static = static_output_values(cab, prepared, skip_outputs=skip_static, strict_templates=True)
    except StaticOutputResolutionError as exc:
        raise ParameterError(str(exc)) from exc
    values: dict[str, Any] = {}
    for name in cab.outputs_model.model_fields:
        if name in wrangled:
            values[name] = wrangled[name]
        elif name in prepared:
            values[name] = static[name]
        elif name in reserved:
            values[name] = reserved[name]
        elif name in static:
            values[name] = static[name]
    try:
        return cab.outputs_model(**values)
    except ValidationError as exc:
        raise ParameterError(f"{cab.name}: output validation failed:\n{exc}") from exc


def _report_elision(run: BackendRun, label: str, *, wrangled: bool) -> None:
    """Say so when a step's captured output was capped.

    Two different events, deliberately at two different levels. Ordinary
    elision is a *note*: the run is fine, the dropped lines are progress
    chatter, and the text says where they were -- logging it at WARNING
    would train operators to ignore the word on a chatty pipeline. It does
    not claim the run log escaped: that log is written from this same
    captured text (see `_dispatch`), so it carries the elision marker too,
    and only the live echo saw every line. A
    dropped *wrangler-matching* line is a warning, because the buffer
    retains matches wherever they occur, so reaching this means the
    retained-match ceiling was hit and an output value may be missing.
    """
    dropped = run.stdout_dropped + run.stderr_dropped
    if not dropped:
        return
    logger.info(
        "step %s: %s line%s of captured output elided (log.capture_head_lines/capture_tail_lines); the live stream was not capped, but the run log is written from this same captured text and carries the elision",
        label,
        dropped,
        "s" if dropped != 1 else "",
    )
    if run.wrangler_lines_dropped and wrangled:
        warnings.warn(
            f"step '{label}': output was capped past the point where its wranglers could all be applied, so a declared output may be unset or stale; raise log.capture_head_lines/capture_tail_lines to re-run with the full capture",
            stacklevel=2,
        )


def _run_cab(
    cab: Cab,
    prepared: dict[str, Any],
    backend_name: str,
    *,
    label: str = "",
    stream: bool = True,
    pin: bool = False,
    sandbox_root: str | None = None,
    clear_outputs: bool = True,
    dataset_plan: Any | None = None,
    dataset_resources: set[Path] | None = None,
    planned_inputs: BaseModel | dict[str, Any] | _ProductReservations | None = None,
    product_captures: dict[int, tuple[StepResult, list[str] | None]] | None = None,
    config: AppConfig | None = None,
) -> StepResult:
    # `build_argv` would refuse this too, but only after the sandbox, stale
    # output clearing and parent creation below. `ctx.run()` from a bound
    # function reaches here without `_dispatch`'s planning-time refusal.
    require_executable_flavour(cab)
    # Sandboxed run (shinobi.sandbox): the tool's cwd is a private scratch
    # dir; path-typed inputs are anchored back at the workspace so the tool
    # still reads/mutates the caller's real files. argv and the backend's
    # bind mounts are built from the anchored values, but output filling
    # below keeps the caller's original (workspace-relative) values, so
    # declared output paths stay stable whether or not a sandbox was used.
    sandbox_dir = None
    run_inputs = prepared
    workspace = Path.cwd()
    planned = (
        _snapshot_product_inputs(cab, planned_inputs if planned_inputs is not None else prepared)
        if dataset_resources or cab.derived_reads or any(meta.family for meta in cab.field_meta.values())
        else None
    )
    run_planned = planned
    if cab.derived_reads:
        from shinobi.derived import planned_reads_unchanged

        if planned is None or planned.derived != cab.derived_reads or not planned_reads_unchanged(cab, planned.inputs, prepared, workspace):
            raise DatasetLifecycleUnavailableError("derived dependency paths/declarations changed after planning")
    if dataset_resources or any(meta.family for meta in cab.field_meta.values()):
        from shinobi.ownership import validate_contained_execution

        validate_contained_execution(cab, prepared, workspace=workspace, dataset_resources=dataset_resources or set(), planned_inputs=planned)
    if sandbox_root is not None:
        sandbox_dir = create_sandbox(sandbox_root, label or cab.name, **({"dataset_resources": dataset_resources} if dataset_resources else {}))
        run_inputs = absolutize_path_inputs(cab, prepared, workspace)
        if planned is not None:
            run_planned = planned.with_inputs(absolutize_path_inputs(cab, planned.inputs, workspace), workspace=sandbox_dir)
    # Against `run_inputs`, so the destinations are the ones the tool is
    # really given, and before the run, because a tool that refuses to
    # overwrite has already failed by the time anything harvests.
    run_cwd = sandbox_dir if sandbox_dir is not None else workspace
    from shinobi.backends.container import CONTAINER_RUNTIMES

    backend = get_step_backend(backend_name, config=config)
    uses_mounts = backend_name in CONTAINER_RUNTIMES or (backend_name == "slurm" and cab.image and getattr(backend, "container_runtime", None))
    if dataset_resources or any(meta.family for meta in cab.field_meta.values()):
        from shinobi.ownership import validate_contained_execution

        validate_contained_execution(cab, run_inputs, workspace=run_cwd, dataset_workspace=workspace, dataset_resources=dataset_resources or set(), planned_inputs=run_planned)
    validate_declared_writes(cab, run_inputs, run_cwd, error_type=BackendError if uses_mounts else ParameterError)
    from shinobi.derived import derived_reads, read_fingerprint, stage_derived_reads

    for read in derived_reads(cab, run_inputs, workspace):
        read_fingerprint(read, require=True)
    staged_reads = stage_derived_reads(cab, run_inputs, workspace, sandbox_dir) if sandbox_dir is not None else {}
    if clear_outputs:
        # A step that will not start must not delete what its last run made.
        refuse_if_stopped()
        clear_stale_outputs(cab, run_inputs, workspace, sandboxed=sandbox_dir is not None)
    created = prepare_output_parents(cab, run_inputs, run_cwd)
    prepared_observations = observe_prepared_parents(created)
    precreated = [path for path in created if sandbox_dir is not None and path.resolve().is_relative_to(sandbox_dir)]
    capture = (
        ProductCapture(cab, run_inputs, workspace, sandbox_dir, prepared_observations=prepared_observations, staged_reads=staged_reads)
        if product_captures is not None or cab.derived_reads or any(meta.family for meta in cab.field_meta.values())
        else None
    )
    argv = build_argv(cab, run_inputs)
    import shlex

    logger.debug("step %s: backend=%s argv: %s", label or cab.name, backend_name, shlex.join(argv))
    # The backend gets the prepared dict (not a rebuilt model) so MUTABLE
    # fields reach it as the caller's own objects by reference -- rebuilding
    # a pydantic model here would deep-copy every container and break that.
    backend_kwargs: dict[str, Any] = {
        "label": label or cab.name,
        "stream": stream,
        "pin": pin,
        "cwd": str(sandbox_dir) if sandbox_dir is not None else None,
    }
    # Preserve the long-standing call shape for third-party backends on
    # ordinary workflows. A strict route has already rejected an unknown
    # backend and may rely on this versioned plan, so it must be explicit.
    if dataset_plan is not None:
        backend_kwargs["dataset_plan"] = dataset_plan
    # For a backend that starts work other than through `run_streaming`, which
    # looks again itself. One interrupted between here and its submission still
    # submits.
    refuse_if_stopped()
    run = backend.run(cab, argv, run_inputs, **backend_kwargs)
    _report_elision(run, label or cab.name, wrangled=bool(cab.wranglers))
    lines = run.stdout.splitlines() + run.stderr.splitlines()
    wrangled = apply_wranglers(cab.wranglers, lines)
    if capture is not None:
        try:
            wrangled.update(capture.resolve_families(run.returncode == 0))
        except (OSError, ValueError) as exc:
            raise ParameterError(f"{cab.name}: family resolution failed: {exc}") from exc
    outputs = _fill_outputs(cab, prepared, run, wrangled)
    if run.returncode == 0 and dataset_resources:
        from shinobi.ownership import validate_ordinary_creator_outputs

        # Returned paths are untrusted publication targets. Check the frozen
        # host destinations before harvesting can replace workspace entries.
        validate_ordinary_creator_outputs(cab, outputs, workspace=workspace, dataset_resources=dataset_resources, planned_inputs=planned)
    if capture is not None and run.returncode == 0:
        try:
            capture.validate_output_ownership(outputs)
        except ValueError as exc:
            raise ParameterError(f"{cab.name}: {exc}") from exc
    capture_outputs = outputs
    if sandbox_dir is not None:
        outputs = relativize_path_outputs(cab, outputs, workspace)
        if run.returncode == 0:
            validate_harvest_paths(cab, outputs, run_inputs, sandbox_dir, workspace, dataset_resources or set(), _capture=capture)
            prune_unused_parents(precreated, prepared_observations)
            harvest_outputs(cab, outputs, run_inputs, sandbox_dir, workspace, _capture=capture, dataset_resources=dataset_resources)
            discard_sandbox(sandbox_dir)
        else:
            warnings.warn(
                f"step '{label or cab.name}' failed (returncode {explain_returncode(run.returncode)}); its sandbox is kept for post-mortem at {sandbox_dir}",
                stacklevel=2,
            )
    result = StepResult(
        name=cab.name,
        returncode=run.returncode,
        outputs=outputs,
        inputs=cab.inputs_model(**prepared),
        stdout=run.stdout,
        stderr=run.stderr,
        kind="cab",
        sandbox_path=str(sandbox_dir) if sandbox_dir is not None and sandbox_dir.exists() else None,
        backend=backend_name,
        image=cab.image,
        image_digest=run.image_digest,
        containerized=run.containerized,
        venv=run.venv,
        venv_digest=run.venv_digest,
        sandboxed=sandbox_dir is not None,
        resources=cab.resources,
    )
    if capture is not None and result.success:
        result.bundle_inventories = capture.bundle_inventories
        if product_captures is not None:
            product_captures[id(result)] = (result, capture.finish(capture_outputs))
    return result


def _resolve_wiring(ref, prepared: dict[str, Any], results: dict[str, StepResult]) -> dict[str, Any]:
    """A sub-step's effective kwargs: its per-step `params`, with wiring
    (recipe inputs via `InputRef`, upstream outputs via `OutputRef`) merged
    on top. Every `OutputRef.step` here is guaranteed to be in `results`
    already -- the scheduler only makes a step ready once all its upstream
    dependencies have completed.
    """

    def resolve_one(field: str, source: InputRef | OutputRef) -> Any:
        """Resolve a single wiring source to its concrete value.

        Args:
            source: Either an `InputRef` (a recipe input) or an `OutputRef`
                (an already-completed upstream step's output).

        Returns:
            The resolved value.
        """
        if isinstance(source, InputRef):
            return prepared[source.field]
        try:
            from shinobi.products import resolve_reference

            return resolve_reference(getattr(results[source.step].outputs, source.field), source.selection)
        except AttributeError as exc:
            raise StepError(f"step '{ref.name}' cannot resolve wiring for input '{field}': step '{source.step}' has no output '{source.field}'") from exc

    wired: dict[str, Any] = {}
    for field, source in ref.wiring.items():
        if isinstance(source, list):
            wired[field] = [resolve_one(field, s) for s in source]
        else:
            wired[field] = resolve_one(field, source)
    return {**ref.params, **wired}  # wiring overrides params


class ScatterError(ValueError):
    """A scattered step received inconsistent inputs: a scatter field is not
    a list, or two scatter fields declared for the same step have different
    lengths.
    """


def _build_scatter_slices(ref: StepRef, sub_kwargs: dict[str, Any]) -> list[dict[str, Any]]:
    """Build per-slice kwargs for a scattered step.

    Every scatter field must be a list and all must have the same length.
    Each returned slice is a copy of `sub_kwargs` with the scattered fields
    replaced by their element at that index.
    """
    spec = ref.scatter
    assert spec is not None
    fields = spec.fields
    lengths: set[int] = set()
    for field in fields:
        if field not in sub_kwargs:
            raise ScatterError(f"step '{ref.name}' scatters over '{field}' but no value was supplied for it (wiring or params must provide '{field}')")
        value = sub_kwargs[field]
        if not isinstance(value, list):
            raise ScatterError(f"step '{ref.name}' scatters over '{field}' but the resolved value is {type(value).__name__}, not a list")
        lengths.add(len(value))
    if len(lengths) != 1:
        lengths_str = ", ".join(sorted(str(length) for length in lengths))
        raise ScatterError(f"step '{ref.name}' scatter fields {fields} have different lengths: {lengths_str}")
    n = lengths.pop()
    slices: list[dict[str, Any]] = []
    for i in range(n):
        slice_kwargs = dict(sub_kwargs)
        for field in fields:
            slice_kwargs[field] = sub_kwargs[field][i]
        slices.append(slice_kwargs)
    return slices


def _scatter_inputs_model(scope: Scope, scatter_fields: set[str]) -> type[BaseModel]:
    """Model for the aggregated inputs of a scattered step.

    Scattered fields become lists of their element type; non-scattered
    fields keep their original type and declared default.
    """
    original = scope.inputs_model
    fields: dict[str, tuple[Any, Any]] = {}
    for name, field in original.model_fields.items():
        if name in scatter_fields:
            inner = field.annotation if field.annotation is not None else Any
            fields[name] = (list[inner], ...)
        elif field.is_required():
            fields[name] = (field.annotation, ...)
        elif field.default_factory is not None:
            fields[name] = (field.annotation, Field(default_factory=field.default_factory))
        else:
            fields[name] = (field.annotation, field.default)
    return create_model(f"{original.__name__}ScatterInputs", **fields)


def _scatter_outputs_model(scope: Scope) -> type[BaseModel]:
    """Model for the gathered outputs of a scattered step.

    Every output field becomes a list of its original type, with one element
    per slice.
    """
    original = scope.outputs_model
    fields: dict[str, tuple[Any, Any]] = {}
    for name, field in original.model_fields.items():
        inner = field.annotation if field.annotation is not None else Any
        fields[name] = (list[inner], ...)
    return create_model(f"{original.__name__}ScatterOutputs", **fields)


def _scatter_kind(scope: Scope) -> str:
    """The `StepResult.kind` value for an empty/zero-length scatter step."""
    if isinstance(scope, Recipe):
        return "recipe"
    if isinstance(scope, Cab):
        return "cab"
    return "pyfunc"


def _aggregate_scatter_results(
    scope: Scope,
    scatter_fields: list[str],
    sub_kwargs: dict[str, Any],
    slices: list[StepResult],
    *,
    indices: list[int] | None = None,
) -> StepResult:
    """Gather per-slice results into a single StepResult.

    Outputs are gathered into lists (one element per slice). Inputs are the
    list-valued scatter fields plus the shared scalar fields. If any slice
    failed, outputs are empty lists and the returncode is the first failure
    by slice index. Provenance is gathered too, per output field -- see
    `output_keys` below.

    `indices` gives the true index of each of `slices` when some have no
    result, because they raised or never ran. The aggregate is then a failure
    too, with returncode 1 if every slice present succeeded.
    """
    scatter_set = set(scatter_fields)
    InputsModel = _scatter_inputs_model(scope, scatter_set)
    OutputsModel = _scatter_outputs_model(scope)

    if indices is not None or any(s.returncode != 0 for s in slices):
        outputs_data = {name: [] for name in scope.outputs_model.model_fields}
        returncode = next((s.returncode for s in slices if s.returncode != 0), 1)
    else:
        outputs_data = {name: [getattr(s.outputs, name) for s in slices] for name in scope.outputs_model.model_fields}
        returncode = 0

    inputs_data = {name: value for name, value in sub_kwargs.items() if name in scope.inputs_model.model_fields}
    if slices:
        # Record defaults from execution rather than evaluating factories for
        # a synthetic extra invocation during result aggregation.
        for name in scope.inputs_model.model_fields:
            if name not in inputs_data:
                inputs_data[name] = getattr(slices[0].inputs, name)

    outputs = OutputsModel(**outputs_data)
    inputs = InputsModel(**inputs_data)

    # Per-output provenance for whoever consumes the gathered result, built
    # the same way as the gathered outputs themselves: one field at a time,
    # across the slices.
    #
    # Doing it per field rather than leaving `cache_key` to answer for the
    # whole step is what keeps a scattered *Recipe* keyed at all. A leaf
    # slice resolves every field to its own `cache_key`, so for a scattered
    # leaf this reproduces exactly what `cache_key` already said (same list,
    # same hash -- no existing key moves). A recipe slice does not have a
    # `cache_key`: it carries `output_keys`, one per declared output. So
    # `combine_keys([s.cache_key ...])` over recipe slices combines a list of
    # `None`s and yields `None`, and the gathered result hands its consumers
    # no provenance at all -- their `__upstream__` loses the field, and a
    # path input that is *also* mutated in place then drops out of the key
    # entirely (`compute_cache_key`). The consumer of a scattered recipe
    # therefore cache-hit forever, however the producer changed, and an
    # in-place mutation it was supposed to apply was silently never applied.
    # **Deliberately `producer_field=None`.** A `ProvenanceKey`'s field names
    # a state for Tier 1 (`state_name(key, field)`), and this key names no
    # state: it is a synthetic hash standing for N slices, handed *identically*
    # to every slice of a downstream scattered consumer (they share one
    # `sub_input_keys`). Stamping a field on it would make every slice compute
    # the same `state_name`, and `Journal.snapshot_dir` is a flat namespace
    # whose `_take` early-returns on an existing name -- so one slice's tree
    # would be snapshotted under a name every *other* slice's chain then
    # records as consumed, and `_restore` checks only that the name exists,
    # never that it belongs to this chain. Two targets, one state: the second
    # gets the first's data put back over it.
    #
    # With no field, `_required_state`'s `producer_field is not None` guard
    # falls through to the chain's own `consumed`/`head`, which is per path and
    # therefore per target. `eligible_fields`/`_single_key` still see a key, so
    # nothing is spuriously excluded, and the key still hashes into
    # `__upstream__` as its string -- the cache fix is untouched.
    #
    # This closes the same hole for a scattered *leaf*, which had it already:
    # `_resolve_input_keys` wrapped its plain `cache_key` with the consuming
    # field's name.
    output_keys: dict[str, Any] = {}
    for field in scope.outputs_model.model_fields:
        combined = combine_keys([s.provenance_key(field) for s in slices])
        if combined is not None:
            output_keys[field] = ProvenanceKey(combined, None)

    stdout = "\n".join(s.stdout for s in slices if s.stdout)
    stderr = "\n".join(s.stderr for s in slices if s.stderr)
    return StepResult(
        name=scope.name,
        returncode=returncode,
        outputs=outputs,
        inputs=inputs,
        stdout=stdout,
        stderr=stderr,
        kind=slices[0].kind if slices else _scatter_kind(scope),
        backend=slices[0].backend if slices else None,
        image=scope.image,
        image_digest=slices[0].image_digest if slices else None,
        containerized=any(s.containerized for s in slices),
        venv=slices[0].venv if slices else None,
        venv_digest=slices[0].venv_digest if slices else None,
        sandboxed=any(s.sandboxed for s in slices),
        resources=scope.resources,
        # Every slice is keyed independently, but downstream wires the
        # *gathered* result -- so its provenance is all the slices' keys
        # together, and a change in any one of them invalidates dependents.
        cache_key=combine_keys([s.cache_key for s in slices]),
        # `or None` so an aggregate with nothing to say falls back to
        # `cache_key` exactly as it did before there was a per-field answer
        # -- `provenance_key` stops consulting `cache_key` the moment
        # `output_keys` is set, empty or not.
        output_keys=output_keys or None,
        sub_results={f"[{index}]": result for index, result in zip(range(len(slices)) if indices is None else indices, slices)},
    )


def _run_recipe(
    recipe: Recipe,
    prepared: dict[str, Any],
    backend_name: str,
    config: AppConfig | None,
    cache_enabled: bool = False,
    cache_dir: str = "",
    cache_path: str = "",
    stream: bool = True,
    pin: bool = False,
    sandbox: bool = False,
    input_keys: dict[str, Any] | None = None,
    budget: Budget | None = None,
    run_id: str = "",
    leaf_inputs: dict[int | tuple[int, ...], tuple[BaseModel, bool]] | None = None,
    planned_leaf_inputs: dict[int | tuple[int, ...], _ProductReservations] | None = None,
    scatter_accesses: dict[tuple[int, int], frozenset[tuple[Path, bool]]] | None = None,
    validated_inputs: BaseModel | None = None,
    dataset_lifecycle: Any | None = None,
    publication_gate: Callable[[Callable[[], None]], None] | None = None,
    cache_forced_off: bool = False,
) -> StepResult:
    """Topological wavefront scheduler over the recipe's declared DAG.

    Steps run on a `ThreadPoolExecutor` (threads park on the blocking
    `Backend.run`); a step becomes ready only once every step it wires an
    output from has completed. A step declared with `scatter` expands into
    N parallel slices at runtime; the step only completes when every slice
    has finished, and its outputs are gathered into lists (one element per
    slice).

    The ready set is drained lowest-declaration-index first, so
    `max_workers=1` reproduces exact sequential declaration order. On the
    first failure (non-zero returncode) or worker exception, no further
    steps are submitted, but already-running steps drain (a launched job
    can't be honestly cancelled). All aggregation -- stdout, stderr,
    outputs, the winning returncode -- is done in declaration order regardless
    of completion order, so results are deterministic.

    This is also where cache provenance is threaded (see `shinobi.cache`):
    the recipe knows which step produced each of its sub-steps' wired
    inputs, so it resolves that into per-field upstream cache keys
    (`_resolve_input_keys`) and hands them to each sub-step's `_dispatch`.
    `input_keys` is the same thing arriving from *outside*, for a recipe
    nested in another recipe.

    Admission has a second gate besides `max_workers`: if any step declares
    a resource footprint (`Scope.resources`), work is also admitted against
    a `Budget` (see `shinobi.resources`). The budget is created once at the
    outermost recipe that needs one and shared by every nested recipe's
    scheduler -- a per-invocation budget would be useless for the pipelines
    that motivated this, which nest each parallel branch as its own Recipe.
    A recipe where nothing declares anything never builds one and schedules
    exactly as it always did.
    """
    # As `_run_cab` does for a cab: a function-bound recipe's `ctx.run()`
    # arrives here without `_dispatch`'s check, and none of its steps may
    # start if one of them can never run.
    require_executable_steps(recipe)
    config = config or AppConfig.load()  # resolve once; workers never call load()
    # Access planning is a pre-dispatch operation over the same declared
    # graph. Strict MSv2 execution is still refused by `_dispatch`; this
    # shared path is ready for that lifecycle boundary without teaching the
    # scheduler a second conflict model.
    from shinobi.dataset_access import plan_recipe_accesses

    graph = (
        plan_recipe_accesses(recipe, prepared, workspace=Path.cwd(), validated_steps=leaf_inputs, validated_inputs=validated_inputs).graph
        if leaf_inputs is not None
        else build_graph(recipe)
    )
    max_workers = recipe.max_workers or config.execution.max_workers

    # Built lazily, and only by the outermost recipe that needs one: nothing
    # is detected, logged or locked for a recipe that declares no footprints.
    if budget is None and _any_resources(recipe):
        totals, source = config.execution.resources.resolve()
        budget = Budget(totals)
        logger.info("recipe %s: admitting steps against a budget of %s (%s)", recipe.name, totals.describe(), source)

    terminations = run_start()
    results: dict[str, StepResult] = {}
    indeg = [len(graph.deps[i]) for i in range(len(graph.names))]
    ready: list[int] = [i for i, d in enumerate(indeg) if d == 0]
    heapq.heapify(ready)
    failures: list[tuple[int, StepResult]] = []
    errors: list[tuple[int, int | None, Scope, BaseException]] = []
    stop = False

    # State for in-flight scattered steps: the original list-valued sub_kwargs
    # (needed to build the aggregated inputs model) and per-slice results.
    scatter_sub_kwargs: dict[int, dict[str, Any]] = {}
    slice_results: dict[int, list[StepResult | None]] = {}

    # Admission units awaiting a worker slot and (if declared) budget. A unit
    # is one step, or one slice of a scattered step -- slices are admitted
    # individually rather than all submitted at once, so a wide scatter can no
    # longer put more work in flight than the scheduler accounted for.
    #
    # Declaration order across *steps* is carried by this heap itself: the
    # head is always the lowest-index unit, whichever steps happen to be
    # queued. That matters because backfill (`_backfill_behind`) expands a
    # second step's units while the head is parked, so the ordinary refill
    # discipline below -- only expand the next step once this queue has
    # drained -- is an expansion *policy*, not the thing keeping order true.
    # Being a heap rather than a plain queue is what makes that safe.
    # `None` (not a slice) is stored as -1, so heap comparison never has to
    # order None against an int.
    pending: list[tuple[int, int]] = []
    unit_payload: dict[tuple[int, int | None], tuple[dict[str, Any], dict[str, Any], BaseModel | None]] = {}
    futures: dict[Future, tuple[int, int | None]] = {}
    # What each in-flight future reserved, and whether that reservation came
    # from `Budget.try_backfill`, so it can be released on every exit path --
    # including ones that never reach the reap loop. The flag has to travel
    # with the reservation: the budget's cumulative backfill total is only
    # honest if every grant is matched by a release that says so.
    held: dict[Future, tuple[Resources, bool]] = {}

    def _return_reservations() -> None:
        """Give back every reservation this recipe still holds.

        Not just belt-and-braces over the per-future release: `_expand` runs
        on *this* thread and can raise (unresolvable wiring, a mismatched
        scatter), unwinding straight past the reap loop. The pool's own
        `__exit__` then joins the in-flight work, but nobody reaps it -- so
        without this its reservations would be leaked permanently, and
        because the budget is shared that would throttle every sibling
        recipe for the rest of the run. Also drops this scheduler's place in
        the budget queue: a ticket left behind by a scheduler that has
        stopped waiting would block every later arrival forever.
        """
        if budget is None:
            return
        for demand, backfilled in held.values():
            budget.release(demand, backfilled=backfilled)
        held.clear()
        budget.abandon()

    # `ExitStack`, not a plain `with`: callbacks run in reverse order of
    # registration, so `_return_reservations` (registered first) runs *after*
    # the pool's `__exit__` has joined every in-flight future -- reservations
    # come back once the work they were taken for has genuinely stopped.
    with ExitStack() as stack:
        stack.callback(_return_reservations)
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=max_workers))
        stack.push(stop_on_interrupt(f"recipe '{recipe.name}' interrupted"))

        def _release_dependents(i: int) -> None:
            for dependent in graph.dependents[i]:
                indeg[dependent] -= 1
                if indeg[dependent] == 0:
                    heapq.heappush(ready, dependent)

        def _step_completed(i: int, res: StepResult) -> None:
            nonlocal stop
            results[recipe.steps[i].name] = res
            if res.returncode != 0:
                failures.append((i, res))
                stop = True
                return
            _release_dependents(i)

        def _expand(i: int) -> None:
            """Resolve step `i`'s inputs and queue its admission unit(s).

            A step that does no work -- a converged loop iteration, a
            zero-length scatter -- completes right here and queues nothing,
            so it never occupies a worker or any budget.
            """
            ref = recipe.steps[i]
            sub_kwargs = _resolve_wiring(ref, prepared, results)
            # Reuse the leaf's default/default-factory evaluation that
            # ownership discovery already performed, so a non-deterministic
            # factory cannot claim one path and execute with another. Fields
            # that wiring just resolved are never touched, so upstream
            # outputs always win over a claim-time default.
            validated_leaf = None
            reusable_leaf = False
            if leaf_inputs is not None and ref.scatter is None:
                snapshot = leaf_inputs.get(id(ref))
                if snapshot is not None:
                    validated_leaf, reusable_leaf = snapshot
                    for name in type(validated_leaf).model_fields:
                        if name not in sub_kwargs:
                            sub_kwargs[name] = getattr(validated_leaf, name)
            sub_input_keys = resolve_input_keys(ref, input_keys or {}, results)
            # An unrolled loop iteration whose predecessor already converged
            # does no work: it hands the same body step's previous outputs
            # on, completing immediately without occupying a worker. The
            # sentinel producer is guaranteed complete -- add_loop gives
            # every iteration a dependency edge to it.
            if should_skip(ref, results):
                prev = results[ref.loop.prev_step]
                logger.info("step %s%s: skipped (loop '%s' converged)", f"{cache_path}." if cache_path else "", ref.name, ref.loop.loop)
                effective = validated_leaf if reusable_leaf else ref.step.inputs_model(**_prepare_inputs(ref.step, sub_kwargs))
                _step_completed(i, passthrough_result(ref, prev, effective))
                return
            if ref.scatter is not None:
                slices = _build_scatter_slices(ref, sub_kwargs)
                from shinobi.dataset_access import scope_has_dataset_contract

                strict_scatter = dataset_lifecycle is not None and scope_has_dataset_contract(ref.step)
                frozen_slices = {key[1]: value for key, value in (scatter_accesses or {}).items() if key[0] == id(ref)} if strict_scatter else {}
                if strict_scatter and set(frozen_slices) != set(range(len(slices))):
                    raise DatasetLifecycleUnavailableError(f"step {ref.name!r} changed its frozen scatter cardinality before dispatch")
                # Build a local batch: no unit is admitted until every slice
                # validates and retains its own canonical claim-time accesses.
                payloads = []
                for slice_idx, slice_kwargs in enumerate(slices):
                    prior = (leaf_inputs or {}).get((id(ref), slice_idx))
                    if prior is not None:
                        for name in type(prior[0]).model_fields:
                            slice_kwargs.setdefault(name, getattr(prior[0], name))
                    model = prior[0] if prior is not None and prior[1] else None
                    if strict_scatter:
                        from shinobi.ownership import _model_values
                        from shinobi.steps.schema import path_accesses

                        if prior is None:
                            raise DatasetLifecycleUnavailableError(f"step {ref.name!r} has no frozen model for scatter slice {slice_idx}")
                        model = model if model is not None else _validate_inputs(ref.step, slice_kwargs)
                        actual = frozenset(path_accesses(ref.step, _model_values(model), workspace=Path.cwd()))
                        if actual != frozen_slices[slice_idx]:
                            raise DatasetLifecycleUnavailableError(f"step {ref.name!r} slice {slice_idx} changed its frozen scatter filesystem accesses before dispatch")
                    payloads.append((slice_kwargs, sub_input_keys, model))
                if not slices:
                    # Zero-length scatter: produce an empty aggregated result
                    # and immediately release dependents.
                    _step_completed(
                        i,
                        _aggregate_scatter_results(ref.step, ref.scatter.fields, sub_kwargs, []),
                    )
                    return
                scatter_sub_kwargs[i] = sub_kwargs
                slice_results[i] = [None] * len(slices)
                for slice_idx, payload in enumerate(payloads):
                    unit_payload[(i, slice_idx)] = payload
                    heapq.heappush(pending, (i, slice_idx))
                return
            unit_payload[(i, None)] = (sub_kwargs, sub_input_keys, validated_leaf if reusable_leaf else None)
            heapq.heappush(pending, (i, _NOT_A_SLICE))

        def _expand_safely(i: int) -> None:
            nonlocal stop
            try:
                _expand(i)
            except Exception as exc:  # noqa: BLE001 -- contextual rethrow after draining
                errors.append((i, None, recipe.steps[i].step, exc))
                stop = True

        def _demand_of(i: int) -> Resources:
            return _admission_demand(recipe.steps[i].step)

        def _submit_unit(i: int, slice_idx: int | None, demand: Resources, backfilled: bool = False) -> None:
            """Submit one admission unit that has already been granted."""
            ref = recipe.steps[i]
            unit_kwargs, sub_input_keys, validated_inputs = unit_payload.pop((i, slice_idx))
            child_leaf_inputs = leaf_inputs
            child_planned_inputs = planned_leaf_inputs
            if slice_idx is not None and isinstance(ref.step, Recipe):
                child_leaf_inputs = _slice_descendants(leaf_inputs, id(ref), slice_idx)
                child_planned_inputs = _slice_descendants(planned_leaf_inputs, id(ref), slice_idx)
            fut = pool.submit(
                run_for,
                terminations,
                _dispatch,
                ref.step,
                ref.func,
                _recipe_backend=backend_name,
                # Passed as the child's own call argument, so it outranks
                # the child's `Scope.cache` and keeps propagating down.
                cache=False if cache_forced_off else None,
                _recipe_cache=cache_enabled,
                _recipe_cache_dir=cache_dir,
                _recipe_stream=stream,
                _recipe_pin=pin,
                _recipe_sandbox=sandbox,
                _cache_path=f"{cache_path}.{ref.name}" if slice_idx is None else f"{cache_path}.{ref.name}[{slice_idx}]",
                _config=config,
                _budget=budget,
                _input_keys=sub_input_keys,
                # Tier 1 uses the declared wiring to recognize producers
                # whose keys are absent from `_input_keys`.
                _wired_fields=set(ref.wiring),
                # Top-level recipe inputs carry no producer key. Tier 1 names
                # these boundary paths from the journal. Nested recipe inputs
                # retain their inbound producer provenance.
                _boundary_fields=frozenset(field for field, source in ref.wiring.items() if isinstance(source, InputRef)) if input_keys is None else frozenset(),
                _boundary_elements=frozenset(
                    (field, index) for field, source in ref.wiring.items() if isinstance(source, list) for index, one in enumerate(source) if isinstance(one, InputRef)
                )
                if input_keys is None
                else frozenset(),
                _assembled_boundary_fields=singleton_boundary_fields(ref) if input_keys is None else frozenset(),
                _run_id=run_id,
                _slice_index=slice_idx,
                _leaf_inputs=child_leaf_inputs,
                _validated_inputs=validated_inputs,
                _planned_inputs=planned_leaf_inputs.get((id(ref), slice_idx) if slice_idx is not None else id(ref)) if planned_leaf_inputs is not None else None,
                _planned_leaf_inputs=child_planned_inputs,
                _dataset_lifecycle=dataset_lifecycle,
                _publication_gate=publication_gate,
                **unit_kwargs,
            )
            futures[fut] = (i, slice_idx)
            held[fut] = (demand, backfilled)

        def _backfill_behind(head_index: int, head_demand: Resources) -> bool:
            """Admit one unit past a head the budget just refused, or expand
            a `ready` step so the next pass can.

            Blocking on the head is what stops a large step being starved,
            but it also idles a machine that has room for work the head will
            not use. `Budget.try_backfill` admits only units the head can
            still start alongside once the work reserved *now* drains, so
            the head waits for exactly what it was already waiting for.

            Returns:
                Whether anything was done -- if so the caller should retry
                admission rather than park.
            """
            # `sorted`, not `enumerate`: a heap orders only its root, so
            # walking the backing list would pick an arbitrary fitting unit
            # rather than the lowest-index one. Backfill relaxes *whether*
            # queued work waits for the head, never the order it is chosen
            # in -- everything else here drains by declaration index and this
            # must too, or which step overtakes a parked head depends on heap
            # layout. `pending` is small (one step's units, plus whatever
            # earlier backfills expanded), so sorting it is cheap.
            for entry in sorted(pending)[1:]:
                i, slot = entry
                if budget.try_backfill(_demand_of(i), head_demand, recipe.steps[i].name):
                    pending.remove(entry)  # entries are unique (step, slice) pairs
                    heapq.heapify(pending)
                    _submit_unit(i, None if slot == _NOT_A_SLICE else slot, _demand_of(i), backfilled=True)
                    return True

            # Nothing queued fits; look a little further into `ready`. Only
            # the chosen step is expanded, so wiring is not resolved for
            # steps that may never run. `ready` is a heap: pop candidates and
            # push back the ones not taken, because slicing it would not give
            # the lowest indices and mutating it in place would corrupt every
            # later push/pop -- which is what the ordering guarantee rests on.
            examined: list[int] = []
            chosen: int | None = None
            while ready and len(examined) < _BACKFILL_LOOKAHEAD:
                candidate = heapq.heappop(ready)
                # A lower-index step is not a backfill at all: declaration
                # order says it outranks the current head, so expand it
                # unconditionally and let it become the next head. Filtering
                # it through the backfill rule would strand it here behind a
                # step it should precede. (`build_graph` puts no index
                # ordering on `after`/`OutputRef`, so this really happens.)
                if candidate < head_index or budget.can_backfill(_demand_of(candidate), head_demand):
                    chosen = candidate
                    break
                examined.append(candidate)
            for candidate in examined:
                heapq.heappush(ready, candidate)
            if chosen is None:
                return False
            _expand_safely(chosen)
            return True

        def submit_ready() -> tuple[bool, int]:
            """Admit as much queued work as capacity and budget allow.

            Units are drained lowest-declaration-index first, and admission
            *blocks* on the head unit rather than skipping past it: a step
            that does not fit holds the queue, so a large step can never be
            starved by a stream of smaller ones behind it. `_backfill_behind`
            then recovers the capacity that blocking would otherwise idle,
            without moving the head's start time.

            Returns:
                `(parked, generation)`. `parked` is True only when the head
                unit was refused by the *budget* (not by worker capacity),
                in which case the caller may wait on `generation` -- passing
                that value back to `Budget.wait_for_change` is what makes
                refuse-then-wait race-free.
            """
            while not stop:
                # Refill from `ready`. A `while`, not a single shot: a step
                # that does no work completes inside `_expand` and pushes its
                # dependents onto `ready`, which one refill pass would leave
                # stranded -- and an empty `pending` with a non-empty `ready`
                # is exactly the state that would idle forever below.
                while not pending and ready and not stop:
                    _expand_safely(heapq.heappop(ready))
                if stop or not pending or len(futures) >= max_workers:
                    return False, 0
                i, slot = pending[0]
                slice_idx = None if slot == _NOT_A_SLICE else slot
                demand = _demand_of(i)
                if budget is None:
                    granted, generation = True, 0
                else:
                    granted, generation = budget.try_acquire(demand, recipe.steps[i].name)
                if not granted:
                    # Backfill only where concurrency is already allowed. At
                    # `max_workers=1` a sibling recipe holding the shared
                    # budget can leave this scheduler with nothing in flight
                    # and a refused head -- and admitting a later unit there
                    # would break the documented guarantee that
                    # `max_workers=1` reproduces exact declaration order.
                    if max_workers > 1 and _backfill_behind(i, demand):
                        continue
                    return True, generation
                heapq.heappop(pending)
                _submit_unit(i, slice_idx, demand)
            return False, 0

        parked, generation = submit_ready()
        # `ready`/`pending` are deliberately gated on `not stop`: once a
        # failure or worker exception has stopped submission, un-submitted
        # work is abandoned and only the in-flight steps are drained. Without
        # that gate the queue would never empty and this would hang.
        while futures or (not stop and (pending or ready)):
            if futures:
                done: set[Future] = set()
                while not done:
                    done, _ = wait(futures, timeout=INTERRUPT_POLL_SECONDS, return_when=FIRST_COMPLETED)
                for fut in done:
                    i, slice_idx = futures.pop(fut)
                    demand, was_backfill = held.pop(fut, (_NO_RESOURCES, False))
                    try:
                        # Asked for rather than caught: an interrupt landing here
                        # is this thread's own, and must unwind rather than
                        # pass for the step's failure.
                        exc = fut.exception()
                        if exc is not None:
                            errors.append((i, slice_idx, recipe.steps[i].step, exc))
                            stop = True
                            continue
                        res = fut.result()
                        if slice_idx is None:
                            _step_completed(i, res)
                        else:
                            slice_results[i][slice_idx] = res
                            completed = slice_results[i]
                            if all(r is not None for r in completed):
                                ref = recipe.steps[i]
                                aggregated = _aggregate_scatter_results(
                                    ref.step,
                                    ref.scatter.fields,
                                    scatter_sub_kwargs[i],
                                    [r for r in completed if r is not None],
                                )
                                _step_completed(i, aggregated)
                                del slice_results[i]
                                del scatter_sub_kwargs[i]
                    finally:
                        # Every reap path returns the reservation, including
                        # the worker-exception one that `continue`s out.
                        if budget is not None:
                            budget.release(demand, backfilled=was_backfill)
            elif parked:
                # Nothing of ours is running and the head unit doesn't fit:
                # only another recipe sharing this budget can unblock us. Or
                # nothing can: an interrupted outer recipe gives back what its
                # finished steps held only after joining this one, so look
                # whether the run was stopped rather than wait for that.
                refuse_if_stopped()
                budget.wait_for_change(generation, INTERRUPT_POLL_SECONDS)
            parked, generation = submit_ready()

    def _attach_completed(error: Exception, failed: tuple[int, int | None, Scope | None, BaseException | None] | None) -> None:
        slices = {index: (scatter_sub_kwargs[index], children) for index, children in slice_results.items()}
        _attach_partial_result(error, recipe, prepared, results, slices, errors, terminations=terminations, failed=failed)

    # A worker exception (e.g. a bad override's ValidationError) propagates
    # out of the recipe, first-by-declaration if several occurred. Add the
    # recipe step context to the message so the caller can tell *which* step
    # failed, without losing the original exception type for Shinobi errors.
    if errors:
        first = min(errors, key=lambda e: (e[0], -1 if e[1] is None else e[1]))
        i, exc = first[0], first[3]
        ref_name = recipe.steps[i].name
        msg = f"step '{ref_name}' in recipe '{recipe.name}' failed: {exc}"
        error = type(exc)(msg) if isinstance(exc, (ShinobiError, ScatterError)) else StepError(msg)
        _attach_completed(error, first)
        raise error from exc

    # If any step failed, surface its error before we try to collect declared
    # outputs -- a failed step's outputs model may be hollow and missing the
    # field, which would mask the real failure behind an AttributeError.
    if failures:
        i, failed = min(failures, key=lambda f: f[0])
        ref_name = recipe.steps[i].name
        error = CabRunError(f"step '{ref_name}' in recipe '{recipe.name}' failed (returncode {explain_returncode(failed.returncode)})")
        # A scattered step's result is complete: its slices are in order.
        slice_idx = next((n for n, sub in enumerate(failed.sub_results.values()) if sub.returncode != 0), None) if recipe.steps[i].scatter else None
        _attach_completed(error, (i, slice_idx, None, None))
        raise error

    ordered = [ref.name for ref in recipe.steps if ref.name in results]
    from shinobi.products import resolve_reference

    try:
        outputs = recipe.outputs_model(
            **{
                field: resolve_reference(getattr(results[out_ref.step].outputs, out_ref.field), out_ref.selection)
                for field, out_ref in recipe.output_wiring.items()
                if out_ref.step in results
            }
        )
    except Exception as error:
        # Every step succeeded, so no step is to blame.
        _attach_completed(error, None)
        raise
    # Per-output provenance for whoever consumes this recipe's outputs: each
    # declared output is keyed by the sub-step that actually produced it, not
    # by the recipe as a whole -- see StepResult.provenance_key. `out_ref.field`
    # names the producing sub-step's own output field, so it is the right
    # `ProvenanceKey` field here; a sub-step that is itself a recipe already
    # carries one naming its leaf, and `as_provenance_key` leaves that alone
    # rather than renaming the state to this recipe's export name.
    from shinobi.cache import recipe_output_keys

    output_keys = recipe_output_keys(recipe, results)
    return StepResult(
        name=recipe.name,
        returncode=0,
        outputs=outputs,
        inputs=recipe.inputs_model(**prepared),
        stdout="\n".join(s for name in ordered if (s := results[name].stdout)),
        stderr="\n".join(s for name in ordered if (s := results[name].stderr)),
        kind="recipe",
        sub_results={name: results[name] for name in ordered},
        output_keys=output_keys,
    )
