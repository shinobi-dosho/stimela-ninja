"""The shared dependency graph of a Recipe's declared steps.

A `Recipe` is a declared DAG: its `steps` list plus the
`OutputRef` wiring between them *is* the graph. `build_graph` reads that
graph once -- validating every wiring reference and rejecting cycles -- and
returns a `RecipeGraph` that BOTH consumers depend on:

- the executor (`shinobi.steps.dispatch._run_recipe`) schedules a
  topological wavefront over these *true* dependency edges;
- the `--dryrun` renderer (`shinobi.dag.graph_nodes`) draws the same
  edges as a tree.

Because both go through `build_graph`, they can never disagree on what
depends on what, or on whether the graph is even valid. Validation runs at
run time and at dryrun time -- not at build time, since a `Recipe` is
deliberately mutable through its builder methods and a forward `OutputRef`
is legitimate mid-construction.

Validation covers the whole declared tree: a nested `Recipe` step is one
node in its parent's graph, but `build_graph` also validates that recipe's
own graph (and so on down). Otherwise a mis-wired sub-recipe would pass the
parent's `--dryrun` and fail only once the executor reached it.
"""

from __future__ import annotations

import graphlib
import heapq
import re
from dataclasses import dataclass

from shinobi.policies import is_executable_flavour
from shinobi.datasets import dataset_declarations, refuse_msv4_execution
from shinobi.steps.schema import Cab, InputRef, Mutability, OutputRef, Recipe, path_fields
from shinobi.wranglers import parse_output_action


class RecipeGraphError(ValueError):
    """A recipe's declared graph is invalid: a wiring reference points at a
    field/step that doesn't exist, a step name is duplicated, or the
    dependency edges form a cycle.
    """


class RecipeNotOffloadableError(ValueError):
    """A recipe is a valid graph but cannot be compiled to an external
    workflow engine and detached: it relies on shinobi's live, in-process
    execution semantics. See `check_offloadable` for the exact rules and
    :doc:`offloading guide </offloading>` for why. Such a recipe should run
    locally (the default `ctx.run()` path) instead -- it is never silently
    degraded.
    """


@dataclass(frozen=True)
class RecipeGraph:
    """The validated dependency graph. Node ids are indices into the
    recipe's `steps` list (so id == declaration order).

    `deps[i]` are the ids step `i` *truly* depends on (via `OutputRef`
    wiring) -- no artificial sequential chaining; independent steps have
    empty `deps`. `dependents` is the reverse edge set, precomputed for the
    scheduler's in-degree bookkeeping.
    """

    names: list[str]
    deps: list[set[int]]
    dependents: list[set[int]]

    def topological_indices(self) -> list[int]:
        """A stable topological order, preferring declaration order.

        ``build_graph`` has already established acyclicity.  The heap makes a
        newly-ready lower declaration index outrank an unrelated later node,
        matching the local scheduler's ``max_workers=1`` order rather than
        batching whole topological generations.
        """

        indegree = [len(deps) for deps in self.deps]
        ready = [index for index, count in enumerate(indegree) if count == 0]
        heapq.heapify(ready)
        ordered: list[int] = []
        while ready:
            index = heapq.heappop(ready)
            ordered.append(index)
            for dependent in self.dependents[index]:
                indegree[dependent] -= 1
                if indegree[dependent] == 0:
                    heapq.heappush(ready, dependent)
        return ordered


def build_graph(recipe: "Recipe") -> RecipeGraph:
    """Validate a Recipe's wiring and build its dependency graph.

    Raises `RecipeGraphError` on: a duplicate step name; an `InputRef` to a
    field not on the recipe's `inputs_model`; an `OutputRef` (in a step's
    wiring or in `output_wiring`) to an unknown step or to a field that is not
    an output of that step; a wiring field that is not an input of the
    consuming step; a recipe output field that is not in the recipe's outputs
    model; a dependency cycle; non-Cab derived reads anywhere in the
    declared recipe tree; or two steps anywhere in the tree that dispatch
    would key by the same dotted step path (see
    `_refuse_step_path_collisions`).

    Every nested `Recipe` step is validated the same way, recursively, and a
    recipe that contains itself is refused. The returned graph still describes
    only `recipe`'s own steps: a nested recipe is one node here, and its
    executor builds that recipe's graph when the node is scheduled.
    """
    # First, because every other tree walk (derived reads, the nested
    # validation below) would recurse forever on such a recipe.
    _refuse_self_nesting(recipe, ())
    return _build_graph(recipe)


def _refuse_self_nesting(recipe: "Recipe", enclosing: tuple[int, ...]) -> None:
    """Raise if `recipe` appears among its own nested steps, at any depth."""
    nesting = (*enclosing, id(recipe))
    for ref in recipe.steps:
        if isinstance(ref.step, Recipe):
            if id(ref.step) in nesting:
                raise RecipeGraphError(f"step '{ref.name}' of recipe '{recipe.name}' nests recipe '{ref.step.name}' inside itself")
            _refuse_self_nesting(ref.step, nesting)


def _build_graph(recipe: "Recipe") -> RecipeGraph:
    from shinobi.derived import validate_derived_read_scope

    try:
        validate_derived_read_scope(recipe)
    except ValueError as exc:
        raise RecipeGraphError(str(exc)) from exc
    names = [ref.name for ref in recipe.steps]
    index: dict[str, int] = {}
    for i, name in enumerate(names):
        if name in index:
            raise RecipeGraphError(f"recipe '{recipe.name}' has more than one step named '{name}'")
        index[name] = i

    input_fields = set(recipe.inputs_model.model_fields)
    output_fields = set(recipe.outputs_model.model_fields)
    deps: list[set[int]] = [set() for _ in names]
    dependents: list[set[int]] = [set() for _ in names]

    def _is_input_field(scope, field: str) -> bool:
        if field in scope.inputs_model.model_fields:
            return True
        return isinstance(scope, Cab) and scope.match_pattern(field) is not None

    def _is_output_field(scope, field: str) -> bool:
        if field in scope.outputs_model.model_fields:
            return True
        return isinstance(scope, Cab) and scope.match_output_pattern(field) is not None

    for i, ref in enumerate(recipe.steps):
        step_scope = ref.step
        # Ordering-only edges (StepRef.after): no data flows, but they are
        # real dependency edges -- folded in here so the scheduler, the cycle
        # check and the offload compiler all see them without a second notion
        # of "depends on". `Recipe.add_loop` is the motivating producer.
        for after_name in ref.after:
            if after_name not in index:
                raise RecipeGraphError(f"step '{ref.name}' declares after='{after_name}', which does not exist in recipe '{recipe.name}'")
            if after_name == ref.name:
                raise RecipeGraphError(f"step '{ref.name}' declares after='{after_name}', which is itself")
            deps[i].add(index[after_name])
            dependents[index[after_name]].add(i)
        # A footprint is reserved for the leaf that does the work, never for
        # a Recipe: a recipe is not a unit of execution, and reserving for
        # both it and its sub-steps would double-count the same work -- and,
        # worse, deadlock, since the parent's reservation is held while the
        # nested scheduler waits for budget only the parent can release.
        # Rejected here rather than warned about at run time so `--dryrun`
        # surfaces it too (both read this one builder).
        if isinstance(step_scope, Recipe) and step_scope.resources is not None:
            raise RecipeGraphError(
                f"step '{ref.name}' is a nested Recipe declaring resources -- declare them on the leaf steps that do the work, not on the recipe containing them"
            )
        if ref.scatter is not None:
            for field in ref.scatter.fields:
                if not _is_input_field(step_scope, field):
                    raise RecipeGraphError(f"step '{ref.name}' declares scatter over '{field}', which is not a field of {step_scope.inputs_model.__name__}")
        for field in ref.params:
            if not _is_input_field(step_scope, field):
                raise RecipeGraphError(f"step '{ref.name}' sets constant param '{field}', which is not a field of {step_scope.inputs_model.__name__}")
        for field, source in ref.wiring.items():
            if not _is_input_field(step_scope, field):
                raise RecipeGraphError(f"step '{ref.name}' wires input '{field}', which is not a field of {step_scope.inputs_model.__name__}")
            sources = source if isinstance(source, list) else [source]
            for one_source in sources:
                if isinstance(one_source, InputRef):
                    if one_source.field not in input_fields:
                        raise RecipeGraphError(
                            f"step '{ref.name}' wires input '{field}' from recipe input '{one_source.field}', which is not a field of {recipe.inputs_model.__name__}"
                        )
                elif isinstance(one_source, OutputRef):
                    if one_source.step not in index:
                        raise RecipeGraphError(
                            f"step '{ref.name}' wires input '{field}' from the output of step '{one_source.step}', which does not exist in recipe '{recipe.name}'"
                        )
                    producer_scope = recipe.steps[index[one_source.step]].step
                    if not _is_output_field(producer_scope, one_source.field):
                        raise RecipeGraphError(
                            f"step '{ref.name}' wires input '{field}' from output "
                            f"'{one_source.field}' of step '{one_source.step}', which is not "
                            f"a field of {producer_scope.outputs_model.__name__}"
                        )
                    from shinobi.products import family_annotation

                    if one_source.selection is not None and family_annotation(producer_scope.outputs_model.model_fields[one_source.field].annotation) is None:
                        raise RecipeGraphError("coordinate selection requires a family output")
                    dep = index[one_source.step]
                    deps[i].add(dep)
                    dependents[dep].add(i)

    for field, source in recipe.output_wiring.items():
        if field not in output_fields:
            raise RecipeGraphError(f"recipe '{recipe.name}' output '{field}' is not a field of {recipe.outputs_model.__name__}")
        if source.step not in index:
            raise RecipeGraphError(f"recipe '{recipe.name}' output '{field}' is wired from step '{source.step}', which does not exist")
        producer_scope = recipe.steps[index[source.step]].step
        if not _is_output_field(producer_scope, source.field):
            raise RecipeGraphError(
                f"recipe '{recipe.name}' output '{field}' is wired from output "
                f"'{source.field}' of step '{source.step}', which is not a field of "
                f"{producer_scope.outputs_model.__name__}"
            )

        from shinobi.products import family_annotation

        if source.selection is not None and family_annotation(producer_scope.outputs_model.model_fields[source.field].annotation) is None:
            raise RecipeGraphError("coordinate selection requires a family output")

    _check_acyclic(recipe.name, names, deps)

    for ref in recipe.steps:
        if not isinstance(ref.step, Recipe):
            continue
        try:
            _build_graph(ref.step)
        except RecipeGraphError as exc:
            raise RecipeGraphError(f"step '{ref.name}' of recipe '{recipe.name}' is an invalid nested recipe: {exc}") from exc
    _refuse_step_path_collisions(recipe)

    return RecipeGraph(names=names, deps=deps, dependents=dependents)


# A scatter slice's step path suffix, as dispatch spells it (`name[3]`).
_SLICE = re.compile(r"\[\d+\]")


@dataclass(frozen=True)
class _StepPath:
    """One step's dotted path below a recipe, as dispatch keys it.

    `canonical` writes every slice index as `[#]`; `scattered` says whether
    the path contains a real scatter slice (any index) rather than only
    literal brackets someone put in a step name.
    """

    canonical: str
    literal: str
    scattered: bool
    names: tuple[str, ...]


def _step_paths(recipe: "Recipe") -> list[_StepPath]:
    """Every step path below `recipe`, nested recipes included, relative to it."""
    paths: list[_StepPath] = []
    for ref in recipe.steps:
        own = _StepPath(_SLICE.sub("[#]", ref.name), ref.name, False, (ref.name,))
        if ref.scatter is not None:
            own = _StepPath(f"{own.canonical}[#]", f"{ref.name}[<i>]", True, (f"{ref.name} (scattered)",))
        paths.append(own)
        if isinstance(ref.step, Recipe):
            for sub in _step_paths(ref.step):
                paths.append(_StepPath(f"{own.canonical}.{sub.canonical}", f"{own.literal}.{sub.literal}", own.scattered or sub.scattered, (*own.names, *sub.names)))
    return paths


def _refuse_step_path_collisions(recipe: "Recipe") -> None:
    """Refuse two steps that dispatch would key by the same dotted path.

    The step cache, mutation snapshots and run log identify a step by its
    path from the outermost recipe -- `sub.a` for step `a` of nested recipe
    `sub`, `x[3]` for slice 3 of a scattered `x` (see `_run_recipe`). Step
    names are free strings and `Recipe.add_loop` declares dotted ones, so a
    sibling literally named `sub.a` (or `x[3]`) would share that identity:
    each run would overwrite the other's cache entry, and a mutation chain
    could restore the other step's snapshot.

    Checked at every level, so a collision is reported by the innermost
    recipe holding both steps. A scattered path matches any index, so a
    literal `x[3]` beside a scattered `x` collides while `x[1]` beside
    `x[2]` does not.
    """
    seen: dict[str, list[_StepPath]] = {}
    for path in _step_paths(recipe):
        for other in seen.get(path.canonical, ()):
            if path.scattered or other.scattered or path.literal == other.literal:
                raise RecipeGraphError(
                    f"recipe '{recipe.name}': steps {' -> '.join(repr(n) for n in other.names)} and {' -> '.join(repr(n) for n in path.names)} "
                    f"would share the step path '{path.literal}', which the step cache, mutation snapshots and run log use as a step's identity -- rename one"
                )
        seen.setdefault(path.canonical, []).append(path)


def _check_acyclic(recipe_name: str, names: list[str], deps: list[set[int]]) -> None:
    """Reject a dependency cycle, naming the steps that form it.

    `graphlib.TopologicalSorter` (stdlib) rather than a hand-rolled Kahn's:
    it reports the **cycle itself**, where draining zero-in-degree nodes and
    listing whatever failed to drain reports the cycle *plus everything
    downstream of it* -- on a real recipe that buries the two steps actually
    pointing at each other under every step that waits on them.

    The graph is built in index order so `CycleError`'s node list, and hence
    the message, is deterministic.
    """
    try:
        graphlib.TopologicalSorter({i: deps[i] for i in range(len(names))}).prepare()
    except graphlib.CycleError as exc:
        # args[1] is the cycle as a node list with the first node repeated at
        # the end, which reads naturally as `a -> b -> a`.
        cycle = " -> ".join(names[i] for i in exc.args[1])
        raise RecipeGraphError(f"recipe '{recipe_name}' has a dependency cycle: {cycle}") from exc


def _wrangler_output_fields(cab: Cab) -> set[str]:
    """Output field names a cab fills by parsing stdout/stderr at run time
    (its `PARSE_OUTPUT` wranglers). An offloaded step's console output is
    never seen by shinobi, so a downstream consumer of such a field would
    get nothing -- hence these are not offloadable when consumed.
    """
    fields: set[str] = set()
    for actions in cab.wranglers.values():
        for action in actions:
            parsed = parse_output_action(action)
            if parsed is not None:
                fields.add(parsed[0])
    return fields


def check_offloadable(recipe: "Recipe", *, worker: bool = False, allow_dataset_planning: bool = False) -> RecipeGraph:
    """Raise `RecipeNotOffloadableError` (with *all* disqualifying reasons)
    unless `recipe` is a purely declarative DAG that can be compiled to an
    external engine and detached. A valid graph is a precondition, so this
    calls `build_graph` first (which may raise `RecipeGraphError`) and
    returns it, so a caller that needs the graph right after checking
    eligibility (e.g. `offload.slurm.compile_slurm`) doesn't have to call
    `build_graph` a second time.

    ``worker=True`` checks the experimental worker-bundle graph shape:
    explicitly identified pysteps and venvs are admitted, and structured
    outputs can cross nodes in result records. The bundle compiler must
    additionally validate the serializable schema, code and environment.
    It does not enable worker submission in the legacy Slurm compiler.

    ``allow_dataset_planning=True`` is reserved for a compiler that resolves
    and records dataset hazards but marks the resulting workflow as
    non-submittable. It never enables dataset execution.

    The default rules follow directly from "the cluster runs the graph, shinobi is
    not in the loop per step" (see :doc:`/offloading`):

    - **No orchestration function** on any step -- arbitrary Python run
      against live upstream outputs can't be statically compiled, and
      shipping it would be a code-execution hazard.
    - **Every step is a `Cab`** -- a bare `Scope`/nested `Recipe` step has
      no single argv to emit.
    - **A MUTABLE input must be a path** on a `Cab`. MUTABLE means
      pass-by-reference, which for a live Python object is a single-heap
      concept with no meaning across nodes -- but a `Cab`'s inputs are
      paths, and a shared filesystem *is* exactly that reference. The
      hazard in-place mutation actually poses is **ordering**, not
      representation: two steps rewriting the same MS get no graph edge
      unless one wires from the other's output, so a cluster would run them
      concurrently. That is resolved where the real path values are known,
      by `offload.slurm.MutationOrder`, which emits the missing edges --
      so this check no longer has to refuse the whole class. (A MUTABLE
      input that is *not* path-typed still has no cross-node meaning and is
      refused; so is any MUTABLE input on a non-`Cab` step.)
    - **Only `binary`-flavour cabs** -- a code-carrying flavour has no argv
      to compile, and `build_argv` would refuse it later anyway. Reported
      here so an unofloadable recipe says so up front rather than failing
      mid-compile.
    - **Every inter-step `OutputRef`** (one step's input wired from another
      step's output) carries a **path** output that is **not**
      wrangler-derived -- across nodes, data flows only as shared-filesystem
      paths, and a wrangler output is never populated when shinobi doesn't
      see the step's stdout. `output_wiring` (the recipe's own external
      outputs) is deliberately *not* checked: it is a reporting boundary,
      not inter-node data flow -- under detach the caller gets a handle, and
      a downstream `stimela-ninja status` reconstructs what it can (paths yes,
      dynamic values best-effort).
    """
    # Worker bundles transport structured results and explicitly identified
    # pysteps. The legacy argv compiler keeps its stricter default contract.
    from shinobi.steps.pyfunc import PystepCallable

    from shinobi.fits_access import scope_tree_has_fits_contract
    from shinobi.fits_products import fits_product_contract

    def has_fits_products(current):
        return bool(fits_product_contract(current)) or any(has_fits_products(ref.step) for ref in getattr(current, "steps", ()))

    refuse_msv4_execution(recipe, error=RecipeNotOffloadableError)
    if not worker and (scope_tree_has_fits_contract(recipe) or has_fits_products(recipe)):
        raise RecipeNotOffloadableError("strict FITS requires qualified worker lifecycle preparation; legacy compilation is unsupported")
    graph = build_graph(recipe)  # valid graph is a precondition
    reasons: list[str] = []
    by_name = {ref.name: ref for ref in recipe.steps}

    root_datasets = sorted(dataset_declarations(recipe.inputs_model) | dataset_declarations(recipe.outputs_model))
    if root_datasets and not allow_dataset_planning:
        reasons.append(f"recipe '{recipe.name}' declares strict dataset field(s) {root_datasets} -- dataset lifecycle enforcement is not available in offloaded engines yet")
    if recipe.dataset_accesses:
        reasons.append(f"recipe '{recipe.name}' declares dataset access contracts -- attach access to the atomic steps that touch the dataset")

    for ref in recipe.steps:
        scope = ref.step
        strict_datasets = sorted(dataset_declarations(scope.inputs_model) | dataset_declarations(scope.outputs_model))
        if strict_datasets and not allow_dataset_planning:
            reasons.append(f"step '{ref.name}' declares strict dataset field(s) {strict_datasets} -- dataset lifecycle enforcement is not available in offloaded engines yet")
        if scope.dataset_accesses and not allow_dataset_planning:
            reasons.append(f"step '{ref.name}' declares dataset access contracts -- dataset lifecycle enforcement is not available in offloaded engines yet")
        if ref.scatter is not None:
            reasons.append(f"step '{ref.name}' declares scatter over {ref.scatter.fields} -- scatter is not supported by offloaded engines in this version")
        pystep = worker and isinstance(ref.func, PystepCallable)
        if ref.func is not None and not pystep:
            reasons.append(f"step '{ref.name}' has an orchestration function -- run it locally")
        if not isinstance(scope, Cab) and not pystep:
            reasons.append(f"step '{ref.name}' is a {type(scope).__name__}, not a Cab -- only atomic Cab steps can be compiled to an external workflow")
            continue
        # A venv step compiles to a bare argv the offload engine would run
        # natively on the compute node, silently ignoring the venv -- refuse
        # rather than mis-run it (venv-in-sbatch is deliberately not built).
        if not worker and (scope.venv is not None or scope.backend == "venv"):
            reasons.append(f"step '{ref.name}' runs in a venv -- venv execution is not supported by offloaded engines in this version; run it locally")
        if isinstance(scope, Cab) and not is_executable_flavour(scope):
            reasons.append(
                f"step '{ref.name}' uses cab '{scope.name}' with flavour '{scope.flavour}' -- only "
                "'binary' cabs compile to an argv an external engine can run (see dosho for real ports)"
            )
        # A MUTABLE input is fine when it is a path: the shared filesystem
        # carries the reference, and `offload.slurm.MutationOrder` supplies
        # the ordering edges the declared graph doesn't have. A MUTABLE
        # *non*-path input is a live Python object, which no filesystem can
        # carry across a node boundary.
        if not worker:
            from shinobi.products import family_annotation

            if any(meta.family for meta in scope.field_meta.values()) or any(
                family_annotation(field.annotation) for model in (scope.inputs_model, scope.outputs_model) for field in model.model_fields.values()
            ):
                reasons.append(f"step {ref.name!r}: output families require worker offload")
        paths = path_fields(scope.inputs_model)
        mutable_non_path = sorted(name for name, m in scope.input_mutability.items() if m is Mutability.MUTABLE and name not in paths)
        if mutable_non_path:
            reasons.append(
                f"step '{ref.name}' has MUTABLE non-path input(s) {mutable_non_path} -- pass-by-reference "
                "of a live object cannot cross a node boundary (a MUTABLE *path* is fine: the shared "
                "filesystem carries it, and the compiler orders the steps that share it)"
            )

    def check_output_ref(label: str, src: OutputRef) -> None:
        """Append a reason to `reasons` if `src` can't cross a node boundary.

        Args:
            label: Human-readable description of what references `src`,
                used in the reported reason.
            src: The output reference to check (wrangler-derived and
                non-path outputs are ineligible for offload).
        """
        if src.selection is not None and not worker:
            reasons.append(f"{label}: coordinate selection requires worker offload")
        if worker:
            return  # typed values and wrangler outputs travel in result records
        producer = by_name.get(src.step)
        if producer is None or not isinstance(producer.step, Cab):
            return  # unknown/non-Cab producer already reported elsewhere
        cab = producer.step
        if src.field in _wrangler_output_fields(cab):
            reasons.append(f"{label} reads wrangler-derived output '{src.step}.{src.field}' -- not populated when the step runs offloaded")
        elif src.field not in path_fields(cab.outputs_model):
            reasons.append(f"{label} reads non-path output '{src.step}.{src.field}' -- only filesystem paths can flow between offloaded steps")

    for ref in recipe.steps:
        for field, source in ref.wiring.items():
            sources = source if isinstance(source, list) else [source]
            for one_source in sources:
                if isinstance(one_source, OutputRef):
                    check_output_ref(f"step '{ref.name}' input '{field}'", one_source)

    if reasons:
        raise RecipeNotOffloadableError(f"recipe '{recipe.name}' cannot be offloaded to an external engine:\n" + "\n".join(f"  - {r}" for r in reasons))
    return graph
