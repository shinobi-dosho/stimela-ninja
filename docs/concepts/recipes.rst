Recipes
=======

A :class:`~shinobi.Recipe` composes steps into a pipeline. It is itself a
scope, so a recipe can be a step of a larger recipe, and any recipe is a valid
``stimela-ninja run`` target.

There are two ways to express the data flow between steps. Both are ordinary
Python and produce the same wired recipe.

Declarative wiring with the input/output proxies
-------------------------------------------------

``add_step`` appends a step; the ``recipe.inputs`` and ``recipe.outputs``
proxies produce references you pass as parameter values. Each reference is
resolved by the engine at run time.

.. code-block:: python

    from shinobi import Recipe
    from shinobi.loaders import build_model

    selfcal = Recipe(
        name="selfcal",
        inputs_model=ImageInputs,
        outputs_model=build_model("Out", {"mask": ("File", False, None)}),
    )
    selfcal.add_step("image", wsclean, ms=selfcal.inputs.ms, prefix=selfcal.inputs.prefix)
    selfcal.add_step("mask", breizorro, restored_image=selfcal.outputs.image.restored)
    selfcal.set_output("mask", selfcal.outputs.mask.mask)

* ``selfcal.inputs.ms`` -- the recipe's own ``ms`` input, threaded into the
  first step.
* ``selfcal.outputs.image.restored`` -- the ``restored`` output of the step
  named ``image``. Passing it as the ``mask`` step's ``restored_image`` input
  is what creates the dependency edge.
* ``set_output`` exposes a step's output as one of the recipe's own outputs.

Explicit wiring with ``StepRef`` / ``InputRef`` / ``OutputRef``
---------------------------------------------------------------

The same recipe can be built by constructing the steps and wiring directly.
This is the lower-level form the proxies desugar to, and it is convenient when
you build a recipe programmatically:

.. code-block:: python

    from shinobi.steps import InputRef, OutputRef, Recipe, StepRef

    pipe = Recipe(
        name="pipe",
        inputs_model=PipeInputs,
        outputs_model=OkOutputs,
        steps=[
            # make.out  <- the recipe's own `target` input
            StepRef(name="make", step=make, wiring={"out": InputRef(field="target")}),
            # use.f     <- make.out   (this OutputRef is the dependency edge)
            StepRef(name="use", step=use, wiring={"f": OutputRef(step="make", field="out")}),
        ],
        output_wiring={"ok": OutputRef(step="use", field="ok")},
    )

* :class:`~shinobi.InputRef` -- a step input sourced from one of the recipe's
  own inputs.
* :class:`~shinobi.OutputRef` -- a step input (or a recipe output, in
  ``output_wiring``) sourced from another step's output. This is the edge the
  execution graph is built from.

Run inputs and imports
----------------------

Input models bind run values; they must not use Pydantic's ``ImportString``
to resolve a caller-supplied string to a Python object. ``Scope``, ``Cab``,
``Recipe``, and ``@shinobi.pystep`` reject such input schemas before input
validation, and generated CLI options apply the same check. This includes
bare ``ImportString``, ``ImportString[Callable]``, and imports nested in
models, containers, mapping keys, or type aliases. Importing a non-callable
is refused too: importing its module can already execute code.

The complete declared scope tree is checked again before dispatch and
ownership planning, including when validated input instances are reused.
This catches child models replaced after construction without evaluating
their defaults or validators a second time.

Bind implementations in recipe source. If a run needs to choose among known
algorithms, expose a ``Literal`` or enum and select from implementations
already bound by that source. A plain string such as ``"math.sqrt"`` stays
a string; shinobi does not interpret dotted strings as imports.

Python validators, custom types, default factories, and recipe bodies remain
trusted code. Rejecting ``ImportString`` does not sandbox arbitrary Python
or prove that a custom validator only processes data. Do not implement
input-selected imports in a validator to bypass this rule.

The dependency graph
--------------------

A recipe's ``steps`` list plus the ``OutputRef`` wiring between them *is* a
directed acyclic graph (DAG). Every ``OutputRef`` is a **data-dependency
edge**: a step that consumes another step's output cannot start until that
producer has finished. Steps with no edge between them are independent, no
matter what order they were declared in.

So **declaration order is not execution order**. The edges are the data flow;
declaration order only breaks ties between steps that become ready at the same
moment (see below). Two steps that both read only the recipe's own inputs have
no edge between them and may run in either order -- or at the same time.

The graph is built and validated by ``shinobi.graph.build_graph``, which
raises ``RecipeGraphError`` on:

* duplicate step names;
* a step constant, wiring destination, scatter field, or recipe output that is
  not present in the corresponding pydantic model (dynamic cab patterns count
  as declared fields);
* an ``InputRef`` to a field the recipe's ``inputs_model`` does not have;
* an ``OutputRef`` naming a missing step or a field absent from that producer's
  output model/patterns;
* an ``after`` edge naming a missing step or the step itself;
* resources declared on a nested ``Recipe`` rather than its executable leaves;
* a cycle formed by data or ordering-only edges;
* two steps with the same *step path*. The step cache, mutation snapshots and
  run log identify a step by its dotted path from the outermost recipe --
  ``sub.a`` for step ``a`` of a nested recipe ``sub``, ``x[3]`` for slice 3 of
  a scattered ``x`` -- so a sibling literally named ``sub.a`` or ``x[3]``
  would share that identity and overwrite the other's cache entry. Dotted
  names are otherwise fine; ``add_loop`` declares them itself.

Validation runs at **run time and dry-run time**, not when you call
``add_step``: a recipe is deliberately mutable while you build it, so a forward
reference to a step you have not added yet is legitimate mid-construction. The
executor and the ``--dryrun`` renderer both go through ``build_graph``, so they
can never disagree about what depends on what, or on whether the recipe is even
valid.

Because a recipe is itself a scope, a recipe used as a step of a larger recipe
is simply one node in the parent's graph; its own internal graph runs when that
node is scheduled. ``build_graph`` validates that internal graph together with
the parent's, at every level of nesting, so a mis-wired sub-recipe fails the
parent's ``--dryrun`` rather than surfacing only when the executor reaches it.
A recipe nested inside itself is refused. ``--dryrun`` shows the nested recipe
as one atomic node in its parent's diagram, then draws its internal DAG under
an explicit ``Contents of recipe`` heading. Dependency arrows on the parent
refer to the whole recipe, not to an individual child.

Execution and concurrency
-------------------------

The executor schedules a **topological wavefront** over the true dependency
edges. A step becomes *ready* the moment every step it depends on has
completed; ready steps run on a pool of ``max_workers`` worker threads. When
more steps are ready than there are free workers, the lowest-declaration-index
step goes first -- so at ``max_workers = 1`` the recipe runs in exact
declaration order, and raising it lets independent branches run concurrently.

.. code-block:: python

    Recipe(name="pipe", inputs_model=..., outputs_model=..., max_workers=4)

``max_workers`` defaults to ``1`` (per recipe, falling back to
``AppConfig.execution.max_workers``); concurrency is opt-in.  Before dispatch,
the shared access planner adds ordering edges for statically resolved
filesystem conflicts, including MSv2 closure resources.  MUTABLE non-path
Python objects still cannot be made safe by filesystem planning; do not share
one between parallel steps.  See :doc:`config` and :doc:`datasets`.

Declaring what a step costs
---------------------------

``max_workers`` counts slots, not cost. That is fine when steps are cheap and
interchangeable, and badly wrong when they are not: a ``wsclean`` or DDFacet
step is often sized to use most of a machine on its own, so five of them
running because five slots were free will oversubscribe the CPU and blow
through the memory the machine actually has.

A step can therefore declare a footprint, and the scheduler admits work against
a budget as well as a slot count:

.. code-block:: python

    from shinobi.resources import Resources

    recipe.add_step("selfcal", selfcal_cab, ms=recipe.inputs.ms,
                    resources=Resources(cpus=16, memory="200GiB"))

``resources=`` is also accepted by ``@recipe.step`` and ``@shinobi.step``, and
can be set directly on a ``Cab``. Sizes accept ``GB``/``GiB``/``T`` suffixes
(SI is decimal, IEC binary: ``200GB`` is 200×1000³, ``200GiB`` is 200×1024³).

The rules are deliberately few:

* **Undeclared means free.** A step that declares nothing is admitted on
  ``max_workers`` alone, exactly as before. A budget only constrains what you
  have actually described, so it is worth only as much as your declarations.
* **Admission blocks in declaration order.** If the next step does not fit, the
  scheduler waits rather than skipping ahead to a smaller one, so a large step
  cannot be starved by a stream of small ones. Across sibling recipes sharing
  one budget, the same guarantee is kept by serving waiters first-come.
* **One budget covers the whole run.** Nested recipes share the *parent's*
  budget rather than each creating their own -- otherwise a pipeline that nests
  each parallel branch as its own ``Recipe`` (a common shape) would give every
  branch its own scheduler and no shared limit at all, which is the exact
  situation this is meant to prevent. Declare footprints on the leaf steps that
  do the work; declaring them on a nested ``Recipe`` is rejected by
  ``build_graph``, since a recipe is not a unit of execution.
* **A step bigger than the whole budget still runs.** Waiting could never make
  it fit, so it is admitted immediately with a warning, and it holds everything
  else back until it finishes.
* **"I use every core" is a declaration, not a blank.** Many tools are simply
  told to use whatever they can see (``wsclean -j 0``, ``nproc``), and the
  number that stands for is not knowable where recipes are *built* -- a recipe
  is machine-independent, and the builder is not always the host that runs it.
  Write ``Resources(cpus="all")`` and the budget resolves it against the live
  pool when it admits the step, so such a step excludes its siblings instead of
  reading as free. Backends do not turn it into a limit flag: capping a process
  at "the whole machine" is not a cap.

``stimela-ninja run --dryrun`` shows declared footprints below each step's name, so you can
see before running which branches will actually overlap.

Declaration is not enforcement -- locally
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The scheduler decides *whether to start* a step; it cannot hold a running
process to its word. What it does is stop the machine from being oversubscribed
in the first place.

Actual enforcement depends on where the step runs, and the difference is worth
knowing (see :doc:`backends`): container backends and cluster backends really
do constrain the process, so a runaway dies in its own cgroup instead of taking
its siblings' memory with it. A container is also told its declared core count
through the OpenMP/BLAS thread variables, so its pools fit the cap instead of
being throttled by it (``execution.limit_threads: false`` turns this off; see
:doc:`config`). A ``native`` or ``venv`` step has **no backstop at
all** -- if its declaration is wrong, nothing catches it.

One residual gap: the "a reservation is never held by something waiting on the
budget" rule is enforced by skipping nested ``Recipe`` steps. A ``@shinobi.pystep``
or bare ``Scope`` step that declares resources *and* internally dispatches a
sub-recipe defeats that, and can deadlock. Don't do that; declare resources on
steps that do work, not on steps that orchestrate other steps.

When a step is killed
~~~~~~~~~~~~~~~~~~~~~

A process killed by a signal reports a negative exit status, and a bare ``-9``
is the least informative thing a failed step can say -- it is also exactly what
exceeding a memory limit produces. Shinobi names the signal in the failure
message, and calls out ``SIGKILL`` as the usual out-of-memory culprit. When a
:doc:`run manifest <provenance>` is written, it also records what each step
declared, so a post-mortem can compare the declaration against what happened.

However steps interleave, results are **deterministic**: stdout, stderr, the
aggregated outputs, and the recipe's exit code are all assembled in declaration
order, not completion order. On the first failure -- a non-zero exit or a
raised exception -- no further steps are submitted; steps already running are
allowed to finish (a launched job cannot be honestly cancelled), and the first
failure by declaration order is the one reported. If a run manifest is written,
it records the steps that completed: see :ref:`failed-run-manifests`.

Scatter / fan-out
-----------------

A step can declare that one or more of its inputs are lists at the *recipe*
level and should be fanned out into multiple independent executions. Each slice
receives the element at the same index from every scattered field. The step's
own ``inputs_model``/``outputs_model`` describe a single slice; downstream
steps see the scattered step's outputs gathered into lists.

``--dryrun`` labels scatter nodes with their slice count when all zip lists are
known and equally sized. Inside a nested recipe the count is per invocation,
resolved from the parent's static values and each outer scatter slice; counts
that vary across outer slices show as ``N-M``, and a recipe under an empty outer
scatter shows none. Wired products appear by producer and field name; literal
paths and parameter values are omitted. Add ``--dryrun-details`` to
include the scattered field names, up to five static values per field and
filesystem access reasons. Unresolved wiring stays symbolic. Both views
preserve the declared nodes, dependency edges and access validation.

Strict MSv2 readers may scatter atomic steps in a flat recipe when every slice
input resolves before dispatch. Dataset WRITE/CREATE, authoritative FITS and
generic nested dataset scatter remain refused. Shared reads are permitted; cross-slice
filesystem overlap involving a write is rejected before launch. See
:doc:`datasets` for the contained lifecycle contract. The legacy argv compiler and flat worker route still refuse scatter. Explicit
``SlurmPlacement`` supports bounded outer scatter with local inner scatters; see
:doc:`../offloading`.

Use the ``scatter=`` argument of ``add_step`` or the decorators:

.. code-block:: python

    from pydantic import BaseModel
    from shinobi import Recipe

    class Inputs(BaseModel):
        mss: list[str]

    class Outputs(BaseModel):
        images: list[str]

    recipe = Recipe(name="image_all", inputs_model=Inputs, outputs_model=Outputs)
    recipe.add_step(
        "image",
        wsclean,            # wsclean.inputs_model has ms: str
        scatter=["ms"],
        ms=recipe.inputs.mss,
    )
    recipe.set_output("images", recipe.outputs.image.image)

Rules:

* every scattered field must be a list at runtime;
* all scattered fields for one step must have the same length;
* the step's schema describes one slice (e.g. ``ms: str``), not the list;
* a downstream step can scatter over a gathered output in turn, or consume the
  whole list as a single input.

Declare ``placement=SlurmPlacement(...)`` on an outer branch to compile a bounded
scattered recipe. Placement is separate from leaf ``Resources`` and is displayed
in dry runs. See :doc:`../offloading` for supported boundaries and ownership.

.. _declared-loops:

Loops
-----

Some pipelines repeat a block until a result is good enough -- self-calibration
runs a calibrate/image/assess cycle until the image fidelity stops improving.
The number of cycles is a run-time decision, but a recipe is a graph declared
*before* anything runs.

``add_loop`` resolves that by **unrolling**: the body is flattened into the
recipe ``max_iter`` times and the copies are chained together, so the result is
an ordinary graph you can render and validate. Once an iteration reports
convergence, the remaining iterations pass the converged outputs straight
through without doing any work.

.. code-block:: python

    loop = recipe.add_loop(
        "selfcal",
        cycle,                              # a Recipe: calibrate -> image -> assess
        max_iter=10,
        until="converged",                  # a path output; existing == converged
        carry={"ms": "ms"},                 # this cycle's output -> next cycle's input
        index_input="cycle",                # binds the 1-based iteration number
        ms=recipe.inputs.ms,                # iteration 1's inputs
    )
    recipe.add_step("publish", pub, image=loop.outputs.image)

That declares steps ``selfcal.1.calibrate`` … ``selfcal.10.assess``.
``loop.outputs`` resolves to the final iteration, so nothing downstream has to
mention ``max_iter``.

The body does not have to be a ``Recipe``. A single ``Cab`` (or a ``StepRef``
from ``@shinobi.pystep``) is one step per iteration -- ``selfcal.1``,
``selfcal.2``, … -- with no name to flatten, and behaves identically in every
other respect, ``index_input`` included.

The convergence signal is a **path**, not a boolean: the body writes that file
when it has converged, and its existence is the test. That is what lets an
offloaded run apply the identical rule -- a boolean has no way to travel
between two Slurm jobs, but a file on shared storage does.

Rules:

* the body must be a **fixed point** -- whatever ``carry`` names must be both an
  output and an input of the body, so one iteration can feed the next;
* ``carry`` is explicit; it is not inferred from matching field names, because
  those pairs are the actual edges between iterations;
* ``index_input`` is the one input that differs between iterations; without it
  every iteration is identical, so a body cannot name its outputs per cycle;
* a body containing ``scatter`` or a further nested ``Recipe`` is rejected.

.. note::

   ``--dryrun`` shows what is **declared**, so all ``max_iter`` iterations are
   drawn even though fewer may run. What actually happened is in the run
   manifest, where short-circuited steps are recorded with ``skipped: true``.

The legacy flat compiler can offload a loop as a plain dependency chain, with the
convergence test as a guard at the top of each job's script. The exception is a
body that names its outputs per cycle (via ``index_input`` and an ``implicit``
template): those paths cannot be known at compile time, so ``stimela-ninja compile``
rejects the recipe rather than emitting a path no job will write. Such a loop
still runs locally.

Graphs with explicit Slurm placement use the bounded mixed route instead.
That route refuses declared loops recursively, before any step starts, for
both local execution and compilation. Ordinary recipes without placement
retain the convergence behavior described above.

Orchestration functions
------------------------

A step's own body can still be arbitrary Python. ``@shinobi.step``/
``@recipe.step`` bind a plain function that receives ``ctx`` and decides how
(or how many times) to call ``ctx.run()`` -- to retry, post-process a
result, or auto-run with ``None``. That function only runs when the step
actually dispatches, though: it has no effect on the recipe's *declared*
graph, which is fixed by the ``InputRef``/``OutputRef`` wiring passed to
``add_step``/``@recipe.step`` when the recipe is built, and is exactly what
``--dryrun`` renders -- nothing is executed to produce it.

.. note::

   A Python ``for`` loop inside such a function is the one case worth
   resisting. It works, but the repetition is invisible: the graph shows one
   node, ``--dryrun`` cannot tell you how many cycles there might be, and the
   step cannot be offloaded at all (an orchestration function is never
   compiled to a cluster workflow). Use :ref:`add_loop <declared-loops>`
   instead -- it expresses the same thing as declared steps.

The rendered graph centers dependency layers and places parallel branches side
by side. Every dependency has a downward arrow, so both **fan-out** and
**fan-in** are visible directly. Independent components wrap as whole blocks
when they cannot fit side by side. Wired producer fields appear beneath their
component; literal paths remain in the detailed view. See :doc:`../cli` for
the ``--dryrun`` output.

Offloading
----------

A recipe with explicit ``SlurmPlacement`` boundaries can compile bounded
outer scatters into allocations that execute their inner DAGs locally. This
route supports native and Apptainer tools and typed aggregate outputs; the
submitter exits after handing off scheduler dependencies and finalization.
Conflicting accesses require declared ordering, and dynamically sized scatters
and nested allocation boundaries are refused.

The legacy flat argv compiler accepts purely declarative binary-cab recipes
with path-only inter-step data. In that route, steps that rewrite shared paths
are ordered from their resolved accesses. The flat ``--worker`` route adds
the worker result and lifecycle protocol. See :doc:`../offloading` for the
eligibility and integrity requirements of each route.

Explicitly rerunning cached steps
---------------------------------

Use ``--overwrite`` to invalidate a step and its downstream dependents before
running. Nested paths are relative to the recipe being invoked:

.. code-block:: console

   $ stimela-ninja run pipeline.py:recipe --overwrite step.child

This uses the same cache-and-snapshot invalidation as ``stimela-ninja cache invalidate``.
It follows wiring and ``after`` dependencies across recipe boundaries, while
keeping unrelated siblings cached. Selecting a recipe (``--overwrite step``)
selects its whole branch; selecting a scatter selects all its slices. Repeat
``--overwrite`` to select several steps. Python callers use
``overwrite_steps=["step.child"]``.

For ordinary workflows, this invalidates cached results rather than deleting
output files. Strict MS CREATE steps use the dataset regeneration behavior in
:doc:`datasets`. Nested strict-MS recipes remain unsupported by the dataset
execution planner; dotted selection does not remove that restriction.

Recipe builders
---------------

Use ``@shinobi.recipe_builder(inputs_model=Settings)`` when validated
construction settings decide which nodes to declare. The decorated function
receives one Pydantic model instance and returns a complete ``Recipe``:

.. code-block:: python

    from pydantic import BaseModel
    from shinobi import Recipe, recipe_builder

    class Settings(BaseModel):
        nchan: int = 4
        robust: list[float]

    @recipe_builder(inputs_model=Settings)
    def recipe(settings: Settings) -> Recipe:
        return declare_graph(settings)  # ordinary trusted Python

``Settings`` and ``declare_graph`` are application code. Each ``Settings``
field with a flag form is a ``stimela-ninja run`` option, and YAML input files given
after the target supply any field, including dict-valued ones (see
:doc:`/cli`). The CLI merges those files under the
typed options and the model validates the result; nothing in them is
interpolated or evaluated. A builder is an explicit trusted
Python boundary, not a cab or a runtime orchestration node. Only decorated
builders are accepted; ordinary callables are not invoked as CLI targets.
``RecipeBuilder`` and ``recipe_builder`` are public Python APIs; Python callers
can use ``recipe(nchan=8, robust=[0.0])`` to construct the graph.

The builder's single input model is the complete construction interface. Its
schema uses the same ImportString guard as runtime inputs, including Python
calls. Construction validates inputs before calling the body, invokes it once,
and validates the complete returned DAG. The returned recipe must not require
additional runtime root inputs; defaulted root fields are allowed. Bind settings
into constants and wiring while declaring the graph. Builder arguments and
runtime ``recipe.inputs`` remain distinct.

Relative paths, including paths read from input files, are relative to the
invocation working directory. Nothing is rebased to an input file's directory.
Builders must preserve that convention for any files they read themselves.
