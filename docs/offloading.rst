Offloading to a cluster
=======================

A recipe that is *purely declarative* can be compiled to a cluster workflow and
handed off, so the pipeline runs without a live ``stimela-ninja`` process babysitting
it. This is what ``stimela-ninja compile`` does.

Declared allocation boundaries
------------------------------

An ordinary Recipe can place a nested recipe on Slurm while keeping its inner
DAG and scatters local to that allocation::

    from shinobi import Recipe, SlurmPlacement

    campaign.add_step(
        "cases", branch, scatter=["ms", "layout"],
        ms=case_ms_paths, layout=case_layout_paths,
        placement=SlurmPlacement(
            sbatch_opts={"partition": "dev", "cpus-per-task": "8", "mem": "32G"},
            max_parallel=3,
        ),
    )

The lists are zipped using ordinary scatter semantics. ``stimela-ninja run`` executes
this same declaration locally, sharing a resource budget between branch roots.
``stimela-ninja run --dryrun`` displays placement. ``stimela-ninja compile`` detects placement
and freezes the recursively constructed graph; it does not need ``--worker``.
Without ``--submit`` compilation only validates and prints the plan: it creates
no submission directory, provisions no environment, resolves no image tags and
submits no jobs. For example::

    stimela-ninja compile workflow.py:campaign --workdir /data/project --code-root /data/source
    stimela-ninja compile workflow.py:campaign --submit --workdir /data/project \
        --code-root /data/source --worker-python /data/env/bin/python

Submission writes an immutable version-4 RecipeBundle, captured Python source,
worker identity and the execution plan. It submits arrays for outer slices,
``afterok`` gather jobs and an ``afterany`` finalizer, then exits. The constructed
subtree is restored from the bundle; workers never call its recipe builder to
reconstruct the DAG. Inner scatters remain ordinary local dispatch. Array
``max_parallel`` limits actual scheduler concurrency; it is not a resource
reservation held by the composite recipe. Local admission is capped by both
configured resources and the Slurm allocation. Both ``SLURM_MEM_PER_NODE`` and
``SLURM_MEM_PER_CPU`` are honored; per-CPU memory multiplies the allocated CPU
count before applying a tighter local/configured CPU budget. Slurm memory zero
means unlimited and adds no cap. Multi-task and multi-node allocation shapes
are refused. Declare costs on executable leaves as usual.

This bounded route supports native and Apptainer tools on identically mounted
shared storage. Submission requires existing absolute local container files;
their digests and staged source are checked before execution and publication.
A worker-run container gets the same thread-pool variables as a local one (see
:doc:`concepts/backends`), under the execution settings frozen into the bundle
at submission (``--config`` file included) rather than the compute node's
default config file.
Native module-level pysteps are trusted Python, just as in a local recipe.
Arbitrary orchestration, nested allocation boundaries, dynamically sized
scatters, unresolved writes and authoritative FITS lifecycle scopes are refused.
Declared loops anywhere in a placed graph are refused before execution, both
locally and when compiling; this route does not implement convergence guards.
The existing flat ``--worker`` protocol and argv compiler remain available.
``--overwrite`` selections on placed roots are currently refused explicitly.

The complete graph is checked before any work or submission. Independent write
collisions (including canonical aliases and ancestors) are refused; shared
reads and explicitly ordered consumers are permitted. Each allocation uses a
normal local lease under its own invocation ID. Version-2 partitioned owner
records permit disjoint allocations at the same ownership directory; ordinary,
legacy and opaque claims keep their coarse exclusion. Recovery is restricted
to exact owned write paths and exact earlier invocation records with matching
bundle and liveness evidence. **Pending scheduler jobs reserve no scientific
paths.** A later conflicting workflow may therefore cause an allocation to
refuse its claim when it starts. No umbrella workflow lease is held.

Explicit placement also supplies a bounded local lifecycle seam: a branch
containing strict MS CREATE followed by atomic read-only imaging scatters is a
true lifecycle root in both modes. Generic nested strict dataset recipes remain
unsupported. Declared CREATE parents are created under ownership before the
same path/snapshot proof is repeated. Authoritative FITS and dataset-mutating
inner scatters retain their existing refusals.

Version-7 mixed attempt records preserve typed aggregate outputs, ordered child
references, lifecycle evidence and producer identities, including synthetic
scatter keys whose ``producer_field`` is ``None``. A gather accepts only a
successful matching current invocation; it also records predecessor invocation
IDs, so requeues invalidate stale aggregates. Scheduler ``COMPLETED`` alone is
never success. A failed or incomplete workflow produces a failed finalizer
record and an honest partial run manifest. Manifests live under
``results/<attempt-uuid>/manifest.json``. The
``shinobi.offload.mixed.current_manifest(submission_dir)`` accessor selects only
the latest terminal finalizer's matching manifest; an incomplete newer attempt
makes older success unavailable. Requeueing creates a new immutable pair, so a
crash between manifest and result publication cannot block recovery. Invalid Slurm dependencies are
configured to terminate rather than remain pending forever.

The discoverable ``.shinobi/<submission-uuid>/handle.json`` points to the
immutable submission. It exists before the first scheduler request; accepted
job records and uncertain submission intents survive interruption. A submission
claim prevents accidental resubmission. ``stimela-ninja status`` and ``stimela-ninja runs`` use
the finalizer records together with scheduler state as the success oracle.
A pending or running requeued array task takes precedence over an older successful
finalizer, even before the replacement worker publishes its invocation. Unknown
scheduler state cannot certify success. Once a new invocation starts, old gathers
and finalizers are stale; requeueing a producer does not automatically rerun
already completed downstream jobs. ``stimela-ninja logs`` follows shared
scheduler logs and separate invocation logs. Cache and provenance switches
retain their configured policy; canonical leaf names and scientific relative
paths agree between local and compiled runs. In
`examples/noise_comparison
<https://github.com/shinobi-dosho/stimela-ninja/tree/main/examples/noise_comparison>`_,
``noise_slurm.py`` places each telescope/declination case of the complete graph
in its own allocation. The example supplies reviewed layouts, deployment
configuration and commands for dry-run inspection, local execution and detached
submission.

Mixed result storage and monitoring
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The terminal ``results/<invocation-uuid>/final.json`` is the authoritative
summary. Local descendant nodes live under that invocation's ``nodes/`` directory
as content-addressed JSON. Each reference binds the owning invocation, complete
logical child address, SHA256 and byte length. Ordered edge labels retain
scatter/declaration order even when the referenced observation has a different
name. Local nodes are not scheduler invocations. Gathers reference their existing
unit roots; a non-scatter gather's envelope preserves the original public result
and provenance hierarchy. Finalizers reference gathers. ``source_attempts``
continues to describe scheduler dependencies, separately from child references.

Each node records its own shallow observation and typed I/O. Effective model
schemas are stored once under ``schemas/<sha256>.json``; leaf and exceptional
composite captured diagnostics are stored under ``artifacts/logs/<sha256>``.
Independent live ``run.log`` and scheduler logs remain available to ``stimela-ninja logs``;
workers no longer write redundant aggregate ``stdout.log``/``stderr.log`` snapshots. Ordinary
composite streams are ordered concatenations of nonempty child streams, with a
newline between children. They are not copied into every ancestor. Schemas and
logs publish before nodes, and nodes before the terminal summary. Publication
uses a fsynced temporary inode and atomic no-replace link; reusing an existing
content-addressed artifact requires matching bytes and length. There is no
implicit garbage collection.

``mixed_status`` and ``current_manifest`` verify referenced evidence, closed
models, typed I/O, outcomes and current pinned predecessor invocations without
constructing ``StepResult`` trees or reading logs into memory. Every unique node
is verified once per operation; all observed current selections are rechecked
before return, including memoized predecessors. Logs and the bound manifest are
hashed in chunks. Memory depends on the frozen bundle, largest individual node
and schema, a bounded schema cache, traversal depth, and compact visited and
scheduler-identity tables. Arbitrarily large individual outputs still require
memory proportional to that node. It does not grow with aggregate log bytes or
repeated descendant trees. Full result reconstruction remains explicitly eager:
``mixed._read_result`` and ``record_store.Store.result(..., full=True)`` materialize
the tree and concatenated logs. ``Store.manifest`` streams the ordinary manifest
tree to a no-replace destination; callers supplying records directly must first
verify their evidence with ``Store.verify``.

The finalizer publishes ``manifest.json`` before its terminal record and binds
its exact bytes and length in that record. Missing, truncated or changed evidence
refuses success; a corrupt sidecar never causes fallback. A failure after a
successful manifest was written cannot relabel that manifest as failed evidence.
The failed terminal remains available for diagnostics, but that unmatched
manifest cannot be selected by ``current_manifest``.

The fresh-process regression fixture uses one outer scatter with 30 branches,
each containing three 14-leaf groups and 16 other leaves (1,740 leaves), nested
schemas and realistic typed output tables. The regression budgets are 256 KiB
for the final summary, 32 MiB for node/schema JSON and 256 MiB monitoring RSS,
with less than 32 MiB RSS growth when logs grow fourfold. These are fixture
budgets, not universal limits. The fixture runs without a live cluster; only
scheduler accounting is mocked.

Converting existing version-6 results
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Existing small legacy records remain readable. Mixed monitoring refuses an
unconverted legacy record larger than
8 MiB before parsing it, with a conversion diagnostic; it does not infer success
from a failed status query. Explicit legacy result readers remain eager.

On a host provisioned to load the largest legacy record, run::

    python -m shinobi.offload.mixed convert-records --submission /shared/submission

This offline conversion follows the current finalizer's pinned dependency
closure, converts successful predecessors first, and writes no-replace
``final.v7.json`` sidecars beside the untouched ``final.json`` files. It converts
validated AttemptRecords directly, without reconstructing StepResults, inventing
new invocations or changing timestamps. Each sidecar binds its original version-6
file's SHA256 and byte length. Existing sidecars must match the deterministic
conversion exactly; conflicting or corrupt evidence refuses. Interrupted
conversion can be rerun. Requeues during conversion refuse publication/selection
of stale success, just as they do for freshly produced records.

Subsequent monitoring prefers the sidecar and verifies its original source
binding by chunked hashing. Its memory is bounded, but it still reads the original
legacy bytes to check that binding. Conversion retains historical embedded
ownership: legacy gathers had already copied descendants into their own
invocations. It deduplicates schemas and log bytes, but does not pretend those
historical node copies came from different predecessor invocations. Conversion
itself can require memory proportional to the largest legacy record; do not run
it on a memory-constrained login node. Retain the original records and all
referenced artifacts together.


Shared-storage worker bundles
-----------------------------

The supported shared-storage path provides a **plan and result protocol**
through ``shinobi.offload.bundle`` and ``shinobi.offload.records``, plus an
opt-in short-lived compute worker.
The argv compiler remains the default. ``stimela-ninja compile --worker
--submit`` stages and submits the worker lifecycle; ``--worker`` without
``--submit`` is refused because immutable source and environment staging is a
submission-preparation side effect.

``freeze_recipe(recipe, inputs, config=config, workspace=workspace)`` builds a
version-1 ``RecipeBundle`` without writing files, launching tools, importing
captured user code or resolving network-dependent image pins. It records:

* the declared flat DAG in declaration order, including explicit wiring,
  ordering edges, recipe outputs and unrolled-loop bookkeeping;
* reconstructible input/output models, field/path metadata, command policies,
  wranglers, output declarations, harvest, scratch and resource settings;
* validated recipe inputs, step constants and the resolved configuration
  snapshot, plus each step's selected tool backend and shared tool-venv path.

Direct ``list[MSv2]`` inputs retain their ordered values and indexed
resolved accesses through freezing, preparation and worker execution. Qualified
workers claim and observe every contained root, and refuse a change to any
read-only element before publishing success. Explicit WRITE inputs use the
same joint transaction and exact participant recovery as local execution.
Compatible same-name outputs preserve the exact ordered roots. Indexed producer
keys and ordered key arrays travel in attempt-record schema version 3. Scalar
records use schema versions 1 and 2.
The immutable worker attempt remains the commit oracle: a mutable lifecycle
leaf cannot commit a failed immutable publication. Finalization retains the
workflow claim until every participant is trusted and marker-free. See
:doc:`concepts/datasets` for the bounded list contract.

Column templates are retained in the frozen scope and resolved from the
worker's validated step inputs. A column input wired from a producer reserves
whole-dataset column intent until its value is known. The worker may refine
that reservation to concrete names while preserving every other declaration,
dataset identity and claimed resource. Its attempt records preserve the frozen
whole-workflow reservation in ``planned_accesses``, including every other
step's original plan, and record concrete runtime names in
``leaves[*].accesses`` for committed and cached readers alike.

Known step inputs are checked during freezing. Inputs wired from a producing
step remain references, **not fabricated values**; the worker must validate
them once that producer commits its result. Relative paths retain their
spelling and are interpreted against the recorded absolute shared workspace,
never against the submission directory. The initial deployment assumes that
workspace, cache and snapshot paths are visible identically on all nodes;
node-local staging is separate work.

The worker eligibility check explicitly recognizes the generated
``PystepCallable`` adapter, not arbitrary functions with a ``__wrapped__``
attribute. Binary cabs and image-/venv-backed pysteps have distinct execution
specifications. In this flat compatibility route, arbitrary orchestration functions, nested recipes, scatter,
local/nested callables and closures are refused. A pystep cannot silently
fall back to native/in-process execution. Tool venvs must already exist at
their resolved shared paths; submission preparation must additionally verify
compute-node compatibility. They are separate from the version-pinned worker
environment and remain **unpinned**, even with a package-version digest.

For pysteps, supply explicit ``code_roots=(Path(...),)`` Python import roots.
Module-level ``@pystep`` definitions are restored from their original function;
the frozen bundle supplies their execution scope, backend and schemas.
The bundle captures the source module, package initializers and local helpers
reachable through literal imports, without importing those modules. Use
``include_modules=("package.helper",)`` for dynamically selected local helpers.
Imports outside those roots are execution-environment requirements, not files
to discover by importing an installed package. This is a source snapshot,
not serialization of a live interpreter: runtime monkey-patching, mutable
module state and dynamically generated dependencies are not supported.
The caller is responsible for declaring all dynamically selected helpers.
Captured sources are trusted executable code under the same trust boundary as
the original Python recipe; merely reading a bundle never executes them.
The callable's module address must match its entry path within the supplied
root (``pkg/mod.py`` means ``pkg.mod``; ``pkg/__init__.py`` means ``pkg``).
Alias-loaded modules and ``__main__`` callables are rejected; import the
callable by its canonical module name before freezing it.

The bundle's SHA-256 covers captured source and helper contents as well as
the declaration. ``bundle.stage(shared_root)`` creates a UUID-named submission
directory containing ``bundle.json`` and ``submission.json``. Source contents
are embedded in the bundle and can be materialized with ``CodeBundle.write``
into a fresh directory; subsequent edits/removal of the original files cannot
change them. Before import, a worker verifies both every captured file and the
complete materialized tree, so an added unlisted module cannot shadow an
environment import. Staging records bundle/worker protocol and software versions,
but does not yet provision a worker or pin an image. Those are submission
preparation responsibilities, not compilation side effects.

Serialization is deliberately closed: finite JSON scalars, ``Path``, lists,
tuples and string-keyed dictionaries; models built from these types, unions,
scalar ``Literal`` choices and nested data-only models; numeric/length
constraints, ``Strict`` and string patterns; and builtin ``list``/``dict``/``tuple`` default
factories. Framework ``ParamMeta`` is preserved explicitly. Executable default
factories, validators, serializers, custom initialization/core schemas,
recursive models, model-instance defaults (including inside containers) and unrecognized types/constraints
are rejected rather than silently weakened. Unsupported protocol versions or
unknown protocol fields also fail. No Recipe pickle, class-name import or
expression evaluation is involved.
String patterns retain compiled Python regex flags (including lookaround
support) or their original plain-string representation. The loaders'
``string_pattern`` constraints survive freezing and worker reconstruction,
including optional values, choices and validation of defaults. Other string
transformations, such as whitespace stripping, remain unsupported.
Scope settings and the configuration snapshot use the same finite tagged
encoding as parameter values, including nested metadata. Non-finite numbers
are rejected during freezing, before any submission directory is created.

Plans versus observed execution
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A submission UUID identifies a workflow; a declared step name identifies a
logical node within it; a separate UUID identifies each execution attempt.
These identities are independent of scheduler job IDs. Produced-state identity
is the pair ``(cache_key, producer_field)``: cache hits and loop pass-through
must retain the original producing field, even when an output is renamed.

``AttemptRecord`` carries the existing provenance observation vocabulary,
captured streams and produced-state identities. States are ``running``,
``succeeded``, ``failed``, ``cached``, ``skipped`` and ``unknown``. Final states
require a matching leaf observation; unsuccessful or unknown attempts cannot
publish reusable state. Readers check workflow, attempt, logical step and
bundle identity before accepting a record. A missing/truncated final record
or scheduler-reported completion is **not success**.
The observation's name must also agree with the envelope's logical step.
Unlike a reporting manifest, its input/output fields contain tagged values:
strict ``Path``/tuple values, union branches and values under ``Any`` must not
be converted to strings or lists. Unsupported runtime values are rejected
before a final record can be published. ``AttemptRecord.result(scope)``
decodes these fields and validates the executable inputs/outputs.
Model instances require explicit model annotations; hiding one under ``Any``
is rejected because a data dictionary cannot recover its undeclared class.

Files are fsynced and published atomically without replacing an existing
record, using a same-filesystem hard link followed by directory fsync of the
leaf and its full ancestor chain, including newly created submission and
attempt directories. This covers parent-entry durability as well as atomic
visibility; the shared filesystem must support and honor those semantics.
Sync failures before publication propagate and cannot create a commit. If the
final link is already visible and contains the exact intended record, the worker
keeps that single terminal verdict and warns that directory durability could not
be confirmed; it never tries to publish a contradictory failure beside it.
Started/final records and requeue/publication diagnostics have separate names
per attempt. Volatile ``unknown`` status is reconstructed rather than frozen as
a write-once attempt record. This is not a multi-process cache
journal or ownership lease. Shared cache coordination uses the separate
M2 protocol described below and in :doc:`concepts/config`.

Worker submission and execution
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``prepare_worker_slurm`` is deliberately separate from ``freeze_recipe``. It
requires every executed container image to resolve to an immutable reference
on the submission host, creates a
unique submission, materializes every pystep code bundle, snapshots the
installed Shinobi and Dosho worker source trees, fingerprints the worker interpreter's package
set, and emits one worker command per Slurm allocation. A caller may use
``provision_worker_venv`` to build a content-addressed dependency environment
from ``uv.lock`` on the login host, or name an already provisioned absolute
``--worker-python`` that is identically visible on every compute node. Compute
jobs never install or download Python packages. The staged source digest,
Python version, platform ABI tag and distribution digest are checked before a
scientific command starts. An unresolved image is refused before ``sbatch``;
compute workers never repeat mutable-tag resolution. Sites that prohibit image
downloads on compute nodes should supply shared, pre-staged ``.sif`` files (or
otherwise pre-populate their runtime storage) during provisioning.

For example, from a cluster driver whose workspace and interpreter paths are
shared with the workers::

  stimela-ninja compile recipe.py:pipeline --worker --submit \
      --workdir /data/project \
      --submission-root /data/project/.shinobi/submissions \
      --worker-python /data/worker-env/bin/python \
      --code-root /data/src

``--submission-root`` defaults to ``<workspace>/.shinobi/submissions``. It may
not be ``<workspace>/.shinobi`` itself, where each submission would share a
directory with the launch handles beside it.

Each allocation imports a pystep only from ``<submission>/code/<index>`` and
executes exactly one declared step through the ordinary dispatch lifecycle.
That complete captured root is also mounted and placed on the child runner's
``sys.path``, so bundled package helpers resolve in image and venv subprocesses;
the original checkout is never consulted.
Binary cabs select their frozen native/container/venv tool backend; image- and
venv-backed pysteps reuse the existing out-of-process runner. A tool venv is
separate from the worker environment and remains unpinned even when its
installed-distribution digest is recorded. An image-backed pystep records both
the prepared image digest and staged Python-code digest.

M2 performs cache checks inside each allocated worker, after every declared
predecessor has committed. ``OutputRef`` wiring carries the producing cache
key and output field out of the immutable parent attempt record; ``after`` and
compiler-inferred mutation ordering carry no data provenance. The ordinary
shared cache-key and manifest implementation is used, including declared-
product validation, boundary fingerprints and partial/uncached-producer
semantics. A hit still consumes an allocation: submission-time pruning cannot
prove that its predecessors will publish reusable state.

The frozen execution identity adds the captured pystep code-bundle digest, the
submission-resolved image digest, or the resolved tool-venv path and
installed-distribution digest as applicable. Worker packaging is not part of
a scientific step key, so updating the staged Shinobi worker does not evict
unrelated branches. A venv fingerprint establishes package-version parity,
not an exact binary/OS pin; venv-backed results therefore remain unpinned even
when cached. ``stimela-ninja compile --worker --submit --cache`` and ``--no-cache``
override scope/config settings, while ``--cache-dir`` selects the shared store
without enabling it by itself. These options are refused by the argv
compiler rather than silently ignored.

Mutation-declaring leaves use the same snapshot eligibility, state naming,
restore and conservative exclusion rules as local dispatch. Before a worker
cache decision, recovery is limited to the concrete mutation paths assigned to
that allocation; Slurm's inferred mutation dependencies ensure another live
worker is not writing those paths. The marker names the invocation's immutable
final attempt record as its success oracle. On success, Rule B and the journal
commit precede that record; the cache manifest is updated only afterwards, and
trash disposal plus marker clearing remain last. A cache-index failure can
therefore cost reuse but cannot revoke committed work, while a missing or
failed attempt record forces rollback and removes a same-key stale cache entry.
This ordering also distinguishes a legitimately completed uncached mutator
from a crash, so reconciliation does not silently discard its work. Loop
pass-through still publishes a current immutable attempt record and carries
the producing state's key and environment provenance without claiming a new
result. Sandboxing is always enabled. Each attempt owns
``sandboxes/<attempt-id>/...`` under the unique submission directory on the
same filesystem as the recorded workspace;
cross-filesystem scratch is refused rather than silently becoming node-local
staging. A successful tool must validate and harvest its declared outputs
before its final attempt record is committed. Failed tools and harvest errors
retain the exact shared sandbox path in their diagnostics. Harvesting several
products is ordered, but is not a filesystem transaction across all products.

Strict dataset workers admit bounded ``harvest``/``scratch`` basename families
under the same containment proof as local execution (see
:doc:`concepts/datasets`). Their literal parents remain broad write claims for
ordering and ownership, including the workspace for a flat family. Finite
ProductFamily candidates reserve exact canonical paths, allowing disjoint
siblings to run concurrently. Each worker checks runtime candidates against
its own paths frozen in the execution plan before output preparation or
launch; another leaf's reservation or a retargeted symlink cannot grant a new
candidate. Candidate parents remain available
for directory creation and container mounts. Workspace
harvest destinations and actual execution sources after path anchoring are
checked against the complete workflow closure before tool launch. Relative
scratch stays in the sandbox and disappears on success; absolute scratch and
unsandboxed scratch remain at their declared destinations.

Strict ``MeasurementSetV2`` contracts add a compute-side lifecycle around
that worker path. Preparation freezes the whole-workflow and per-leaf
resolved accesses, contained closure identities, cache store, tool-backend
capabilities and an explicit identity mapping for the site's shared storage.
That mapping is not inferred from path spelling: ``prepare_worker_slurm``
requires a persisted ``slurm-shared-storage/v1`` qualification emitted by the
physical M2 checker, and ``stimela-ninja compile --worker --submit`` accepts it through
``--dataset-storage-qualification PATH``. The qualification, its exact byte
digest and its absolute path are frozen in ``execution.json``. Workspace,
submission directory, cache and every dataset closure resource must lie under
the qualified root. Each compute worker re-reads the same file and refuses a
changed, missing or differently mapped qualification before lifecycle work.
The qualification is an operator attestation guarded by filesystem
permissions, not a signed artifact: its digest proves the compute node read
the bytes the submission host froze, not that the M2 checker wrote them.
The submission-host observation is evidence, not permission to execute:
each allocation re-resolves and observes on its compute node under the exact
durable owner. After the tool exits, and before its successor is snapshotted,
the worker checks that owner, the newest requeue invocation and the pinned
image/venv identities once more, and validates every root the leaf only
reads; read-only roots are observed again when the record is published. That
fence stops a superseded or unowned invocation from publishing. Requeues
publish their newer identity before waiting on a persistent per-step
invocation lock. The predecessor therefore detects supersession and rolls
back while it still holds the lock; only after it exits may the replacement
recover and launch. Correctness does not depend on Slurm avoiding an overlap
between the two batch-script processes.

The immutable version-2 ``AttemptRecord`` embeds terminal dataset lifecycle
evidence and is the strict mutation marker's detached success oracle. The
successor snapshot, journal update and committed leaf evidence precede it;
the reusable cache index and marker cleanup follow it. The finalizer
reconciles written roots and requires terminal lifecycle evidence before it
releases ownership. A missing result, corrupt lifecycle file, failed
recovery, stale invocation or lost claim remains fail-closed. This supports
contained read, write and create leaves; the argv compiler remains
planning-only for dataset contracts.

Dataset reconciliation holds a persistent cache-wide recovery lock across the
complete marker read, physical tree replacement and journal update. This is
longer-lived than an ordinary metadata transaction by design: concurrent
manual and scheduled finalizers may reconstruct the same result, but they may
not operate on the same rollback trash path at once. ``stimela-ninja clean --cache``
preserves this lock inode along with the journal and manifest lock domains.

Scientific-workspace ownership is deliberately coarser than the per-step
access ordering: one workflow that declares any filesystem write owns the
canonical workspace from before its first local step or ``sbatch`` call until
local completion or terminal detached finalization. Independent steps inside
that workflow still run concurrently, and different canonical workspaces do
not conflict. Resolving the workspace before naming
``.shinobi/workspace-owner.json`` makes symlink/relative spellings of one
workspace share the same authority. Bind-mount aliases cannot be discovered
portably. Shinobi derives the ownership authority from every statically known
canonical write target (MUTABLE inputs, ``write_path`` destinations and path
outputs) rather than from the launch directory. Two launches from different
workdirs that point at the same absolute or symlink-aliased dataset therefore
converge on one owner. Several targets use their common parent; a filesystem
root is refused as too broad to be a safe authority. Claims also record
resolved access paths, so overlapping
claims rooted at nested authorities conflict. The short transaction lock on
the ownership record is never held while a tool runs.

Every claim is also entered in one shared access registry (by default
``~/.shinobi/workspace-owners.json``; override with
``SHINOBI_OWNERSHIP_REGISTRY``). The registry stores the complete canonical
access set and permits disjoint workflows, but rejects any overlap where at
least one side writes. This single rendezvous makes exclusion independent of
which nested authority was acquired first and catches a workflow that writes
one tree while reading another workflow's mutation target. For detached use,
the resolved registry path is frozen in ``execution.json`` and must be on
shared storage whose distributed locks have passed the same physical storage
probe required for other shared metadata.

Detached ownership persists while jobs are queued, between allocations and
after the submitting client exits. A Slurm requeue derives a fresh attempt
UUID from the immutable planned UUID and ``SLURM_RESTART_COUNT``, publishing
that generation before execution. Downstream workers and finalization select
the newest published generation, so a started/final record from an earlier
invocation cannot validate the retry. No elapsed-time timeout steals an owner.

Use ``stimela-ninja workspace inspect --workdir PATH`` for a read-only report and
``stimela-ninja workspace reconcile --workdir PATH`` to release only an owner proven
dead by its local liveness lock or terminal Slurm accounting. A run whose
steps another engine starts is released by its finalizer alone (see
:ref:`offload-commands`). Missing or
unavailable evidence is reported as uncertain and is not released. If even one
planned job lacks a durable accepted-job record, the submission is likewise
uncertain even when every recorded job is terminal: the submitter may have
crashed after ``sbatch`` accepted the omitted job. After inspecting such a
workflow and cancelling any remaining scheduler work, an operator may use
``stimela-ninja workspace release --workdir PATH --workflow-id UUID --force``. The exact workflow
identity must still match: force never releases a newer owner. The immutable
ownership format may contain several compatible read-only workflows. In that
case the unqualified report is deliberately uncertain; use ``--workflow-id
UUID`` with ``workspace inspect`` or ``workspace reconcile`` to inspect or
release one proven-dead reader while its siblings remain claimed. Metadata
release removes the authority record before the shared registry entry and
restores it if registry cleanup fails, so a retry remains exact and
fail-closed. The immutable
execution plan says whether ownership is required and records its canonical
access set; submitted workers require the matching ``ownership.json`` and
active owner before every allocation touches data. A missing marker and an old
queued job after operator release both fail closed. This
storage ownership is separate from cache/snapshot metadata synchronization.

Before its first ``sbatch`` call, and before it takes workspace ownership,
submission publishes a pointer at ``<workspace>/.shinobi/<workflow-id>/handle.json``
(engine ``slurm-worker``, recording the workflow id, recipe and absolute
submission directory), so ``stimela-ninja runs`` lists the submission even if the
submitting process dies part-way. If the pointer cannot be published, or
ownership cannot be acquired, the one-shot submission claim and the pointer
are withdrawn and nothing is submitted. A later failure before any ``sbatch``
ran, including one because the host has no ``sbatch``, withdraws both too, so
the workflow can be submitted again, unless workspace ownership is held: that
lease is not released automatically, and the pointer stays because its status
names the owning workspace and the release command. Once an ``sbatch`` has run
both always stay. A submission root of
``<workspace>/.shinobi`` itself is refused, since the submission's own
``handle.json`` would then be the pointer. Submission then writes one
immutable job-id record immediately after every successful ``sbatch`` call
and writes the submission's ``handle.json`` even when a later submission
fails. This makes accepted jobs recoverable and discoverable after a partial
handoff. Scientific jobs use ``afterok`` dependencies and ask
Slurm to terminate impossible dependencies. An ``afterany`` finalizer reads
the durable job/attempt records, queries accounting, and writes steps in
declaration order. A missing final worker record is ``unknown`` even when
Slurm says ``COMPLETED``; scheduler state never manufactures success. Cancelled
jobs are reported separately from missing/unknown attempts. An early
finalization while work is still active is only a volatile observation and does
not publish ``finalization.json``. Once all jobs are terminal, finalization is
written once; a successful workflow additionally publishes ``manifest.json``.
Repeating finalization returns that stable record without depending on later
``sacct`` availability.

.. _offload-commands:

Running the steps with another engine
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``export_command_graph`` returns the same frozen DAG as data, for an engine
other than Slurm's own dependency chain to run, such as one that already holds
an allocation. It prepares the submission exactly as ``prepare_worker_slurm``
does, inferred ordering included, but writes no scripts and calls no
scheduler. Given a ``recipe``, its ``inputs``, an ``AppConfig`` named
``config`` and the ``workspace`` as a ``Path``::

    from pathlib import Path

    from shinobi.offload import export_command_graph
    from shinobi.offload.bundle import freeze_recipe

    bundle = freeze_recipe(recipe, inputs, config=config, workspace=workspace)
    graph = export_command_graph(
        bundle,
        submission_root=workspace / ".shinobi" / "submissions",
        worker_python=Path("/data/worker-env/bin/python"),
    )
    for step in graph.steps:      # in topological order
        print(step.name, step.argv, step.depends_on, step.resources)
    print(graph.finalizer.argv)

The graph is also written to ``<submission>/commands.json``, so an engine can
run it without importing Shinobi:

.. code-block:: json

    {
      "schema_version": 1,
      "workflow_id": "<uuid>",
      "recipe": "pipe",
      "workspace": "/data/project",
      "submission": "<submission>",
      "steps": [
        {
          "name": "copy",
          "argv": ["env", "PYTHONPATH=<submission>/worker-src", "/data/worker-env/bin/python",
                   "-m", "shinobi.offload.worker", "run", "--submission", "<submission>",
                   "--step", "copy", "--attempt-id", "<uuid>"],
          "depends_on": ["write"],
          "access_reasons": [],
          "resources": {"cpus": 4.0, "memory": 8000000000}
        }
      ],
      "finalizer": {
        "name": "finalize",
        "argv": ["env", "PYTHONPATH=<submission>/worker-src", "/data/worker-env/bin/python",
                 "-m", "shinobi.offload.worker", "finalize", "--submission", "<submission>"],
        "depends_on": ["write", "copy"],
        "access_reasons": [],
        "resources": null
      }
    }

``resources`` is the step's declared footprint: ``cpus`` is a number or
``"all"``, ``memory`` is in bytes, and either may be ``null``.
``access_reasons`` says why ``depends_on`` names a step the recipe does not
wire, such as one that rewrites this step's input in place.

The engine must:

#. Run each ``argv`` as it stands, in exec form and never through a shell, on
   nodes that mount the workspace, submission, cache, ownership registry and
   worker environment at the same absolute paths. The environment is
   inherited. Any working directory will do, except one holding its own
   ``shinobi`` or ``dosho`` package, which Python would import instead.
#. Start a step only once every command in its ``depends_on`` has exited 0.
   Steps that do not depend on each other may run at the same time.
#. Not retry. Each step executes at most once per export. Exit status 0 means
   that its result is committed, so repeating a committed step exits 0 without
   running it; repeating one that failed or was interrupted is refused.
#. Run ``finalizer.argv`` once every step command has exited or will not be
   started, whatever failed, and no helper process that the run lock cannot show
   is left (see the limits below). It exits 0 only if every step committed.

A step command refuses to run, and records nothing, while one of its
dependencies has no committed result, so an engine that starts it too early can
start it again. That does not replace waiting for the dependency's command to
exit.

If the recipe declares any write, the export takes workspace ownership before it
returns, and only the finalizer gives it back. Every step command, and the tool
it starts, holds a shared lock on ``<submission>/run.lock`` until it ends; the
finalizer settles the run only while it holds that lock exclusively. The lock
shows on every node that no step command or tool is alive, even after the engine
itself was killed, and once ``finalization.json`` is published under it no step
command will start. The run is settled exactly when that file exists:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - What happened
     - What the finalizer does
   * - Every step committed
     - Writes ``manifest.json``, releases ownership and exits 0.
   * - A step failed
     - Records it as ``failed`` and the steps never started as ``cancelled``;
       releases ownership, writes no manifest and exits 1.
   * - The engine died, and its step commands with it
     - Records an interrupted step as ``unknown``, and otherwise as above.
   * - A step command, or a process that inherited its lock, is still running
     - Changes nothing, says so and exits 1. Run it again later.
   * - A Docker or Podman step was interrupted, and its container was not seen
       to stop
     - Changes nothing, names the step and exits 1. See the limits below.
   * - It ran before the engine was done
     - Ends the run: later step commands refuse to start.

To retry after a failure, finalize, then freeze and export the recipe again.
With caching enabled the new run skips the steps whose results are still valid.
If a worker hangs, or its storage is lost, the run cannot be settled, and
``stimela-ninja workspace release --force`` is the way out, as for a Slurm run.

A step command stopped with SIGTERM, SIGHUP or SIGINT stops its tool before it
exits; if the tool will not stop, the command logs that. SIGKILL gives it no
chance to, and the tool has its own session, so killing the command's process
group does not reach the tool either. A tool that is left running keeps the run
open until it ends, and so does a helper process it leaves behind, if that
inherited the lock.

Some limits follow from the evidence being a lock held by these processes:

- A Docker or Podman container is started by its daemon or monitor, not by the
  step command, and does not hold the lock. If such a step was started but has
  no result, the finalizer therefore refuses to settle a run that owns its
  workspace. Check that the container is gone on the node that ran it, run the
  ``stimela-ninja workspace release --force`` command that the finalizer prints, then
  run the finalizer again; it records the step as ``unknown``.
- A helper process started without its parent's open files does not hold the
  lock. Python's ``subprocess`` starts every process that way by default, and a
  Python step that runs inside the step command itself (native backend, no venv
  or image) never passes the lock on. Such a helper is covered only while the
  tool or step that started it runs. If one may be left running, above all after a step was
  killed, the engine must see that it has ended before it runs the finalizer.
- The submission must be on storage whose locks exclude across nodes, which is
  what the M2 probe below establishes. A node cut off from such storage for long
  enough loses its locks while its processes still run.

Strict ``MeasurementSetV2`` and FITS contracts are refused before anything is
staged. Settling them relies on the scheduler's evidence of when each job ended
and on requeue fences that a bare command does not have. Submit such a recipe
through the Slurm worker route, or declare the dataset as a plain path with
``Mutability.MUTABLE`` or ``Mutability.IMMUTABLE``. Steps are still ordered by
how they use a plain path, and the workspace is still claimed, but the dataset
is neither observed nor recovered: a write that fails part-way is not rolled
back when the run settles.

``stimela-ninja runs``, ``stimela-ninja status`` and ``stimela-ninja workspace inspect`` show such a run
(engine ``worker``) from its records and its run lock, without asking any
scheduler. Between steps, and when the engine has died, the state is
``UNKNOWN`` with the finalize command: only the engine knows whether it will
start another step. ``stimela-ninja workspace reconcile`` never releases the run.
``stimela-ninja logs`` has nothing to show. A tool's output, trimmed as everywhere in
Shinobi, is in its step's record,
``<submission>/attempts/<attempt-id>/final.json``; the engine sees only Shinobi's
own messages, which name that record when a step fails. ``stimela-ninja workspace
inspect`` reports the owner's kind as ``slurm``, as for every detached run, and
when the engine runs inside a Slurm allocation the attempt records carry that
allocation's job id.

Supported deployment workflow
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Support is conditional on the storage and runtime being proved at the site;
it is not a claim that every NFS-like mount has the required semantics. Before
running scientific data, an operator must:

#. Mount the workspace, submission root, cache, snapshot store, ownership
   registry, container images, worker environment and tool venvs at the same
   absolute paths on the submission host and every selected compute node.
#. Run ``tests/slurm_physical/run_m2.py`` against that exact shared mount.
   The probe must demonstrate cross-node OFD-lock exclusion and lossless
   concurrent cache/journal transactions in every holder direction. Its
   ``check`` command writes the site qualification; retain that file on the
   qualified mount and pass it as ``--dataset-storage-qualification`` for
   strict dataset submissions.
#. Provision the worker environment on the login host, either with
   ``provision_worker_venv`` from the project's locked dependencies or by
   installing a fixed interpreter at the absolute path passed to
   ``--worker-python``. Compute allocations never install dependencies.
#. Provision every declared tool venv separately and verify that its Python and
   installed packages work on each eligible node. A missing or unreadable tool
   venv is a preparation error; a worker pystep never falls back in-process.
   A venv distribution digest provides version parity, not an OS/binary pin,
   so a manifest containing one remains unpinned.
#. Pre-stage immutable ``.sif`` images where compute nodes cannot pull them.
   Submission resolves and records their content digest before any ``sbatch``.
   Image pysteps may use ``ctx.import_callable`` and ``ctx.import_module`` for
   environment-only packages such as ``casatasks``; local helpers reached by
   literal imports are captured from ``--code-root``. Name dynamic local
   helpers explicitly with ``include_modules`` when using the Python API.

Then compile and detach from a shared checkout, for example::

  export SHINOBI_OWNERSHIP_REGISTRY=/data/project/.shinobi/workspace-owners.json
  stimela-ninja compile recipe.py:pipeline --worker --submit --cache \
      --workdir /data/project \
      --submission-root /data/project/.shinobi/submissions \
      --cache-dir /data/project/.shinobi/cache \
      --worker-python /data/envs/shinobi-worker/bin/python \
      --code-root /data/src

The resulting handle is sufficient after the submitting shell exits. Use
``stimela-ninja status wf:<first eight>`` (the ``track:`` line the command prints),
the pointer or the submission directory for a fresh view, and
``stimela-ninja logs`` to read the jobs' logs from ``logs/`` in the submission
directory. Status is observational: it reads ``submission.json``,
``execution.json``, the job and finalizer records and ``finalization.json``,
checks that each belongs to the workflow, and never finalizes, releases
ownership or writes anything. The workflow is ``FINISHED`` only once
``finalization.json`` is published, which needs no scheduler query; until
then it is ``RUNNING`` while any job or the finalizer is queued or running,
and otherwise ``UNKNOWN`` with a hint: an incomplete submission to inspect
with ``squeue``/``sacct`` and ``stimela-ninja workspace inspect``, a job for which
Slurm reports no recognised terminal state, or the exact staged finalize
command to run. A record that does not belong to the workflow, is not a
regular file (a symlink included) or is implausibly large makes the state
``UNKNOWN``.

The pointer is readable under the submitter's umask, as launch handles are,
so other users of a shared workspace see the run in ``stimela-ninja runs``. The
submission's own records stay readable by their owner only, so for anyone
else the run is listed as ``UNKNOWN``, with a detail saying that the records
are not readable, and ``stimela-ninja logs`` cannot follow it.

Submissions made before pointers existed have no ``wf:`` row; give their
submission directory or its ``handle.json`` to ``stimela-ninja status`` instead.

The detached ``afterany`` finalizer writes ``finalization.json`` and, only when every immutable attempt
record committed, ``manifest.json``. Re-running finalization is idempotent. A
missing result remains ``unknown`` even if Slurm reports ``COMPLETED``.

With caching enabled, an unchanged submission consumes allocations but skips
valid work inside them. A parameter, captured-code, image or tool-environment
change invalidates that step and only its data dependants. Deleted products
invalidate their producer. Mutation-declaring steps additionally use the
shared snapshot journal: a killed or requeued allocation restores the named
predecessor state before retrying, while a committed attempt survives an
interrupted cache update or final cleanup. Inspect ownership with
``stimela-ninja workspace inspect --workdir PATH``. Reconcile only when Slurm and the
durable job records prove the owner dead; uncertainty is deliberately not
permission to release it.

The initial supported boundary is a declared flat DAG of binary cabs and
image-backed or pre-provisioned venv-backed ``@pystep`` computations on shared
storage. It excludes node-local staging, dynamically sized scatter, nested
recipes and arbitrary ``@step`` orchestration functions. Those recipes remain
valid for local execution or ``stimela-ninja run --remote``; they are not silently
weakened for worker offload.

``tests/slurm_physical/run_m3.py`` is the release gate for this workflow. It
must pass from a fresh checker process after the M2 storage probe on any mount
claimed as supported. It exercises a native/image/venv mutation chain on
different nodes, overlapping independent commits, selective cache
invalidation, missing products and environments, immutable staged source, a
cancelled finalizer, representative pre-/post-oracle crashes, and real Slurm
requeues of both pystep modes. The ordinary test suite exhaustively injects the
remaining S1--S5 publication boundaries; the physical gate verifies that the
same recovery protocol works through the scheduler, subprocess/container
boundaries and the site's actual shared filesystem.

Strict ``MeasurementSetV2`` execution has an additional gate:
``tests/slurm_physical/run_m4_msv2.py`` creates, reads and writes a real
Casacore MS across compute nodes, then kills a writer before its immutable
oracle and requires detached-finalizer rollback before ownership release.
Run it after the M2 storage probe with the ``measurement-set`` development
dependencies available in the shared worker/tool environment.

A read-only MS source can be a sibling of the launch workspace when its explicit
``DatasetAccess`` sets ``external_read=True``. Its physical closure must fit
inside that exact canonical MS root, and the source must still lie inside the
qualified shared-storage tree. Ordinary scalar report outputs can accompany
that read when their explicit ``write_path`` input fixes the same-name output
destination before submission. Workers reconstruct these field-local
reservations from the immutable original bundle inputs and refuse redirected
inputs or returned outputs before success publication. See
:doc:`concepts/datasets` for the declarations and confinement rules.

When a recipe can be offloaded
------------------------------

Offloading requires that the whole recipe be statically knowable -- the
compiler must be able to determine every job and every dependency without
running any Python. A recipe using the ``stimela-ninja compile`` argv path is
eligible only when:

* it has **no orchestration functions** (nothing whose behaviour depends on
  live Python control flow),
* every step is a ``binary``-flavour ``Cab``,
* any **MUTABLE input is a path** (see below), and
* only **paths** cross between steps (an output wired into a later input must be
  a filesystem path knowable at compile time, not a wrangler-derived value).

Anything relying on live Python is rejected with an explanation. That is not
the end of the road for a cluster: see :ref:`offload-remote` below, which runs
any recipe on a remote host and has none of these restrictions.

The shared-storage ``stimela-ninja compile --worker --submit`` path admits a wider but
still declared subset: binary cabs plus image-backed or pre-provisioned
venv-backed ``@pystep`` nodes with explicitly bundled, transportable source and
typed data. It retains declared loops, but rejects arbitrary orchestration
functions, nested recipes and scatter. Ordinary non-path outputs may cross
between worker steps through committed attempt records. Every filesystem write
target must remain statically resolvable so submission can freeze a complete
ownership access set and derive the same mutation ordering as the argv
compiler. This includes ``MUTABLE`` inputs, same-named path inputs/outputs,
``write_path`` destinations, path outputs and templated harvest/scratch roots;
an unresolved declaration is refused before any job is submitted.

.. _offload-remote:

The other path: ``stimela-ninja run --remote``
----------------------------------------------

``stimela-ninja compile`` is not the only way onto a cluster, and it is the more
demanding one. ``stimela-ninja run TARGET --remote user@host:/path`` rsyncs the target
and its cab dependencies to one host, starts ``stimela-ninja run`` there detached, and
gives you a handle to poll -- no scheduler in between.

Explicit global ``--backend`` and ``--log-*`` overrides are placed before
``run`` on that remote command line. Unspecified settings still come from the
remote host's own configuration. ``--config`` is refused with ``--remote``:
its path identifies a local file, and this transport does not sync config
files implicitly.

The path may be relative, in which case it means what it would mean to
``rsync`` or ``ssh``: relative to the remote login shell's working directory.
It is resolved to an absolute path once, from that shell's own ``$PWD``, before
anything is built from it -- the provisioning script ``cd``\ s, so a path left
relative would be resolved a second time against the directory it had just
entered.

Which to reach for:

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * -
     - ``stimela-ninja compile --submit``
     - ``stimela-ninja run --remote``
   * - Runs on
     - Many nodes, as a scheduler-managed DAG
     - One host, start to finish
   * - Recipe must be
     - Purely declarative (see above)
     - Anything ``stimela-ninja run`` can run
   * - Steps are ordered by
     - Slurm ``afterok`` dependencies
     - stimela-ninja's own scheduler, on that host

So a recipe with orchestration functions -- the kind offload rejects -- is
still perfectly runnable on the cluster's big-memory node over ``--remote``.
The cost is that one process babysits the whole pipeline there, which is
precisely what ``compile`` exists to avoid for long multi-node runs.

The environment on the far side
-------------------------------

Both paths need a Python environment on the remote host, and neither
inherits yours. ``--remote`` can build one:

.. code-block:: console

    $ stimela-ninja run myrecipe.py:selfcal --remote user@cluster:/scratch/run1 \
        --venv sync --venv-package 'caracal==2.0.1'

``--venv sync`` provisions with ``uv``, installing uv itself first if the host
has none. The environment is named by a hash of what was asked for plus the
host's architecture, libc and Python, so it is built once and reused by every
later launch, and two different hosts sharing one ``/scratch`` cannot activate
each other's. See :ref:`the --venv options <cli-remote>` for the full flag set.

Two things specific to clusters:

* **Provision from a login node.** Compute nodes commonly have no route to
  PyPI, and ``sync`` needs one. Run ``--venv sync`` once where there is egress;
  every subsequent launch can use the default ``--venv use``, which needs no
  network and never writes to the remote.
* **Provisioning executes build backends** for any source distribution
  involved, under your account. That is a real difference from a container
  image, which executes nothing when it is pulled.
* **Pre-release source builds:** When running an unpublished development
  version (such as ``1.0.0.dev0``) without a project lockfile, default
  ``--venv sync`` cannot resolve ``stimela-ninja==<dev-version>`` from PyPI.
  Supply an explicit matching wheel or source reference with
  ``--venv-package`` (for example,
  ``--venv-package 'stimela-ninja @ git+https://github.com/shinobi-dosho/stimela-ninja.git@<ref>'``
  or a remote wheel path). ``launch_remote`` verifies that the launcher
  executable resolves in the target environment before detaching or writing a
  handle.

``stimela-ninja compile`` has no equivalent: its jobs run whatever ``sbatch`` finds on
the node, so a container runtime (``--container-runtime``) is the reproducible
option there.

.. _offload-mutation-ordering:

In-place mutation is offloadable
--------------------------------

Self-cal pipelines rewrite one Measurement Set in place: ``flag``,
``gaincal`` and ``applycal`` each take the same MS as a plain input and
modify it. Nothing wires them together, so the declared graph sees three
*independent* steps -- run locally that is harmless, because the default
``max_workers: 1`` executes them in declaration order anyway, but handed to
a cluster as an unordered DAG they would run concurrently against the same
files.

``stimela-ninja compile`` therefore derives the missing edges itself. As it resolves
each step it records its schema-declared path accesses. A path is written when
the input is ``MUTABLE``, when the same path field appears on both the input
and output models, when ``ParamMeta.write_path`` marks it as a destination, or
when it is a statically resolvable path output. This shared ``Scope`` analysis
also covers image-backed and venv-backed pysteps: their default Python
``IMMUTABLE`` policy means the input object is copied, not that the filesystem
path is read-only. Any two steps sharing a path are ordered when **at least
one** writes it:

* mutate-then-mutate -- the second waits for the first;
* mutate-then-read -- a reader sees the finished result;
* read-then-mutate -- the writer waits for readers of the old contents.

Two steps that only *read* the same path are left parallel, which is the
whole point of offloading them.

The same planner understands :doc:`concepts/datasets` access contracts.  It
compares canonical physical closure resources rather than only the spelling
of the MS root, so an alias, a parent-versus-subtable spelling, or two roots
sharing an external subtable are ordered consistently in local, dry-run and
Slurm planning.  The compiled job records retain deterministic reasons such
as ``write-after-read: observation.ms, MAIN.FLAG``.  Columns remain
provenance detail: different columns do not authorize parallel writers yet.
The argv compiler retains a planning-only marker for strict datasets. A
worker bundle also carries a preparation marker, but
``prepare_worker_slurm`` replaces it with an executable versioned lifecycle
plan only after validating the contained closure, shared identity mapping,
tool routes, cache/recovery policy and ownership access set. A planned
``create`` root can feed downstream readers without being materialized during
compilation, while an existing ``create`` target is refused rather than
treated as an implicit replacement.

Because this works on **resolved values**, it does not care how each step
spells the path. A step wiring the MS from a recipe input and a step naming
the same file as a literal are recognised as touching one file, as are
``./obs.ms`` and ``/data/obs.ms``, a path neither step mentions because both
take a schema default, and ``/data/obs.ms`` versus ``/data/obs.ms/CORRECTED``
-- a Measurement Set is a directory, so containment counts.

Relative paths are anchored to the workflow's declared workdir/workspace
before canonicalisation, rather than to the compiler process's current
directory.

A MUTABLE input that is *not* a path is still refused: that is a live Python
object, and no shared filesystem can carry one across a node boundary.

.. warning::

   Canonicalisation is ``Path.resolve()``, and it runs on the machine where
   ``stimela-ninja compile`` runs. Two steps reaching one MS by paths that are only
   equal *on the compute node* are therefore not recognised as sharing it,
   and no ordering edge is emitted. In practice that means a cluster where
   the submitting host and the compute nodes disagree about the filesystem:
   ``/scratch`` against ``/mnt/scratch`` under a different automount layout,
   or a symlink that resolves one way on the login node and another way on
   the node that runs the job.

   The container boundary is *not* affected -- every container backend
   identity-mounts (``-v {d}:{d}`` or ``--bind {d}:{d}``), so a
   container-side path equals its host-side path by construction and
   comparison holds straight through.

   Closing the cross-node case needs a canonical naming the cluster itself
   agrees to, which shinobi cannot derive. Until then: give steps that share
   an MS the same spelling of its path, and prefer paths that resolve
   identically on both sides.

A :ref:`declared loop <declared-loops>` satisfies all of this: unrolling
leaves a plain dependency chain of ``Cab`` steps, and its convergence test
becomes a guard at the top of each job's script --

.. code-block:: bash

    if [ -e /scratch/converged.flag ]; then
      exit 0
    fi

-- so an iteration that runs after the loop has converged exits successfully
without doing any work, satisfying the ``afterok`` dependency so the rest of
the chain proceeds. It needs to create nothing on the way out: every path a
loop carries resolves to the same name in every iteration. A body that instead
names its outputs *per cycle* is not statically knowable and is rejected, like
anything else the compiler cannot resolve.

A minimal offloadable recipe
----------------------------

This mirrors ``examples/offload_demo.py``: two steps wired by a single
filesystem path -- ``make`` touches a file, ``use`` reads it.

.. code-block:: python

    from pathlib import Path

    from pydantic import BaseModel

    from shinobi.steps import Cab, InputRef, OutputRef, ParamMeta, Recipe, StepRef


    class PipeInputs(BaseModel):
        target: Path = Path("made.ms")


    class TouchInputs(BaseModel):
        out: Path


    class PathOutputs(BaseModel):
        out: Path | None = None


    class CatInputs(BaseModel):
        f: Path | None = None


    class OkOutputs(BaseModel):
        ok: bool = True


    make = Cab(name="make", command="/bin/touch", inputs_model=TouchInputs,
               outputs_model=PathOutputs, field_meta={"out": ParamMeta(positional=True)})
    use = Cab(name="use", command="/bin/cat", inputs_model=CatInputs,
              outputs_model=OkOutputs, field_meta={"f": ParamMeta(positional=True)})

    pipe = Recipe(
        name="pipe",
        inputs_model=PipeInputs,
        outputs_model=OkOutputs,
        steps=[
            StepRef(name="make", step=make, wiring={"out": InputRef(field="target")}),
            StepRef(name="use", step=use, wiring={"f": OutputRef(step="make", field="out")}),
        ],
        output_wiring={"ok": OutputRef(step="use", field="ok")},
    )

Because the only thing crossing between steps is a path (``make``'s ``out``
output is a passthrough of its ``out`` input, so it is known statically), the
recipe is offload-eligible.

Compile it
----------

Preview the compiled Slurm workflow without submitting anything -- no cluster
needed:

.. code-block:: console

    $ stimela-ninja compile myrecipe.py:pipe --target /scratch/made.ms --container-runtime none

This prints two ``sbatch`` scripts linked by ``--dependency=afterok``: ``make``
first, then ``use`` once ``make`` succeeds.

Or run the same recipe locally instead, driven in-process:

.. code-block:: console

    $ stimela-ninja run myrecipe.py:pipe --target /tmp/made.ms

Submit and detach
-----------------

Add ``--submit`` to hand the workflow to a real Slurm cluster and detach. A
new handle file is written under ``<workdir>/.shinobi/<launch-id>/handle.json``,
and the jobs' Slurm logs go to the same directory (see :ref:`run-handles`):

.. code-block:: console

    $ stimela-ninja compile myrecipe.py:pipe --target /scratch/made.ms \
        --container-runtime none --submit

Check on it later
-----------------

``stimela-ninja status`` queries the engine fresh from the handle -- there is no
persistent process to keep alive. Give it the handle path, the launch id (or
a prefix of it) or the recipe name:

.. code-block:: console

    $ stimela-ninja status pipe

For a plain submission it prints each job's Slurm state, from one batched
``sacct`` query plus one ``squeue`` for jobs accounting does not list yet; a
job neither command knows is ``UNKNOWN``, never finished. The commands run
locally, so check from a host where ``sacct`` and ``squeue`` work.

``stimela-ninja runs`` does the same for *every* launch this workspace has made,
including mixed and worker submissions, in one table, and
``stimela-ninja logs <name-or-id> --follow`` streams a ``--remote`` run's output, or a
mixed or worker submission's shared-filesystem logs, until it finishes. Both
reconstruct state the same way and keep nothing running locally. See
:ref:`cli-runs` and :ref:`cli-logs`.

``stimela-ninja cancel <id>`` stops a ``--remote`` run; see :ref:`cli-cancel`. It does
not cancel the jobs of a detached Slurm submission: use ``scancel`` for those.

.. _run-handles:

Run handles
^^^^^^^^^^^

Each ``stimela-ninja run --remote`` and plain ``stimela-ninja compile --submit`` mints a new
launch id (a UUID4) and publishes its handle at
``<workdir>/.shinobi/<launch-id>/handle.json`` without replacing any existing
file. Relaunching the same target therefore leaves the earlier handle, and the
record of a run that may still be going, in place. A plain Slurm launch writes
its job logs into that directory too, and a ``--remote`` run's remote log and
exit files carry the id's first eight characters
(``stimela-ninja-run-<ts>-<id8>.log``), so two launches in the same second never share
a file.

A handle goes through the same no-replace publication as worker records -- an
fsynced temporary hard-linked into place -- but syncs only the directories
created for the launch and its own launch directory, never the workspace's
ancestors (a ``0711`` home directory cannot be opened for an fsync). A plain
``--submit`` creates and syncs the launch directory before its first ``sbatch``,
since its jobs write their logs there; the handle published after submission
then syncs the launch directory again. Where hard links are unavailable the
handle is created exclusively instead. If the sync after the link
fails, the launch reports that its handle was written but may not be durable;
the handle is then visible and is never overwritten.

A handle is JSON with ``schema_version: 2``, ``launch_id``, ``name`` (the
recipe name for Slurm, ``<file stem>.<target>`` for ``--remote``) and
``launched_at``, beside each engine's own fields, which are unchanged so an
older ``stimela-ninja status <path>`` still reads them:

.. code-block:: json

    {"schema_version": 2, "engine": "slurm", "launch_id": "0b7c2f1e-5d8a-4c1b-9e3f-2a6d4b8c1e07",
     "name": "pipe", "launched_at": 1765360000.1, "recipe": "pipe",
     "jobs": {"make": "101", "use": "102"}, "workdir": "/scratch"}

A ``--remote`` handle also records ``wrapper_version``, which says the run was
launched in a way ``stimela-ninja cancel`` can verify. A handle without it, or with 0,
is refused by ``stimela-ninja cancel`` and otherwise read as before, so
``schema_version`` stays 2. Such a run's exit file holds one line,
``<exit status> <launch id>``, followed by ``signalled`` if the run was sent
SIGTERM before it ended. An exit file that holds anything else is not taken for
this run's. ``stimela-ninja cancel`` refuses it; ``stimela-ninja status``, ``stimela-ninja runs`` and
``stimela-ninja logs`` ignore it, so the run is ``RUNNING`` if its process is there and
``UNKNOWN`` if not.
An older ``stimela-ninja`` still reads the status, but not when the run ended.

``stimela-ninja status`` and ``stimela-ninja logs`` resolve a run reference -- typically
something ``stimela-ninja runs`` listed -- in this order:

1. the path of an existing handle file or launch directory (including a worker
   submission directory, whose own ``handle.json`` is read);
2. an exact launch id;
3. an exact mixed- or worker-submission workflow id;
4. an exact name, choosing the newest launch;
5. a prefix of at least four characters that matches exactly one launch id or
   workflow id.

An exact name therefore wins over an id prefix that happens to spell it.
``wf:<id>``, the form ``stimela-ninja runs`` shows for a mixed or worker submission, is matched
against workflow ids only, exactly or by a prefix of at least four characters.
A prefix matching several launches is refused with the candidates listed as
``stimela-ninja runs`` shows them: a launch id by its first eight characters, a
workflow id as ``wf:<first eight>``. "Newest" is the latest
recorded launch time, which has sub-second precision; equal launch times fall
back to publication order (the handle file's modification time), then to the
id.

``stimela-ninja cancel`` resolves references in the same order but refuses a name that
several launches share, or that also spells the start of another launch's id
(see :ref:`cli-cancel`).

The launch id identifies the hand-off and nothing else. It is not the dispatch
run id recorded in a run manifest, not a worker attempt id, not a mixed
submission's workflow id and not a Slurm job id, and is never reused as any of
them. A handle has a launch id only if it records one equal to its directory.

Handles written by older releases at ``.shinobi/<name>/handle.json`` are still
listed and resolved by that name, with no launch id (``-`` in ``stimela-ninja runs``),
and compete with newer launches of the same name on launch time. They are
never rewritten or moved. A mixed or worker submission's pointer at
``.shinobi/<workflow-id>/handle.json`` has a workflow id and no launch id: it
is listed under its recipe name, shown as ``wf:<first eight>`` in the ``ID``
column and as ``workflow_id`` (with ``id`` null) in ``stimela-ninja runs --json``.
The workflow id is the pointer's directory, never a launch id. A handle whose
recorded ``launch_id`` disagrees with its directory is skipped by the listing,
and so is a pointer whose recorded ``workflow_id`` is not its directory (or
not a canonical UUID); given by path, either is read under its recorded name
with no launch or workflow id. ``stimela-ninja clean --launches`` removes a pointer
but never the submission it points to.

A plain ``--submit`` creates ``.shinobi/<launch-id>/`` for its job logs before
submitting, so a submission that fails part-way may leave that directory with
logs but no handle; ``stimela-ninja clean --launches`` only removes directories that
hold a handle, so such a directory has to be removed by hand. Jobs that
``sbatch`` accepted before the failure stay queued or running but are recorded in no
handle, and the error names only the step whose ``sbatch`` call failed and
``sbatch``'s own message, not the ids already accepted; find those with
``squeue`` or ``sacct``, where each job is named after its step.

Once a run is done, remove its handle file and Slurm job logs with
``stimela-ninja clean --launches --workdir <workdir>`` (or run it from ``<workdir>``;
see :ref:`ninja-clean`) -- unlike run manifests and the step cache, this is
opt-in, since deleting a handle for a still-running detached job doesn't
stop it, but does destroy ``stimela-ninja status``'s only local record of it.

.. note::

   The Slurm compiler and step backend were verified against a real Slurm
   cluster, and ``tests/test_slurm_live.py`` keeps the offload path covered
   automatically against the throwaway cluster in ``tests/slurm_live/``. That
   cluster is single-node, so multi-node scheduling and cross-node shared
   storage are not proven by it -- check generated scripts and accounting
   behavior on your own site's scheduler. See :doc:`concepts/backends`.

Output families in workers
--------------------------

Coordinate-labelled file families and local directory bundles use the ordinary
worker dispatch and immutable result publication lifecycle. A bundle containing
family types/declarations or coordinate selections uses schema version 2;
bundles without those declarations use version 1. The codec recognizes only exact
framework family/bundle types and never bypasses checks for arbitrary model
subclasses. Coordinate-bearing produced states and recursive bundle inventories
use attempt-record version 4. Scalar and indexed-MS records use their
respective schemas.

Selections resolve after the producing dependency commits, against its saved
member table. Planning reserves the exact path when a selector uniquely fixes
a finite cab file candidate and excludes discovery matches. The consumer still
receives an observed member at execution; a missing product fails the selection.
Local ownership and worker preparation use the same selection proof. Unknown,
ambiguous, discovered and whole-family references remain runtime-dependent.
As in local planning, a validated unset optional path contributes no scratch
destination. An unknown path or an unset string template still refuses
preparation; the worker does not infer an implicit destination.
The argv compiler refuses families and selections because
it cannot preserve post-execution membership/evidence. Remote stores and
store-relative subresources remain gated. See :doc:`concepts/products`.

FITS worker contracts
---------------------

Strict FITS scalar/list accesses and typed FITS output products use detached
Slurm compute workers on qualified shared storage. Install ``fits``
in the preparation, worker and finalization environments that inspect files.
The tool's container or venv supplies its own dependencies independently.
The same persisted shared-storage qualification used for MSv2 pins the mount,
namespace and metadata guarantees; a scheduler ``COMPLETED`` state alone is
never evidence of a valid FITS result.

FITS worker plans freeze access modes and HDU selectors. Replacement-safe
container mounts expose writable parents while retaining nested read-only
inputs. READ/WRITE hazards feed the existing dependency planner. Immutable
worker attempts carry the FITS observations and exact commit evidence used by
finalization and recovery, including whole-file byte identities and complete
joint-write participant sets. Pre-oracle failure restores predecessor bytes or
CREATE absence; a committed immutable result preserves its successors.

The argv compiler remains unable to enforce these contracts. Whole-family
FITS inputs, authoritative mixed MS/FITS workflows, FITS reusable states,
nested/scattered authoritative FITS execution and unqualified namespaces remain
unsupported. Typed FITS output families are validation-only and do not grant
whole-family mutation authority. See :doc:`concepts/datasets` for container
mount refusals and :doc:`concepts/products` for member selection.

``tests/slurm_physical/run_fits.py`` exercises the physical cluster after a
fresh M2 storage qualification: creation, an Apptainer rename replacement and
reading across three nodes, then exact rollback after an injected S2 failure
and a successful retry. Post-oracle exit and a real Slurm requeue exercise
committed-result preservation and restart recovery. A fresh checker validates
durable worker records.

Cab semantics in worker bundles
-------------------------------

Bundles containing cabs use schema version 3. Each cab freezes its ordered
argument declarations, metadata, patterns, policies and Dosho schema/formatter
contract versions; restoration verifies that identity. Non-cab bundles use
the schema version required by their declarations.
Workers stage both installed Shinobi and Dosho packages, with one source digest
covering the combined tree. Locked provisioning exports include Dosho's active
validation extra through Shinobi's mandatory dependency.

Bundled local branch arrays (experimental)
------------------------------------------

``shinobi.offload.branch.prepare_branch_array`` stages a trusted module-level
recipe builder, explicit JSON arguments and a copy of the Shinobi/Dosho driver.
``submit_branch_array`` submits one Slurm array; each task calls the builder and
executes the resulting declared recipe locally. Local scatter remains local.
This is separate from the atomic-step ``RecipeBundle`` protocol and does not
silently remove its eligibility checks.

Each ``BranchCase`` supplies a name, absolute disjoint workspace, builder
``parameters`` and optional recipe ``inputs``. The caller supplies explicit
``code_roots``, a shared ``directory``, worker Python and Slurm resource options.
The initial implementation accepts local native/Apptainer execution and absolute
local image files. Scheduler and remote backends inside a branch are refused.
The captured source, driver environment and image hashes are verified before
execution. Image-selection environment settings are applied at process startup.

Each branch retains its own cache, sandbox and provenance roots. Every worker
invocation writes immutable started/finished records with a distinct attempt ID
and scheduler restart count. An interrupted invocation has no successful finish;
a retry verifies prior attempts against their immutable bundles and started
records, then reconciles only those exact local ownership claims using durable
liveness checks. Live or uncertain owners still refuse recovery. A shared
ownership registry defaults to the submission directory's parent; all submissions
that resume the same workspace must retain access to their earlier records.
The ordinary cache lifecycle then resumes completed work. Submission is
one-shot: an uncertain scheduler submission leaves its claim for inspection.
There is no automatic scheduler retry or aggregate finalizer in this first API.
Explicit ``overwrite_steps`` applies on every invocation of that case; omit it
for ordinary resume/requeue.

Recipe builders are construction boundaries
-------------------------------------------

``stimela-ninja compile`` constructs an explicit ``@recipe_builder`` target once, then
uses the same eligibility checks, placement planning and freezing as a static
recipe. A builder may declare the entire bounded DAG, but cannot defer graph
structure to workers. Its returned recipe requires no caller-supplied runtime
root inputs. Frozen workers restore the complete graph and constants; they do
not invoke the builder or reread its settings. Compilation requires the
invocation directory as ``--workdir`` so cwd-relative settings and graph paths
retain the same meaning. SSH ``run --remote`` supports static targets only.
