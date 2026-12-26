Provenance
==========

Reusable-state precision lineage
--------------------------------

The explicit approximate MSv4 path is separate from the exact native-state
store. An exact state can have several lossless physical representations with
one native identity. A derived artifact records its exact parent native ID,
parent MSv4 logical ID, versioned precision policy and transformed MSv4
logical ID in its logical identity. Its physical record separately identifies
the exact source representation and a complete file/metadata inventory.
Recompressing the parent MSv4 without changing its logical contents cannot
change the derived logical identity. Exact materialization and rollback do
not use these approximate artifacts. See :doc:`states` for verification and
CLI operations.

Detached worker provenance
--------------------------

An M1 Slurm submission records workflow, logical-step, attempt and scheduler
job identities separately. Per-attempt records include the staged worker
source identity, pystep code identity, actual image or tool-venv provenance,
captured streams and retained sandbox location. The declaration-order
finalizer treats a missing final worker record as ``unknown`` regardless of a
``COMPLETED`` scheduler state. Only committed worker results can contribute to
the aggregate manifest; venv-backed steps remain unpinned. ``cancelled`` is a
typed scheduler-derived status distinct from ``unknown``, but neither is a
committed result.

An early finalization made while jobs are still pending or running is not
published as the canonical ``finalization.json``. Once every submitted job is
terminal, the finalizer publishes one stable declaration-order reconstruction;
later calls return it even if Slurm accounting has purged the jobs. To recover
after an interrupted submitter or finalizer, keep the submission directory,
inspect its ``handle.json`` and ``jobs/*.json``, then run finalization with the
submission's staged worker source and interpreter, as the finalizer job does::

  env PYTHONPATH=/shared/path/to/submission/worker-src /path/to/worker/python \
      -m shinobi.offload.worker finalize --submission /shared/path/to/submission

``stimela-ninja status`` prints this exact command, for the submission's own worker,
when every job is terminal but no ``finalization.json`` has been published.
A plain ``python -m shinobi.offload.worker`` would run whatever Shinobi is
installed rather than the staged, digested worker source, and is refused when
its version, Python or platform differs from the staged worker's.

If jobs remain active this reports their current state without freezing it. If
they are terminal it records the final result. A missing worker record remains
``unknown`` and must be investigated from the retained ``logs/`` and per-attempt
``sandboxes/<attempt-id>/``; rerunning finalization can never turn scheduler
``COMPLETED`` into scientific success.

Mixed allocation workers use version-7 result evidence. Each node has one shallow
observation; ordered child references reconstruct the ordinary provenance tree
without storing recursive observations inside every ancestor. Effective schemas
and diagnostic streams are immutable content-addressed artifacts. The finalizer
streams the run manifest and commits its byte digest and length in its terminal
record. ``mixed.current_manifest`` verifies that binding and all current dependency
evidence without loading the manifest or concatenating logs. Explicit full-result
reconstruction remains eager. Scheduler invocation IDs, logical node addresses,
artifact digests, cache keys and dataset-state identities remain distinct.

The offline ``python -m shinobi.offload.mixed convert-records --submission PATH``
command converts existing version-6 dependency closures to bound version-7
sidecars without altering original records. It preserves historical ownership
and validates the original source bytes on later reads; conversion requires a
host capable of loading the largest legacy record. See :doc:`../offloading` for
the storage contract, monitoring measurements and migration limits.

Provenance makes a run **reproducible**: it pins every container image to a
content digest before running, and writes a static manifest recording exactly
what ran -- resolved inputs and outputs, the backend, and the pinned image
digest of each step.

It is **opt-in and off by default**, because pinning changes how containers
execute (see :ref:`pin-then-run` below). Turn on both halves per invocation,
per call, or in config:

.. code-block:: console

    $ stimela-ninja run myrecipe.py:selfcal --ms data.ms --provenance

.. code-block:: python

    result = my_step(ms="data.ms", provenance=True)   # StepRef call

.. code-block:: yaml

    # ~/.shinobi/config.yml
    provenance:
      enabled: true
      dir: ".shinobi/runs"

The two halves are separate switches in config. ``provenance.manifest`` writes
one run manifest per top-level run, and ``provenance.pin`` digest-pins images.
Either one, when set, wins over ``enabled``; when unset, it follows it:

.. list-table::
   :header-rows: 1

   * - ``provenance`` config
     - Manifest
     - Pinning
   * - (defaults)
     - off
     - off
   * - ``enabled: true``
     - on
     - on
   * - ``manifest: true``
     - on
     - off
   * - ``enabled: true``, ``pin: false``
     - on
     - off
   * - ``enabled: true``, ``manifest: false``
     - off
     - on
   * - ``pin: true``
     - off
     - on

To record every run without changing how containers execute, write the manifest
only:

.. code-block:: yaml

    # ~/.shinobi/config.yml
    provenance:
      manifest: true

or set ``SHINOBI_PROVENANCE__MANIFEST=true`` in the environment.

``--provenance`` and ``provenance=True`` turn both on for one run, and
``--no-provenance`` and ``provenance=False`` turn both off, whatever the config
says.

.. _pin-then-run:

Pin-then-run
------------

With pinning on, a container image is resolved to its registry digest
*before* it runs, and the executed reference is rewritten to
``repo@sha256:...``. What executes is therefore exactly what the manifest
records -- a floating tag like ``:latest`` can't drift between the record and
the run.

This is a genuine behaviour change, which is why it is opt-in:

* the run executes ``repo@sha256:...`` instead of ``repo:tag``;
* it needs a registry round-trip to resolve the digest before running;
* if your local ``:latest`` differs from the registry's, the registry image
  is what runs.

With pinning **off** (the default), images run by their original tag with
no registry round-trip -- exactly as a plain container run always has.

The digest is resolved best-effort, in order:

#. a built-in, dependency-free registry API client (reads the manifest digest
   over HTTPS; uses credentials from ``~/.docker/config.json`` for private
   repositories);
#. ``skopeo inspect``, if installed;
#. ``docker buildx imagetools inspect``, for the docker/podman runtimes.

A local ``.sif`` file is content-hashed directly. An image that can't be
resolved (a local-only build, an offline host) runs **unpinned**, and the
manifest reports that honestly rather than inventing a digest.

The run manifest
----------------

One manifest is written per top-level run to ``provenance.dir``
(default ``.shinobi/runs``), named ``<name>.<utc-timestamp>.<random>.run.json``.
The random part makes every name unique, so runs of one recipe within a second
each keep their own file. Such names are in no particular order: to order runs,
use ``generated_at``. A manifest never replaces another, and appears complete
or not at all, except on a filesystem without hard links: there it is written
in place, so a reader can see it half-written, and a crash while writing can
leave an incomplete file that does not load. If it cannot be written, the run
warns and carries on.

The manifest freezes the resolved run as a tree of steps:

.. code-block:: json

    {
      "schema_version": 1,
      "shinobi_version": "0.2.0b1",
      "target": "myrecipe.py:selfcal",
      "generated_at": "2026-07-13T14:07:50Z",
      "backend": "docker",
      "returncode": 0,
      "root": {
        "name": "image",
        "kind": "cab",
        "backend": "docker",
        "image": "quay.io/stimela/wsclean:latest",
        "image_digest": "sha256:6baf435...",
        "containerized": true,
        "sandboxed": false,
        "inputs": { "ms": "data.ms", "prefix": "out" },
        "outputs": { "image": "out-MFS-image.fits" },
        "steps": []
      },
      "pinned": true
    }

Reusable Measurement Set state provenance is a separate durable record because
the immutable state store, skip cache, native mutation snapshots and run
manifest have different identities and lifetimes.  State export and
materialization write a versioned attempt whose nested closed provenance binds
the native logical state, selected MSv4/Zarr representation, mapping and schema
profiles, software stack, reconstruction sidecar, evidence coverage and exact
fidelity decision.  See :doc:`states`.  Recipes cannot consume state IDs in the
current profile, so ordinary run replay never substitutes a stored state for a
recorded path.

The state record and attempt provenance carry the same validated native
profile/model pair reported by msutils. Native v1/v1 records use their canonical
serialization; v2/v2 source content uses representation schema v3. Verification
compares the recorded pair with the preservation bundle before materialization
and requires the exact producer stack for every state.

A recipe's sub-steps appear, in declaration order, under ``steps``.

``pinned``
    ``true`` only when every step that ran *inside a container* resolved to a
    digest **and** no step ran in a venv. A containerized step that couldn't be
    pinned -- including a Slurm job running under apptainer -- makes it
    ``false``, as does any ``venv`` step. A consumer can refuse to treat a
    manifest with ``pinned: false`` as reproducible.

    A manifest written with pinning off records no image digest, so any
    containerized step makes it ``pinned: false``.

    Provenance durability is **tiered**, and ``pinned`` is a claim about
    container image digests, not cross-machine reproducibility in general:

    * ``docker`` / ``podman`` / ``apptainer`` with pinning on --
      **durable**: the exact image digest that ran is recorded and re-run.
    * ``venv`` -- a **version-parity record only**: ``venv_digest`` is a hash of
      the venv's ``name==version`` list, which is not an OS-level pin (identical
      version lists can sit on different compiled C-extensions), so a venv step
      is always reported *unpinned*.
    * ``native`` -- **no environment provenance at all**: an ``image`` is mere
      metadata, so a native step never drags ``pinned`` false, but its vacuous
      ``pinned: true`` is *not* a reproducibility guarantee.

``image_digest``
    The ``sha256:...`` that actually ran, or ``null`` when unpinned.

``venv`` / ``venv_digest``
    The virtualenv a ``venv``-backend step ran in, and a ``sha256`` of its
    ``name==version`` distribution list (recorded only with pinning on). The
    digest is informational -- a venv step is always unpinned (see ``pinned``
    above), so replaying a manifest that contains one is refused unless
    ``--allow-unpinned`` is passed, exactly like a digest-less container step.

``sandboxed``
    ``true`` when the step ran with per-step sandbox execution enabled
    (see :doc:`sandbox`), otherwise ``false``. This is recorded for
    diagnostics; it does not affect whether a manifest can be replayed.

``skipped``
    ``true`` for a :ref:`loop <declared-loops>` iteration that ran after the
    loop had already converged, so it passed the previous iteration's outputs
    through instead of doing work. This is what makes the manifest an exact
    record of how many cycles a run actually performed -- the graph, and
    ``--dryrun``, only show how many were *declared*. Distinct from
    ``cached``: nothing was looked up, and ``kind`` still reports what the
    step is.

``target``
    The CLI target string (``path/to/file.py:name`` or ``pkg.mod:name``) that
    produced the run, recorded so :ref:`stimela-ninja replay <ninja-replay>` can find
    the recipe again. ``null`` for programmatic runs (a ``StepRef`` called
    from Python) and for manifests written before the field existed.

``error``
    What a failed recipe raised, and which step ended the run (see
    :ref:`failed-run-manifests`). ``null`` for any other run, including a
    single cab that exited non-zero, and for manifests written before the
    field existed.

``stimela_version`` / ``cab_repo_commit`` are reserved and currently ``null``.

.. _failed-run-manifests:

Failed runs
~~~~~~~~~~~

A failed run is recorded too, and is recognised by its non-zero
``returncode``. A cab that exits non-zero is recorded like any other. A recipe
that fails leaves a *partial* manifest, holding the steps that produced a
result:

* the step that exited non-zero, and every step that completed, including
  those still running at the time, cached ones and skipped loop iterations;
* a nested recipe that failed, as its own partial record;
* a scattered step, as the slices that have a result, under their own index
  and with empty output lists.

Steps that never started are absent. So is a step that *raised* instead of
exiting non-zero, though ``error`` names it. A partial manifest can therefore
have no steps at all, if the only step that started raised. The recipe's
``returncode`` is the first non-zero one among the recorded steps, in
declaration order, or 1 if there is none, and its ``outputs`` hold only
declared defaults.

A partial manifest also records the recipe's ``error``:

.. code-block:: json

    "error": {
      "type": "CabRunError",
      "message": "step 'cal' in recipe 'selfcal' failed: step 'solve' in recipe 'cal' failed (returncode 1)",
      "step": ["cal", "solve"]
    }

``type`` and ``message`` are the class name and text of the exception the run
raised. ``step`` is the path of step names from the root recipe down to the
step whose failure ended the run, spelled as the ``name`` of the records under
``steps``, with a scatter slice written ``name[3]``. It is the step the
exception reports: the first failed step in declaration order, and its first
failed slice, except in a recipe with ``SlurmPlacement`` steps, where it is the
first to fail by completion. The step has no record if it raised. ``step`` is
``null`` when no step failed: every step succeeded, but the recipe's own
outputs did not validate.

``pinned`` covers only the recorded steps; replay refuses a manifest that is
missing any step (see :ref:`replay <replaying-a-run>` below).

Some failures leave no manifest at all, among them:

* an interrupted run: Ctrl-C or SIGTERM, a ``SystemExit`` that escaped a step,
  or children that could not be confirmed stopped. A step body that catches
  ``SystemExit``, say from a command-line tool's ``main()``, and raises
  another exception has failed in the ordinary way;
* a recipe whose own parameters did not validate, so that it started no
  step. A step whose wiring or scatter expansion failed has failed like one
  that raised: the manifest has no record of it, and ``error`` names it;
* a single step, rather than a recipe, that raised;
* a strict-read recipe that failed (see :doc:`datasets`).

.. _replaying-a-run:

Replaying a run
---------------

A manifest is not just a record -- it can be re-run:

.. code-block:: console

    $ stimela-ninja replay .shinobi/runs/selfcal.20260713T140750Z.9f1c2ab47d3e8650.run.json

Replay loads the manifest's ``target``, forces every containerized step's
image to the recorded ``repo@sha256:...`` (an already-pinned reference passes
through pin-then-run with no registry round-trip), and re-runs with the
recorded inputs on the recorded backend. The replay itself always pins images
and writes a fresh manifest of what it ran, whatever the config says.

What replay guarantees -- and what it refuses:

* **Declared resources are recorded, not restored.** Each step's
  ``resources`` footprint (see :doc:`recipes`) is written into the manifest,
  because a bare ``returncode -9`` months later tells you nothing while
  ``-9`` beside ``memory=200GiB`` is a diagnosis. Replay deliberately does
  *not* re-apply it: a footprint describes the machine a run happened on, not
  the run itself, so replaying elsewhere uses that machine's own declaration.
* **Unpinned manifests are refused.** A manifest with ``pinned: false``
  cannot promise the same images run again, so replay errors, naming the
  unpinned steps; ``--allow-unpinned`` proceeds anyway, running those steps
  by their original reference. A manifest written without pinning is refused
  like any other unpinned one; with ``--allow-unpinned`` the replay pins
  whatever each tag points to at replay time, which need not be the image that
  originally ran.
* **A changed recipe is an error.** Manifest steps are matched to the
  recipe's steps by name; a step that has since been removed, renamed, or
  added makes replay refuse rather than run something other than what the
  manifest froze. This also means a failed run can be replayed only if it
  recorded every step, such as a recipe whose last step exited non-zero. An
  interrupted recipe leaves no manifest to replay.
* **The source still matters.** The manifest pins images and inputs, not
  code: replay re-imports the target file, so it reproduces the original run
  only against the same checkout (the reserved ``cab_repo_commit`` field is
  where that will eventually be recorded). Orchestration functions
  (``@shinobi.step`` bodies) re-execute; any nondeterminism inside them is
  outside the manifest's guarantee.
* **Lossy inputs may not replay.** Non-serializable inputs (e.g. a MUTABLE
  field holding a live Python object) are stored in the manifest as strings;
  if they no longer validate against the recipe's inputs model, replay
  reports that rather than guessing.

``--target`` supplies the target for manifests that don't record one, and the
global ``stimela-ninja --backend`` flag overrides the recorded backend (e.g. when
replaying a Slurm run on a laptop with docker).

Cleaning up
-----------

Manifests accumulate under ``provenance.dir``. Remove them (and the step
cache) with :ref:`stimela-ninja clean <ninja-clean>`:

.. code-block:: console

    $ stimela-ninja clean --no-cache        # just the run manifests
    $ stimela-ninja clean --dry-run         # preview without deleting

Strict list mutation lineage
----------------------------

A strict ``list[MSv2]`` passthrough retains an ordered producer key per element,
including its original raw producer field and optional element index. Whole-list
wiring, scalar producer assembly, recipe reexports and cache hits preserve those
addresses. Missing keys remain positional and cannot authorize a strict write
from an unknown producer. The key's string value stays the invocation's skip
cache key; indexed upstream addresses additionally contribute to downstream
cache identity. Scalar-only cache keys and snapshot names are unchanged.

Indexed snapshot names use a separate namespace containing the full hash of
the raw field and the element index, including index zero for a singleton list.
They cannot collide with sanitized scalar field names. These names are
provenance states, not reusable dataset-state IDs, observed fingerprints or
worker attempt IDs. A same-key reexecution can require a separately frozen
physical rollback copy; its identity is not replaced by the new generation's
observation until the invocation's exact success oracle decides the outcome.

Coordinate product provenance
-----------------------------

:doc:`products` selections retain the original producing field and a typed
coordinate address, including through renamed recipe outputs and loop
pass-through. Downstream keys append this address only for coordinate
selections; scalar scientific keys contain no coordinate address. Coordinates
never reuse the strict MS list ``element_index``. Whole-family values and
bundle roots use the shared path walker for boundary fingerprints and mounts.
Family product declarations and recursive kind inventories are product-cache
evidence, independent of scientific keys, mutation snapshots and reusable
dataset-state identities.

FITS byte observations and exact recovery
-----------------------------------------

Strict FITS records use closed ``fits-lifecycle/v1`` observations and attempts,
with selected HDU layout, declared WCS diagnostics, parser version and the
whole-file ``fits-file-bytes/v1`` SHA256 identity. These are independent of
cache keys, physical snapshots, logical states and attempt identities.

Scalar and indexed file mutations freeze one exact participant set in a single
journal transaction. All predecessor and pre-run rollback copies are verified
before mutation; success snapshots successors (S1), journals heads (S2), publishes
the exact durable FITS leaf oracle (S3), updates cache (S4), then clears fences
and rollback sources (S5). Same-key reruns retain a separate frozen pre-run copy.
Before the oracle, failure restores all pre-run files or CREATE absence; after
it, successors remain committed. Unknown or incomplete oracle evidence retains
all fences and sources. Recovery requires authority over every exact writable
participant, and a later restore failure leaves the entire set fenced. A fresh
process verifies byte-profile snapshots without importing Astropy.

Writer reuse checks a trustworthy live journal generation descending from the
produced state. It does not reapply an ancestor's dimensions or table schema to
a legitimate descendant. Returned current FITS products still satisfy their
present declared contracts. Boundary reader cache identity includes full current
file bytes as well as the selected profile and HDU policy. Wired readers retain
the producing state's identity; partially wired lists hash only unwired elements.
Workflow planning and final observations revalidate the exact journal head's
historical selected-HDU contract from matching durable committed leaf evidence,
rather than imposing an ancestor selector on a later file generation. Each
executing leaf validates its own selector after predecessor restoration and
before successor publication. Missing or malformed historical evidence refuses.

For local lifecycle attempts, the transaction log is authoritative for success
evidence. An existing empty or
malformed attempt store retains recovery fences even when its materialized JSON
view is absent. A genuinely absent pre-success oracle permits exact rollback.

FITS producer generations also retain closed ``fits-commit-reference/v1``
evidence independently of the mutable cache index. Each reference binds the
intended durable attempt path and ID, step and key, canonical participant
addresses, exact successor names and whole-file identities, and the complete
invocation participant set. S2 attaches these references atomically; the exact
committed S3 leaf and its matching observations must still prove success.
Missing or contradictory reference/oracle evidence refuses. Generation-zero
boundary snapshots remain distinct from committed producers. Exact rollback
freezes and restores preceding references together with file identities,
including a same-key successor whose metadata was overwritten at S2.

The committed FITS leaf freezes the complete cache publication payload, including
scalar outputs, provenance and product inventories. A committed generation can
therefore recover a lost index entry after the S3/index gap without recreating a
CREATE target. Recovery verifies the exact reference and normal current
key/contract/product checks under the claim. The exact named producer generation can
repair its stale older-attempt same-key entry even when a trustworthy live
head legitimately descends from that producer; incompatible entries are not blindly
replaced. Internal mutation passthroughs retain legitimate ancestor reuse, while
exposed atomic outputs and recipe reexports satisfy their actual live FITS
contracts before publication.

Detached FITS workers retain the same byte and participant guarantees. Their
``fits-commit-reference/v2`` points to an exact immutable worker attempt and
binds its workflow, bundle and workspace identity. Worker attempt-record
version 5 carries FITS lifecycle evidence; execution-plan version 3 freezes
the FITS worker contract. Local references use ``fits-commit-reference/v1``;
MS and ordinary worker records use their respective schemas. Finalization
verifies the committed worker evidence before releasing ownership; a mutable
lifecycle side record or successful scheduler exit cannot substitute for the
immutable result.

Builder-origin runs
-------------------

Run manifests may include optional ``builder_origin`` metadata containing the
CLI target and validated construction arguments: the merged values from input
files and options, not the files' paths. Older manifests omit it. These
arguments are diagnostic: the builder body is trusted Python that may read
other files, such as a layout a setting names, and nothing snapshots those.
Runtime root inputs remain in ``root.inputs`` and are separate from construction
arguments. Both ordinary and placed local runs preserve this distinction.
Compilation freezes the graph itself; this diagnostic local-run metadata is
not carried into compiled worker manifests.

``stimela-ninja replay`` refuses builder-origin manifests even with a ``--target``
override, and refuses targets resolving to builders before calling their bodies.
For durable detached execution, compile a frozen bundle containing the complete
declared graph instead of expecting replay to reconstruct mutable settings.
