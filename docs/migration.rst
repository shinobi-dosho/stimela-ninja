Migrating from CARACal / Stimela 2
==================================

This guide maps CARACal worker schemas and Python modules to shinobi recipes.

**Static cab definitions load through the YAML loader.** This includes
``_include`` and ``_use`` composition (:doc:`concepts/loaders`). Check the
schema-generation and executable-flavour limits below when using cult-cargo
definitions.

**Port worker bodies to Python recipe builders.** A CARACal worker combines a
YAML configuration schema with a Python module. In Shinobi, a Python function
builds a :class:`~shinobi.Recipe`, selects its steps and declares their wiring.
Existing worker schemas can be retained. The builder handles ``enable`` flags
through ordinary Python conditions.

.. note::

   `caracal2 <https://github.com/caracal-pipeline/caracal2>`_ is the
   reference port and the most useful thing to read alongside this page. It
   keeps the CARACal worker *schemas* verbatim and rebuilds only the worker
   bodies as shinobi recipes -- which is the migration path this page
   describes, done for real across a dozen workers.

.. _migration-package-roots:

First: package-scoped ``_include`` needs ``package_roots``
----------------------------------------------------------

A schema can pull in a shared base by package name:

.. code-block:: yaml

    libs:
      _include: (caracal.schemas)caracal_base.yaml

Both loaders resolve the dotted name against an explicit mapping supplied
by the caller. Importing a package named by a config file would execute its
``__init__.py``, allowing arbitrary code execution from data (see
``SECURITY.md``). Supply the filesystem root explicitly:

.. code-block:: python

    from pathlib import Path
    from shinobi.loaders.worker_schema import load_worker_schema

    import caracal.schemas

    SCHEMA_DIR = Path(caracal.schemas.__file__).parent
    ROOTS = {"caracal": SCHEMA_DIR.parent}

    schema = load_worker_schema(SCHEMA_DIR / "transform_schema.yaml", package_roots=ROOTS)

Without it you get a ``ConfigLoadError`` naming the package and telling you
what to pass.

The caller supplies trusted package locations. Shinobi resolves names from
YAML against that mapping without importing them. One entry covers a whole tree:
``resolve_package_root`` matches the longest registered prefix and descends
the remainder as subdirectories, so ``{"caracal": ...}`` resolves
``(caracal.schemas)`` and ``(caracal.anything.else)`` alike.

The same mapping is accepted by
``shinobi.loaders.yaml_cab.load_file``/``loads``.

Two cab-level limitations to check first
----------------------------------------

Check these execution boundaries when choosing cab definitions for the port.

``dynamic_schema`` is not resolved
    A cab whose real schema comes from a Python function
    (``dynamic_schema: some.module.make_schema``) loads with a warning and
    whatever static ``inputs:``/``outputs:`` it happens to have, which may
    be **incomplete**. Real cult-cargo ``wsclean.yml``, ``cubical.yml`` and
    ``quartical.yml`` all use it. Hand-authored full ports of those three
    live in `dosho <https://github.com/shinobi-dosho/dosho>`_; prefer them
    over the cult-cargo originals.

Only ``binary`` cabs execute
    Code-carrying flavours -- ``flavour: python``, inline source -- are
    refused with ``UnsupportedFlavourError`` rather than run.
    ``msutils.copycol`` and ``bdsf.catalog`` are the ones CARACal users hit.
    dosho has native equivalents for the common cases.

Worker to Recipe, side by side
-------------------------------

Take CARACal's ``transform`` worker: split and average an MS, optionally
re-centre it, producing a new MS for downstream workers.

The configuration you write is unchanged -- shinobi loads that schema and
validates against it exactly as before:

.. code-block:: yaml

    transform:
      enable: true
      field: target
      tag: cal
      split_field:
        enable: true
        col: corrected
        time_avg: '8s'
        chan_avg: 4
      changecentre:
        enable: false

What changes is the worker body. In CARACal, ``enable:`` flags are consumed
by a worker module that appends stimela recipe steps as it walks the config.
In shinobi, they are just ``if`` statements in a function that returns a
``Recipe``:

.. code-block:: python

    import shinobi
    from shinobi import Recipe
    from dosho.cabs.casatasks import fixvis, mstransform


    def build_recipe(config) -> Recipe:
        """`config` is an instance of the schema's generated inputs model."""
        recipe = Recipe(
            name=schema.name,
            info=schema.info,
            inputs_model=schema.inputs_model,
            outputs_model=schema.outputs_model,
        )

        # The worker-level `enable:` flag is an early return, not a framework
        # concept. A disabled worker is an empty recipe.
        if not config.enable:
            return recipe

        current_ms = recipe.inputs.ms

        # Each segment's own `enable:` is an ordinary branch. The step is
        # only added to the graph when the branch is taken -- there is no
        # "declared but skipped" state to reason about.
        if config.split_field.enable:
            seg = config.split_field
            recipe.add_step(
                "split_field",
                mstransform,
                vis=current_ms,
                outputvis=produced_ms_name,
                field=recipe.inputs.field,
                datacolumn=seg.col,
                timeaverage=seg.time_avg not in ("", "0s", None),
                timebin=seg.time_avg or "0s",
                chanaverage=(seg.chan_avg or 1) > 1,
                chanbin=seg.chan_avg or 1,
            )
            current_ms = recipe.outputs.split_field.outputvis

        if config.changecentre.enable:
            recipe.add_step("changecentre", fixvis, vis=current_ms, phasecenter=config.changecentre.ra_dec)
            current_ms = recipe.outputs.changecentre.vis

        recipe.set_output("ms", current_ms)
        return recipe

The ``current_ms`` variable tracks the dataset reference after each enabled
segment. Rebinding it wires the next step to the most recently declared
producer.

A second worker: ``flag``
-------------------------

``transform`` shows the shape. ``flag`` shows what it looks like at length,
and it is the more typical case: a dozen independent flagging segments, each
with its own ``enable:``, all operating on the same MS.

The config is again unchanged:

.. code-block:: yaml

    flag:
      enable: true
      field: calibrators
      flag_autocorr:
        enable: true
      flag_quack:
        enable: true
        interval: 8.0
        mode: beg
      flag_shadow:
        enable: true
        tol: 0.0
      flag_spw:
        enable: true
        chans: '*:850~900MHz'

and every segment collapses to the same four lines:

.. code-block:: python

    if config.flag_autocorr.enable:
        recipe.add_step("flag_autocorr", flagdata, vis=current_ms, mode="manual", autocorr=True, field=selected_field, flagbackup=False)
        current_ms = recipe.outputs.flag_autocorr.vis

    if config.flag_quack.enable:
        recipe.add_step(
            "flag_quack",
            flagdata,
            vis=current_ms,
            mode="quack",
            quackinterval=config.flag_quack.interval,
            quackmode=config.flag_quack.mode,
            field=selected_field,
            flagbackup=False,
        )
        current_ms = recipe.outputs.flag_quack.vis

    if config.flag_shadow.enable:
        recipe.add_step("flag_shadow", flagdata, vis=current_ms, mode="shadow", tolerance=config.flag_shadow.tol, field=selected_field, flagbackup=False)
        current_ms = recipe.outputs.flag_shadow.vis

Each enabled segment adds a step and updates the dataset reference.
Three details preserve the worker's behaviour:

**Preserve execution order with explicit dependencies.** Thread
``current_ms`` through the enabled flagging segments to preserve their
sequence. Each step wires to the previous producer, recording the order in
the DAG.

**A segment can depend on more than its own flag.** ``flag_time`` only runs
when it was enabled *and* actually given a range:

.. code-block:: python

    if config.flag_time.enable and config.flag_time.timerange:
        ...

The builder can combine the enable flag and the validated time range in one
Python condition.

.. _migration-inplace-outputs:

**Pass the mutated MS through as an output.** ``flagdata`` flags the MS *in
place* -- but its step declares ``vis`` as an **output** as well as an input,
so each segment wires from the previous one's ``vis`` rather than all of them
naming the same file independently.

This wiring records in-place mutations as dependencies in the graph:

* the scheduler orders the segments using their dependency edges;
* ``stimela-ninja run --dryrun`` shows the chain;
* the cluster scheduler uses the same dependencies (:doc:`offloading`).

The alternative -- every segment taking ``vis=recipe.inputs.ms`` and relying
on in-place mutation -- also works locally at the default
``max_workers: 1``, and shinobi will derive the ordering for you when
compiling to Slurm. But you get a graph that *says* the steps are
independent when they are not, and you are relying on inference where you
could simply have stated the dependency.

The mapping, item by item
-------------------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - CARACal / Stimela 2
     - shinobi
   * - A worker (schema + module)
     - A function returning a :class:`~shinobi.Recipe`
   * - ``enable: true`` on a worker
     - ``if not config.enable: return recipe``
   * - ``enable: true`` on a segment
     - An ``if`` around ``recipe.add_step(...)``
   * - Alias / label propagation between steps
     - A Python variable rebound as steps are added
   * - ``_include: (pkg)file.yaml``
     - Same syntax, but see :ref:`package_roots <migration-package-roots>`
   * - ``_use: dotted.path``
     - Unchanged
   * - ``=config.x.y`` substitution
     - Not implemented; it is ordinary Python here
   * - ``dynamic_schema:``
     - Not resolved -- use a dosho port
   * - ``flavour: python`` cabs
     - Refused -- use a dosho port
   * - Worker ordering in the config file
     - Declaration order, plus real wiring edges (:doc:`concepts/recipes`)
   * - Running the pipeline
     - ``stimela-ninja run recipe.py:name`` (:doc:`cli`)

Keeping your schemas
--------------------

``load_worker_schema`` turns a scabha-dialect worker schema into Pydantic
models (:doc:`concepts/loaders`). This preserves the configuration fields,
defaults, ``choices`` and ``info`` strings, and generates CLI options from
the same definitions.

That is the incremental path, and the one caracal2 took: keep every schema,
port one worker body at a time, and leave the rest of the pipeline alone
while you do it.

What has no equivalent yet
--------------------------

* **No resume-from-step.** The opt-in cache (:doc:`concepts/config`)
  approximates it by skipping steps whose inputs are unchanged, but there is
  no ``--start-from`` flag.
* **No per-step retry/backoff** for flaky cluster jobs.
* **No aggregated run report artifact** beyond the run manifest.
* **Offload assumes a shared filesystem.** There is no data-staging story
  for clusters without one (:doc:`offloading`).
* **No automatic allocation placement for arbitrary scatters.** Explicit
  ``SlurmPlacement`` boundaries support bounded outer scatters with local
  branch DAGs; the legacy flat compiler still refuses scatter. See
  :doc:`offloading` for the supported declaration and execution limits.

.. _migration-cli-rename:

Migrating from ``ninja`` to ``stimela-ninja`` (pre-v1.0 CLI rename)
-------------------------------------------------------------------

Earlier beta releases installed the command-line entry point as ``ninja``.
Before ``v1.0.0``, the installed executable was renamed to ``stimela-ninja``
to match the distribution name and eliminate collisions with the widely
installed ``ninja`` build system.

* **No default ``ninja`` alias is installed.** Update shell scripts, Slurm
  wrappers and documentation from ``ninja <subcommand> ...`` to
  ``stimela-ninja <subcommand> ...``. All subcommands and options are
  unchanged.
* **Python imports are unchanged.** Code still imports ``shinobi``
  (``from shinobi import Recipe``).
* **Remote SSH launches.** ``stimela-ninja run --remote`` invokes
  ``stimela-ninja run`` on the remote host, checks that the launcher resolves
  before detaching, and writes ``stimela-ninja-run-<timestamp>-<id>.log`` /
  ``.exit`` files. Make sure the remote environment has a matching
  ``stimela-ninja`` release installed; when running a pre-release source build
  before ``v1.0.0`` is published, provision an explicit matching wheel or
  source reference via ``--venv sync --venv-package 'stimela-ninja @ git+https://github.com/shinobi-dosho/stimela-ninja.git@<ref>'``.
  Existing handles written by older releases (including ``ninja-run-*.log``
  files) remain readable by ``stimela-ninja status``, ``stimela-ninja runs``,
  and ``stimela-ninja logs``. Cancellation via ``stimela-ninja cancel``
  requires a handle with a verifiable ``launch_id`` and a supported
  ``wrapper_version``; handles produced by ``0.2.0b1`` lack a launch ID and
  are refused with instructions to stop the process on the host.
