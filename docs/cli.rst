Command-line interface
======================

``stimela-ninja state --store DIR export|list|verify|materialize|recover`` manages
explicit reusable Measurement Set states. All accept ``--json``;
``verify``/``materialize`` accept ``--representation ID``. ``list`` reports
metadata only. See :doc:`concepts/states` for syntax, installation, identity,
ownership, fidelity and recovery contracts.

The ``stimela-ninja`` command is the primary way to run cabs and recipes. It takes
global options followed by a subcommand:

.. code-block:: console

    $ stimela-ninja [--config FILE] [--backend NAME] [--log-file NAME] [--log-dir DIR] [--log-level LEVEL] COMMAND ...

Global options
--------------

``--config FILE``
    Path to a config file (default: ``~/.shinobi/config.yml``). See
    :doc:`concepts/config`.

``--backend NAME``
    Override the default backend for this invocation. The built-in default is
    ``apptainer``. Use ``stimela-ninja --backend native run ...`` for host-installed
    tools or Python steps without a container image.

``--log-file NAME``
    Write a run log to this file, created under the log directory. File
    logging is off unless a filename is set here or via
    ``AppConfig.log.file``. See :doc:`concepts/config` for what gets logged.

``--log-dir DIR``
    Directory log files are written to (default: the current directory).
    Overrides ``AppConfig.log.dir``.

``--log-level LEVEL``
    Run-log verbosity: one of ``DEBUG``, ``INFO``, ``WARNING``, ``ERROR``,
    ``CRITICAL`` (case-insensitive). Overrides ``AppConfig.log.level``.

Targets
-------

Commands that act on a cab or recipe take a **target** of the form
``path/to/file.py:name`` or ``dotted.module.path:name``. The name must resolve
to a ``Cab``, ``Recipe``, ``@shinobi.step``-decorated function, or explicit
``@shinobi.recipe_builder`` wrapper.

``stimela-ninja run`` -- run a target
-------------------------------------

Runs a ``Cab``, ``Recipe``, step, or recipe builder. The target's own parameters become the
command's options -- run ``stimela-ninja run TARGET --help`` to see them.

.. code-block:: console

    $ stimela-ninja run myrecipe.py:image --ms data.ms --prefix out
    $ stimela-ninja run myrecipe.py:selfcal --ms data.ms

YAML files given after the target supply the same inputs. They apply in order,
then options typed on the command line override them; dicts merge key by key
and any other value is replaced:

.. code-block:: console

    $ stimela-ninja run myrecipe.py:selfcal base.yaml deep.yaml --niter 2000

A file maps input names to plain values; nested groups use nested mappings,
not their flattened option names. Unknown names and missing required inputs
are usage errors. Dict-valued inputs have no option and come only from a file.
Files are data: nothing in them is expanded, evaluated or resolved against
other inputs. Positional files reserve no option name, so every target keeps
its full parameter namespace. With ``--remote``, input files are forwarded as
typed and not synced on their own: ``--include`` them, and give their paths
relative to the synced root (the common directory of the target, its cab
dependencies and the included paths), as for any path option.

Add ``--dryrun`` to render the execution graph without running anything:

.. code-block:: console

    $ stimela-ninja run myrecipe.py:selfcal --ms data.ms --dryrun
          image
            │
            │
            ▼
          mask

    Wiring:
      mask: restored_image <- image.restored

A recipe builder executes its trusted construction body first; no workflow
steps execute during rendering. A ``Recipe`` is a declared graph (its
steps and their ``InputRef``/``OutputRef`` wiring), and ``--dryrun`` renders
that graph through the same builder (``shinobi.graph.build_graph``) the real
executor uses -- so a cyclic or mis-wired recipe is rejected identically
either way, and the diagram can never disagree with what a real run would
do.

The graph uses centered topological layers. Parallel branches appear side by
side, and every dependency is drawn with a downward arrow, including every
parent of a fan-in. Independent components stay together as complete blocks;
blocks appear side by side when the terminal is wide enough and wrap below
one another otherwise. Labels wrap to fit their columns. Very wide or dense
layers retain a minimum readable label width and may need a wider terminal.
A ``╳`` marks crossing lines without a connection; junctions use box-drawing
characters.

A nested recipe is one atomic node in its parent's diagram. Its internal DAG
appears separately under ``Contents of recipe 'name':``. These headings
preserve nesting without inventing a dependency on the containing recipe.
Names are shown unqualified within each scope, so a sibling named ``sub.a``
cannot be mistaken for ``sub``'s own ``a``.
``tests/fixtures/sample_targets.py`` has an example:

.. code-block:: console

    $ stimela-ninja run tests/fixtures/sample_targets.py:nested --dryrun
                      make
                        │
            ┌───────────┴─────────┐
            ▼                     ▼
           sub                  after
        (recipe)                  │
            │                     │
            └───────────┬─────────┘
                        ▼
                      merge

    Wiring:
      sub: path <- make.path
      merge: left <- sub.path
      merge: right <- after.path

    Contents of recipe 'sub':
            a              b

The default graph shows wired producer fields by name, such as
``restored_image <- image.restored``. Literal paths, parameter values, unwired
products and filesystem access diagnostics are omitted. Filesystem hazards
still contribute dependency edges and are validated before rendering.

Scatter stays one declared graph node. Its label shows the full slice count
when every zip list is known and has equal length; otherwise it shows
``[scatter]``. Inside a nested recipe, counts are per invocation of the
enclosing recipe and resolve from the parent's static values, including each
slice of an outer scatter. Counts that differ across outer slices show as
``[scatter; N-M slices]``; unknown or deferred values show ``[scatter]``.
Upstream products stay symbolic. Coordinate selections show only
axis names, such as ``image.files select(partition)``; their values appear only
with ``--dryrun-details``.

Add ``--dryrun-details`` alongside ``--dryrun`` for parameter previews and
filesystem access reasons. This detailed view shows up to five static values
per scattered field; multiple fields appear below a ``scatter zip(...)`` label.
Supplied recipe inputs resolve ``InputRef`` previews, while upstream
``OutputRef`` values remain symbolic. Inside a scattered nested recipe a preview
shows a value only when every outer slice supplies the same one; otherwise it
stays symbolic. Previews do not execute steps or evaluate default factories:

.. code-block:: console

    $ stimela-ninja run myrecipe.py:selfcal --ms data.ms --dryrun --dryrun-details

A nested recipe is validated together with its parent, so a mis-wired
sub-recipe fails the dry run rather than the real one. The same holds for a
step that runs a cab with an unsupported flavour, at any depth: the dry run
refuses it, and the real run refuses it before any step starts. A step with
its own function, bound to a cab or to a recipe, is opaque to that check: it
is refused only if the function runs its cab or recipe, and then before any
of that recipe's steps start.

A single-step target has no graph. A ``Cab`` target prints its cab's command
line. For a ``@shinobi.step`` function bound to a cab, that is still the cab's
command line, not a promise of what the function will run. A ``@pystep`` or
other function step without a cab prints the function and its validated
inputs as a call, with long values abbreviated:

.. code-block:: console

    $ stimela-ninja run plain.py:greet --text hi --dryrun
    plain.greet(text='hi')

Unlike a recipe preview, a single-step dry run validates the inputs, so their
default factories run. For strict Measurement Set and FITS targets, it checks
the declared execution route and the selected backend's dataset capability,
and plans dataset accesses. For strict MSv2, it also checks that the local
inspector is installed. Dataset observation and lifecycle admission, cache
and recovery checks, workspace claims, and executable, image and venv
availability are checked at run time.
``--dryrun-details`` adds nothing for a single step.

Add ``--cache-dir DIR`` / ``--no-cache`` to control step-level result caching
(a step must also opt in via its own ``Scope.cache``, an enclosing recipe's,
or ``AppConfig.cache.enabled`` -- these flags alone don't turn caching on).
``--no-cache`` is authoritative: it also disables steps that set
``cache=True`` themselves:

.. code-block:: console

    $ stimela-ninja run myrecipe.py:selfcal --ms data.ms --cache-dir /scratch/cache
    $ stimela-ninja run myrecipe.py:selfcal --ms data.ms --no-cache

A step writing a strict ``MeasurementSetV2`` is the exception: it caches
automatically, and ``--no-cache`` refuses that workflow instead. A step that
*creates* one refuses an existing target; ``--overwrite STEP`` (repeatable)
deletes it and invalidates STEP and everything downstream before the run.
When the target has its own ``overwrite`` parameter, spell it
``--overwrite-step STEP``. See :doc:`concepts/datasets`.

.. code-block:: console

    $ stimela-ninja run pipeline.py:sim --ms obs.ms --overwrite simulate

By default, running cabs' stdout/stderr are echoed live as they run
(native/container backends only). Add ``--quiet`` to restore the old
behavior of a silent run followed by one dump of captured output at the end;
this overrides ``AppConfig.log.stream`` for the invocation.

Add ``--provenance`` to make the run reproducible: container images are
digest-pinned before running and a run manifest is written under
``AppConfig.provenance.dir``. It's off by default. ``--provenance`` turns both
on and ``--no-provenance`` turns both off for the invocation, overriding
``AppConfig.provenance``. To write a manifest without pinning, set
``provenance.manifest`` in config instead. See :doc:`concepts/provenance`.

.. code-block:: console

    $ stimela-ninja run myrecipe.py:selfcal --ms data.ms --provenance

.. _cli-remote:

Add ``--remote user@host:/path`` to launch on a remote host instead of
locally: the target file and its statically-discoverable cab deps are synced
over, then the run happens detached -- track it with ``stimela-ninja runs`` and
``stimela-ninja logs`` (below), check one handle with ``stimela-ninja status``, or stop it with
``stimela-ninja cancel`` (:ref:`cli-cancel`).
Explicit global ``--backend``, ``--log-file``, ``--log-dir`` and
``--log-level`` options are forwarded to the remote ``stimela-ninja`` invocation;
when they are absent, the remote host's own configuration applies. A global
``--config`` cannot be combined with ``--remote`` because it names a local
file that is not synced; configure the remote host or use the portable global
overrides instead.
``--venv {use,sync,off}`` (default: ``use``) says what to do about the remote
Python environment.

``use`` activates a provisioned environment matching the recipe's declaration
if there is one, then falls back to ``venv/bin/activate`` or ``.venv/bin/activate``
under the remote path. Exactly one is sourced, and if there is nothing the run
says so on stderr rather than carrying on silently against the login shell's
``PATH``. ``use`` never writes to the remote and never fails the launch: if the
host cannot be probed, or holds an environment it does not recognise, it says
so and carries on.

``sync`` provisions that environment first, with ``uv``. It is skipped
entirely when the environment already exists, so the second run costs one ssh
round-trip. Unlike ``use``, a ``sync`` that cannot provision **fails the
launch** rather than running against some other environment.

``off`` sources nothing.

What ``sync`` installs is decided in this order:

1. ``--venv-package SPEC`` (repeatable) -- packages named on the command line,
   e.g. ``--venv-package 'caracal==2.0.1'``. No repository or lockfile needed;
   this is the ordinary case.
2. ``--venv-lock PATH`` -- a ``uv.lock`` (with its ``pyproject.toml``) or a
   ``requirements.txt``. The two options are mutually exclusive: they are two
   different declarations of one environment.
3. The nearest ``uv.lock``/``pyproject.toml`` above the target file, if there
   is one.
4. Otherwise ``stimela-ninja`` at the version you are running -- which is the
   launcher the remote needs for a ``stimela-ninja run``.

.. code-block:: console

    $ stimela-ninja run myrecipe.py:selfcal --remote user@cluster:/scratch/run1 --venv sync
    $ stimela-ninja run myrecipe.py:selfcal --remote user@cluster:/scratch/run1 --venv sync --venv-package 'caracal==2.0.1'
    $ stimela-ninja run myrecipe.py:selfcal --remote user@cluster:/scratch/run1 --venv sync --venv-lock ../uv.lock

Pin exact versions. ``env_id`` names the *spec*, not what it resolves to, so
``caracal>=2`` gives one directory that can hold different environments at
different times. It is allowed, and it says so on stderr.

Provisioned environments live under ``<remote path>/.shinobi/venvs/<id>``,
where ``<id>`` is a hash of the declaration -- the lock, or the package specs --
together with the remote host's architecture, libc and Python version.
Different declarations and different hosts get different directories, so they
coexist and an older revision's environment survives a rollback. Nothing is ever garbage-collected: ``rm -rf`` under
``.shinobi/venvs/`` is an operator action, and the layout is what makes it safe
to do by hand.

A ``sync`` also records what it built -- a sha256 of the provisioned venv's
``name==version`` list -- and, when it provisioned from a lock, compares it
against ``<project>/.venv``, the venv ``uv sync`` would build from that lock
locally. A difference is reported
and nothing more: it is expected across platforms, it is also what a local
``.venv`` that predates the lock looks like, and a version list is not an
OS-level pin either way.

Four things worth knowing before relying on ``sync``:

- **It runs code.** Installing executes the build backend of any source
  distribution involved, under your account on the remote host.
- **It needs network access on the host that provisions.** Compute nodes
  frequently have none. Provisioning once from a login node and using
  ``--venv use`` thereafter is the practical pattern.
- **It does not need uv there.** If ``uv`` is missing, stimela-ninja installs one from
  the same index the packages come from (``python3 -m venv`` then ``pip install
  uv``), inside the staging directory, and deletes it with the staging
  directory -- never by piping an installer script into a shell. Only a host
  with no working ``python3 -m venv`` at all is refused; on Debian and Ubuntu
  that means ``apt install python3-venv``.
- **From a lock, the project itself is not installed** -- only its locked
  dependencies. That
  is what ``stimela-ninja`` needs, and it keeps the environment from depending on a
  source tree that is not part of its identity. A repository whose own console
  script is the launcher does not get that script from a ``sync``.

``--add-venv/--no-add-venv`` still work as deprecated spellings of ``--venv
use`` and ``--venv off``, and warn. Passing both, saying different things, is
refused rather than resolved by precedence. They will be removed in a later
release.
``--include PATH`` (repeatable) syncs extra files/dirs alongside the target,
for orchestration code the static cab-dep scan can't see:

.. code-block:: console

    $ stimela-ninja run myrecipe.py:selfcal --ms data.ms --remote user@cluster:/scratch/run1
    $ stimela-ninja run myrecipe.py:selfcal --ms data.ms --remote user@cluster:/scratch/run1 --include extra_cabs.yml

``--provenance/--no-provenance``, ``--sandbox/--no-sandbox`` and ``--quiet``
are forwarded to the remote ``stimela-ninja run``, since they mean the same thing
there as locally -- a detached run is precisely the one you can't re-inspect
afterwards, so a missing manifest or an unsandboxed workdir would only be
discovered after the fact. Only an explicit flag travels: local
``provenance`` config does not, so a manifest without pinning has to be set in
the remote host's own config. ``--dryrun`` and ``--cache-dir``/``--no-cache``
are refused instead: the first has nothing to launch, and a cache path is
local to the machine that holds it (configure caching in the remote host's
own ``AppConfig``).

.. _ninja-replay:

``stimela-ninja replay`` -- reproduce a recorded run
----------------------------------------------------

Re-runs a run recorded in a run manifest (a ``.run.json`` under
``AppConfig.provenance.dir``): the recipe/cab named by the manifest's
``target`` is loaded again, every containerized step is forced to the exact
``repo@sha256:...`` digest that originally ran, and the recorded inputs are
re-fed. See :doc:`concepts/provenance`.

.. code-block:: console

    $ stimela-ninja replay .shinobi/runs/selfcal.20260713T140750Z.9f1c2ab47d3e8650.run.json

Replay is strict by default: a manifest with ``pinned: false`` is refused,
because it cannot guarantee the same environment runs again. A manifest is
``pinned: false`` when some containerized step never resolved a digest, **or**
any step ran under the ``venv`` backend -- a venv is only a version-parity
record, never an OS-level pin, so it never earns full reproducibility (see the
provenance durability tiers in :doc:`concepts/provenance`). ``--allow-unpinned``
proceeds anyway, running unpinned steps by their original image reference (and
venv steps by their original venv). A failed run can be replayed only if its
manifest recorded every step (see :ref:`failed-run-manifests`).

``--target 'path/to/file.py:name'`` overrides the recorded target -- required
for manifests that don't record one, such as runs launched programmatically
rather than via ``stimela-ninja run``. As with ``stimela-ninja run``, a target must be a
``Cab``, ``Recipe``, ``@shinobi.step`` or ``@shinobi.pystep``; a bare
``Scope`` with no function is refused.

The recorded backend is used by default; the global ``stimela-ninja --backend`` flag
overrides it (the escape hatch when the recorded backend doesn't exist on the
replaying host). A replay itself always pins images and writes its own
manifest, whatever the config says.

``stimela-ninja cab`` -- inspect a cab schema by file
-----------------------------------------------------

Dumps a cab's resolved schema (as loaded from a scabha-dialect YAML file) as
JSON:

.. code-block:: console

    $ stimela-ninja cab cabs.yml wsclean

``stimela-ninja cabs`` -- look up installed cabs by name
--------------------------------------------------------

Looks up cabs by name across installed ``shinobi.cabs`` providers (e.g.
``dosho``), instead of pointing at a specific YAML file:

.. code-block:: console

    $ stimela-ninja cabs list
    $ stimela-ninja cabs show wsclean

``stimela-ninja download`` -- fetch cab definitions
---------------------------------------------------

Downloads cab definitions for use with the file-based ``stimela-ninja cab`` /
cult-cargo loader. ``--cult-cargo`` downloads cab definitions from GitHub;
``--dest-dir`` sets the destination (default: ``.shinobi/cabs/cultcargo``);
``--version`` picks ``latest`` (highest ``v*`` tag), a tag, a branch, or a
commit SHA:

.. code-block:: console

    $ stimela-ninja download --cult-cargo
    $ stimela-ninja download --cult-cargo --version v1.2.3 --dest-dir .shinobi/cabs/cultcargo

``stimela-ninja compile`` -- offload a recipe
---------------------------------------------

Compiles a purely-declarative recipe into a cluster workflow and, with
``--submit``, hands it off and detaches. See :doc:`offloading`.

.. code-block:: console

    $ stimela-ninja compile myrecipe.py:pipe --target /scratch/made.ms --container-runtime none
    $ stimela-ninja compile myrecipe.py:pipe --target /scratch/made.ms --submit

Options: ``--engine`` (workflow engine, ``slurm`` in v1), ``--workdir``
(working directory for compiled jobs), ``--container-runtime`` (runtime to wrap
imaged cabs in for the legacy argv route; ``none`` for bare argv), and
``--submit`` (submit and detach).

Recipes containing ``SlurmPlacement`` select the mixed local/Slurm route
automatically, without ``--worker``. Use ``--code-root`` for local Python
helpers and ``--worker-python`` for the shared worker environment. Inner
scatters run locally in each allocation, and scheduler jobs handle gathers
and finalization. Compilation without ``--submit`` only validates and prints
the plan. Tool backends come from the frozen recipe and AppConfig; this route
supports native and Apptainer execution. See :doc:`offloading` for the complete
noise-comparison example and current monitoring limits.

``--worker --submit`` stages an immutable worker submission and publishes a
pointer to it at ``.shinobi/<workflow-id>/handle.json`` before the first
``sbatch``, so ``stimela-ninja runs`` lists it (as ``wf:<first eight>``) even if the
submitting process dies part-way. The command ends with a ``track:`` line
giving the ``stimela-ninja status wf:...`` to type.

.. _ninja-clean:

``stimela-ninja clean`` -- remove runtime artifacts
---------------------------------------------------

Removes shinobi's runtime artifacts: run manifests
(``AppConfig.provenance.dir``), the step cache (``AppConfig.cache.dir``),
leftover failed-step sandboxes (``AppConfig.sandbox.dir``), and detached-run
launch dirs (every ``.shinobi/*/`` holding a ``handle.json``: the handle and
job logs written by ``stimela-ninja compile --submit`` / ``stimela-ninja run --remote`` under
``.shinobi/<launch-id>/``, and older ``.shinobi/<recipe>/`` dirs).
``--dry-run`` previews without deleting.

Run manifests, cache, and sandboxes are selected by default; narrow them with
``--no-runs``, ``--no-cache``, or ``--no-sandboxes``. Launch dirs are **off by
default** and require ``--launches``: deleting one does not stop a detached
job, but destroys ``stimela-ninja status``'s local record. ``--workdir DIR`` affects
only launch discovery; configured run/cache/sandbox paths are unchanged.
Cleanup refuses any selected target that overlaps ``AppConfig.state.dir``;
reusable dataset states are never a ``stimela-ninja clean`` target. ``--launches`` also
skips, with a message, any launch dir that holds a staged submission record
(``bundle.json``, ``submission.json``, ``execution.json``, ``mixed.json``,
``submission-claim.json``, ``launch.json`` or ``jobs/``) rather than delete it.
A mixed or worker submission's pointer directory holds only its handle, so
``--launches`` removes the pointer -- the submission then drops out of
``stimela-ninja runs`` -- but never the submission it points to, which stays readable
by path.

Cache cleanup resets the manifest and mutation journal while holding their
exclusive transaction locks, removes snapshot payloads, and deliberately keeps
the persistent lock inodes/directories. It refuses while mutation snapshots
have unreconciled quarantined trees, because clearing the journal would orphan
their only explanation. Run ``stimela-ninja cache check`` first, or use ``--force`` to
clear the cache and delete those trees deliberately. Do not run cleanup while a
scientific-data mutation is active; M2 serializes metadata, not workspace data.

.. code-block:: console

    $ stimela-ninja clean                    # manifests + cache + failed sandboxes
    $ stimela-ninja clean --no-cache         # manifests + failed sandboxes
    $ stimela-ninja clean --dry-run          # preview every default target
    $ stimela-ninja clean --launches         # defaults + launch dirs under cwd
    $ stimela-ninja clean --no-runs --no-cache --no-sandboxes --launches \
        --workdir /scratch/run1

``stimela-ninja status`` -- check a detached run
------------------------------------------------

Reports a detached offloaded run's progress from the handle written by
``stimela-ninja compile --submit`` or ``stimela-ninja run --remote``, querying the engine
fresh (no persistent process). RUN is a handle file or launch directory, or
a name or launch id as ``stimela-ninja runs`` lists it (see :ref:`run-handles` for
how a reference resolves); ``--workdir`` looks for launches somewhere other
than the current directory:

.. code-block:: console

    $ stimela-ninja status /scratch/.shinobi/0b7c2f1e-5d8a-4c1b-9e3f-2a6d4b8c1e07/handle.json
    $ stimela-ninja status pipe          # the newest launch named pipe
    $ stimela-ninja status 0b7c2f1e      # one launch, by id prefix
    $ stimela-ninja status wf:9d41a7c3   # a mixed or worker submission

What it prints depends on the route:

- ``--remote``: one line, ``RUNNING``, ``FINISHED (success)``,
  ``FINISHED (exit N)`` or ``UNKNOWN``.
- plain ``compile --submit``: one ``step: STATE`` line per job, as Slurm
  reports it.
- mixed and worker submissions: the aggregate state on one line and the
  per-job or per-step detail on the next. A worker submission is
  ``FINISHED`` only once its finalizer has published ``finalization.json``,
  and then it needs no scheduler query; until then it is ``RUNNING`` while any
  job (or the finalizer) is queued or running, and otherwise ``UNKNOWN`` with
  a hint saying what is missing: jobs the submitter never recorded, a job for
  which Slurm reports no recognised terminal state, or the exact finalize
  command to run. Another user's worker submission is ``UNKNOWN`` because its
  records are readable only by their owner. A submission whose steps another
  engine runs (:ref:`offload-commands`) has no jobs to query: it is ``RUNNING``
  while a step command is, and otherwise ``UNKNOWN`` with each step's progress
  and the finalize command, to be run once the engine will start no more steps.

``stimela-ninja status`` only observes: it never finalizes a submission, releases
workspace ownership or writes anything. A worker submission from before
pointers existed is read by giving its submission directory (or its
``handle.json``) as RUN. Handle fields are validated before use: a malformed
plain Slurm handle is reported as an error, and any other as ``UNKNOWN`` with
the reason, without contacting a host or the scheduler.

.. _cli-runs:

``stimela-ninja runs`` -- list every detached run
-------------------------------------------------

The plural form of ``stimela-ninja status``. Every launch writes its own handle to
``.shinobi/<launch-id>/handle.json``; this reads all of them, including
handles written by older releases under ``.shinobi/<name>/``, and asks each
engine what became of its run. That includes mixed and worker submissions,
through their pointers:

.. code-block:: console

    $ stimela-ninja runs

    ID        NAME              HOST      STATE           ELAPSED
    3f9a1c2e  myrecipe.selfcal  cluster   FINISHED (1)   00:03:02
    b41d07a9  myrecipe.selfcal  cluster   RUNNING        00:14:32
    6e2c8d5f  myrecipe.flag     cluster   FINISHED (0)   00:02:11
    -         large.image       bignode   FINISHED (137) 01:44:05

    4 launches, 1 running

Every relaunch keeps its own row. ``ID`` is the first eight characters of the
launch id, which ``stimela-ninja status`` and ``stimela-ninja logs`` accept; ``-`` marks a
handle from before launch ids existed. A mixed or worker submission has no
launch id and shows ``wf:`` and the start of its workflow id instead, which
both commands accept as shown (``wf:`` matches workflow ids only) or without
the ``wf:``. A name typed to either command means its newest launch.

``ELAPSED`` measures a running job to now and a finished one to when it
finished, so the number for a completed run stops growing.

Nothing is cached and nothing runs in the background: the states are
reconstructed on every invocation, one round trip per launch, issued
concurrently -- an ssh round trip for a ``--remote`` launch, and a local
``sacct``/``squeue`` query (one of each at most) for a Slurm one, so Slurm
rows need ``stimela-ninja runs`` to be run where the scheduler commands work. A
listing from a laptop that has been asleep for two days is as accurate as one
issued a second after launch. A Slurm job that neither ``sacct`` nor
``squeue`` accounts for makes its row ``UNKNOWN``, never ``FINISHED``. A
host or scheduler that cannot be reached, or a handle whose fields are
malformed, becomes an ``UNKNOWN`` row carrying the reason rather than
emptying the table.

``--no-probe`` lists the handles without contacting anything, for when there
is no route to the cluster. ``--json`` emits the same listing as structured
records, including the full launch ``id`` (``null`` for an older handle or a
mixed or worker submission), a submission's ``workflow_id`` (otherwise ``null``), the
``detail`` behind an ``UNKNOWN`` and the per-job Slurm states behind an
aggregated row. ``--workdir`` looks somewhere other than the
current directory.

.. _cli-logs:

``stimela-ninja logs`` -- read a detached run's output
------------------------------------------------------

``stimela-ninja logs`` takes a name or launch id from ``stimela-ninja runs``, or a handle
path, and reads the recorded log file from the run's host. A name follows its
newest launch; an id prefix that matches several launches is refused with the
candidates listed:

.. code-block:: console

    $ stimela-ninja logs myrecipe.selfcal --follow

    myrecipe.selfcal · cluster   RUNNING   elapsed 00:14:32
    /scratch/run1/stimela-ninja-run-1754500000-b41d07a9.log
    ────────────────────────────────────────────────────────
    [wsclean]  Iteration 4200, peak 0.031 Jy
    [cubical]  WARNING: 3 solutions flagged

``--follow`` stops when the run does, and prints its final state. That is not
what ``tail -f`` gives you: a finished run's log does not close, it simply
goes quiet, which is indistinguishable from a slow step -- so ``--follow``
polls the run's completion separately and ends the stream itself.
``--follow`` on a run that has *already* finished prints its tail and returns
rather than waiting on a file nobody will write to again, and so does one on
a run whose state is ``UNKNOWN``, which it says. ``Ctrl-C`` detaches; the
run keeps going.

``-n/--lines`` (default 40) sets how much existing log to show before
following, so joining a run in progress gives you context rather than an
empty screen.

Mixed and worker submissions keep their logs on the shared filesystem under
the submission directory, and ``stimela-ninja logs`` reads them there rather than over
ssh, prefixing each line with the file it came from (``[write.out] ...``). A
worker submission's files are exactly ``logs/<step>.out``/``.err`` for each
planned step and ``logs/finalize.out``/``.err``; a mixed submission's are
everything under its ``logs/``. Files that appear while following are shown
from their first line. Because a brief scheduler outage or slow accounting
also reads as ``UNKNOWN``, following one of these submissions ends on that
state only once it has lasted about half a minute, and goes on for as long as
the scheduler cannot be reached at all. A submission whose steps another
engine runs has no logs there: each tool's output is in its step's record,
``attempts/<attempt-id>/final.json`` under the submission. A plain ``compile --submit`` workflow has no single log to follow
-- its output is per-job, under its launch directory -- so ``stimela-ninja logs``
reports that rather than guessing. ``stimela-ninja runs`` still tracks it.

.. _cli-cancel:

``stimela-ninja cancel`` -- stop a detached run
-----------------------------------------------

``stimela-ninja cancel`` stops a run launched with ``stimela-ninja run --remote``:

.. code-block:: console

    $ stimela-ninja cancel b41d07a9
    stopped myrecipe.selfcal (b41d07a9-5d8a-4c1b-9e3f-2a6d4b8c1e07) on cluster: exit 130

It sends SIGTERM to the run on its host, so stimela-ninja there stops its steps and
releases the workspace as it does for Ctrl-C (see
:ref:`interrupting-a-run`). The same remote command first verifies that the
recorded process is that launch, and then has that process's own listener send
the signal, so a process id reused by something else is never signalled. If it
cannot verify the process, nothing is signalled.

Jobs that its steps submitted through the blocking ``slurm`` backend are
cancelled too. One that takes its time to end can keep the run from exiting for
up to a minute, so allow for that with ``--wait``. A ``stimela-ninja`` on the host that
is older than this leaves such jobs running, and they need ``scancel``.

Killing the pid that ``stimela-ninja run --remote`` prints does not stop the run. It is
the pid of a wrapper that ignores a plain ``kill`` so that it can record the
run's exit status; use ``stimela-ninja cancel``. Such a ``kill`` still counts as a signal
in the table below, so if the run later fails by itself ``stimela-ninja cancel`` warns
that a step may still be running.

RUN is a launch id, a prefix of one, a name or a handle path. A reference that
could mean more than one launch is refused and the candidates listed,
including a name several launches share, for which ``stimela-ninja status`` and
``stimela-ninja logs`` take the newest. Give the full launch id, or add ``--latest``
to cancel the newest launch of a shared name. A name that also spells the
start of another launch's id is refused even with ``--latest``.

``--wait SECONDS`` (default 30, at most 3600) is how long to wait for the run
to record its exit status. ``--wait 0`` returns once the run has been asked to
stop, which can be just before its listener sends the signal. A run with no
exit status when the wait ends is reported as an error: it may still be
stopping, or may have missed the signal, which happens if it arrives in the
instant before the run starts, if the launcher ignores SIGTERM, or if the host's
``stimela-ninja`` is older than this command and was just starting a step. A recipe that
was still preparing a step when the signal came finishes the preparation before
it stops, but does not start the step.
Cancelling it again repeats the signal; if stimela-ninja is already stopping, it
then kills its steps without waiting out the SIGTERM grace period. Nothing
is ever sent SIGKILL directly, because only the remote stimela-ninja can stop steps
running in sessions of their own.

What it says and its own exit status depend on what became of the run:

.. list-table::
   :header-rows: 1

   * - The run
     - ``stimela-ninja cancel``
     - Exit
   * - exited 130 after a signal
     - says it stopped
     - 0
   * - exited 143 after a signal
     - says it stopped, and that steps may have been left running
     - 0
   * - exited 0 after a signal
     - says it exited 0 after it was signalled
     - 0
   * - exited with anything else after a signal
     - says a step may still be running; read ``stimela-ninja logs``
     - 1
   * - finished without being signalled, with any exit status
     - says so; nothing is signalled
     - 0
   * - is asked to stop with ``--wait 0``
     - says so
     - 0
   * - records no exit status within the wait
     - says so; it may still be stopping or may have missed the signal
     - 1
   * - cannot be verified or cancelled
     - says why; nothing is signalled
     - 1

The signal may be this command's or an earlier one's: the run records with its
exit status whether it was signalled, so cancelling it again reports the same
outcome. After ``--wait 0``, or a wait that ran out, that is how to learn whether
it stopped cleanly.

An exit status counts only if it names this launch and the run's process has
exited. If the exit file holds anything else, or holds a status although the
run's process is still going, the command says so and exits 1.

130 is an interrupted ``stimela-ninja run``, even one still importing its target; 143
is one cancelled before stimela-ninja had started, or a launcher that does not handle
SIGTERM, whose own steps may then still be running. A ``stimela-ninja`` on the host
that is older than this command can also exit 130 with a container still
running, or with a process that a step's tool started still running after the
tool exited, so check the container runtime and process list there if that
matters. If the host gives no usable answer, for example because the connection
was lost while waiting, the run may or may not have been signalled: the command
says so and exits 1, and ``stimela-ninja status`` shows what became of it. The same is
true if you interrupt ``stimela-ninja cancel`` itself while it waits, which exits 130
and does not undo the cancel. A usage error exits 2.

``stimela-ninja status`` and ``stimela-ninja runs`` have no state for a cancelled run: it shows
as ``RUNNING`` until it has stopped and as ``FINISHED (exit 130)`` afterwards.

A launch from before ``stimela-ninja cancel`` existed cannot be verified and is
refused; stop it on the host yourself. So is a copied or moved handle, and a
run launched so recently that it is still starting, for which trying again is
enough. Slurm launches, including mixed and worker submissions, are refused
too: use ``scancel``. The host needs a Linux ``/proc``.

``stimela-ninja version`` -- print the version
----------------------------------------------

.. code-block:: console

    $ stimela-ninja version

Recipe construction targets
---------------------------

``stimela-ninja run`` and ``stimela-ninja compile`` accept explicit ``@recipe_builder`` targets:

.. code-block:: console

    $ stimela-ninja --config execution.yaml run pipeline.py:recipe settings.yaml
    $ stimela-ninja run pipeline.py:recipe --help
    $ stimela-ninja run pipeline.py:recipe settings.yaml --nchan 8 --dryrun
    $ stimela-ninja compile pipeline.py:recipe settings.yaml

Builder inputs come from input files and options exactly as for any target.
Target help inspects the builder input schema without invoking the body or
reading input files. Python module import remains ordinary trusted Python. Actual
run, dry-run and compile each construct once after argument validation. Builder
option spellings must be unique, including flattened nested fields, short
aliases and boolean negative flags, and must not collide with command controls.
Static Cab, Recipe and step targets retain their existing interface.

Paths use the invocation working directory, including input file contents. A
builder compile refuses a different ``--workdir`` before calling its body;
static recipes retain their existing ``--workdir`` behavior. File-target imports
do not add the target's directory to Python's import path: expose helper modules
through an installed package or an explicit ``PYTHONPATH``.

``--remote`` supports static targets only. The local launcher still does not
import the target. The remote command refuses a builder before invoking its
body; because SSH launches detached, that refusal can appear in the remote log.
There is no automatic input-file synchronization.
