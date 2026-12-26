Configuration
=============

Settings are layered via `pydantic-settings
<https://docs.pydantic.dev/latest/concepts/pydantic_settings/>`_. From lowest
to highest precedence:

#. built-in defaults,
#. a config file,
#. environment variables (``SHINOBI_*``),
#. explicit CLI overrides.

The model is :class:`shinobi.config.AppConfig`.

Settings
--------

.. code-block:: yaml

    # ~/.shinobi/config.yml
    backend:
      default: apptainer         # default backend when none is specified
      run_as_host_user: true     # docker/podman: run as host uid:gid, not root
      container_tmp_root: null  # optional private host scratch for container pysteps
      venv:                      # settings for the `venv` backend
        default: null            #   venv used when a step declares none (path or a name below)
        envs: {}                 #   name -> venv path, so recipes/config refer to a venv by name
    execution:
      max_workers: 1             # concurrent recipe steps (1 = sequential)
      resources:                 # machine budget steps are admitted against
        cpus: auto               #   auto | unbounded | a number
        memory: auto             #   auto | unbounded | e.g. "250GiB"
      enforce_resources: auto    # backend-side limits: auto | always | never
      limit_threads: true        # size container thread pools to declared cpus
      clear_stale_outputs: true  # replace declared direct-write products before running
    log:
      dir: "."                   # log output directory
      file: null                  # run-log filename (null = file logging off)
      level: INFO                # log level
      stream: true                # live-echo running cabs' stdout/stderr
      capture_head_lines: 5000    # lines kept from the start of each stream
      capture_tail_lines: 5000    # lines kept from the end of each stream
    cache:
      enabled: false              # step-level result caching, off by default
      dir: ".shinobi/cache"       # cache directory
      content_sample: false       # sample file extents into boundary fingerprints
      snapshots:
        mode: auto                # auto | copy | off -- mutation-chain snapshots
    provenance:
      enabled: false              # default for manifest and pin, off by default
      manifest: null              # write run manifests; null follows enabled
      pin: null                   # digest-pin container images; null follows enabled
      dir: ".shinobi/runs"        # where run manifests are written
    sandbox:
      enabled: false              # per-step sandbox execution, off by default
      dir: ".shinobi/work"        # scratch root for per-step sandbox dirs

``execution.max_workers`` defaults to ``1``: parallelism is opt-in. At ``1``
the scheduler reproduces exact declaration-order execution and no ``MUTABLE``
input can be shared across concurrently-running steps. Raising it lets
independent recipe branches run concurrently -- see the execution model in
:doc:`recipes`. A recipe can also set its own ``max_workers``, overriding this
default.

``execution.resources`` is the total budget the scheduler admits work against
when steps declare what they cost (see :doc:`recipes`). It is only consulted if
something actually declares a footprint, so the default costs nothing.

``auto`` detects the real limit, and detection is **cgroup-aware**: it walks
the whole cgroup ancestor chain and takes the tightest limit at any level. That
matters more than it sounds. A fair-share memory quota is usually set several
levels above the cgroup a process actually runs in, so reading only the leaf
finds no limit, falls back to ``/proc/meminfo``, and reports the host's full
memory -- which is precisely how a tool ends up sizing itself for a machine it
is not allowed to fill, and getting killed for it. Set an explicit value to
override, or ``unbounded`` to stop constraining that dimension. Note ``null``
is *not* the way to spell "unbounded"; elsewhere in this file ``null`` means
"unset, fall back", and it is not quietly inverted here.

``execution.enforce_resources`` controls whether a *backend* turns a
declaration into a real limit. Admission control is unaffected by it and
always applies -- this is only about ``--cpus``/``--memory`` and friends.

``auto`` (the default) emits only what this host can actually enforce.
Enforcement by a rootless runtime (apptainer, rootless podman) needs the
relevant cgroup controller **delegated** to your systemd user session, and
delegation is per controller: a session with ``memory pids`` and no ``cpu``
can hold every step to its memory declaration, but cannot apply ``--cpus`` at
all. Under ``auto`` each dimension is decided on its own, so such a host
enforces memory and warns once that CPU limits were dropped -- rather than
failing every step that declares both. Check what you have with::

    cat /sys/fs/cgroup/user.slice/user-$(id -u).slice/user@$(id -u).service/cgroup.controllers

``always`` emits everything declared and lets the runtime fail loudly if it
cannot apply it (the behaviour before this was per-dimension). ``never`` emits
no limit flags, leaving the scheduler's admission control as the only consumer
of a declaration -- for a site that wants planning without backend enforcement.
The thread-pool variables below are not limits, and ``never`` does not remove
them.
Docker is unaffected by the probe either way: its limits are applied by a root
daemon, whose reach your session's delegation says nothing about. So is a
Slurm job script, which is compiled here but runs on a compute node this host
cannot inspect. See :doc:`backends`.

``execution.limit_threads`` (default ``true``) gives a containerised step that
declares a numeric ``cpus`` the variables ``OMP_NUM_THREADS``,
``OPENBLAS_NUM_THREADS`` and ``MKL_NUM_THREADS``, set to that count rounded up
-- or to your own value where you set one. A CPU quota is invisible to the tool inside it,
and an OpenMP or BLAS pool sized to the host's cores under a small quota runs
orders of magnitude slower. It applies whatever ``enforce_resources`` says.
Set it to ``false`` (or ``SHINOBI_EXECUTION__LIMIT_THREADS=false``) to leave a
container's thread environment as the runtime and image make it. See
:doc:`backends` for how your own values take precedence.

``backend.run_as_host_user`` (docker/podman only, default ``True``) adds
``--user uid:gid`` plus ``HOME=<workdir>`` so bind-mounted outputs come out
owned by the invoking host user instead of root. A *rootless* ``podman``
gets the ``HOME`` half only -- it already runs the container as the invoking
user, and ``--user`` there names an unmapped subuid inside the user
namespace, which would make every write to a bind mount fail. It's a no-op
for ``apptainer``, which already runs as the host user; set it to ``False``
for images that need to run as root. See :doc:`backends`.

``backend.container_tmp_root`` is an opt-in deployment setting for
containerized Python steps. Set it to an existing, host-owned, writable
directory inside the current workspace with mode ``0700`` and no symlink in
its ancestry. Each launch receives a separate private child directory,
mounted read-write at ``/ninja-tmp`` with the child's ``TMPDIR`` set there.
The host runner and container runtime keep their original temporary-directory
environment. The configured root must not overlap a strict dataset resource,
read-only path input, or declared science product. The launch's host and
container paths appear as diagnostic provenance fields; they do not affect
scientific cache identity. Confirmed completion removes the private child;
uncertain teardown retains it alongside the runner for investigation.

``backend.venv`` configures the ``venv`` backend. ``backend.venv.default`` is
the venv a ``venv``-backend step uses when it declares none of its own (a path,
or a key into ``envs``); ``null`` means no default, so such a step falls back
to native. ``backend.venv.envs`` maps short names to venv paths, letting a
recipe or config name a venv (``venv: myenv``) instead of a machine-specific
absolute path. Both are reachable via the environment as
``SHINOBI_BACKEND__VENV__DEFAULT`` / ``SHINOBI_BACKEND__VENV__ENVS``. A venv is
a deployment concern, so it lives here or on a ``Scope`` in Python -- never in a
shared cab repo. See :doc:`backends` and :doc:`provenance`.

``log.stream`` (default ``True``) live-echoes a running cab's stdout/stderr as
it runs (native/container backends only); set to ``False`` to capture output
silently and display it when the run ends. Overridable per-invocation with
``stimela-ninja run --quiet``.

``log.file`` (default ``None`` = off) turns on the run-log file, written to
``log.dir/log.file`` and filtered at ``log.level``. Every step -- cab,
pystep, recipe, and each recipe sub-step under its dotted label (e.g.
``selfcal.image``) -- is logged exactly once, regardless of backend:
lifecycle records (``starting`` / ``finished`` / ``failed`` / ``cache hit``)
and the step's captured stdout/stderr at ``INFO``, failures and exceptions at
``ERROR``, and the resolved backend plus full argv at ``DEBUG``. Output is
logged from the captured text after each step completes, so the log covers
non-streaming backends too and is unaffected by ``--quiet`` -- within the
capture limits below. All three settings are overridable per-invocation with
the global ``stimela-ninja --log-file/--log-dir/--log-level`` options.

``log.capture_head_lines`` / ``log.capture_tail_lines`` (default ``5000``
each) bound how much of a cab's stdout and stderr is held in memory. Radio
tools are not shy: a single wsclean or CASA step can emit hundreds of MB of
progress chatter, and every line of it would otherwise be retained for the
whole run -- once in the ``BackendRun``, again in the ``StepResult``, and
again in the recipe-level aggregate. Beyond the limits the *middle* of each
stream is replaced by a single ``... [shinobi] N lines elided ...`` marker,
keeping both ends: the banner, the resolved parameters and the early failures
at the top, the result, the summary and the traceback at the bottom.

Two things are deliberately exempt. Live echo (``log.stream``) is never
capped -- it is a side channel, not a buffer, so a chatty tool still scrolls
past in full. And **lines matching the cab's own wranglers are retained
wherever they occur**, so capping costs readability but not output values;
if even those overflow, the step warns rather than silently returning an
unset output. Set either limit to ``0`` to drop that end entirely -- the
wrangler exemption survives even setting *both* to ``0``, since asking to
hold no context is not asking to lose results. That retention has its own
ceiling, generous and independent of these two.

Programmatic runs never write a log file (shinobi's modules only emit
through the ``shinobi.*`` logger hierarchy); attach your own handler to
``logging.getLogger("shinobi")`` instead.

Legacy ``state:`` blocks in pre-v1.0 ``config.yml`` files or frozen offload
bundles are ignored for execution with a ``UserWarning``. Other unknown
top-level keys remain rejected. ``stimela-ninja clean`` still protects the
legacy store path. It uses the environment override (``SHINOBI_STATE__DIR``
or ``SHINOBI_STATE``), then the configured ``state.dir``, then the default
``.shinobi/states`` in the current workspace.

``cache.enabled`` turns on step-level result caching: a step with an
unchanged cache key is skipped and its prior result reused. It's off by
default; ``Scope.cache`` may override it per step or enclosing recipe -- see
``shinobi.cache``. ``stimela-ninja run --cache-dir``/``--no-cache`` override this per
invocation. Detached worker submissions preserve those same scope/config
settings. ``stimela-ninja compile --worker --submit`` additionally accepts
``--cache``/``--no-cache`` and ``--cache-dir`` as frozen invocation-level
overrides; the cache decision itself still happens inside each allocation.

A successful execution records a versioned declaration contract and its concrete
products separately from the validated output model. Required path output
fields retain existence checks for every non-null member. Optional path fields
contribute only files or directories that actually exist: an implicit filename
for an optional image that the tool never produced does not prevent reuse.
``None`` and empty collections contribute no paths; plain string outputs are
not filesystem declarations.

Every recorded product must still exist, including individual ``harvest``
matches. Cache hits check those exact paths without expanding globs again;
deleting a previously produced family member reruns the step. Directory
outputs require the directory itself, with harvest-selected descendants
checked separately. Changing path declarations, implicit templates, harvest
patterns or the workspace invalidates reuse independently of the scientific
cache key. Path outputs with opaque executable default factories
conservatively rerun, without evaluating factories for cache identity; builtin
empty-container factories retain reuse. Failed execution, validation and
harvesting do not publish a reusable result. Mutation snapshot and worker
attempt identities retain their existing contracts.

The cache manifest and mutation journal are mutable shared metadata. Their
read-modify-write transactions are serialized with persistent sibling lock
files. A checksummed transaction is appended and synced in that same persistent
inode before the familiar JSON file is refreshed from a collision-safe
temporary by atomic replacement and directory sync. Readers replay the log, so
a failed refresh leaves a warning and a recoverable commit instead of falsely
reporting that the transaction failed;
an incomplete trailing record is ignored, while corruption in a completed
record fails closed. ``stimela-ninja clean --cache`` is the explicit recovery when the
cache can be discarded. JSON files provide snapshot views of the committed
log. Every cache and journal writer must participate in this transaction
protocol; the log is authoritative.

Lock/log files are intentionally left in place, including during
``stimela-ninja clean --cache``, because deleting one while a process holds it could
create two unrelated lock domains. JSON views and newly-created locks use
ordinary collaborative permissions (``0666`` filtered by umask/default ACLs).
Readers open an existing lock read-only, so group and read-only-mount cache
inspection works; writers need write access to both the cache directory and
lock inode. Lock acquisition waits at most 60 seconds and then reports the lock
path and a possible stalled/shared-filesystem holder. A filesystem operation
itself can still remain stuck in the kernel if a remote filesystem is wedged.

This protocol requires 64-bit Linux open-file-description locks
(``F_OFD_SETLK``), which conflict with the POSIX locks used by NFSv4, plus
atomic same-directory replacement and working file/directory ``fsync`` on the
cache filesystem. Failures before the log commit are fatal rather than silently
falling back to unsafe writes; compatibility-view failures after it are warnings.
Some python-build-standalone interpreters omit the ``fcntl`` names despite
kernel support; Shinobi admits the Linux UAPI values only on its verified
x86-64/AArch64 ABI and fails closed on every other missing-constant platform.
Some network filesystems can nevertheless report
success while enforcing locks only locally; a deployment that shares one cache
directory across cluster nodes must run Shinobi's physical cross-node M2 probe
on that exact mount before treating it as supported. Every participant must use
the same distributed locking mode: NFSv3 without working lock services, or NFS
mounted with local-only locking, is unsupported.

A successful probe qualifies only the tested mount, not other NFS or
parallel-filesystem configurations.

Mixing a server-local participant with NFS clients also has one inherent reboot
window: after the server restarts, clients reclaim locks during the NFS grace
period while a local process is not covered by that grace. Keep workers off the
shared cache until recovery finishes. These short metadata locks do not
serialize tools that mutate the same measurement set; graph ordering and
mutation ownership are separate contracts.

``cache.snapshots.mode`` controls mutation-chain snapshots, which ride on
caching being enabled (see ``shinobi.snapshots``). When several steps rewrite
one measurement set in turn -- split, then flag, then calibrate -- the cache
can say *which* state of that MS a step consumed, but on its own it cannot
put that state back. So re-running a middle step executes it against the
chain's final state, and resuming after a step died mid-rewrite executes it
against its own half-written output. Both produce wrong results that look
finished. With snapshots on, each state is saved under a name and restored
before the step that needs it re-runs.

* ``auto`` (default): use the cheapest copy the filesystem supports. On XFS
  with ``reflink=1``, Btrfs, or ZFS with block cloning enabled, a snapshot
  shares blocks with the original and costs almost nothing; elsewhere it is a
  full copy, and a snapshot that would not fit is refused loudly rather than
  half-written. ``stimela-ninja cache check`` reports what was chosen for each
  filesystem and why.
* ``copy``: always take full copies. For measuring the real cost, or for a
  filesystem whose clone support you don't trust.
* ``off``: the escape hatch -- no snapshots, no journal, no restores, leaving
  exactly the plain skip-cache behaviour described above.

Local execution and detached ``--worker`` runs treat a path wired from the
top-level recipe's own input as a boundary path for snapshot naming. The same
rule applies to singleton containers wired as a whole or assembled from one
recipe input.

Anything the snapshot layer cannot name -- a scattered or many-valued mutated
field, a path produced by an uncached step, a snapshot that could not fit --
is left alone with a warning, and runs exactly as it would with snapshots
off. It never rolls back something it cannot justify.

The one exception is a strict ``MeasurementSetV2`` write or create. It
promises its exact predecessor, so each of those cases is a refusal before
the tool starts instead. Caching is enabled for such a writer automatically;
``snapshots.mode: off``, or explicitly disabling its cache, refuses the
workflow outright (see
:doc:`datasets`, "Contained local mutation").

.. important::

   **Declaring in-place mutation is a correctness requirement for rollback.**
   A step that rewrites a measurement set another step also uses must say so
   -- by declaring that path as an output, or marking the input ``mutable`` --
   and, if a later step depends on that rewrite, must be **wired** ahead of it
   so the graph records the ordering. Two steps that touch one path with no
   edge between them are independent as far as shinobi is concerned, and a
   rollback of one can discard the other's work without anything noticing.

``cache.content_sample`` adds a bounded sample (the first and last 4 KiB of
each file) to the fingerprints of *boundary* inputs -- raw data you supplied,
which shinobi did not produce. It exists for one case: two different datasets
that happen to have the same layout and sizes, with mtimes preserved by
``cp -a`` or ``tar -x``, which would otherwise fingerprint identically. It
does **not** detect an intermediate edited behind shinobi's back: rewriting a
column in the middle of a table changes neither the file's size nor its first
and last pages. That case is undetectable by design -- the declared graph is
the truth. Off by default, because turning it on changes every boundary-input
key, so the first run afterwards recomputes that whole layer.

Cache tooling
~~~~~~~~~~~~~

``stimela-ninja cache check`` reports anything the cache cannot vouch for: steps
interrupted mid-run, paths whose content is not vouched for, quarantined
trees left by a crash, journal/manifest disagreements, and the clone
capability chosen per filesystem. It only reads.

``stimela-ninja cache invalidate <step-path>`` forgets a step's cached result *and*
rolls its snapshots back, then forces the rest of its chain to re-run. Use it
when a step exited zero but wrote something wrong -- dropping the cache entry
alone would leave that output snapshotted and reachable.

``stimela-ninja cache evict --bytes N`` frees snapshot space, dropping unreachable
states first and never one a live chain still needs.

``stimela-ninja clean --cache`` resets the manifest and snapshot journal under their
exclusive transaction locks, removes snapshot payloads, and retains the lock
inodes and directories. It refuses while a quarantined tree is outstanding --
the journal is the only thing that explains what such a tree was set aside for.
Pass ``--force`` to remove the quarantined trees too. Cleanup also provides the
deliberate recovery path for a corrupt log and bounds log growth operationally;
there is no automatic in-place compaction yet.

``provenance.enabled`` turns on reproducible-run provenance: container images
are digest-pinned before running (pin-then-run) and a run manifest is written
per top-level run under ``provenance.dir``. It's off by default because
pinning changes how containers execute. ``provenance.manifest`` and
``provenance.pin`` set the two separately, so ``manifest: true`` alone records
runs without pinning. A specific key wins over ``enabled`` whatever its source:
``SHINOBI_PROVENANCE__ENABLED=false`` does not switch off a file's
``manifest: true``. ``stimela-ninja run --provenance`` and ``--no-provenance`` set both
for one invocation, so ``--no-provenance`` is the way to turn everything off
for a run. See :doc:`provenance`.

``sandbox.enabled`` turns on per-step sandbox execution: each
subprocess-backed step runs with its cwd inside a private scratch directory
under ``sandbox.dir``, and on success only declared outputs are moved back to
the workspace -- auxiliary droppings (tool logfiles etc.) are deleted with the
scratch dir. It's off by default. ``stimela-ninja run --sandbox``/``--no-sandbox``
override this per invocation. See :doc:`sandbox`.

Config file location
---------------------

By default ``stimela-ninja`` reads ``~/.shinobi/config.yml`` if it exists. Point it at
a different file with the global ``--config`` option:

.. code-block:: console

    $ stimela-ninja --config ./my-config.yml run myrecipe.py:selfcal --ms data.ms

Environment variables
----------------------

Every setting can be overridden with a ``SHINOBI_``-prefixed environment
variable. Nested fields use a double-underscore delimiter:

.. code-block:: console

    $ export SHINOBI_BACKEND__DEFAULT=docker
    $ export SHINOBI_EXECUTION__MAX_WORKERS=4
    $ export SHINOBI_LOG__LEVEL=DEBUG

Loading config in Python
------------------------

.. code-block:: python

    from shinobi.config import AppConfig

    config = AppConfig.load()                       # defaults + file + env
    config = AppConfig.load("my-config.yml")        # explicit file
    config = AppConfig.load(backend={"default": "docker"})  # CLI-style override

Required cache replay
---------------------

A local restart can require exact prior results for selected atomic leaves::

    cache:
      enabled: true
      dir: /same/workspace/cache
      required:
        continuum.acquire: <exact-prior-cache-key>
        continuum.flag_save: <exact-prior-cache-key>

Keys use full declared leaf paths, including the root recipe name. Unknown
names refuse at root preflight. Each selected leaf must have caching enabled,
compute that exact key, and pass the ordinary output/product inventory and
strict dataset lineage checks. A missing, changed or rejected hit refuses
before that leaf launches or prepares snapshot restores. Root preflight also
checks stored expected keys and available recorded-product inventories. Authorized
interrupted-state recovery occurs earlier under the root workflow's exclusive
claim; a later computed-key mismatch may therefore refuse after recovery has
already restored the interrupted writer's exact rollback state. Unlisted leaves keep
ordinary cache behavior; an empty mapping preserves normal fresh-run semantics.
This feature currently addresses local atomic leaves, not indexed scatter
instances or detached-worker restart authority.

An existing MS CREATE destination remains refused by default. Required replay
admits it only when the cache entry's run ID binds an exact durable committed
CREATE leaf in this workspace (step, field, optional element index, root and
journal state). The live trusted journal head must descend from that CREATE.
An interrupted downstream mutation may provisionally establish the same
ancestry through its verified exact frozen rollback source; recovery still
runs only under the workflow's exclusive claim, followed by live revalidation.
A pending writer may have destroyed MAIN/table.dat. Before recovery its verified
frozen rollback closure supplies only root-confined provisional claim resources
for every access to that root; it supplies no fabricated live observation. The
exact source and full marker evidence must match again after claim acquisition.
Source closures containing symlinks or external resources are refused. After
recovery the live closure and CREATE ancestry are checked anew, the actual
resources must remain covered by the claim, and no pending proof may enter
execution.
The CREATE guard retains its refusal to recreate an existing destination, so
required replay cannot turn a miss into deletion or recreation. This is not an
overwrite option, and does not replace history-sidecar verification owned by
the application.
