Backends
========

A **backend** takes a cab and a resolved argv and runs it somewhere. Backends
are pluggable executors; every one shells out to the relevant CLI rather than
using a Python SDK, and every one *blocks* until the job finishes. A backend
returns a raw :class:`~shinobi.results.BackendRun` (return code, stdout,
stderr); the dispatch layer wrangles that into the schema-aware
:class:`~shinobi.results.StepResult` a step call yields. There is no fire-and-forget backend mode: recipe concurrency is coordinated
by the declared-DAG scheduler.

Available backends
------------------

``native``
    Runs the command as a local subprocess. No isolation; the command must be
    on ``PATH``.

``venv``
    Runs the command inside an existing Python virtualenv -- the venv's ``bin``
    is prepended to ``PATH``, ``VIRTUAL_ENV`` is set, and
    ``PYTHONHOME``/``PYTHONPATH`` are cleared (what ``activate`` does, minus the
    shell). A bare command is rewritten to the venv's own copy when it has one,
    so a genuinely missing tool fails loudly rather than falling through to a
    host binary of the same name. It runs pip-installable tools such as
    QuartiCal, Tricolour and Breizorro using the host operating system and
    filesystem. The environment has no filesystem isolation or OS-level pin.
    Use a container backend for tools packaged in a full image.
    The venv is named on the step (``venv=`` on a ``Scope`` or
    ``@pystep``) or in :doc:`config` (``backend.venv``); it is **not** read from
    cab YAML, since a venv path is machine-specific. If the ``venv`` backend is
    selected but no venv is declared anywhere, the step runs natively (with a
    warning). ``@pystep`` functions run under the venv's own interpreter and
    import its real packages. See :doc:`provenance` for why a venv run is always
    reported *unpinned*. Flat-worker :doc:`../offloading` supports existing
    tool venvs at identical shared paths after compute-node compatibility
    checks; the argv compiler does not support venv steps. A ``--dryrun`` of
    a venv cab prints the plain (un-rewritten) argv; the venv resolution happens
    only at run time.

``docker`` / ``podman`` / ``apptainer`` / ``singularity``
    Runs the cab's ``image`` in a container. Bind mounts are derived from the
    cab's own schema -- every ``File``/``MS``-dtype parameter contributes its
    parent directory as a mount, so inputs and outputs are visible inside the
    container. The output side is read the same way, so that a tool whose
    output stem is a plain ``str`` parameter (the usual shape -- see
    :ref:`declaring-where-a-tool-writes`) still has its products land on the
    host: whatever directory a ``File``-dtype output or a ``harvest`` pattern
    resolves to is mounted read-write when it is absolute. Execution prepares
    declared directories before building mounts. Direct backend callers with
    an absent directory use its nearest existing ancestor; an
    absolute output path with no existing ancestor at all is refused before
    the run rather than written into the container and lost. When a write
    target -- or simply another input -- lands in a directory an input marked
    ``writable: false`` made read-only, both declarations still hold: the
    directory is mounted read-write and the read-only input is re-asserted
    ``:ro`` at its own path inside it, so the write lands but that input stays
    untouchable. A cab that declares something writable *inside* a
    ``writable: false`` input is refused before preparing directories or
    clearing stale products. No arrangement of mounts satisfies both.
    Declared output, log, and scratch parents are
    created on the host before mounts are built, including absolute paths
    and runs without a sandbox. Products themselves are left for the tool
    to create. Any input can say the word: a declared field marks itself
    with ``writable: false`` in the schema, and a pattern-matched
    (dynamically-named) input -- which has no declared field at all -- marks
    the attr it matches, the same place that attr's ``dtype`` lives.
    For ``docker``/``podman``, the container runs as the invoking
    host user (not root) by default, so bind-mounted outputs come out
    host-owned -- see ``backend.run_as_host_user`` in :doc:`config`.
    ``apptainer`` already runs as the host user, so this is a no-op there.
    ``singularity`` behaves exactly as ``apptainer`` but invokes the
    ``singularity`` binary, which is the only one present on some HPC sites.
    Pick whichever your cluster actually installs.
    With :doc:`provenance` pinning on, the image is digest-pinned before running
    (``repo@sha256:...``); by default it runs by its original tag.

``slurm``
    Submits the command as a batch job via ``sbatch`` and tracks it with
    ``sacct``.

The built-in ``kubernetes`` backend has been removed for the initial full
release. Existing selections of ``backend="kubernetes"`` are rejected as an
unknown backend. Shinobi does not provide Kubernetes job submission or cluster
support tooling. Whole-graph compile-and-offload currently targets Slurm
(:doc:`../offloading`).

Strict dataset routes
---------------------

A :data:`~shinobi.datasets.MeasurementSetV2` access contract is never reduced to an
ordinary path because a backend was selected.  The versioned
``msv2-backend-route/v1`` profile records one of ``tested``, ``unavailable``
or ``unsupported`` for every effective backend in the flat workflow:

.. list-table::
   :header-rows: 1
   :widths: 24 20 56

   * - Route
     - Namespace mode
     - Strict MSv2 behavior
   * - ``native`` / ``venv``
     - local
     - Tested. Execution, inspection and exact recovery share the host
       namespace.
   * - ``docker`` / ``podman`` / ``apptainer`` / ``singularity``
     - identity bind
     - Tested for contained closures. The canonical closure root is added to
       the normal schema-derived mounts. Every root starts read-only and only
       this leaf's declared mutation roots become read-write; ``create``
       requires and mounts its existing parent. Docker/Podman remote daemon
       configurations are unavailable because bind sources would resolve in
       another host namespace.
   * - ``slurm``
     - unproven
     - Unavailable until submission-to-compute storage mapping and lifecycle
       authority are explicit and validated.
   * - remote ``stimela-ninja`` launch
     - remote delegated
     - The remote process replans paths, claims resources and applies the
       capability of its own selected backend; the local launcher makes no
       dataset claim. This is a CLI launch surface, not a value for a step's
       ``backend=``.

An unavailable or unsupported route is refused before a tool or scheduler
job starts. See :doc:`datasets` for the lifecycle and closure guarantees.

Choosing a backend
------------------

The built-in default is ``apptainer``. Install Apptainer on ``PATH`` and
declare an ``image`` for containerized cabs. To run a cab using host-installed
tools, select ``native`` explicitly, for example with ``stimela-ninja --backend native
run ...``, or set ``backend.default: native`` in :doc:`config`.

A backend can be selected in several places, in increasing order of specificity:

* the global default in configuration (see :doc:`config`);
* the ``--backend`` option on the ``stimela-ninja`` command line;
* a per-step ``backend=`` on :func:`@shinobi.step <shinobi.step>`;
* a ``backend=`` override passed to ``ctx.run()`` inside an orchestration
  function.

.. code-block:: python

    @step(wsclean, backend="native")
    def image(ctx):
        return ctx.run()

``stimela-ninja --backend`` is checked against the list above before anything runs.
An unrecognized backend name is rejected with the available alternatives.
A ``@pystep`` with an ``image`` runs in a container only when the resolved
backend is a container runtime; otherwise it runs in the calling process.

.. _interrupting-a-run:

Interrupting a run
------------------

Ctrl-C stops the work, not just the client -- for every backend that runs the
work *here* (``native``, ``venv``, and the four container runtimes). For the
``slurm`` backend it cancels the job, as described further down. Each
step's process gets its own session, so the interrupt goes to stimela-ninja alone, and
stimela-ninja then tears the step down deliberately: SIGTERM, a grace period, SIGKILL,
and it does not return until the process and its process group are confirmed
gone. A second interrupt skips the rest of the grace period and goes straight
to SIGKILL. It still waits for each killed step to be gone, so that it can say
it is: no time at all for a step that dies at once, and up to a few seconds
each for one that does not. Both signals go to the whole group, so a process
the tool started is stopped even when the tool itself exited on SIGTERM and it
did not -- an MPI rank, say, or a helper that ignores the signal. A member
that has exited but that nothing reaps, as under a container whose PID 1 is
not an init, counts as gone -- on Linux, where stimela-ninja can read ``/proc``, and
only if ``/proc`` is not mounted with ``hidepid``. Without ``/proc`` (macOS,
for one) or with ``hidepid``, stimela-ninja cannot tell such a group from one still
running, so it counts as running and the run exits 1. ``SIGTERM`` and
``SIGHUP`` do the same thing as Ctrl-C, which matters because giving the child
its own session is exactly what stopped a dropped ssh connection from reaching
it by accident. During a parallel recipe the same teardown reaches *every*
in-flight step, which matters because an interrupt is delivered only to the
main thread while the workers sit blocked on children that would otherwise
never hear about it. Every step is sent SIGTERM in the same sweep, so their
grace periods run together rather than one after another.

When a single step runs on its own, an interrupt that arrives while its
process is being started is held for the moment it takes to record it, then
acted on, so it cannot leave behind a process stimela-ninja did not yet know about.
That holds even if the start fails: the interrupt is still acted on. While it
is held, nothing interrupts the start itself, so one that hangs -- on a hung
filesystem, say -- cannot be interrupted until it returns. Only signals with a
Python-level handler are held, which ``stimela-ninja`` sets up; a program that uses
shinobi as a library and leaves ``SIGTERM`` at its default gets no such
holding for it.

A recipe's steps each run on a worker thread, even with one worker, and no
signal interrupts those. Once a recipe is interrupted, no further step starts,
in it or in a recipe nested in it. A step whose process is being started at
that moment is stopped as soon as stimela-ninja has recorded it. One that is still
being prepared -- its sandbox staged, its inputs hashed -- finishes that and
then does not start, so a long preparation still delays the exit. So does a
step whose Python function runs inside stimela-ninja's own process, with no container
or venv: nothing can stop it from outside, and stimela-ninja waits for it to return.
A tool that answers SIGTERM by exiting with status 0 has not finished its work,
so its step counts as interrupted and its result is not cached.

A program that uses shinobi as a library and runs several recipes at once
should know that an interrupt stops all of them: every step running in the
process is stopped, and no recipe already under way starts another. One
started afterwards is not affected.

The process group is the limit of what stimela-ninja stops. A process that left it,
for example a daemon that started a session of its own, is not part of the
step and is not stopped. If it still holds the step's output open when the
step is interrupted, stimela-ninja logs a warning, stops echoing that output, and
stops waiting for it after a couple of seconds.

An interrupted ``stimela-ninja run`` exits with status 130, whichever of the three
signals stopped it, so a script or batch job never mistakes it for a finished
run. If something could not be stopped, it exits 1 and says which step is
still running. It names, there or in the log, the pid it started or, if that
has exited, the rest of its process group, which ``pgrep -g <group>`` lists.
Once that is gone too, only the step's container can be left, and the message
gives its name, ``shinobi-...``, to look for in the runtime's own ``ps``. For a
docker or podman step, a message that names a pid or a process group gives the
container's name too. A container counts as stopped only when the runtime says
it is: if ``ps`` fails, stimela-ninja keeps asking until the grace period after the
kill runs out, then reports the container as not confirmed gone. If ``ps``
hangs, each attempt is given up after 30 seconds, so this can take minutes.

``stimela-ninja cancel`` sends the same SIGTERM to a detached ``--remote`` run, so the
teardown and the exit statuses are the same (see :ref:`cli-cancel`).

The blocking ``slurm`` backend cancels the job it is waiting for with
``scancel``, then waits for up to a minute until ``squeue`` no longer lists it.
It does not go by ``sacct``, which reports a job as cancelled while its
processes may run on for the cluster's ``KillWait``. If the job cannot be
cancelled or has not ended by then, the run exits 1 and names the job. A second
interrupt ends the wait early, with the same report if the job is still there.
Jobs a recipe has in flight are cancelled at the same time, not one after
another. An interrupt that arrives while ``sbatch`` is submitting is held until
the job's id is known, so that the job can be cancelled.

Slurm decides what belongs to a job. The tool itself always does. A process the
tool started and left behind does where Slurm tracks jobs by cgroup
(``proctrack/cgroup``, the usual choice), but with ``proctrack/linuxproc`` one
that ignores SIGTERM can outlive its job without Slurm, or stimela-ninja, seeing it.

Jobs launched with :doc:`the detached Slurm routes </offloading>` are meant to
outlive the ``stimela-ninja`` that submitted them, and an interrupt does not touch them.

Docker and podman need more than signals, and this is worth knowing if you
ever inspect a run by hand: their containers are **not** descendants of the
client. containerd-shim or conmon owns them, so killing the client (or its
whole process group) leaves the container running. stimela-ninja therefore names
every container it starts ``shinobi-<random>`` and stops it with
``<engine> rm -f``, after a ``podman kill`` for podman, whose ``rm -f`` would
otherwise wait 10 seconds for the tool to stop by itself. A tool in either
kind of container is therefore killed without a SIGTERM grace period of its
own. A container left over from something that bypassed this is findable and
removable directly::

    docker rm -f $(docker ps -qf name=shinobi-)

The ordering matters more than it sounds. A step's workspace -- the sandbox,
and the temporary directory holding a ``@pystep``'s runner and its I/O -- is
cleaned up as the run unwinds, and deleting those while the tool still has
them open does not stop the tool. It keeps writing into files that no longer
have names, and the product it leaves behind is silently incomplete: on one
real interrupted run, a 13 GB measurement set collapsed to 102 MB the moment
the orphaned writer's file descriptors closed. Teardown finishing *before*
cleanup starts is what prevents that.

The same reasoning guards the other direction. Before clearing a stale output
so a tool can rewrite it (see ``execution.clear_stale_outputs`` in
:doc:`config`), stimela-ninja checks whether any live process is still **writing**
that path, and refuses with the offending pids rather than deleting it. That
is the case a leaked container from an *earlier* run produces, where teardown
never got the chance to run at all. Readers are only warned about, not
refused: deleting a path out from under a reader is ordinary POSIX -- it
keeps the old inode -- and failing a run because a viewer or a ``tail -f``
had the previous product open would be its own bug.

Know what that check cannot see, because all three make it report *fewer*
holders than exist: it reads ``/proc``, so it is local-only and blind to a
job still running on a cluster node; it cannot read another user's
processes, which includes a rootful docker container's payload under the
default ``backend.run_as_host_user`` settings; and it looks at file
descriptors, not memory mappings, so a casacore table mapped and then closed
does not appear. It is a safety net, not a guarantee.

If a process cannot be killed -- almost always one blocked in uninterruptible
I/O, or a container runtime that will not release it -- stimela-ninja says so, names
the pid, the process group or the container left, and leaves that step's
workspace in place rather than cleaning up around something still running.
The run fails rather than reporting a clean cancellation, because something
is still going.

Getting a backend directly
--------------------------

:func:`shinobi.backends.get_backend` returns a backend instance by name, if you
need one outside the CLI:

.. code-block:: python

    from shinobi.backends import get_backend

    backend = get_backend("native")

Resource limits
----------------

When a step declares a footprint (see :doc:`recipes`), what happens to that
declaration depends on the backend -- and the difference is the difference
between a soft scheduling hint and a real limit:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Backend
     - What a declaration does
   * - ``docker`` / ``podman``
     - Emits ``--cpus`` / ``--memory``. Enforced by the container runtime: a
       runaway is killed inside its own cgroup rather than eating memory its
       siblings are using. A numeric ``cpus`` also sets the thread-pool
       variables with ``-e`` (see below).
   * - ``apptainer`` / ``singularity``
     - Emits ``--cpus`` / ``--memory``, same spelling and same effect
       (verified: ``--memory 256M`` really does produce a cgroup scope with
       ``memory.max=268435456``). Needs cgroup delegation -- cgroups v2 under
       systemd -- and delegation is **per controller**, so shinobi emits only
       the dimensions this session can enforce and warns about the rest (see
       below). A numeric ``cpus`` also sets the thread-pool variables with
       ``--env``.
   * - ``slurm``
     - Emits ``#SBATCH --cpus-per-task`` / ``--mem``, rounded up. Any
       explicitly configured ``sbatch_opts`` win over the derived values.
   * - ``native`` / ``venv``
     - **Nothing.** There is no container and no cgroup, so the declaration is
       honoured only by shinobi's own admission control -- it decides whether
       to *start* the step and cannot constrain it afterwards. If a native
       step's declaration is wrong, nothing catches it. No thread-pool
       variables are set either: the step inherits your environment as is.

The same values also feed the local scheduler's admission control, so a step's
declaration is used consistently whether it gates a thread pool or a cluster
allocation.

Thread pools follow the declaration
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A CPU limit is a cgroup quota, and the tool inside cannot see it: OpenMP and
BLAS runtimes size their thread pools from the cores they can see, which is
the whole host. Under a small quota such a pool is throttled almost every
scheduling period -- a CASA ``tclean`` capped at one core on a 96-core host ran
about 440 threads and spent 57 minutes on a PSF that takes seconds uncapped.

So a containerised step that declares a numeric ``cpus`` is also given
``OMP_NUM_THREADS``, ``OPENBLAS_NUM_THREADS`` and ``MKL_NUM_THREADS``, set to
the declaration rounded **up** to whole cores (at least one) -- the same
number Slurm's ``--cpus-per-task`` gets. ``OMP_NUM_THREADS`` sets only the
initial pool size, so a tool told a thread count explicitly (``wsclean -j``,
DDFacet's ``NCPU``) still uses that. ``cpus="all"`` sets nothing: it has no
number to give.

A value you set yourself wins, variable by variable (an empty value counts as
unset):

- ``apptainer`` / ``singularity``: an ``APPTAINERENV_``/``SINGULARITYENV_``
  form of the variable already reaches the container ahead of everything else,
  so shinobi emits nothing for it. A plain variable in your shell is forwarded
  with ``--env``, so that it beats a value the image sets (see below). Under
  ``APPTAINER_CLEANENV`` or ``APPTAINER_CONTAINALL`` (or the ``SINGULARITY_``
  spellings) a plain variable never reaches the container and is not
  forwarded; only the prefixed forms count as yours there.
- ``docker`` / ``podman`` pass no host environment, so a value you set is
  forwarded with ``-e``.

A Slurm job script is judged against the environment it is compiled in, which
``sbatch`` hands on to the job by default.

This is sizing, not enforcement, so it applies even where ``--cpus`` is not
emitted -- a session without the ``cpu`` controller, or
``execution.enforce_resources: never``.

Images can set these variables too. Under apptainer a variable set in the
image's ``%environment`` overrides one merely passed through from your shell,
while ``--env`` and the ``APPTAINERENV_``/``SINGULARITYENV_`` forms override
the image -- which is why shinobi forwards your shell's value rather than
relying on pass-through. Under docker and podman ``-e`` likewise overrides an
image's ``ENV``. So with ``limit_threads`` on, an image's own setting of these
variables never survives: the container gets your value or the declared count.
A container pystep that assigns ``os.environ`` before importing a threaded
library replaces the value for itself.

To leave a container's thread environment exactly as the runtime and image
make it -- the only way to keep the image's own setting -- set
``execution.limit_threads: false`` (see :doc:`config`). A ``--config`` file
applies to every container the run launches.

Partial cgroup delegation
~~~~~~~~~~~~~~~~~~~~~~~~~~

A rootless runtime can only apply the controllers systemd delegated to your
user session, and a shared HPC box very often delegates ``memory pids`` and
not ``cpu`` -- which is precisely where you most want enforcement and least
able to change the delegation policy. Handing such a host ``--cpus`` makes it
refuse to create the container at all::

    FATAL:   container creation failed: while applying cgroups config: ...
    .../apptainer-3628201.scope/cpu.max: no such file or directory

Under the default ``execution.enforce_resources: auto``, Shinobi probes the
delegated set and emits each dimension on its own merits: memory limits are
still applied, and one warning per run says which flags were dropped and why.
A run that fails this way anyway (under ``always``, or on a runtime whose
reach could not be probed) gets the cause and the remedy spelled out instead
of the raw ``openat2`` message. See :doc:`config` for the setting and how to
inspect your own delegation.

Verification status
--------------------

The ``native``, ``docker``, ``podman``, and ``apptainer`` paths were
verified with real runtimes and bind-mounted host data.

Both Slurm paths -- the ``slurm`` step backend and the separate
compile-and-offload path (:doc:`../offloading`) -- were verified against a
real Slurm cluster. What differs is how much of that a test run re-checks:
the offload path has automated live coverage (``tests/test_slurm_live.py``
against the throwaway cluster in ``tests/slurm_live/``, skipped unless it
is up), while the step backend's automated tests mock the
``sbatch``/``sacct`` calls (``tests/test_slurm_backend.py``). Both live
setups are single-node. They do not establish multi-node scheduling or
cross-node shared-storage qualification. Detached worker qualification is
recorded separately for the exact shared tree (:doc:`../offloading`); it does
not qualify the blocking step backend.

FITS contract routes
--------------------

Strict FITS access qualifies the same local namespace routes as MSv2: native,
venv, Docker, Podman, Apptainer and Singularity. Container WRITE/CREATE binds
the existing parent directory read-write to support replacement by rename;
existing sibling inputs retain nested read-only mounts. A non-owned absent
target exposed by that parent cannot be protected and causes a prelaunch
refusal. See :doc:`datasets` for the complete FITS boundary.

Slurm support uses detached compute workers with a pinned shared-storage
qualification, independently of the tool backend selected inside each
allocation. The blocking ``slurm`` tool backend and remote container daemons
remain unqualified. Install ``fits`` in every environment performing
inspection; the tool image's packages are independent of that requirement.
