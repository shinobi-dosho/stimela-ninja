from __future__ import annotations

import dataclasses
import functools
import importlib
import importlib.util
import json
import os
import re
import shlex
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import NoReturn

import click

import shinobi
from shinobi._state_cli import state
from shinobi.backends import registered_backend_names
from shinobi.backends._stream import TeardownIncomplete, exception_behind, forget_unconfirmed, install_signal_handlers, still_running, terminate_all
from shinobi.clickutil import build_options, input_files_argument, resolve_inputs
from shinobi.config import AppConfig
from shinobi.dag import graph_nodes, render_dag, render_step
from shinobi.datasets import refuse_msv4_execution, refuse_msv4_model
from shinobi.backends._stream import set_capture_limits
from shinobi.logsetup import setup_file_logging
from shinobi.exceptions import ShinobiError
from shinobi.graph import RecipeGraphError, RecipeNotOffloadableError
from shinobi.offload import (
    OffloadCompileError,
    WorkerSubmissionError,
    compile_slurm,
    prepare_worker_slurm,
    status_ssh,
    submit_slurm,
    submit_worker_slurm,
)
from shinobi.offload.ssh import MAX_CANCEL_WAIT
from shinobi.storage import SharedStorageError
from shinobi.steps.dispatch import _dispatch, _prepare_step_preview
from shinobi.steps.schema import Cab, Recipe, Scope, StepRef, paths_overlap


@click.group(name="stimela-ninja")
@click.option("--config", "config_file", default=None, help="Path to a config file.")
@click.option("--backend", "backend", default=None, help="Override the default backend.")
@click.option("--log-file", "log_file", default=None, help="Log filename, created under the log directory. Overrides AppConfig.log.file.")
@click.option("--log-dir", "log_dir", default=None, help="Directory log files are written to. Overrides AppConfig.log.dir.")
@click.option(
    "--log-level",
    "log_level",
    default=None,
    type=click.Choice(["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"], case_sensitive=False),
    help="Logging verbosity. Overrides AppConfig.log.level.",
)
@click.pass_context
def main(
    ctx: click.Context,
    config_file: str | None,
    backend: str | None,
    log_file: str | None,
    log_dir: str | None,
    log_level: str | None,
) -> None:
    """stimela-ninja -- the shinobi (Stimela Ninja) CLI."""
    overrides: dict = {}
    if backend:
        # Checked here, at the door, because an unrecognised name does not
        # reliably fail later. A cab reaches `get_backend` and raises, but a
        # `@pystep` never does: its adapter matches the resolved name against
        # `CONTAINER_RUNTIMES` (and `"venv"`) and *falls through to running
        # the function in-process* on anything else. So `--backend
        # singularity` on a CASA pystep didn't say "no such backend" -- it
        # ran the containerised step on the host and surfaced as
        # `ModuleNotFoundError: No module named 'casatasks'`, which points
        # at everything except the actual mistake. A typo in the one place
        # the user typed it should be answered where they typed it.
        known = registered_backend_names()
        if backend not in known:
            raise click.BadParameter(f"unknown backend {backend!r} (available: {', '.join(known)})", param_hint="'--backend'")
        overrides["backend"] = {"default": backend}
    log_overrides = {key: value for key, value in (("file", log_file), ("dir", log_dir), ("level", log_level)) if value is not None}
    if log_overrides:
        overrides["log"] = log_overrides
    ctx.obj = AppConfig.load(config_file=config_file, **overrides)
    setup_file_logging(ctx.obj.log)
    set_capture_limits(ctx.obj.log.capture_head_lines, ctx.obj.log.capture_tail_lines)
    ctx.meta["backend_override"] = backend
    ctx.meta["config_file"] = config_file
    ctx.meta["remote_group_flags"] = _forwarded_group_flags(
        backend=backend,
        log_file=log_file,
        log_dir=log_dir,
        log_level=log_level,
    )
    # The CLI owns the process, so it is the CLI's job to make every way a run
    # ends -- not just Ctrl-C -- stop the work as well. Deliberately not done
    # on import: a library caller embedding shinobi keeps its own handlers.
    install_signal_handlers()


@main.command()
def version() -> None:
    """Print the shinobi version."""
    click.echo(shinobi.__version__)


@main.group("workspace")
def workspace_group() -> None:
    """Inspect and reconcile durable scientific-workspace ownership."""


@workspace_group.command("inspect")
@click.option("--workdir", type=click.Path(exists=True, file_okay=False, path_type=Path), default=".", help="Workspace to inspect.")
@click.option("--workflow-id", help="Inspect one exact workflow when compatible readers share the workspace.")
def workspace_inspect(workdir: Path, workflow_id: str | None) -> None:
    """Read the current owner and its verified liveness without changing it."""
    from shinobi.ownership import inspect_ownership

    state = inspect_ownership(workdir, workflow_id)
    if state.owner is None:
        click.echo(f"workspace: {state.liveness} ({state.detail})")
        return
    click.echo(f"workspace: {state.liveness}")
    click.echo(f"  workflow: {state.owner.workflow_id}")
    click.echo(f"  kind: {state.owner.kind}")
    click.echo(f"  authority: {state.owner.workspace}")
    click.echo(f"  registry: {state.owner.registry}")
    if state.owner.submission:
        click.echo(f"  submission: {state.owner.submission}")
    click.echo(f"  evidence: {state.detail}")


@workspace_group.command("reconcile")
@click.option("--workdir", type=click.Path(exists=True, file_okay=False, path_type=Path), default=".", help="Workspace to reconcile.")
@click.option("--workflow-id", help="Reconcile one exact workflow when compatible readers share the workspace.")
def workspace_reconcile(workdir: Path, workflow_id: str | None) -> None:
    """Release an owner only when storage/scheduler evidence proves it dead."""
    from shinobi.ownership import WorkspaceOwnershipError, reconcile_ownership

    try:
        state = reconcile_ownership(workdir, workflow_id)
    except WorkspaceOwnershipError as exc:
        raise click.ClickException(str(exc)) from None
    if state.owner is None:
        click.echo("workspace: already free")
    else:
        click.echo(f"workspace: released {state.owner.kind} workflow {state.owner.workflow_id} ({state.detail})")


@workspace_group.command("release")
@click.option("--workdir", type=click.Path(exists=True, file_okay=False, path_type=Path), default=".", help="Workspace whose owner is to be released.")
@click.option("--workflow-id", required=True, help="Exact recorded workflow identity.")
@click.option("--force", is_flag=True, help="Release a live or uncertain owner after verifying its exact workflow identity; may expose live data to concurrent mutation.")
def workspace_release(workdir: Path, workflow_id: str, force: bool) -> None:
    """Explicitly release an exact owner; live/uncertain owners need --force."""
    from shinobi.ownership import WorkspaceOwnershipError, inspect_ownership, release_workspace

    try:
        state = inspect_ownership(workdir, workflow_id)
        if state.owner is None:
            if state.liveness != "free":
                raise WorkspaceOwnershipError(f"refusing to release workspace ownership: ownership is {state.liveness} ({state.detail})")
            click.echo("workspace: already free")
            return
        if state.owner.workflow_id != workflow_id:
            raise WorkspaceOwnershipError(f"workspace is owned by workflow {state.owner.workflow_id}, not {workflow_id}")
        if state.liveness != "dead" and not force:
            raise WorkspaceOwnershipError(
                f"refusing to release workflow {workflow_id}: ownership is {state.liveness} ({state.detail}); "
                "use 'workspace reconcile' for a proven-dead owner or repeat with --force after cancelling live work"
            )
        removed = release_workspace(workdir, workflow_id)
    except WorkspaceOwnershipError as exc:
        raise click.ClickException(str(exc)) from None
    click.echo("workspace: released" if removed else "workspace: already free")


@main.command("cab")
@click.argument("cab_file")
@click.argument("cab_name")
def show_cab(cab_file: str, cab_name: str) -> None:
    """Show a cab's schema, as loaded from a scabha-dialect YAML FILE."""
    from shinobi.loaders.yaml_cab import load_file

    cabs = load_file(cab_file)
    if cab_name not in cabs:
        raise click.ClickException(f"no such cab '{cab_name}' in {cab_file}")
    click.echo(cabs[cab_name].model_dump_json(indent=2))


@main.group("cabs")
def cabs_group() -> None:
    """Look up cabs by name across installed `shinobi.cabs` providers
    (e.g. `dosho`), instead of pointing at a specific YAML file (see the
    path-based `cab` command above for that)."""


@cabs_group.command("list")
def list_cabs() -> None:
    """List every cab name, grouped by the provider that supplies it."""
    from shinobi.cabs import list_cabs as _list_cabs

    by_provider = _list_cabs()
    if not by_provider:
        raise click.ClickException("no shinobi.cabs providers installed")
    for provider, names in by_provider.items():
        click.echo(f"{provider}:")
        for name in names:
            click.echo(f"  {name}")


@cabs_group.command("show")
@click.argument("cab_name")
def show_cab_by_name(cab_name: str) -> None:
    """Show a cab's schema, resolved by name across installed providers."""
    from shinobi.cabs import get as _get_cab
    from shinobi.exceptions import CabLoadError

    try:
        cab = _get_cab(cab_name)
    except CabLoadError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(cab.model_dump_json(indent=2))


def _resolve_target(target: str):
    """Resolve 'path/to/file.py:name' or 'dotted.module.path:name' into the
    Scope or StepRef it names.
    """
    if ":" not in target:
        raise click.ClickException(f"target must be 'path:name', got {target!r}")
    location, attr = target.rsplit(":", 1)

    try:
        if os.path.isfile(location):
            name = Path(location).stem
            spec = importlib.util.spec_from_file_location(name, location)
            module = importlib.util.module_from_spec(spec)
            # Register before exec so pydantic can resolve the module's own
            # forward-ref annotations (every module here uses `from __future__
            # import annotations`, so model field types are strings that pydantic
            # resolves lazily against sys.modules[__module__]).
            sys.modules[name] = module
            spec.loader.exec_module(module)
        else:
            module = importlib.import_module(location)
    except (ValueError, TypeError) as exc:
        raise click.ClickException(f"invalid target definition {target!r}:\n{exc}") from None

    try:
        definition = getattr(module, attr)
    except AttributeError:
        raise click.ClickException(f"no '{attr}' in {location}") from None

    from shinobi.builders import RecipeBuilder

    if isinstance(definition, RecipeBuilder):
        return definition

    from shinobi.cabs import adapt_definition

    try:
        return adapt_definition(definition)
    except (TypeError, ValueError) as exc:
        raise click.ClickException(f"invalid target definition {target!r}:\n{exc}") from None


def _require_runnable(target: str, scope: Scope, func) -> None:
    """Refuse a resolved target that has nothing to run: a bare `Scope`
    that is neither a `Cab` nor a `Recipe` and carries no function.
    """
    if func is None and not isinstance(scope, (Cab, Recipe)):
        raise click.ClickException(f"{target!r} is a bare Scope with no function to run; target a Cab, Recipe, @shinobi.step or @shinobi.pystep")
    refuse_msv4_execution(scope, error=click.ClickException)


def _builder_options(builder, ctx):
    """Check generated spellings against each other and actual outer controls."""
    options = build_options(builder.inputs_model, enforce_required=False)
    seen = {"--help", "-h"}
    for param in ctx.command.params:
        if isinstance(param, click.Option):
            seen.update(param.opts + param.secondary_opts)
    for option in options:
        for spelling in option.opts + option.secondary_opts:
            if spelling in seen:
                raise click.ClickException(f"recipe builder option {spelling!r} collides with another option")
            seen.add(spelling)
    return options


def _construct_builder(builder, input_files, overrides):
    refuse_msv4_model(builder.inputs_model, label=builder.__name__, direction="builder input", error=click.ClickException)
    values = resolve_inputs(builder.inputs_model, input_files, overrides)
    try:
        inputs = builder.validate_inputs(values)
        arguments = inputs.model_dump(mode="json")
        return builder.build(inputs), arguments
    except (ValueError, TypeError, OSError) as exc:
        raise click.ClickException(f"cannot construct recipe: {exc}") from None


def _forwarded_run_flags(*, quiet: bool, provenance: bool | None, sandbox: bool | None) -> list[str]:
    """Reconstruct the argv form of the `stimela-ninja run` options that mean the
    same thing on the remote host as they do locally.

    They have to be rebuilt rather than read off `ctx.args`: click consumes
    every option `run` declares into a typed parameter, so `ctx.args` (under
    `ignore_unknown_options`/`allow_extra_args`) holds only the *unknown*
    extras -- the target's own derived parameters. Anything `run` declares
    and doesn't forward is silently dropped, which is exactly what these
    three used to be.

    The tri-state pairs forward their negative form too: `--no-provenance`
    is a deliberate override of everything the remote `AppConfig.provenance`
    turns on, not the same thing as saying nothing.
    """
    flags: list[str] = []
    if quiet:
        flags.append("--quiet")
    if provenance is not None:
        flags.append("--provenance" if provenance else "--no-provenance")
    if sandbox is not None:
        flags.append("--sandbox" if sandbox else "--no-sandbox")
    return flags


def _forwarded_group_flags(
    *,
    backend: str | None,
    log_file: str | None,
    log_dir: str | None,
    log_level: str | None,
) -> list[str]:
    """Reconstruct portable, explicitly supplied top-level options.

    These options belong before ``run`` on the remote command line.  Only
    explicit values travel: when an option is absent, the remote host's own
    AppConfig remains authoritative.  ``--config`` is deliberately absent;
    its path names a local file and ``_run_remote`` refuses it rather than
    silently loading one file locally and another (or none) remotely.
    """
    flags: list[str] = []
    for option, value in (
        ("--backend", backend),
        ("--log-file", log_file),
        ("--log-dir", log_dir),
        ("--log-level", log_level),
    ):
        if value is not None:
            flags.extend((option, value))
    return flags


def _venv_source(venv_lock: str | None, venv_packages: tuple[str, ...], pyfile: Path, *, provisioning: bool):
    """Decide what a `--venv` should provision from, in precedence order.

    Explicit beats discovered, and packages beat a lock only because both
    cannot be given at once -- naming a lock *and* a package list is two
    different declarations of one environment, which is refused rather than
    merged.

    The fallback differs by mode, and that asymmetry is the point:

    - **`sync`** with nothing named and no lock nearby falls back to
      `stimela-ninja==<this version>`. In `stimela-ninja run --remote` stimela-ninja *is* the
      launcher, so this is the one package the remote demonstrably needs, and
      the version is a fact this process knows rather than a guess. It is a
      version number resolved fresh by the remote's uv, not a copy of
      anything local.
    - **`use`** falls back to nothing. It has no business inventing an
      environment identity to go looking for; with no lock and no packages it
      simply does the legacy `venv/`/`.venv/` search, at no ssh cost.
    """
    from shinobi.offload.remote_venv import discover_lock, launcher_source, lock_source_for, package_source

    if venv_lock and venv_packages:
        raise ValueError("--venv-lock and --venv-package are two different declarations of one environment; pass one")
    if venv_packages:
        return package_source(venv_packages)
    if venv_lock:
        return lock_source_for(Path(venv_lock))
    discovered = discover_lock(pyfile)
    if discovered is not None:
        return discovered
    return launcher_source() if provisioning else None


def _run_remote(
    ctx: click.Context,
    target: str,
    *,
    dryrun: bool,
    cache_dir: str | None,
    no_cache: bool,
    quiet: bool,
    provenance: bool | None,
    sandbox: bool | None,
    remote: str,
    venv: str | None,
    venv_lock: str | None,
    venv_packages: tuple[str, ...],
    add_venv: bool | None,
    include_paths: tuple[str, ...],
) -> None:
    """`stimela-ninja run TARGET --remote user@host:/path`: sync TARGET's file plus
    its statically-discoverable cab deps to the remote host and launch it
    there, detached. Deliberately skips `_resolve_target` (which would exec
    the module locally) -- the whole point is running on a host that may
    have dependencies the local machine doesn't.
    """
    if dryrun:
        raise click.ClickException("--remote and --dryrun are mutually exclusive")
    if cache_dir or no_cache:
        raise click.ClickException("--cache-dir/--no-cache apply to local runs only; configure caching via the remote host's own AppConfig")
    if ctx.meta.get("config_file") is not None:
        raise click.ClickException(
            "--config cannot be used with --remote: it names a local file that is not synced; configure the remote host or use portable command-line overrides such as --backend"
        )

    # Resolved here rather than left to `launch_remote`, for two reasons: a
    # pair of flags asking for different environments should be refused
    # before anything is rsynced, and the deprecation belongs on stderr in
    # click's voice rather than as a DeprecationWarning python hides by
    # default -- an operator who never sees it never migrates.
    from shinobi.offload.remote_venv import resolve_venv_mode

    try:
        venv_mode, deprecation = resolve_venv_mode(venv, add_venv)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from None
    if deprecation:
        click.echo(f"warning: {deprecation}", err=True)

    if ":" not in target:
        raise click.ClickException(f"target must be 'path:name', got {target!r}")
    location, attr = target.rsplit(":", 1)
    if not os.path.isfile(location):
        raise click.ClickException("--remote only supports a local file target ('path/to/file.py:name'), not a dotted module path")

    from shinobi.offload.ssh import find_cab_deps, launch_remote, parse_remote, sync_to_remote

    pyfile = Path(location).resolve()
    try:
        deps, scan_warnings = find_cab_deps(pyfile)
    except SyntaxError as exc:
        raise click.ClickException(f"cannot parse {pyfile}: {exc}") from None
    for w in scan_warnings:
        click.echo(f"warning: {w} -- pass it via --include if it must be synced", err=True)
    if not deps:
        click.echo(
            "note: only the target file and any statically-discovered cab deps are synced; use --include for anything else the recipe reads",
            err=True,
        )

    extra = [Path(p).resolve() for p in include_paths]
    all_paths = [pyfile, *deps, *extra]
    # Common root of everything being synced, not just pyfile's own directory
    # -- real recipes keep cabs in sibling/parent dirs (a shared cabs/
    # folder, an _include: ../lib/foo.yml), which a "must be under the
    # target file's directory" check would wrongly reject.
    base_dir = Path(os.path.commonpath([str(p) for p in all_paths]))
    if base_dir.is_file():
        base_dir = base_dir.parent
    if str(base_dir) == base_dir.anchor:
        raise click.ClickException("target file and its deps don't share a common directory; pass a narrower --include or restructure the recipe")

    try:
        remote_spec = parse_remote(remote)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from None

    rel_paths = [p.relative_to(base_dir) for p in all_paths]
    sync_to_remote(base_dir, rel_paths, remote_spec)

    # After the target is synced, before it is launched. Provisioning can
    # take minutes and can fail, and doing it here means a failure lands
    # before a detached process exists to be confused about.
    from shinobi.offload.remote_venv import VENV_SYNC, unpinned
    from shinobi.offload.ssh import resolve_remote_venv

    try:
        source = _venv_source(venv_lock, venv_packages, pyfile, provisioning=venv_mode == VENV_SYNC)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from None
    if source is not None:
        click.echo(f"venv: {source.describe()}", err=True)
        loose = unpinned(source.specs)
        if loose:
            # `env_id` names the spec, not what it resolves to, so an
            # unpinned one describes an environment that can differ between
            # two provisions sharing a directory. Allowed -- someone may
            # genuinely want current -- but not silently.
            click.echo(
                f"venv: {', '.join(loose)} names no exact version, so this environment's id describes what was asked for, not what was installed; pin with == for a stable id",
                err=True,
            )
    try:
        resolved = resolve_remote_venv(remote_spec, venv_mode, source)
    except ShinobiError as exc:
        # Invariant 7: a `sync` that cannot provision fails the launch. As a
        # ClickException rather than a traceback -- every one of these is a
        # condition on the remote host with something for the operator to do
        # about it, not a bug in stimela-ninja.
        raise click.ClickException(str(exc)) from None
    for note in resolved.notes:
        click.echo(f"venv: {note}", err=True)

    remote_target = f"{pyfile.relative_to(base_dir)}:{attr}"
    # `stimela-ninja run`'s own flags first, then `ctx.args` (the target's derived
    # parameters). Order is what keeps them separable: a target parameter
    # taking a value can't swallow a trailing `--sandbox` if the flags never
    # trail it.
    run_argv = ["--static-target-only", *_forwarded_run_flags(quiet=quiet, provenance=provenance, sandbox=sandbox), *ctx.args]
    launcher = ["stimela-ninja", *ctx.meta.get("remote_group_flags", ()), "run"]
    handle = launch_remote(remote_spec, remote_target, run_argv, venv=venv_mode, venv_path=resolved.path, launcher=launcher)

    from shinobi.offload.tracking import publish_handle

    try:
        handle_path = publish_handle(Path.cwd(), {"engine": "ssh", "name": f"{pyfile.stem}.{attr}", **dataclasses.asdict(handle)})
    except OSError as exc:
        # The run is already going; say where, whatever became of the handle.
        raise click.ClickException(
            f"launched on {remote_spec.host} (detached, pid={handle.pid}, log {handle.path.rstrip('/')}/{handle.log_file}), but {_handle_failure(Path.cwd(), handle.launch_id, exc)}"
        ) from None
    short_id = handle.launch_id[:8]
    click.echo(f"launched on {remote_spec.host} (detached, pid={handle.pid}, id={short_id})")
    click.echo(f"  handle: {handle_path}")
    click.echo(f"  watch:  stimela-ninja logs {short_id} --follow")
    click.echo(f"  stop:   stimela-ninja cancel {short_id}")
    click.echo("  list:   stimela-ninja runs")


def _exit_interrupted(ctx: click.Context, message: str, exc: BaseException) -> NoReturn:
    """End an interrupted `stimela-ninja run`: exit 130 with `message`, or exit 1 if
    anything could not be stopped.

    The two must stay distinct: exit 1 is a failure the user has to act on,
    because something is *still running*. A further interrupt can replace the
    `TeardownIncomplete` that said so, hence the look behind `exc`.
    """
    # A backstop: whoever held the interrupt has normally torn its own child
    # down on the way out, and this costs nothing when there is none.
    terminate_all(reason="interrupted")
    incomplete = exception_behind(exc, TeardownIncomplete)
    if incomplete is not None:
        raise click.ClickException(str(incomplete)) from None
    if running := still_running():
        raise click.ClickException(f"{message}, but {', '.join(running)} could not be stopped; see the log") from None
    click.echo(message, err=True)
    ctx.exit(130)  # the conventional shell code for death by SIGINT


def _exits_130_when_interrupted(command):
    """Make an interrupt anywhere in `stimela-ninja run` exit 130, not only one during
    dispatch: click turns one it sees itself into `Aborted!` and exit 1.
    """

    @functools.wraps(command)
    def wrapped(ctx: click.Context, target: str, **kwargs):
        forget_unconfirmed()
        try:
            return command(ctx, target, **kwargs)
        except (KeyboardInterrupt, click.Abort) as exc:
            if exception_behind(exc, KeyboardInterrupt) is None:
                raise  # an abort of another kind, such as end of input at a prompt
            message = f"'{target}' interrupted"
            if kwargs["remote"]:
                message += f"; it may already have been launched on {kwargs['remote']}"
            _exit_interrupted(ctx, message, exc)

    return wrapped


@main.command(
    "run",
    context_settings={"ignore_unknown_options": True, "allow_extra_args": True},
    add_help_option=False,
    no_args_is_help=True,
)
@click.argument("target")
@click.option(
    "--dryrun",
    is_flag=True,
    help="Show what would run, without running it: a recipe's graph, or a single step's command line or function call.",
)
@click.option("--dryrun-details", is_flag=True, help="For a recipe, include parameter previews and filesystem access reasons; requires --dryrun.")
@click.option(
    "--cache-dir",
    "cache_dir",
    default=None,
    help="Directory for step-level result caching (see shinobi.cache). Only takes effect for a "
    "step that has caching enabled some other way (its own Scope.cache, an enclosing recipe's, "
    "or AppConfig.cache.enabled) -- this option alone doesn't turn caching on.",
)
@click.option(
    "--no-cache",
    "no_cache",
    is_flag=True,
    help="Disable step-level caching for this run, regardless of AppConfig/Scope cache settings.",
)
@click.option(
    "--quiet",
    "quiet",
    is_flag=True,
    help="Don't live-echo running cabs' stdout/stderr (native/container backends only) -- "
    "restores the old behavior of a silent run followed by one dump of captured output at "
    "the end. Overrides AppConfig.log.stream for this invocation.",
)
@click.option(
    "--provenance/--no-provenance",
    "provenance",
    default=None,
    help="Turn reproducible-run provenance on or off for this run: digest-pin container images before "
    "running (pin-then-run) and write a run manifest under AppConfig.provenance.dir. Sets both, "
    "overriding AppConfig.provenance; off by default. For a manifest without pinning, set "
    "provenance.manifest in config instead.",
)
@click.option(
    "--sandbox/--no-sandbox",
    "sandbox",
    default=None,
    help="Run each step with its cwd inside a private scratch dir (AppConfig.sandbox.dir); on "
    "success only declared outputs are moved back to the workspace and auxiliary droppings "
    "(tool logfiles etc.) are deleted with the scratch dir. Off by default -- overrides "
    "AppConfig.sandbox.enabled for this invocation.",
)
@click.option(
    "--remote",
    "remote",
    default=None,
    help="Launch on a remote host instead of locally: 'user@host:/path'. Syncs the target file and its statically-discoverable cab deps, then runs detached -- see `stimela-ninja status`. Explicit --backend/--log-* and --provenance/--sandbox/--quiet options are forwarded; --config, --dryrun, and --cache-dir/--no-cache are refused.",
)
@click.option(
    "--venv",
    "venv",
    type=click.Choice(["off", "use", "sync"]),
    default=None,
    help="With --remote, what to do about the remote Python environment: 'use' (default) activates a provisioned environment matching the lock if there is one, else venv/bin/activate or .venv/bin/activate under the remote path, warning on stderr if there is nothing; 'sync' provisions that environment from the lock first, with uv; 'off' sources nothing.",
)
@click.option(
    "--venv-lock",
    "venv_lock",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help="With --venv sync/use, the uv.lock (or requirements.txt) to provision the remote environment from. Defaults to the nearest one above the target file.",
)
@click.option(
    "--venv-package",
    "venv_packages",
    multiple=True,
    default=(),
    help="With --venv sync/use, a package to provision the remote environment with, e.g. 'caracal==2.0.1'. Repeatable. For the common case of no repository and no lockfile; defaults to the running stimela-ninja's own version. Mutually exclusive with --venv-lock.",
)
@click.option(
    # Kept for one release as the deprecated spelling of `--venv use/off`.
    # `default=None`, not `True`: a boolean default is indistinguishable from
    # a caller who typed `--add-venv`, and telling those apart is the only
    # way to notice `--venv off --add-venv` asking for two environments.
    "--add-venv/--no-add-venv",
    "add_venv",
    default=None,
    hidden=True,
    help="Deprecated alias for --venv use/--venv off.",
)
@click.option(
    "--overwrite-step",
    "overwrite_step",
    multiple=True,
    metavar="STEP",
    help="Invalidate STEP and downstream cached results before running; nested paths such as branch.image are accepted. "
    "For a strict MeasurementSetV2 CREATE step, also delete its existing dataset. Repeatable. Usually spelled '--overwrite STEP'; this long form is for a "
    "target that has its own 'overwrite' parameter.",
)
@click.option(
    "--include",
    "include_paths",
    multiple=True,
    type=click.Path(exists=True),
    help="With --remote, additional files/dirs to sync alongside the target and its "
    "discovered cab deps -- needed for orchestration code (StepRef/@shinobi.step) that "
    "reads local files the static cab-dep scan can't see, or for cabs it can't resolve.",
)
@click.option("--static-target-only", is_flag=True, hidden=True)
@click.pass_context
@_exits_130_when_interrupted
def run(
    ctx: click.Context,
    target: str,
    dryrun: bool,
    dryrun_details: bool,
    cache_dir: str | None,
    no_cache: bool,
    quiet: bool,
    provenance: bool | None,
    sandbox: bool | None,
    remote: str | None,
    venv: str | None,
    venv_lock: str | None,
    venv_packages: tuple[str, ...],
    add_venv: bool | None,
    overwrite_step: tuple[str, ...],
    include_paths: tuple[str, ...],
    static_target_only: bool,
) -> None:
    """Run a Cab, Recipe, or @shinobi.step TARGET ('path/to/file.py:name'
    or 'pkg.mod:name').

    [OPTIONS] are derived from the target's own parameters -- run
    `stimela-ninja run TARGET --help` to see them. YAML files after TARGET supply
    the same inputs, in order, under any options typed.
    """
    if target in ("-h", "--help"):
        click.echo(ctx.get_help())
        ctx.exit()

    if dryrun_details and not dryrun:
        raise click.UsageError("--dryrun-details requires --dryrun")

    if remote and overwrite_step:
        raise click.ClickException("--overwrite-step is not forwarded by --remote; use --overwrite STEP instead, which is forwarded")
    if remote:
        _run_remote(
            ctx,
            target,
            dryrun=dryrun,
            cache_dir=cache_dir,
            no_cache=no_cache,
            quiet=quiet,
            provenance=provenance,
            sandbox=sandbox,
            remote=remote,
            venv=venv,
            venv_lock=venv_lock,
            venv_packages=venv_packages,
            add_venv=add_venv,
            include_paths=include_paths,
        )
        return

    obj = _resolve_target(target)
    from shinobi.builders import RecipeBuilder

    builder = obj if isinstance(obj, RecipeBuilder) else None
    if builder is not None and static_target_only:
        raise click.ClickException("SSH remote execution supports static targets only; recipe builders are not supported")

    if builder is not None:
        scope, func, params = builder, None, {}
    elif isinstance(obj, StepRef):
        scope: Scope = obj.step
        func = obj.func
        params = obj.params
    elif isinstance(obj, Scope):
        scope, func, params = obj, None, {}
    else:
        raise click.ClickException(f"{target!r} is neither a Cab, Recipe, nor a @shinobi.step function")

    target_options = _builder_options(builder, ctx) if builder else build_options(scope.inputs_model, enforce_required=False)
    # `--overwrite STEP` is taken from the target's arguments only when the
    # target has no `overwrite` parameter of its own (many tools do); the
    # parameter wins, and `--overwrite-step` is the unambiguous spelling.
    overwrite_steps = list(overwrite_step)
    target_args = list(ctx.args)
    if not any("--overwrite" in option.opts for option in target_options):
        remaining = []
        position = 0
        while position < len(target_args):
            token = target_args[position]
            if token == "--overwrite":
                if position + 1 >= len(target_args):
                    raise click.ClickException("--overwrite needs a step name")
                overwrite_steps.append(target_args[position + 1])
                position += 2
                continue
            if token.startswith("--overwrite="):
                overwrite_steps.append(token.split("=", 1)[1])
            else:
                remaining.append(token)
            position += 1
        target_args = remaining
    if overwrite_steps and dryrun:
        raise click.ClickException("--overwrite deletes data before running and cannot be combined with --dryrun")

    def _callback(_input_files=(), **kwargs):
        nonlocal scope
        # Refused here rather than at resolution so `--help` still lists
        # the scope's parameters.
        if builder is None:
            _require_runnable(target, scope, func)
        builder_origin = None
        if builder is not None:
            scope, arguments = _construct_builder(builder, _input_files, kwargs)
            builder_origin = {"target": target, "arguments": arguments}
            call_kwargs = {}
        else:
            # Per-step constants from a StepRef go under the files and flags;
            # inputs nobody supplied keep the inputs_model's own defaults.
            call_kwargs = resolve_inputs(scope.inputs_model, _input_files, kwargs, base=params)

        if dryrun:
            if isinstance(scope, Recipe):
                try:
                    click.echo(render_dag(graph_nodes(scope, call_kwargs, workspace=Path.cwd()), details=dryrun_details, width=shutil.get_terminal_size((120, 24)).columns))
                except (RecipeGraphError, ValueError, ShinobiError) as exc:
                    raise click.ClickException(str(exc)) from None
            else:
                try:
                    prepared = _prepare_step_preview(scope, func, call_kwargs, backend=ctx.meta.get("backend_override"), config=ctx.obj)
                    preview = render_step(scope, func, prepared)
                except ShinobiError as exc:
                    raise click.ClickException(str(exc)) from None
                click.echo(preview)
            return

        backend = ctx.meta.get("backend_override")
        cache = False if no_cache else None
        config = ctx.obj or AppConfig.load()
        stream = False if quiet else None
        stream_enabled = False if quiet else config.log.stream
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
                _config=ctx.obj,
                _provenance_target=target,
                _builder_origin=builder_origin,
                overwrite_steps=tuple(overwrite_steps),
                **call_kwargs,
            )
        except (ShinobiError, RecipeGraphError) as exc:
            raise click.ClickException(str(exc)) from None
        except TeardownIncomplete as exc:
            # Not an ordinary interrupt: see `_exit_interrupted`.
            raise click.ClickException(str(exc)) from None
        except KeyboardInterrupt as exc:
            _exit_interrupted(ctx, f"'{scope.name}' interrupted", exc)
        # When streaming happened, every line already printed live as it
        # ran -- dumping the same captured text again here would just
        # repeat it. Only fall back to the old one-shot dump when
        # streaming was off (--quiet, or config.log.stream=False), or on a
        # cache hit that never actually ran anything (so nothing was ever
        # streamed regardless of the setting).
        if not stream_enabled or result.cached:
            if result.stdout:
                click.echo(result.stdout)
            if result.stderr:
                click.echo(result.stderr, err=True)
        if not result.success:
            raise click.ClickException(f"'{scope.name}' exited with status {result.returncode}")

    inner = click.Command(
        name=target,
        params=[input_files_argument(), *target_options],
        callback=_callback,
        help=scope.info,
    )
    # Outside standalone mode click does not exit on `ctx.exit(code)`: it
    # returns the code. Dropping it reported an interrupted run as a success.
    status = inner.main(args=target_args, prog_name=f"{ctx.info_name} {target}", standalone_mode=False)
    if status:
        ctx.exit(status)


@main.command("replay")
@click.argument("run_manifest", type=click.Path(exists=True, dir_okay=False))
@click.option(
    "--target",
    "target_override",
    default=None,
    help="Override the target recorded in the manifest ('path/to/file.py:name' or "
    "'pkg.mod:name'); required for manifests that don't record one (older manifests, "
    "or runs launched programmatically rather than via `stimela-ninja run`).",
)
@click.option(
    "--allow-unpinned",
    "allow_unpinned",
    is_flag=True,
    help="Replay even when the manifest is not fully pinned (pinned: false). Unpinned steps run their original image reference or venv, so exact reproduction is not guaranteed.",
)
@click.pass_context
def replay(ctx: click.Context, run_manifest: str, target_override: str | None, allow_unpinned: bool) -> None:
    """Re-run a recorded run from its RUN_MANIFEST (a `.run.json` run
    manifest), forcing every containerized step to the exact image digest
    that originally ran and re-feeding the recorded inputs.

    Uses the manifest's recorded backend by default; the global `stimela-ninja
    --backend` flag overrides it. The replay itself pins images and writes
    its own manifest, whatever the config says.
    """
    from pydantic import ValidationError

    from shinobi.exceptions import ReplayError
    from shinobi.provenance import apply_manifest_pins, load_manifest, unpinned_steps

    try:
        manifest = load_manifest(Path(run_manifest))
    except (OSError, ValidationError) as exc:
        raise click.ClickException(f"cannot read run manifest {run_manifest!r}: {exc}") from None

    if manifest.builder_origin is not None:
        raise click.ClickException("replay of recipe-builder runs is unsupported: the builder may read files no manifest snapshots; compile a frozen bundle for durable execution")

    target = target_override or manifest.target
    if target is None:
        raise click.ClickException(
            "manifest has no 'target' (written by an older shinobi, or a programmatic run) -- pass --target 'path/to/file.py:name' to identify the recipe/cab"
        )

    if not manifest.pinned and not allow_unpinned:
        offenders = unpinned_steps(manifest.root)
        raise click.ClickException(
            f"manifest is not fully pinned (unpinned steps: {', '.join(offenders)}); replay cannot guarantee the same environment ran -- pass --allow-unpinned to proceed anyway"
        )

    obj = _resolve_target(target)
    from shinobi.builders import RecipeBuilder

    if isinstance(obj, RecipeBuilder):
        raise click.ClickException("replay targets must be static; recipe builders cannot be replayed")
    if isinstance(obj, StepRef):
        # Per-step params are ignored: the manifest root inputs are the
        # fully-resolved values of the original run, which subsume them.
        scope, func = obj.step, obj.func
    elif isinstance(obj, Scope):
        scope, func = obj, None
    else:
        raise click.ClickException(f"{target!r} is neither a Cab, Recipe, nor a @shinobi.step function")
    _require_runnable(target, scope, func)

    try:
        scope = apply_manifest_pins(scope, manifest.root)
    except ReplayError as exc:
        raise click.ClickException(str(exc)) from None

    try:
        scope.inputs_model(**manifest.root.inputs)
    except ValidationError as exc:
        raise click.ClickException(
            f"manifest inputs no longer validate against {scope.name!r}: {exc}\n"
            "(non-serializable inputs -- e.g. MUTABLE fields -- are stored as strings "
            "in the manifest and may not be replayable)"
        ) from None

    config = ctx.obj or AppConfig.load()
    backend = ctx.meta.get("backend_override") or manifest.backend
    try:
        result = _dispatch(scope, func, backend=backend, provenance=True, _config=ctx.obj, _provenance_target=target, **manifest.root.inputs)
    except (ShinobiError, RecipeGraphError) as exc:
        raise click.ClickException(str(exc)) from None
    # Same output policy as `run`: streaming already echoed everything live;
    # only dump captured output when streaming was off or nothing ran.
    if not config.log.stream or result.cached:
        if result.stdout:
            click.echo(result.stdout)
        if result.stderr:
            click.echo(result.stderr, err=True)
    if not result.success:
        raise click.ClickException(f"'{scope.name}' exited with status {result.returncode}")


def _submission_record_in(directory: Path) -> Path | None:
    """The first submission record (`bundle.SUBMISSION_RECORDS`) at or below
    `directory`, or None. Symlinked directories are not followed.
    """
    from shinobi.offload.bundle import SUBMISSION_RECORDS

    return next((entry for entry in directory.rglob("*") if entry.name in SUBMISSION_RECORDS), None)


@main.command("clean")
@click.option("--runs/--no-runs", "runs", default=True, help="Remove run manifests (AppConfig.provenance.dir).")
@click.option(
    "--cache/--no-cache",
    "cache",
    default=True,
    help="Clear the step cache while retaining persistent transaction locks (AppConfig.cache.dir).",
)
@click.option(
    "--sandboxes/--no-sandboxes",
    "sandboxes",
    default=True,
    help="Remove leftover step sandboxes (AppConfig.sandbox.dir) -- a failed sandboxed step keeps its scratch dir for post-mortem; this is how it eventually gets cleaned up.",
)
@click.option(
    "--launches/--no-launches",
    "launches",
    default=False,
    help=(
        "Remove detached-run launch dirs (.shinobi/<launch>/, holding handle.json "
        "and Slurm job logs). Off by default: unlike runs/cache, deleting one can "
        "destroy `stimela-ninja status`'s only local record of a still-running detached job."
    ),
)
@click.option(
    "--workdir",
    "workdir",
    default=None,
    help="Directory to look for launch dirs under (default: cwd). Only affects --launches.",
)
@click.option("--dry-run", "dry_run", is_flag=True, help="Show what would be removed without deleting.")
@click.option(
    "--force",
    "force",
    is_flag=True,
    help=(
        "Clear the step cache even while quarantined trees are outstanding, and delete those trees too. Without this, --cache refuses rather than orphaning a tree whose only explanation is the journal it would clear."
    ),
)
@click.pass_context
def clean(ctx: click.Context, runs: bool, cache: bool, sandboxes: bool, launches: bool, workdir: str | None, dry_run: bool, force: bool) -> None:
    """Remove shinobi runtime artifacts and clear the step cache,
    leftover step sandboxes, and (opt-in) detached-run launch dirs.

    Run manifests, the step cache, and leftover sandboxes come from the
    active config (AppConfig.provenance.dir, AppConfig.cache.dir, and
    AppConfig.sandbox.dir) and are selected by default. Cache transaction
    lock inodes are retained; the other targets are removed. Launch dirs
    (.shinobi/<launch>/, written by `stimela-ninja compile --submit` / `stimela-ninja run
    --remote`) are opt-in via --launches. Use --dry-run to preview.
    """
    config = ctx.obj or AppConfig.load()
    targets: list[tuple[str, Path]] = []
    if runs:
        targets.append(("run manifests", Path(config.provenance.dir)))
    if cache:
        targets.append(("step cache", Path(config.cache.dir)))
    if sandboxes:
        targets.append(("sandboxes", Path(config.sandbox.dir)))
    if launches:
        base = Path(workdir or os.getcwd())
        found = []
        for directory in (p.parent for p in sorted(base.glob(".shinobi/*/handle.json"))):
            record = _submission_record_in(directory)
            if record is None:
                found.append(directory)
            else:
                # A submission staged under `.shinobi` itself shares its
                # directory with the pointer handle; deleting it would destroy
                # the frozen record of the submission, not just a handle.
                click.echo(f"launches: skipping {directory} -- it holds a submission record ({record.relative_to(directory)}); remove it by hand if you mean to")
        if found:
            targets.extend((f"launch ({p.name})", p) for p in found)
        else:
            click.echo(f"launches: nothing at {base / '.shinobi'}/*/handle.json")
    if not runs and not cache and not sandboxes and not launches:
        raise click.ClickException("nothing selected: pass --runs/--cache/--sandboxes/--launches")

    state_root = Path(config.state.dir).expanduser().resolve()
    if state_root.exists():
        for label, path in targets:
            canonical = path.expanduser().resolve()
            if paths_overlap(state_root, canonical):
                raise click.ClickException(f"refusing to clean {label}: {canonical} overlaps reusable state storage {state_root}")

    # Resolved before anything is cleared: the list is derived from the chain
    # journal whose contents are part of that reset.
    pending = _unreconciled_trash(config) if cache else []
    if pending and not force:
        # Clearing the journal removes the only thing that says what a quarantined tree was
        # quarantined for. Refuse rather than strand it: these trees are
        # typically the biggest things in the workspace, and nothing else will
        # ever explain them.
        listing = "\n  ".join(str(path) for path in pending)
        raise click.ClickException(
            f"refusing to clear the step cache while quarantined trees are outstanding -- clearing the journal would leave these unexplained:\n  {listing}\nRun 'stimela-ninja cache check' to see why, or pass --force to remove them too."
        )

    for label, path in targets:
        if not path.exists():
            click.echo(f"{label}: nothing at {path}")
        elif dry_run:
            action = "clear (persistent transaction locks retained)" if label == "step cache" else "remove"
            click.echo(f"{label}: would {action} {path}")
        elif label == "step cache":
            try:
                _clear_step_cache(path)
            except SharedStorageError as exc:
                raise click.ClickException(str(exc)) from exc
            click.echo(f"{label}: cleared {path} (persistent transaction locks retained)")
        else:
            shutil.rmtree(path)
            click.echo(f"{label}: removed {path}")

    if force:
        for path in pending:
            if dry_run:
                click.echo(f"trash: would remove {path}")
            else:
                shutil.rmtree(path, ignore_errors=True)
                click.echo(f"trash: removed {path}")


def _clear_step_cache(root: Path) -> None:
    """Clear cache contents without ever replacing its lock domains."""
    from shinobi.cache import CacheManifest
    from shinobi.snapshots import ChainJournal
    from shinobi.storage import SharedFileLock, sync_directory

    manifest = CacheManifest(root / "manifest.json")
    journal = ChainJournal(root / "snapshots")

    def clear_snapshot_payloads() -> None:
        if not journal.root.exists():
            return
        for entry in journal.root.iterdir():
            # Transaction, recovery and run-presence lock inodes are
            # persistent. Unlinking one while held would split its domain.
            if entry in {journal.lock_path, journal.recovery_lock_path} or entry.name == "locks":
                continue
            if entry.is_dir() and not entry.is_symlink():
                shutil.rmtree(entry)
            else:
                entry.unlink(missing_ok=True)
        sync_directory(journal.root)

    # Cleaning and crash recovery both replace snapshot payloads. Serialize
    # their complete operations, not only the individual metadata updates.
    with SharedFileLock(journal.root / "recovery"):
        manifest.reset()
        journal.reset(clear_snapshot_payloads)
        for entry in root.iterdir():
            if entry == manifest.lock_path or entry == journal.root:
                continue
            if entry.is_dir() and not entry.is_symlink():
                shutil.rmtree(entry)
            else:
                entry.unlink(missing_ok=True)
        sync_directory(root)


def _unreconciled_trash(config: AppConfig) -> list[Path]:
    """Quarantined trees the journal still has, or once had, a reason for."""
    from shinobi.snapshots import TRASH_SUFFIX, get_journal, orphan_trash

    try:
        found = list(orphan_trash(config.cache.dir))
    except Exception:  # noqa: BLE001 -- a broken journal must not block a clean
        found = []
    try:
        chains = get_journal(config.cache.dir).all_chains().values()
    except Exception:  # noqa: BLE001 -- explicit reset is corrupt-store recovery
        chains = ()
    for chain in chains:
        if chain.marker is None:
            continue
        candidate = Path(chain.path).with_name(Path(chain.path).name + TRASH_SUFFIX + chain.marker.run_id)
        if candidate.exists():
            found.append(candidate)
    return sorted(set(found))


@main.group("cache")
def cache_group() -> None:
    """Inspect and repair the step cache and its mutation-chain snapshots."""


@cache_group.command("check")
@click.pass_context
def cache_check(ctx: click.Context) -> None:
    """Report anything the cache cannot vouch for.

    Reads state, changes none: off-tip paths, unreconciled and orphaned
    quarantined trees, journal/manifest disagreements, generations whose
    snapshot was never taken, and what the clone-capability probe decided
    for each filesystem and why.
    """
    from shinobi.cache import get_cache_manifest
    from shinobi.snapshots import check

    config = ctx.obj or AppConfig.load()
    report = check(config.cache.dir, get_cache_manifest(config.cache.dir))
    labels = {
        "unreconciled": "interrupted steps (a run died here; the next run restores before re-running)",
        "off_tip": "paths whose content is not vouched for",
        "orphan_trash": "orphaned quarantined trees (no marker explains these; 'stimela-ninja clean --cache --force' removes them)",
        "disagreements": "journal/manifest disagreements",
        "missing_snapshots": "generations with no snapshot (a space preflight refused them)",
        "unprotected": "paths written by something this journal cannot name (rollback is refused past these points)",
        "capabilities": "clone capability by filesystem",
    }
    clean_report = True
    for section, label in labels.items():
        lines = report.get(section) or []
        if not lines:
            continue
        if section != "capabilities":
            clean_report = False
        click.echo(f"{label}:")
        for line in lines:
            click.echo(f"  {line}")
    if clean_report:
        click.echo("cache: nothing to report")


@cache_group.command("invalidate")
@click.argument("step_path")
@click.pass_context
def cache_invalidate(ctx: click.Context, step_path: str) -> None:
    """Forget a step's cached result and roll its snapshots back.

    STEP_PATH is the dotted path the cache records a step under
    (`<recipe>.<step>`, as shown by `stimela-ninja cache check`).

    This removes more than the manifest entry, and it has to. A step that
    exits zero while writing garbage gets that garbage snapshotted under a
    durable name, and a later restore reinstates it faithfully -- so the
    escape hatch drops the step's own generations, rolls the chain head back
    to the state before them, and marks it untrusted, which is what makes
    the next run put the earlier state back before re-running.
    """
    from shinobi.cache import get_cache_manifest
    from shinobi.snapshots import invalidate

    config = ctx.obj or AppConfig.load()
    notes = invalidate(config.cache.dir, step_path, get_cache_manifest(config.cache.dir))
    if not notes:
        click.echo(f"cache: nothing recorded for '{step_path}'")
    for note in notes:
        click.echo(f"cache: {note}")


@cache_group.command("evict")
@click.option("--bytes", "target", required=True, type=int, help="How many bytes of snapshots to try to free.")
@click.option("--dry-run", is_flag=True, help="Show what would be removed without deleting.")
@click.pass_context
def cache_evict(ctx: click.Context, target: int, dry_run: bool) -> None:
    """Free snapshot space, safest candidates first.

    Superseded generations of live chains go before anything else, then dead
    chains (whose workspace path no longer exists) oldest first. A state some
    live chain's head or consumed record still names is never evicted: it
    would make every restore through that point impossible while reclaiming
    almost nothing on a clone-capable filesystem, since its blocks are shared.
    """
    from shinobi.snapshots import evict

    config = ctx.obj or AppConfig.load()
    if dry_run:
        click.echo("evict --dry-run is not supported yet; run 'stimela-ninja cache check' to see chain state first")
        return
    removed = evict(config.cache.dir, target)
    if not removed:
        click.echo("cache: nothing evictable (every snapshot is still named by a live chain)")
        return
    for name, size in removed:
        click.echo(f"cache: evicted {name} ({size} bytes)")
    click.echo(f"cache: freed {sum(size for _name, size in removed)} bytes across {len(removed)} snapshots")


def _handle_failure(base: Path, launch_id: str, exc: OSError) -> str:
    """Describe a failed `publish_handle` by what is on disk afterwards.

    The handle is linked before its directory is synced, so a failure can
    come after the handle became visible; saying it was not written would
    then send the operator looking for a run that is in fact tracked. A
    `FileExistsError` means some other file holds the path, not this one.
    """
    from shinobi.offload.tracking import handle_path

    path = handle_path(base, launch_id)
    if path.exists() and not isinstance(exc, FileExistsError):
        return f"its handle {path} was written and may not be durable: {exc}"
    return f"could not write its handle: {exc}"


@main.command(
    "compile",
    context_settings={"ignore_unknown_options": True, "allow_extra_args": True},
    add_help_option=False,
    no_args_is_help=True,
)
@click.argument("target")
@click.option("--engine", default="slurm", help="Workflow engine to compile to (v1: slurm).")
@click.option("--workdir", default=None, help="Working directory for the compiled jobs.")
@click.option(
    "--container-runtime",
    default="apptainer",
    help="Runtime to wrap imaged cabs in (use 'none' for bare argv).",
)
@click.option("--submit", is_flag=True, help="Submit the compiled workflow and detach.")
@click.option("--worker", is_flag=True, help="Use the experimental frozen-bundle M1 worker lifecycle (requires --submit).")
@click.option(
    "--submission-root",
    type=click.Path(path_type=Path),
    default=None,
    help="Shared directory for immutable worker submissions (default: <workspace>/.shinobi/submissions; not .shinobi itself).",
)
@click.option("--worker-python", type=click.Path(path_type=Path), default=None, help="Absolute compute-visible Python for the staged worker.")
@click.option(
    "--dataset-storage-qualification",
    type=click.Path(path_type=Path),
    default=None,
    help="Site-issued qualification for the exact shared-storage tree used by a strict dataset worker.",
)
@click.option("--code-root", type=click.Path(path_type=Path), multiple=True, help="Python import root for bundled pystep source (repeatable).")
@click.option(
    "--cache/--no-cache",
    "cache",
    default=None,
    help="Enable or disable runtime worker caching, overriding Scope/AppConfig settings.",
)
@click.option(
    "--cache-dir",
    default=None,
    help="Shared runtime cache directory for worker jobs; this option alone does not enable caching.",
)
@click.pass_context
def compile_recipe(
    ctx: click.Context,
    target: str,
    engine: str,
    workdir: str | None,
    container_runtime: str,
    submit: bool,
    worker: bool,
    submission_root: Path | None,
    worker_python: Path | None,
    dataset_storage_qualification: Path | None,
    code_root: tuple[Path, ...],
    cache: bool | None,
    cache_dir: str | None,
) -> None:
    """Compile a Recipe TARGET ('path/to/file.py:name' or 'pkg.mod:name')
    into a cluster workflow and, with --submit, hand it off and detach.

    Only declared graphs can be compiled; arbitrary orchestration functions
    are rejected. Explicit Slurm placement selects bounded mixed execution:
    branch allocations run local DAGs, typed outputs pass through ordered
    gathers, and the scheduler carries dependencies. This route requires
    explicit dependencies between conflicting filesystem accesses and rejects dynamic
    scatter sizes and nested allocation boundaries.

    The legacy flat argv compiler rejects non-path data flow and MUTABLE
    non-path inputs. It derives ordering for steps that rewrite shared paths.
    [OPTIONS] carry the recipe's own inputs; run `stimela-ninja compile TARGET --help`
    to see them. YAML files after TARGET supply the same inputs, in order,
    under any options typed.
    """
    if target in ("-h", "--help"):
        click.echo(ctx.get_help())
        ctx.exit()

    if engine != "slurm":
        raise click.ClickException(f"unknown engine '{engine}' (only 'slurm' in v1)")

    obj = _resolve_target(target)
    from shinobi.builders import RecipeBuilder

    builder = obj if isinstance(obj, RecipeBuilder) else None
    if not isinstance(obj, (Recipe, RecipeBuilder)):
        raise click.ClickException(f"{target!r} is not a Recipe -- only recipes can be offloaded")
    recipe = obj
    runtime = None if container_runtime.lower() == "none" else container_runtime
    from shinobi.offload.mixed import has_placement

    options = _builder_options(builder, ctx) if builder else build_options(recipe.inputs_model, enforce_required=False)

    def _validate_compile_options(recipe):
        mixed = has_placement(recipe)
        if worker and mixed:
            raise click.ClickException("--worker selects flat compatibility mode; omit it for placed recipes")
        if worker and not submit:
            raise click.ClickException("--worker currently requires --submit because submission preparation stages immutable source and environment data")
        if not worker and not mixed and (cache is not None or cache_dir is not None):
            raise click.ClickException("--cache/--no-cache/--cache-dir require --worker; the legacy argv compiler has no runtime cache lifecycle")
        if not worker and dataset_storage_qualification is not None:
            raise click.ClickException("--dataset-storage-qualification requires --worker")
        if submission_root is not None and submission_root.resolve() == (Path(workdir or os.getcwd()) / ".shinobi").resolve():
            # Submissions would land beside launch handles as `.shinobi/<id>/`,
            # sharing the pointer handle's directory and path.
            raise click.ClickException("--submission-root must not be the workspace's .shinobi directory itself; omit it for .shinobi/submissions or choose another directory")
        return mixed

    if builder is None:
        _validate_compile_options(recipe)

    def _callback(_input_files=(), **kwargs):
        nonlocal recipe
        if builder is not None:
            if Path(workdir or os.getcwd()).resolve() != Path.cwd().resolve():
                raise click.ClickException("recipe builders require --workdir to be the invocation working directory")
            recipe, _ = _construct_builder(builder, _input_files, kwargs)
            inputs = {}
        else:
            refuse_msv4_execution(recipe, error=click.ClickException)
            inputs = resolve_inputs(recipe.inputs_model, _input_files, kwargs)
        mixed = _validate_compile_options(recipe)
        if mixed:
            from shinobi.offload._codec import BundleError
            from shinobi.offload.mixed import freeze_mixed, plan_mixed, prepare_mixed, submit_mixed

            try:
                bundle = freeze_mixed(recipe, inputs, config=ctx.obj, workspace=Path(workdir or os.getcwd()), code_roots=code_root, cache=cache, cache_dir=cache_dir)
                plan = plan_mixed(bundle)
                if not submit:
                    click.echo(f"mixed plan: {len(plan.units)} local drivers; bundle {bundle.digest}")
                    for unit in plan.units:
                        click.echo(f"  {unit.name}")
                    return
                directory = prepare_mixed(bundle, submission_root=submission_root or Path(bundle.workspace) / ".shinobi/submissions", worker_python=worker_python)
                handle = submit_mixed(directory)
            except (BundleError, ShinobiError, RecipeGraphError, ValueError) as exc:
                raise click.ClickException(str(exc)) from None
            click.echo(f"submitted {len(handle.jobs)} jobs (detached); handle: {directory / 'handle.json'}")
            return
        if worker:
            from shinobi.offload._codec import BundleError
            from shinobi.offload.bundle import freeze_recipe

            workspace = Path(workdir or os.getcwd()).resolve()
            root = (submission_root or workspace / ".shinobi" / "submissions").resolve()
            try:
                bundle = freeze_recipe(
                    recipe,
                    inputs,
                    config=ctx.obj,
                    workspace=workspace,
                    code_roots=code_root,
                    cache=cache,
                    cache_dir=cache_dir,
                )
                workflow = prepare_worker_slurm(
                    bundle,
                    submission_root=root,
                    worker_python=worker_python,
                    dataset_storage_qualification=dataset_storage_qualification,
                )
            except (BundleError, ShinobiError, RecipeNotOffloadableError, OffloadCompileError, RecipeGraphError) as exc:
                raise click.ClickException(str(exc)) from None
            try:
                launched = submit_worker_slurm(workflow)
            except WorkerSubmissionError as exc:
                raise click.ClickException(f"{exc}; accepted jobs remain detached and recoverable from {exc.handle.submission_dir / 'handle.json'}") from None
            except (ShinobiError, OffloadCompileError) as exc:
                raise click.ClickException(str(exc)) from None
            handle = workflow.submission_dir / "handle.json"
            click.echo(f"submitted {len(launched.jobs)} worker jobs (detached); handle: {handle}")
            for name, job_id in launched.jobs.items():
                click.echo(f"  {name}: {job_id}")
            if launched.finalizer_job:
                click.echo(f"  finalize: {launched.finalizer_job}")
            track = f"stimela-ninja status wf:{workflow.submission_dir.name[:8]}"
            if workspace != Path.cwd().resolve():
                track += f" --workdir {shlex.quote(str(workspace))}"
            click.echo(f"track: {track}")
            return
        from shinobi.offload.tracking import new_launch_id, publish_handle

        # Minted before compiling so the job logs land in this launch's own
        # directory beside its handle; a preview keeps the default layout.
        base = Path(workdir or os.getcwd())
        launch_id = new_launch_id() if submit else None
        try:
            workflow = compile_slurm(
                recipe,
                inputs,
                workdir=workdir,
                container_runtime=runtime,
                execution=ctx.obj.execution if ctx.obj is not None else None,
                log_dir=base / ".shinobi" / launch_id if launch_id else None,
            )
        except (ShinobiError, RecipeNotOffloadableError, OffloadCompileError, RecipeGraphError) as exc:
            raise click.ClickException(str(exc)) from None

        if not submit:
            if workflow.execution_blocked_reason is not None:
                click.echo(f"# planning only: {workflow.execution_blocked_reason}")
            for job in workflow.jobs:
                dep = f"  (afterok: {', '.join(job.depends_on)})" if job.depends_on else ""
                click.echo(f"# ===== {job.name}{dep} =====")
                for reason in job.access_reasons:
                    click.echo(f"# access: {reason}")
                click.echo(job.script)
            return

        from shinobi.storage import ensure_directory

        # Created and synced here, before any job can write a log into it:
        # `publish_handle` syncs only directories it creates itself, and
        # `submit_slurm`'s own mkdir (left as a safety net) syncs nothing.
        try:
            ensure_directory(workflow.log_dir)
        except OSError as exc:
            raise click.ClickException(f"cannot create launch directory {workflow.log_dir}: {exc}") from None
        try:
            job_ids = submit_slurm(workflow, workdir=workdir)
        except ShinobiError as exc:
            raise click.ClickException(str(exc)) from None
        record = {"engine": engine, "launch_id": launch_id, "name": workflow.recipe, "recipe": workflow.recipe, "jobs": job_ids, "workdir": str(base.resolve())}
        try:
            handle = publish_handle(base, record)
        except OSError as exc:
            # The jobs are already queued; list them, whatever became of the handle.
            raise click.ClickException(f"submitted jobs {job_ids} (detached), but {_handle_failure(base, launch_id, exc)}") from None
        click.echo(f"submitted {len(job_ids)} jobs (detached); handle: {handle}")
        for name, job_id in job_ids.items():
            click.echo(f"  {name}: {job_id}")

    inner = click.Command(
        name=target,
        params=[input_files_argument(), *options],
        callback=_callback,
        help=recipe.info,
    )
    inner.main(args=ctx.args, prog_name=f"{ctx.info_name} {target}", standalone_mode=False)


# C0 controls, DEL and C1 controls: everything a terminal may act on rather
# than print, including the ESC that starts an escape sequence. Surrogates,
# which JSON can spell and no output encoding can carry, go with them.
_CONTROL_CHARACTERS = re.compile(r"[\x00-\x1f\x7f-\x9f\ud800-\udfff]")


def _printable(value: object) -> str:
    """`value` as text that is safe to put on a terminal, for strings that
    come from a handle file. Control characters are shown as `\\xNN` (a lone
    surrogate as `\\uNNNN`) rather than sent, so a name cannot recolour, clear or retitle the operator's
    terminal. Only for display; `--json` output is already escaped.
    """
    return _CONTROL_CHARACTERS.sub(lambda match: f"\\x{ord(match.group()):02x}" if match.group() < "\u0100" else f"\\u{ord(match.group()):04x}", str(value))


def _resolve_run(run: str, workdir: str | None, *, unique: bool = False, latest: bool = False):
    """`tracking.find` with its refusals turned into operator-facing errors.

    `unique` is for a command that acts on the run: a name several launches
    share is refused, unless `latest` asks for the newest of them. A name that
    also spells the start of another launch's id is refused even then.
    """
    from shinobi.offload.tracking import AmbiguousLaunchError, find

    try:
        return find(run, workdir, unique=unique)
    except AmbiguousLaunchError as exc:
        if unique:
            if latest and exc.name_only:
                return exc.candidates[-1]
            hint = "give the full launch id" + (", or --latest for the newest" if exc.name_only else "")
            # In full, because a shortened id may be what was ambiguous.
            listed = "\n".join(f"  {_printable(launch.launch_id or launch.display_id)}  {_printable(launch.name)}  {_printable(launch.handle_path)}" for launch in exc.candidates)
            raise click.ClickException(f"{run!r} matches {len(exc.candidates)} launches; {hint}:\n{listed}") from None
        listed = "\n".join(f"  {_printable(launch.display_id)}  {_printable(launch.name)}  {_printable(launch.handle_path)}" for launch in exc.candidates)
        raise click.ClickException(f"{run!r} matches {len(exc.candidates)} launches; use a longer id or a handle path:\n{listed}") from None
    except LookupError as exc:
        if Path(run).exists():
            # A path that exists but holds no usable handle, not a missing name.
            raise click.ClickException(f"cannot read handle {run!r}: {exc}") from None
        raise click.ClickException(f"no launch named {run!r}; `stimela-ninja runs` lists what this workspace has launched") from None
    except (OSError, json.JSONDecodeError) as exc:
        raise click.ClickException(f"cannot read handle {run!r}: {exc}") from None


@main.command("status")
@click.argument("handle_file", metavar="RUN")
@click.option("--workdir", "workdir", default=None, help="Directory to look for launch dirs under when RUN is a name or id (default: cwd).")
def show_status(handle_file: str, workdir: str | None) -> None:
    """Report a detached offloaded run's progress, by querying the engine
    fresh -- no persistent process.

    RUN is the path of a handle file (written by `stimela-ninja compile --submit`
    or `stimela-ninja run --remote`), or a name or launch id from `stimela-ninja runs`;
    a name means its newest launch. A worker submission is FINISHED only
    once its finalization is published; until then an UNKNOWN state says
    what is missing.
    """
    from shinobi.offload.tracking import WORKER_ENGINES, read_handle

    if not Path(handle_file).is_file():
        handle_file = str(_resolve_run(handle_file, workdir).handle_path)
    try:
        # RUN may be a symlink the operator made to a handle; it is followed.
        data = read_handle(Path(handle_file), follow_symlinks=True)
    except (OSError, ValueError) as exc:  # unreadable, not a regular file, undecodable or not JSON
        raise click.ClickException(f"cannot read handle {handle_file!r}: {exc}") from None
    if not isinstance(data, dict):
        raise click.ClickException(f"cannot read handle {handle_file!r}: not a JSON object")
    engine = data.get("engine")
    # An unreachable host is a condition on the operator's network, not a
    # bug in stimela-ninja, and a traceback is the wrong way to say so.
    try:
        if engine == "slurm" and data.get("mixed"):
            from shinobi.offload.mixed import mixed_status

            state = mixed_status(data)
            click.echo(_printable(state.describe()))
            click.echo(_printable(state.detail))
        elif engine == "slurm":
            from shinobi.offload.slurm import query_job_states
            from shinobi.offload.tracking import _handle_jobs

            try:
                jobs = _handle_jobs(data)
            except ValueError as exc:
                raise click.ClickException(f"cannot read handle {handle_file!r}: {_printable(exc)}") from None
            for name, state in query_job_states(jobs).items():
                click.echo(_printable(f"{name}: {state}"))
        elif engine in WORKER_ENGINES:
            from shinobi.offload.tracking import probe

            state = probe(_resolve_run(handle_file, workdir))
            click.echo(_printable(state.describe()))
            click.echo(_printable(state.detail))
        elif engine == "ssh":
            click.echo(_printable(status_ssh(data)))
        else:
            raise click.ClickException(f"unknown engine in handle: {engine!r}")
    except ShinobiError as exc:
        raise click.ClickException(str(exc)) from None


@main.command("cancel")
@click.argument("run")
@click.option("--latest", is_flag=True, help="If several launches share the name RUN, cancel the newest instead of refusing.")
@click.option(
    "--wait", "wait", type=click.IntRange(0, MAX_CANCEL_WAIT), default=30, show_default=True, help="Seconds to wait for the run to stop; 0 returns once it has been asked to."
)
@click.option("--workdir", "workdir", default=None, help="Directory to look for launch dirs under (default: cwd).")
@click.pass_context
def cancel_run(ctx: click.Context, run: str, latest: bool, wait: int, workdir: str | None) -> None:
    """Stop a detached `stimela-ninja run --remote` launch.

    RUN is a name or launch id from `stimela-ninja runs`, or a path to a handle
    file. A reference that could mean more than one launch is refused and the
    candidates listed.

    The run's process is verified on its host and then sent SIGTERM, which
    makes stimela-ninja stop its steps and exit, as Ctrl-C does. Cancelling again
    while it is still stopping skips the steps' SIGTERM grace period; stimela-ninja
    still waits briefly to confirm that each step it then kills has stopped.

    Exits 0 if the run stopped, had already finished, or was asked to stop with
    `--wait 0`, and 1 if it could not be cancelled, was not confirmed to have
    stopped in time, or ended in a way that may have left a step running. A
    run that exits 143 counts as stopped, with a warning. Cancelling a run
    that an earlier cancel stopped reports how it ended again. Interrupting
    this command does not undo the cancel, and exits 130.
    """
    from shinobi.offload.tracking import FINISHED, REQUESTED, cancel

    launch = _resolve_run(run, workdir, unique=True, latest=latest)
    what = f"{_printable(launch.name)} ({launch.launch_id}) on {_printable(launch.host)}"
    # How the commands suggested below have to name this launch to find it too.
    if launch.handle_path in (Path(run), Path(run) / "handle.json"):
        same = _printable(shlex.quote(run))
    else:
        same = str(launch.launch_id) + (f" --workdir {_printable(shlex.quote(workdir))}" if workdir else "")
    try:
        result = cancel(launch, wait=wait)
    except ShinobiError as exc:
        raise click.ClickException(_printable(exc)) from None
    except KeyboardInterrupt:
        click.echo(f"interrupted while cancelling {what}; the run may or may not have been signalled. Check it with `stimela-ninja status {same}`", err=True)
        ctx.exit(130)

    if result.outcome == FINISHED:
        click.echo(f"{what} had already finished (exit {result.exit_code}); nothing to cancel")
    elif result.outcome == REQUESTED:
        if wait:
            raise click.ClickException(
                f"asked {what} to stop, but it had recorded no exit status after {wait} s: it may still be stopping, or may have missed the signal. "
                f"Check `stimela-ninja status {same}`. Cancelling again repeats the signal; if stimela-ninja is already stopping, it then kills its steps without waiting out the SIGTERM grace period"
            )
        click.echo(f"asked {what} to stop; not waiting for it")
    elif result.exit_code == 130:
        click.echo(f"stopped {what}: exit 130")
    elif result.exit_code == 143:
        click.echo(
            f"stopped {what}: exit 143. Either stimela-ninja had not started yet, or its launcher does not handle SIGTERM and may have left steps running; `stimela-ninja logs {same}` shows how far it got"
        )
    elif result.exit_code == 0:
        click.echo(f"{what} exited 0 after it was signalled")
    else:
        raise click.ClickException(
            f"{what} ended with exit {result.exit_code} after it was signalled, not as an interrupted run does; a step may still be running. Read `stimela-ninja logs {same}`"
        )


def _elapsed(launch, state=None) -> str:
    """How long the run took, as `HH:MM:SS`, or `-` when the launch time
    is unknown.

    A running job is measured to now; a finished one to when it finished,
    where the probe could establish that. Measuring a finished run to now
    would make the number grow every time the table is redrawn, reporting
    how long ago you launched it rather than how long it took.
    """
    since = launch.launched_at
    if not since:
        return "-"
    until = state.finished_at if state is not None and state.finished_at else None
    if until is None and state is not None and not state.running:
        # Finished, but the host could not say when. Better an honest
        # ceiling than a number that quietly keeps counting.
        return "-"
    seconds = int(max(0.0, (until if until is not None else time.time()) - since))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _state_style(state) -> tuple[str, str]:
    """(text, rich style) for a `RunState`. Colour carries the same
    information as the word, never replaces it -- these tables get piped
    into files and read over terminals that render no colour at all.
    """
    from shinobi.offload.tracking import FINISHED, RUNNING

    if state is None:
        return "?", "dim"
    if state.state == RUNNING:
        return "RUNNING", "cyan"
    if state.state == FINISHED:
        return ("FINISHED (0)", "green") if state.exit_code == 0 else (f"FINISHED ({state.exit_code})", "red")
    return "UNKNOWN", "yellow"


@main.command("runs")
@click.option("--workdir", "workdir", default=None, help="Directory to look for launch dirs under (default: cwd).")
@click.option("--json", "as_json", is_flag=True, help="Emit the listing as JSON instead of a table.")
@click.option("--no-probe", is_flag=True, help="List handles without querying their engines (no ssh round trips).")
def show_runs(workdir: str | None, as_json: bool, no_probe: bool) -> None:
    """List the offloaded runs this workspace has launched, with live state.

    Reads every `.shinobi/*/handle.json` -- the same handles
    `stimela-ninja status` takes one at a time and `stimela-ninja clean --launches`
    removes -- and asks each engine what became of its run. Every relaunch
    is its own row; ID is the launch id's first eight characters, or for a
    mixed or worker submission `wf:` and its workflow id's, either of which (without
    `wf:`) `stimela-ninja status` and `stimela-ninja logs` accept. Nothing is cached: a
    listing is as current as the moment you ask for it.
    """
    from rich.console import Console
    from rich.table import Table
    from rich.text import Text

    from shinobi.offload.tracking import discover, probe_all

    launches = discover(workdir)
    if not launches:
        base = Path(workdir or os.getcwd())
        click.echo(f"no launches under {base / '.shinobi'}/*/handle.json")
        return
    if not no_probe:
        probe_all(launches)

    if as_json:
        click.echo(
            json.dumps(
                [
                    {
                        "id": launch.launch_id,
                        "workflow_id": launch.workflow_id,
                        "name": launch.name,
                        "engine": launch.engine,
                        "host": launch.host,
                        "handle": str(launch.handle_path),
                        "launched_at": launch.launched_at,
                        "state": launch.state.state if launch.state else None,
                        "exit_code": launch.state.exit_code if launch.state else None,
                        "detail": launch.state.detail if launch.state else "",
                    }
                    for launch in launches
                ],
                indent=2,
            )
        )
        return

    console = Console()
    table = Table(box=None, pad_edge=False, header_style="bold")
    table.add_column("ID")
    table.add_column("NAME", overflow="fold")
    table.add_column("HOST")
    table.add_column("STATE")
    table.add_column("ELAPSED", justify="right")
    for launch in launches:
        text, style = _state_style(launch.state)
        # Text cells, never markup: every one but STATE comes from handle data.
        table.add_row(
            Text(_printable(launch.display_id)), Text(_printable(launch.name)), Text(_printable(launch.host)), Text(text, style=style), Text(_elapsed(launch, launch.state))
        )
    console.print(table)
    running = sum(1 for launch in launches if launch.state and launch.state.running)
    console.print(f"\n[dim]{len(launches)} launch{'es' if len(launches) != 1 else ''}, {running} running[/dim]")


@main.command("logs")
@click.argument("run")
@click.option("-f", "--follow", is_flag=True, help="Keep streaming until the run finishes.")
@click.option("-n", "--lines", default=40, show_default=True, help="How many lines of existing log to show first.")
@click.option("--workdir", "workdir", default=None, help="Directory to look for launch dirs under (default: cwd).")
def show_logs(run: str, follow: bool, lines: int, workdir: str | None) -> None:
    """Show an offloaded run's log. RUN is a name or launch id from
    `stimela-ninja runs` (a name means its newest launch), or a path to a handle
    file.

    Replaces the `ssh <host> tail -f <path>` line a `--remote` launch
    prints: same mechanism, but it knows which host and which file, it
    shows what the run's state is while you watch, and with `--follow` it
    stops when the run does instead of waiting on a log nobody will write
    to again.
    """
    from rich.console import Console
    from rich.text import Text

    from shinobi.offload.tracking import FINISHED, follow as follow_log, probe

    console = Console()
    launch = _resolve_run(run, workdir)

    try:
        state = probe(launch)
    except ShinobiError as exc:
        raise click.ClickException(str(exc)) from None

    text, style = _state_style(state)
    # Built as Text, never markup: the name, host and log path come from the
    # handle, and a `[` in any of them would otherwise be parsed as a tag.
    console.print(
        Text.assemble((_printable(launch.name), "bold"), (" · ", "dim"), _printable(launch.host), "   ", (text, style), "   ", (f"elapsed {_elapsed(launch, state)}", "dim"))
    )
    if launch.log_path:
        console.print(Text(_printable(launch.log_path), style="dim"))
    console.rule(style="dim")

    # Following a run that has already finished would block on a `tail -F`
    # of a file nothing will append to again. Print its tail and stop.
    waiting = follow and state.running
    if follow and not state.running:
        if state.state == FINISHED:
            console.print("[dim]run has already finished; showing the tail of its log[/dim]")
        else:
            console.print("[dim]the run's state is unknown (`stimela-ninja status` says why); showing the tail of its log[/dim]")

    stop = threading.Event()

    def _watch() -> None:
        """Poll for completion so an ssh follower can stop on its own. `tail
        -F` never will: a finished run's log just goes quiet, which is
        indistinguishable from a slow step. A mixed or worker follow reads
        local files and checks the run itself, so a second poll here would
        only double the scheduler queries.
        """
        while not stop.wait(5.0):
            try:
                if not probe(launch).running:
                    stop.set()
                    return
            except ShinobiError:
                continue

    watcher = threading.Thread(target=_watch, daemon=True) if waiting and launch.engine == "ssh" else None
    if watcher:
        watcher.start()

    # `stop` goes *into* the follower rather than being polled between
    # lines out here: once the run ends the log goes quiet, so there is no
    # next line to check a flag after, and the read would block forever.
    stream = follow_log(launch, lines=lines, wait=waiting, stop=stop)
    try:
        for line in stream:
            console.print(line, highlight=False, markup=False)
    except KeyboardInterrupt:
        console.print("\n[dim]detached; the run keeps going[/dim]")
        return
    except ShinobiError as exc:
        raise click.ClickException(str(exc)) from None
    finally:
        stop.set()
        stream.close()

    if waiting:
        try:
            final = probe(launch)
        except ShinobiError as exc:
            raise click.ClickException(f"the log has ended, but the run's state could not be read: {exc}") from None
        text, style = _state_style(final)
        console.rule(style="dim")
        console.print(f"[{style}]{text}[/{style}] [dim]after {_elapsed(launch, final)}[/dim]")


@main.command("download")
@click.option(
    "--cult-cargo",
    is_flag=True,
    help="Download cult-cargo cab definitions from GitHub.",
)
@click.option(
    "--dest-dir",
    type=click.Path(),
    default=".shinobi/cabs/cultcargo",
    help="Destination directory for downloaded cabs (default: .shinobi/cabs/cultcargo).",
)
@click.option(
    "--version",
    default="latest",
    help="Version to download: 'latest' (highest v* tag), tag name, branch name, or commit SHA.",
)
def download(cult_cargo: bool, dest_dir: str, version: str) -> None:
    """Download cab definitions from external sources.

    Currently supports:
      --cult-cargo: Download from caracal-pipeline/cult-cargo on GitHub

    Examples:
      stimela-ninja download --cult-cargo                    # Download latest stable (v0.2.1)
      stimela-ninja download --cult-cargo --version master   # Download from master branch
      stimela-ninja download --cult-cargo --version v0.2.0   # Download specific tag
      stimela-ninja download --cult-cargo --dest-dir ./my-cabs  # Custom destination
    """
    if not cult_cargo:
        raise click.ClickException("No source specified. Use --cult-cargo to download cult-cargo cabs.")

    from shinobi.download import download_cultcargo

    try:
        result = download_cultcargo(
            dest_dir=Path(dest_dir),
            version=version,
            exclude_images=True,
        )
    except RuntimeError as e:
        raise click.ClickException(str(e)) from None

    click.echo(f"Downloaded cult-cargo {result['version']}")
    click.echo(f"  Files: {result['file_count']}")
    click.echo(f"  Destination: {result['dest_dir']}")


main.add_command(state)


if __name__ == "__main__":
    main(prog_name="stimela-ninja")
