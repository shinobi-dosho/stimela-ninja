"""Compile a declared Recipe DAG to an external workflow engine and detach.

This is the "compile-and-offload" orchestration tier (see :doc:`/offloading`):
a *sibling* of the live executor in
`shinobi.steps.dispatch`, not part of it. It consumes the same
`shinobi.graph.build_graph` the local executor and the dryrun renderer use,
and only accepts recipes that pass `shinobi.graph.check_offloadable`.

v1 targets Slurm dependency chains (`sbatch --dependency=afterok`). Argo
and HyperQueue are documented future targets, not built. Any other engine can
run a recipe's frozen worker DAG from `export_command_graph`, which returns it
as step commands with their dependencies.

`shinobi.offload.ssh` is a simpler sibling: no DAG compilation, just
"rsync the target file + its cab deps, SSH in, launch `stimela-ninja run`
detached" for `stimela-ninja run TARGET --remote user@host:/path`.
"""

from __future__ import annotations

from shinobi.offload.commands import CommandGraph, CommandStep, export_command_graph
from shinobi.offload.slurm import (
    OffloadCompileError,
    SlurmJob,
    SlurmWorkflow,
    WorkerSlurmHandle,
    WorkerSlurmWorkflow,
    WorkerSubmissionError,
    compile_slurm,
    prepare_worker_slurm,
    provision_worker_venv,
    status_slurm,
    submit_slurm,
    submit_worker_slurm,
)
from shinobi.offload.tracking import (
    AmbiguousLaunchError,
    CancelResult,
    Launch,
    RunState,
    cancel,
    discover,
    find,
    follow,
    is_launch_id,
    new_launch_id,
    probe,
    probe_all,
    publish_handle,
)
from shinobi.offload.ssh import (
    RemoteHandle,
    RemoteSpec,
    cancel_ssh,
    find_cab_deps,
    launch_remote,
    parse_remote,
    status_ssh,
    sync_to_remote,
)

__all__ = [
    "AmbiguousLaunchError",
    "CancelResult",
    "CommandGraph",
    "CommandStep",
    "Launch",
    "OffloadCompileError",
    "RemoteHandle",
    "RemoteSpec",
    "RunState",
    "SlurmJob",
    "SlurmWorkflow",
    "WorkerSlurmHandle",
    "WorkerSlurmWorkflow",
    "WorkerSubmissionError",
    "cancel",
    "cancel_ssh",
    "compile_slurm",
    "discover",
    "export_command_graph",
    "find",
    "find_cab_deps",
    "follow",
    "is_launch_id",
    "launch_remote",
    "new_launch_id",
    "parse_remote",
    "probe",
    "probe_all",
    "prepare_worker_slurm",
    "provision_worker_venv",
    "publish_handle",
    "status_slurm",
    "status_ssh",
    "submit_slurm",
    "submit_worker_slurm",
    "sync_to_remote",
]
