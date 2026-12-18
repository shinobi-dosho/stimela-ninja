"""Export a frozen recipe as step commands for another engine to run.

`export_command_graph` stages the same submission the Slurm worker route
prepares and returns its DAG as data: one exec-form command per step, the
steps each must follow, and the command that finalizes the run. Whoever runs
them needs only that graph, or its copy in ``<submission>/commands.json``.

For a recipe that declares any write the export takes workspace ownership;
only the finalizer gives it back, once no step command or tool of one is alive
(see `shinobi.offload.worker`).
"""

from __future__ import annotations

import shlex
import shutil
from pathlib import Path
from typing import Literal
from uuid import UUID

from shinobi.dataset_access import scope_tree_has_dataset_contract
from shinobi.exceptions import DatasetLifecycleUnavailableError
from shinobi.fits_access import scope_tree_has_fits_contract
from shinobi.offload._codec import WireModel
from shinobi.offload.bundle import RecipeBundle, write_new
from shinobi.offload.slurm import _claim_submission, _prepare_worker
from shinobi.ownership import inspect_workspace
from shinobi.resources import Resources


class CommandStep(WireModel):
    """One command of an exported graph.

    Attributes:
        name: The recipe's step name. The finalizer is called ``finalize``, as
            a recipe's own step may be; `CommandGraph.finalizer` is what tells
            it apart.
        argv: The command in exec form; never pass it through a shell.
        depends_on: Names of the steps whose commands must have exited first:
            with status 0 for a step, with any status for the finalizer.
        access_reasons: Why ``depends_on`` names steps that the recipe does
            not wire, such as one that rewrites this step's input in place.
        resources: The step's declared footprint, if it has one.
    """

    name: str
    argv: tuple[str, ...]
    depends_on: tuple[str, ...] = ()
    access_reasons: tuple[str, ...] = ()
    resources: Resources | None = None


class CommandGraph(WireModel):
    """A frozen recipe as commands, in topological order.

    ``<submission>/commands.json`` holds the same fields as JSON; read it back
    with ``CommandGraph.model_validate_json``.
    """

    schema_version: Literal[1] = 1
    workflow_id: UUID
    recipe: str
    workspace: str
    submission: str
    steps: tuple[CommandStep, ...]
    finalizer: CommandStep


def _still_claimed(directory: Path) -> bool:
    """Whether a submission whose export failed still holds its workspace, so
    that only its finalizer may release it. What cannot be read counts.
    """
    from shinobi.offload.worker import ExecutionPlan

    if (directory / "submission-claim.json").exists():
        return True
    if not (directory / "commands.json").exists():
        return False  # the claim comes after it
    try:
        plan = ExecutionPlan.model_validate_json((directory / "execution.json").read_text())
        return inspect_workspace(Path(plan.ownership_workspace), str(plan.workflow_id)) is not None
    except Exception:  # noqa: BLE001
        return True


def export_command_graph(bundle: RecipeBundle, *, submission_root: Path, worker_python: Path | None = None) -> CommandGraph:
    """Stage `bundle`, claim what it writes and return its step commands.

    The caller, or the engine it hands the graph to, runs every step command
    after the commands it depends on have exited 0, and then the finalizer
    whatever failed. See :doc:`/offloading` for the whole contract.

    A failed export leaves nothing behind, unless the workspace is claimed by
    then: the submission stays, and the exception carries a note with the
    command that releases the claim.

    Args:
        bundle: A recipe frozen by `shinobi.offload.bundle.freeze_recipe`.
        submission_root: Directory to create the submission under, on storage
            every executing node mounts at the same path.
        worker_python: The interpreter the commands use, at the same path on
            every executing node. Defaults to this one.

    Returns:
        The graph, also written to ``commands.json`` in its submission.

    Raises:
        DatasetLifecycleUnavailableError: A step carries a strict dataset
            contract, which this route cannot settle.
        OffloadCompileError: The recipe cannot be prepared, or the run's
            pointer cannot be published.
        WorkspaceOwnershipError: Another workflow owns a path this one uses.
    """
    if not isinstance(bundle, RecipeBundle):
        raise TypeError("export_command_graph expects a RecipeBundle")
    if bundle.execution_blocked_reason is not None:
        strict = [step.name for step in bundle.declaration().steps if scope_tree_has_dataset_contract(step.step) or scope_tree_has_fits_contract(step.step)]
        carrier = f"step(s) {', '.join(strict)}" if strict else "the recipe's own inputs or outputs"
        raise DatasetLifecycleUnavailableError(
            f"{carrier} carry a strict MSv2 or FITS dataset contract, which exported commands can neither protect nor settle: that takes Slurm's evidence of when each job "
            "ended. Either submit the recipe through the Slurm worker route, or declare the dataset as a plain path with Mutability.MUTABLE or Mutability.IMMUTABLE, "
            "which still orders the steps but does not roll back a write that fails"
        )
    from shinobi.offload.worker import run_lock

    staged: list[Path] = []
    try:
        # Absolute, because the commands may be run from any directory.
        graph, _blocked = _prepare_worker(bundle, submission_root=submission_root.absolute(), worker_python=worker_python, engine="worker", staged=staged)
        directory = Path(graph.submission)
        # Creates the lock, as a step command never does, and keeps the
        # finalizer out until the claim is held: the run can be found before
        # that, and one closed by then would never give its claim back.
        with run_lock(directory):
            write_new(directory / "commands.json", graph)
            _claim_submission(directory, engine="worker")
    except BaseException as exc:
        for directory in staged:
            if _still_claimed(directory):
                exc.add_note(f"the workspace is claimed by submission {directory}; to release it, run: {shlex.join(graph.finalizer.argv)}")
            else:
                shutil.rmtree(directory)
        raise
    return graph
