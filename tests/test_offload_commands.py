"""A frozen recipe run by another engine from its exported commands."""

from __future__ import annotations

import json
import os
import shlex
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import pytest
from click.testing import CliRunner
from pydantic import BaseModel

import shinobi.offload.worker as worker
from shinobi import MeasurementSetV2
from shinobi.backends._stream import TeardownIncomplete
from shinobi.cli import main as ninja
from shinobi.config import AppConfig
from shinobi.exceptions import BackendError, DatasetLifecycleUnavailableError
from shinobi.offload import CommandGraph, OffloadCompileError, export_command_graph
from shinobi.offload.bundle import freeze_recipe, write_new
from shinobi.offload.slurm import WorkerSlurmWorkflow, _claim_submission, prepare_worker_slurm, submit_worker_slurm
from shinobi.offload.tracking import FINISHED, RUNNING, UNKNOWN, discover, find, pointer_path, probe
from shinobi.offload.worker import ExecutionPlan, Finalization, SubmittedFinalizer, SubmittedJob, finalizer_argv, run_lock, step_argv
from shinobi.ownership import WorkspaceOwnershipError, WorkspaceOwnershipStore, WorkspaceRegistryStore, inspect_ownership, inspect_workspace, reconcile_ownership
from shinobi.provenance import RunManifest
from shinobi.steps.schema import Cab, InputRef, Mutability, OutputRef, ParamMeta, Recipe, Resources, StepRef
from shinobi.storage import lock_held

# Some of these run step commands in processes of their own.
pytestmark = pytest.mark.usefixtures("child_home")

_PRELUDE = "from pathlib import Path;import sys,os,time;p=Path(sys.argv[1]);"
WRITE = _PRELUDE + "p.write_text('one')"
AMEND = _PRELUDE + "p.write_text(p.read_text()+' two')"
READ = _PRELUDE + "Path(sys.argv[2]).write_text(p.read_text()+' three')"
# Says which process it is, then runs until the test lets it go.
WAIT = _PRELUDE + "w=p.parent;(w/'pid.part').write_text(str(os.getpid()));(w/'pid.part').rename(w/'pid')\nwhile not (w/'go').exists(): time.sleep(0.02)"
FAIL = _PRELUDE + "sys.exit('out of cheese')"
LOSE_CLAIM = WRITE + ";f=next(p.parent.glob('runs/*/ownership.json'));f.rename(f.with_name('mislaid'))"

# A container engine whose containers, like a real daemon's, are no descendants
# of the client and hold none of its descriptors. `rm` fails while the file
# "stubborn" sits beside it.
FAKE_DOCKER = f"""#!{sys.executable}
import os, pathlib, signal, subprocess, sys
here, args = pathlib.Path(__file__).parent, sys.argv[1:]
if args[0] == "run":
    at = next(i for i, arg in enumerate(args) if "@sha256:" in arg)
    quiet = dict.fromkeys(("stdin", "stdout", "stderr"), subprocess.DEVNULL)
    container = subprocess.Popen(args[at + 1 :], start_new_session=True, **quiet)
    (here / "container").write_text(str(container.pid))
    sys.exit(container.wait())
pid = int((here / "container").read_text())
try:
    alive = pathlib.Path(f"/proc/{{pid}}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
except (FileNotFoundError, ProcessLookupError):  # gone before the open, or before the read
    alive = False
if args[0] == "ps" and alive:
    print(pid)
if args[0] == "rm" and alive:
    if (here / "stubborn").exists():
        sys.exit("cannot remove container")
    os.kill(pid, signal.SIGKILL)
"""


class DataIn(BaseModel):
    script: str
    data: Path


class ReadIn(DataIn):
    out: str


class Root(BaseModel):
    data: Path


class Out(BaseModel):
    out: Path


def _recipe(*, write: str = WRITE, amend: str = AMEND, **first) -> Recipe:
    """`read` is wired to `write` alone; only the in-place `amend` of the
    same file puts it after `amend`. `first` sets fields of the first cab."""
    positional = {name: ParamMeta(positional=True) for name in ("script", "data", "out")}

    def in_place(name: str, **settings) -> Cab:
        meta = {name: positional[name] for name in ("script", "data")}
        return Cab(name=name, command=f"{sys.executable} -c", inputs_model=DataIn, outputs_model=Root, field_meta=meta, input_mutability={"data": Mutability.MUTABLE}, **settings)

    read = Cab(name="read", command=f"{sys.executable} -c", inputs_model=ReadIn, outputs_model=Out, field_meta=positional)
    return Recipe(
        name="pipe",
        inputs_model=Root,
        outputs_model=Out,
        steps=[
            StepRef(name="write", step=in_place("write", **first), params={"script": write}, wiring={"data": InputRef(field="data")}),
            StepRef(
                name="amend", step=in_place("amend", resources=Resources(cpus=4, memory="8GB")), params={"script": amend}, wiring={"data": OutputRef(step="write", field="data")}
            ),
            StepRef(name="read", step=read, params={"script": READ, "out": "out.txt"}, wiring={"data": OutputRef(step="write", field="data")}),
        ],
        output_wiring={"out": OutputRef(step="read", field="out")},
    )


def _bundle(workspace: Path, recipe: Recipe | None = None):
    return freeze_recipe(recipe or _recipe(), {"data": workspace / "data.txt"}, config=AppConfig(), workspace=workspace)


def _export(workspace: Path, recipe: Recipe | None = None) -> tuple[CommandGraph, Path, ExecutionPlan]:
    graph = export_command_graph(_bundle(workspace, recipe), submission_root=workspace / "runs", worker_python=Path(sys.executable))
    directory = Path(graph.submission)
    return graph, directory, ExecutionPlan.model_validate_json((directory / "execution.json").read_text())


def _step(directory: Path, plan: ExecutionPlan, name: str) -> int:
    """One step command, in this process."""
    return worker.execute_step(directory, name, plan.attempt(name).attempt_id)


def _records(directory: Path) -> set[str]:
    return {str(path.relative_to(directory)) for path in (directory / "attempts").rglob("*.json")}


def _states(finalization: Finalization) -> dict[str, str]:
    return {step.step_path: step.state for step in finalization.steps}


def _owned(plan: ExecutionPlan) -> bool:
    return inspect_workspace(Path(plan.ownership_workspace), str(plan.workflow_id)) is not None


def _until(condition, seconds: float = 30.0):
    deadline = time.monotonic() + seconds
    while not (value := condition()):
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.02)
    return value


def _running(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except (FileNotFoundError, ProcessLookupError):  # gone before the open, or before the read
        return False


@contextmanager
def _waiting(workspace: Path, *, argv=list, **first):
    """An exported run whose first step command is a live process, started as
    `argv` makes of its command, with its tool's pid."""
    graph, directory, plan = _export(workspace, _recipe(write=WAIT, **first))
    process = subprocess.Popen(argv(graph.steps[0].argv), cwd="/", stderr=subprocess.DEVNULL)
    tool = None
    try:
        tool = int(_until(lambda: (workspace / "pid").exists() and (workspace / "pid").read_text()))
        yield graph, directory, plan, process, tool
    finally:
        (workspace / "go").touch()  # ends a tool that outlived its command
        process.kill()
        process.wait()
        if tool is not None:
            _until(lambda: not _running(tool))


@pytest.fixture
def waiting_step(tmp_path):
    with _waiting(tmp_path) as run:
        yield run


def _patched(setup: str):
    """Makes a step command that runs `setup` first, with `s` the module that
    starts and stops tools."""

    def patch(argv) -> list[str]:
        at = argv.index("-m")
        code = f"import shinobi.backends._stream as s;{setup};from shinobi.offload.worker import main;raise SystemExit(main())"
        return [*argv[:at], "-c", code, *argv[at + 2 :]]

    return patch


@pytest.fixture
def docker(tmp_path, monkeypatch):
    """The folder of a fake `docker` on PATH, and the settings of a cab that uses it."""
    folder = tmp_path / "engine"
    folder.mkdir()
    (folder / "docker").write_text(FAKE_DOCKER)
    (folder / "docker").chmod(0o755)
    monkeypatch.setenv("PATH", str(folder), prepend=os.pathsep)
    return folder, {"image": f"repo/tool@sha256:{'a' * 64}", "backend": "docker"}


@pytest.fixture
def no_scheduler(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("an externally run submission must not ask the scheduler")

    for name in ("status_slurm", "query_job_states"):
        monkeypatch.setattr(f"shinobi.offload.slurm.{name}", refuse)


# --- the export -----------------------------------------------------------


def test_export_returns_commands_and_dependencies(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    graph = export_command_graph(_bundle(tmp_path), submission_root=Path("runs"))
    directory = tmp_path / "runs" / str(graph.workflow_id)  # absolute, though the root was not
    plan = ExecutionPlan.model_validate_json((directory / "execution.json").read_text())

    assert (graph.recipe, graph.workspace, graph.submission) == ("pipe", str(tmp_path), str(directory))
    assert {step.name: step.depends_on for step in graph.steps} == {"write": (), "amend": ("write",), "read": ("write", "amend")}
    assert [list(step.argv) for step in graph.steps] == [step_argv(plan.worker, directory, plan.attempt(step.name)) for step in graph.steps]
    assert graph.finalizer.depends_on == ("write", "amend", "read")
    assert list(graph.finalizer.argv) == finalizer_argv(plan.worker, directory)
    assert "data.txt" in " ".join(graph.steps[2].access_reasons)
    assert plan.engine == "worker"
    assert plan.dependencies == {step.name: step.depends_on for step in graph.steps}

    text = (directory / "commands.json").read_text()
    assert CommandGraph.model_validate_json(text) == graph
    assert [step["resources"] for step in json.loads(text)["steps"]] == [None, {"cpus": 4.0, "memory": 8_000_000_000}, None]


def test_export_carries_the_same_order_as_slurm(tmp_path):
    graph, _directory, _plan = _export(tmp_path)
    workflow = prepare_worker_slurm(_bundle(tmp_path), submission_root=tmp_path / "slurm", worker_python=Path(sys.executable))
    slurm = [(job.name, job.depends_on, job.access_reasons) for job in (*workflow.jobs, workflow.finalizer)]
    assert slurm == [(step.name, list(step.depends_on), list(step.access_reasons)) for step in (*graph.steps, graph.finalizer)]


def test_export_claims_the_workspace_and_is_discoverable(tmp_path):
    graph, directory, plan = _export(tmp_path)
    owner = inspect_workspace(Path(plan.ownership_workspace))
    assert (owner.workflow_id, owner.submission) == (str(graph.workflow_id), str(directory))
    assert (directory / "ownership.json").is_file()
    (launch,) = discover(tmp_path)
    assert (launch.engine, launch.name, launch.workflow_id) == ("worker", "pipe", str(graph.workflow_id))
    assert not (directory / "jobs").exists() and not (directory / "logs").exists()

    before = pointer_path(tmp_path, str(graph.workflow_id)).read_text()
    with pytest.raises(OffloadCompileError, match="already begun"):
        _claim_submission(directory, engine="worker")
    assert pointer_path(tmp_path, str(graph.workflow_id)).read_text() == before
    assert _owned(plan)


def test_export_refused_by_a_competing_owner_leaves_nothing(tmp_path):
    first, _directory, plan = _export(tmp_path)
    with pytest.raises(WorkspaceOwnershipError, match=str(first.workflow_id)) as caught:
        _export(tmp_path)
    assert not getattr(caught.value, "__notes__", [])
    assert [path.name for path in (tmp_path / "runs").iterdir()] == [str(first.workflow_id)]
    assert [launch.workflow_id for launch in discover(tmp_path)] == [str(first.workflow_id)]
    assert _owned(plan)


def test_export_that_fails_after_the_claim_keeps_it_and_says_how_to_release_it(tmp_path, monkeypatch):
    import shinobi.offload.bundle as bundle_module

    real = bundle_module.write_new

    def no_space(path, model):
        if path.name == "ownership.json":
            raise OSError("no space left on device")
        return real(path, model)

    with monkeypatch.context() as patch, pytest.raises(OSError, match="no space") as caught:
        patch.setattr(bundle_module, "write_new", no_space)
        _export(tmp_path)
    (directory,) = (tmp_path / "runs").iterdir()
    plan = ExecutionPlan.model_validate_json((directory / "execution.json").read_text())
    command = shlex.join(finalizer_argv(plan.worker, directory))
    (note,) = caught.value.__notes__
    assert note.endswith(f"run: {command}")
    assert [launch.workflow_id for launch in discover(tmp_path)] == [directory.name]
    assert inspect_workspace(Path(plan.ownership_workspace)).workflow_id == directory.name

    assert subprocess.run(shlex.split(command), cwd="/", capture_output=True).returncode == 1
    assert _states(Finalization.model_validate_json((directory / "finalization.json").read_text())) == dict.fromkeys(("write", "amend", "read"), "cancelled")
    assert inspect_workspace(Path(plan.ownership_workspace)) is None


def test_export_whose_claim_cannot_be_rolled_back_keeps_the_submission(tmp_path, monkeypatch):
    def unavailable(*args, **kwargs):
        raise OSError("storage went away")

    with monkeypatch.context() as patch, pytest.raises(OSError, match="storage went away") as caught:
        patch.setattr(WorkspaceRegistryStore, "acquire", unavailable)
        patch.setattr(WorkspaceOwnershipStore, "release", unavailable)
        _export(tmp_path)
    (directory,) = (tmp_path / "runs").iterdir()
    plan = ExecutionPlan.model_validate_json((directory / "execution.json").read_text())
    assert _owned(plan) and not (directory / "submission-claim.json").exists()

    command = caught.value.__notes__[-1].partition("to release it, run: ")[2]
    assert subprocess.run(shlex.split(command), cwd="/", capture_output=True).returncode == 1
    assert inspect_workspace(Path(plan.ownership_workspace)) is None
    _export(tmp_path)


def test_export_that_cannot_tell_whether_it_holds_a_claim_keeps_the_submission(tmp_path, monkeypatch):
    def unreadable(*args, **kwargs):
        raise OSError("cannot read the claim")

    _graph, first, _plan = _export(tmp_path)
    monkeypatch.setattr("shinobi.offload.commands.inspect_workspace", unreadable)
    with pytest.raises(WorkspaceOwnershipError) as caught:
        _export(tmp_path)
    (kept,) = set((tmp_path / "runs").iterdir()) - {first}
    assert str(kept) in caught.value.__notes__[-1]


def _reading_recipe() -> Recipe:
    class Nothing(BaseModel):
        pass

    meta = {name: ParamMeta(positional=True) for name in ("script", "data")}
    look = Cab(name="look", command=f"{sys.executable} -c", inputs_model=DataIn, outputs_model=Nothing, field_meta=meta, input_mutability={"data": Mutability.IMMUTABLE})
    steps = [StepRef(name="look", step=look, params={"script": _PRELUDE + "p.read_text()"}, wiring={"data": InputRef(field="data")})]
    return Recipe(name="look", inputs_model=Root, outputs_model=Nothing, steps=steps)


def test_a_run_cannot_be_settled_before_its_export_holds_the_claim(tmp_path, monkeypatch):
    """The run can be found, and its finalize command with it, before the claim is taken."""
    import shinobi.ownership as ownership

    real, early = ownership.acquire_workspace, []

    def finalized_meanwhile(*args, submission, **options):
        early.append(worker.finalize_submission(submission))
        return real(*args, submission=submission, **options)

    monkeypatch.setattr(worker, "_RUN_LOCK_WAIT", 0)
    monkeypatch.setattr(ownership, "acquire_workspace", finalized_meanwhile)
    _graph, directory, plan = _export(tmp_path)
    assert len(early) == 1 and not (directory / "finalization.json").exists()
    assert [_step(directory, plan, name) for name in ("write", "amend", "read")] == [0, 0, 0]
    assert worker.finalize_submission(directory).complete
    assert not _owned(plan)


def test_a_recipe_that_writes_nothing_runs_and_settles_without_a_claim(tmp_path):
    (tmp_path / "data.txt").write_text("one")
    _graph, directory, plan = _export(tmp_path, _reading_recipe())
    assert not plan.ownership_required and not (directory / "ownership.json").exists()
    assert inspect_workspace(tmp_path) is None
    assert _step(directory, plan, "look") == 0
    assert worker.finalize_submission(directory).complete


def test_export_without_a_claim_to_keep_leaves_nothing_when_it_fails(tmp_path, monkeypatch):
    def no_space(*args, **kwargs):
        raise OSError("no space left on device")

    (tmp_path / "data.txt").write_text("one")
    monkeypatch.setattr("shinobi.offload.commands._claim_submission", no_space)
    with pytest.raises(OSError, match="no space") as caught:
        _export(tmp_path, _reading_recipe())
    assert not getattr(caught.value, "__notes__", [])
    assert list((tmp_path / "runs").iterdir()) == []


def test_export_refuses_strict_datasets_before_staging(tmp_path):
    class StrictIn(BaseModel):
        script: str
        data: MeasurementSetV2

    class StrictRoot(BaseModel):
        data: MeasurementSetV2

    class Empty(BaseModel):
        pass

    image = Cab(name="image", command="true", inputs_model=StrictIn, outputs_model=Empty)
    plain = Cab(name="plain", command="true", inputs_model=Empty, outputs_model=Empty)
    recipe = Recipe(
        name="strict",
        inputs_model=StrictRoot,
        outputs_model=Empty,
        steps=[StepRef(name="plain", step=plain), StepRef(name="image", step=image, params={"script": ""}, wiring={"data": InputRef(field="data")})],
    )
    (tmp_path / "data.txt").mkdir()
    with pytest.raises(DatasetLifecycleUnavailableError) as caught:
        _export(tmp_path, recipe)
    message = str(caught.value)
    assert message.startswith("step(s) image carry a strict") and "Slurm worker route" in message and "Mutability.MUTABLE" in message
    assert not (tmp_path / "runs").exists()


# --- running the commands -------------------------------------------------


def test_commands_run_from_json_alone(tmp_path):
    """An engine that knows nothing but `commands.json`, in real processes."""
    _graph, directory, plan = _export(tmp_path)
    exported = json.loads((directory / "commands.json").read_text())
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()

    def run(step) -> int:
        return subprocess.run(step["argv"], cwd=elsewhere, capture_output=True).returncode

    with ThreadPoolExecutor() as pool:
        futures = {}
        for step in exported["steps"]:  # topological, so every parent is already here
            parents = [futures[name] for name in step["depends_on"]]
            futures[step["name"]] = pool.submit(lambda step=step, parents=parents: run(step) if all(parent.result() == 0 for parent in parents) else None)
    assert {name: future.result() for name, future in futures.items()} == {"write": 0, "amend": 0, "read": 0}
    assert (tmp_path / "out.txt").read_text() == "one two three"
    assert _owned(plan)

    assert run(exported["finalizer"]) == 0
    manifest = RunManifest.model_validate_json((directory / "manifest.json").read_text())
    assert manifest.backend == "worker"
    assert inspect_workspace(Path(plan.ownership_workspace)) is None
    published = (directory / "finalization.json").read_bytes()
    assert run(exported["finalizer"]) == 0
    assert (directory / "finalization.json").read_bytes() == published


def test_finalizing_before_any_step_closes_the_run(tmp_path):
    _graph, directory, plan = _export(tmp_path)
    finalized = worker.finalize_submission(directory)
    assert not finalized.complete and finalized.manifest is None
    assert _states(finalized) == dict.fromkeys(("write", "amend", "read"), "cancelled")
    assert inspect_workspace(Path(plan.ownership_workspace)) is None

    assert _step(directory, plan, "write") == 1
    assert _records(directory) == set()
    assert not (tmp_path / "data.txt").exists()


def test_a_failed_step_leaves_its_dependants_cancelled(tmp_path):
    _graph, directory, plan = _export(tmp_path, _recipe(amend=FAIL))
    assert _step(directory, plan, "write") == 0
    assert _step(directory, plan, "amend") == 1
    assert _step(directory, plan, "read") == 1
    finalized = worker.finalize_submission(directory)
    assert _states(finalized) == {"write": "succeeded", "amend": "failed", "read": "cancelled"}
    assert not finalized.complete and not (directory / "manifest.json").exists()
    assert inspect_workspace(Path(plan.ownership_workspace)) is None


def test_a_dependant_started_early_is_refused_without_a_record(tmp_path, caplog):
    _graph, directory, plan = _export(tmp_path)
    assert _step(directory, plan, "amend") == 1  # wired to write
    assert _records(directory) == set()
    assert _step(directory, plan, "write") == 0
    before = _records(directory)
    assert _step(directory, plan, "read") == 1  # only the in-place write puts it after amend
    assert _records(directory) == before
    assert "must follow amend" in caplog.text

    assert [_step(directory, plan, name) for name in ("amend", "read")] == [0, 0]
    assert (tmp_path / "out.txt").read_text() == "one two three"


def test_repeating_a_committed_step_exits_zero_without_running_it(tmp_path):
    _graph, directory, plan = _export(tmp_path)
    assert _step(directory, plan, "write") == 0
    (tmp_path / "data.txt").write_text("changed since")
    before = _records(directory)
    assert _step(directory, plan, "write") == 0
    assert (tmp_path / "data.txt").read_text() == "changed since"
    assert _records(directory) == before


def test_repeating_a_failed_or_started_step_is_refused(tmp_path):
    _graph, directory, plan = _export(tmp_path, _recipe(write=FAIL))
    assert _step(directory, plan, "write") == 1
    before = _records(directory)
    assert _step(directory, plan, "write") == 1
    assert _records(directory) == before

    (directory / "attempts" / str(plan.attempt("write").attempt_id) / "final.json").unlink()  # as if it had been killed
    before = _records(directory)
    assert _step(directory, plan, "write") == 1
    assert _records(directory) == before


def test_a_step_whose_claim_is_gone_is_refused_without_a_record(tmp_path, caplog):
    """A finalizer may die after releasing the claim and before publishing."""
    _graph, directory, plan = _export(tmp_path)
    worker.finalize_submission(directory)
    (directory / "finalization.json").unlink()
    assert not _owned(plan)
    assert _step(directory, plan, "write") == 1
    assert "its workspace claim is not confirmed" in caplog.text
    assert _records(directory) == set()
    assert _states(worker.finalize_submission(directory)) == dict.fromkeys(("write", "amend", "read"), "cancelled")


def test_a_simultaneous_copy_of_a_step_command_is_refused_without_a_record(tmp_path, monkeypatch, caplog):
    """The copy arrives once the original has passed every check, and before it records anything."""
    _graph, directory, plan = _export(tmp_path)
    real, copies = worker._execute_step_invocation, []

    def with_a_copy(*args):
        if not copies:
            began = time.monotonic()
            copies.append(None)
            copies[0] = (_step(directory, plan, "write"), _records(directory), time.monotonic() - began)
        return real(*args)

    monkeypatch.setattr(worker, "_execute_step_invocation", with_a_copy)
    assert _step(directory, plan, "write") == 0
    ((code, records, seconds),) = copies
    assert (code, records) == (1, set()) and seconds < 5
    assert "another copy of its command is running" in caplog.text


def test_records_are_found_despite_a_stale_lookup(tmp_path, monkeypatch):
    """`exists()` answers as an NFS client does from a cached failed lookup."""
    _graph, directory, plan = _export(tmp_path, _recipe(amend=FAIL))
    assert [_step(directory, plan, name) for name in ("write", "amend")] == [0, 1]
    amended = directory / "attempts" / str(plan.attempt("amend").attempt_id)
    (amended / "final.json").unlink()  # as if it had been killed
    real = Path.exists
    monkeypatch.setattr(Path, "exists", lambda path, **options: path.name not in ("started.json", "final.json", "finalization.json") and real(path, **options))

    before = _records(directory)
    assert [_step(directory, plan, name) for name in ("write", "amend")] == [0, 1]
    assert _records(directory) == before
    assert _states(worker.finalize_submission(directory)) == {"write": "succeeded", "amend": "unknown", "read": "cancelled"}

    _graph, directory, plan = _export(tmp_path)
    worker.finalize_submission(directory)
    monkeypatch.setattr(worker, "_require_exact_owner", lambda *args: None)  # it would refuse a late step too
    assert _step(directory, plan, "write") == 1
    assert _records(directory) == set()


def test_a_failed_step_command_says_where_its_tools_output_is(tmp_path, caplog):
    _graph, directory, plan = _export(tmp_path, _recipe(write=FAIL))
    assert _step(directory, plan, "write") == 1
    record = directory / "attempts" / str(plan.attempt("write").attempt_id) / "final.json"
    assert f"step 'write' failed; see its record {record}" in caplog.text
    assert "out of cheese" in json.loads(record.read_text())["stderr"]


def test_a_surrounding_allocations_requeue_count_is_ignored(tmp_path, monkeypatch):
    monkeypatch.setenv("SLURM_RESTART_COUNT", "3")
    _graph, directory, plan = _export(tmp_path)
    assert [_step(directory, plan, step.name) for step in _graph.steps] == [0, 0, 0]
    finalized = worker.finalize_submission(directory)
    assert finalized.complete
    assert [step.attempt_id for step in finalized.steps] == [attempt.attempt_id for attempt in plan.attempts]


# --- settling -------------------------------------------------------------


def test_the_claim_outlives_a_killed_step_command_until_its_tool_ends(tmp_path, monkeypatch, caplog, no_scheduler, waiting_step):
    graph, directory, plan, process, tool = waiting_step
    monkeypatch.setattr(worker, "_RUN_LOCK_WAIT", 0.2)
    command = shlex.join(graph.finalizer.argv)

    assert worker.main(["finalize", "--submission", str(directory)]) == 1
    assert "a step command, or a process it started, is still running" in caplog.text and "Nothing was changed" in caplog.text
    assert not (directory / "finalization.json").exists()
    assert _owned(plan)
    observed = worker.finalize_submission(directory)
    assert _states(observed) == {"write": "running", "amend": "unknown", "read": "unknown"}

    launch = find(f"wf:{str(graph.workflow_id)[:8]}", tmp_path)
    assert probe(launch).state == RUNNING
    inspected = inspect_ownership(Path(plan.ownership_workspace))
    assert inspected.liveness == "live"
    with pytest.raises(WorkspaceOwnershipError, match="ownership is live"):
        reconcile_ownership(Path(plan.ownership_workspace))

    process.send_signal(signal.SIGKILL)
    process.wait()
    assert _running(tool)
    assert _states(worker.finalize_submission(directory))["write"] == "running"
    assert not (directory / "finalization.json").exists()
    assert probe(launch).state == RUNNING
    assert _owned(plan)
    invocation = directory / "attempts" / str(plan.attempt("write").attempt_id) / "invocation.lock"
    assert lock_held(invocation) is False  # the command's own, never its tool's

    (tmp_path / "go").touch()
    _until(lambda: not _running(tool))
    state = probe(launch)
    assert state.state == UNKNOWN
    assert "write=started, amend=not started" in state.detail and state.detail.endswith(f"run: {command}")
    inspected = inspect_ownership(Path(plan.ownership_workspace))
    assert inspected.liveness == "uncertain" and inspected.detail.endswith(f"run: {command}")
    with pytest.raises(WorkspaceOwnershipError, match="ownership is uncertain"):
        reconcile_ownership(Path(plan.ownership_workspace))
    assert _owned(plan)

    finalized = worker.finalize_submission(directory)
    assert _states(finalized) == {"write": "unknown", "amend": "cancelled", "read": "cancelled"}
    assert inspect_ownership(Path(plan.ownership_workspace)).liveness == "free"
    state = probe(launch)
    assert (state.state, state.exit_code) == (FINISHED, 1)


def test_the_claim_is_kept_while_a_tool_that_could_not_be_stopped_lives(tmp_path, monkeypatch):
    """The command gives up on its tool, says so and records the failure."""
    monkeypatch.setattr(worker, "_RUN_LOCK_WAIT", 2.0)
    with _waiting(tmp_path, argv=_patched("s._teardown=lambda child:False;s.terminate_all=lambda **kw:0")) as (_graph, directory, plan, process, tool):
        process.terminate()
        _until(lambda: worker._reached_phases(directory, [plan.attempt("write")]) == {"write": "final"})
        assert _running(tool)
        assert not worker.finalize_submission(directory).complete
        assert not (directory / "finalization.json").exists()
        assert _owned(plan)
        (tmp_path / "go").touch()
        assert process.wait(timeout=30) == 1
        assert _states(worker.finalize_submission(directory))["write"] == "failed"
        assert not _owned(plan)


@pytest.mark.parametrize("ending", ["killed", "cancelled"])
def test_a_container_that_may_still_run_keeps_the_claim_until_it_is_released_by_hand(tmp_path, docker, caplog, ending):
    folder, settings = docker
    (folder / "stubborn").touch()
    with _waiting(tmp_path, argv=_patched("s.TERM_GRACE_SECONDS=s.KILL_GRACE_SECONDS=0.2"), **settings) as (_graph, directory, plan, process, container):
        process.send_signal(signal.SIGKILL if ending == "killed" else signal.SIGTERM)
        assert process.wait(timeout=60) == (-signal.SIGKILL if ending == "killed" else 1)
        assert _running(container)
        if ending == "killed":
            os.kill(_until(lambda: _client_of(container)), signal.SIGKILL)  # or it would hold the run lock
        assert worker._reached_phases(directory, [plan.attempt("write")]) == {"write": "started"}

        before = _records(directory)
        assert worker.main(["finalize", "--submission", str(directory)]) == 1
        assert not (directory / "finalization.json").exists() and _records(directory) == before
        assert _owned(plan)
        release = f"stimela-ninja workspace release --workdir {plan.ownership_workspace} --workflow-id {plan.workflow_id} --force"
        assert "step(s) write were interrupted, and their container may still be running on the node that ran them" in caplog.text
        assert f"run `{release}`" in caplog.text

        released = CliRunner().invoke(ninja, shlex.split(release)[1:])
        assert released.exit_code == 0, released.output
        assert _states(worker.finalize_submission(directory)) == {"write": "unknown", "amend": "cancelled", "read": "cancelled"}
        assert (directory / "finalization.json").exists()


def test_a_slurm_step_still_records_a_container_it_could_not_stop_as_failed(tmp_path, docker, monkeypatch):
    def unstoppable(*args, **kwargs):
        raise TeardownIncomplete("could not be stopped")

    bundle = _bundle(tmp_path, _recipe(**docker[1]))
    directory = prepare_worker_slurm(bundle, submission_root=tmp_path / "slurm", worker_python=Path(sys.executable)).submission_dir
    _submission, _bundle_read, plan, *_rest = _claim_submission(directory, engine="slurm-worker")
    monkeypatch.setattr(worker, "_dispatch", unstoppable)
    assert _step(directory, plan, "write") == 1
    assert worker._final_records(directory, plan, [plan.attempt("write")])["write"].state == "failed"


def _client_of(container: int) -> int:
    return int(Path(f"/proc/{container}/stat").read_text().rsplit(")", 1)[1].split()[1])


def test_a_container_step_that_fails_or_is_stopped_settles_as_usual(tmp_path, docker):
    _folder, settings = docker
    _graph, directory, plan = _export(tmp_path, _recipe(write=FAIL, **settings))
    assert _step(directory, plan, "write") == 1
    assert _states(worker.finalize_submission(directory))["write"] == "failed"
    assert not _owned(plan)

    with _waiting(tmp_path, **settings) as (_graph, directory, plan, process, container):
        process.terminate()
        assert process.wait(timeout=30) == 1
        assert not _running(container)
        assert _states(worker.finalize_submission(directory))["write"] == "failed"
        assert not _owned(plan)


def test_the_second_of_two_finalizers_returns_the_firsts_result(tmp_path, monkeypatch, caplog):
    """The first settles, and another run claims the workspace, while the second waits for the lock."""
    _graph, directory, plan = _export(tmp_path)
    real, first = worker.run_lock, []

    def settled_meanwhile(submission_dir, **options):
        monkeypatch.setattr(worker, "run_lock", real)
        first.append(worker.finalize_submission(submission_dir))
        first.append(_export(tmp_path)[2])
        return real(submission_dir, **options)

    monkeypatch.setattr(worker, "run_lock", settled_meanwhile)
    assert worker.finalize_submission(directory) == first[0]
    assert "not releasing workspace ownership" not in caplog.text  # it did not settle the run again
    assert _owned(first[1]) and not _owned(plan)


@pytest.mark.parametrize("engine, installed", [("slurm-worker", False), ("worker", True)])
def test_only_an_externally_run_step_command_handles_signals(tmp_path, monkeypatch, engine, installed):
    if engine == "worker":
        _graph, directory, plan = _export(tmp_path)
    else:
        directory = prepare_worker_slurm(_bundle(tmp_path), submission_root=tmp_path / "slurm", worker_python=Path(sys.executable)).submission_dir
        plan = ExecutionPlan.model_validate_json((directory / "execution.json").read_text())
    calls = []
    monkeypatch.setattr(worker, "install_signal_handlers", lambda: calls.append(1))
    monkeypatch.setattr(worker, "execute_step", lambda *args, **kwargs: 0)
    assert worker.main(["run", "--submission", str(directory), "--step", "write", "--attempt-id", str(plan.attempt("write").attempt_id)]) == 0
    assert bool(calls) is installed


def test_a_step_command_that_outwaits_the_finalizer_does_not_start(tmp_path, monkeypatch):
    """The run is settled between the command's launch and its run lock."""
    _graph, directory, plan = _export(tmp_path)
    real = worker.run_lock

    def settled_meanwhile(submission_dir, **options):
        monkeypatch.setattr(worker, "run_lock", real)
        worker.finalize_submission(submission_dir)
        return real(submission_dir, **options)

    monkeypatch.setattr(worker, "run_lock", settled_meanwhile)
    assert _step(directory, plan, "write") == 1
    assert (directory / "finalization.json").is_file()
    assert _records(directory) == set()


def test_cancelling_a_step_command_stops_its_tool_first(waiting_step):
    """The tool has its own session: a signal to the command alone must reach it."""
    _graph, directory, _plan, process, tool = waiting_step
    assert _running(tool)
    process.terminate()
    assert process.wait(timeout=30) == 1
    assert not _running(tool)
    assert _states(worker.finalize_submission(directory))["write"] == "failed"


def test_scheduler_records_cannot_settle_an_externally_run_submission(tmp_path, monkeypatch):
    _graph, directory, plan = _export(tmp_path)
    for index, attempt in enumerate(plan.attempts):
        write_new(
            directory / "jobs" / f"{index}.json",
            SubmittedJob(workflow_id=plan.workflow_id, bundle_digest=plan.bundle_digest, step_path=attempt.step_path, attempt_id=attempt.attempt_id, job_id=str(index + 1)),
        )
    write_new(directory / "finalizer-job.json", SubmittedFinalizer(workflow_id=plan.workflow_id, bundle_digest=plan.bundle_digest, job_id="9"))
    monkeypatch.setenv("SLURM_JOB_ID", "9")
    monkeypatch.setattr("shinobi.offload.slurm.status_slurm", lambda jobs: dict.fromkeys(jobs, "COMPLETED"))
    monkeypatch.setattr(worker, "_RUN_LOCK_WAIT", 0.1)
    with run_lock(directory, shared=True):
        worker.finalize_submission(directory)
        assert inspect_ownership(Path(plan.ownership_workspace)).liveness == "live"
    assert not (directory / "finalization.json").exists()
    assert _owned(plan)


def test_a_lost_run_lock_settles_nothing_and_starts_nothing(tmp_path):
    _graph, directory, plan = _export(tmp_path)
    with run_lock(directory, shared=True) as held:
        held.path.unlink()
        with pytest.raises(worker.BundleError, match="run.lock is missing"):
            worker.finalize_submission(directory)
        assert not held.path.exists()
    assert _step(directory, plan, "write") == 1
    assert _records(directory) == set()
    assert _owned(plan)


def test_the_finalizer_never_recreates_a_run_lock_that_a_stale_lookup_still_shows(tmp_path, monkeypatch):
    _graph, directory, plan = _export(tmp_path)
    lock, real = run_lock(directory).path, Path.is_file
    with run_lock(directory, shared=True):
        lock.unlink()
        monkeypatch.setattr(Path, "is_file", lambda path, **options: path == lock or real(path, **options))
        with pytest.raises(worker.BundleError, match="run.lock is missing"):
            worker.finalize_submission(directory)
    assert not lock.exists() and _owned(plan)


def test_the_attempts_are_listed_once_however_many_steps_there_are(tmp_path, monkeypatch):
    """Not once per step, each time naming every step's attempt."""
    _graph, directory, plan = _export(tmp_path)
    assert [_step(directory, plan, name) for name in ("write", "amend", "read")] == [0, 0, 0]
    real, listed = os.listdir, []
    monkeypatch.setattr(os, "listdir", lambda path=".": listed.append(Path(path)) or real(path))

    worker._external_status(directory, plan)
    assert listed.count(directory / "attempts") == 1
    listed.clear()
    worker._final_records(directory, plan, plan.attempts)
    assert listed.count(directory / "attempts") == 1
    listed.clear()
    assert worker.finalize_submission(directory).complete
    assert listed.count(directory / "attempts") <= 2


def test_a_duplicates_diagnostic_does_not_hide_a_committed_result(tmp_path):
    _graph, directory, plan = _export(tmp_path)
    assert [_step(directory, plan, name) for name in ("write", "amend", "read")] == [0, 0, 0]
    attempt = directory / "attempts" / str(plan.attempt("write").attempt_id)
    for phase in ("requeue", "publication-error"):
        (attempt / f"{phase}.json").write_text("a duplicate's, never read")
    assert worker.finalize_submission(directory).complete


def test_a_step_that_could_not_publish_is_failed_and_its_diagnostic_is_named(tmp_path):
    _graph, directory, plan = _export(tmp_path, _recipe(write=LOSE_CLAIM))
    assert _step(directory, plan, "write") == 1
    step = worker.finalize_submission(directory).steps[0]
    assert step.state == "failed"
    assert step.record.endswith("publication-error.json")
    assert "workspace-ownership" in json.loads((directory / step.record).read_text())["error"]


# --- one route's submission on the other ----------------------------------


def test_submit_worker_slurm_refuses_an_exported_submission(tmp_path, monkeypatch):
    _graph, directory, plan = _export(tmp_path)

    def no_sbatch(*args, **kwargs):
        raise AssertionError("nothing may be submitted")

    monkeypatch.setattr("shinobi.offload.slurm.subprocess.run", no_sbatch)
    with pytest.raises(OffloadCompileError, match="prepared for engine 'worker'"):
        submit_worker_slurm(WorkerSlurmWorkflow(submission_dir=directory, jobs=[], finalizer=None))
    assert _owned(plan)


@pytest.mark.parametrize(
    "change",
    [
        {"engine": "slurm-worker"},
        {"dependencies": {"write": []}},
        {"dependencies": {"write": [], "amend": ["elsewhere"], "read": []}},
        {"dependencies": {"write": ["write"], "amend": [], "read": []}},
    ],
)
def test_an_execution_plan_rejects_dependencies_that_do_not_fit_it(tmp_path, change):
    _graph, _directory, plan = _export(tmp_path)
    with pytest.raises(ValueError, match="dependencies"):
        ExecutionPlan.model_validate(plan.model_dump(mode="json") | change)


# --- the operator's view --------------------------------------------------


def test_ninja_shows_an_exported_run_without_asking_the_scheduler(tmp_path, no_scheduler):
    graph, directory, plan = _export(tmp_path)
    ref = f"wf:{str(graph.workflow_id)[:8]}"

    def invoke(*args):
        return CliRunner().invoke(ninja, [*args, "--workdir", str(tmp_path)])

    row = next(line for line in invoke("runs").output.splitlines() if ref in line).split()
    assert row[:4] == [ref, "pipe", "(worker)", "UNKNOWN"]
    status = invoke("status", ref)
    assert status.exit_code == 0, status.output
    assert status.output.startswith("UNKNOWN\nwrite=not started, amend=not started, read=not started; no step command is running;")

    logs = invoke("logs", ref)
    assert logs.exit_code == 1 and isinstance(logs.exception, SystemExit)
    assert f"{directory}/attempts/<attempt-id>/final.json" in logs.output.replace("\n", "")
    with pytest.raises(BackendError, match="no log files"):
        list(worker.follow_worker(find(ref, tmp_path).handle))

    assert [_step(directory, plan, name) for name in ("write", "amend", "read")] == [0, 0, 0]
    worker.finalize_submission(directory)
    assert invoke("status", ref).output.splitlines() == ["FINISHED (success)", "write=succeeded, amend=succeeded, read=succeeded"]


def test_status_does_not_wait_for_or_disturb_the_run_lock(tmp_path, no_scheduler):
    graph, directory, plan = _export(tmp_path)
    launch = find(str(graph.workflow_id), tmp_path)
    (directory / "run.lock").unlink()
    state = probe(launch)
    assert state.state == UNKNOWN and "the run lock cannot be checked" in state.detail
    assert not (directory / "run.lock").exists()
    assert _owned(plan) and not (directory / "finalization.json").exists()
