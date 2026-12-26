from __future__ import annotations

import importlib.util
import json
import os
import platform
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import pytest
from pydantic import BaseModel

from shinobi.cache import get_cache_manifest
from shinobi.config import AppConfig
from shinobi.offload.bundle import RecipeBundle, freeze_recipe, write_new
from shinobi.offload.records import AttemptRecord
from shinobi.offload.slurm import (
    OffloadCompileError,
    WorkerSubmissionError,
    _worker_python_identity,
    compile_slurm,
    prepare_worker_slurm,
    submit_worker_slurm,
)
from shinobi.offload.worker import (
    ExecutionPlan,
    SubmittedFinalizer,
    SubmittedJob,
    WorkerHandleRecord,
    execute_step as _execute_step_impl,
    finalize_submission,
)
from shinobi.ownership import WorkspaceOwnershipError, acquire_workspace, inspect_workspace
from shinobi.provenance import RunManifest
from shinobi.snapshots import Chain, HeadStatus, Marker, chain_id, faults, get_journal, reconcile, state_name
from shinobi.steps.schema import Cab, InputRef, Mutability, OutputRef, ParamMeta, Recipe, Resources, StepRef
from tests._worker import _activate_worker, acquire_worker_ownership, execute_step, prepare_cached

# Some of these run ninja in a process of its own.
pytestmark = pytest.mark.usefixtures("child_home")


class RootIn(BaseModel):
    first: str = "first.txt"


class WriteIn(BaseModel):
    script: str
    out: str


class CopyIn(BaseModel):
    script: str
    src: Path
    out: str


class PathOut(BaseModel):
    out: Path


class MutationRoot(BaseModel):
    ms: Path


class MutationIn(BaseModel):
    script: str
    ms: Path


@pytest.fixture(autouse=True)
def _clear_snapshot_faults():
    faults.hooks.clear()
    yield
    faults.hooks.clear()


def _cab(name: str, model: type[BaseModel]) -> Cab:
    return Cab(
        name=name,
        command=f"{sys.executable} -c",
        inputs_model=model,
        outputs_model=PathOut,
        field_meta={field: ParamMeta(positional=True) for field in model.model_fields},
    )


def _mutation_cab(name: str) -> Cab:
    return Cab(
        name=name,
        command=f"{sys.executable} -c",
        inputs_model=MutationIn,
        outputs_model=MutationRoot,
        field_meta={"script": ParamMeta(positional_head=True), "ms": ParamMeta(positional=True)},
        input_mutability={"ms": Mutability.MUTABLE},
    )


def _mutation_recipe(tmp_path: Path, *, seed: str = "vis", flag="default", crash_cal: bool = False, flag_cache: bool | None = None) -> Recipe:
    split = _mutation_cab("split")
    flag_cab = _mutation_cab("flag").model_copy(update={"cache": flag_cache}) if flag_cache is not None else _mutation_cab("flag")
    cal = _mutation_cab("cal")
    split_script = f"from pathlib import Path;import sys;p=Path(sys.argv[1]);p.mkdir(exist_ok=True);(p/'table.dat').write_text({seed!r})"
    flag_script = f"from pathlib import Path;import sys;p=Path(sys.argv[1])/'table.dat';p.write_text(p.read_text()+'|flag[{flag}]')"
    if crash_cal:
        sentinel = tmp_path / "crash.once"
        cal_script = (
            "from pathlib import Path;import sys;"
            "p=Path(sys.argv[1])/'table.dat';"
            f"s=Path({str(sentinel)!r});crash=s.exists();"
            "p.write_text(p.read_text()+('|PARTIAL' if crash else '|cal'));"
            "s.unlink() if crash else None;sys.exit(9 if crash else 0)"
        )
    else:
        cal_script = "from pathlib import Path;import sys;p=Path(sys.argv[1])/'table.dat';p.write_text(p.read_text()+'|cal')"
    return Recipe(
        name="mutation-worker",
        inputs_model=MutationRoot,
        outputs_model=MutationRoot,
        steps=[
            StepRef(name="split", step=split, params={"script": split_script}, wiring={"ms": InputRef(field="ms")}),
            StepRef(name="flag", step=flag_cab, params={"script": flag_script}, wiring={"ms": OutputRef(step="split", field="ms")}),
            StepRef(name="cal", step=cal, params={"script": cal_script}, wiring={"ms": OutputRef(step="flag", field="ms")}),
        ],
        output_wiring={"ms": OutputRef(step="cal", field="ms")},
        cache=True,
        cache_dir=str(tmp_path / "cache"),
    )


def _prepare_mutation(tmp_path: Path, recipe: Recipe, ms: Path):
    bundle = freeze_recipe(recipe, {"ms": ms}, config=AppConfig(), workspace=tmp_path)
    workflow = prepare_worker_slurm(bundle, submission_root=tmp_path / "runs", worker_python=Path(sys.executable))
    return workflow, ExecutionPlan.model_validate_json((workflow.submission_dir / "execution.json").read_text())


def _mixed_pystep_recipe(tmp_path: Path, mutate_ref: StepRef) -> Recipe:
    split = _mutation_cab("split")
    split_script = "from pathlib import Path;import sys;p=Path(sys.argv[1]);p.mkdir(exist_ok=True);(p/'table.dat').write_text('vis')"
    return Recipe(
        name="mixed-pystep-mutation",
        inputs_model=MutationRoot,
        outputs_model=MutationRoot,
        steps=[
            StepRef(name="split", step=split, params={"script": split_script}, wiring={"ms": InputRef(field="ms")}),
            mutate_ref.model_copy(update={"name": "mutate", "wiring": {"ms": OutputRef(step="split", field="ms")}}),
        ],
        output_wiring={"ms": OutputRef(step="mutate", field="ms")},
        cache=True,
        cache_dir=str(tmp_path / "cache"),
    )


def _prepare_mixed_pystep(tmp_path: Path, recipe: Recipe, ms: Path):
    bundle = freeze_recipe(recipe, {"ms": ms}, config=AppConfig(), workspace=tmp_path, code_roots=(Path.cwd(),))
    workflow = prepare_worker_slurm(bundle, submission_root=tmp_path / "runs", worker_python=Path(sys.executable))
    return workflow, ExecutionPlan.model_validate_json((workflow.submission_dir / "execution.json").read_text())


def _recipe() -> Recipe:
    write = _cab("write", WriteIn)
    copy = _cab("copy", CopyIn)
    return Recipe(
        name="worker-pipe",
        inputs_model=RootIn,
        outputs_model=PathOut,
        steps=[
            StepRef(
                name="write",
                step=write,
                params={"script": "from pathlib import Path;import sys;Path(sys.argv[1]).write_text('frozen');Path('junk.log').write_text('junk')"},
                wiring={"out": InputRef(field="first")},
            ),
            StepRef(
                name="copy",
                step=copy,
                params={
                    "script": "from pathlib import Path;import sys;Path(sys.argv[2]).write_text(Path(sys.argv[1]).read_text()+' worker')",
                    "out": "second.txt",
                },
                wiring={"src": OutputRef(step="write", field="out")},
            ),
        ],
        output_wiring={"out": OutputRef(step="copy", field="out")},
    )


def _prepared(tmp_path: Path):
    bundle = freeze_recipe(_recipe(), {}, config=AppConfig(), workspace=tmp_path)
    workflow = prepare_worker_slurm(bundle, submission_root=tmp_path / "runs", worker_python=Path(sys.executable))
    staged = RecipeBundle.read(workflow.submission_dir / "bundle.json")
    plan = ExecutionPlan.model_validate_json((workflow.submission_dir / "execution.json").read_text())
    return workflow, staged, plan


def _prepared_cached(tmp_path: Path, recipe: Recipe | None = None, config: AppConfig | None = None):
    return prepare_cached(tmp_path, recipe or _recipe(), config)


def _execute_all(workflow, plan):
    records = []
    for attempt in plan.attempts:
        assert execute_step(workflow.submission_dir, attempt.step_path, attempt.attempt_id) == 0
        bundle = RecipeBundle.read(workflow.submission_dir / "bundle.json")
        records.append(
            AttemptRecord.read(
                _final_record(workflow, attempt),
                workflow_id=plan.workflow_id,
                attempt_id=attempt.attempt_id,
                step_path=attempt.step_path,
                bundle_digest=bundle.digest,
            )
        )
    return records


def _final_record(workflow, attempt) -> Path:
    return workflow.submission_dir / "attempts" / str(attempt.attempt_id) / "final.json"


def test_worker_executes_wiring_in_shared_sandboxes_and_finalizes(tmp_path, monkeypatch):
    workflow, bundle, plan = _prepared(tmp_path)
    for attempt in plan.attempts:
        assert execute_step(workflow.submission_dir, attempt.step_path, attempt.attempt_id) == 0
    assert (tmp_path / "first.txt").read_text() == "frozen"
    assert (tmp_path / "second.txt").read_text() == "frozen worker"
    assert not (tmp_path / "junk.log").exists()
    assert list((workflow.submission_dir / "sandboxes").iterdir()) == []

    for index, attempt in enumerate(plan.attempts):
        write_new(
            workflow.submission_dir / "jobs" / f"{index:04d}.json",
            SubmittedJob(workflow_id=plan.workflow_id, bundle_digest=bundle.digest, step_path=attempt.step_path, attempt_id=attempt.attempt_id, job_id=str(100 + index)),
        )
    acquire_workspace(
        Path(plan.ownership_workspace or tmp_path),
        str(plan.workflow_id),
        kind="slurm",
        submission=workflow.submission_dir,
        accesses=((Path(access.path), access.writes) for access in plan.accesses),
    )
    monkeypatch.setattr("shinobi.offload.slurm.status_slurm", lambda jobs: dict.fromkeys(jobs, "COMPLETED"))
    finalized = finalize_submission(workflow.submission_dir)
    assert finalized.complete
    assert [step.step_path for step in finalized.steps] == ["write", "copy"]
    assert (workflow.submission_dir / "manifest.json").is_file()
    assert inspect_workspace(tmp_path) is None
    assert finalize_submission(workflow.submission_dir) == finalized


def test_worker_ownership_uses_frozen_registry_after_environment_changes(tmp_path, monkeypatch):
    workflow, _, plan = _prepared(tmp_path)
    redirected = tmp_path / "redirected-registry.json"
    monkeypatch.setenv("SHINOBI_OWNERSHIP_REGISTRY", str(redirected))
    assert plan.ownership_required
    for attempt in plan.attempts:
        assert execute_step(workflow.submission_dir, attempt.step_path, attempt.attempt_id) == 0
    import json

    marker = json.loads((workflow.submission_dir / "ownership.json").read_text())
    assert marker["registry"] == plan.ownership_registry
    assert not redirected.exists()
    assert (tmp_path / "second.txt").read_text() == "frozen worker"
    assert inspect_workspace(tmp_path) is None


def test_worker_preparation_topologically_orders_forward_references(tmp_path):
    recipe = _recipe()
    recipe.steps.reverse()
    bundle = freeze_recipe(recipe, {}, config=AppConfig(), workspace=tmp_path)

    workflow = prepare_worker_slurm(bundle, submission_root=tmp_path / "runs", worker_python=Path(sys.executable))

    assert [job.name for job in workflow.jobs] == ["write", "copy"]
    assert workflow.jobs[1].depends_on == ["write"]


def test_worker_refuses_runtime_resolved_write_path(tmp_path):
    class StemOut(BaseModel):
        stem: str

    class StemIn(BaseModel):
        stem: str

    class Done(BaseModel):
        pass

    class ProductOut(BaseModel):
        product: Path | None = None

    produce = Cab(name="produce", command="produce", inputs_model=RootIn, outputs_model=StemOut)
    consume = Cab(
        name="consume",
        command="consume",
        inputs_model=StemIn,
        outputs_model=ProductOut,
        field_meta={"stem": ParamMeta(write_path=True), "product": ParamMeta(implicit="{stem}.dat")},
    )
    recipe = Recipe(
        name="runtime-write",
        inputs_model=RootIn,
        outputs_model=Done,
        steps=[
            StepRef(name="produce", step=produce),
            StepRef(name="consume", step=consume, wiring={"stem": OutputRef(step="produce", field="stem")}),
        ],
    )
    bundle = freeze_recipe(recipe, {}, config=AppConfig(), workspace=tmp_path)

    submission_root = tmp_path / "runs"
    with pytest.raises(OffloadCompileError, match="write path isn't statically known"):
        prepare_worker_slurm(bundle, submission_root=submission_root, worker_python=Path(sys.executable))
    assert submission_root.is_dir()
    assert list(submission_root.iterdir()) == []


def test_worker_allows_unset_optional_path_output(tmp_path):
    class ProductOut(BaseModel):
        product: Path | None = None

    cab = Cab(name="optional-product", command="true", inputs_model=RootIn, outputs_model=ProductOut)
    recipe = Recipe(
        name="optional-product",
        inputs_model=RootIn,
        outputs_model=ProductOut,
        steps=[StepRef(name="optional-product", step=cab)],
        output_wiring={"product": OutputRef(step="optional-product", field="product")},
    )
    bundle = freeze_recipe(recipe, {}, config=AppConfig(), workspace=tmp_path)

    workflow = prepare_worker_slurm(bundle, submission_root=tmp_path / "runs", worker_python=Path(sys.executable))

    assert [job.name for job in workflow.jobs] == ["optional-product"]


def test_second_detached_run_uses_runtime_cache_and_committed_upstream_keys(tmp_path):
    first, _bundle, first_plan = _prepared_cached(tmp_path)
    assert [record.state for record in _execute_all(first, first_plan)] == ["succeeded", "succeeded"]

    second, _bundle, second_plan = _prepared_cached(tmp_path)
    records = _execute_all(second, second_plan)
    assert [record.state for record in records] == ["cached", "cached"]
    assert all(record.cache_key for record in records)
    assert records[1].output_keys["out"].cache_key == records[1].cache_key


def test_deleted_declared_product_forces_worker_rerun(tmp_path):
    first, _bundle, first_plan = _prepared_cached(tmp_path)
    _execute_all(first, first_plan)
    (tmp_path / "second.txt").unlink()

    second, _bundle, second_plan = _prepared_cached(tmp_path)
    records = _execute_all(second, second_plan)
    assert [record.state for record in records] == ["cached", "succeeded"]
    assert (tmp_path / "second.txt").read_text() == "frozen worker"


def test_changed_upstream_worker_identity_invalidates_its_descendant(tmp_path):
    first, _bundle, first_plan = _prepared_cached(tmp_path)
    _execute_all(first, first_plan)

    changed = _recipe().model_copy(deep=True)
    changed.steps[0].params["script"] = "from pathlib import Path;import sys;Path(sys.argv[1]).write_text('changed')"
    second, _bundle, second_plan = _prepared_cached(tmp_path, changed)
    records = _execute_all(second, second_plan)
    assert [record.state for record in records] == ["succeeded", "succeeded"]
    assert (tmp_path / "second.txt").read_text() == "changed worker"


def test_changed_worker_branch_keeps_unrelated_cache_hit(tmp_path):
    recipe = _recipe().model_copy(deep=True)
    recipe.steps.append(
        StepRef(
            name="unrelated",
            step=_cab("unrelated", WriteIn),
            params={
                "script": "from pathlib import Path;import sys;Path(sys.argv[1]).write_text('unrelated')",
                "out": "unrelated.txt",
            },
        )
    )
    first, _bundle, first_plan = _prepared_cached(tmp_path, recipe)
    assert [record.state for record in _execute_all(first, first_plan)] == ["succeeded", "succeeded", "succeeded"]

    changed = recipe.model_copy(deep=True)
    changed.steps[0].params["script"] = "from pathlib import Path;import sys;Path(sys.argv[1]).write_text('changed')"
    second, _bundle, second_plan = _prepared_cached(tmp_path, changed)
    assert [record.state for record in _execute_all(second, second_plan)] == ["succeeded", "succeeded", "cached"]


def test_recipe_cache_setting_is_not_dropped_by_worker_compilation(tmp_path):
    configured = _recipe().model_copy(update={"cache": True, "cache_dir": str(tmp_path / "scope-cache")})
    config = AppConfig()
    first, _bundle, first_plan = _prepared_cached(tmp_path, configured, config)
    _execute_all(first, first_plan)
    second, _bundle, second_plan = _prepared_cached(tmp_path, configured, config)
    assert [record.state for record in _execute_all(second, second_plan)] == ["cached", "cached"]


def test_worker_mutator_is_cacheable_once_snapshot_recovery_is_active(tmp_path):
    recipe = _recipe().model_copy(deep=True)
    recipe.steps[1].step.input_mutability["src"] = Mutability.MUTABLE
    first, _bundle, first_plan = _prepared_cached(tmp_path, recipe)
    assert [record.state for record in _execute_all(first, first_plan)] == ["succeeded", "succeeded"]

    second, _bundle, second_plan = _prepared_cached(tmp_path, recipe)
    records = _execute_all(second, second_plan)
    assert [record.state for record in records] == ["cached", "cached"]
    assert records[1].cache_key is not None


def test_changed_midchain_worker_restores_declared_predecessor_state(tmp_path):
    ms = tmp_path / "data.ms"
    ms.mkdir()
    (ms / "table.dat").write_text("raw")

    first, first_plan = _prepare_mutation(tmp_path, _mutation_recipe(tmp_path), ms)
    assert [record.state for record in _execute_all(first, first_plan)] == ["succeeded", "succeeded", "succeeded"]
    assert (ms / "table.dat").read_text() == "vis|flag[default]|cal"

    changed, changed_plan = _prepare_mutation(tmp_path, _mutation_recipe(tmp_path, flag="aggressive"), ms)
    assert [record.state for record in _execute_all(changed, changed_plan)] == ["cached", "succeeded", "succeeded"]
    assert (ms / "table.dat").read_text() == "vis|flag[aggressive]|cal"


def test_worker_recipe_input_mutator_keeps_original_seed_restorable(tmp_path):
    ms = tmp_path / "data.ms"
    ms.mkdir()
    table = ms / "table.dat"
    table.write_text("raw")

    def run(**params):
        workflow, plan = _prepare_mutation(tmp_path, _mutation_recipe(tmp_path, **params), ms)
        return _execute_all(workflow, plan)

    original = run()
    assert [record.state for record in original] == ["succeeded", "succeeded", "succeeded"]
    assert table.read_text() == "vis|flag[default]|cal"

    changed_seed = run(seed="other")
    assert [record.state for record in changed_seed] == ["succeeded", "succeeded", "succeeded"]
    assert changed_seed[0].cache_key != original[0].cache_key
    assert table.read_text() == "other|flag[default]|cal"

    original_again = run()
    assert [record.state for record in original_again] == ["succeeded", "succeeded", "succeeded"]
    assert [record.cache_key for record in original_again] == [record.cache_key for record in original]
    assert table.read_text() == "vis|flag[default]|cal"

    # Split hits the cache. Flag must restore the original split snapshot
    # before appending its new result, even after a different split ran.
    changed_flag = run(flag="aggressive")
    assert [record.state for record in changed_flag] == ["cached", "succeeded", "succeeded"]
    assert changed_flag[0].cache_key == original[0].cache_key
    assert changed_flag[1].cache_key != original[1].cache_key
    assert table.read_text() == "vis|flag[aggressive]|cal"

    journal = get_journal(str(tmp_path / "cache"))
    chain = journal.get(chain_id(ms))
    assert chain is not None
    assert chain.tainted_through is None
    assert chain.marker is None
    assert original[0].cache_key is not None
    assert changed_flag[-1].cache_key is not None
    assert (journal.snapshot_dir(state_name(original[0].cache_key, "ms")) / table.name).read_text() == "vis"
    assert chain.head == state_name(changed_flag[-1].cache_key, "ms")


def test_interrupted_worker_mutation_recovers_before_retry(tmp_path):
    ms = tmp_path / "data.ms"
    ms.mkdir()
    (ms / "table.dat").write_text("raw")
    (tmp_path / "crash.once").write_text("armed")
    recipe = _mutation_recipe(tmp_path, crash_cal=True)
    first, first_plan = _prepare_mutation(tmp_path, recipe, ms)

    assert execute_step(first.submission_dir, first_plan.attempts[0].step_path, first_plan.attempts[0].attempt_id) == 0
    assert execute_step(first.submission_dir, first_plan.attempts[1].step_path, first_plan.attempts[1].attempt_id) == 0
    failed = first_plan.attempts[2]
    assert execute_step(first.submission_dir, failed.step_path, failed.attempt_id) == 9
    assert (ms / "table.dat").read_text() == "vis|flag[default]|PARTIAL"
    marker = get_journal(str(tmp_path / "cache")).get(chain_id(ms)).marker
    assert marker is not None and marker.success_record is not None

    retry, retry_plan = _prepare_mutation(tmp_path, recipe, ms)
    assert [record.state for record in _execute_all(retry, retry_plan)] == ["cached", "cached", "succeeded"]
    assert (ms / "table.dat").read_text() == "vis|flag[default]|cal"


@pytest.mark.parametrize("stage", ["S1", "S2", "W_RESULT", "W_CACHE", "S3", "S4", "S5"])
def test_worker_snapshot_commit_boundaries_never_create_a_corrupt_hit(tmp_path, stage):
    ms = tmp_path / "data.ms"
    ms.mkdir()
    (ms / "table.dat").write_text("raw")
    recipe = _mutation_recipe(tmp_path)
    first, first_plan = _prepare_mutation(tmp_path, recipe, ms)
    for attempt in first_plan.attempts[:2]:
        assert execute_step(first.submission_dir, attempt.step_path, attempt.attempt_id) == 0

    faults.hooks[stage] = lambda: (_ for _ in ()).throw(RuntimeError(f"crash after {stage}"))
    cal = first_plan.attempts[2]
    expected = 1 if stage in {"S1", "S2"} else 0
    assert execute_step(first.submission_dir, cal.step_path, cal.attempt_id) == expected
    faults.hooks.clear()

    retry, retry_plan = _prepare_mutation(tmp_path, recipe, ms)
    records = _execute_all(retry, retry_plan)
    assert records[-1].state in {"succeeded", "cached"}
    assert (ms / "table.dat").read_text() == "vis|flag[default]|cal"


def test_committed_uncached_worker_mutation_is_not_rolled_back(tmp_path):
    ms = tmp_path / "data.ms"
    ms.mkdir()
    (ms / "table.dat").write_text("raw")
    recipe = _mutation_recipe(tmp_path, flag_cache=False)
    workflow, plan = _prepare_mutation(tmp_path, recipe, ms)
    assert execute_step(workflow.submission_dir, plan.attempts[0].step_path, plan.attempts[0].attempt_id) == 0

    faults.hooks["S3"] = lambda: (_ for _ in ()).throw(RuntimeError("crash after attempt commit"))
    flag = plan.attempts[1]
    assert execute_step(workflow.submission_dir, flag.step_path, flag.attempt_id) == 0
    faults.hooks.clear()
    assert (ms / "table.dat").read_text() == "vis|flag[default]"

    notes = reconcile(str(tmp_path / "cache"), get_cache_manifest(str(tmp_path / "cache")), paths={ms})
    assert any("completed and recorded" in note for note in notes)
    assert get_journal(str(tmp_path / "cache")).get(chain_id(ms)).marker is None

    cal = plan.attempts[2]
    assert execute_step(workflow.submission_dir, cal.step_path, cal.attempt_id) == 0
    assert (ms / "table.dat").read_text() == "vis|flag[default]|cal"


def test_missing_worker_result_is_unknown_not_success(tmp_path, monkeypatch):
    workflow, bundle, plan = _prepared(tmp_path)
    attempt = plan.attempts[0]
    (workflow.submission_dir / "jobs").mkdir()
    write_new(
        workflow.submission_dir / "jobs" / "0000.json",
        SubmittedJob(workflow_id=plan.workflow_id, bundle_digest=bundle.digest, step_path=attempt.step_path, attempt_id=attempt.attempt_id, job_id="42"),
    )
    monkeypatch.setattr("shinobi.offload.slurm.status_slurm", lambda jobs: {"write": "COMPLETED"})
    finalized = finalize_submission(workflow.submission_dir)
    assert not finalized.complete
    assert finalized.steps[0].state == "unknown"
    assert finalized.steps[0].record is None
    assert not (workflow.submission_dir / "attempts" / str(attempt.attempt_id) / "unknown.json").exists()


@pytest.mark.parametrize("package", ["shinobi", "dosho"])
def test_staged_worker_source_is_checked_before_execution(tmp_path, package):
    workflow, bundle, plan = _prepared(tmp_path)
    source = workflow.submission_dir / "worker-src" / package / "__init__.py"
    source.write_text(source.read_text() + "\n# changed\n")
    attempt = plan.attempts[0]
    assert execute_step(workflow.submission_dir, attempt.step_path, attempt.attempt_id) == 1
    record = AttemptRecord.read(
        workflow.submission_dir / "attempts" / str(attempt.attempt_id) / "final.json",
        workflow_id=plan.workflow_id,
        attempt_id=attempt.attempt_id,
        step_path=attempt.step_path,
        bundle_digest=bundle.digest,
    )
    assert record.state == "failed"
    assert "no longer matches" in record.error


def test_selected_worker_python_supplies_its_own_compatibility_identity():
    version, platform_tag = _worker_python_identity(Path(sys.executable))

    assert version == platform.python_version()
    assert platform_tag


def test_submission_records_each_job_and_detached_finalizer(tmp_path, monkeypatch):
    workflow, _bundle, plan = _prepared(tmp_path)
    competing, _bundle, _plan = _prepared(tmp_path)
    calls = []
    ids = iter(("101\n", "102\n", "199\n"))

    def run(argv, **kwargs):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, stdout=next(ids), stderr="")

    monkeypatch.setattr("shinobi.offload.slurm.subprocess.run", run)
    handle = submit_worker_slurm(workflow)
    assert inspect_workspace(tmp_path).workflow_id == str(plan.workflow_id)
    assert handle.jobs == {"write": "101", "copy": "102"}
    assert handle.finalizer_job == "199"
    assert "--dependency=afterok:101" in calls[1]
    assert "--dependency=afterany:101:102" in calls[2]
    records = sorted((workflow.submission_dir / "jobs").glob("*.json"))
    assert len(records) == len(plan.attempts)
    finalizer = SubmittedFinalizer.model_validate_json((workflow.submission_dir / "finalizer-job.json").read_text())
    assert finalizer.workflow_id == plan.workflow_id
    assert finalizer.bundle_digest == plan.bundle_digest
    assert finalizer.job_id == "199"
    handle_record = WorkerHandleRecord.model_validate_json((workflow.submission_dir / "handle.json").read_text())
    assert handle_record.jobs == handle.jobs
    assert handle_record.finalizer == "199"

    with pytest.raises(OffloadCompileError, match="already begun scheduler submission"):
        submit_worker_slurm(workflow)
    assert len(calls) == 3

    with pytest.raises(WorkspaceOwnershipError, match=f"workflow {plan.workflow_id}"):
        submit_worker_slurm(competing)


def test_partial_submission_keeps_recoverable_handle(tmp_path, monkeypatch):
    workflow, _bundle, plan = _prepared(tmp_path)
    calls = 0
    real_run = subprocess.run

    def run(argv, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return subprocess.CompletedProcess(argv, 0, stdout="101\n", stderr="")
        if calls == 2:
            return subprocess.CompletedProcess(argv, 1, stdout="", stderr="queue rejected")
        return subprocess.CompletedProcess(argv, 0, stdout="199\n", stderr="")

    monkeypatch.setattr("shinobi.offload.slurm.subprocess.run", run)
    with pytest.raises(WorkerSubmissionError, match="queue rejected") as caught:
        submit_worker_slurm(workflow)
    assert caught.value.handle.jobs == {"write": "101"}
    assert caught.value.handle.finalizer_job == "199"
    persisted = WorkerHandleRecord.model_validate_json((workflow.submission_dir / "handle.json").read_text())
    assert persisted.jobs == {"write": "101"}
    assert persisted.finalizer == "199"
    assert inspect_workspace(Path(plan.ownership_workspace)).workflow_id == str(plan.workflow_id)

    monkeypatch.setattr("shinobi.offload.slurm.subprocess.run", real_run)
    monkeypatch.setenv("SLURM_JOB_ID", "199")
    monkeypatch.setattr("shinobi.offload.slurm.status_slurm", lambda jobs: dict.fromkeys(jobs, "COMPLETED"))
    observed = finalize_submission(workflow.submission_dir)
    assert not observed.complete
    assert not (workflow.submission_dir / "finalization.json").exists()
    assert inspect_workspace(Path(plan.ownership_workspace)).workflow_id == str(plan.workflow_id)


def test_worker_compile_accepts_checked_per_step_scheduler_placement(tmp_path):
    bundle = freeze_recipe(_recipe(), {}, config=AppConfig(), workspace=tmp_path)
    workflow = prepare_worker_slurm(
        bundle, submission_root=tmp_path / "runs", worker_python=Path(sys.executable), step_sbatch_opts={"write": {"nodelist": "k1"}, "copy": {"nodelist": "n1"}}
    )
    assert "#SBATCH --nodelist=k1" in workflow.jobs[0].script
    assert "#SBATCH --nodelist=n1" in workflow.jobs[1].script


def test_worker_and_legacy_compilers_preserve_wired_mutation_order(tmp_path):
    class MSIn(BaseModel):
        ms: Path

    class MSOut(BaseModel):
        ms: Path | None = None

    class Empty(BaseModel):
        pass

    produce = Cab(name="produce", command="true", inputs_model=MSIn, outputs_model=MSOut)
    mutate = Cab(name="mutate", command="true", inputs_model=MSIn, outputs_model=MSOut, input_mutability={"ms": Mutability.MUTABLE})
    read = Cab(name="read", command="true", inputs_model=MSIn, outputs_model=Empty)
    recipe = Recipe(
        name="mutation-worker",
        inputs_model=MSIn,
        outputs_model=Empty,
        steps=[
            StepRef(name="produce", step=produce, wiring={"ms": InputRef(field="ms")}),
            StepRef(name="mutate", step=mutate, wiring={"ms": OutputRef(step="produce", field="ms")}),
            StepRef(name="read", step=read, wiring={"ms": OutputRef(step="produce", field="ms")}),
        ],
    )
    legacy = compile_slurm(recipe, {"ms": "input.ms"}, workdir=str(tmp_path), container_runtime=None)
    worker = prepare_worker_slurm(
        freeze_recipe(recipe, {"ms": "input.ms"}, config=AppConfig(), workspace=tmp_path),
        submission_root=tmp_path / "runs",
        worker_python=Path(sys.executable),
    )
    assert (
        {job.name: job.depends_on for job in worker.jobs}
        == {job.name: job.depends_on for job in legacy.jobs}
        == {"produce": [], "mutate": ["produce"], "read": ["produce", "mutate"]}
    )


def test_frozen_venv_pystep_runs_out_of_process(make_venv, tmp_path):
    from shinobi import pystep
    from tests import _venv_pystep_funcs as funcs

    package = make_venv(package=("venvonlypkg", "1.0.0", "MAGIC = 4242\n"))

    class NumberIn(BaseModel):
        n: int

    ref = pystep(venv=str(package), backend="venv")(funcs.use_venv_only_pkg)
    recipe = Recipe(
        name="venv-worker",
        inputs_model=NumberIn,
        outputs_model=funcs.MagicOut,
        steps=[ref.model_copy(update={"wiring": {"n": InputRef(field="n")}})],
        output_wiring={"value": OutputRef(step=ref.name, field="value")},
    )
    bundle = freeze_recipe(recipe, {"n": 8}, config=AppConfig(), workspace=tmp_path, code_roots=(Path.cwd(),))
    workflow = prepare_worker_slurm(bundle, submission_root=tmp_path / "runs", worker_python=Path(sys.executable))
    plan = ExecutionPlan.model_validate_json((workflow.submission_dir / "execution.json").read_text())
    attempt = plan.attempts[0]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(workflow.submission_dir / "worker-src")
    proc = subprocess.run(
        [sys.executable, "-m", "shinobi.offload.worker", "run", "--submission", str(workflow.submission_dir), "--step", attempt.step_path, "--attempt-id", str(attempt.attempt_id)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    staged = RecipeBundle.read(workflow.submission_dir / "bundle.json")
    record = AttemptRecord.read(
        workflow.submission_dir / "attempts" / str(attempt.attempt_id) / "final.json",
        workflow_id=plan.workflow_id,
        attempt_id=attempt.attempt_id,
        step_path=attempt.step_path,
        bundle_digest=staged.digest,
    )
    assert record.result(staged.steps[0].scope.restore()).outputs.value == 4250
    assert record.observation.venv == str(package)
    assert record.observation.venv_digest is not None


def test_unchanged_venv_pystep_hits_cache_and_stays_unpinned(make_venv, tmp_path, monkeypatch):
    from shinobi import pystep
    from tests import _venv_pystep_funcs as funcs

    venv = make_venv(package=("venvonlypkg", "1.0.0", "MAGIC = 4242\n"))

    class NumberIn(BaseModel):
        n: int

    ref = pystep(venv=str(venv), backend="venv")(funcs.use_venv_only_pkg)
    recipe = Recipe(
        name="cached-venv-worker",
        inputs_model=NumberIn,
        outputs_model=funcs.MagicOut,
        steps=[ref.model_copy(update={"wiring": {"n": InputRef(field="n")}})],
        output_wiring={"value": OutputRef(step=ref.name, field="value")},
    )
    config = AppConfig.model_validate({"cache": {"enabled": True, "dir": str(tmp_path / "cache")}})

    def prepare():
        return prepare_worker_slurm(
            freeze_recipe(recipe, {"n": 8}, config=config, workspace=tmp_path, code_roots=(Path.cwd(),)),
            submission_root=tmp_path / "runs",
            worker_python=Path(sys.executable),
        )

    first = prepare()
    first_plan = ExecutionPlan.model_validate_json((first.submission_dir / "execution.json").read_text())
    assert _execute_all(first, first_plan)[0].state == "succeeded"

    second = prepare()
    second_bundle = RecipeBundle.read(second.submission_dir / "bundle.json")
    second_plan = ExecutionPlan.model_validate_json((second.submission_dir / "execution.json").read_text())
    cached = _execute_all(second, second_plan)[0]
    assert cached.state == "cached"
    assert cached.code_digest == second_bundle.steps[0].code.digest
    assert cached.observation.venv == str(venv)
    assert cached.observation.venv_digest == second_bundle.steps[0].tool_venv_digest

    (second.submission_dir / "jobs").mkdir()
    attempt = second_plan.attempts[0]
    write_new(
        second.submission_dir / "jobs" / "0000.json",
        SubmittedJob(
            workflow_id=second_plan.workflow_id,
            bundle_digest=second_bundle.digest,
            step_path=attempt.step_path,
            attempt_id=attempt.attempt_id,
            job_id="88",
        ),
    )
    monkeypatch.setattr("shinobi.offload.slurm.status_slurm", lambda jobs: {attempt.step_path: "COMPLETED"})
    assert finalize_submission(second.submission_dir).complete
    manifest = RunManifest.model_validate_json((second.submission_dir / "manifest.json").read_text())
    assert manifest.pinned is False


def test_venv_worker_hits_entry_recorded_without_venv_digest(make_venv, tmp_path):
    from shinobi import pystep
    from tests import _venv_pystep_funcs as funcs

    venv = make_venv(package=("venvonlypkg", "1.0.0", "MAGIC = 4242\n"))

    class NumberIn(BaseModel):
        n: int

    ref = pystep(venv=str(venv), backend="venv")(funcs.use_venv_only_pkg)
    recipe = Recipe(
        name="unpinned-venv-entry",
        inputs_model=NumberIn,
        outputs_model=funcs.MagicOut,
        steps=[ref.model_copy(update={"wiring": {"n": InputRef(field="n")}})],
        output_wiring={"value": OutputRef(step=ref.name, field="value")},
    )
    config = AppConfig.model_validate({"cache": {"enabled": True, "dir": str(tmp_path / "cache")}})

    def prepare():
        return prepare_worker_slurm(
            freeze_recipe(recipe, {"n": 8}, config=config, workspace=tmp_path, code_roots=(Path.cwd(),)),
            submission_root=tmp_path / "runs",
            worker_python=Path(sys.executable),
        )

    first = prepare()
    first_plan = ExecutionPlan.model_validate_json((first.submission_dir / "execution.json").read_text())
    assert _execute_all(first, first_plan)[0].state == "succeeded"

    # An unpinned run keys on the resolved fingerprint but stores no digest.
    def forget_digest(data):
        for entry in data.values():
            entry["venv_digest"] = None

    get_cache_manifest(str(tmp_path / "cache")).update(forget_digest)

    second = prepare()
    second_bundle = RecipeBundle.read(second.submission_dir / "bundle.json")
    second_plan = ExecutionPlan.model_validate_json((second.submission_dir / "execution.json").read_text())
    cached = _execute_all(second, second_plan)[0]
    assert cached.state == "cached"
    assert cached.observation.venv_digest == second_bundle.steps[0].tool_venv_digest


def test_changed_bundled_pystep_and_helper_invalidate_only_their_branch(make_venv, tmp_path):
    from shinobi import pystep

    class EmptyInputs(BaseModel):
        pass

    venv = make_venv()
    (tmp_path / "helper_a.py").write_text("def value():\n    return 1\n")
    source_a = tmp_path / "branch_a.py"
    source_b = tmp_path / "branch_b.py"
    source_a.write_text("def run():\n    import helper_a\n    helper_a.value()\n")
    source_b.write_text("def run():\n    return None\n")

    def load(module_name: str, path: Path):
        spec = importlib.util.spec_from_file_location(module_name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.run

    def make_recipe() -> Recipe:
        a = pystep(name="a", venv=str(venv), backend="venv")(load("branch_a", source_a))
        b = pystep(name="b", venv=str(venv), backend="venv")(load("branch_b", source_b))
        return Recipe(name="code-branches", inputs_model=EmptyInputs, outputs_model=EmptyInputs, steps=[a, b])

    config = AppConfig.model_validate({"cache": {"enabled": True, "dir": str(tmp_path / "cache")}})

    def prepare():
        return prepare_worker_slurm(
            freeze_recipe(make_recipe(), {}, config=config, workspace=tmp_path, code_roots=(tmp_path,)),
            submission_root=tmp_path / "runs",
            worker_python=Path(sys.executable),
        )

    first = prepare()
    first_plan = ExecutionPlan.model_validate_json((first.submission_dir / "execution.json").read_text())
    assert [record.state for record in _execute_all(first, first_plan)] == ["succeeded", "succeeded"]

    source_a.write_text("def run():\n    import helper_a\n    helper_a.value() + 1\n")
    (tmp_path / "helper_a.py").write_text("def value():\n    return 2\n")
    second = prepare()
    second_plan = ExecutionPlan.model_validate_json((second.submission_dir / "execution.json").read_text())
    assert [record.state for record in _execute_all(second, second_plan)] == ["succeeded", "cached"]


def test_frozen_venv_pystep_restores_module_decorator(make_venv, tmp_path):
    from tests import _venv_pystep_funcs as funcs

    class NumberIn(BaseModel):
        n: int

    venv = make_venv()
    original = funcs.decorated_plus_one
    ref = original.model_copy(update={"step": original.step.model_copy(update={"backend": "venv", "venv": str(venv)}), "wiring": {"n": InputRef(field="n")}})
    recipe = Recipe(
        name="decorated-venv",
        inputs_model=NumberIn,
        outputs_model=funcs.MagicOut,
        steps=[ref],
        output_wiring={"value": OutputRef(step=ref.name, field="value")},
    )
    workflow = prepare_worker_slurm(
        freeze_recipe(recipe, {"n": 8}, config=AppConfig(), workspace=tmp_path, code_roots=(Path.cwd(),)),
        submission_root=tmp_path / "runs",
        worker_python=Path(sys.executable),
    )
    plan = ExecutionPlan.model_validate_json((workflow.submission_dir / "execution.json").read_text())
    [record] = _execute_all(workflow, plan)
    bundle = RecipeBundle.read(workflow.submission_dir / "bundle.json")
    assert record.state == "succeeded"
    assert record.result(bundle.steps[0].scope.restore()).outputs.value == 9
    assert original.step.backend is None  # importing did not replace the frozen deployment scope


def test_frozen_venv_pystep_imports_bundled_helper(make_venv, tmp_path):
    from shinobi import pystep
    from tests import _venv_pystep_funcs as funcs

    venv = make_venv()

    class NumberIn(BaseModel):
        n: int

    ref = pystep(venv=str(venv), backend="venv")(funcs.use_bundled_helper)
    recipe = Recipe(
        name="venv-helper",
        inputs_model=NumberIn,
        outputs_model=funcs.MagicOut,
        steps=[ref.model_copy(update={"wiring": {"n": InputRef(field="n")}})],
        output_wiring={"value": OutputRef(step=ref.name, field="value")},
    )
    workflow = prepare_worker_slurm(
        freeze_recipe(recipe, {"n": 8}, config=AppConfig(), workspace=tmp_path, code_roots=(Path.cwd(),)),
        submission_root=tmp_path / "runs",
        worker_python=Path(sys.executable),
    )
    plan = ExecutionPlan.model_validate_json((workflow.submission_dir / "execution.json").read_text())
    attempt = plan.attempts[0]
    assert execute_step(workflow.submission_dir, attempt.step_path, attempt.attempt_id) == 0
    bundle = RecipeBundle.read(workflow.submission_dir / "bundle.json")
    record = AttemptRecord.read(
        _final_record(workflow, attempt), workflow_id=plan.workflow_id, attempt_id=attempt.attempt_id, step_path=attempt.step_path, bundle_digest=bundle.digest
    )
    assert record.result(bundle.steps[0].scope.restore()).outputs.value == 9


def test_frozen_pystep_refuses_an_added_staged_module(make_venv, tmp_path):
    from shinobi import pystep
    from tests import _venv_pystep_funcs as funcs

    venv = make_venv()

    class NumberIn(BaseModel):
        n: int

    ref = pystep(venv=str(venv), backend="venv")(funcs.use_bundled_helper)
    recipe = Recipe(
        name="venv-helper-tamper",
        inputs_model=NumberIn,
        outputs_model=funcs.MagicOut,
        steps=[ref.model_copy(update={"wiring": {"n": InputRef(field="n")}})],
        output_wiring={"value": OutputRef(step=ref.name, field="value")},
    )
    workflow = prepare_worker_slurm(
        freeze_recipe(recipe, {"n": 8}, config=AppConfig(), workspace=tmp_path, code_roots=(Path.cwd(),)),
        submission_root=tmp_path / "runs",
        worker_python=Path(sys.executable),
    )
    plan = ExecutionPlan.model_validate_json((workflow.submission_dir / "execution.json").read_text())
    (workflow.submission_dir / "code" / "0" / "injected.py").write_text("raise RuntimeError('injected')\n")

    attempt = plan.attempts[0]
    assert execute_step(workflow.submission_dir, attempt.step_path, attempt.attempt_id) == 1
    bundle = RecipeBundle.read(workflow.submission_dir / "bundle.json")
    record = AttemptRecord.read(
        _final_record(workflow, attempt),
        workflow_id=plan.workflow_id,
        attempt_id=attempt.attempt_id,
        step_path=attempt.step_path,
        bundle_digest=bundle.digest,
    )
    assert "outside the frozen bundle" in record.error


def test_frozen_image_pystep_imports_helper_and_records_exact_pins(tmp_path, monkeypatch):
    from shinobi import pystep
    from tests import _venv_pystep_funcs as funcs

    digest = "sha256:" + "a" * 64

    class NumberIn(BaseModel):
        n: int

    ref = pystep(image=f"repo/tool@{digest}", backend="apptainer")(funcs.use_bundled_helper)
    recipe = Recipe(
        name="image-helper",
        inputs_model=NumberIn,
        outputs_model=funcs.MagicOut,
        steps=[ref.model_copy(update={"wiring": {"n": InputRef(field="n")}})],
        output_wiring={"value": OutputRef(step=ref.name, field="value")},
    )

    launches = []

    def fake_container_argv(runtime, scope, argv, inputs, workdir, **kwargs):
        launches.append(scope.image)
        assert runtime == "apptainer"
        assert scope.image.endswith(digest)
        assert any(part.endswith("/code/0") for part in kwargs["extra_dirs"])
        return [sys.executable, argv[-1]], digest

    monkeypatch.setattr("shinobi.backends.container.build_container_argv", fake_container_argv)
    monkeypatch.setattr("shinobi.backends.container.container_stopper", lambda *args: None)
    config = AppConfig.model_validate({"cache": {"enabled": True, "dir": str(tmp_path / "cache")}})
    workflow = prepare_worker_slurm(
        freeze_recipe(recipe, {"n": 8}, config=config, workspace=tmp_path, code_roots=(Path.cwd(),)),
        submission_root=tmp_path / "runs",
        worker_python=Path(sys.executable),
    )
    plan = ExecutionPlan.model_validate_json((workflow.submission_dir / "execution.json").read_text())
    attempt = plan.attempts[0]
    assert execute_step(workflow.submission_dir, attempt.step_path, attempt.attempt_id) == 0
    bundle = RecipeBundle.read(workflow.submission_dir / "bundle.json")
    record = AttemptRecord.read(
        _final_record(workflow, attempt), workflow_id=plan.workflow_id, attempt_id=attempt.attempt_id, step_path=attempt.step_path, bundle_digest=bundle.digest
    )
    assert bundle.steps[0].image_digest == digest
    assert record.code_digest == bundle.steps[0].code.digest
    assert record.observation.image_digest == digest
    (workflow.submission_dir / "jobs").mkdir()
    write_new(
        workflow.submission_dir / "jobs" / "0000.json",
        SubmittedJob(workflow_id=plan.workflow_id, bundle_digest=bundle.digest, step_path=attempt.step_path, attempt_id=attempt.attempt_id, job_id="88"),
    )
    monkeypatch.setattr("shinobi.offload.slurm.status_slurm", lambda jobs: {attempt.step_path: "COMPLETED"})
    assert finalize_submission(workflow.submission_dir).complete
    manifest = RunManifest.model_validate_json((workflow.submission_dir / "manifest.json").read_text())
    assert manifest.root.steps[0].image_digest == digest
    assert manifest.root.steps[0].code_digest == bundle.steps[0].code.digest

    second = prepare_worker_slurm(
        freeze_recipe(recipe, {"n": 8}, config=config, workspace=tmp_path, code_roots=(Path.cwd(),)),
        submission_root=tmp_path / "runs",
        worker_python=Path(sys.executable),
    )
    second_plan = ExecutionPlan.model_validate_json((second.submission_dir / "execution.json").read_text())
    cached = _execute_all(second, second_plan)[0]
    assert cached.state == "cached"
    assert cached.observation.image_digest == digest
    assert len(launches) == 1
    assert launches[0].endswith(digest)


@pytest.mark.parametrize("backend", ["venv", "apptainer"])
def test_worker_pystep_mutation_recovers_before_retry(backend, make_venv, tmp_path, monkeypatch):
    from shinobi import pystep
    from tests import _venv_pystep_funcs as funcs

    options = {"backend": backend}
    if backend == "venv":
        options["venv"] = str(make_venv())
    else:
        digest = "sha256:" + "c" * 64
        options["image"] = f"repo/tool@{digest}"

        def fake_container_argv(runtime, scope, argv, inputs, workdir, **kwargs):
            runner = "import os,runpy,sys;os.chdir(sys.argv[1]);runpy.run_path(sys.argv[2],run_name='__main__')"
            return [sys.executable, "-c", runner, workdir, argv[-1]], digest

        monkeypatch.setattr("shinobi.backends.container.build_container_argv", fake_container_argv)
        monkeypatch.setattr("shinobi.backends.container.container_stopper", lambda *args: None)

    ref = pystep(name="mutate", **options)(funcs.recoverable_mutation)
    recipe = _mixed_pystep_recipe(tmp_path, ref)
    ms = tmp_path / "pystep.ms"
    ms.mkdir()
    (ms / "table.dat").write_text("raw")
    (tmp_path / "crash.once").write_text("armed")

    first, first_plan = _prepare_mixed_pystep(tmp_path, recipe, ms)
    assert execute_step(first.submission_dir, first_plan.attempts[0].step_path, first_plan.attempts[0].attempt_id) == 0
    failed = first_plan.attempts[1]
    assert execute_step(first.submission_dir, failed.step_path, failed.attempt_id) == 1
    assert (ms / "table.dat").read_text() == "vis|PARTIAL"

    retry, retry_plan = _prepare_mixed_pystep(tmp_path, recipe, ms)
    assert [record.state for record in _execute_all(retry, retry_plan)] == ["cached", "succeeded"]
    assert (ms / "table.dat").read_text() == "vis|pystep"


@pytest.mark.parametrize("backend", ["venv", "apptainer"])
def test_changed_worker_pystep_code_restores_predecessor_state(backend, make_venv, tmp_path, monkeypatch):
    from shinobi import pystep
    from tests import _venv_pystep_funcs as funcs

    options = {"backend": backend}
    if backend == "venv":
        options["venv"] = str(make_venv())
    else:
        digest = "sha256:" + "d" * 64
        options["image"] = f"repo/tool@{digest}"

        def fake_container_argv(runtime, scope, argv, inputs, workdir, **kwargs):
            runner = "import os,runpy,sys;os.chdir(sys.argv[1]);runpy.run_path(sys.argv[2],run_name='__main__')"
            return [sys.executable, "-c", runner, workdir, argv[-1]], digest

        monkeypatch.setattr("shinobi.backends.container.build_container_argv", fake_container_argv)
        monkeypatch.setattr("shinobi.backends.container.container_stopper", lambda *args: None)

    ms = tmp_path / "changed-pystep.ms"
    ms.mkdir()
    (ms / "table.dat").write_text("raw")
    first_ref = pystep(name="mutate", **options)(funcs.mutation_v1)
    first, first_plan = _prepare_mixed_pystep(tmp_path, _mixed_pystep_recipe(tmp_path, first_ref), ms)
    assert [record.state for record in _execute_all(first, first_plan)] == ["succeeded", "succeeded"]
    assert (ms / "table.dat").read_text() == "vis|v1"

    changed_ref = pystep(name="mutate", **options)(funcs.mutation_v2)
    changed, changed_plan = _prepare_mixed_pystep(tmp_path, _mixed_pystep_recipe(tmp_path, changed_ref), ms)
    assert [record.state for record in _execute_all(changed, changed_plan)] == ["cached", "succeeded"]
    assert (ms / "table.dat").read_text() == "vis|v2"


@pytest.mark.parametrize("limit_threads", [True, False])
def test_worker_container_uses_the_frozen_execution_settings(limit_threads, tmp_path, monkeypatch, no_thread_env):
    """A worker-run container takes `limit_threads` (and `enforce_resources`)
    from the configuration frozen at submission, not the compute node's
    default config file -- checked on the argv the real
    `build_container_argv` builds for the worker's container.
    """
    from shinobi import pystep
    from shinobi.backends import container
    from shinobi.config import ExecutionConfig
    from shinobi.resources import Resources
    from tests import _venv_pystep_funcs as funcs

    digest = "sha256:" + "e" * 64
    real_container_argv = container.build_container_argv
    built = []

    def recording_container_argv(runtime, scope, argv, inputs, workdir, **kwargs):
        built.append(real_container_argv(runtime, scope, argv, inputs, workdir, **kwargs)[0])
        runner = "import os,runpy,sys;os.chdir(sys.argv[1]);runpy.run_path(sys.argv[2],run_name='__main__')"
        return [sys.executable, "-c", runner, workdir, argv[-1]], digest

    monkeypatch.setattr("shinobi.backends.container.build_container_argv", recording_container_argv)
    monkeypatch.setattr("shinobi.backends.container.container_stopper", lambda *args: None)
    # The default config says the opposite of the frozen one, so passing
    # proves which of the two the worker read.
    monkeypatch.setenv("SHINOBI_EXECUTION__LIMIT_THREADS", str(not limit_threads).lower())
    ms = tmp_path / "frozen-config.ms"
    ms.mkdir()
    (ms / "table.dat").write_text("raw")
    ref = pystep(name="mutate", backend="apptainer", image=f"repo/tool@{digest}")(funcs.mutation_v1)
    ref = ref.model_copy(update={"step": ref.step.with_resources(Resources(cpus=2))})
    config = AppConfig(execution=ExecutionConfig(limit_threads=limit_threads, enforce_resources="never"))
    bundle = freeze_recipe(_mixed_pystep_recipe(tmp_path, ref), {"ms": ms}, config=config, workspace=tmp_path, code_roots=(Path.cwd(),))
    workflow = prepare_worker_slurm(bundle, submission_root=tmp_path / "runs", worker_python=Path(sys.executable))
    plan = ExecutionPlan.model_validate_json((workflow.submission_dir / "execution.json").read_text())
    assert [record.state for record in _execute_all(workflow, plan)] == ["succeeded", "succeeded"]

    [argv] = built
    assert argv[:2] == ["apptainer", "exec"]
    assert "--cpus" not in argv  # enforce_resources=never, also from the frozen config
    thread_env = {argv[i + 1] for i, token in enumerate(argv) if token == "--env" and "_NUM_THREADS=" in argv[i + 1]}
    expected = {"OMP_NUM_THREADS=2", "OPENBLAS_NUM_THREADS=2", "MKL_NUM_THREADS=2"} if limit_threads else set()
    assert thread_env == expected


def test_failed_worker_keeps_shared_sandbox_and_publishes_no_success(tmp_path):
    bad = _cab("bad", WriteIn)
    recipe = Recipe(
        name="bad-worker",
        inputs_model=RootIn,
        outputs_model=PathOut,
        steps=[
            StepRef(
                name="bad",
                step=bad,
                params={"script": "from pathlib import Path;import sys;Path(sys.argv[1]).write_text('partial');raise SystemExit(7)"},
                wiring={"out": InputRef(field="first")},
            )
        ],
        output_wiring={"out": OutputRef(step="bad", field="out")},
    )
    workflow = prepare_worker_slurm(freeze_recipe(recipe, {}, config=AppConfig(), workspace=tmp_path), submission_root=tmp_path / "runs", worker_python=Path(sys.executable))
    plan = ExecutionPlan.model_validate_json((workflow.submission_dir / "execution.json").read_text())
    attempt = plan.attempts[0]
    assert execute_step(workflow.submission_dir, attempt.step_path, attempt.attempt_id) == 7
    bundle = RecipeBundle.read(workflow.submission_dir / "bundle.json")
    record = AttemptRecord.read(
        workflow.submission_dir / "attempts" / str(attempt.attempt_id) / "final.json",
        workflow_id=plan.workflow_id,
        attempt_id=attempt.attempt_id,
        step_path=attempt.step_path,
        bundle_digest=bundle.digest,
    )
    assert record.state == "failed"
    assert not record.committed
    assert record.sandbox is not None and Path(record.sandbox).is_dir()
    assert not (tmp_path / "first.txt").exists()


def test_worker_preserves_declared_loop_short_circuit(tmp_path):
    class WorkLoopIn(BaseModel):
        ms: Path

    class WorkLoopOut(BaseModel):
        ms: Path | None = None

    class AssessLoopIn(BaseModel):
        script: str
        ms: Path
        flag: Path

    class AssessLoopOut(BaseModel):
        flag: Path | None = None

    class BodyIn(BaseModel):
        ms: Path
        flag: Path

    class BodyOut(BaseModel):
        ms: Path | None = None
        converged: Path | None = None

    work = Cab(name="work", command="/bin/true", inputs_model=WorkLoopIn, outputs_model=WorkLoopOut)
    assess = Cab(
        name="assess",
        command=f"{sys.executable} -c",
        inputs_model=AssessLoopIn,
        outputs_model=AssessLoopOut,
        field_meta={"script": ParamMeta(positional_head=True), "flag": ParamMeta(positional=True)},
    )
    body = Recipe(name="body", inputs_model=BodyIn, outputs_model=BodyOut)
    body.add_step("work", work, ms=InputRef(field="ms"))
    body.add_step(
        "assess", assess, script="from pathlib import Path;import sys;Path(sys.argv[-1]).write_text('done')", ms=OutputRef(step="work", field="ms"), flag=InputRef(field="flag")
    )
    body.set_output("ms", OutputRef(step="work", field="ms"))
    body.set_output("converged", OutputRef(step="assess", field="flag"))
    outer = Recipe(name="loop-worker", inputs_model=WorkLoopIn, outputs_model=WorkLoopOut)
    outer.add_loop("cycle", body, max_iter=3, until="converged", carry={"ms": "ms"}, ms=InputRef(field="ms"), flag=tmp_path / "converged.flag")
    outer.cache = True
    outer.cache_dir = str(tmp_path / "cache")
    (tmp_path / "input.ms").write_text("input")
    workflow = prepare_worker_slurm(
        freeze_recipe(outer, {"ms": "input.ms"}, config=AppConfig(), workspace=tmp_path), submission_root=tmp_path / "runs", worker_python=Path(sys.executable)
    )
    plan = ExecutionPlan.model_validate_json((workflow.submission_dir / "execution.json").read_text())
    states = []
    bundle = RecipeBundle.read(workflow.submission_dir / "bundle.json")
    for index, attempt in enumerate(plan.attempts):
        if index == 2:
            # The converged sentinel makes this mutating work step skip. A
            # stale marker from an interrupted earlier invocation must still
            # be reconciled before pass-through publishes success.
            journal = get_journal(str(tmp_path / "cache"))
            target = tmp_path / "input.ms"
            stat = target.stat()

            def arm(chain):
                chain = chain or Chain(dev=stat.st_dev, ino=stat.st_ino, ctime_ns=stat.st_ctime_ns, path=str(target))
                chain.marker = Marker(
                    step_path=f"loop-worker.{attempt.step_path}",
                    field="ms",
                    cache_key="stale",
                    run_id="00000000-0000-0000-0000-000000000000",
                    started_at=0.0,
                    success_record=str(tmp_path / "missing-attempt.json"),
                )
                return chain

            journal.update_chain(chain_id(target), arm)
        assert execute_step(workflow.submission_dir, attempt.step_path, attempt.attempt_id) == 0
        record = AttemptRecord.read(
            workflow.submission_dir / "attempts" / str(attempt.attempt_id) / "final.json",
            workflow_id=plan.workflow_id,
            attempt_id=attempt.attempt_id,
            step_path=attempt.step_path,
            bundle_digest=bundle.digest,
        )
        states.append(record.state)
        if index == 2:
            recovered = get_journal(str(tmp_path / "cache")).get(chain_id(tmp_path / "input.ms"))
            assert recovered.marker is None
            assert recovered.status is HeadStatus.UNTRUSTED
    assert states == ["succeeded", "succeeded", "skipped", "skipped", "skipped", "skipped"]


def test_result_publication_failure_makes_worker_fail(tmp_path, monkeypatch):
    workflow, bundle, plan = _prepared(tmp_path)
    attempt = plan.attempts[0]
    original = AttemptRecord.write

    def fail_success(self, directory):
        if self.state == "succeeded":
            raise OSError("simulated result publication failure")
        return original(self, directory)

    monkeypatch.setattr(AttemptRecord, "write", fail_success)
    assert execute_step(workflow.submission_dir, attempt.step_path, attempt.attempt_id) == 1
    record = AttemptRecord.read(
        workflow.submission_dir / "attempts" / str(attempt.attempt_id) / "final.json",
        workflow_id=plan.workflow_id,
        attempt_id=attempt.attempt_id,
        step_path=attempt.step_path,
        bundle_digest=bundle.digest,
    )
    assert record.state == "failed"
    assert "publication failure" in record.error
    assert not record.committed


def test_harvest_failure_retains_sandbox_and_cannot_publish_success(tmp_path):
    class ScriptIn(BaseModel):
        script: str

    class NoOutput(BaseModel):
        pass

    collision = tmp_path / "collision"
    collision.mkdir()
    (collision / "caller-owned.txt").write_text("keep")
    cab = Cab(
        name="harvest", command=f"{sys.executable} -c", inputs_model=ScriptIn, outputs_model=NoOutput, field_meta={"script": ParamMeta(positional=True)}, harvest=["collision"]
    )
    recipe = Recipe(
        name="harvest-worker",
        inputs_model=NoOutput,
        outputs_model=NoOutput,
        steps=[StepRef(name="harvest", step=cab, params={"script": "from pathlib import Path;p=Path('collision');p.mkdir();(p/'new.txt').write_text('new')"})],
    )
    workflow = prepare_worker_slurm(freeze_recipe(recipe, {}, config=AppConfig(), workspace=tmp_path), submission_root=tmp_path / "runs", worker_python=Path(sys.executable))
    plan = ExecutionPlan.model_validate_json((workflow.submission_dir / "execution.json").read_text())
    attempt = plan.attempts[0]
    assert execute_step(workflow.submission_dir, attempt.step_path, attempt.attempt_id) == 1
    bundle = RecipeBundle.read(workflow.submission_dir / "bundle.json")
    record = AttemptRecord.read(
        workflow.submission_dir / "attempts" / str(attempt.attempt_id) / "final.json",
        workflow_id=plan.workflow_id,
        attempt_id=attempt.attempt_id,
        step_path=attempt.step_path,
        bundle_digest=bundle.digest,
    )
    assert record.state == "failed" and "Refusing to delete" in record.error
    assert record.sandbox is not None and (Path(record.sandbox) / "collision" / "new.txt").is_file()
    assert (collision / "caller-owned.txt").read_text() == "keep"


def test_early_finalization_is_superseded_and_completed_result_survives_accounting_purge(tmp_path, monkeypatch):
    workflow, bundle, plan = _prepared(tmp_path)
    (workflow.submission_dir / "jobs").mkdir()
    for index, attempt in enumerate(plan.attempts):
        write_new(
            workflow.submission_dir / "jobs" / f"{index:04d}.json",
            SubmittedJob(workflow_id=plan.workflow_id, bundle_digest=bundle.digest, step_path=attempt.step_path, attempt_id=attempt.attempt_id, job_id=str(200 + index)),
        )
    monkeypatch.setattr("shinobi.offload.slurm.status_slurm", lambda jobs: dict.fromkeys(jobs, "RUNNING"))
    early = finalize_submission(workflow.submission_dir)
    assert not early.complete
    assert [step.state for step in early.steps] == ["running", "running"]
    assert not (workflow.submission_dir / "finalization.json").exists()

    for attempt in plan.attempts:
        assert execute_step(workflow.submission_dir, attempt.step_path, attempt.attempt_id) == 0
    records_while_running = finalize_submission(workflow.submission_dir)
    assert not records_while_running.complete
    assert [step.state for step in records_while_running.steps] == ["succeeded", "succeeded"]
    assert not (workflow.submission_dir / "manifest.json").exists()
    assert not (workflow.submission_dir / "finalization.json").exists()
    monkeypatch.setattr("shinobi.offload.slurm.status_slurm", lambda jobs: dict.fromkeys(jobs, "COMPLETED"))
    complete = finalize_submission(workflow.submission_dir)
    assert complete.complete
    assert (workflow.submission_dir / "finalization.json").is_file()

    def accounting_was_purged(_jobs):
        raise AssertionError("a canonical finalization must not depend on later sacct state")

    monkeypatch.setattr("shinobi.offload.slurm.status_slurm", accounting_was_purged)
    assert finalize_submission(workflow.submission_dir) == complete


def test_concurrent_manifest_publication_does_not_abort_finalization(tmp_path, monkeypatch):
    workflow, bundle, plan = _prepared(tmp_path)
    (workflow.submission_dir / "jobs").mkdir()
    for index, attempt in enumerate(plan.attempts):
        write_new(
            workflow.submission_dir / "jobs" / f"{index:04d}.json",
            SubmittedJob(
                workflow_id=plan.workflow_id,
                bundle_digest=bundle.digest,
                step_path=attempt.step_path,
                attempt_id=attempt.attempt_id,
                job_id=str(300 + index),
            ),
        )
        assert execute_step(workflow.submission_dir, attempt.step_path, attempt.attempt_id) == 0

    monkeypatch.setattr("shinobi.offload.slurm.status_slurm", lambda jobs: dict.fromkeys(jobs, "COMPLETED"))
    original_write_new = write_new
    competing_generated_at = None

    def publish_manifest_first(path, model):
        nonlocal competing_generated_at
        if path.name == "manifest.json" and not path.exists():
            competing_generated_at = model.generated_at - timedelta(seconds=1)
            original_write_new(path, model.model_copy(update={"generated_at": competing_generated_at}))
            raise FileExistsError(path)
        return original_write_new(path, model)

    monkeypatch.setattr("shinobi.offload.worker.write_new", publish_manifest_first)
    finalized = finalize_submission(workflow.submission_dir)

    assert finalized.complete
    assert finalized.manifest == "manifest.json"
    assert (workflow.submission_dir / "finalization.json").is_file()
    manifest = RunManifest.model_validate_json((workflow.submission_dir / "manifest.json").read_text())
    assert manifest.generated_at == competing_generated_at


def test_unavailable_accounting_does_not_freeze_early_unknown_status(tmp_path, monkeypatch):
    workflow, bundle, plan = _prepared(tmp_path)
    (workflow.submission_dir / "jobs").mkdir()
    for index, attempt in enumerate(plan.attempts):
        write_new(
            workflow.submission_dir / "jobs" / f"{index:04d}.json",
            SubmittedJob(workflow_id=plan.workflow_id, bundle_digest=bundle.digest, step_path=attempt.step_path, attempt_id=attempt.attempt_id, job_id=str(300 + index)),
        )
    write_new(
        workflow.submission_dir / "finalizer-job.json",
        SubmittedFinalizer(workflow_id=plan.workflow_id, bundle_digest=bundle.digest, job_id="399"),
    )

    def unavailable_or_pending(jobs):
        return {name: "PENDING" if name == "__finalizer__" else "UNKNOWN" for name in jobs}

    monkeypatch.setattr("shinobi.offload.slurm.status_slurm", unavailable_or_pending)
    observed = finalize_submission(workflow.submission_dir)
    assert not observed.complete
    assert [step.state for step in observed.steps] == ["unknown", "unknown"]
    assert not (workflow.submission_dir / "finalization.json").exists()


def test_cancelled_attempt_is_distinct_from_unknown(tmp_path, monkeypatch):
    workflow, bundle, plan = _prepared(tmp_path)
    attempt = plan.attempts[0]
    (workflow.submission_dir / "jobs").mkdir()
    write_new(
        workflow.submission_dir / "jobs" / "0000.json",
        SubmittedJob(workflow_id=plan.workflow_id, bundle_digest=bundle.digest, step_path=attempt.step_path, attempt_id=attempt.attempt_id, job_id="42"),
    )
    monkeypatch.setattr("shinobi.offload.slurm.status_slurm", lambda jobs: {"write": "CANCELLED by 1000"})
    finalized = finalize_submission(workflow.submission_dir)
    assert finalized.steps[0].state == "cancelled"
    assert finalized.steps[1].state == "unknown"


def test_requeued_attempt_publishes_diagnostic_record(tmp_path):
    workflow, bundle, plan = _prepared(tmp_path)
    attempt = plan.attempts[0]
    running = AttemptRecord(workflow_id=plan.workflow_id, attempt_id=attempt.attempt_id, step_path=attempt.step_path, bundle_digest=bundle.digest, state="running")
    running.write(workflow.submission_dir.parent)
    assert execute_step(workflow.submission_dir, attempt.step_path, attempt.attempt_id) == 1
    diagnostic = AttemptRecord.read(
        workflow.submission_dir / "attempts" / str(attempt.attempt_id) / "requeue.json",
        workflow_id=plan.workflow_id,
        attempt_id=attempt.attempt_id,
        step_path=attempt.step_path,
        bundle_digest=bundle.digest,
    )
    assert diagnostic.state == "failed"
    assert "already started" in diagnostic.error


def test_slurm_requeue_gets_a_fresh_attempt_identity(tmp_path, monkeypatch):
    workflow, bundle, plan = _prepared(tmp_path)
    planned = plan.attempts[0]
    stale = AttemptRecord(
        workflow_id=plan.workflow_id,
        attempt_id=planned.attempt_id,
        step_path=planned.step_path,
        bundle_digest=bundle.digest,
        state="running",
    )
    stale.write(workflow.submission_dir.parent)

    monkeypatch.setenv("SLURM_RESTART_COUNT", "1")
    assert execute_step(workflow.submission_dir, planned.step_path, planned.attempt_id) == 0

    from shinobi.offload.worker import AttemptInvocation

    invocation = AttemptInvocation.model_validate_json((workflow.submission_dir / "attempts" / str(planned.attempt_id) / "restart-00000001.json").read_text())
    assert invocation.attempt_id != planned.attempt_id
    record = AttemptRecord.read(
        workflow.submission_dir / "attempts" / str(invocation.attempt_id) / "final.json",
        workflow_id=plan.workflow_id,
        attempt_id=invocation.attempt_id,
        step_path=planned.step_path,
        bundle_digest=bundle.digest,
    )
    assert record.committed

    monkeypatch.delenv("SLURM_RESTART_COUNT")
    downstream = plan.attempts[1]
    assert execute_step(workflow.submission_dir, downstream.step_path, downstream.attempt_id) == 0
    for index, attempt in enumerate(plan.attempts):
        write_new(
            workflow.submission_dir / "jobs" / f"{index:04d}.json",
            SubmittedJob(
                workflow_id=plan.workflow_id,
                bundle_digest=bundle.digest,
                step_path=attempt.step_path,
                attempt_id=attempt.attempt_id,
                job_id=str(100 + index),
            ),
        )
    acquire_workspace(
        Path(plan.ownership_workspace or tmp_path),
        str(plan.workflow_id),
        kind="slurm",
        submission=workflow.submission_dir,
        accesses=((Path(access.path), access.writes) for access in plan.accesses),
    )
    monkeypatch.setattr("shinobi.offload.slurm.status_slurm", lambda jobs: dict.fromkeys(jobs, "COMPLETED"))
    finalized = finalize_submission(workflow.submission_dir)
    assert finalized.complete
    assert finalized.steps[0].attempt_id == invocation.attempt_id
    assert finalized.steps[0].attempt_id != planned.attempt_id


def test_queued_worker_refuses_to_run_after_ownership_moves_to_a_new_workflow(tmp_path):
    workflow, bundle, plan = _prepared(tmp_path)
    lease = acquire_workspace(
        Path(plan.ownership_workspace or tmp_path),
        str(plan.workflow_id),
        kind="slurm",
        submission=workflow.submission_dir,
        accesses=((Path(access.path), access.writes) for access in plan.accesses),
    )
    write_new(workflow.submission_dir / "ownership.json", lease.owner)
    lease.release()
    acquire_workspace(tmp_path, "new-workflow", kind="slurm", submission=tmp_path / "new-submission")

    attempt = plan.attempts[0]
    assert execute_step(workflow.submission_dir, attempt.step_path, attempt.attempt_id) == 1
    record = AttemptRecord.read(
        workflow.submission_dir / "attempts" / str(attempt.attempt_id) / "publication-error.json",
        workflow_id=plan.workflow_id,
        attempt_id=attempt.attempt_id,
        step_path=attempt.step_path,
        bundle_digest=bundle.digest,
    )
    assert record.state == "failed"
    assert "owned by workflow new-workflow" in record.error
    assert not _final_record(workflow, attempt).exists()


def test_write_declaring_worker_refuses_a_missing_ownership_requirement(tmp_path):
    workflow, bundle, plan = _prepared(tmp_path)
    assert plan.ownership_required
    attempt = plan.attempts[0]

    assert _execute_step_impl(workflow.submission_dir, attempt.step_path, attempt.attempt_id) == 1
    record = AttemptRecord.read(
        workflow.submission_dir / "attempts" / str(attempt.attempt_id) / "publication-error.json",
        workflow_id=plan.workflow_id,
        attempt_id=attempt.attempt_id,
        step_path=attempt.step_path,
        bundle_digest=bundle.digest,
    )
    assert "no immutable workspace-ownership requirement" in record.error
    assert not _final_record(workflow, attempt).exists()


def test_visible_terminal_record_wins_if_directory_sync_reports_failure(tmp_path, monkeypatch):
    workflow, bundle, plan = _prepared(tmp_path)
    attempt = plan.attempts[0]
    original = AttemptRecord.write

    def publish_then_fail(self, directory):
        path = original(self, directory)
        if self.state == "succeeded":
            raise OSError("simulated post-link directory sync failure")
        return path

    monkeypatch.setattr(AttemptRecord, "write", publish_then_fail)
    assert execute_step(workflow.submission_dir, attempt.step_path, attempt.attempt_id) == 0
    record = AttemptRecord.read(
        _final_record(workflow, attempt), workflow_id=plan.workflow_id, attempt_id=attempt.attempt_id, step_path=attempt.step_path, bundle_digest=bundle.digest
    )
    assert record.state == "succeeded"
    assert not (_final_record(workflow, attempt).parent / "publication-error.json").exists()


def test_unresolved_image_pin_refuses_worker_submission(tmp_path, monkeypatch):
    cab = _cab("image", WriteIn).model_copy(update={"image": "repo/tool:latest", "backend": "apptainer"})
    recipe = Recipe(
        name="image-worker",
        inputs_model=RootIn,
        outputs_model=PathOut,
        steps=[StepRef(name="image", step=cab, params={"script": "pass"}, wiring={"out": InputRef(field="first")})],
        output_wiring={"out": OutputRef(step="image", field="out")},
    )
    monkeypatch.setattr("shinobi.backends.container._pin_image", lambda runtime, image: (image, None))
    with pytest.raises(OffloadCompileError, match="could not be pinned"):
        prepare_worker_slurm(
            freeze_recipe(recipe, {}, config=AppConfig(), workspace=tmp_path),
            submission_root=tmp_path / "runs",
            worker_python=Path(sys.executable),
        )


def test_concurrent_attempts_own_distinct_sandbox_roots(tmp_path):
    failing = _cab("fail", WriteIn)
    recipe = Recipe(
        name="parallel-failures",
        inputs_model=RootIn,
        outputs_model=PathOut,
        steps=[StepRef(name=name, step=failing, params={"script": "import sys,time;time.sleep(.2);raise SystemExit(7)", "out": f"{name}.txt"}) for name in ("left", "right")],
        output_wiring={"out": OutputRef(step="left", field="out")},
    )
    workflow = prepare_worker_slurm(
        freeze_recipe(recipe, {}, config=AppConfig(), workspace=tmp_path),
        submission_root=tmp_path / "runs",
        worker_python=Path(sys.executable),
    )
    plan = ExecutionPlan.model_validate_json((workflow.submission_dir / "execution.json").read_text())
    _activate_worker(workflow.submission_dir)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(workflow.submission_dir / "worker-src")
    processes = [
        subprocess.Popen(
            [
                sys.executable,
                "-m",
                "shinobi.offload.worker",
                "run",
                "--submission",
                str(workflow.submission_dir),
                "--step",
                attempt.step_path,
                "--attempt-id",
                str(attempt.attempt_id),
            ],
            cwd=tmp_path,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for attempt in plan.attempts
    ]
    assert [proc.wait() for proc in processes] == [7, 7]
    bundle = RecipeBundle.read(workflow.submission_dir / "bundle.json")
    sandboxes = []
    for attempt in plan.attempts:
        record = AttemptRecord.read(
            _final_record(workflow, attempt), workflow_id=plan.workflow_id, attempt_id=attempt.attempt_id, step_path=attempt.step_path, bundle_digest=bundle.digest
        )
        sandbox = Path(record.sandbox)
        assert sandbox.parent == workflow.submission_dir / "sandboxes" / str(attempt.attempt_id)
        sandboxes.append(sandbox)
    assert sandboxes[0] != sandboxes[1]


def test_concurrent_worker_branches_retain_every_cache_update(tmp_path):
    writer = _cab("write", WriteIn)
    names = [f"branch-{index}" for index in range(8)]
    recipe = Recipe(
        name="parallel-cache",
        inputs_model=RootIn,
        outputs_model=PathOut,
        steps=[
            StepRef(
                name=name,
                step=writer,
                params={
                    "script": "from pathlib import Path;import sys,time;time.sleep(.05);Path(sys.argv[1]).write_text('done')",
                    "out": f"{name}.txt",
                },
            )
            for name in names
        ],
        output_wiring={"out": OutputRef(step=names[0], field="out")},
    )
    config = AppConfig.model_validate({"cache": {"enabled": True, "dir": str(tmp_path / "cache")}})
    workflow = prepare_worker_slurm(
        freeze_recipe(recipe, {}, config=config, workspace=tmp_path),
        submission_root=tmp_path / "runs",
        worker_python=Path(sys.executable),
    )
    plan = ExecutionPlan.model_validate_json((workflow.submission_dir / "execution.json").read_text())
    _activate_worker(workflow.submission_dir)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(workflow.submission_dir / "worker-src")
    processes = [
        subprocess.Popen(
            [
                sys.executable,
                "-m",
                "shinobi.offload.worker",
                "run",
                "--submission",
                str(workflow.submission_dir),
                "--step",
                attempt.step_path,
                "--attempt-id",
                str(attempt.attempt_id),
            ],
            cwd=tmp_path,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for attempt in plan.attempts
    ]
    outcomes = [proc.communicate() for proc in processes]
    assert [proc.returncode for proc in processes] == [0] * len(names), outcomes
    manifest = get_cache_manifest(str(tmp_path / "cache"))
    assert all(manifest.entry(f"parallel-cache.{name}") is not None for name in names)


def test_cross_filesystem_declared_scratch_fails_before_tool(tmp_path):
    foreign = Path("/dev/shm")
    if not foreign.is_dir() or foreign.stat().st_dev == tmp_path.stat().st_dev:
        pytest.skip("no second writable filesystem available")

    class ScriptIn(BaseModel):
        script: str

    class Empty(BaseModel):
        pass

    marker = tmp_path / "tool-ran"
    cab = Cab(
        name="scratch",
        command=f"{sys.executable} -c",
        inputs_model=ScriptIn,
        outputs_model=Empty,
        field_meta={"script": ParamMeta(positional=True)},
        scratch=[str(foreign / f"shinobi-{tmp_path.name}" / "*")],
    )
    recipe = Recipe(
        name="scratch-worker",
        inputs_model=Empty,
        outputs_model=Empty,
        steps=[StepRef(name="scratch", step=cab, params={"script": f"from pathlib import Path;Path({str(marker)!r}).write_text('ran')"})],
    )
    workflow = prepare_worker_slurm(
        freeze_recipe(recipe, {}, config=AppConfig(), workspace=tmp_path),
        submission_root=tmp_path / "runs",
        worker_python=Path(sys.executable),
    )
    plan = ExecutionPlan.model_validate_json((workflow.submission_dir / "execution.json").read_text())
    attempt = plan.attempts[0]
    assert execute_step(workflow.submission_dir, attempt.step_path, attempt.attempt_id) == 1
    bundle = RecipeBundle.read(workflow.submission_dir / "bundle.json")
    record = AttemptRecord.read(
        _final_record(workflow, attempt), workflow_id=plan.workflow_id, attempt_id=attempt.attempt_id, step_path=attempt.step_path, bundle_digest=bundle.digest
    )
    assert "different filesystem" in record.error
    assert not marker.exists()


def test_worker_rerun_replaces_absolute_declared_output(tmp_path):
    destination = tmp_path / "absolute.txt"
    cab = _cab("replace", WriteIn)

    def run_once(text: str, require_absent: bool = False):
        check = "assert not p.exists();" if require_absent else ""
        recipe = Recipe(
            name="replacement-worker",
            inputs_model=RootIn,
            outputs_model=PathOut,
            steps=[
                StepRef(
                    name="replace", step=cab, params={"script": f"from pathlib import Path;import sys;p=Path(sys.argv[1]);{check}p.write_text({text!r})", "out": str(destination)}
                )
            ],
            output_wiring={"out": OutputRef(step="replace", field="out")},
        )
        workflow = prepare_worker_slurm(
            freeze_recipe(recipe, {}, config=AppConfig(), workspace=tmp_path),
            submission_root=tmp_path / "runs",
            worker_python=Path(sys.executable),
        )
        plan = ExecutionPlan.model_validate_json((workflow.submission_dir / "execution.json").read_text())
        attempt = plan.attempts[0]
        assert execute_step(workflow.submission_dir, attempt.step_path, attempt.attempt_id) == 0

    run_once("first")
    run_once("second", require_absent=True)
    assert destination.read_text() == "second"


@pytest.mark.parametrize("backend", ["venv", "apptainer"])
def test_failed_worker_pystep_retains_sandbox_without_clearing_in_place_input(backend, make_venv, tmp_path, monkeypatch):
    from shinobi import pystep
    from tests import _venv_pystep_funcs as funcs

    class MSIn(BaseModel):
        ms: Path

    class Empty(BaseModel):
        pass

    options = {"backend": backend}
    if backend == "venv":
        options["venv"] = str(make_venv())
    else:
        digest = "sha256:" + "b" * 64
        options["image"] = f"repo/tool@{digest}"

        def fake_container_argv(runtime, scope, argv, inputs, workdir, **kwargs):
            runner = "import os,runpy,sys;os.chdir(sys.argv[1]);runpy.run_path(sys.argv[2],run_name='__main__')"
            return [sys.executable, "-c", runner, workdir, argv[-1]], digest

        monkeypatch.setattr("shinobi.backends.container.build_container_argv", fake_container_argv)
        monkeypatch.setattr("shinobi.backends.container.container_stopper", lambda *args: None)

    ref = pystep(**options)(funcs.fail_after_touch)
    recipe = Recipe(name=f"failed-{backend}", inputs_model=MSIn, outputs_model=Empty, steps=[ref.model_copy(update={"wiring": {"ms": InputRef(field="ms")}})])
    data = tmp_path / "input.ms"
    data.write_text("original")
    workflow = prepare_worker_slurm(
        freeze_recipe(recipe, {"ms": data}, config=AppConfig(), workspace=tmp_path, code_roots=(Path.cwd(),)),
        submission_root=tmp_path / "runs",
        worker_python=Path(sys.executable),
    )
    plan = ExecutionPlan.model_validate_json((workflow.submission_dir / "execution.json").read_text())
    attempt = plan.attempts[0]
    assert execute_step(workflow.submission_dir, attempt.step_path, attempt.attempt_id) == 1
    bundle = RecipeBundle.read(workflow.submission_dir / "bundle.json")
    record = AttemptRecord.read(
        _final_record(workflow, attempt), workflow_id=plan.workflow_id, attempt_id=attempt.attempt_id, step_path=attempt.step_path, bundle_digest=bundle.digest
    )
    assert "intentional worker pystep failure" in record.error
    assert data.read_text() == "touched"
    assert record.sandbox is not None
    assert (Path(record.sandbox) / "failed-scratch.txt").read_text() == "inspect me"


class FamilyOut(BaseModel):
    mfs: Path | None = None


def test_worker_optional_implicit_and_harvest_inventory(tmp_path):
    cab = Cab(
        name="family",
        command=f"{sys.executable} -c",
        inputs_model=WriteIn,
        outputs_model=FamilyOut,
        field_meta={"script": ParamMeta(positional_head=True), "out": ParamMeta(positional=True), "mfs": ParamMeta(implicit="{out}-MFS.fits")},
        harvest=["{out}-*.fits"],
    )
    recipe = Recipe(
        name="worker-family",
        inputs_model=RootIn,
        outputs_model=FamilyOut,
        steps=[StepRef(name="family", step=cab, params={"script": "from pathlib import Path;import sys;Path(sys.argv[1]+'-0000-I.fits').write_text('channel')", "out": "image"})],
        output_wiring={"mfs": OutputRef(step="family", field="mfs")},
    )
    first, _bundle, plan = _prepared_cached(tmp_path, recipe)
    assert _execute_all(first, plan)[0].state == "succeeded"
    second, _bundle, plan = _prepared_cached(tmp_path, recipe)
    assert _execute_all(second, plan)[0].state == "cached"
    (tmp_path / "image-0000-I.fits").unlink()
    third, _bundle, plan = _prepared_cached(tmp_path, recipe)
    assert _execute_all(third, plan)[0].state == "succeeded"


def test_worker_unknown_inventory_retains_successful_attempt_and_cache_oracle(tmp_path, monkeypatch):
    import shinobi.sandbox as sandbox_module

    recipe = _recipe()
    recipe.steps[0].step.harvest = [str(tmp_path / "first.txt")]
    original = sandbox_module.observe_product_path

    def observe(path, *, recursive=False):
        if path == tmp_path / "first.txt" and recursive:
            raise PermissionError("worker cache evidence unavailable")
        return original(path, recursive=recursive)

    monkeypatch.setattr(sandbox_module, "observe_product_path", observe)
    for _index in range(2):
        workflow, _bundle, plan = _prepared_cached(tmp_path, recipe)
        records = _execute_all(workflow, plan)
        assert records[0].state == "succeeded"
        entry = get_cache_manifest(str(tmp_path / "cache")).entry("worker-pipe.write")
        assert entry["run_id"] == str(plan.attempts[0].attempt_id)
        assert entry["products"] is None
        assert (tmp_path / "first.txt").read_text() == "frozen"


# --- worker pointer and observational status -----------------------------


def _pointer(tmp_path: Path, plan) -> Path:
    from shinobi.offload.tracking import pointer_path

    return pointer_path(tmp_path, str(plan.workflow_id))


def _sbatch(ids):
    calls = []
    ids = iter(ids)

    def run(argv, **kwargs):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, stdout=next(ids), stderr="")

    return calls, run


def test_worker_pointer_is_published_before_the_first_sbatch(tmp_path, monkeypatch):
    from shinobi.offload.tracking import discover
    from shinobi.offload.worker import WorkerPointer

    workflow, _bundle, plan = _prepared(tmp_path)
    pointer = _pointer(tmp_path, plan)
    seen = []
    calls, run = _sbatch(("101\n", "102\n", "199\n"))

    def first_sees_pointer(argv, **kwargs):
        if not calls:
            record = WorkerPointer.model_validate_json(pointer.read_text())
            seen.append(record)
        return run(argv, **kwargs)

    monkeypatch.setattr("shinobi.offload.slurm.subprocess.run", first_sees_pointer)
    submit_worker_slurm(workflow)
    (record,) = seen
    assert record.workflow_id == plan.workflow_id
    assert record.recipe == "worker-pipe"
    assert record.submission == str(workflow.submission_dir)
    assert record.jobs == {}
    (launch,) = discover(tmp_path)
    assert launch.handle_path == pointer
    assert launch.name == "worker-pipe"
    assert launch.workflow_id == str(plan.workflow_id)
    assert launch.launch_id is None


def test_competing_ownership_failure_withdraws_the_claim_and_the_pointer(tmp_path, monkeypatch):
    workflow, _bundle, plan = _prepared(tmp_path)
    competing, _bundle, competing_plan = _prepared(tmp_path)
    _calls, run = _sbatch(("101\n", "102\n", "199\n"))
    monkeypatch.setattr("shinobi.offload.slurm.subprocess.run", run)
    submit_worker_slurm(workflow)
    with pytest.raises(WorkspaceOwnershipError):
        submit_worker_slurm(competing)
    assert not (competing.submission_dir / "submission-claim.json").exists()
    assert not _pointer(tmp_path, competing_plan).exists()
    assert not _pointer(tmp_path, competing_plan).parent.exists()
    assert _pointer(tmp_path, plan).is_file()


@pytest.mark.parametrize("foreign", [False, True])
def test_pointer_publication_failure_submits_nothing(tmp_path, monkeypatch, foreign):
    import shinobi.storage as storage

    workflow, _bundle, plan = _prepared(tmp_path)
    pointer = _pointer(tmp_path, plan)
    if foreign:
        pointer.parent.mkdir(parents=True)
        pointer.write_text("someone else's")
    else:
        real = storage.publish_new_file

        def failing(path, write, **kwargs):
            assert Path(path) == pointer
            real(path, write, **kwargs)  # visible, then the sync "fails"
            raise OSError("sync failed")

        monkeypatch.setattr(storage, "publish_new_file", failing)

    def no_sbatch(*args, **kwargs):
        raise AssertionError("nothing may be submitted without a pointer")

    monkeypatch.setattr("shinobi.offload.slurm.subprocess.run", no_sbatch)
    with pytest.raises(OffloadCompileError, match="nothing was submitted"):
        submit_worker_slurm(workflow)
    assert not (workflow.submission_dir / "submission-claim.json").exists()
    assert inspect_workspace(Path(plan.ownership_workspace)) is None
    if foreign:
        assert pointer.read_text() == "someone else's"
    else:
        assert not pointer.exists()


def test_a_submission_root_at_the_workspaces_shinobi_directory_is_refused(tmp_path, monkeypatch):
    bundle = freeze_recipe(_recipe(), {}, config=AppConfig(), workspace=tmp_path)
    workflow = prepare_worker_slurm(bundle, submission_root=tmp_path / ".shinobi", worker_python=Path(sys.executable))

    def no_sbatch(*args, **kwargs):
        raise AssertionError("nothing may be submitted")

    monkeypatch.setattr("shinobi.offload.slurm.subprocess.run", no_sbatch)
    with pytest.raises(OffloadCompileError, match="pointer directory"):
        submit_worker_slurm(workflow)
    assert not (workflow.submission_dir / "submission-claim.json").exists()
    assert not (workflow.submission_dir / "handle.json").exists()


def _tree(*roots: Path) -> dict[str, tuple[int, int]]:
    return {str(path): (path.stat().st_mtime_ns, path.stat().st_size) for root in roots if root.exists() for path in sorted(root.rglob("*"))}


def _status_case(tmp_path, monkeypatch, *, steps=None, finalizer=True):
    """A prepared worker submission with ownership held and accepted-job
    records for `steps` (default: all), plus its pointer-shaped handle. The
    writers status must never reach are replaced by ones that fail.
    """
    from tests._worker import acquire_worker_ownership

    workflow, bundle, plan = _prepared(tmp_path)
    directory = workflow.submission_dir
    acquire_worker_ownership(directory, plan)
    (directory / "jobs").mkdir(exist_ok=True)
    for index, attempt in enumerate(plan.attempts):
        if steps is None or attempt.step_path in steps:
            write_new(
                directory / "jobs" / f"{index:04d}.json",
                SubmittedJob(workflow_id=plan.workflow_id, bundle_digest=bundle.digest, step_path=attempt.step_path, attempt_id=attempt.attempt_id, job_id=str(100 + index)),
            )
    if finalizer:
        write_new(directory / "finalizer-job.json", SubmittedFinalizer(workflow_id=plan.workflow_id, bundle_digest=bundle.digest, job_id="199"))

    def forbidden(*args, **kwargs):
        raise AssertionError("status must never finalize or release ownership")

    monkeypatch.setattr("shinobi.offload.worker.finalize_submission", forbidden)
    monkeypatch.setattr("shinobi.ownership.release_workspace", forbidden)
    handle = {"schema_version": 1, "engine": "slurm-worker", "workflow_id": str(plan.workflow_id), "recipe": "worker-pipe", "submission": str(directory), "jobs": {}}
    return workflow, bundle, plan, handle


def _scheduler(monkeypatch, states=None):
    """Patch the status query: `states` maps step names (and "finalizer")
    to Slurm text; None means the scheduler must not be asked at all.
    """
    asked = []

    def query(jobs):
        if states is None:
            raise AssertionError("the scheduler must not be queried")
        asked.append(dict(jobs))
        return {key: states[key.removeprefix("step ")] for key in jobs}

    monkeypatch.setattr("shinobi.offload.slurm.query_job_states", query)
    return asked


def _observe(tmp_path, plan, handle, **kwargs):
    """`worker_status`, asserting it changed nothing on disk and left the
    workflow's ownership in place.
    """
    from shinobi.offload.worker import worker_status

    roots = (tmp_path, Path(plan.ownership_registry).parent)
    before = _tree(*roots)
    state = worker_status(handle, **kwargs)
    assert _tree(*roots) == before
    owner = inspect_workspace(Path(plan.ownership_workspace))
    assert owner is not None and owner.workflow_id == str(plan.workflow_id)
    return state


@pytest.mark.parametrize(
    "states",
    [
        {"write": "PENDING", "copy": "PENDING", "finalizer": "PENDING"},
        {"write": "RUNNING", "copy": "PENDING", "finalizer": "PENDING"},
        {"write": "COMPLETED", "copy": "COMPLETED", "finalizer": "PENDING"},
        {"write": "COMPLETED", "copy": "REQUEUE_HOLD", "finalizer": "PENDING"},
    ],
)
def test_worker_status_is_running_while_any_job_or_the_finalizer_is_active(tmp_path, monkeypatch, states):
    from shinobi.offload.tracking import RUNNING

    _workflow, _bundle, plan, handle = _status_case(tmp_path, monkeypatch)
    asked = _scheduler(monkeypatch, states)
    state = _observe(tmp_path, plan, handle, workflow_id=str(plan.workflow_id))
    assert state.state == RUNNING
    assert asked == [{"step write": "100", "step copy": "101", "finalizer": "199"}]
    assert "finalize=" in state.detail


def _finalization(bundle, plan, *, complete=True, **override):
    from shinobi.offload.worker import Finalization, FinalizedStep

    steps = tuple(FinalizedStep(step_path=attempt.step_path, attempt_id=attempt.attempt_id, state="succeeded" if complete else "failed") for attempt in plan.attempts)
    return Finalization(**{"workflow_id": plan.workflow_id, "bundle_digest": bundle.digest, "complete": complete, "steps": steps, **override})


@pytest.mark.parametrize("complete", [True, False])
def test_worker_status_is_finished_only_from_a_published_finalization(tmp_path, monkeypatch, complete):
    from shinobi.offload.tracking import FINISHED

    workflow, bundle, plan, handle = _status_case(tmp_path, monkeypatch)
    path = write_new(workflow.submission_dir / "finalization.json", _finalization(bundle, plan, complete=complete))
    _scheduler(monkeypatch, None)
    state = _observe(tmp_path, plan, handle)
    assert state.state == FINISHED
    assert state.exit_code == (0 if complete else 1)
    assert state.finished_at == path.stat().st_mtime
    assert state.detail == ("write=succeeded, copy=succeeded" if complete else "write=failed, copy=failed")


def test_unfinalized_terminal_workflow_is_unknown_with_the_exact_finalize_command(tmp_path, monkeypatch):
    import shlex

    from shinobi.offload.tracking import UNKNOWN
    from shinobi.offload.worker import finalizer_argv

    workflow, _bundle, plan, handle = _status_case(tmp_path, monkeypatch)
    _scheduler(monkeypatch, {"write": "COMPLETED", "copy": "FAILED", "finalizer": "CANCELLED by 1000"})
    state = _observe(tmp_path, plan, handle)
    assert state.state == UNKNOWN
    command = shlex.join(finalizer_argv(plan.worker, workflow.submission_dir))
    assert state.detail.endswith(f"finalization.json not published; run: {command}")
    # The hint is the command the compiled finalizer job runs.
    assert command in workflow.finalizer.script.splitlines()


def test_a_job_accounting_does_not_know_yet_is_not_sent_to_finalize(tmp_path, monkeypatch):
    from shinobi.offload.tracking import UNKNOWN

    _workflow, _bundle, plan, handle = _status_case(tmp_path, monkeypatch)
    _scheduler(monkeypatch, {"write": "COMPLETED", "copy": "UNKNOWN", "finalizer": "UNKNOWN"})
    state = _observe(tmp_path, plan, handle)
    assert state.state == UNKNOWN
    assert "no recognised terminal state for copy (UNKNOWN)" in state.detail
    assert "not published" not in state.detail


def test_an_unfamiliar_state_is_not_sent_to_finalize_which_would_not_settle_it(tmp_path, monkeypatch):
    from shinobi.offload.tracking import UNKNOWN

    _workflow, _bundle, plan, handle = _status_case(tmp_path, monkeypatch)
    _scheduler(monkeypatch, {"write": "COMPLETED", "copy": "SOMETHING_NEW", "finalizer": "COMPLETED"})
    state = _observe(tmp_path, plan, handle)
    assert state.state == UNKNOWN
    assert "no recognised terminal state for copy (SOMETHING_NEW)" in state.detail
    assert "run:" not in state.detail


def test_completed_steps_get_the_finalize_hint(tmp_path, monkeypatch):
    _workflow, _bundle, plan, handle = _status_case(tmp_path, monkeypatch)
    _scheduler(monkeypatch, {"write": "COMPLETED", "copy": "COMPLETED", "finalizer": "COMPLETED"})
    detail = _observe(tmp_path, plan, handle).detail
    assert "finalization.json not published; run: env " in detail
    assert "terminal state" not in detail


_RECORDS = ["submission.json", "execution.json", "finalization.json", "finalizer-job.json", "jobs/0000.json"]


@pytest.mark.parametrize("kind", ["fifo", "symlink", "oversized"])
@pytest.mark.parametrize("name", _RECORDS)
def test_a_record_that_is_not_a_plausible_regular_file_is_unknown_and_never_blocks(tmp_path, monkeypatch, name, kind):
    import shinobi.offload.worker as worker
    from shinobi.offload.tracking import UNKNOWN
    from tests._bounded import bounded

    workflow, bundle, plan, handle = _status_case(tmp_path, monkeypatch)
    record = workflow.submission_dir / name
    if name == "finalization.json":
        record.write_text(_finalization(bundle, plan).model_dump_json())
    if kind == "oversized":
        # Still valid JSON: only its size is wrong, for the limit in force.
        monkeypatch.setattr(worker, "MAX_STATUS_RECORD_BYTES", 100_000)
        record.write_text(record.read_text() + " " * 100_000)
    else:
        target = record.rename(tmp_path / "moved.json")
        os.mkfifo(record) if kind == "fifo" else record.symlink_to(target)
    _scheduler(monkeypatch, None)
    state = bounded(lambda: _observe(tmp_path, plan, handle))
    assert state.state == UNKNOWN
    assert record.name in state.detail


@pytest.mark.skipif(os.geteuid() == 0, reason="root can read everything")
@pytest.mark.parametrize("name", ["submission.json", "jobs"])
def test_records_another_user_may_not_read_are_unknown(tmp_path, monkeypatch, name):
    """Another user sees the pointer but not the 0600 records; that must not
    read as a crash or as an incomplete submission to be force-released.
    """
    from shinobi.offload.tracking import UNKNOWN, Launch, probe_all

    workflow, _bundle, plan, handle = _status_case(tmp_path, monkeypatch)
    _scheduler(monkeypatch, None)
    target = workflow.submission_dir / name
    mode = target.stat().st_mode
    target.chmod(0)
    try:
        (launch,) = probe_all([Launch(name="p", handle_path=tmp_path / "h", engine="slurm-worker", handle=handle)])
    finally:
        target.chmod(mode)
    assert launch.state.state == UNKNOWN
    assert "records are not readable" in launch.state.detail
    assert "release" not in launch.state.detail


def test_pointer_is_readable_by_others_and_submission_records_are_not(tmp_path, monkeypatch):
    workflow, _bundle, plan = _prepared(tmp_path)
    _calls, run = _sbatch(("101\n", "102\n", "199\n"))
    monkeypatch.setattr("shinobi.offload.slurm.subprocess.run", run)
    previous = os.umask(0o022)
    try:
        submit_worker_slurm(workflow)
    finally:
        os.umask(previous)
    assert _pointer(tmp_path, plan).stat().st_mode & 0o777 == 0o644
    for name in (*_RECORDS[:2], *_RECORDS[3:], "handle.json", "submission-claim.json"):
        assert (workflow.submission_dir / name).stat().st_mode & 0o777 == 0o600, name


def _fail_before_sbatch(monkeypatch, where):
    if where == "mkdtemp":

        def mkdtemp(*args, **kwargs):
            raise OSError("no space")

        monkeypatch.setattr("shinobi.offload.slurm.tempfile.mkdtemp", mkdtemp)
    else:
        real = Path.write_text

        def write_text(self, *args, **kwargs):
            if self.suffix == ".sh":
                raise OSError("no space")
            return real(self, *args, **kwargs)

        monkeypatch.setattr(Path, "write_text", write_text)

    def no_sbatch(*args, **kwargs):
        raise AssertionError("sbatch must not be reached")

    monkeypatch.setattr("shinobi.offload.slurm.subprocess.run", no_sbatch)


def _without_ownership(workflow):
    path = workflow.submission_dir / "execution.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "ownership_required": False}))


@pytest.mark.parametrize("where", ["mkdtemp", "script"])
def test_pointer_is_withdrawn_when_submission_fails_before_any_sbatch(tmp_path, monkeypatch, where):
    workflow, _bundle, plan = _prepared(tmp_path)
    _without_ownership(workflow)
    with monkeypatch.context() as patch:
        _fail_before_sbatch(patch, where)
        with pytest.raises(OSError, match="no space"):
            submit_worker_slurm(workflow)
    assert not _pointer(tmp_path, plan).parent.exists()
    assert not (workflow.submission_dir / "submission-claim.json").exists()

    # Nothing was submitted and nothing is held, so the same workflow can be retried.
    _calls, run = _sbatch(("101\n", "102\n", "199\n"))
    monkeypatch.setattr("shinobi.offload.slurm.subprocess.run", run)
    assert submit_worker_slurm(workflow).finalizer_job == "199"


@pytest.mark.parametrize("where", ["mkdtemp", "script", "marker"])
def test_pointer_stays_with_a_held_lease_so_the_lease_can_be_found(tmp_path, monkeypatch, where):
    """Nothing releases the lease on these paths. The pointer's status gives
    the exact authority and workflow id that releasing it needs.
    """
    from shinobi.offload.tracking import UNKNOWN, find, probe

    workflow, _bundle, plan = _prepared(tmp_path)
    if where == "marker":
        (workflow.submission_dir / "ownership.json").write_text("{}")
    _fail_before_sbatch(monkeypatch, where)
    with pytest.raises((OSError, ValueError)):
        submit_worker_slurm(workflow)
    assert inspect_workspace(Path(plan.ownership_workspace)).workflow_id == str(plan.workflow_id)
    state = probe(find(f"wf:{str(plan.workflow_id)[:8]}", tmp_path))
    assert state.state == UNKNOWN
    assert f"stimela-ninja workspace release --workdir {plan.ownership_workspace} --workflow-id {plan.workflow_id} --force" in state.detail


def test_pointer_stays_once_an_sbatch_was_attempted(tmp_path, monkeypatch):
    workflow, _bundle, plan = _prepared(tmp_path)
    _without_ownership(workflow)

    def unknown_outcome(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr("shinobi.offload.slurm.subprocess.run", unknown_outcome)
    with pytest.raises(KeyboardInterrupt):
        submit_worker_slurm(workflow)
    assert _pointer(tmp_path, plan).is_file()
    assert (workflow.submission_dir / "submission-claim.json").exists()


@pytest.mark.parametrize("accepted", [0, 1])
def test_a_missing_sbatch_withdraws_the_pointer_only_if_nothing_ran_before_it(tmp_path, monkeypatch, accepted):
    workflow, _bundle, plan = _prepared(tmp_path)
    _without_ownership(workflow)
    calls = []

    def run(argv, **kwargs):
        calls.append(argv)
        if len(calls) > accepted:
            raise FileNotFoundError("sbatch")
        return subprocess.CompletedProcess(argv, 0, stdout="101\n", stderr="")

    monkeypatch.setattr("shinobi.offload.slurm.subprocess.run", run)
    with pytest.raises(FileNotFoundError):
        submit_worker_slurm(workflow)
    assert _pointer(tmp_path, plan).is_file() is bool(accepted)
    assert (workflow.submission_dir / "submission-claim.json").exists() is bool(accepted)


@pytest.mark.parametrize("stage", ["publication", "ownership"])
def test_the_claim_outlives_the_pointer_it_guards_while_both_are_withdrawn(tmp_path, monkeypatch, stage):
    """Without the claim a concurrent retry could publish its own pointer at
    the same path, which this call would then delete.
    """
    import shinobi.storage as storage

    workflow, _bundle, plan = _prepared(tmp_path)
    pointer = _pointer(tmp_path, plan)
    claim = workflow.submission_dir / "submission-claim.json"

    def fail(*args, **kwargs):
        raise OSError("down")

    if stage == "publication":
        monkeypatch.setattr(storage, "publish_new_file", fail)
    else:
        monkeypatch.setattr("shinobi.ownership.acquire_workspace", fail)
    real = Path.unlink
    guarded = []

    def unlink(self, *args, **kwargs):
        if self == pointer:
            guarded.append(claim.exists())
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", unlink)
    with pytest.raises((OSError, OffloadCompileError)):
        submit_worker_slurm(workflow)
    assert guarded == [True]
    assert not claim.exists() and not pointer.exists()


@pytest.mark.skipif(os.geteuid() == 0, reason="root can read everything")
def test_a_workspace_below_an_unreadable_directory_can_still_submit(tmp_path, monkeypatch):
    """The submissions live elsewhere, so nothing needs the workspace's
    ancestors to be readable, only searchable.
    """
    home = tmp_path / "home"
    workspace = home / "ws"
    workspace.mkdir(parents=True)
    bundle = freeze_recipe(_recipe(), {}, config=AppConfig(), workspace=workspace)
    workflow = prepare_worker_slurm(bundle, submission_root=tmp_path / "subs", worker_python=Path(sys.executable))
    _calls, run = _sbatch(("101\n", "102\n", "199\n"))
    monkeypatch.setattr("shinobi.offload.slurm.subprocess.run", run)
    home.chmod(0o311)
    try:
        submit_worker_slurm(workflow)
        assert (workspace / ".shinobi" / workflow.submission_dir.name / "handle.json").is_file()
    finally:
        home.chmod(0o755)


@pytest.mark.parametrize(
    "override",
    [
        {"workflow_id": "00000000-0000-4000-8000-000000000000"},
        {"bundle_digest": "sha256:other"},
    ],
)
def test_a_foreign_finalization_is_unknown_without_asking_the_scheduler(tmp_path, monkeypatch, override):
    from shinobi.offload.tracking import UNKNOWN

    workflow, bundle, plan, handle = _status_case(tmp_path, monkeypatch)
    (workflow.submission_dir / "finalization.json").write_text(_finalization(bundle, plan, **override).model_dump_json())
    _scheduler(monkeypatch, None)
    state = _observe(tmp_path, plan, handle)
    assert state.state == UNKNOWN
    assert f"does not belong to workflow {plan.workflow_id}" in state.detail


@pytest.mark.parametrize("content", ["", "{", "[]", '{"schema_version": 1}'])
def test_a_malformed_finalization_is_unknown(tmp_path, monkeypatch, content):
    from shinobi.offload.tracking import UNKNOWN

    workflow, _bundle, plan, handle = _status_case(tmp_path, monkeypatch)
    (workflow.submission_dir / "finalization.json").write_text(content)
    _scheduler(monkeypatch, None)
    assert _observe(tmp_path, plan, handle).state == UNKNOWN


def _job(plan, bundle, index, **override):
    attempt = plan.attempts[index]
    fields = {"workflow_id": plan.workflow_id, "bundle_digest": bundle.digest, "step_path": attempt.step_path, "attempt_id": attempt.attempt_id, "job_id": str(300 + index)}
    return SubmittedJob(**{**fields, **override}).model_dump_json()


@pytest.mark.parametrize(
    ("override", "reason"),
    [
        ({"workflow_id": "00000000-0000-4000-8000-000000000000"}, "does not belong"),
        ({"bundle_digest": "sha256:other"}, "does not belong"),
        ({"step_path": "write"}, "duplicate"),
        ({"step_path": "nope"}, "unplanned"),
        ({"attempt_id": "00000000-0000-4000-8000-000000000000"}, "wrong planned attempt"),
        ({"job_id": "1,2"}, "Slurm job id"),
        ({"job_id": "--format=%x"}, "Slurm job id"),
    ],
)
def test_a_forged_job_record_is_unknown_and_runs_no_command(tmp_path, monkeypatch, override, reason):
    from shinobi.offload.tracking import UNKNOWN

    workflow, bundle, plan, handle = _status_case(tmp_path, monkeypatch)
    (workflow.submission_dir / "jobs" / "0009.json").write_text(_job(plan, bundle, 1, **override))
    (workflow.submission_dir / "jobs" / "0001.json").unlink()

    def no_command(*args, **kwargs):
        raise AssertionError("no subprocess may run for a forged record")

    monkeypatch.setattr(subprocess, "run", no_command)
    state = _observe(tmp_path, plan, handle)
    assert state.state == UNKNOWN
    assert reason in state.detail


def test_a_forged_finalizer_record_is_unknown(tmp_path, monkeypatch):
    from shinobi.offload.tracking import UNKNOWN

    workflow, bundle, plan, handle = _status_case(tmp_path, monkeypatch, finalizer=False)
    (workflow.submission_dir / "finalizer-job.json").write_text(SubmittedFinalizer(workflow_id=plan.workflow_id, bundle_digest=bundle.digest, job_id="-1").model_dump_json())
    _scheduler(monkeypatch, None)
    assert _observe(tmp_path, plan, handle).state == UNKNOWN


def test_hostile_handles_are_unknown_and_never_raise(tmp_path, monkeypatch):
    import shutil

    from shinobi.offload.tracking import UNKNOWN

    workflow, _bundle, plan, handle = _status_case(tmp_path, monkeypatch)
    _scheduler(monkeypatch, None)
    other = "00000000-0000-4000-8000-000000000000"
    copied = workflow.submission_dir.parent / other
    shutil.copytree(workflow.submission_dir, copied)
    cases = [
        ({**handle, "submission": 5}, {}),
        ({**handle, "submission": None}, {}),
        ({**handle, "submission": "runs/" + str(plan.workflow_id)}, {}),
        ({**handle, "submission": str(workflow.submission_dir.parent)}, {}),
        ({**handle, "submission": str(workflow.submission_dir) + "\x00"}, {}),
        ({**handle, "workflow_id": other}, {}),
        (handle, {"workflow_id": other}),
        ({**handle, "workflow_id": other, "submission": str(copied)}, {}),
        ({**handle, "submission": str(workflow.submission_dir.parent / "11111111-0000-4000-8000-000000000000")}, {}),
    ]
    for case, kwargs in cases:
        state = _observe(tmp_path, plan, case, **kwargs)
        assert state.state == UNKNOWN, case
        assert state.detail, case


def test_an_interrupted_submitter_leaves_an_incomplete_unknown_submission(tmp_path, monkeypatch):
    from shinobi.offload.tracking import UNKNOWN, find

    class Killed(BaseException):
        pass

    workflow, _bundle, plan = _prepared(tmp_path)
    calls = []

    def run(argv, **kwargs):
        calls.append(argv)
        if len(calls) == 2:
            raise Killed
        return subprocess.CompletedProcess(argv, 0, stdout="101\n", stderr="")

    monkeypatch.setattr("shinobi.offload.slurm.subprocess.run", run)
    with pytest.raises(Killed):
        submit_worker_slurm(workflow)
    assert not (workflow.submission_dir / "handle.json").exists()
    launch = find(f"wf:{str(plan.workflow_id)[:8]}", tmp_path)

    def forbidden(*args, **kwargs):
        raise AssertionError("status must never finalize or release ownership")

    monkeypatch.setattr("shinobi.offload.worker.finalize_submission", forbidden)
    monkeypatch.setattr("shinobi.ownership.release_workspace", forbidden)
    _scheduler(monkeypatch, {"write": "COMPLETED"})
    state = _observe(tmp_path, plan, launch.handle, workflow_id=launch.workflow_id)
    assert state.state == UNKNOWN
    assert "incomplete submission: 1 of 2" in state.detail
    assert "may still be submitting" in state.detail
    assert f"stimela-ninja workspace release --workdir {plan.ownership_workspace} --workflow-id {plan.workflow_id} --force" in state.detail


def test_a_submission_from_before_pointers_resolves_by_path(tmp_path, monkeypatch):
    from shinobi.offload.tracking import RUNNING, find, probe

    workflow, _bundle, plan, _handle = _status_case(tmp_path, monkeypatch)
    write_new(
        workflow.submission_dir / "handle.json",
        WorkerHandleRecord(recipe="worker-pipe", submission=str(workflow.submission_dir), jobs={"write": "100", "copy": "101"}, finalizer="199"),
    )
    _scheduler(monkeypatch, {"write": "RUNNING", "copy": "PENDING", "finalizer": "PENDING"})
    for ref in (str(workflow.submission_dir), str(workflow.submission_dir / "handle.json")):
        launch = find(ref)
        assert launch.workflow_id == str(plan.workflow_id)
        assert probe(launch).state == RUNNING


def test_follow_worker_reads_exact_logs_and_never_opens_a_hostile_step_name(tmp_path, monkeypatch):
    from shinobi.offload.worker import follow_worker

    workflow, _bundle, plan, handle = _status_case(tmp_path, monkeypatch)
    directory = workflow.submission_dir
    logs = directory / "logs"
    logs.mkdir(exist_ok=True)
    (logs / "write.out").write_text("w1\nw2\n")
    (logs / "finalize.err").write_text("f\n")
    (logs / "stray.out").write_text("never\n")
    (directory / "escape.out").write_text("escaped\n")
    data = plan.model_dump(mode="json")
    data["attempts"] = [*data["attempts"], {"step_path": "../escape", "attempt_id": "00000000-0000-4000-8000-000000000001"}]
    (directory / "execution.json").write_text(json.dumps(data))
    opened = []
    real_open = os.open

    def spy(path, *args, **kwargs):
        opened.append(str(path))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", spy)
    lines = list(follow_worker(handle, lines=10, wait=False))
    assert lines == ["[write.out] w1", "[write.out] w2", "[finalize.err] f"]
    assert not any("escape" in path or "stray" in path for path in opened)
    assert {Path(path).name for path in opened if Path(path).parent == logs} == {"write.out", "write.err", "copy.out", "copy.err", "finalize.out", "finalize.err"}


# --- the Slurm route, pinned byte for byte ------------------------------


_PINNED_SBATCH = """\
$ sbatch --parsable
#!/bin/bash
#SBATCH --job-name=produce
#SBATCH --chdir=<workspace>
#SBATCH --output=<submission>/logs/produce.out
#SBATCH --error=<submission>/logs/produce.err
#SBATCH --partition=work
#SBATCH --kill-on-invalid-dep=yes

env PYTHONPATH=<submission>/worker-src <python> -m shinobi.offload.worker run --submission <submission> --step produce --attempt-id <attempt produce>

$ sbatch --parsable --dependency=afterok:101
#!/bin/bash
#SBATCH --job-name=mutate
#SBATCH --chdir=<workspace>
#SBATCH --output=<submission>/logs/mutate.out
#SBATCH --error=<submission>/logs/mutate.err
#SBATCH --cpus-per-task=4
#SBATCH --mem=7630M
#SBATCH --partition=work
#SBATCH --kill-on-invalid-dep=yes

env PYTHONPATH=<submission>/worker-src <python> -m shinobi.offload.worker run --submission <submission> --step mutate --attempt-id <attempt mutate>

$ sbatch --parsable --dependency=afterok:101:102
#!/bin/bash
#SBATCH --job-name=read
#SBATCH --chdir=<workspace>
#SBATCH --output=<submission>/logs/read.out
#SBATCH --error=<submission>/logs/read.err
#SBATCH --partition=fast
#SBATCH --kill-on-invalid-dep=yes

env PYTHONPATH=<submission>/worker-src <python> -m shinobi.offload.worker run --submission <submission> --step read --attempt-id <attempt read>

$ sbatch --parsable --dependency=afterany:101:102:103
#!/bin/bash
#SBATCH --job-name=pinned.finalize
#SBATCH --chdir=<workspace>
#SBATCH --output=<submission>/logs/finalize.out
#SBATCH --error=<submission>/logs/finalize.err
#SBATCH --partition=work
#SBATCH --kill-on-invalid-dep=yes

env PYTHONPATH=<submission>/worker-src <python> -m shinobi.offload.worker finalize --submission <submission>
"""

_PINNED_EXECUTION = """\
{
  "schema_version": 1,
  "workflow_id": "<workflow>",
  "bundle_digest": "<bundle digest>",
  "worker": {
    "python": "<python>",
    "source": "<submission>/worker-src",
    "source_digest": "<source digest>",
    "shinobi_version": "<version>",
    "python_version": "<python version>",
    "platform": "<platform>",
    "distributions_digest": "<distributions digest>"
  },
  "attempts": [
    {
      "step_path": "mutate",
      "attempt_id": "<attempt mutate>"
    },
    {
      "step_path": "read",
      "attempt_id": "<attempt read>"
    },
    {
      "step_path": "produce",
      "attempt_id": "<attempt produce>"
    }
  ],
  "ownership_required": true,
  "ownership_workspace": "<workspace>",
  "ownership_registry": "<registry>",
  "accesses": [
    {
      "path": "<workspace>/input.ms",
      "writes": true
    }
  ],
  "execution_blocked_reason": null,
  "dataset_lifecycle": null
}"""


def _pinned_recipe() -> Recipe:
    """One step declared before its producer, one ordering edge nothing but
    the in-place write implies, and one declared footprint."""

    class MSIn(BaseModel):
        ms: Path

    class MSOut(BaseModel):
        ms: Path | None = None

    class Empty(BaseModel):
        pass

    produce = Cab(name="produce", command="true", inputs_model=MSIn, outputs_model=MSOut)
    mutate = Cab(name="mutate", command="true", inputs_model=MSIn, outputs_model=MSOut, input_mutability={"ms": Mutability.MUTABLE}, resources=Resources(cpus=4, memory="8GB"))
    read = Cab(name="read", command="true", inputs_model=MSIn, outputs_model=Empty)
    return Recipe(
        name="pinned",
        inputs_model=MSIn,
        outputs_model=Empty,
        steps=[
            StepRef(name="mutate", step=mutate, wiring={"ms": OutputRef(step="produce", field="ms")}),
            StepRef(name="read", step=read, wiring={"ms": OutputRef(step="produce", field="ms")}),
            StepRef(name="produce", step=produce, wiring={"ms": InputRef(field="ms")}),
        ],
    )


def test_slurm_submission_is_byte_identical(tmp_path, monkeypatch):
    """Everything the Slurm route writes or hands to `sbatch`, against text
    recorded before another route shared its preparation and claim."""
    workflow = prepare_worker_slurm(
        freeze_recipe(_pinned_recipe(), {"ms": "input.ms"}, config=AppConfig(), workspace=tmp_path),
        submission_root=tmp_path / "runs",
        worker_python=Path(sys.executable),
        sbatch_opts={"partition": "work"},
        step_sbatch_opts={"read": {"partition": "fast"}},
    )
    directory = workflow.submission_dir
    plan = ExecutionPlan.model_validate_json((directory / "execution.json").read_text())
    tokens = {
        str(directory): "<submission>",
        str(tmp_path): "<workspace>",
        str(plan.workflow_id): "<workflow>",
        **{str(attempt.attempt_id): f"<attempt {attempt.step_path}>" for attempt in plan.attempts},
        plan.worker.python: "<python>",
        plan.worker.source_digest: "<source digest>",
        f'"distributions_digest": {json.dumps(plan.worker.distributions_digest)}': '"distributions_digest": "<distributions digest>"',
        plan.worker.platform: "<platform>",
        f'"shinobi_version": "{plan.worker.shinobi_version}"': '"shinobi_version": "<version>"',
        f'"python_version": "{plan.worker.python_version}"': '"python_version": "<python version>"',
        plan.bundle_digest: "<bundle digest>",
        plan.ownership_registry: "<registry>",
    }

    def neutral(text: str) -> str:
        for value, token in tokens.items():
            text = text.replace(value, token)
        return text

    sent = []
    ids = iter(("101\n", "102\n", "103\n", "199\n"))

    def sbatch(argv, **kwargs):
        sent.append("$ " + neutral(" ".join(argv[:-1])) + "\n" + neutral(Path(argv[-1]).read_text()))
        return subprocess.CompletedProcess(argv, 0, stdout=next(ids), stderr="")

    monkeypatch.setattr("shinobi.offload.slurm.subprocess.run", sbatch)
    submit_worker_slurm(workflow)
    assert "\n".join(sent) == _PINNED_SBATCH
    assert neutral((directory / "execution.json").read_text()) == _PINNED_EXECUTION
    assert json.loads(neutral(_pointer(tmp_path, plan).read_text())) | {"launched_at": 0} == {
        "schema_version": 1,
        "engine": "slurm-worker",
        "workflow_id": "<workflow>",
        "recipe": "pinned",
        "submission": "<submission>",
        "launched_at": 0,
        "jobs": {},
    }
    records = {str(path.relative_to(directory)) for path in directory.rglob("*") if path.is_file() and not path.is_relative_to(plan.worker.source)}
    assert records == {
        "bundle.json",
        "submission.json",
        "execution.json",
        "submission-claim.json",
        "ownership.json",
        "jobs/0000.json",
        "jobs/0001.json",
        "jobs/0002.json",
        "finalizer-job.json",
        "handle.json",
    }
    assert (directory / "logs").is_dir()


def _terminal_slurm_run(tmp_path, monkeypatch, *, records: int):
    """Every step committed, `records` of the two jobs recorded, and Slurm
    reporting each one complete to its own finalizer."""
    workflow, bundle, plan = _prepared(tmp_path)
    directory = workflow.submission_dir
    acquire_worker_ownership(directory, plan)
    for attempt in plan.attempts:
        assert _execute_step_impl(directory, attempt.step_path, attempt.attempt_id) == 0
    for index, attempt in enumerate(plan.attempts[:records]):
        write_new(
            directory / "jobs" / f"{index:04d}.json",
            SubmittedJob(workflow_id=plan.workflow_id, bundle_digest=bundle.digest, step_path=attempt.step_path, attempt_id=attempt.attempt_id, job_id=str(100 + index)),
        )
    write_new(directory / "finalizer-job.json", SubmittedFinalizer(workflow_id=plan.workflow_id, bundle_digest=bundle.digest, job_id="199"))
    monkeypatch.setenv("SLURM_JOB_ID", "199")
    monkeypatch.setattr("shinobi.offload.slurm.status_slurm", lambda jobs: dict.fromkeys(jobs, "COMPLETED"))
    return directory, plan


@pytest.mark.parametrize("records", [0, 1])
def test_slurm_finalization_never_settles_without_every_job_record(tmp_path, monkeypatch, records):
    directory, plan = _terminal_slurm_run(tmp_path, monkeypatch, records=records)
    assert not finalize_submission(directory).complete
    assert not (directory / "finalization.json").exists()
    assert inspect_workspace(Path(plan.ownership_workspace)).workflow_id == str(plan.workflow_id)


@pytest.mark.parametrize("phase", ["requeue", "publication-error"])
def test_slurm_finalization_never_settles_beside_a_diagnostic(tmp_path, monkeypatch, phase):
    directory, plan = _terminal_slurm_run(tmp_path, monkeypatch, records=2)
    attempt = plan.attempts[0]
    failure = AttemptRecord(
        workflow_id=plan.workflow_id, attempt_id=attempt.attempt_id, step_path=attempt.step_path, bundle_digest=plan.bundle_digest, state="failed", error="duplicate"
    )
    diagnostic = write_new(directory / "attempts" / str(attempt.attempt_id) / f"{phase}.json", failure)
    assert not finalize_submission(directory).complete
    assert not (directory / "finalization.json").exists()
    assert inspect_workspace(Path(plan.ownership_workspace)).workflow_id == str(plan.workflow_id)

    diagnostic.unlink()  # the diagnostic alone held it back
    assert finalize_submission(directory).complete
    assert inspect_workspace(Path(plan.ownership_workspace)) is None
