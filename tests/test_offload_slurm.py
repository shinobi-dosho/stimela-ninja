import subprocess
from pathlib import Path

import pytest
from pydantic import BaseModel

from shinobi.exceptions import BackendError
from shinobi.graph import RecipeNotOffloadableError
from shinobi.offload import OffloadCompileError, compile_slurm, status_slurm, submit_slurm
from shinobi.backends.slurm_script import slurm_state_name
from shinobi.offload.slurm import MutationOrder, query_job_states
from shinobi.resources import Resources
from shinobi.steps.schema import Cab, InputRef, Mutability, OutputRef, ParamMeta, Recipe, Scope, StepRef, path_accesses


class RecipeIn(BaseModel):
    ms: Path = Path("data.ms")


class MakeIn(BaseModel):
    ms: Path  # the tool writes here; it's also the step's output (passthrough)


class MSOut(BaseModel):
    ms: Path | None = None


class UseIn(BaseModel):
    ms: Path | None = None


class OkOut(BaseModel):
    ok: bool = True


def _linear_recipe(make=None, use=None):
    make = make or Cab(name="make", command="mk", inputs_model=MakeIn, outputs_model=MSOut)
    use = use or Cab(name="use", command="use", inputs_model=UseIn, outputs_model=OkOut)
    return Recipe(
        name="pipe",
        inputs_model=RecipeIn,
        outputs_model=OkOut,
        steps=[
            StepRef(name="make", step=make, wiring={"ms": InputRef(field="ms")}),
            StepRef(name="use", step=use, wiring={"ms": OutputRef(step="make", field="ms")}),
        ],
        output_wiring={"ok": OutputRef(step="use", field="ok")},
    )


def test_compiles_to_topologically_ordered_dependency_chain():
    wf = compile_slurm(_linear_recipe(), {"ms": "/scratch/x.ms"}, workdir="/work", container_runtime=None)
    assert wf.recipe == "pipe"
    assert [j.name for j in wf.jobs] == ["make", "use"]
    assert wf.jobs[0].depends_on == []
    assert wf.jobs[1].depends_on == ["make"]


def test_forward_reference_compiles_in_stable_topological_order():
    recipe = _linear_recipe()
    recipe.steps.reverse()

    wf = compile_slurm(recipe, {"ms": "/scratch/x.ms"}, workdir="/work", container_runtime=None)

    assert [job.name for job in wf.jobs] == ["make", "use"]
    assert wf.jobs[1].depends_on == ["make"]


def test_inter_step_path_flows_through_statically():
    wf = compile_slurm(_linear_recipe(), {"ms": "/scratch/x.ms"}, workdir="/work", container_runtime=None)
    # make writes /scratch/x.ms; use must receive that same path, resolved at
    # compile time from make's same-named-input passthrough output.
    assert "mk --ms /scratch/x.ms" in wf.jobs[0].script
    assert "use --ms /scratch/x.ms" in wf.jobs[1].script


def test_script_has_sbatch_directives_and_logs():
    wf = compile_slurm(_linear_recipe(), {"ms": "/scratch/x.ms"}, workdir="/work", container_runtime=None)
    script = wf.jobs[0].script
    assert script.startswith("#!/bin/bash")
    assert "#SBATCH --job-name=make" in script
    assert "#SBATCH --chdir=/work" in script
    assert "#SBATCH --output=/work/.shinobi/pipe/make.out" in script


def test_log_dir_override_moves_job_logs_only():
    default = compile_slurm(_linear_recipe(), {"ms": "/scratch/x.ms"}, workdir="/work", container_runtime=None)
    launch = Path("/work/.shinobi/0123abcd-0000-4000-8000-000000000000")
    moved = compile_slurm(_linear_recipe(), {"ms": "/scratch/x.ms"}, workdir="/work", container_runtime=None, log_dir=launch)

    assert moved.log_dir == launch
    assert moved.recipe == default.recipe
    for before, after in zip(default.jobs, moved.jobs):
        assert f"#SBATCH --output={launch}/{after.name}.out" in after.script
        assert f"#SBATCH --error={launch}/{after.name}.err" in after.script
        # Everything else -- chdir, argv, dependencies -- is unchanged.
        assert after.script.replace(str(launch), "/work/.shinobi/pipe") == before.script
        assert after.depends_on == before.depends_on


def test_recipe_name_is_still_validated_with_a_log_dir_override():
    recipe = _linear_recipe()
    recipe.name = "bad name\n#SBATCH --account=stolen"
    with pytest.raises(OffloadCompileError, match="recipe name"):
        compile_slurm(recipe, {"ms": "/x.ms"}, workdir="/work", container_runtime=None, log_dir=Path("/work/.shinobi/0123abcd-0000-4000-8000-000000000000"))


def test_sbatch_opts_are_emitted():
    wf = compile_slurm(_linear_recipe(), {"ms": "/x.ms"}, workdir="/work", container_runtime=None, sbatch_opts={"partition": "gpu"})
    assert "#SBATCH --partition=gpu" in wf.jobs[0].script


def test_sbatch_option_value_cannot_inject_a_directive():
    with pytest.raises(OffloadCompileError, match="line break unsafe"):
        compile_slurm(
            _linear_recipe(),
            {"ms": "/x.ms"},
            workdir="/work",
            container_runtime=None,
            sbatch_opts={"partition": "gpu\n#SBATCH --account=stolen"},
        )


def test_container_image_is_wrapped_in_runtime():
    make = Cab(name="make", command="mk", inputs_model=MakeIn, outputs_model=MSOut, image="repo/img:1")
    wf = compile_slurm(_linear_recipe(make=make), {"ms": "/x.ms"}, workdir="/work", container_runtime="apptainer")
    assert "apptainer" in wf.jobs[0].script
    assert "repo/img:1" in wf.jobs[0].script


def test_non_offloadable_recipe_is_rejected():
    recipe = _linear_recipe()
    recipe.steps[1].func = lambda ctx: ctx.run()
    with pytest.raises(RecipeNotOffloadableError):
        compile_slurm(recipe, {"ms": "/x.ms"})


def test_unresolvable_inter_step_path_raises_compile_error():
    # make's output `ms` has no same-named input and no default -> can't be
    # statically resolved, so wiring it downstream is a hard compile error.
    class WhereIn(BaseModel):
        where: Path = Path("out.ms")

    class RequiredMSOut(BaseModel):
        ms: Path

    make = Cab(name="make", command="mk", inputs_model=WhereIn, outputs_model=RequiredMSOut)
    recipe = Recipe(
        name="pipe",
        inputs_model=RecipeIn,
        outputs_model=OkOut,
        steps=[
            StepRef(name="make", step=make, wiring={"where": InputRef(field="ms")}),
            StepRef(name="use", step=Cab(name="use", command="use", inputs_model=UseIn, outputs_model=OkOut), wiring={"ms": OutputRef(step="make", field="ms")}),
        ],
    )
    with pytest.raises(OffloadCompileError, match="isn't statically known"):
        compile_slurm(recipe, {"ms": "/x.ms"}, container_runtime=None)


def test_unsafe_cab_name_is_rejected():
    make = Cab(name="make\ninjected", command="mk", inputs_model=MakeIn, outputs_model=MSOut)
    with pytest.raises(OffloadCompileError, match="unsafe"):
        compile_slurm(_linear_recipe(make=make), {"ms": "/x.ms"}, container_runtime=None)


def test_diamond_dependencies_are_captured():
    a = Cab(name="a", command="a", inputs_model=MakeIn, outputs_model=MSOut)

    class SourceIn(BaseModel):
        source: Path | None = None

    class LeftOut(BaseModel):
        ms: Path = Path("/left.ms")

    class RightOut(BaseModel):
        ms: Path = Path("/right.ms")

    left = Cab(name="left", command="m", inputs_model=SourceIn, outputs_model=LeftOut)
    right = Cab(name="right", command="m", inputs_model=SourceIn, outputs_model=RightOut)

    class TwoIn(BaseModel):
        left: Path | None = None
        right: Path | None = None

    join = Cab(name="j", command="j", inputs_model=TwoIn, outputs_model=OkOut)
    recipe = Recipe(
        name="diamond",
        inputs_model=RecipeIn,
        outputs_model=OkOut,
        steps=[
            StepRef(name="a", step=a, wiring={"ms": InputRef(field="ms")}),
            StepRef(name="b", step=left, wiring={"source": OutputRef(step="a", field="ms")}),
            StepRef(name="c", step=right, wiring={"source": OutputRef(step="a", field="ms")}),
            StepRef(name="d", step=join, wiring={"left": OutputRef(step="b", field="ms"), "right": OutputRef(step="c", field="ms")}),
        ],
    )
    wf = compile_slurm(recipe, {"ms": "/x.ms"}, container_runtime=None)
    by_name = {j.name: j for j in wf.jobs}
    assert by_name["b"].depends_on == ["a"]
    assert by_name["c"].depends_on == ["a"]
    assert sorted(by_name["d"].depends_on) == ["b", "c"]


def test_status_slurm_ignores_batch_and_extern_rows(monkeypatch):
    """Regression test: `status_slurm` used to just take `lines[0]` from
    `sacct` output, assuming the bare job id row always comes first before
    any `.batch`/`.extern` sub-step rows -- unlike the blocking backend's
    `_wait`, which matches on the job id field explicitly. Now both share
    `sacct_job_fields`, so `status_slurm` is robust to row order too.
    """

    def fake_run(argv, **kwargs):
        assert argv[:2] == ["sacct", "-j"]
        # deliberately out of order: sub-step rows before the bare job row
        out = "42.extern|RUNNING\n42.batch|RUNNING\n42|COMPLETED\n"
        return subprocess.CompletedProcess(argv, 0, stdout=out, stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert status_slurm({"step": "42"}) == {"step": "COMPLETED"}


def test_status_slurm_reports_unknown_for_missing_job(monkeypatch):
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda argv, **kwargs: subprocess.CompletedProcess(argv, 0, stdout="", stderr=""),
    )
    assert status_slurm({"step": "42"}) == {"step": "UNKNOWN"}


def _scheduler(monkeypatch, *, sacct=None, squeue=None):
    """Fake sacct/squeue. Each is (returncode, stdout), an exception to
    raise, or None to fail the test if that command runs.
    """
    calls = []

    def fake_run(argv, **kwargs):
        calls.append(argv)
        answer = {"sacct": sacct, "squeue": squeue}[argv[0]]
        if answer is None:
            raise AssertionError(f"{argv[0]} must not run")
        if isinstance(answer, BaseException):
            raise answer
        code, out = answer
        return subprocess.CompletedProcess(argv, code, stdout=out, stderr="" if code == 0 else f"{argv[0]} broke")

    monkeypatch.setattr(subprocess, "run", fake_run)
    return calls


def test_query_job_states_asks_sacct_once_for_every_job(monkeypatch):
    calls = _scheduler(monkeypatch, sacct=(0, "1|COMPLETED\n1.batch|COMPLETED\n2.extern|RUNNING\n2|RUNNING\n3|CANCELLED by 1000\n"))
    assert query_job_states({"a": "1", "b": "2", "c": "3", "again": "1"}) == {"a": "COMPLETED", "b": "RUNNING", "c": "CANCELLED by 1000", "again": "COMPLETED"}
    assert calls == [["sacct", "-j", "1,2,3", "--format=JobID,State", "--noheader", "--parsable2"]]


def test_query_job_states_asks_squeue_only_for_jobs_accounting_lacks(monkeypatch):
    calls = _scheduler(monkeypatch, sacct=(0, "1|COMPLETED\n"), squeue=(0, "2|PENDING\n"))
    assert query_job_states({"a": "1", "b": "2", "c": "3"}) == {"a": "COMPLETED", "b": "PENDING", "c": "UNKNOWN"}
    assert calls[1] == ["squeue", "--jobs", "2,3", "--noheader", "--format=%i|%T"]


def test_query_job_states_reads_an_array_task_row_as_the_job_being_queued(monkeypatch):
    _scheduler(monkeypatch, sacct=(0, ""), squeue=(0, "70_1|RUNNING\n71_[2-4]|PENDING\n"))
    assert query_job_states({"a": "70", "b": "71", "c": "7"}) == {"a": "RUNNING", "b": "PENDING", "c": "UNKNOWN"}


def test_query_job_states_falls_back_to_squeue_when_sacct_fails(monkeypatch):
    calls = _scheduler(monkeypatch, sacct=(1, ""), squeue=(0, "5|RUNNING\n"))
    assert query_job_states({"a": "5", "b": "6"}) == {"a": "RUNNING", "b": "UNKNOWN"}
    assert calls[1][:3] == ["squeue", "--jobs", "5,6"]
    _scheduler(monkeypatch, sacct=FileNotFoundError("sacct"), squeue=(0, "5|RUNNING\n"))
    assert query_job_states({"a": "5"}) == {"a": "RUNNING"}


def test_query_job_states_leaves_unknown_when_only_squeue_fails(monkeypatch):
    _scheduler(monkeypatch, sacct=(0, "1|COMPLETED\n"), squeue=(1, ""))
    assert query_job_states({"a": "1", "b": "2"}) == {"a": "COMPLETED", "b": "UNKNOWN"}


def test_query_job_states_uses_rows_squeue_printed_before_failing(monkeypatch):
    _scheduler(monkeypatch, sacct=(0, "1|COMPLETED\n"), squeue=(1, "2|RUNNING\n"))
    assert query_job_states({"a": "1", "b": "2", "c": "3"}) == {"a": "COMPLETED", "b": "RUNNING", "c": "UNKNOWN"}
    _scheduler(monkeypatch, sacct=(1, ""), squeue=(1, "2|RUNNING\n"))
    assert query_job_states({"b": "2", "c": "3"}) == {"b": "RUNNING", "c": "UNKNOWN"}


@pytest.mark.parametrize("squeue", [(1, ""), (1, "99|RUNNING\n"), FileNotFoundError("squeue")])
def test_query_job_states_raises_when_neither_command_answers(monkeypatch, squeue):
    _scheduler(monkeypatch, sacct=(1, ""), squeue=squeue)
    with pytest.raises(BackendError, match="could not query Slurm"):
        query_job_states({"a": "1"})


@pytest.mark.parametrize("job_id", ["", "1,2", "-j", "1 ", "1\n", "x", "1.batch", "1_2", 7, None])
def test_query_job_states_refuses_a_bad_id_before_any_command(monkeypatch, job_id):
    _scheduler(monkeypatch)
    with pytest.raises(ValueError, match="not Slurm job ids"):
        query_job_states({"ok": "1", "bad": job_id})


def test_query_job_states_of_nothing_runs_nothing(monkeypatch):
    _scheduler(monkeypatch)
    assert query_job_states({}) == {}


# Terminality is what finalization and ownership release depend on; moving
# the state vocabulary into one shared module must not change it for any state.
_TERMINALITY = {
    "PENDING": False,
    "RUNNING": False,
    "CONFIGURING": False,
    "COMPLETING": False,
    "REQUEUED": False,
    "REQUEUED+": False,
    "RESIZING": False,
    "SUSPENDED": False,
    "STOPPED": False,
    "REQUEUE_HOLD": False,
    "REQUEUE_FED": False,
    "RESV_DEL_HOLD": False,
    "SIGNALING": False,
    "STAGE_OUT": False,
    "UNKNOWN": False,
    "": False,
    "SOMETHING_NEW": False,
    "COMPLETED": True,
    "CANCELLED": True,
    "CANCELLED by 1000": True,
    "cancelled+": True,
    "FAILED": True,
    "TIMEOUT": True,
    "NODE_FAIL": True,
    "OUT_OF_MEMORY": True,
    "PREEMPTED": True,
    "BOOT_FAIL": True,
    "DEADLINE": True,
    "REVOKED": True,
    "SPECIAL_EXIT": True,
}


@pytest.mark.parametrize(("state", "terminal"), sorted(_TERMINALITY.items()))
def test_scheduler_attempt_state_terminality_is_unchanged(state, terminal):
    from shinobi.offload.worker import _scheduler_attempt_state

    outcome, is_terminal = _scheduler_attempt_state(state)
    assert is_terminal is terminal
    if not terminal:
        # Squeue-only states are now recognised as running; only unrecognised text stays unknown.
        expected = "unknown" if state in ("UNKNOWN", "", "SOMETHING_NEW") else "running"
        assert outcome == expected


def test_slurm_state_name_normalises_like_the_worker_always_did():
    assert slurm_state_name(" cancelled by 1000 ") == "CANCELLED"
    assert slurm_state_name("REQUEUED+") == "REQUEUED"
    assert slurm_state_name("") == "UNKNOWN"
    assert slurm_state_name("+") == "UNKNOWN"


def _find_script_dir(workdir: Path) -> Path | None:
    matches = list(workdir.glob("shinobi-slurm-*"))
    return matches[0] if matches else None


def test_submit_slurm_removes_script_dir_on_success(tmp_path, monkeypatch):
    wf = compile_slurm(_linear_recipe(), {"ms": "/x.ms"}, workdir=str(tmp_path), container_runtime=None)

    def fake_run(argv, **kwargs):
        # the script file must exist and be readable at submission time,
        # exactly like a real sbatch invocation would need
        assert Path(argv[-1]).exists()
        return subprocess.CompletedProcess(argv, 0, stdout="99\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    submit_slurm(wf, workdir=str(tmp_path))
    assert _find_script_dir(tmp_path) is None


def test_submit_slurm_removes_script_dir_on_failure(tmp_path, monkeypatch):
    wf = compile_slurm(_linear_recipe(), {"ms": "/x.ms"}, workdir=str(tmp_path), container_runtime=None)

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda argv, **kwargs: subprocess.CompletedProcess(argv, 1, stdout="", stderr="boom"),
    )
    with pytest.raises(BackendError):
        submit_slurm(wf, workdir=str(tmp_path))
    assert _find_script_dir(tmp_path) is None


# --- unrolled loops (Recipe.add_loop) ------------------------------------


class CycleIn(BaseModel):
    ms: Path
    flag: Path


class CycleOut(BaseModel):
    ms: Path | None = None
    converged: Path | None = None


class AssessIn(BaseModel):
    ms: Path
    flag: Path


class FlagOut(BaseModel):
    flag: Path | None = None


def _loop_recipe(max_iter: int = 3) -> Recipe:
    work = Cab(name="work", command="wk", inputs_model=MakeIn, outputs_model=MSOut)
    assess = Cab(name="assess", command="as", inputs_model=AssessIn, outputs_model=FlagOut)
    body = Recipe(name="cycle", inputs_model=CycleIn, outputs_model=CycleOut)
    body.add_step("work", work, ms=InputRef(field="ms"))
    body.add_step("assess", assess, ms=OutputRef(step="work", field="ms"), flag=InputRef(field="flag"))
    body.set_output("ms", OutputRef(step="work", field="ms"))
    body.set_output("converged", OutputRef(step="assess", field="flag"))

    recipe = Recipe(name="loop", inputs_model=RecipeIn, outputs_model=OkOut)
    recipe.add_loop(
        "sc",
        body,
        max_iter=max_iter,
        until="converged",
        carry={"ms": "ms"},
        ms=InputRef(field="ms"),
        flag=Path("/scratch/converged.flag"),
    )
    return recipe


def test_loop_compiles_to_a_dependency_chain():
    wf = compile_slurm(_loop_recipe(), {"ms": "/scratch/x.ms"}, workdir="/work", container_runtime=None)
    assert [j.name for j in wf.jobs] == [
        "sc.1.work",
        "sc.1.assess",
        "sc.2.work",
        "sc.2.assess",
        "sc.3.work",
        "sc.3.assess",
    ]
    # The ordering edge onto the previous iteration's sentinel producer must
    # survive into afterok, or a later iteration could start before the
    # convergence it depends on had been decided.
    assert wf.jobs[2].depends_on == ["sc.1.work", "sc.1.assess"]


def test_loop_iterations_after_the_first_carry_a_sentinel_guard():
    wf = compile_slurm(_loop_recipe(), {"ms": "/scratch/x.ms"}, workdir="/work", container_runtime=None)
    assert "if [ -e /scratch/converged.flag ]; then" not in wf.jobs[0].script  # iteration 1 never skips
    for job in wf.jobs[2:]:
        assert "if [ -e /scratch/converged.flag ]; then" in job.script
        assert "  exit 0" in job.script


def test_loop_jobs_are_named_per_step_not_per_cab():
    """One cab backs six steps here; per-cab naming would point every
    iteration's --output at the same file.
    """
    wf = compile_slurm(_loop_recipe(), {"ms": "/scratch/x.ms"}, workdir="/work", container_runtime=None)
    names = [j.name for j in wf.jobs]
    assert len(set(names)) == len(names)
    assert "#SBATCH --job-name=sc.2.work" in wf.jobs[2].script
    assert "#SBATCH --output=/work/.shinobi/loop/sc.2.work.out" in wf.jobs[2].script


def test_identity_carried_paths_need_no_link_on_skip():
    """A path carried unchanged resolves to the same string every iteration,
    so a skipped job has nothing to materialise -- the guard is a bare exit.
    """
    wf = compile_slurm(_loop_recipe(), {"ms": "/scratch/x.ms"}, workdir="/work", container_runtime=None)
    assert "ln -sfn" not in wf.jobs[2].script


class ImageIn(BaseModel):
    ms: Path
    cycle: int = 1


class ImageOut(BaseModel):
    image: Path | None = None


def test_per_cycle_implicit_output_naming_resolves_statically():
    """The shared static-output resolver sees each unrolled index value, so
    downstream jobs consume the exact per-cycle implicit output path.
    """
    work = Cab(name="work", command="wk", inputs_model=MakeIn, outputs_model=MSOut)
    image = Cab(
        name="image",
        command="im",
        inputs_model=ImageIn,
        outputs_model=ImageOut,
        field_meta={"image": ParamMeta(implicit="/scratch/img-cycle{cycle}.fits")},
    )
    assess = Cab(name="assess", command="as", inputs_model=AssessIn, outputs_model=FlagOut)

    class CycleImgIn(BaseModel):
        ms: Path
        flag: Path
        cycle: int = 1

    class CycleImgOut(BaseModel):
        ms: Path | None = None
        image: Path | None = None
        converged: Path | None = None

    body = Recipe(name="cycle", inputs_model=CycleImgIn, outputs_model=CycleImgOut)
    body.add_step("work", work, ms=InputRef(field="ms"))
    body.add_step("image", image, ms=OutputRef(step="work", field="ms"), cycle=InputRef(field="cycle"))
    body.add_step("assess", assess, ms=OutputRef(step="work", field="ms"), flag=InputRef(field="flag"))
    body.set_output("ms", OutputRef(step="work", field="ms"))
    body.set_output("image", OutputRef(step="image", field="image"))
    body.set_output("converged", OutputRef(step="assess", field="flag"))

    recipe = Recipe(name="loop", inputs_model=RecipeIn, outputs_model=OkOut)
    recipe.add_loop(
        "sc",
        body,
        max_iter=3,
        until="converged",
        carry={"ms": "ms"},
        index_input="cycle",
        ms=InputRef(field="ms"),
        flag=Path("/scratch/f"),
    )
    recipe.add_step("pub", Cab(name="pub", command="pb", inputs_model=ImageOut, outputs_model=OkOut), image=OutputRef(step="sc.3.image", field="image"))

    workflow = compile_slurm(recipe, {"ms": "/scratch/x.ms"}, workdir="/work", container_runtime=None)
    publish = next(job for job in workflow.jobs if job.name == "pub")
    assert "pb --image /scratch/img-cycle3.fits" in publish.script
    assert publish.depends_on == ["sc.3.image"]


def test_index_input_varies_per_iteration_locally():
    """`index_input` binds the 1-based cycle number, so a body can name its
    outputs per cycle when running locally (where `_fill_outputs` resolves
    implicit templates against real inputs).
    """
    work = Cab(name="work", command="wk", inputs_model=MakeIn, outputs_model=MSOut)
    image = Cab(name="image", command="im", inputs_model=ImageIn, outputs_model=ImageOut)
    assess = Cab(name="assess", command="as", inputs_model=AssessIn, outputs_model=FlagOut)

    class CycleImgIn(BaseModel):
        ms: Path
        flag: Path
        cycle: int = 1

    class CycleImgOut(BaseModel):
        ms: Path | None = None
        converged: Path | None = None

    body = Recipe(name="cycle", inputs_model=CycleImgIn, outputs_model=CycleImgOut)
    body.add_step("work", work, ms=InputRef(field="ms"))
    body.add_step("image", image, ms=OutputRef(step="work", field="ms"), cycle=InputRef(field="cycle"))
    body.add_step("assess", assess, ms=OutputRef(step="work", field="ms"), flag=InputRef(field="flag"))
    body.set_output("ms", OutputRef(step="work", field="ms"))
    body.set_output("converged", OutputRef(step="assess", field="flag"))

    recipe = Recipe(name="loop", inputs_model=RecipeIn, outputs_model=OkOut)
    recipe.add_loop("sc", body, max_iter=3, until="converged", carry={"ms": "ms"}, index_input="cycle", ms=InputRef(field="ms"), flag=Path("/scratch/f"))

    by_name = {ref.name: ref for ref in recipe.steps}
    assert by_name["sc.1.image"].params["cycle"] == 1
    assert by_name["sc.3.image"].params["cycle"] == 3


# -- declared resource limits --


def test_compiled_jobs_carry_per_step_resource_directives():
    """`compile_slurm` passes one workflow-global `sbatch_opts` to every job,
    so per-step allocation has to come from each step's own declaration.
    """
    make = Cab(name="make", command="mk", inputs_model=MakeIn, outputs_model=MSOut, resources=Resources(cpus=8, memory="32GiB"))
    use = Cab(name="use", command="use", inputs_model=UseIn, outputs_model=OkOut)
    wf = compile_slurm(_linear_recipe(make=make, use=use), {"ms": "/scratch/x.ms"}, workdir="/work", container_runtime=None)
    scripts = {job.name: job.script for job in wf.jobs}
    assert "#SBATCH --cpus-per-task=8" in scripts["make"]
    assert f"#SBATCH --mem={32 * 1024}M" in scripts["make"]
    # the undeclared step gets no directives of its own
    assert "--cpus-per-task" not in scripts["use"]
    assert "--mem=" not in scripts["use"]


def test_compiled_container_job_exports_thread_env(no_thread_env):
    make = Cab(name="make", command="mk", inputs_model=MakeIn, outputs_model=MSOut, image="repo/img:1", resources=Resources(cpus=4))
    wf = compile_slurm(_linear_recipe(make=make), {"ms": "/scratch/x.ms"}, workdir="/work", container_runtime="apptainer")
    scripts = {job.name: job.script for job in wf.jobs}
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        assert f"--env {var}=4" in scripts["make"]
    # nothing declared, nothing exported
    assert "OMP_NUM_THREADS" not in scripts["use"]


def test_compile_slurm_takes_the_callers_execution_settings(no_thread_env):
    from shinobi.config import ExecutionConfig

    make = Cab(name="make", command="mk", inputs_model=MakeIn, outputs_model=MSOut, image="repo/img:1", resources=Resources(cpus=4))
    wf = compile_slurm(_linear_recipe(make=make), {"ms": "/scratch/x.ms"}, workdir="/work", container_runtime="apptainer", execution=ExecutionConfig(limit_threads=False))
    script = next(job.script for job in wf.jobs if job.name == "make")
    assert "--cpus 4" in script
    assert "OMP_NUM_THREADS" not in script


def test_workflow_sbatch_opts_win_over_a_step_declaration():
    make = Cab(name="make", command="mk", inputs_model=MakeIn, outputs_model=MSOut, resources=Resources(memory="32GiB"))
    wf = compile_slurm(
        _linear_recipe(make=make),
        {"ms": "/scratch/x.ms"},
        workdir="/work",
        container_runtime=None,
        sbatch_opts={"mem": "100G"},
    )
    script = next(job.script for job in wf.jobs if job.name == "make")
    assert "#SBATCH --mem=100G" in script
    assert f"--mem={32 * 1024}M" not in script


# ---------------------------------------------------------------------------
# In-place mutation ordering
#
# The caracal-shaped case: several steps take the *same* MS as a plain input
# and rewrite it. Nothing wires them together, so the declared graph sees
# independent steps -- locally the default `max_workers: 1` hides that behind
# declaration order, but handed to Slurm as an unordered DAG it is data
# corruption. These cover the edges the compiler derives from resolved paths.
# ---------------------------------------------------------------------------


class MSIn(BaseModel):
    ms: Path


class ImgIn(BaseModel):
    ms: Path
    prefix: str = "img"


def _mutator(name: str, model=MSIn) -> Cab:
    """A cab that rewrites its `ms` input in place (flag/gaincal/applycal)."""
    return Cab(
        name=name,
        command=name,
        inputs_model=model,
        outputs_model=OkOut,
        input_mutability={"ms": Mutability.MUTABLE},
    )


def _reader(name: str, model=MSIn) -> Cab:
    """A cab that only reads its `ms` input (wsclean)."""
    return Cab(name=name, command=name, inputs_model=model, outputs_model=OkOut)


def _steps_recipe(*steps: StepRef) -> Recipe:
    return Recipe(name="pipe", inputs_model=RecipeIn, outputs_model=OkOut, steps=list(steps))


def _deps(wf) -> dict[str, list[str]]:
    return {job.name: job.depends_on for job in wf.jobs}


def test_steps_mutating_one_ms_are_serialized_in_declaration_order():
    """flag -> gaincal -> applycal, all rewriting the same MS in place, with
    no wiring between them at all.
    """
    recipe = _steps_recipe(
        StepRef(name="flag", step=_mutator("flag"), wiring={"ms": InputRef(field="ms")}),
        StepRef(name="gaincal", step=_mutator("gaincal"), wiring={"ms": InputRef(field="ms")}),
        StepRef(name="applycal", step=_mutator("applycal"), wiring={"ms": InputRef(field="ms")}),
    )
    wf = compile_slurm(recipe, {"ms": "/scratch/obs.ms"}, workdir="/work", container_runtime=None)

    # A chain, not a fan: minimal edges, not every pair.
    assert _deps(wf) == {"flag": [], "gaincal": ["flag"], "applycal": ["gaincal"]}


def test_a_reader_is_ordered_after_the_mutator_it_follows():
    """The finding that a mutator-vs-mutator-only rule would have missed:
    `applycal` rewrites CORRECTED_DATA, `wsclean` merely reads the MS. Only
    one side declares MUTABLE, and the edge is still required.
    """
    recipe = _steps_recipe(
        StepRef(name="applycal", step=_mutator("applycal"), wiring={"ms": InputRef(field="ms")}),
        StepRef(name="image", step=_reader("wsclean", ImgIn), wiring={"ms": InputRef(field="ms")}),
    )
    wf = compile_slurm(recipe, {"ms": "/scratch/obs.ms"}, workdir="/work", container_runtime=None)
    assert _deps(wf)["image"] == ["applycal"]


def test_a_mutator_is_ordered_after_readers_of_the_old_contents():
    """Write-after-read: the mutator must not rewrite the MS out from under
    a reader that is still running.
    """
    recipe = _steps_recipe(
        StepRef(name="image", step=_reader("wsclean", ImgIn), wiring={"ms": InputRef(field="ms")}),
        StepRef(name="applycal", step=_mutator("applycal"), wiring={"ms": InputRef(field="ms")}),
    )
    wf = compile_slurm(recipe, {"ms": "/scratch/obs.ms"}, workdir="/work", container_runtime=None)
    assert _deps(wf)["applycal"] == ["image"]


def test_two_readers_of_the_same_ms_stay_parallel():
    """Nothing mutates, so nothing needs ordering -- the whole point of
    offload is that independent work runs concurrently.
    """
    recipe = _steps_recipe(
        StepRef(name="imageA", step=_reader("wscleanA", ImgIn), wiring={"ms": InputRef(field="ms")}),
        StepRef(name="imageB", step=_reader("wscleanB", ImgIn), wiring={"ms": InputRef(field="ms")}),
    )
    wf = compile_slurm(recipe, {"ms": "/scratch/obs.ms"}, workdir="/work", container_runtime=None)
    assert _deps(wf) == {"imageA": [], "imageB": []}


def test_readers_between_two_mutators_all_gate_the_second():
    """A mutator waits for *every* reader since the last write, not just the
    most recent one.
    """
    recipe = _steps_recipe(
        StepRef(name="flag", step=_mutator("flag"), wiring={"ms": InputRef(field="ms")}),
        StepRef(name="imageA", step=_reader("wscleanA", ImgIn), wiring={"ms": InputRef(field="ms")}),
        StepRef(name="imageB", step=_reader("wscleanB", ImgIn), wiring={"ms": InputRef(field="ms")}),
        StepRef(name="applycal", step=_mutator("applycal"), wiring={"ms": InputRef(field="ms")}),
    )
    wf = compile_slurm(recipe, {"ms": "/scratch/obs.ms"}, workdir="/work", container_runtime=None)
    deps = _deps(wf)
    assert deps["imageA"] == ["flag"] and deps["imageB"] == ["flag"]
    assert deps["applycal"] == ["imageA", "imageB"]


def test_ordering_survives_different_spellings_of_the_same_path(tmp_path):
    """Syntactic source-matching would miss this: one step wires the MS from
    the recipe input, the next hard-codes an equal literal, and a third
    reaches it by a relative path. One file, three spellings.
    """
    ms = tmp_path / "obs.ms"
    ms.mkdir()
    recipe = _steps_recipe(
        StepRef(name="flag", step=_mutator("flag"), wiring={"ms": InputRef(field="ms")}),
        StepRef(name="gaincal", step=_mutator("gaincal"), params={"ms": str(ms)}),
        StepRef(name="applycal", step=_mutator("applycal"), params={"ms": f"{tmp_path}/./obs.ms"}),
    )
    wf = compile_slurm(recipe, {"ms": str(ms)}, workdir="/work", container_runtime=None)
    assert _deps(wf) == {"flag": [], "gaincal": ["flag"], "applycal": ["gaincal"]}


def test_ordering_covers_a_path_neither_step_mentions():
    """Both steps leave the field unset and take the cab schema's default,
    so there is no wiring and no param to compare -- only the resolved value.
    """

    class DefaultedIn(BaseModel):
        ms: Path = Path("/scratch/default.ms")

    recipe = _steps_recipe(
        StepRef(name="flag", step=_mutator("flag", DefaultedIn)),
        StepRef(name="gaincal", step=_mutator("gaincal", DefaultedIn)),
    )
    wf = compile_slurm(recipe, {"ms": "/scratch/unused.ms"}, workdir="/work", container_runtime=None)
    assert _deps(wf)["gaincal"] == ["flag"]


def test_ordering_covers_directory_containment():
    """An MS *is* a directory: a step rewriting `/scratch/obs.ms` and a step
    reading a table inside it touch the same data while comparing unequal.
    """

    class SubIn(BaseModel):
        ms: Path = Path("/scratch/obs.ms/CORRECTED")

    recipe = _steps_recipe(
        StepRef(name="applycal", step=_mutator("applycal"), wiring={"ms": InputRef(field="ms")}),
        StepRef(name="peek", step=_reader("peek", SubIn)),
    )
    wf = compile_slurm(recipe, {"ms": "/scratch/obs.ms"}, workdir="/work", container_runtime=None)
    assert _deps(wf)["peek"] == ["applycal"]


def test_ordering_covers_list_valued_inputs():
    """`gaintable=[a, b]` -- each element is a path the step touches."""

    class TablesIn(BaseModel):
        ms: Path
        gaintable: list[Path] = []

    recipe = _steps_recipe(
        StepRef(name="gaincal", step=_mutator("gaincal"), wiring={"ms": InputRef(field="ms")}),
        StepRef(
            name="applycal",
            step=_reader("applycal", TablesIn),
            params={"ms": "/scratch/other.ms", "gaintable": ["/scratch/obs.ms"]},
        ),
    )
    wf = compile_slurm(recipe, {"ms": "/scratch/obs.ms"}, workdir="/work", container_runtime=None)
    assert _deps(wf)["applycal"] == ["gaincal"]


def test_unrelated_paths_are_not_ordered():
    """The analysis must not serialize a whole recipe just because it uses
    MUTABLE anywhere -- two MSs are two MSs.
    """
    recipe = _steps_recipe(
        StepRef(name="flagA", step=_mutator("flagA"), params={"ms": "/scratch/a.ms"}),
        StepRef(name="flagB", step=_mutator("flagB"), params={"ms": "/scratch/b.ms"}),
    )
    wf = compile_slurm(recipe, {"ms": "/scratch/unused.ms"}, workdir="/work", container_runtime=None)
    assert _deps(wf) == {"flagA": [], "flagB": []}


def test_same_named_path_input_and_output_declares_a_mutation():
    """The schema's other in-place spelling must feed ordering too.

    A pystep uses this shape naturally and keeps Python's default IMMUTABLE
    object policy; that policy says nothing about writes through a Path.
    """
    rewrite = Cab(name="rewrite", command="rewrite", inputs_model=MakeIn, outputs_model=MSOut)
    recipe = _steps_recipe(
        StepRef(name="rewrite", step=rewrite, params={"ms": "/scratch/obs.ms"}),
        StepRef(name="read", step=_reader("read"), params={"ms": "/scratch/obs.ms"}),
    )
    wf = compile_slurm(recipe, {"ms": "/scratch/unused.ms"}, workdir="/work", container_runtime=None)
    assert _deps(wf) == {"rewrite": [], "read": ["rewrite"]}


def test_statically_resolved_path_output_orders_an_unwired_reader():
    """Pin the pure-output leg independently of graph wiring and inputs."""

    class ProductOut(BaseModel):
        product: Path = Path("/scratch/product.ms")

    writer = Cab(name="make", command="make", inputs_model=OkOut, outputs_model=ProductOut)

    class ProductIn(BaseModel):
        product: Path

    reader = Cab(name="read", command="read", inputs_model=ProductIn, outputs_model=OkOut)
    recipe = _steps_recipe(
        StepRef(name="make", step=writer),
        StepRef(name="read", step=reader, params={"product": "/scratch/product.ms"}),
    )
    wf = compile_slurm(recipe, {"ms": "/scratch/unused.ms"}, workdir="/work", container_runtime=None)
    assert _deps(wf) == {"make": [], "read": ["make"]}


def test_pystep_write_path_is_a_filesystem_write_despite_immutable_input(tmp_path):
    """A bare Scope is how a pystep enters the frozen worker bundle.

    ``write_path`` declares filesystem access; the generated Scope's default
    IMMUTABLE setting only promises a copied Python object.
    """

    class WrittenPath(BaseModel):
        ms: Path

    writer = Scope(
        name="python-write",
        inputs_model=WrittenPath,
        outputs_model=OkOut,
        field_meta={"ms": ParamMeta(write_path=True)},
    )
    reader = _reader("read")
    order = MutationOrder(tmp_path)
    assert writer.mutability_of("ms") is Mutability.IMMUTABLE
    assert order.order_after("python-write", writer, {"ms": Path("obs.ms")}) == set()
    assert order.order_after("read", reader, {"ms": tmp_path / "obs.ms"}) == {"python-write"}


def test_string_typed_write_path_participates_in_access_ordering(tmp_path):
    class WrittenStem(BaseModel):
        ms: str

    writer = Scope(
        name="python-write",
        inputs_model=WrittenStem,
        outputs_model=OkOut,
        field_meta={"ms": ParamMeta(write_path=True)},
    )
    order = MutationOrder(tmp_path)
    assert order.order_after("python-write", writer, {"ms": "obs.ms"}) == set()
    assert order.order_after("read", _reader("read"), {"ms": tmp_path / "obs.ms"}) == {"python-write"}


def test_harvest_prefix_is_a_declared_write_access(tmp_path):
    class Prefix(BaseModel):
        prefix: str

    scope = Scope(
        name="harvest",
        inputs_model=Prefix,
        outputs_model=OkOut,
        harvest=["{prefix}/images/*.fits"],
    )
    assert (tmp_path / "products" / "images", True) in path_accesses(
        scope,
        {"prefix": "products"},
        workspace=tmp_path,
    )


def test_relative_accesses_are_anchored_to_the_declared_workdir(tmp_path):
    recipe = _steps_recipe(
        StepRef(name="flag", step=_mutator("flag"), params={"ms": "obs.ms"}),
        StepRef(name="read", step=_reader("read"), params={"ms": tmp_path / "obs.ms"}),
    )
    wf = compile_slurm(recipe, {"ms": "/scratch/unused.ms"}, workdir=str(tmp_path), container_runtime=None)
    assert _deps(wf)["read"] == ["flag"]


def test_mutation_edges_merge_with_wired_edges_without_duplication():
    recipe = Recipe(
        name="pipe",
        inputs_model=RecipeIn,
        outputs_model=OkOut,
        steps=[
            StepRef(name="make", step=Cab(name="mk", command="mk", inputs_model=MakeIn, outputs_model=MSOut), wiring={"ms": InputRef(field="ms")}),
            # wired from make's output *and* mutating the same path
            StepRef(name="flag", step=_mutator("flag"), wiring={"ms": OutputRef(step="make", field="ms")}),
        ],
    )
    wf = compile_slurm(recipe, {"ms": "/scratch/obs.ms"}, workdir="/work", container_runtime=None)
    assert _deps(wf)["flag"] == ["make"]


def test_compiled_chain_emits_afterok_dependencies(monkeypatch, tmp_path):
    """End of the road: the derived edges really become `--dependency=afterok`
    at submission, not just entries in a dataclass.
    """
    recipe = _steps_recipe(
        StepRef(name="flag", step=_mutator("flag"), wiring={"ms": InputRef(field="ms")}),
        StepRef(name="applycal", step=_mutator("applycal"), wiring={"ms": InputRef(field="ms")}),
    )
    wf = compile_slurm(recipe, {"ms": "/scratch/obs.ms"}, workdir=str(tmp_path), container_runtime=None)

    submitted = []
    counter = iter(["101", "102"])

    def fake_run(args, **kwargs):
        submitted.append(args)
        return subprocess.CompletedProcess(args, 0, f"{next(counter)}\n", "")  # sbatch --parsable

    monkeypatch.setattr("shinobi.offload.slurm.subprocess.run", fake_run)
    ids = submit_slurm(wf, workdir=str(tmp_path))

    assert ids == {"flag": "101", "applycal": "102"}
    assert not any(a.startswith("--dependency") for a in submitted[0])
    assert "--dependency=afterok:101" in submitted[1]
