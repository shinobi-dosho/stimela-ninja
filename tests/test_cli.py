import json
import subprocess
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

from shinobi.cli import main
from shinobi.dataset_access import DatasetAccessError

FIXTURES = "tests/fixtures/sample_targets.py"
FIXTURES_ABS = Path(FIXTURES).resolve()


# -- ninja compile (offload) --


def test_compile_help_exposes_worker_cache_controls():
    result = CliRunner().invoke(main, ["compile", "--help"])
    assert result.exit_code == 0
    assert "--cache / --no-cache" in result.output
    assert "--cache-dir" in result.output
    assert "--dataset-storage-qualification" in result.output


def test_legacy_compile_refuses_runtime_cache_controls():
    result = CliRunner().invoke(main, ["compile", f"{FIXTURES}:path_pipe", "--cache", "--ms", "/scratch/obs.ms"])
    assert result.exit_code != 0
    assert "require --worker" in result.output


def test_legacy_compile_refuses_dataset_storage_qualification(tmp_path):
    result = CliRunner().invoke(
        main,
        ["compile", f"{FIXTURES}:path_pipe", "--dataset-storage-qualification", str(tmp_path / "qualification.json"), "--ms", "/scratch/obs.ms"],
    )
    assert result.exit_code != 0
    assert "--dataset-storage-qualification requires --worker" in result.output


def test_compile_recipe_prints_dependency_chained_scripts():
    result = CliRunner().invoke(
        main,
        ["compile", f"{FIXTURES}:path_pipe", "--ms", "/scratch/obs.ms", "--container-runtime", "none"],
    )
    assert result.exit_code == 0, result.output
    assert "===== ms_make =====" in result.output
    assert "===== ms_use  (afterok: ms_make) =====" in result.output
    # the input path flows statically from ms_make's output into ms_use's argv
    assert "use --ms /scratch/obs.ms" in result.output


def test_compile_honours_config_file_limit_threads(tmp_path, monkeypatch, no_thread_env):
    """`ninja --config` reaches the compiled job scripts: the file's
    `execution.limit_threads: false` drops the thread-pool variables, which
    the same compile without it emits.
    """
    from shinobi.config import AppConfig

    monkeypatch.setattr(AppConfig, "_config_file", tmp_path / "missing.yml")  # --config rebinds it; restore after
    target = tmp_path / "threads.py"
    target.write_text(
        """from pydantic import BaseModel
from shinobi import Cab, Recipe
from shinobi.resources import Resources
from shinobi.steps.schema import InputRef
class Inputs(BaseModel):
    label: str
class Empty(BaseModel):
    pass
cab = Cab(name="echo", command="echo", image="repo/tool:1", inputs_model=Inputs, outputs_model=Empty)
recipe = Recipe(name="threads", inputs_model=Inputs, outputs_model=Empty)
recipe.add_step("echo", cab, resources=Resources(cpus=2), label=InputRef(field="label"))
"""
    )
    args = ["compile", f"{target}:recipe", "--label", "x", "--container-runtime", "apptainer", "--workdir", str(tmp_path)]
    default = CliRunner().invoke(main, args)
    assert default.exit_code == 0, default.output
    assert "OMP_NUM_THREADS=2" in default.output

    config = tmp_path / "config.yml"
    config.write_text("execution:\n  limit_threads: false\n")
    opted_out = CliRunner().invoke(main, ["--config", str(config), *args])
    assert opted_out.exit_code == 0, opted_out.output
    assert "--cpus 2" in opted_out.output
    assert "NUM_THREADS" not in opted_out.output


def test_compile_rejects_non_offloadable_recipe_cleanly():
    # `chained` wires a str (non-path) output between steps -> not offloadable
    result = CliRunner().invoke(main, ["compile", f"{FIXTURES}:chained", "--name", "obs"])
    assert result.exit_code != 0
    assert "cannot be offloaded" in result.output
    assert "non-path output" in result.output


def test_compile_rejects_non_recipe_target():
    result = CliRunner().invoke(main, ["compile", f"{FIXTURES}:greet", "--text", "hi"])
    assert result.exit_code != 0
    assert "not a Recipe" in result.output


def test_compile_rejects_unknown_engine():
    result = CliRunner().invoke(main, ["compile", f"{FIXTURES}:path_pipe", "--engine", "argo"])
    assert result.exit_code != 0
    assert "unknown engine" in result.output


def test_worker_compile_reports_missing_tool_venv_without_a_traceback(tmp_path):
    result = CliRunner().invoke(
        main,
        [
            "compile",
            f"{FIXTURES}:missing_venv_pipe",
            "--worker",
            "--submit",
            "--workdir",
            str(tmp_path),
            "--submission-root",
            str(tmp_path / "submissions"),
        ],
    )
    assert result.exit_code != 0
    assert "Error: venv '/__shinobi_test_missing_tool_venv__'" in result.output
    assert "does not exist" in result.output
    assert "Traceback" not in result.output


@pytest.mark.parametrize("worker", [False, True])
def test_compile_reports_dataset_access_refusal_without_a_traceback(monkeypatch, tmp_path, worker):
    def refuse(*args, **kwargs):
        raise DatasetAccessError("dataset access cannot be planned safely")

    monkeypatch.setattr("shinobi.cli.prepare_worker_slurm" if worker else "shinobi.cli.compile_slurm", refuse)
    args = [
        "compile",
        f"{FIXTURES}:path_pipe",
        "--ms",
        "/scratch/obs.ms",
        "--workdir",
        str(tmp_path),
        "--container-runtime",
        "none",
    ]
    if worker:
        args.extend(["--worker", "--submit", "--submission-root", str(tmp_path / "submissions")])

    result = CliRunner().invoke(main, args)

    assert result.exit_code != 0
    assert "Error: dataset access cannot be planned safely" in result.output
    assert "Traceback" not in result.output


def test_worker_submit_prints_how_to_track_the_submission(monkeypatch, tmp_path):
    from types import SimpleNamespace

    workflow_id = "5555eeee-0000-4000-8000-000000000000"
    submission = tmp_path / "submissions" / workflow_id
    monkeypatch.setattr("shinobi.cli.prepare_worker_slurm", lambda *args, **kwargs: SimpleNamespace(submission_dir=submission))
    monkeypatch.setattr("shinobi.cli.submit_worker_slurm", lambda workflow: SimpleNamespace(jobs={"make": "101"}, finalizer_job="102"))
    args = ["compile", f"{FIXTURES}:path_pipe", "--ms", "/scratch/obs.ms", "--workdir", str(tmp_path), "--worker", "--submit", "--submission-root", str(tmp_path / "submissions")]
    result = CliRunner().invoke(main, args)
    assert result.exit_code == 0, result.output
    assert f"handle: {submission / 'handle.json'}" in result.output
    assert f"track: stimela-ninja status wf:5555eeee --workdir {tmp_path.resolve()}" in result.output


def test_run_stepref_target():
    result = CliRunner().invoke(main, ["run", f"{FIXTURES}:greet_step", "--text", "via step"])
    assert result.exit_code == 0, result.output
    assert "via step" in result.output


def test_run_recipe_target_executes_substeps():
    result = CliRunner().invoke(main, ["run", f"{FIXTURES}:chained", "--name", "obs"])
    assert result.exit_code == 0, result.output


def test_run_missing_required_option_errors():
    result = CliRunner().invoke(main, ["run", f"{FIXTURES}:greet_image"])
    assert result.exit_code != 0
    assert "--restored-image" in result.output or "Missing option" in result.output


def test_run_unknown_target_errors():
    result = CliRunner().invoke(main, ["run", f"{FIXTURES}:nope"])
    assert result.exit_code != 0


def test_run_help_shows_dynamic_options():
    result = CliRunner().invoke(main, ["run", f"{FIXTURES}:greet", "--help"])
    assert result.exit_code == 0, result.output
    assert "--text" in result.output


def test_run_bare_help_shows_run_commands_own_help():
    result = CliRunner().invoke(main, ["run", "--help"])
    assert result.exit_code == 0, result.output
    assert "TARGET" in result.output
    assert "--dryrun" in result.output


def test_run_with_no_args_shows_help():
    result = CliRunner().invoke(main, ["run"])
    assert "TARGET" in result.output
    assert "--dryrun" in result.output


def test_option_flag_name_roundtrips_underscore():
    result = CliRunner().invoke(main, ["run", f"{FIXTURES}:greet_image", "--restored-image", "/data/img.fits"])
    assert result.exit_code == 0, result.output
    assert "/data/img.fits" in result.output


def test_run_failing_cab_reports_nonzero_exit():
    result = CliRunner().invoke(main, ["run", f"{FIXTURES}:fail"])
    assert result.exit_code != 0


def test_run_failing_recipe_reports_nonzero_exit():
    result = CliRunner().invoke(main, ["run", f"{FIXTURES}:fail_recipe"])
    assert result.exit_code != 0


def test_run_cab_target_dryrun_shows_argv_and_does_not_execute(monkeypatch):
    def unexpected_dispatch(*args, **kwargs):
        pytest.fail("dry-run dispatched the cab")

    monkeypatch.setattr("shinobi.cli._dispatch", unexpected_dispatch)
    result = CliRunner().invoke(main, ["run", f"{FIXTURES}:greet", "--dryrun", "--text", "echo-me"])
    assert result.exit_code == 0, result.output
    # a bare Cab dryrun echoes its build_argv (see docs/cli.rst), not a box graph
    assert "/bin/echo" in result.output
    assert "--text" in result.output


PYSTEP_PLAIN = """
from shinobi import pystep


@pystep()
def greet(text: str) -> None:
    raise RuntimeError("dry run executed the pystep")
"""

PYSTEP_GREET = """
from pydantic import Field

from shinobi import pystep


@pystep()
def greet(text: str, count: int = Field(default=1, gt=0)) -> None:
    raise RuntimeError("dry run executed the pystep")
"""

CAB_GREET = """
from pydantic import BaseModel, Field

from shinobi import Cab


class In(BaseModel):
    count: int = Field(default=1, gt=0)


class Out(BaseModel):
    pass


greet = Cab(name="greet", command="/bin/echo", inputs_model=In, outputs_model=Out)
"""


def _write_target(tmp_path, request, source):
    # `_resolve_target` registers a file target under its stem in
    # sys.modules, so each test gets its own.
    stem = "target_" + "".join(c if c.isalnum() else "_" for c in request.node.name)
    module = tmp_path / f"{stem}.py"
    module.write_text(source)
    return module


@pytest.mark.parametrize("details", [[], ["--dryrun-details"]])
def test_run_pystep_dryrun_previews_the_call_without_running_it(tmp_path, request, monkeypatch, details):
    monkeypatch.setattr("shinobi.cli._dispatch", lambda *args, **kwargs: pytest.fail("dry-run dispatched the pystep"))
    module = _write_target(tmp_path, request, PYSTEP_PLAIN)
    result = CliRunner().invoke(main, ["run", f"{module}:greet", "--text", "hi", "--dryrun", *details])
    assert result.exit_code == 0, result.output
    assert result.output == f"{module.stem}.greet(text='hi')\n"


@pytest.mark.parametrize(("source", "extra"), [(PYSTEP_GREET, ["--text", "hi"]), (CAB_GREET, [])], ids=["pystep", "cab"])
def test_run_single_step_dryrun_refuses_invalid_inputs_cleanly(tmp_path, request, source, extra):
    module = _write_target(tmp_path, request, source)
    result = CliRunner().invoke(main, ["run", f"{module}:greet", *extra, "--count", "-1", "--dryrun"])
    assert result.exit_code != 0
    assert isinstance(result.exception, SystemExit)
    assert "Error: " in result.output
    assert "parameter validation failed" in result.output


@pytest.mark.parametrize("dryrun", [[], ["--dryrun"]], ids=["run", "dryrun"])
def test_run_python_flavour_cab_is_refused_cleanly(tmp_path, request, monkeypatch, dryrun):
    module = _write_target(
        tmp_path,
        request,
        "from pydantic import BaseModel\n"
        "from shinobi import Cab\n"
        "class Empty(BaseModel): pass\n"
        "pycab = Cab(name='pycab', command='mod.func', flavour='python', inputs_model=Empty, outputs_model=Empty)\n",
    )
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(main, ["run", f"{module}:pycab", *dryrun])
    assert result.exit_code != 0
    assert isinstance(result.exception, SystemExit)
    assert "Error: cab 'pycab' has flavour 'python'" in result.output


PYTHON_FLAVOUR_RECIPE = """
from pydantic import BaseModel

from shinobi import Cab, Recipe
from shinobi.results import StepResult


class Empty(BaseModel):
    pass


first = Cab(name="first", command="true", backend="record", inputs_model=Empty, outputs_model=Empty)
pycab = Cab(name="pycab", command="mod.func", flavour="python", inputs_model=Empty, outputs_model=Empty)

# max_workers=1 runs steps in declaration order, so without an up-front
# refusal "first" would run before "py" failed.
rec = Recipe(name="rec", inputs_model=Empty, outputs_model=Empty, max_workers=1)
rec.add_step("first", first)
rec.add_step("py", pycab)

inner = Recipe(name="inner", inputs_model=Empty, outputs_model=Empty)
inner.add_step("py", pycab)
outer = Recipe(name="outer", inputs_model=Empty, outputs_model=Empty, max_workers=1)
outer.add_step("first", first)
outer.add_step("sub", inner)

# Functions are opaque: each binds a python-flavour cab or a recipe holding
# one, and only some of them run it.
bound = Recipe(name="bound", inputs_model=Empty, outputs_model=Empty)


@bound.step(pycab)
def py(ctx):
    return None  # falls back to ctx.run()


skips = Recipe(name="skips", inputs_model=Empty, outputs_model=Empty)


@skips.step(inner)
def sub(ctx):
    return StepResult(name="sub", returncode=0, inputs=Empty(), outputs=Empty())


first_then_py = Recipe(name="first_then_py", inputs_model=Empty, outputs_model=Empty, max_workers=1)
first_then_py.add_step("first", first)
first_then_py.add_step("py", pycab)
runs = Recipe(name="runs", inputs_model=Empty, outputs_model=Empty)


@runs.step(first_then_py)
def sub(ctx):  # noqa: F811 -- a second recipe's step of the same name
    return ctx.run()
"""


@pytest.fixture
def recorder():
    from shinobi.backends.recording import RecordingBackend
    from shinobi.steps import register_step_backend

    recorder = RecordingBackend()
    register_step_backend("record", recorder)
    return recorder


@pytest.mark.parametrize("dryrun", [[], ["--dryrun"]], ids=["run", "dryrun"])
@pytest.mark.parametrize(("name", "where"), [("rec", "rec"), ("outer", "inner")], ids=["top-level", "nested"])
def test_run_recipe_with_a_python_flavour_step_is_refused_before_any_step(tmp_path, request, monkeypatch, recorder, dryrun, name, where):
    module = _write_target(tmp_path, request, PYTHON_FLAVOUR_RECIPE)
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(main, ["run", f"{module}:{name}", *dryrun])
    assert result.exit_code != 0
    assert isinstance(result.exception, SystemExit)
    assert f"Error: step 'py' in recipe '{where}' failed: cab 'pycab' has flavour 'python'" in result.output
    assert not recorder.calls, "a step ran before the refusal"


@pytest.mark.parametrize(("name", "steps"), [("bound", ["py"]), ("skips", ["sub", "py"]), ("runs", ["sub", "first", "py"])])
def test_run_recipe_dryrun_leaves_function_bound_steps_to_run_time(tmp_path, request, monkeypatch, name, steps):
    from shinobi.dag import graph_nodes

    module = _write_target(tmp_path, request, PYTHON_FLAVOUR_RECIPE)
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(main, ["run", f"{module}:{name}", "--dryrun"])
    assert result.exit_code == 0, result.output
    assert "has flavour" not in result.output
    scope = getattr(sys.modules[module.stem], name)
    assert [node.name for node in graph_nodes(scope, {})] == steps


def test_run_recipe_whose_function_skips_a_python_flavour_recipe_succeeds(tmp_path, request, monkeypatch, recorder):
    module = _write_target(tmp_path, request, PYTHON_FLAVOUR_RECIPE)
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(main, ["run", f"{module}:skips"])
    assert result.exit_code == 0, result.output


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("bound", "step 'py' in recipe 'bound' failed: cab 'pycab' has flavour 'python'"),
        ("runs", "step 'sub' in recipe 'runs' failed: step 'py' in recipe 'first_then_py' failed: cab 'pycab' has flavour 'python'"),
    ],
)
def test_run_function_that_runs_a_python_flavour_scope_is_refused_before_its_steps(tmp_path, request, monkeypatch, recorder, name, message):
    # `runs` reaches `_run_recipe` through ctx.run(), skipping `_dispatch`'s
    # check; "first" must still not run.
    module = _write_target(tmp_path, request, PYTHON_FLAVOUR_RECIPE)
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(main, ["run", f"{module}:{name}"])
    assert result.exit_code != 0
    assert f"Error: {message}" in result.output
    assert not recorder.calls, "a step ran before the refusal"


BARE_SCOPE = """
from pydantic import BaseModel

from shinobi.steps.schema import Scope


class In(BaseModel):
    text: str = "x"


class Out(BaseModel):
    pass


bare = Scope(name="bare", inputs_model=In, outputs_model=Out)
"""


@pytest.mark.parametrize("dryrun", [[], ["--dryrun"]], ids=["run", "dryrun"])
def test_run_bare_scope_without_a_function_is_refused(tmp_path, request, monkeypatch, dryrun):
    module = _write_target(tmp_path, request, BARE_SCOPE)
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(main, ["run", f"{module}:bare", *dryrun])
    assert result.exit_code != 0
    assert isinstance(result.exception, SystemExit)
    assert "Error: " in result.output
    assert "is a bare Scope with no function to run" in result.output


def test_run_bare_scope_help_still_lists_its_parameters(tmp_path, request):
    module = _write_target(tmp_path, request, BARE_SCOPE)
    result = CliRunner().invoke(main, ["run", f"{module}:bare", "--help"])
    assert result.exit_code == 0, result.output
    assert "--text" in result.output
    assert "bare Scope" not in result.output


def test_run_step_function_bound_to_a_cab_dryrun_shows_the_cab_argv(tmp_path, request, monkeypatch):
    # Documented behaviour: the preview is the cab's command line, not what
    # the orchestration function would do with it. The body must not run.
    monkeypatch.setattr("shinobi.cli._dispatch", lambda *args, **kwargs: pytest.fail("dry-run dispatched the step"))
    module = _write_target(
        tmp_path,
        request,
        "from pydantic import BaseModel\n"
        "import shinobi\n"
        "from shinobi import Cab\n"
        "class In(BaseModel):\n"
        "    text: str = 'x'\n"
        "class Out(BaseModel): pass\n"
        "echo = Cab(name='echo', command='/bin/echo', inputs_model=In, outputs_model=Out)\n"
        "@shinobi.step(echo)\n"
        "def wrapped(ctx):\n"
        "    raise RuntimeError('orchestration body ran')\n",
    )
    result = CliRunner().invoke(main, ["run", f"{module}:wrapped", "--text", "hi", "--dryrun"])
    assert result.exit_code == 0, result.output
    assert result.output == "/bin/echo --text hi\n"


def test_run_recipe_target_dryrun_shows_declared_graph():
    result = CliRunner().invoke(main, ["run", f"{FIXTURES}:chained", "--dryrun"])
    assert result.exit_code == 0, result.output
    assert result.output.index("make_file") < result.output.index("▼") < result.output.index("use_file")
    assert "use_file: path <- make_file.path" in result.output


def test_run_nested_recipe_dryrun_draws_the_sub_recipe_as_a_branch():
    result = CliRunner().invoke(main, ["run", f"{FIXTURES}:nested", "--dryrun"])
    assert result.exit_code == 0, result.output
    outer, inner = result.output.split("Contents of recipe 'sub':")
    assert "make" in outer and "merge" in outer
    assert "merge: left <- sub.path" in outer
    assert "merge: right <- after.path" in outer
    assert inner.split() == ["a", "b"]


def test_run_flattened_group_option_reaches_the_nested_model():
    """Regression test: `build_options` flattens a nested-`BaseModel` group
    field to a `--parent-child` option (see `clickutil`'s docstring), but
    `cli.py`'s callbacks used to pass the flat kwargs straight to the model
    without its matching inverse (`unflatten_kwargs`) -- silently dropping
    a `--sub-value` override instead of nesting it back under `sub`. No
    shipped cab loader produces this shape today, but `clickutil` is
    documented as reusable by a downstream project's own CLI, so the gap
    was real even if unexercised.
    """
    result = CliRunner().invoke(main, ["run", f"{FIXTURES}:group_cab", "--dryrun", "--sub-value", "hi-nested"])
    assert result.exit_code == 0, result.output
    assert "hi-nested" in result.output


# -- caching options --


def test_run_help_shows_cache_options():
    result = CliRunner().invoke(main, ["run", "--help"])
    assert result.exit_code == 0
    assert "--cache-dir" in result.output
    assert "--no-cache" in result.output


@pytest.mark.parametrize("no_cache,custom_dir", [(False, False), (True, False), (False, True), (True, True)])
def test_run_passes_cache_controls_to_dispatch(tmp_path, no_cache, custom_dir):
    from unittest.mock import patch
    from shinobi.cli import _dispatch

    cache_dir = str(tmp_path / "cache") if custom_dir else None
    args = ["run", f"{FIXTURES}:greet", "--text", "hi"]
    if no_cache:
        args.append("--no-cache")
    if custom_dir:
        args.extend(["--cache-dir", cache_dir])
    with patch("shinobi.cli._dispatch", wraps=_dispatch) as dispatch:
        result = CliRunner().invoke(main, args)
    assert result.exit_code == 0, result.output
    dispatch.assert_called_once()
    assert dispatch.call_args.kwargs["cache"] is (False if no_cache else None)
    assert dispatch.call_args.kwargs["cache_dir"] == cache_dir


# -- live stdout/stderr streaming (default on) / --quiet --


def test_run_default_streams_live_with_label_prefix():
    result = CliRunner().invoke(main, ["run", f"{FIXTURES}:greet", "--text", "hello there"])
    assert result.exit_code == 0, result.output
    assert "[greet] --text hello there" in result.output
    # streamed live -> no separate end-of-run dump repeating the same text
    assert result.output.count("hello there") == 1


def test_run_quiet_flag_suppresses_streaming_and_dumps_at_end():
    result = CliRunner().invoke(main, ["run", f"{FIXTURES}:greet", "--text", "hello there", "--quiet"])
    assert result.exit_code == 0, result.output
    assert "[greet]" not in result.output
    assert "hello there" in result.output


def test_run_help_shows_quiet_option():
    result = CliRunner().invoke(main, ["run", "--help"])
    assert result.exit_code == 0
    assert "--quiet" in result.output


# -- ninja run --remote --


def test_run_remote_rejects_dotted_module_target():
    result = CliRunner().invoke(main, ["run", "shinobi.cli:main", "--remote", "user@host:/path"])
    assert result.exit_code != 0
    assert "local file target" in result.output


def test_run_remote_rejects_dryrun_combo():
    result = CliRunner().invoke(main, ["run", f"{FIXTURES}:greet", "--remote", "user@host:/path", "--dryrun"])
    assert result.exit_code != 0
    assert "mutually exclusive" in result.output


def test_run_remote_rejects_cache_options():
    result = CliRunner().invoke(main, ["run", f"{FIXTURES}:greet", "--remote", "user@host:/path", "--no-cache"])
    assert result.exit_code != 0
    assert "local runs only" in result.output


def test_run_remote_rejects_malformed_spec():
    result = CliRunner().invoke(main, ["run", f"{FIXTURES}:greet", "--remote", "no-colon-here"])
    assert result.exit_code != 0
    assert "user@host:/path" in result.output


class _FakeProc:
    def __init__(self, returncode=0, stdout="", stderr=""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def _remote_launch_cmd(monkeypatch, tmp_path, argv):
    """Invoke `ninja run ... --remote` with ssh/rsync mocked out, and return
    (result, the remote command string that `launch_remote` would have run).
    """
    commands = []

    def fake_run(args, **kwargs):
        commands.append(args)
        # `launch_remote` echoes the detached pid; sync's ssh/rsync don't care.
        return _FakeProc(returncode=0, stdout="12345\n")

    monkeypatch.setattr("shinobi.offload.ssh.subprocess.run", fake_run)
    # the handle.json lands under cwd/.shinobi -- keep it out of the checkout
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(main, argv)
    launch = [c[-1] for c in commands if c[0] == "ssh" and "setsid" in c[-1]]
    return result, launch[-1] if launch else None


def test_run_remote_twice_keeps_both_handles(monkeypatch, tmp_path):
    """Relaunching a target used to overwrite `.shinobi/<name>/handle.json`,
    the only local record of a run that may still be going.
    """
    argv = ["run", f"{FIXTURES_ABS}:greet", "--remote", "user@host:/path", "--text", "hi"]
    first, _ = _remote_launch_cmd(monkeypatch, tmp_path, argv)
    second, _ = _remote_launch_cmd(monkeypatch, tmp_path, argv)
    assert first.exit_code == 0, first.output
    assert second.exit_code == 0, second.output

    handles = sorted((tmp_path / ".shinobi").glob("*/handle.json"))
    assert len(handles) == 2
    for path, result in zip(sorted(handles, key=lambda p: str(p) in second.output), (first, second)):
        data = json.loads(path.read_text())
        assert data["schema_version"] == 2
        assert data["engine"] == "ssh"
        assert data["launch_id"] == path.parent.name
        assert data["name"] == "sample_targets.greet"
        assert data["pid"] == "12345"
        assert data["launch_id"][:8] in data["log_file"]
        assert str(path) in result.output
        assert data["wrapper_version"] == 1
        assert f"stimela-ninja logs {data['launch_id'][:8]} --follow" in result.output
        assert f"stop:   stimela-ninja cancel {data['launch_id'][:8]}" in result.output


def test_compile_submit_writes_a_unique_handle_and_per_launch_logs(monkeypatch, tmp_path):
    scripts = []
    job_ids = iter(["101", "102", "201", "202"])

    def fake_sbatch(args, **kwargs):
        scripts.append(Path(args[-1]).read_text())
        return subprocess.CompletedProcess(args, 0, f"{next(job_ids)}\n", "")

    monkeypatch.setattr("shinobi.offload.slurm.subprocess.run", fake_sbatch)
    argv = ["compile", f"{FIXTURES}:path_pipe", "--ms", "/scratch/obs.ms", "--container-runtime", "none", "--workdir", str(tmp_path), "--submit"]
    first = CliRunner().invoke(main, argv)
    second = CliRunner().invoke(main, argv)
    assert first.exit_code == 0, first.output
    assert second.exit_code == 0, second.output

    handles = sorted((tmp_path / ".shinobi").glob("*/handle.json"), key=lambda p: str(p) in second.output)
    assert len(handles) == 2
    for path, result, expected_jobs, batch in zip(handles, (first, second), ({"ms_make": "101", "ms_use": "102"}, {"ms_make": "201", "ms_use": "202"}), (scripts[:2], scripts[2:])):
        data = json.loads(path.read_text())
        launch_id = path.parent.name
        assert data["schema_version"] == 2
        assert data["engine"] == "slurm"
        assert data["launch_id"] == launch_id
        assert data["name"] == data["recipe"] == "path_pipe"
        assert data["jobs"] == expected_jobs
        assert data["workdir"] == str(tmp_path.resolve())
        assert str(path) in result.output
        # Each launch's job logs land in its own directory, beside its handle.
        for script in batch:
            assert f"#SBATCH --output={tmp_path / '.shinobi' / launch_id}/" in script
    # Nothing was written under the recipe-named directory a preview uses.
    assert not (tmp_path / ".shinobi" / "path_pipe").exists()


def _refuse_handle(*args, **kwargs):
    raise OSError(28, "No space left on device")


def test_run_remote_names_the_running_job_when_its_handle_cannot_be_written(monkeypatch, tmp_path):
    """The run is already detached by then; the error is the only record of
    where it went.
    """
    monkeypatch.setattr("shinobi.offload.tracking.publish_handle", _refuse_handle)
    result, _ = _remote_launch_cmd(monkeypatch, tmp_path, ["run", f"{FIXTURES_ABS}:greet", "--remote", "user@host:/path", "--text", "hi"])
    assert result.exit_code == 1
    assert "launched on user@host (detached, pid=12345, log /path/stimela-ninja-run-" in result.output
    assert "could not write its handle" in result.output
    assert "No space left on device" in result.output
    assert "Traceback" not in result.output


def test_compile_submit_names_the_queued_jobs_when_their_handle_cannot_be_written(monkeypatch, tmp_path):
    job_ids = iter(["101", "102"])
    monkeypatch.setattr("shinobi.offload.slurm.subprocess.run", lambda args, **k: subprocess.CompletedProcess(args, 0, f"{next(job_ids)}\n", ""))
    monkeypatch.setattr("shinobi.offload.tracking.publish_handle", _refuse_handle)
    result = CliRunner().invoke(main, ["compile", f"{FIXTURES}:path_pipe", "--ms", "/scratch/obs.ms", "--container-runtime", "none", "--workdir", str(tmp_path), "--submit"])
    assert result.exit_code == 1
    assert "submitted jobs {'ms_make': '101', 'ms_use': '102'} (detached), but could not write its handle" in result.output
    assert "No space left on device" in result.output
    assert "Traceback" not in result.output


def _fail_the_leaf_sync(monkeypatch):
    """Fail only the fsync of a handle's own launch directory, which happens
    after the link -- so the handle exists and its durability is in doubt.
    """
    import shinobi.storage as storage
    from shinobi.offload.tracking import is_launch_id

    real = storage.sync_directory

    def sync_directory(path):
        if is_launch_id(Path(path).name):
            raise OSError(5, "Input/output error")
        real(path)

    monkeypatch.setattr(storage, "sync_directory", sync_directory)


def test_run_remote_says_a_linked_handle_may_not_be_durable(monkeypatch, tmp_path):
    _fail_the_leaf_sync(monkeypatch)
    result, _ = _remote_launch_cmd(monkeypatch, tmp_path, ["run", f"{FIXTURES_ABS}:greet", "--remote", "user@host:/path", "--text", "hi"])
    assert result.exit_code == 1
    (handle,) = (tmp_path / ".shinobi").glob("*/handle.json")
    assert f"its handle {handle} was written and may not be durable" in result.output
    assert "could not write" not in result.output


def test_compile_submit_says_a_linked_handle_may_not_be_durable(monkeypatch, tmp_path):
    job_ids = iter(["101", "102"])
    monkeypatch.setattr("shinobi.offload.slurm.subprocess.run", lambda args, **k: subprocess.CompletedProcess(args, 0, f"{next(job_ids)}\n", ""))
    _fail_the_leaf_sync(monkeypatch)
    result = CliRunner().invoke(main, ["compile", f"{FIXTURES}:path_pipe", "--ms", "/scratch/obs.ms", "--container-runtime", "none", "--workdir", str(tmp_path), "--submit"])
    assert result.exit_code == 1
    (handle,) = (tmp_path / ".shinobi").glob("*/handle.json")
    assert "submitted jobs {'ms_make': '101', 'ms_use': '102'} (detached)" in result.output
    assert f"its handle {handle} was written and may not be durable" in result.output


@pytest.mark.parametrize("route", [["--worker"], []])
def test_compile_refuses_the_launch_directory_as_submission_root(tmp_path, route):
    """Staged under `.shinobi` itself, a submission shares its directory with
    the pointer handle beside it; refuse before anything is staged.
    """
    result = CliRunner().invoke(
        main,
        ["compile", f"{FIXTURES}:path_pipe", "--ms", "/scratch/obs.ms", *route, "--submit", "--workdir", str(tmp_path), "--submission-root", str(tmp_path / ".shinobi")],
    )
    assert result.exit_code != 0
    assert "--submission-root must not be the workspace's .shinobi directory" in result.output
    assert not (tmp_path / ".shinobi").exists()


def test_compile_submit_creates_and_syncs_its_launch_directory_before_sbatch(monkeypatch, tmp_path):
    """`submit_slurm` creates the log directory with a plain mkdir, and
    publishing the handle into an existing directory syncs only the leaf;
    without creating it durably first, the entries for `.shinobi` and the
    launch directory would never be synced.
    """
    import shinobi.storage as storage

    events = []
    real_sync = storage.sync_directory

    def recording_sync(path):
        events.append(("sync", Path(path)))
        real_sync(path)

    def fake_sbatch(args, **kwargs):
        events.append(("sbatch", None))
        return subprocess.CompletedProcess(args, 0, f"{100 + len(events)}\n", "")

    monkeypatch.setattr(storage, "sync_directory", recording_sync)
    monkeypatch.setattr("shinobi.offload.slurm.subprocess.run", fake_sbatch)
    result = CliRunner().invoke(main, ["compile", f"{FIXTURES}:path_pipe", "--ms", "/scratch/obs.ms", "--container-runtime", "none", "--workdir", str(tmp_path), "--submit"])
    assert result.exit_code == 0, result.output

    (handle,) = (tmp_path / ".shinobi").glob("*/handle.json")
    launch = handle.parent
    first_sbatch = events.index(("sbatch", None))
    # Created by this launch, each new entry synced in its parent, before any job exists.
    assert events[:first_sbatch] == [("sync", tmp_path), ("sync", tmp_path / ".shinobi")]
    # The handle publish still syncs the leaf, after the jobs were accepted.
    assert events[first_sbatch:].count(("sync", launch)) == 1
    assert events[-1] == ("sync", launch)


def test_compile_preview_keeps_the_recipe_log_dir(tmp_path):
    result = CliRunner().invoke(main, ["compile", f"{FIXTURES}:path_pipe", "--ms", "/scratch/obs.ms", "--container-runtime", "none", "--workdir", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert f"#SBATCH --output={tmp_path / '.shinobi' / 'path_pipe'}/" in result.output
    assert not (tmp_path / ".shinobi").exists()


def test_run_remote_forwards_provenance_sandbox_and_quiet(monkeypatch, tmp_path):
    """These three mean the same thing remotely as locally, so they have to
    reach the remote `stimela-ninja run` -- they used to be swallowed by click's
    typed parameters and never forwarded (issue #88).
    """
    result, remote_cmd = _remote_launch_cmd(
        monkeypatch,
        tmp_path,
        [
            "run",
            f"{FIXTURES_ABS}:greet",
            "--remote",
            "user@host:/path",
            "--provenance",
            "--sandbox",
            "--quiet",
            "--text",
            "hi",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "--static-target-only" in remote_cmd
    assert "--provenance" in remote_cmd
    assert "--sandbox" in remote_cmd
    assert "--quiet" in remote_cmd
    # the target's own derived parameters still ride along, after the flags
    assert "--text hi" in remote_cmd
    assert remote_cmd.index("--quiet") < remote_cmd.index("--text")


def test_run_remote_forwards_the_negative_form_of_the_tristate_pairs(monkeypatch, tmp_path):
    """`--no-provenance` is an override of the remote AppConfig, not the
    same thing as saying nothing -- so it has to travel too.
    """
    result, remote_cmd = _remote_launch_cmd(
        monkeypatch,
        tmp_path,
        ["run", f"{FIXTURES_ABS}:greet", "--remote", "user@host:/path", "--no-provenance", "--no-sandbox", "--text", "hi"],
    )
    assert result.exit_code == 0, result.output
    assert "--no-provenance" in remote_cmd
    assert "--no-sandbox" in remote_cmd


def test_run_remote_forwards_nothing_extra_when_the_flags_are_unset(monkeypatch, tmp_path):
    result, remote_cmd = _remote_launch_cmd(
        monkeypatch,
        tmp_path,
        ["run", f"{FIXTURES_ABS}:greet", "--remote", "user@host:/path", "--text", "hi"],
    )
    assert result.exit_code == 0, result.output
    assert "provenance" not in remote_cmd
    assert "sandbox" not in remote_cmd
    assert "--quiet" not in remote_cmd
    assert "--backend" not in remote_cmd
    assert "--log-" not in remote_cmd


def test_run_remote_forwards_explicit_group_options_before_run(monkeypatch, tmp_path, _detach_file_logging):
    """Group options are consumed by the parent Click context, but belong
    before ``run`` on the remote command line (issue #161).
    """
    result, remote_cmd = _remote_launch_cmd(
        monkeypatch,
        tmp_path,
        [
            "--backend",
            "apptainer",
            "--log-file",
            "remote.log",
            "--log-dir",
            "logs",
            "--log-level",
            "debug",
            "run",
            f"{FIXTURES_ABS}:greet",
            "--remote",
            "user@host:/path",
            "--text",
            "hi",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "stimela-ninja --backend apptainer --log-file remote.log --log-dir logs --log-level DEBUG run" in remote_cmd
    assert remote_cmd.index("--backend") < remote_cmd.index(" run ") < remote_cmd.index("--text")


def test_run_remote_refuses_local_config_before_sync(monkeypatch, tmp_path):
    config = tmp_path / "config.yml"
    config.write_text("backend:\n  default: native\n")
    result, remote_cmd = _remote_launch_cmd(
        monkeypatch,
        tmp_path,
        ["--config", str(config), "run", f"{FIXTURES_ABS}:greet", "--remote", "user@host:/path", "--text", "hi"],
    )
    assert result.exit_code != 0
    assert "--config cannot be used with --remote" in result.output
    assert "not synced" in result.output
    assert remote_cmd is None


def test_run_remote_activates_a_venv_by_default(monkeypatch, tmp_path):
    """`use` is the default, so an invocation naming no venv flag at all
    behaves exactly as `--add-venv` used to."""
    _result, remote_cmd = _remote_launch_cmd(
        monkeypatch,
        tmp_path,
        ["run", f"{FIXTURES_ABS}:greet", "--remote", "user@host:/path", "--text", "hi"],
    )
    assert "bin/activate" in remote_cmd


def test_run_remote_venv_off_sources_nothing(monkeypatch, tmp_path):
    _result, remote_cmd = _remote_launch_cmd(
        monkeypatch,
        tmp_path,
        ["run", f"{FIXTURES_ABS}:greet", "--remote", "user@host:/path", "--venv", "off", "--text", "hi"],
    )
    assert "bin/activate" not in remote_cmd


@pytest.mark.parametrize("legacy,expected", [("--add-venv", True), ("--no-add-venv", False)])
def test_the_deprecated_pair_still_works_and_says_so(monkeypatch, tmp_path, legacy, expected):
    """Kept for one release: caracal's own `--remote` wrapper passes it, and
    anyone's shell history does too. It warns rather than failing."""
    result, remote_cmd = _remote_launch_cmd(
        monkeypatch,
        tmp_path,
        ["run", f"{FIXTURES_ABS}:greet", "--remote", "user@host:/path", legacy, "--text", "hi"],
    )
    assert result.exit_code == 0, result.output
    assert ("bin/activate" in remote_cmd) is expected
    assert f"{legacy} is deprecated" in result.output


def test_venv_and_the_deprecated_pair_may_not_disagree(monkeypatch, tmp_path):
    """Refused rather than resolved by precedence: whichever way it went,
    half the people who wrote it would silently get the other environment,
    on a host they cannot see."""
    result, _remote_cmd = _remote_launch_cmd(
        monkeypatch,
        tmp_path,
        ["run", f"{FIXTURES_ABS}:greet", "--remote", "user@host:/path", "--venv", "off", "--add-venv", "--text", "hi"],
    )
    assert result.exit_code != 0
    assert "different things" in result.output


def test_venv_rejects_a_mode_that_does_not_exist_yet(monkeypatch, tmp_path):
    """`sync` is design step 4. Until it provisions, the flag refuses the
    word rather than accepting it and doing something else."""
    result, _remote_cmd = _remote_launch_cmd(
        monkeypatch,
        tmp_path,
        ["run", f"{FIXTURES_ABS}:greet", "--remote", "user@host:/path", "--venv", "sync", "--text", "hi"],
    )
    assert result.exit_code != 0
    assert "sync" in result.output


def test_run_help_shows_remote_options():
    result = CliRunner().invoke(main, ["run", "--help"])
    assert result.exit_code == 0
    assert "--remote" in result.output
    assert "--venv" in result.output
    assert "--include" in result.output
    # The deprecated pair is still accepted, but it is not advertised --
    # help is where someone learns the spelling to use next time.
    assert "--add-venv" not in result.output


# -- ninja --log-file/--log-dir/--log-level (main group) --


def _invoke_with_config_probe(args):
    """Invoke `ninja <args> <probe>` where the probe command echoes the
    resolved AppConfig.log settings, then unregister the probe."""
    import click

    @main.command("probe-log-config", hidden=True)
    @click.pass_context
    def probe(ctx: click.Context) -> None:
        log = ctx.obj.log
        click.echo(f"{log.file} {log.dir} {log.level}")

    try:
        return CliRunner().invoke(main, [*args, "probe-log-config"])
    finally:
        del main.commands["probe-log-config"]


def test_log_options_override_config(tmp_path):
    cfg = tmp_path / "config.yml"
    cfg.write_text("log:\n  dir: from-file\n  level: WARNING\n")
    result = _invoke_with_config_probe(["--config", str(cfg), "--log-file", "run.log", "--log-dir", "logs", "--log-level", "debug"])
    assert result.exit_code == 0, result.output
    # --log-level is case-insensitive and normalizes to the canonical name.
    assert result.output.strip() == "run.log logs DEBUG"


def test_log_options_absent_leave_config_untouched(tmp_path):
    cfg = tmp_path / "config.yml"
    cfg.write_text("log:\n  dir: from-file\n")
    result = _invoke_with_config_probe(["--config", str(cfg)])
    assert result.exit_code == 0, result.output
    assert result.output.strip() == "None from-file INFO"


def test_log_level_rejects_unknown_name():
    result = CliRunner().invoke(main, ["--log-level", "CHATTY", "version"])
    assert result.exit_code != 0
    assert "CHATTY" in result.output


# -- ninja --backend (main group) --


@pytest.mark.parametrize("override", [None, "native"])
def test_run_uses_apptainer_by_default_and_allows_native_override(tmp_path, monkeypatch, override):
    from shinobi.backends.recording import RecordingBackend
    from shinobi.steps.dispatch import _STEP_BACKENDS

    monkeypatch.delenv("SHINOBI_BACKEND__DEFAULT", raising=False)
    apptainer = RecordingBackend()
    native = RecordingBackend()
    monkeypatch.setitem(_STEP_BACKENDS, "apptainer", apptainer)
    monkeypatch.setitem(_STEP_BACKENDS, "native", native)
    target = tmp_path / "target.py"
    target.write_text(
        "from pydantic import BaseModel\n"
        "from shinobi import Cab\n"
        "class Empty(BaseModel): pass\n"
        "tool = Cab(name='tool', command='tool', image='tool:1', inputs_model=Empty, outputs_model=Empty)\n"
    )
    args = ["--config", str(tmp_path / "missing.yml")]
    if override:
        args += ["--backend", override]
    result = CliRunner().invoke(main, [*args, "run", f"{target}:tool"])
    assert result.exit_code == 0, result.output
    assert len(apptainer.calls) == (0 if override else 1)
    assert len(native.calls) == (1 if override else 0)


def test_backend_rejects_unknown_name_naming_the_alternatives():
    result = CliRunner().invoke(main, ["--backend", "quagga", "version"])
    assert result.exit_code != 0
    assert "unknown backend 'quagga'" in result.output
    # the list is the whole point -- a rejection that doesn't say what *is*
    # valid just moves the guessing one step later
    assert "native" in result.output and "apptainer" in result.output


@pytest.mark.parametrize("backend", ["singularityy", "kubernetes"])
def test_backend_rejects_unknown_name_before_anything_is_dispatched(backend):
    # The regression this guards: `--backend <typo>` on an imaged @pystep fell
    # through the adapter's CONTAINER_RUNTIMES check and ran the function on
    # the host -- failing, if at all, on a missing in-container import rather
    # than on the bad name. Proof we never reach dispatch: the target here
    # doesn't exist either, and the backend is still what gets reported.
    result = CliRunner().invoke(main, ["--backend", backend, "run", "no.such.module:nope"])
    assert result.exit_code != 0
    assert f"unknown backend '{backend}'" in result.output
    assert "no.such.module" not in result.output


@pytest.mark.parametrize("name", ["native", "docker", "apptainer", "venv", "slurm"])
def test_backend_accepts_every_registered_name(name):
    result = CliRunner().invoke(main, ["--backend", name, "version"])
    assert result.exit_code == 0, result.output


# -- run-log file (ninja --log-file ... run ...) --


@pytest.fixture
def _detach_file_logging():
    """Detach the file handler the invoked CLI attached, so later tests in
    this process don't keep appending to a stale tmp file."""
    yield
    from shinobi.config import LogConfig
    from shinobi.logsetup import setup_file_logging

    setup_file_logging(LogConfig())


def test_run_writes_log_file(tmp_path, _detach_file_logging):
    result = CliRunner().invoke(
        main,
        ["--log-file", "run.log", "--log-dir", str(tmp_path), "run", f"{FIXTURES}:greet", "--text", "hello log"],
    )
    assert result.exit_code == 0, result.output
    text = (tmp_path / "run.log").read_text()
    assert "INFO step greet: starting" in text
    assert "[greet] --text hello log" in text
    assert "INFO step greet: finished (returncode 0)" in text


def test_run_log_debug_includes_argv(tmp_path, _detach_file_logging):
    result = CliRunner().invoke(
        main,
        ["--log-file", "run.log", "--log-dir", str(tmp_path), "--log-level", "DEBUG", "run", f"{FIXTURES}:greet", "--text", "hi"],
    )
    assert result.exit_code == 0, result.output
    text = (tmp_path / "run.log").read_text()
    assert "DEBUG step greet: backend=native argv: /bin/echo --text hi" in text


def test_run_log_records_failure_as_error(tmp_path, _detach_file_logging):
    result = CliRunner().invoke(
        main,
        ["--log-file", "run.log", "--log-dir", str(tmp_path), "run", f"{FIXTURES}:fail"],
    )
    assert result.exit_code != 0
    text = (tmp_path / "run.log").read_text()
    assert "ERROR step fail: failed (returncode 1)" in text


def test_run_log_recipe_logs_each_substep_once(tmp_path, _detach_file_logging):
    result = CliRunner().invoke(
        main,
        ["--log-file", "run.log", "--log-dir", str(tmp_path), "run", f"{FIXTURES}:chained", "--name", "obs"],
    )
    assert result.exit_code == 0, result.output
    text = (tmp_path / "run.log").read_text()
    assert "step chained: starting" in text
    assert "step chained.make_file: finished (returncode 0)" in text
    assert "step chained.use_file: finished (returncode 0)" in text
    assert "step chained: finished (returncode 0)" in text
    # Sub-step output appears under the sub-step's own label only -- the
    # recipe's aggregated stdout is not re-logged under `[chained]`. The
    # label is `display_label`'d, so the root scope (`chained`) is dropped
    # from the forwarded prefix; the lifecycle lines above keep the full
    # dotted path.
    assert "[make_file] " in text
    assert "[chained] " not in text


def test_run_without_log_file_writes_nothing(tmp_path, _detach_file_logging):
    result = CliRunner().invoke(
        main,
        ["--log-dir", str(tmp_path), "run", f"{FIXTURES}:greet", "--text", "hi"],
    )
    assert result.exit_code == 0, result.output
    assert list(tmp_path.iterdir()) == []


def test_dryrun_details_show_scatter_values_without_running_tool(tmp_path):
    target = tmp_path / "scatter_target.py"
    target.write_text(
        "from pydantic import BaseModel\n"
        "from shinobi import Cab, Recipe\n"
        "class Empty(BaseModel): pass\n"
        "class Input(BaseModel): weight: str\n"
        "image = Cab(name='image', command='/bin/false', inputs_model=Input, outputs_model=Empty)\n"
        "recipe = Recipe(name='scatter', inputs_model=Empty, outputs_model=Empty)\n"
        "recipe.add_step('image', image, scatter=['weight'], weight=['natural', 'uniform'])\n"
    )
    result = CliRunner().invoke(main, ["run", f"{target}:recipe", "--dryrun"])
    assert result.exit_code == 0, result.output
    assert "[scatter; 2 slices]" in result.output
    assert "natural" not in result.output
    result = CliRunner().invoke(main, ["run", f"{target}:recipe", "--dryrun", "--dryrun-details"])
    assert result.exit_code == 0, result.output
    assert "image: weight = ['natural', 'uniform'] [scatter; 2 slices]" in result.output


def test_dryrun_details_require_dryrun_before_loading_the_target():
    result = CliRunner().invoke(main, ["run", "absent_target:recipe", "--dryrun-details"])
    assert result.exit_code == 2
    assert "--dryrun-details requires --dryrun" in result.output


def test_dryrun_shows_wired_product_names_without_paths_or_unused_products(tmp_path):
    target = tmp_path / "products_target.py"
    target.write_text(
        "from pathlib import Path\n"
        "from pydantic import BaseModel\n"
        "from shinobi import Cab, Recipe\n"
        "class Empty(BaseModel): pass\n"
        "class Products(BaseModel):\n"
        "    used: Path\n"
        "    unused: Path\n"
        "class Consume(BaseModel): image: Path\n"
        "produce = Cab(name='produce', command='/bin/false', inputs_model=Products, outputs_model=Products)\n"
        "consume = Cab(name='consume', command='/bin/false', inputs_model=Consume, outputs_model=Empty)\n"
        "recipe = Recipe(name='products', inputs_model=Empty, outputs_model=Empty)\n"
        f"recipe.add_step('produce', produce, used=Path({str(tmp_path / 'wired.fits')!r}), unused=Path({str(tmp_path / 'private.fits')!r}))\n"
        "recipe.add_step('consume', consume, image=recipe.outputs.produce.used)\n"
    )
    args = ["run", f"{target}:recipe", "--dryrun"]
    compact = CliRunner().invoke(main, args)
    assert compact.exit_code == 0, compact.output
    assert "▼" in compact.output and "consume: image <- produce.used" in compact.output
    assert "wired.fits" not in compact.output and "unused" not in compact.output
    detailed = CliRunner().invoke(main, [*args, "--dryrun-details"])
    assert detailed.exit_code == 0, detailed.output
    assert f"read-after-write: {tmp_path / 'wired.fits'}" in detailed.output


@pytest.mark.parametrize("flags, manifests", [([], 1), (["--no-provenance"], 0)])
def test_run_writes_a_manifest_when_only_the_manifest_is_configured(tmp_path, monkeypatch, flags, manifests):
    monkeypatch.setenv("SHINOBI_PROVENANCE__DIR", str(tmp_path))
    monkeypatch.setenv("SHINOBI_PROVENANCE__MANIFEST", "true")
    result = CliRunner().invoke(main, ["run", f"{FIXTURES}:greet", *flags, "--text", "hi"])
    assert result.exit_code == 0, result.output
    assert len(list(tmp_path.glob("*.run.json"))) == manifests


def test_cli_entrypoint_is_stimela_ninja_without_ninja_alias():
    import tomllib

    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    scripts = tomllib.loads(pyproject.read_text())["project"]["scripts"]
    assert scripts == {"stimela-ninja": "shinobi.cli:main"}
    assert "ninja" not in scripts


def test_cli_help_reports_stimela_ninja_prog_name():
    result = CliRunner().invoke(main, ["--help"])
    assert result.exit_code == 0, result.output
    assert "Usage: stimela-ninja [OPTIONS] COMMAND [ARGS]..." in result.output
    assert "stimela-ninja -- the shinobi (Stimela Ninja) CLI." in result.output
