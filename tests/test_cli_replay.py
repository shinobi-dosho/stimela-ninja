"""CLI coverage for `ninja replay`: re-running a recorded run from its manifest."""

import json
from datetime import datetime, timezone

import pytest
from click.testing import CliRunner

from shinobi.backends.recording import RecordingBackend
from shinobi.cli import main
from shinobi.provenance import RunManifest, StepRecord
from shinobi.steps import register_step_backend

_DIGEST = "sha256:" + "a" * 64

# Imported in-process by _resolve_target, so the "record" backend the test
# registers is visible to the cab it defines.
_RECIPE_SRC = """
from pydantic import BaseModel

from shinobi.steps.schema import Cab, Recipe


class I(BaseModel):
    x: int = 0


class O(BaseModel):
    pass


step1 = Cab(name="step1", command="true", image="alpine:3.19", backend="record",
            inputs_model=I, outputs_model=O)
rec = Recipe(name="rec", inputs_model=I, outputs_model=O)
rec.add_step("step1", step1, x=rec.inputs.x)
"""


@pytest.fixture
def recipe_file(tmp_path):
    path = tmp_path / "replay_recipe.py"
    path.write_text(_RECIPE_SRC)
    return path


@pytest.fixture
def recorder():
    recorder = RecordingBackend()
    register_step_backend("record", recorder)
    return recorder


def _manifest(recipe_file, *, target=..., digest=_DIGEST, inputs=None):
    """A frozen run of `rec`: one containerized step, digest-pinned unless
    `digest=None`. `target=...` (default) means "record the real target".
    """
    if target is ...:
        target = f"{recipe_file}:rec"
    return RunManifest(
        shinobi_version="0",
        target=target,
        generated_at=datetime.now(timezone.utc),
        backend="record",
        returncode=0,
        root=StepRecord(
            name="rec",
            kind="recipe",
            returncode=0,
            cached=False,
            inputs=inputs or {"x": 3},
            outputs={},
            steps=[
                StepRecord(
                    name="step1",
                    kind="cab",
                    returncode=0,
                    cached=False,
                    image="alpine:3.19",
                    image_digest=digest,
                    containerized=True,
                    inputs={"x": 3},
                    outputs={},
                )
            ],
        ),
    )


def _write(manifest, tmp_path):
    return manifest.write(tmp_path / "rec.run.json")


def test_replay_forces_pinned_image_and_recorded_inputs(tmp_path, recipe_file, recorder):
    mpath = _write(_manifest(recipe_file), tmp_path)
    result = CliRunner().invoke(main, ["replay", str(mpath)])
    assert result.exit_code == 0, result.output
    ((cab, _argv, inputs),) = recorder.calls
    assert cab.image == f"alpine@{_DIGEST}"  # the digest that originally ran
    assert inputs["x"] == 3  # the manifest's recorded inputs


def test_replay_missing_target_errors(tmp_path, recipe_file, recorder):
    mpath = _write(_manifest(recipe_file, target=None), tmp_path)
    result = CliRunner().invoke(main, ["replay", str(mpath)])
    assert result.exit_code != 0
    assert "--target" in result.output
    assert not recorder.calls


def test_replay_target_override(tmp_path, recipe_file, recorder):
    mpath = _write(_manifest(recipe_file, target=None), tmp_path)
    result = CliRunner().invoke(main, ["replay", str(mpath), "--target", f"{recipe_file}:rec"])
    assert result.exit_code == 0, result.output
    assert recorder.calls


def test_replay_refuses_unpinned_manifest(tmp_path, recipe_file, recorder):
    mpath = _write(_manifest(recipe_file, digest=None), tmp_path)
    result = CliRunner().invoke(main, ["replay", str(mpath)])
    assert result.exit_code != 0
    assert "step1" in result.output and "--allow-unpinned" in result.output
    assert not recorder.calls


def test_replay_allow_unpinned_runs_original_ref(tmp_path, recipe_file, recorder):
    mpath = _write(_manifest(recipe_file, digest=None), tmp_path)
    result = CliRunner().invoke(main, ["replay", str(mpath), "--allow-unpinned"])
    assert result.exit_code == 0, result.output
    ((cab, _argv, _inputs),) = recorder.calls
    assert cab.image == "alpine:3.19"  # unpinned step keeps its original ref


def test_replay_of_a_manifest_only_run(tmp_path, recipe_file, container_double, monkeypatch):
    """A run recorded without pinning is refused like any unpinned one, and
    the replay itself pins even though the config still says not to.
    """
    runs = tmp_path / "runs"
    monkeypatch.setenv("SHINOBI_PROVENANCE__DIR", str(runs))
    monkeypatch.setenv("SHINOBI_PROVENANCE__MANIFEST", "true")
    result = CliRunner().invoke(main, ["run", f"{recipe_file}:rec", "--x", "3"])
    assert result.exit_code == 0, result.output
    (mpath,) = runs.glob("*.run.json")

    result = CliRunner().invoke(main, ["replay", str(mpath)])
    assert result.exit_code != 0
    assert "unpinned steps: step1" in result.output
    assert container_double.pins == [False]

    result = CliRunner().invoke(main, ["replay", str(mpath), "--allow-unpinned"])
    assert result.exit_code == 0, result.output
    assert container_double.pins == [False, True]


# -- venv steps: always unpinned, so replay refuses without --allow-unpinned --

_VENV_RECIPE_SRC = """
from pydantic import BaseModel

from shinobi.steps.schema import Cab, Recipe


class I(BaseModel):
    x: int = 0


class O(BaseModel):
    pass


step1 = Cab(name="step1", command="true", backend="record",
            inputs_model=I, outputs_model=O)
rec = Recipe(name="rec", inputs_model=I, outputs_model=O)
rec.add_step("step1", step1, x=rec.inputs.x)
"""


@pytest.fixture
def venv_recipe_file(tmp_path):
    path = tmp_path / "replay_venv_recipe.py"
    path.write_text(_VENV_RECIPE_SRC)
    return path


def _venv_manifest(recipe_file):
    return RunManifest(
        shinobi_version="0",
        target=f"{recipe_file}:rec",
        generated_at=datetime.now(timezone.utc),
        backend="record",
        returncode=0,
        root=StepRecord(
            name="rec",
            kind="recipe",
            returncode=0,
            cached=False,
            inputs={"x": 3},
            outputs={},
            steps=[
                StepRecord(
                    name="step1",
                    kind="cab",
                    returncode=0,
                    cached=False,
                    venv="/opt/env",
                    venv_digest="b" * 64,
                    containerized=False,
                    inputs={"x": 3},
                    outputs={},
                )
            ],
        ),
    )


def test_replay_refuses_venv_manifest(tmp_path, venv_recipe_file, recorder):
    mpath = _write(_venv_manifest(venv_recipe_file), tmp_path)
    result = CliRunner().invoke(main, ["replay", str(mpath)])
    assert result.exit_code != 0
    assert "step1" in result.output and "--allow-unpinned" in result.output
    assert not recorder.calls


def test_replay_venv_allow_unpinned_runs(tmp_path, venv_recipe_file, recorder):
    mpath = _write(_venv_manifest(venv_recipe_file), tmp_path)
    result = CliRunner().invoke(main, ["replay", str(mpath), "--allow-unpinned"])
    assert result.exit_code == 0, result.output
    assert recorder.calls
    ((cab, _argv, _inputs),) = recorder.calls
    assert cab.venv == "/opt/env"  # recorded venv is applied even if current declaration has none


def test_replay_recipe_shape_mismatch_errors(tmp_path, recipe_file, recorder):
    manifest = _manifest(recipe_file)
    manifest.root.steps.append(
        StepRecord(
            name="gone",
            kind="cab",
            returncode=0,
            cached=False,
            inputs={},
            outputs={},
        )
    )
    mpath = _write(manifest, tmp_path)
    result = CliRunner().invoke(main, ["replay", str(mpath)])
    assert result.exit_code != 0
    assert "gone" in result.output
    assert not recorder.calls


def test_replay_emits_new_manifest_with_target(tmp_path, recipe_file, recorder, monkeypatch):
    runs = tmp_path / "runs"
    monkeypatch.setenv("SHINOBI_PROVENANCE__DIR", str(runs))
    mpath = _write(_manifest(recipe_file), tmp_path)
    result = CliRunner().invoke(main, ["replay", str(mpath)])
    assert result.exit_code == 0, result.output
    files = list(runs.glob("rec.*.run.json"))
    assert files, "a replay is itself a provenance run and must emit a manifest"
    assert json.loads(files[-1].read_text())["target"] == f"{recipe_file}:rec"


def test_replay_invalid_manifest_inputs_error(tmp_path, recipe_file, recorder):
    mpath = _write(_manifest(recipe_file, inputs={"x": "abc"}), tmp_path)
    result = CliRunner().invoke(main, ["replay", str(mpath)])
    assert result.exit_code != 0
    assert "manifest inputs" in result.output
    assert not recorder.calls


def test_replay_refuses_a_bare_scope_target(tmp_path, recipe_file, recorder):
    bare = tmp_path / "replay_bare.py"
    bare.write_text(
        "from pydantic import BaseModel\n"
        "from shinobi.steps.schema import Scope\n"
        "class I(BaseModel):\n"
        "    x: int = 0\n"
        "class O(BaseModel):\n"
        "    pass\n"
        "bare = Scope(name='bare', inputs_model=I, outputs_model=O)\n"
    )
    mpath = _write(_manifest(recipe_file), tmp_path)
    result = CliRunner().invoke(main, ["replay", str(mpath), "--target", f"{bare}:bare"])
    assert result.exit_code != 0
    assert isinstance(result.exception, SystemExit)
    assert f"Error: '{bare}:bare' is a bare Scope with no function to run" in result.output
    assert not recorder.calls


def test_replay_unreadable_manifest_errors(tmp_path, recorder):
    bad = tmp_path / "bad.run.json"
    bad.write_text("{not json")
    result = CliRunner().invoke(main, ["replay", str(bad)])
    assert result.exit_code != 0
    assert "cannot read run manifest" in result.output


# -- failed runs --

_FAILING_SRC = """
from pathlib import Path

from pydantic import BaseModel

from shinobi.steps.schema import Cab, Recipe


class E(BaseModel):
    pass


ok = Cab(name="ok", command="true", inputs_model=E, outputs_model=E)
flaky = Cab(name="flaky", command=str(Path(__file__).parent / "flaky"), inputs_model=E, outputs_model=E)
last = Recipe(name="last", inputs_model=E, outputs_model=E, max_workers=1)
last.add_step("ok", ok)
last.add_step("flaky", flaky)
first = Recipe(name="first", inputs_model=E, outputs_model=E, max_workers=1)
first.add_step("flaky", flaky)
first.add_step("ok", ok)
"""


@pytest.mark.parametrize("target, recorded_all", [("flaky", True), ("last", True), ("first", False)])
def test_replay_of_a_failed_run_needs_every_step_recorded(tmp_path, monkeypatch, target, recorded_all):
    runs = tmp_path / "runs"
    monkeypatch.setenv("SHINOBI_PROVENANCE__DIR", str(runs))
    monkeypatch.setenv("SHINOBI_PROVENANCE__MANIFEST", "true")
    (tmp_path / "failing_recipe.py").write_text(_FAILING_SRC)
    tool = tmp_path / "flaky"
    tool.write_text("#!/bin/sh\nexit 5\n")
    tool.chmod(0o755)
    result = CliRunner().invoke(main, ["run", f"{tmp_path}/failing_recipe.py:{target}"])
    assert result.exit_code == 1, result.output
    (path,) = runs.glob("*.run.json")
    assert json.loads(path.read_text())["returncode"] == 5

    tool.write_text("#!/bin/sh\nexit 0\n")
    result = CliRunner().invoke(main, ["replay", str(path)])
    assert (result.exit_code == 0) is recorded_all, result.output
    assert len(list(runs.glob("*.run.json"))) == (2 if recorded_all else 1)
    if not recorded_all:
        assert "step(s) ['ok'] are not in the manifest" in result.output
