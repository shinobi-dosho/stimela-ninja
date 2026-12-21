"""The physical Slurm gates must still compile.

The gates under ``tests/slurm_physical`` run only on a real cluster, so a
compiler change that refuses their recipes goes unnoticed until someone next
runs one there: M1 and M2-cache stopped compiling for two months once worker
offload began requiring statically known write targets. These tests take each
pysteps gate as far as submission preparation, with a stand-in image and an
empty tool venv, and stop before ``sbatch``. They also check each step's frozen
backend: a gate step that relied on the default backend kept compiling when the
default became Apptainer, and then failed on the cluster for want of an image.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from shinobi.config import AppConfig
from shinobi.offload.bundle import freeze_recipe
from shinobi.offload.slurm import prepare_worker_slurm
from tests.slurm_physical import run_m1, run_m2_cache, run_m3

SOURCE_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def environment(tmp_path_factory):
    root = tmp_path_factory.mktemp("physical-gate")
    image = root / "image.sif"
    image.write_text("stand-in: preparation records a local image file's digest")
    tool_venv = root / "tool-venv"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(tool_venv)], check=True)
    return image, tool_venv


def _m1(workspace, image, tool_venv, *, fail=False):
    return run_m1.recipe(image, tool_venv, fail=fail), {}, AppConfig()


def _m2_cache(workspace, image, tool_venv):
    return run_m2_cache.recipe("v1", image, tool_venv), {}, AppConfig.model_validate({"cache": {"enabled": True, "dir": str(workspace.parent / "cache")}})


def _m3(workspace, image, tool_venv):
    (workspace / "obs.ms").mkdir()
    config = AppConfig.model_validate({"cache": {"enabled": True, "dir": str(workspace.parent / "cache")}})
    return run_m3.recipe(workspace, image, tool_venv, seed="one"), {"ms": workspace / "obs.ms"}, config


@pytest.mark.parametrize(
    ("build", "native_steps"),
    [
        pytest.param(_m1, {"binary"}, id="m1"),
        pytest.param(lambda *a: _m1(*a, fail=True), {"binary"}, id="m1-fail"),
        pytest.param(_m2_cache, {"write", "left", "right", "unrelated"}, id="m2-cache"),
        pytest.param(_m3, {"split", "report-a", "report-b"}, id="m3"),
    ],
)
def test_physical_gate_prepares_for_submission(tmp_path, environment, build, native_steps, monkeypatch):
    # The suite's native default would hide a gate step that names no backend.
    monkeypatch.delenv("SHINOBI_BACKEND__DEFAULT")
    image, tool_venv = environment
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    recipe, inputs, config = build(workspace, image, tool_venv)

    bundle = freeze_recipe(recipe, inputs, config=config, workspace=workspace, code_roots=(SOURCE_ROOT,))
    workflow = prepare_worker_slurm(bundle, submission_root=tmp_path / "submissions", worker_python=Path(sys.executable))

    backends = {**dict.fromkeys(native_steps, "native"), "image": "apptainer", "venv": "venv"}
    assert sorted(job.name for job in workflow.jobs) == sorted(backends)
    assert {step.name: step.backend for step in bundle.steps} == backends
