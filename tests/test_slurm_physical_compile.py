"""The physical Slurm gates must still compile.

The gates under ``tests/slurm_physical`` run only on a real cluster, so a
compiler change that refuses their recipes goes unnoticed until someone next
runs one there. These tests take each pystep gate as far as submission
preparation, with a stand-in image and an empty tool venv. For the dataset
gates, freezing alone checks that host tools and the optional FITS image
select their intended backends without relying on the suite's native default.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from shinobi.config import AppConfig, BackendConfig
from shinobi.offload.bundle import freeze_recipe
from shinobi.offload.slurm import prepare_worker_slurm
from tests.slurm_physical import run_fits, run_m1, run_m2_cache, run_m3, run_m4_msv2, run_m5_lists

SOURCE_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def environment(tmp_path_factory):
    root = tmp_path_factory.mktemp("physical-gate")
    image = root / "image.sif"
    image.write_text("stand-in: preparation records a local image file's digest")
    tool_venv = root / "tool-venv"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(tool_venv)], check=True)
    return image, tool_venv


@pytest.fixture
def gate_config():
    # The suite's native default would hide a gate step that names no backend.
    return AppConfig(backend=BackendConfig())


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
    monkeypatch.delenv("SHINOBI_BACKEND", raising=False)
    monkeypatch.delenv("SHINOBI_BACKEND__DEFAULT", raising=False)
    image, tool_venv = environment
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    recipe, inputs, config = build(workspace, image, tool_venv)

    bundle = freeze_recipe(recipe, inputs, config=config, workspace=workspace, code_roots=(SOURCE_ROOT,))
    workflow = prepare_worker_slurm(bundle, submission_root=tmp_path / "submissions", worker_python=Path(sys.executable))

    backends = {**dict.fromkeys(native_steps, "native"), "image": "apptainer", "venv": "venv"}
    assert sorted(job.name for job in workflow.jobs) == sorted(backends)
    assert {step.name: step.backend for step in bundle.steps} == backends


def _frozen_backends(recipe, inputs, workspace, config):
    bundle = freeze_recipe(recipe, inputs, config=config, workspace=workspace, code_roots=(SOURCE_ROOT,))
    return {step.name: step.backend for step in bundle.steps}


def test_m4_physical_gate_freezes_native_backends(tmp_path, gate_config):
    python = Path(sys.executable)
    target = tmp_path / "obs.ms"
    chain = run_m4_msv2.create_write_read(tmp_path, python)
    assert _frozen_backends(chain, {"target": target}, tmp_path, gate_config) == {
        "create": "native",
        "write": "native",
        "read": "native",
    }

    target.mkdir()
    mutation = run_m4_msv2.mutate(tmp_path, python, scan=9)
    assert _frozen_backends(mutation, {"ms": target}, tmp_path, gate_config) == {"write": "native"}


def test_m5_physical_gate_freezes_native_backends(tmp_path, gate_config):
    args = SimpleNamespace(casacore_python=Path(sys.executable))
    paths = [tmp_path / "part-0.ms", tmp_path / "part-1.ms"]
    for path in paths:
        path.mkdir()
    model = tmp_path / "sky-model.fits"
    model.touch()
    prediction = {
        "script": run_m5_lists.PREDICT,
        "executable": "wsclean",
        "options": "[]",
        "logfile": str(tmp_path / "predict-argv.json"),
        "model": model,
    }

    predict_and_read = run_m5_lists._recipe(args, tmp_path, prediction=prediction)
    assert _frozen_backends(predict_and_read, {"ms": paths}, tmp_path, gate_config) == {"predict": "native", "read": "native"}

    mutation = run_m5_lists._recipe(args, tmp_path, scans=[101, 202])
    assert _frozen_backends(mutation, {"ms": paths}, tmp_path, gate_config) == {"write": "native"}


@pytest.mark.parametrize("writer_backend", ["native", "apptainer"])
def test_fits_physical_gate_freezes_backends(tmp_path, gate_config, writer_backend):
    python = Path(sys.executable)
    target = tmp_path / "image.fits"
    image = tmp_path / "tool.sif" if writer_backend == "apptainer" else None
    if image is not None:
        image.touch()
    chain = run_fits.create_write_read(tmp_path, python, image)
    assert _frozen_backends(chain, {"target": target}, tmp_path, gate_config) == {
        "create": "native",
        "write": writer_backend,
        "read": "native",
    }

    target.touch()
    mutation = run_fits.mutate(tmp_path, python, value=9, image=image)
    assert _frozen_backends(mutation, {"file": target}, tmp_path, gate_config) == {"write": writer_backend}
