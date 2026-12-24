"""Qualify the MSv4 visibility profile against independent producer outputs."""

import os
from pathlib import Path
import subprocess

import pytest

from shinobi._state_adapter import MSV4_SCHEMA
from shinobi.dataset_state import DatasetStateStore
from shinobi.datasets import MSV4_STRUCTURAL_PROFILE
from shinobi.msv4 import MSv4Status, inspect_msv4
from shinobi.state_codecs import LosslessProfile
from shinobi.state_precision import DerivedStateStore, PrecisionPolicy
from tests._state_ms import make_state_ms


def _physical_members(zarr, path):
    return {name for name, _ in zarr.open_group(path, mode="r", use_consolidated=False).members(max_depth=None)}


def _assert_conformance(zarr, path):
    result = inspect_msv4(path)
    assert result.status is MSv4Status.VALID, result.message
    assert set(result.nodes) == _physical_members(zarr, path)
    assert result.expected.profile == MSV4_STRUCTURAL_PROFILE
    assert result.expected.profile != MSV4_SCHEMA


def test_state_variants_conform(tmp_path, monkeypatch):
    pytest.importorskip("casacore.tables")
    pytest.importorskip("msutils")
    pytest.importorskip("xarray_ms")
    zarr = pytest.importorskip("zarr")
    from tests.test_state_precision import _precision_source

    monkeypatch.setenv("SHINOBI_OWNERSHIP_REGISTRY", str(tmp_path / "owners.json"))
    source = _precision_source(tmp_path / "source.ms")
    store = DatasetStateStore(tmp_path / "store", cache_dir=tmp_path / "cache")
    default = store.export(source, block_rows=2)
    lossless = store.export(source, block_rows=2, lossless_profile=LosslessProfile(codec="gzip", chunk_rows=2))
    default_path = store._load(default.state_id, default.representation_id)[0] / "msv4.zarr"
    lossless_path = store._load(lossless.state_id, lossless.representation_id)[0] / "msv4.zarr"
    (visibility,) = (name for name in _physical_members(zarr, default_path) if name.endswith("/VISIBILITY"))
    derived = store.derive_precision(default.state_id, PrecisionPolicy(arrays=(visibility,), keep_bits=10, atol=0.1, rtol=0.1), representation_id=default.representation_id)
    precision_path = DerivedStateStore(store)._load(derived.derived_id, derived.representation_id)[0] / "msv4.zarr"
    for path in (default_path, lossless_path, precision_path):
        _assert_conformance(zarr, path)


def test_xradio_conversion_conforms(tmp_path):
    configured = os.environ.get("SHINOBI_MSV4_XRADIO_MSUTILS")
    if configured is None:
        pytest.skip("set SHINOBI_MSV4_XRADIO_MSUTILS to the absolute msutils convert binary in the pinned xradio environment")
    producer = Path(configured)
    assert producer.is_absolute() and producer.is_file() and os.access(producer, os.X_OK), f"invalid configured xradio producer: {producer}"
    import zarr

    source = make_state_ms(tmp_path / "source.ms")
    target = tmp_path / "xradio.zarr"
    conversion = subprocess.run([str(producer), "convert", str(source), str(target), "--no-pointing"], capture_output=True, text=True, timeout=120)
    assert conversion.returncode == 0, conversion.stdout + conversion.stderr
    _assert_conformance(zarr, target)
