"""Format declarations and unavailable-inspector behavior without optional stacks."""

import builtins
import subprocess
import sys
import textwrap

import pytest

from shinobi.fits import FITSStatus, inspect_fits_image, inspect_fits_table
from tests._msv4_fixtures import make_msv4


def test_declarations_work_without_optional_imports(tmp_path):
    store = make_msv4(tmp_path / "visibilities", consolidated=True)
    code = textwrap.dedent("""
        import builtins
        import json
        import sys
        from pathlib import Path

        optional = {'astropy', 'casacore', 'zarr', 'xarray', 'xarray_ms', 'msutils', 'numpy'}
        original_import = builtins.__import__

        def blocked_import(name, *args, **kwargs):
            if name.split('.')[0] in optional:
                raise AssertionError(f'declaration imported optional dependency: {name}')
            return original_import(name, *args, **kwargs)

        builtins.__import__ = blocked_import

        from pydantic import BaseModel
        from shinobi import MSv2, MSv4, FITSImage, FITSTable
        from shinobi.msv4 import inspect_msv4

        class Inputs(BaseModel):
            ms: MSv2
            ms4: MSv4
            image: FITSImage
            table: FITSTable

        paths = {'ms': 'future.ms', 'ms4': sys.argv[1], 'image': 'future-image.fits', 'table': 'future-table.fits'}
        model = Inputs(**paths)
        assert model.model_dump() == {name: Path(value) for name, value in paths.items()}
        assert json.loads(model.model_dump_json()) == paths
        properties = Inputs.model_json_schema()['properties']
        for name, kind, profile in (
            ('ms', 'measurement-set-v2', 'msv2-structural/v1'),
            ('ms4', 'measurement-set-v4', 'shinobi-msv4-zarr3-visibility/v1'),
            ('image', 'fits-image', 'fits-image/v1'),
            ('table', 'fits-table', 'fits-table/v1'),
        ):
            assert properties[name]['format'] == 'path'
            assert properties[name]['x-shinobi-dataset'] == {'kind': kind, 'profile': profile}
        observation = inspect_msv4(model.ms4)
        assert observation.valid, observation
        assert not any(name.split('.')[0] in optional for name in sys.modules)
    """)
    result = subprocess.run([sys.executable, "-c", code, str(store)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("inspect", [inspect_fits_image, inspect_fits_table])
@pytest.mark.parametrize("error", [ImportError("No module named 'astropy'"), OSError("shared library cannot be loaded")])
def test_fits_inspector_unavailable_is_actionable(tmp_path, monkeypatch, inspect, error):
    candidate = tmp_path / "candidate.fits"
    candidate.touch()
    original_import = builtins.__import__

    def unavailable(name, *args, **kwargs):
        if name.split(".")[0] == "astropy":
            raise error
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", unavailable)
    descriptor = inspect(candidate)
    assert descriptor.status is FITSStatus.INSPECTOR_UNAVAILABLE
    assert str(error) in descriptor.message
    assert "install stimela-ninja[fits] in the inspection environment" in descriptor.message
