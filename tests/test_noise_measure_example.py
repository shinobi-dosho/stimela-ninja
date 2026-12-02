"""The noise example's Python steps declare their products and measurements."""

import importlib
from pathlib import Path

import pytest

from shinobi.fits_access import fits_product_fields, scope_has_fits_contract


@pytest.fixture
def example(monkeypatch):
    root = Path(__file__).resolve().parents[1] / "examples" / "noise_comparison"
    monkeypatch.syspath_prepend(str(root))
    return importlib.import_module("noise_pipeline")


def test_casa_fits_export_declares_fits_products(example):
    # FITS products, not direct FITS annotations, so the export claims no FITS
    # dataset authority and stays eligible for compile-and-offload.
    scope = example.export_dirty.step
    assert fits_product_fields(scope.outputs_model) == {"dirty", "psf"}
    assert not scope_has_fits_contract(scope)
    outputs = scope.outputs_model(dirty={"coordinates": {}, "value": "job/dirty.fits"}, psf={"coordinates": {}, "value": "job/psf.fits"}, metadata="job/metadata.json")
    assert outputs.dirty.value == Path("job/dirty.fits") and outputs.psf.value == Path("job/psf.fits")
