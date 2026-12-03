"""The noise example's Python steps declare their products and measurements."""

import csv
import importlib
import inspect
import json
from pathlib import Path

import pytest
from dosho import images

from shinobi.cache import path_fields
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


def test_measure_runs_in_base_astro_on_plain_directories(example):
    scope = example.measure.step
    assert scope.image == images.BASE_ASTRO
    assert path_fields(scope.inputs_model) == {"directories"}
    # A local step's cache identity is its own source, so the measurement
    # helpers live inside it.
    source = inspect.getsource(example.measure.func.__wrapped__)
    assert all(f"def {name}(" in source for name in ("half_power_widths", "fit_psf", "measure_pair", "wsclean_robust"))


def _case(path, instrument, rows):
    path.write_text(json.dumps({"instrument": instrument, "declination_deg": -15, "noise_pixels": 32, "rows": rows}))
    return path


def _row(imager, robust, variant="default"):
    return {
        "dirty": f"{imager}/dirty.fits",
        "noise_std": 1.5,
        "noise_region": {"size_pixels": 32, "center_pixel_zero_based": [31, 32]},
        "direct": {"major_arcsec": 3.0, "minor_arcsec": 2.0},
        "fits": [{"cutoff": 0.2, "major_arcsec": 3.1, "converged": True}, {"cutoff": 0.5, "major_arcsec": 3.2, "converged": False}],
        "fit_width_spread_fraction": [0.1, 0.2],
        "native_beam": {"BMAJ": None},
        "instrument": "meerkat",
        "declination_deg": -15,
        "mode": "continuum",
        "imager": imager,
        "variant": variant,
        "robust": robust,
    }


def test_gather_tabulates_case_metrics(example, tmp_path):
    first = _case(tmp_path / "a.json", "meerkat", [_row("wsclean", 0.0), _row("casa", 0.0)])
    second = _case(tmp_path / "b.json", "meerkat", [_row("wsclean", 0.0, "rank-filter-off")])
    table_json, table_csv = tmp_path / "out" / "metrics.json", tmp_path / "out" / "metrics.csv"
    output = example.gather.func.__wrapped__(metrics=[first, second], table_json=str(table_json), table_csv=str(table_csv))
    assert (output.table_json, output.table_csv) == (table_json, table_csv)
    table = json.loads(table_json.read_text())
    assert [row["variant"] for row in table["rows"]] == ["default", "default", "rank-filter-off"]
    assert [(case["metrics"], case["rows"]) for case in table["cases"]] == [(str(first), 2), (str(second), 1)]
    with table_csv.open(newline="") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
    assert reader.fieldnames[:6] == ["instrument", "declination_deg", "mode", "imager", "variant", "robust"]
    assert {"noise_region_center_pixel_zero_based_0", "fit_0.2_major_arcsec", "fit_0.5_converged", "fit_width_spread_fraction_major", "native_beam_BMAJ"} <= set(reader.fieldnames)
    assert "fits" not in reader.fieldnames and "noise_region" not in reader.fieldnames
    assert [row["imager"] for row in rows] == ["wsclean", "casa", "wsclean"]
    assert rows[0]["fit_width_spread_fraction_minor"] == "0.2" and rows[0]["native_beam_BMAJ"] == ""
    _case(second, "meerkat", [_row("casa", 0.0)])
    with pytest.raises(ValueError, match="duplicate measurement"):
        example.gather.func.__wrapped__(metrics=[first, second], table_json=str(table_json), table_csv=str(table_csv))


def _pair(np, fits, folder, files, robust, *, weighting=None, unit="Jy/beam", seed=0):
    # A 64-pixel Gaussian PSF (1-arcsec pixels) and a Gaussian-noise dirty image.
    folder.mkdir(parents=True)
    yy, xx = np.indices((64, 64)) - 32
    header = fits.Header({"CDELT1": -1 / 3600, "CDELT2": 1 / 3600, "CRPIX1": 33, "CRPIX2": 33, "BUNIT": unit})
    if weighting is not None:
        header["WSCWEIGH"] = weighting
    noise = np.random.default_rng(seed).normal(scale=1e-5, size=(64, 64))
    fits.writeto(folder / files[0], noise, header)
    fits.writeto(folder / files[1], np.exp(-0.5 * ((xx / 3.0) ** 2 + (yy / 2.0) ** 2)), header)
    settings = {"niter": 0, "stokes": "I", "specmode": "mfs", "pbcor": False, "robust": robust}
    (folder / "metadata.json").write_text(json.dumps({"settings": settings}))
    return folder


def test_measure_labels_and_checks_pairs(example, tmp_path):
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    fits = pytest.importorskip("astropy.io.fits")
    third = -4 / 3
    job = tmp_path / "continuum" / "robust-1"
    directories = [
        # WSCWEIGH may carry only six significant digits of the robust value.
        _pair(np, fits, job / "wsclean", ("image-dirty.fits", "image-psf.fits"), third, weighting="Briggs'(-1.33333)"),
        _pair(np, fits, job / "ddfacet", ("image.dirty.fits", "image.psf.fits"), third, seed=1),
        _pair(np, fits, job / "casa", ("dirty.fits", "psf.fits"), third, unit="", seed=2),
        _pair(np, fits, tmp_path / "continuum-rank-filter-off" / "robust-1" / "wsclean", ("image-dirty.fits", "image-psf.fits"), third, weighting="Briggs'(-1.33333)", seed=3),
    ]
    inputs = {
        "instrument": "meerkat",
        "declination": -15,
        "directories": directories,
        "modes": ["continuum"] * 4,
        "robust": [third] * 4,
        "variants": ["default"] * 3 + ["rank-filter-off"],
        "noise_pixels": 32,
        "metrics": str(tmp_path / "metrics.json"),
    }
    output = example.measure.func.__wrapped__(**inputs)
    result = json.loads(output.metrics.read_text())
    assert (result["instrument"], result["declination_deg"], result["noise_pixels"]) == ("meerkat", -15, 32)
    rows = result["rows"]
    assert [(row["imager"], row["variant"], row["robust"], row["mode"]) for row in rows] == [
        ("wsclean", "default", third, "continuum"),
        ("ddfacet", "default", third, "continuum"),
        ("casa", "default", third, "continuum"),
        ("wsclean", "rank-filter-off", third, "continuum"),
    ]
    assert all(row["noise_std"] == pytest.approx(1e-5, rel=0.2) for row in rows)
    assert all(row["direct"]["major_arcsec"] == pytest.approx(3.0 * 2.3548, rel=0.02) for row in rows)
    assert all(row["fits"][1]["minor_arcsec"] == pytest.approx(2.0 * 2.3548, rel=0.02) for row in rows)
    casa = rows[2]
    assert casa["fits_unit"] == "" and casa["unit"] == "Jy/beam" and casa["unit_source"].startswith("CASA tclean residual contract")
    assert rows[0]["unit"] == "Jy/beam" and rows[0]["unit_source"] == "FITS BUNIT"

    with pytest.raises(ValueError, match="does not match robust 0.5"):
        example.measure.func.__wrapped__(**{**inputs, "robust": [0.5] * 4})
    with pytest.raises(ValueError, match="equal lengths"):
        example.measure.func.__wrapped__(**{**inputs, "variants": ["default"]})
    casa_metadata = directories[2] / "metadata.json"
    recorded = json.loads(casa_metadata.read_text())
    casa_metadata.write_text(json.dumps({"settings": {**recorded["settings"], "robust": 0.5}}))
    with pytest.raises(ValueError, match="tclean robust 0.5 does not match robust"):
        example.measure.func.__wrapped__(**inputs)
    casa_metadata.unlink()
    with pytest.raises(ValueError, match=f"missing CASA metadata.json in {directories[2]}"):
        example.measure.func.__wrapped__(**inputs)
    casa_metadata.write_text(json.dumps(recorded))
    (directories[1] / "image.psf.fits").unlink()
    with pytest.raises(ValueError, match="missing dirty image or PSF"):
        example.measure.func.__wrapped__(**inputs)
