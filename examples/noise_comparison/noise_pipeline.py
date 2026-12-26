"""Compare dirty images and PSFs from the same simulated noise.

settings.yaml supplies the settings; each scalar one is also a `stimela-ninja run`
option that overrides the file. Python loops declare the experiment; Shinobi schedules
its simulations, imaging jobs and measurements.

The CASA and measurement steps run this whole file inside their images, where
Shinobi, Dosho and Pydantic are inert stubs. Host-only imports stay inside
`recipe`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any, Literal

import dosho
from dosho import images
from pydantic import BaseModel, Field, ValidationInfo, field_validator, model_validator
from shinobi import DatasetAccess, DatasetMode, FITSImage, MSv2, ProductMember, Recipe, pystep, recipe_builder
from shinobi.steps.schema import OutputRef


# tclean keywords that casa_dirty sets for each job. A string, because a
# compiled (Slurm) pystep can capture only scalar literal globals.
CASA_JOB_KEYWORDS = "vis imagename datacolumn spw imsize cell weighting robust"

# Steps of one case that declare resources, named without the case prefix.
StepKind = Literal["simulate", "wsclean", "ddfacet", "casa", "casa_fits", "wsclean_controls", "measure"]


class ArraySettings(BaseModel):
    # Simms YAML layout, including the array centre.
    layout: Path
    sefd: float = Field(gt=0)
    # Passed to simms as written, e.g. 1376MHz.
    first_channel: str
    dpix: float = Field(gt=0)
    npix: int = Field(default=512, ge=32)

    @field_validator("layout")
    @classmethod
    def _layout_exists(cls, layout: Path) -> Path:
        if not layout.is_file():
            raise ValueError(f"supply an existing Simms layout: {layout}")
        return layout


class Settings(BaseModel):
    arrays: dict[Annotated[str, Field(pattern=r"^[a-z0-9-]+$")], ArraySettings] = Field(min_length=1)
    declinations: list[Annotated[int, Field(ge=-90, le=90)]] = Field(min_length=1)
    robust: list[Annotated[float, Field(ge=-2, le=2)]] = Field(min_length=1)
    # Names from `arrays` to run, in `arrays` order; None runs them all. A
    # later settings file merges into the `arrays` mapping and cannot remove
    # an entry, so this list selects arrays instead.
    selected_arrays: list[str] | None = Field(default=None, min_length=1)
    # Declinations (among `declinations`) whose continuum WSClean jobs are
    # repeated with the weighting rank filter off, as controls.
    control_declinations: list[Annotated[int, Field(ge=-90, le=90)]] = Field(default_factory=lambda: [-15])
    # Side of the central square in which image noise is measured.
    noise_pixels: int = Field(default=256, ge=2)
    # Four 16-MHz channels (64 MHz) is a configurable working assumption.
    nchan: int = Field(default=4, ge=2)
    single_channel: int = Field(default=0, ge=0)
    threads: int = Field(default=2, ge=1)
    # Declared CPU resources are the binding limit on concurrent tasks.
    max_workers: int = Field(default=16, ge=1)
    # Memory each job of a step declares, e.g. "4GiB". A container runtime
    # enforces it as a hard limit and the scheduler admits against it; a step
    # left out declares none.
    memory: dict[StepKind, str] = Field(default_factory=dict)
    # Used only by noise_slurm.py: site routing and resources for each case's
    # allocation, and the number of cases running at once.
    sbatch_opts: dict[str, str] = Field(default_factory=dict)
    max_parallel: int = Field(default=3, ge=1)
    ra: str = "0h24m20s"
    # Simms finds the requested local hour angle near this reference epoch.
    reference_utc: str = "2024-03-14T12:00:00"
    duration_seconds: float = Field(default=14400.0, gt=0)
    integration_seconds: float = Field(default=32.0, gt=0)
    # None centres the requested duration on local transit.
    start_hour_angle: float | None = None
    # Simms writes this column and every imager reads it.
    column: str = "DATA"
    output_dir: Path = Path("noise-products")
    images: dict[str, str] = Field(default_factory=dict)
    # Fixed tool arguments; the recipe supplies only per-job values: MS,
    # weighting, channels and paths. They define the experiment, so each is
    # required. The cabs' inputs models check simms, wsclean and ddfacet when
    # the recipe is built; casa keywords reach tclean unchecked.
    simms: dict[str, Any]
    wsclean: dict[str, Any]
    ddfacet: dict[str, Any]
    casa: dict[str, Any]

    @field_validator("declinations", "control_declinations", "robust")
    @classmethod
    def _unique(cls, values: list[float], info: ValidationInfo) -> list[float]:
        # Duplicate robust values would only fail in the final gather.
        if len(set(values)) != len(values):
            raise ValueError(f"{info.field_name} must be unique")
        return values

    @model_validator(mode="after")
    def _consistent(self) -> Settings:
        if not (self.duration_seconds / self.integration_seconds).is_integer():
            raise ValueError("duration_seconds must be an exact number of integrations")
        if self.single_channel >= self.nchan:
            raise ValueError("single_channel must be smaller than nchan")
        if self.selected_arrays is not None:
            if len(set(self.selected_arrays)) != len(self.selected_arrays):
                raise ValueError("selected_arrays must be unique")
            if unknown := sorted(set(self.selected_arrays) - self.arrays.keys()):
                raise ValueError(f"selected_arrays: {', '.join(unknown)} not in arrays")
        if small := [name for name in self.instruments() if self.arrays[name].npix < self.noise_pixels]:
            raise ValueError(f"noise_pixels exceeds npix of {', '.join(small)}")
        # The main jobs keep WSClean's default rank filter; only the controls set it.
        if clash := sorted(self.wsclean.keys() & {"weighting_rank_filter", "weighting-rank-filter"}):
            raise ValueError(f"wsclean: {', '.join(clash)} is set only for the rank-filter-off controls")
        if clash := sorted(self.casa.keys() & set(CASA_JOB_KEYWORDS.split())):
            raise ValueError(f"casa: {', '.join(clash)} are set per job")
        return self

    def instruments(self) -> list[str]:
        """The selected array names, in `arrays` order."""
        return [name for name in self.arrays if self.selected_arrays is None or name in self.selected_arrays]


class NoInputs(BaseModel):
    pass


class CaseInputs(BaseModel):
    """Values that differ between array/declination cases."""

    instrument: str
    declination: int
    ms: Path
    layout: Path
    direction: str
    first_channel: str
    sefd: float
    npix: int
    dpix: float
    size: tuple[int, int]
    scale: str
    # One entry per imaging job.
    wsclean_prefix: list[str]
    wsclean_temp: list[str]
    ddfacet_output: list[str]
    ddfacet_cache: list[str]
    ddfacet_wisdom: list[str]
    ddfacet_montblanc: list[str]
    casa_products: list[str]
    casa_dirty: list[str]
    casa_psf: list[str]
    casa_metadata: list[str]
    # One entry per rank-filter-off control; empty for most cases.
    control_weight: list[tuple[str, float]]
    control_prefix: list[str]
    control_temp: list[str]
    manifest: str
    # Every imaging job's product directory: the main jobs, then the controls.
    directories: list[Path]
    # Labels for each directory's measurement, and the case's metrics file.
    pair_mode: list[str]
    pair_robust: list[float]
    pair_variant: list[str]
    metrics: str


def case_inputs(settings: Settings, instrument: str, dec: int) -> CaseInputs:
    """Output locations and array values for one array/declination case."""
    array = settings.arrays[instrument]
    directory = settings.output_dir / instrument / f"dec{dec:+d}"
    jobs = [directory / mode / f"robust-{index}" for mode in ("single", "continuum") for index in range(len(settings.robust))]
    controls_robust = list(settings.robust) if dec in settings.control_declinations else []
    controls = [directory / "continuum-rank-filter-off" / f"robust-{index}" for index in range(len(controls_robust))]
    labels = [(mode, value) for mode in ("single", "continuum") for value in settings.robust]
    pairs = [(job / imager, mode, value, "default") for job, (mode, value) in zip(jobs, labels) for imager in ("wsclean", "ddfacet", "casa")]
    pairs += [(job / "wsclean", "continuum", value, "rank-filter-off") for job, value in zip(controls, controls_robust)]
    return CaseInputs(
        instrument=instrument,
        declination=dec,
        ms=directory / "noise.ms",
        layout=array.layout.resolve(),
        direction=f"J2000,{settings.ra},{dec:+d}d0m0s",
        first_channel=array.first_channel,
        sefd=array.sefd,
        npix=array.npix,
        dpix=array.dpix,
        size=(array.npix, array.npix),
        scale=f"{array.dpix:g}asec",
        wsclean_prefix=[str(job / "wsclean/image") for job in jobs],
        wsclean_temp=[str(job / "wsclean-scratch") for job in jobs],
        ddfacet_output=[str(job / "ddfacet/image") for job in jobs],
        ddfacet_cache=[str(job / "ddfacet-scratch/cache") for job in jobs],
        ddfacet_wisdom=[str(job / "ddfacet-scratch/wisdom") for job in jobs],
        ddfacet_montblanc=[str(job / "ddfacet-scratch/montblanc.log") for job in jobs],
        casa_products=[str(job / "casa-native") for job in jobs],
        casa_dirty=[str(job / "casa/dirty.fits") for job in jobs],
        casa_psf=[str(job / "casa/psf.fits") for job in jobs],
        casa_metadata=[str(job / "casa/metadata.json") for job in jobs],
        control_weight=[("briggs", value) for value in controls_robust],
        control_prefix=[str(job / "wsclean/image") for job in controls],
        control_temp=[str(job / "wsclean-scratch") for job in controls],
        manifest=str(directory / "products.json"),
        directories=[pair[0] for pair in pairs],
        pair_mode=[pair[1] for pair in pairs],
        pair_robust=[pair[2] for pair in pairs],
        pair_variant=[pair[3] for pair in pairs],
        metrics=str(directory / "metrics.json"),
    )


def add_case(pipeline: Recipe, settings: Settings, case: dict[str, Any], prefix: str = "") -> None:
    """Declare one case: the simulation, three imagers, FITS export, controls, measurement and inventory.

    `case` maps each CaseInputs field to its value, or to an InputRef when the
    case is a branch recipe whose inputs supply those values (noise_slurm.py).
    `prefix` keeps step names unique when one recipe holds every case.
    """
    from pydantic import create_model
    from shinobi.cabs import adapt_definition
    from shinobi.resources import Resources

    # The catalogue calls --telescope a string. A Path annotation makes our
    # supplied layout an explicit, staged read input; the CLI is unchanged.
    telsim = adapt_definition(dosho.get("simms-telsim"))
    layout_inputs = create_model("LayoutTelsimInputs", __base__=telsim.inputs_model, telescope=(Path, ...))
    telsim = telsim.model_copy(update={"inputs_model": layout_inputs})
    wsclean = adapt_definition(dosho.get("wsclean-readonly"))
    ddfacet = adapt_definition(dosho.get("ddfacet-readonly"))
    first = len(pipeline.steps)

    def resources(step: str, cpus: int) -> Resources:
        return Resources(cpus=cpus, memory=settings.memory.get(step))

    # Centre the observation on local transit unless an HA is supplied.
    simulate = f"{prefix}simulate"
    pipeline.add_step(
        simulate,
        telsim,
        ms=case["ms"],
        telescope=case["layout"],
        direction=case["direction"],
        starttime=settings.reference_utc,
        startha=settings.start_hour_angle if settings.start_hour_angle is not None else -settings.duration_seconds / 7200.0,
        ntime=round(settings.duration_seconds / settings.integration_seconds),
        dtime=settings.integration_seconds,
        startfreq=case["first_channel"],
        nchan=settings.nchan,
        column=settings.column,
        sefd=case["sefd"],
        nworkers=settings.threads,
        resources=resources("simulate", settings.threads),
        **settings.simms,
    )
    shared_ms = OutputRef(step=simulate, field="ms")

    # Scatter uses zipped lists: each position is one imaging job.
    # Both modes read this SAME MS, with a different channel selection.
    modes = [mode for mode in ("single", "continuum") for _ in settings.robust]
    starts = [settings.single_channel if mode == "single" else 0 for mode in modes]
    ends = [settings.single_channel + 1 if mode == "single" else settings.nchan for mode in modes]

    pipeline.add_step(
        f"{prefix}wsclean",
        wsclean,
        scatter=["weight", "channel_range", "prefix", "temp_dir"],
        ms=[shared_ms],
        column=settings.column,
        weight=[("briggs", value) for value in settings.robust] * 2,
        channel_range=list(zip(starts, ends)),
        prefix=case["wsclean_prefix"],
        temp_dir=case["wsclean_temp"],
        size=case["size"],
        scale=case["scale"],
        threads=settings.threads,
        resources=resources("wsclean", settings.threads),
        **settings.wsclean,
    )
    pipeline.add_step(
        f"{prefix}ddfacet",
        ddfacet,
        scatter=["weight_robust", "selection_chan_start", "selection_chan_end", "output_name", "data_cache_dir", "cache_dir_wisdom_fftw", "montblanc_log_file"],
        data_ms=[shared_ms],
        data_col_name=settings.column,
        weight_robust=settings.robust * 2,
        selection_chan_start=starts,
        selection_chan_end=ends,
        output_name=case["ddfacet_output"],
        data_cache_dir=case["ddfacet_cache"],
        cache_dir_wisdom_fftw=case["ddfacet_wisdom"],
        montblanc_log_file=case["ddfacet_montblanc"],
        image_n_pix=case["npix"],
        image_cell=case["dpix"],
        parallel_ncpu=settings.threads,
        resources=resources("ddfacet", settings.threads),
        **settings.ddfacet,
    )
    casa = f"{prefix}casa"
    pipeline.add_step(
        casa,
        casa_dirty,
        scatter=["robust", "spw", "products"],
        ms=shared_ms,
        robust=settings.robust * 2,
        spw=[f"0:{start}~{end - 1}" for start, end in zip(starts, ends)],
        products=case["casa_products"],
        image_size=case["npix"],
        cell_arcsec=case["dpix"],
        column=settings.column,
        tclean=settings.casa,
        resources=resources("casa", 1),
    )
    # Fixed path outputs in a separate step preserve strict MS access.
    pipeline.add_step(
        f"{prefix}casa_fits",
        export_dirty,
        scatter=["products", "dirty", "psf", "metadata"],
        products=OutputRef(step=casa, field="products"),
        dirty=case["casa_dirty"],
        psf=case["casa_psf"],
        metadata=case["casa_metadata"],
        resources=resources("casa_fits", 1),
    )
    # Continuum WSClean controls with the weighting rank filter off. Every
    # case declares the step, so a Slurm branch serves all cases; a case
    # without controls scatters over empty lists.
    pipeline.add_step(
        f"{prefix}wsclean_controls",
        wsclean,
        scatter=["weight", "prefix", "temp_dir"],
        ms=[shared_ms],
        column=settings.column,
        weight=case["control_weight"],
        channel_range=(0, settings.nchan),
        prefix=case["control_prefix"],
        temp_dir=case["control_temp"],
        size=case["size"],
        scale=case["scale"],
        threads=settings.threads,
        weighting_rank_filter=0,
        resources=resources("wsclean_controls", settings.threads),
        **settings.wsclean,
    )
    producers = [f"{prefix}{tool}" for tool in ("wsclean", "ddfacet", "casa_fits", "wsclean_controls")]
    pipeline.add_step(
        f"{prefix}measure",
        measure,
        instrument=case["instrument"],
        declination=case["declination"],
        directories=case["directories"],
        modes=case["pair_mode"],
        robust=case["pair_robust"],
        variants=case["pair_variant"],
        noise_pixels=settings.noise_pixels,
        metrics=case["metrics"],
        resources=resources("measure", 1),
    )
    pipeline.steps[-1].after = producers
    pipeline.add_step(f"{prefix}inventory", inventory, manifest=case["manifest"], directories=case["directories"])
    pipeline.steps[-1].after = producers

    for ref in pipeline.steps[first:]:
        tool = ref.name.removeprefix(prefix)
        image_key = {"simulate": "simms", "casa": "casa-tasks", "casa_fits": "casa-tasks", "wsclean_controls": "wsclean", "measure": "base-astro"}.get(tool, tool)
        if image_key in settings.images:
            ref.step = ref.step.model_copy(update={"image": settings.images[image_key]})


@recipe_builder(inputs_model=Settings)
def recipe(settings: Settings) -> Recipe:
    """Declare all simulations and imaging jobs for the experiment."""
    pipeline = Recipe(name="array-noise", inputs_model=NoInputs, outputs_model=NoInputs, max_workers=settings.max_workers)
    cases = [case_inputs(settings, instrument, dec) for dec in settings.declinations for instrument in settings.instruments()]
    for case in cases:
        add_case(pipeline, settings, dict(case), prefix=f"{case.instrument}_dec{case.declination:+d}_")
    add_gather(pipeline, settings, cases, after=[ref.name for ref in pipeline.steps if ref.name.endswith("_measure")])
    return pipeline


def add_gather(pipeline: Recipe, settings: Settings, cases: list[CaseInputs], after: list[str], placement: Any = None) -> None:
    """Declare the step that tabulates every case's metrics once they exist."""
    output = settings.output_dir
    pipeline.add_step(
        "gather", gather, metrics=[Path(case.metrics) for case in cases], table_json=str(output / "metrics.json"), table_csv=str(output / "metrics.csv"), placement=placement
    )
    pipeline.steps[-1].after = after


# Minimal read-only CASA dirty imaging and a separate FITS export step.


class NativeOutputs(BaseModel):
    products: Path


class FitsOutputs(BaseModel):
    dirty: ProductMember[FITSImage]
    psf: ProductMember[FITSImage]
    metadata: Path


@pystep(image=getattr(images, "CASA_TASKS"), write_paths=["products"], dataset_accesses=[DatasetAccess(field="ms", mode=DatasetMode.READ)])
def casa_dirty(ctx, ms: MSv2, products: str, robust: float, spw: str, image_size: int, cell_arcsec: float, column: str, tclean: dict[str, Any]) -> NativeOutputs:
    """Run tclean with the fixed `tclean` keywords plus this job's values."""
    root = Path(products)
    root.mkdir(parents=True, exist_ok=True)
    job = {
        "vis": [str(ms)],
        "imagename": str(root / "image"),
        "datacolumn": column.lower(),
        "spw": spw,
        "imsize": [image_size, image_size],
        "cell": f"{cell_arcsec:g}arcsec",
        "weighting": "briggs",
        "robust": robust,
    }
    assert job.keys() == set(CASA_JOB_KEYWORDS.split())
    options = {**tclean, **job}
    ctx.import_func("tclean", "casatasks")(**options)
    (root / "settings.json").write_text(json.dumps(options, indent=2) + "\n")
    return NativeOutputs(products=root)


@pystep(image=getattr(images, "CASA_TASKS"), write_paths=["dirty", "psf", "metadata"])
def export_dirty(ctx, products: Path, dirty: str, psf: str, metadata: str) -> FitsOutputs:
    """At zero CLEAN iterations CASA's residual is the dirty noise image.

    Retain native header metadata, including beam fits if CASA provides them.
    Do not invent a beam or substitute a Gaussian for the measured PSF.
    """
    export = ctx.import_func("exportfits", "casatasks")
    imhead = ctx.import_func("imhead", "casatasks")
    import shutil
    import tempfile

    headers = {}
    export_telescopes = {}
    native_miscinfo = {}
    for kind, destination in (("residual", dirty), ("psf", psf)):
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        native = str(products / f"image.{kind}")
        headers[kind] = imhead(imagename=native, mode="list")
        telescope = headers[kind].get("telescope", "")
        # Simms names custom arrays by their YAML path. CASA cannot export an
        # overlong TELESCOP card; edit only a disposable copy, retaining metadata.
        if "/" in telescope or len(telescope) > 68:
            label = Path(telescope).stem[:68]
            with tempfile.TemporaryDirectory(prefix="casa-fits-") as scratch:
                copy = Path(scratch) / Path(native).name
                shutil.copytree(native, copy)
                imhead(imagename=str(copy), mode="put", hdkey="telescope", hdvalue=label)
                image = ctx.import_func("image", "casatools")()
                image.open(str(copy))
                try:
                    miscinfo = image.miscinfo()
                    native_miscinfo[kind] = dict(miscinfo)
                    if miscinfo.get("INSTRUME") == telescope:
                        miscinfo["INSTRUME"] = label
                        image.setmiscinfo(miscinfo)
                finally:
                    image.close()
                export(imagename=str(copy), fitsimage=str(path), overwrite=True, dropdeg=False)
            export_telescopes[kind] = label
        else:
            export(imagename=native, fitsimage=str(path), overwrite=True, dropdeg=False)
    info = {
        "settings": json.loads((products / "settings.json").read_text()),
        "native_headers": headers,
        "export_telescope_labels": export_telescopes,
        "native_miscinfo": native_miscinfo,
    }
    metadata_path = Path(metadata)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(info, indent=2, default=str) + "\n")
    # Plain dicts: inside the CASA image Shinobi's types are stubs, and the host
    # builds the declared FITS products from these values.
    return FitsOutputs(dirty={"coordinates": {}, "value": dirty}, psf={"coordinates": {}, "value": psf}, metadata=metadata_path)


# Native, declared catalogue of completed image/PSF products.


class Inventory(BaseModel):
    manifest: Path


@pystep(backend="native", write_paths=["manifest"])
def inventory(manifest: str, directories: list[Path]) -> Inventory:
    products = []
    for directory in directories:
        expected = {"wsclean": ("image-dirty.fits", "image-psf.fits"), "ddfacet": ("image.dirty.fits", "image.psf.fits"), "casa": ("dirty.fits", "psf.fits", "metadata.json")}[
            directory.name
        ]
        for filename in expected:
            path = directory / filename
            if not path.is_file() or path.stat().st_size == 0:
                raise ValueError(f"missing or empty required product: {path}")
        fits = sorted(directory.rglob("*.fits"))
        products.extend({"path": str(path), "bytes": path.stat().st_size} for path in fits)
    manifest_path = Path(manifest)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps({"products": products}, indent=2) + "\n")
    return Inventory(manifest=manifest_path)


class Metrics(BaseModel):
    metrics: Path


@pystep(image=getattr(images, "BASE_ASTRO"), write_paths=["metrics"])
def measure(instrument: str, declination: int, directories: list[Path], modes: list[str], robust: list[float], variants: list[str], noise_pixels: int, metrics: str) -> Metrics:
    """Measure noise and PSF widths for one case's dirty image/PSF pairs.

    `directories` holds one imager product directory per pair, aligned with
    `modes`, `robust` and `variants`. FILES, half_power_widths, fit_psf,
    measure_pair and wsclean_robust are copied unchanged from the published
    campaign's analyze_noise_campaign.py, and the blank-CASA-BUNIT unit
    contract follows its collect(). They and their imports stay inside this
    function because a local step's cache identity is the function's own
    source. Differences from collect():

    - robust labels come from the settings (collect() read WSClean's from
      WSCWEIGH and took the others from linspace(-2, 2, 7));
    - each row gains a `variant` column, "default" or "rank-filter-off";
    - each WSClean label is checked against WSCWEIGH and each CASA label
      against the tclean robust in metadata.json, which is read once per
      CASA folder and must exist;
    - a missing product raises instead of being listed as missing;
    - the four per-pair lists must have equal lengths.
    """
    import json
    import re

    import numpy as np
    from astropy.io import fits
    from scipy.ndimage import label, map_coordinates
    from scipy.optimize import least_squares

    FILES = {
        "wsclean": ("image-dirty.fits", "image-psf.fits"),
        "ddfacet": ("image.dirty.fits", "image.psf.fits"),
        "casa": ("dirty.fits", "psf.fits"),
    }

    def half_power_widths(plane, scale):
        """Direct first half-power crossings, independent of a Gaussian model."""
        cy, cx = np.unravel_index(np.nanargmax(plane), plane.shape)
        plane = plane / plane[cy, cx]
        radius = np.arange(0, min(cx, cy, plane.shape[1] - 1 - cx, plane.shape[0] - 1 - cy) - 1, 0.125)
        angles = np.arange(0, 360, 0.5)
        theta = np.deg2rad(angles)[:, None]
        cuts = map_coordinates(plane, [cy + np.cos(theta) * radius, cx - np.sin(theta) * radius], order=3)
        found = cuts <= 0.5
        if not found.any(axis=1).all():
            raise ValueError("Saved PSF does not contain every half-power crossing")
        end = found.argmax(axis=1)
        row = np.arange(len(end))
        left, right = cuts[row, end - 1], cuts[row, end]
        crossing = radius[end - 1] + (0.5 - left) / (right - left) * (radius[end] - radius[end - 1])
        widths = (crossing[:360] + crossing[360:]) * scale
        major = int(np.argmax(widths))
        return {
            "major_arcsec": float(widths[major]),
            "minor_arcsec": float(widths[(major + 180) % 360]),
            "pa_deg": float(angles[major]),
            "radial_step_pixels": 0.125,
            "angular_step_deg": 0.5,
        }

    def fit_psf(plane, scale, cutoff):
        """Fit the connected central lobe with pixel-scaled initialization/bounds."""
        cy, cx = np.unravel_index(np.argmax(plane), plane.shape)
        normalized = plane / plane[cy, cx]
        regions, _ = label(normalized >= cutoff)
        mask = regions == regions[cy, cx]
        yy, xx = np.indices(plane.shape)
        x, y, z = (
            (xx[mask] - cx).astype(float),
            (yy[mask] - cy).astype(float),
            normalized[mask],
        )
        if len(z) < 12:
            raise ValueError("PSF core is undersampled for a six-parameter Gaussian fit")
        covariance = np.cov(np.array([x, y]), aweights=z)
        eigenvalues, vectors = np.linalg.eigh(covariance)
        initial = np.sqrt(np.maximum(eigenvalues, 0.25)) * 1.5
        angle = np.arctan2(vectors[1, 1], vectors[0, 1])
        upper = float(max(plane.shape))

        def model(p):
            amplitude, dx, dy, a, b, theta = p
            u = (x - dx) * np.cos(theta) + (y - dy) * np.sin(theta)
            v = -(x - dx) * np.sin(theta) + (y - dy) * np.cos(theta)
            return amplitude * np.exp(-0.5 * ((u / a) ** 2 + (v / b) ** 2))

        fit = least_squares(
            lambda p: model(p) - z,
            [1, 0, 0, initial[1], initial[0], angle],
            bounds=(
                [0.5, -2, -2, 0.2, 0.2, -2 * np.pi],
                [1.5, 2, 2, upper, upper, 2 * np.pi],
            ),
        )
        a, b = sorted(fit.x[3:5], reverse=True)
        return {
            "cutoff": cutoff,
            "major_arcsec": float(a * scale * 2.354820045),
            "minor_arcsec": float(b * scale * 2.354820045),
            "residual_rms": float(np.sqrt(np.mean(fit.fun**2))),
            "pixels": len(z),
            "converged": bool(fit.success),
            "at_bound": bool(np.any(fit.active_mask)),
        }

    def measure_pair(dirty_path, psf_path, noise_pixels=None):
        dirty, header = fits.getdata(dirty_path, header=True)
        psf, psf_header = fits.getdata(psf_path, header=True)
        dirty, psf = np.squeeze(dirty), np.squeeze(psf)
        if dirty.ndim != 2 or psf.ndim != 2 or not np.isfinite(dirty).all() or not np.isfinite(psf).all():
            raise ValueError("Expected finite, single-plane dirty and PSF images")
        scale = abs(float(psf_header["CDELT1"])) * 3600
        if not np.isclose(scale, abs(float(psf_header["CDELT2"])) * 3600):
            raise ValueError("PSF pixels must have equal angular scales")
        fits_by_cutoff = [fit_psf(psf, scale, threshold) for threshold in (0.2, 0.35, 0.5)]
        widths = np.array([[fit["major_arcsec"], fit["minor_arcsec"]] for fit in fits_by_cutoff])
        y, x = dirty.shape
        size = noise_pixels if noise_pixels is not None else min(x, y) // 2
        cx = round(header.get("CRPIX1", x // 2 + 1) - 1)
        cy = round(header.get("CRPIX2", y // 2 + 1) - 1)
        left, bottom = cx - size // 2, cy - size // 2
        if size < 2 or left < 0 or bottom < 0 or left + size > x or bottom + size > y:
            raise ValueError("Requested common noise region does not fit the image")
        central = dirty[bottom : bottom + size, left : left + size]
        return {
            "dirty": str(dirty_path),
            "psf": str(psf_path),
            "unit": header.get("BUNIT"),
            "fits_unit": header.get("BUNIT"),
            "weighting_header": header.get("WSCWEIGH"),
            "unit_source": "FITS BUNIT",
            "noise_std": float(np.std(central, ddof=1)),
            "noise_rms": float(np.sqrt(np.mean(central**2))),
            "noise_mad": float(1.4826022185 * np.median(abs(central - np.median(central)))),
            "noise_region": {
                "size_pixels": size,
                "center_pixel_zero_based": [cx, cy],
                "width_arcsec": size * abs(float(header["CDELT1"])) * 3600,
            },
            "psf_peak": float(psf.max()),
            "pixel_arcsec": scale,
            "direct": half_power_widths(psf, scale),
            "fits": fits_by_cutoff,
            "fit_width_spread_fraction": (np.ptp(widths, axis=0) / np.median(widths, axis=0)).tolist(),
            "native_beam": {key: psf_header.get(key) for key in ("BMAJ", "BMIN", "BPA")},
        }

    def wsclean_robust(weighting):
        """Read actual weighting, so historical narrow sweeps retain correct labels."""
        match = re.fullmatch(r"Briggs'\(([-+0-9.eE]+)\)", weighting or "")
        if match is None:
            raise ValueError(f"Expected WSClean Briggs weighting in FITS WSCWEIGH: {weighting!r}")
        return float(match[1])

    if not len(directories) == len(modes) == len(robust) == len(variants):
        raise ValueError("directories, modes, robust and variants must have equal lengths")
    rows = []
    for folder, mode, nominal, variant in zip(directories, modes, robust, variants):
        imager = folder.name
        dirty_name, psf_name = FILES[imager]
        dirty, psf = folder / dirty_name, folder / psf_name
        if not dirty.is_file() or not psf.is_file():
            raise ValueError(f"missing dirty image or PSF in {folder}")
        # Labels come from the settings; check them against what the imagers
        # record. One metadata.json read serves the CASA check here and the
        # blank-BUNIT contract below.
        if imager == "casa":
            metadata_path = folder / "metadata.json"
            if not metadata_path.is_file():
                raise ValueError(f"missing CASA metadata.json in {folder}")
            metadata = json.loads(metadata_path.read_text())
            if metadata["settings"]["robust"] != nominal:
                raise ValueError(f"{metadata_path}: tclean robust {metadata['settings']['robust']} does not match robust {nominal}")
        row = measure_pair(dirty, psf, noise_pixels=noise_pixels)
        # WSClean's WSCWEIGH card may print the robust value to six
        # significant digits, e.g. Briggs'(-1.33333), hence the tolerance.
        if imager == "wsclean" and not np.isclose(wsclean_robust(row["weighting_header"]), nominal, rtol=0, atol=1e-5):
            raise ValueError(f"{dirty}: WSCWEIGH {row['weighting_header']!r} does not match robust {nominal}")
        if imager == "casa" and not row["unit"]:
            settings = metadata["settings"]
            expected = {
                "niter": 0,
                "stokes": "I",
                "specmode": "mfs",
                "pbcor": False,
            }
            if any(settings.get(key) != value for key, value in expected.items()):
                raise ValueError("Blank CASA BUNIT requires the known dirty-residual recipe")
            row["unit"] = "Jy/beam"
            row["unit_source"] = "CASA tclean residual contract; native FITS BUNIT is blank"
            row["unit_reference"] = "https://science.nrao.edu/facilities/alma/naasc-workshops/nrao-cd-berkeley19/08_imaging.pdf"
        row.update(instrument=instrument, declination_deg=declination, mode=mode, imager=imager, variant=variant, robust=float(nominal))
        rows.append(row)
    path = Path(metrics)
    path.parent.mkdir(parents=True, exist_ok=True)
    result = {"instrument": instrument, "declination_deg": declination, "noise_pixels": noise_pixels, "rows": rows}
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return Metrics(metrics=path)


# Native table of every case's measurements.


class MetricsTable(BaseModel):
    table_json: Path
    table_csv: Path


@pystep(backend="native", write_paths=["table_json", "table_csv"])
def gather(metrics: list[Path], table_json: str, table_csv: str) -> MetricsTable:
    """Concatenate per-case metrics into one JSON and one flat CSV table."""
    import csv

    labels = ("instrument", "declination_deg", "mode", "imager", "variant", "robust")
    rows, cases, seen = [], [], set()
    for path in metrics:
        case = json.loads(path.read_text())
        cases.append(
            {"metrics": str(path), "instrument": case["instrument"], "declination_deg": case["declination_deg"], "noise_pixels": case["noise_pixels"], "rows": len(case["rows"])}
        )
        for row in case["rows"]:
            key = tuple(row[name] for name in labels)
            if key in seen:
                raise ValueError(f"duplicate measurement {dict(zip(labels, key))} in {path}")
            seen.add(key)
            rows.append(row)

    def flatten(row):
        # Label columns first; nested values become `<key>_<name>` columns,
        # each Gaussian fit `fit_<cutoff>_<name>`, and lists one column per item.
        flat = {name: row[name] for name in labels}
        for key, value in row.items():
            if key in labels:
                continue
            if key == "fits":
                for fit in value:
                    flat.update({f"fit_{fit['cutoff']}_{name}": item for name, item in fit.items() if name != "cutoff"})
                continue
            items = value.items() if isinstance(value, dict) else [(None, value)]
            for name, item in items:
                column = key if name is None else f"{key}_{name}"
                if isinstance(item, list):
                    parts = ("major", "minor") if column == "fit_width_spread_fraction" else range(len(item))
                    flat.update({f"{column}_{part}": one for part, one in zip(parts, item)})
                else:
                    flat[column] = item
        return flat

    flat = [flatten(row) for row in rows]
    json_path, csv_path = Path(table_json), Path(table_csv)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps({"rows": rows, "cases": cases}, indent=2, allow_nan=False) + "\n")
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(name for one in flat for name in one)), restval="")
        writer.writeheader()
        writer.writerows(flat)
    return MetricsTable(table_json=json_path, table_csv=csv_path)
