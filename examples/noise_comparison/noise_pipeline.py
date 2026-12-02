"""Compare dirty images and PSFs from the same simulated noise.

settings.yaml supplies the settings; each scalar one is also a `ninja run`
option that overrides the file. Python loops declare the experiment; Shinobi schedules
its simulations and imaging jobs.

The CASA steps run this whole file inside their image, where Shinobi, Dosho
and Pydantic are inert stubs. Host-only imports stay inside `recipe`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

import dosho
from dosho import images
from pydantic import BaseModel, Field, ValidationInfo, field_validator, model_validator
from shinobi import DatasetAccess, DatasetMode, FITSImage, MSv2, ProductMember, Recipe, pystep, recipe_builder
from shinobi.steps.schema import OutputRef


# tclean keywords that casa_dirty sets for each job. A string, because a
# compiled (Slurm) pystep can capture only scalar literal globals.
CASA_JOB_KEYWORDS = "vis imagename datacolumn spw imsize cell weighting robust"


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
    # Four 16-MHz channels (64 MHz) is a configurable working assumption.
    nchan: int = Field(default=4, ge=2)
    single_channel: int = Field(default=0, ge=0)
    threads: int = Field(default=2, ge=1)
    # Declared CPU resources are the binding limit on concurrent tasks.
    max_workers: int = Field(default=16, ge=1)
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

    @field_validator("declinations", "control_declinations")
    @classmethod
    def _unique(cls, declinations: list[int], info: ValidationInfo) -> list[int]:
        if len(set(declinations)) != len(declinations):
            raise ValueError(f"{info.field_name} must be unique")
        return declinations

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


def case_inputs(settings: Settings, instrument: str, dec: int) -> CaseInputs:
    """Output locations and array values for one array/declination case."""
    array = settings.arrays[instrument]
    directory = settings.output_dir / instrument / f"dec{dec:+d}"
    jobs = [directory / mode / f"robust-{index}" for mode in ("single", "continuum") for index in range(len(settings.robust))]
    controls_robust = list(settings.robust) if dec in settings.control_declinations else []
    controls = [directory / "continuum-rank-filter-off" / f"robust-{index}" for index in range(len(controls_robust))]
    return CaseInputs(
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
        directories=[job / imager for job in jobs for imager in ("wsclean", "ddfacet", "casa")] + [job / "wsclean" for job in controls],
    )


def add_case(pipeline: Recipe, settings: Settings, case: dict[str, Any], prefix: str = "") -> None:
    """Declare one case: the simulation, three imagers, FITS export, controls and inventory.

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
        resources=Resources(cpus=settings.threads),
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
        resources=Resources(cpus=settings.threads),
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
        resources=Resources(cpus=settings.threads),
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
        resources=Resources(cpus=1),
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
        resources=Resources(cpus=1),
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
        resources=Resources(cpus=settings.threads),
        **settings.wsclean,
    )
    producers = [f"{prefix}{tool}" for tool in ("wsclean", "ddfacet", "casa_fits", "wsclean_controls")]
    pipeline.add_step(f"{prefix}inventory", inventory, manifest=case["manifest"], directories=case["directories"])
    pipeline.steps[-1].after = producers

    for ref in pipeline.steps[first:]:
        tool = ref.name.removeprefix(prefix)
        image_key = {"simulate": "simms", "casa": "casa-tasks", "casa_fits": "casa-tasks", "wsclean_controls": "wsclean"}.get(tool, tool)
        if image_key in settings.images:
            ref.step = ref.step.model_copy(update={"image": settings.images[image_key]})


@recipe_builder(inputs_model=Settings)
def recipe(settings: Settings) -> Recipe:
    """Declare all simulations and imaging jobs for the experiment."""
    pipeline = Recipe(name="array-noise", inputs_model=NoInputs, outputs_model=NoInputs, max_workers=settings.max_workers)
    for dec in settings.declinations:
        for instrument in settings.instruments():
            add_case(pipeline, settings, dict(case_inputs(settings, instrument, dec)), prefix=f"{instrument}_dec{dec:+d}_")
    return pipeline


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
