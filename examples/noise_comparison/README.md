# Compare thermal noise across arrays and imagers

One script declares the experiment: simulate noise once for each array and
declination, then image the **same Measurement Set** with WSClean, DDFacet and
CASA at each Briggs robustness value. Each imager produces a dirty image and
PSF for a single channel and for the full band. No deconvolution is performed.
As a control, the full-band WSClean jobs are repeated with WSClean's weighting
rank filter turned off (`-weighting-rank-filter 0`) at the declinations in
`control_declinations`; the main jobs keep WSClean's default filter.
Each case then measures the noise and PSF width of every dirty image/PSF pair,
and a final step gathers those measurements into one table.

Edit the configuration, then run the recipe. Shinobi handles dependencies,
parallel execution, caching and output checks. `noise_pipeline.py` runs every
case on one machine; `noise_slurm.py` runs the same cases on a Slurm cluster,
one allocation per array/declination case.

## Configuration

| File | What to change |
| --- | --- |
| `settings.yaml` | Arrays (and `selected_arrays` to run a subset), declinations, robustness values, control declinations, the noise region size `noise_pixels`, observing duration, integration time and concurrency; fixed arguments for each tool under `simms`, `wsclean`, `ddfacet` and `casa`; Slurm options `sbatch_opts` and `max_parallel`, used only by `noise_slurm.py`. |
| `smoke.yaml` | An overlay for a quick check: one array, one declination, one robustness value. |
| `config.yaml` | Execution backend, caching, sandboxing and provenance. |
| `layouts/*.yaml` | Antenna positions; paths in `settings.yaml` are relative to the invocation working directory. |

The supplied grid has six arrays, five declinations, seven robustness values,
two channel selections and three imagers: **30 simulations and 1,260 image/PSF
pairs**, plus 42 WSClean controls (six arrays, seven robustness values) at
declination -15: **1,302 measured pairs**. The seven robustness values are
exact thirds spanning -2 to 2. To try a smaller experiment, pass `smoke.yaml`
after `settings.yaml`: it selects MeerKAT at declination -25 with robust 0,
six pairs and one control from one simulation, seven measured pairs. No Python
changes are needed.

The default observation is four hours with 32-second integrations. Change
`duration_seconds` and `integration_seconds` together; their ratio must be a
whole number. Observations are centred on local transit unless
`start_hour_angle` is supplied. Array SEFDs, frequencies and image scales are
experiment inputs; adjust them for the comparison you want to make.

## Run

Install Shinobi with the `ms` and `fits` extras and make Apptainer available.
The tool environment needs Simms with local-hour-angle support and a Dosho
catalogue supporting DDFacet's `DirtyPSF` mode. Catalogue container images are
used by default. To use local images, add an `images` mapping to `settings.yaml`
with absolute SIF paths under `simms`, `wsclean`, `ddfacet`, `casa-tasks` and
`base-astro` (NumPy, SciPy and Astropy, for the measurements).

From the repository root:

```sh
stimela-ninja --config examples/noise_comparison/config.yaml run examples/noise_comparison/noise_pipeline.py:recipe examples/noise_comparison/settings.yaml --dryrun
stimela-ninja --config examples/noise_comparison/config.yaml run examples/noise_comparison/noise_pipeline.py:recipe examples/noise_comparison/settings.yaml
# Smoke test: the same recipe on the smaller grid in smoke.yaml.
stimela-ninja --config examples/noise_comparison/config.yaml run examples/noise_comparison/noise_pipeline.py:recipe examples/noise_comparison/settings.yaml examples/noise_comparison/smoke.yaml
```

Every scalar setting is also an option, and options override the file:
adding `--declinations -25 --robust 0` keeps every array but only one
declination and one weighting. `--help` lists them all. Arrays and tool
arguments are mappings, so they come only from a settings file. A second file
after the first overrides just the keys it sets: mappings merge key by key and
lists replace whole. A later file therefore cannot remove an entry from
`arrays`; list the arrays to run in `selected_arrays` instead.

For a run from another directory, use absolute paths for the target,
execution config and settings, and update layout paths in the settings for
that invocation directory. Paths inside YAML are cwd-relative too.

The default dry-run DAG centers each simulation above its three imagers and
controls, places them side by side, and draws dependency arrows into the
measurement and the inventory. A case without controls shows them as
`[scatter; 0 slices]`.
Each simulation case stays together as one block. Scatter counts appear below
step names, and wired product names appear below each block. Add `--dryrun-details` alongside `--dryrun` to inspect parameter
previews and filesystem access reasons, including paths.

`threads` controls tool parallelism. Each simulation, WSClean and DDFacet
job declares `threads` CPUs, and each CASA imaging, CASA FITS export and
measurement job one CPU, so the host's CPU count decides how many jobs run at
once; `max_workers` (16 by default) is only an upper bound on concurrent
tasks. `memory` declares each step's memory per job, about twice the peaks
measured on `skamid-aastar`, the largest visibilities, with `threads: 2`. The
scheduler admits jobs against it, and a container runtime holds each job to
it, so a job that outgrows its declaration (a larger image, say) is killed:
raise that step's value, or remove it to declare none. Outputs go under
`noise-products/<array>/dec<declination>/<single|continuum>/robust-<index>/`,
where the index follows the order in `settings.yaml`. Controls go under
`noise-products/<array>/dec<declination>/continuum-rank-filter-off/robust-<index>/wsclean/`.
Each array/declination also has a `noise.ms`, a `products.json` inventory of
its FITS files and a `metrics.json` with one row per image/PSF pair. The
gather step writes every row to `noise-products/metrics.json` and, flattened,
to `noise-products/metrics.csv`.

Each row is labelled by array, declination, mode, imager, robust value (as set
in `settings.yaml`) and `variant`: `default`, or `rank-filter-off` for a
control. It records the noise standard deviation, RMS and scaled MAD in a
central `noise_pixels`-square region (256 by default), the PSF's half-power
widths, Gaussian fits to its central lobe at three thresholds, and the image
unit. The measurement checks each WSClean image's recorded weighting and each
CASA job's robust value against the label.

## Run on Slurm

`noise_slurm.py` declares the same cases as one branch recipe and scatters it
over the array/declination grid with explicit Slurm placement. Compiling it
plans one Slurm array, and `--submit` submits it: each task runs one case (its
simulation, then the three imagers, the CASA FITS export and any controls as
local scatters, then the measurement and the inventory) inside its own
allocation. A final job, with the same `sbatch_opts`, gathers the table after
every case. At most `max_parallel` cases run at once, and `max_workers` limits
concurrent tasks within each case. Set `sbatch_opts` in
`settings.yaml` to your site's partition and resources; one task on one node
is required, so leave out `nodes` and `ntasks`.

Run from a directory on storage that the compute nodes mount at the same path.
Submission needs absolute local SIF files, so add the `images` mapping to
`settings.yaml`, and a Python environment with Shinobi that the compute nodes
can see. `noise_slurm.py` imports `noise_pipeline.py`, so put this directory on
`PYTHONPATH` and pass it as `--code-root`:

```sh
export PYTHONPATH="$PWD/examples/noise_comparison${PYTHONPATH:+:$PYTHONPATH}"
# Validate and print the plan: one local driver per case, then the gather.
# Nothing is submitted. Add smoke.yaml after settings.yaml for one case.
stimela-ninja --config examples/noise_comparison/config.yaml compile examples/noise_comparison/noise_slurm.py:recipe examples/noise_comparison/settings.yaml --code-root examples/noise_comparison
# Submit and detach.
stimela-ninja --config examples/noise_comparison/config.yaml compile examples/noise_comparison/noise_slurm.py:recipe examples/noise_comparison/settings.yaml --code-root examples/noise_comparison --submit --worker-python /shared/env/bin/python
```

Submission prints a `handle.json` path; pass it to `stimela-ninja status` and
`stimela-ninja logs`. The same options and settings overrides as `stimela-ninja run` apply,
for example `--declinations -25` to submit six cases. `stimela-ninja run` with
`--dryrun` shows the placed scatter and the case DAG, and `stimela-ninja run` without
it executes the same declaration locally, up to `max_parallel` cases at a time.
Outputs use the same layout as the local recipe. See `docs/offloading.rst` for
the mixed execution route, its records and its limits.

## Read the script

`noise_pipeline.py` loads the settings, loops over the selected arrays and
declinations, and declares each case with `add_case`: the simulation, imaging,
control, measurement and inventory steps. `case_inputs` computes the values
that differ between cases, such as the layout, image scale, output paths and
the label of each measured pair. Zipped scatters pair each robustness value
with its channel selection and output directory. Explicit output references
connect the imagers to the simulation. `add_gather` declares the final table.

`noise_slurm.py` reuses `add_case` to declare one branch recipe whose inputs
are those per-case values, then scatters the branch over the `case_inputs` of
every case with `SlurmPlacement`, and places the gather after it.

The same file holds the Python steps: CASA dirty imaging with its FITS
export, the measurement, an inventory that checks the expected files, and the
gather. The CASA and measurement steps run this file inside their images, so
imports needed only to build the recipe stay inside `recipe`. The measurement's
helpers and imports stay inside `measure`, as a step's cache identity is its
own source; they are the published campaign's analysis code, unchanged. Layout sources are recorded in `layouts/provenance.json`.
