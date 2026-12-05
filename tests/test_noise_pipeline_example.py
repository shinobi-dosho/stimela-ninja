"""The noise experiment is a configurable, statically declared DAG."""

import importlib
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from shinobi.cli import main
from shinobi.graph import build_graph
from shinobi.dag import graph_nodes, render_dag
from shinobi.loaders._modelgen import deep_merge
from shinobi.steps.schema import OutputRef

REPO = Path(__file__).resolve().parents[1]
EXAMPLE = REPO / "examples" / "noise_comparison"


def leaves(recipe):
    """Leaf tasks a flat recipe runs: one per scatter slice or unscattered step."""
    return sum(len(next(ref.params[field] for field in ref.scatter.fields if field in ref.params)) if ref.scatter else 1 for ref in recipe.steps)


@pytest.fixture
def example(monkeypatch):
    root = Path(__file__).resolve().parents[1] / "examples" / "noise_comparison"
    monkeypatch.syspath_prepend(str(root))
    return importlib.import_module("noise_pipeline")


def test_default_experiment_keeps_full_grid(example, monkeypatch):
    monkeypatch.chdir(Path(__file__).resolve().parents[1])
    recipe = example.recipe(**yaml.safe_load(Path(example.__file__).with_name("settings.yaml").read_text()))
    build_graph(recipe)
    simulations = [ref for ref in recipe.steps if ref.name.endswith("_simulate")]
    imagers = [ref for ref in recipe.steps if ref.name.endswith(("_wsclean", "_ddfacet", "_casa"))]
    assert len(simulations) == 30
    assert sum(len(ref.params[ref.scatter.fields[0]]) for ref in imagers) == 1260
    controls = [ref for ref in recipe.steps if ref.name.endswith("_wsclean_controls")]
    assert len(controls) == 30
    assert {ref.name.split("_")[1] for ref in controls if ref.params["weight"]} == {"dec-15"}
    assert sum(len(ref.params["weight"]) for ref in controls) == 42
    assert all(ref.params["weighting_rank_filter"] == 0 and ref.params["channel_range"] == (0, 4) for ref in controls)
    assert all(ref.params["ntime"] == 450 for ref in simulations)
    assert all(ref.placement is None for ref in recipe.steps)
    measures = [ref.name for ref in recipe.steps if ref.name.endswith("_measure")]
    assert len(measures) == 30
    *cases, gather = recipe.steps
    assert gather.name == "gather" and gather.after == measures
    assert gather.params["metrics"] == [Path(f"noise-products/{ref.name.rsplit('_', 1)[0].replace('_', '/')}/metrics.json") for ref in cases if ref.name in measures]
    assert gather.params["table_json"] == "noise-products/metrics.json" and gather.params["table_csv"] == "noise-products/metrics.csv"
    # 30 cases of 1 + 4 x 14 + controls + 2 steps, and the gather.
    assert len(recipe.steps) == 241 and leaves(recipe) == 1813
    # Declared CPUs, not max_workers, limit how many tasks run at once.
    assert recipe.max_workers == 16
    cpus = {"simulate": 2, "wsclean": 2, "ddfacet": 2, "casa": 1, "casa_fits": 1, "wsclean_controls": 2, "measure": 1}
    assert gather.step.resources is None
    # Memory declarations come from settings.yaml, per step.
    memory = {"simulate": 4 * 2**30, "wsclean": 1.5 * 2**30, "ddfacet": 2 * 2**30, "casa": 1.5 * 2**30, "casa_fits": 2**30, "wsclean_controls": 1.5 * 2**30, "measure": 2**30}
    for ref in cases:
        tool = ref.name.split("_", 2)[2]
        assert (ref.step.resources.cpus if ref.step.resources else None) == cpus.get(tool), ref.name
        assert (ref.step.resources.memory if ref.step.resources else None) == memory.get(tool), ref.name


@pytest.mark.parametrize("control_declinations", [None, [10]])
def test_settings_select_grid_without_rewriting_recipe(example, tmp_path, control_declinations):
    source = Path(example.__file__).with_name("settings.yaml")
    data = yaml.safe_load(source.read_text())
    data["arrays"] = {"meerkat": data["arrays"]["meerkat"]}
    data["arrays"]["meerkat"]["layout"] = str(Path(data["arrays"]["meerkat"]["layout"]).resolve())
    data.update(declinations=[-25, 10], robust=[-1, 0.5], nchan=8, single_channel=3, duration_seconds=480, integration_seconds=8)
    if control_declinations is not None:
        data["control_declinations"] = control_declinations
    # The default control declination, -15, is not in this grid.
    with_controls = set(data["control_declinations"]) & set(data["declinations"])
    recipe = example.recipe(**data)
    graph = build_graph(recipe)
    assert len(recipe.steps) == 17
    assert recipe.steps[-1].after == ["meerkat_dec-25_measure", "meerkat_dec+10_measure"]
    for dec in data["declinations"]:
        name = f"meerkat_dec{dec:+d}"
        refs = {ref.name.removeprefix(name + "_"): ref for ref in recipe.steps if ref.name.startswith(name + "_")}
        assert refs["simulate"].params["ntime"] == 60
        assert refs["simulate"].params["startha"] == pytest.approx(-1 / 15)
        ms = OutputRef(step=name + "_simulate", field="ms")
        assert refs["wsclean"].wiring["ms"] == [ms]
        assert refs["ddfacet"].wiring["data_ms"] == [ms]
        assert refs["casa"].wiring["ms"] == ms
        assert refs["wsclean"].params["channel_range"] == [(3, 4), (3, 4), (0, 8), (0, 8)]
        assert refs["casa"].params["spw"] == ["0:3~3", "0:3~3", "0:0~7", "0:0~7"]
        assert refs["ddfacet"].params["weight_robust"] == [-1, 0.5, -1, 0.5]
        assert refs["casa_fits"].wiring["products"] == OutputRef(step=name + "_casa", field="products")
        inventory_index = graph.names.index(name + "_inventory")
        producers = {name + suffix for suffix in ("_wsclean", "_ddfacet", "_casa_fits", "_wsclean_controls")}
        assert {graph.names[i] for i in graph.deps[inventory_index]} == producers
        assert {graph.names[i] for i in graph.deps[graph.names.index(name + "_measure")]} == producers
        controls = refs["wsclean_controls"]
        assert controls.wiring["ms"] == [ms]
        assert controls.params["channel_range"] == (0, 8) and controls.params["weighting_rank_filter"] == 0
        count = 2 if dec in with_controls else 0
        assert controls.params["weight"] == [("briggs", -1), ("briggs", 0.5)][:count]
        directories = refs["inventory"].params["directories"]
        assert len(directories) == 12 + count
        assert [str(path) for path in directories[12:]] == [f"noise-products/meerkat/dec{dec:+d}/continuum-rank-filter-off/robust-{index}/wsclean" for index in range(count)]
        assert controls.params["prefix"] == [str(path / "image") for path in directories[12:]]
        measure = refs["measure"].params
        assert measure["directories"] == directories and measure["noise_pixels"] == 256
        assert measure["metrics"] == f"noise-products/meerkat/dec{dec:+d}/metrics.json"
        assert (measure["instrument"], measure["declination"]) == ("meerkat", dec)
        assert measure["modes"] == ["single"] * 6 + ["continuum"] * (6 + count)
        assert measure["robust"] == [-1] * 3 + [0.5] * 3 + [-1] * 3 + [0.5] * 3 + [-1, 0.5][:count]
        assert measure["variants"] == ["default"] * 12 + ["rank-filter-off"] * count
        assert [path.name for path in directories] == ["wsclean", "ddfacet", "casa"] * 4 + ["wsclean"] * count


def test_memory_is_optional_and_names_known_steps(example):
    source = Path(example.__file__).with_name("settings.yaml")
    data = yaml.safe_load(source.read_text())
    data.update(arrays={"meerkat": data["arrays"]["meerkat"]}, declinations=[-25], robust=[0])
    data["arrays"]["meerkat"]["layout"] = str(Path(data["arrays"]["meerkat"]["layout"]).resolve())
    del data["memory"]
    recipe = example.recipe(**data)
    assert all(ref.step.resources.memory is None for ref in recipe.steps if ref.step.resources)
    with pytest.raises(ValueError, match="memory"):
        example.recipe(**{**data, "memory": {"imaging": "1GiB"}})


def test_dryrun_keeps_product_wiring_without_expanding_paths(example):
    source = Path(example.__file__).with_name("settings.yaml")
    data = yaml.safe_load(source.read_text())
    data.update(arrays={"meerkat": data["arrays"]["meerkat"]}, declinations=[-25], robust=[-1, 0.5])
    nodes = graph_nodes(example.recipe(**data), {})
    compact = render_dag(nodes)
    assert "ms <- [meerkat_dec-25_simulate.ms]" in compact
    assert "products <- meerkat_dec-25_casa.products" in compact
    assert "[scatter; 4 slices]" in compact
    parallel = next(line for line in compact.splitlines() if "meerkat_dec-25_wsclean" in line)
    assert "meerkat_dec-25_ddfacet" in parallel and "meerkat_dec-25_casa" in parallel
    assert compact.count("▼") == 8
    assert "[scatter; 0 slices]" in compact and "cpus=2" in compact
    assert "noise-products" not in compact
    assert "robust" not in compact
    assert "read-after-write" not in compact
    detailed = render_dag(nodes, details=True)
    assert "noise-products" in detailed
    assert "read-after-write" in detailed


def test_external_settings_layout_is_relative_to_invocation(example, tmp_path, monkeypatch):
    source = Path(example.__file__).with_name("settings.yaml")
    data = yaml.safe_load(source.read_text())
    array = data["arrays"]["meerkat"]
    layout = Path(array["layout"]).resolve()
    settings_dir = tmp_path / "settings"
    settings_dir.mkdir()
    workspace = tmp_path / "work"
    workspace.mkdir()
    (workspace / "layout.yaml").write_text(layout.read_text())
    array["layout"] = "layout.yaml"
    data.update(arrays={"meerkat": array}, declinations=[-25], robust=[0])
    settings = settings_dir / "settings.yaml"
    settings.write_text(yaml.safe_dump(data))
    monkeypatch.chdir(workspace)
    recipe = example.recipe(**yaml.safe_load(settings.read_text()))
    simulation = next(ref for ref in recipe.steps if ref.name.endswith("_simulate"))
    assert simulation.params["telescope"] == workspace / "layout.yaml"
    assert not (settings_dir / "layout.yaml").exists()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"declinations": [5, 5]}, "declinations must be unique"),
        ({"declinations": [95]}, "less than or equal to 90"),
        ({"robust": [3]}, "less than or equal to 2"),
        ({"robust": [0, 0.5, 0]}, "robust must be unique"),
        ({"integration_seconds": 7}, "exact number of integrations"),
        ({"single_channel": 4}, "single_channel must be smaller than nchan"),
        ({"casa": {"robust": 0}}, "casa: robust are set per job"),
        ({"selected_arrays": ["nope"]}, "selected_arrays: nope not in arrays"),
        ({"control_declinations": [-15, -15]}, "control_declinations must be unique"),
        ({"noise_pixels": 600}, "noise_pixels exceeds npix of meerkat, vla-b"),
        ({"wsclean": {"niter": 0, "weighting_rank_filter": 3}}, "wsclean: weighting_rank_filter is set only"),
        ({"selected_arrays": ["gmrt", "gmrt"]}, "selected_arrays must be unique"),
    ],
)
def test_settings_reject_inconsistent_experiments(example, change, message):
    source = Path(example.__file__).with_name("settings.yaml")
    data = {**yaml.safe_load(source.read_text()), **change}
    with pytest.raises(ValueError, match=message):
        example.Settings.model_validate(data)


def test_smoke_overlay_selects_one_case(example, monkeypatch):
    # The same command as README.md, from the repository root.
    monkeypatch.chdir(REPO)
    files = [str(EXAMPLE / "settings.yaml"), str(EXAMPLE / "smoke.yaml")]
    result = CliRunner().invoke(main, ["--config", str(EXAMPLE / "config.yaml"), "run", f"{EXAMPLE / 'noise_pipeline.py'}:recipe", *files, "--dryrun"])
    assert result.exit_code == 0, result.output
    assert "meerkat_dec-25_wsclean" in result.output and "[scatter; 2 slices]" in result.output
    assert "[scatter; 1 slice]" in result.output
    assert "gmrt" not in result.output and "dec+5" not in result.output
    data = {}
    for path in files:
        data = deep_merge(data, yaml.safe_load(Path(path).read_text()))
    settings = example.Settings.model_validate(data)
    assert settings.instruments() == ["meerkat"] and len(settings.arrays) == 6
    recipe = example.recipe(**data)
    build_graph(recipe)
    assert leaves(recipe) == 13
