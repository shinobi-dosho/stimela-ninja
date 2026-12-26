"""MSv4 metadata never grants a runnable workflow or worker schema."""

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, ClassVar, TypeVar
import typing

import pytest
from click.testing import CliRunner
from pydantic import BaseModel, ConfigDict, PlainValidator, ValidationError, create_model
from typing_extensions import NotRequired, TypeAliasType, TypedDict

from shinobi import Cab, DatasetLifecycleUnavailableError, ExecContext, MSv4, Recipe, pystep
from shinobi._lifecycle_route import lifecycle_family
from shinobi.cli import main
from shinobi.config import AppConfig
from shinobi.dag import graph_nodes, render_step
from shinobi.dataset_access import DatasetAccessError, plan_recipe_accesses, resolve_scope_dataset_accesses
from shinobi.datasets import DatasetKind, DatasetType, MSV4_STRUCTURAL_V1, refuse_msv4_execution
from shinobi.graph import RecipeNotOffloadableError, build_graph, check_offloadable
from shinobi.offload import mixed, slurm
from shinobi.offload._codec import BundleError, Constraint, pack
from shinobi.offload.branch import BranchCase, prepare_branch_array
from shinobi.offload.bundle import RecipeBundle, freeze_recipe
from shinobi.products import ProductFamily
from shinobi.steps.dispatch import _dispatch, _prepare_step_preview
from shinobi.steps.schema import ScatterSpec, SlurmPlacement, StepRef


Forwarded = TypeAliasType("Forwarded", "dict[MSv4, str]")


class ForwardedInputs(BaseModel):
    values: Forwarded


class ForwardedOutputs(BaseModel):
    model_config = ConfigDict(defer_build=True)
    values: Forwarded


class Empty(BaseModel):
    pass


class Ordinary(BaseModel):
    ms: Path | None = None


class Strict(BaseModel):
    ms: MSv4 | None = None


def _cab(inputs=Empty, outputs=Empty):
    return Cab(name="tool", command="false", inputs_model=inputs, outputs_model=outputs)


def _fail(*args, **kwargs):
    pytest.fail("MSv4 must be refused before this operation")


def test_local_execution_preview_and_access_resolution_refuse_before_config_or_reads(tmp_path, monkeypatch):
    from shinobi import dataset_access
    from shinobi.steps import dispatch

    monkeypatch.setattr(AppConfig, "load", _fail)
    monkeypatch.setattr(dispatch, "_prepare_inputs", _fail)
    monkeypatch.setattr(dataset_access, "resolve_dataset_closure", _fail)
    cab = _cab(Strict, Ordinary)
    assert lifecycle_family(MSV4_STRUCTURAL_V1.kind) is None
    with pytest.raises(DatasetLifecycleUnavailableError, match=r"MSv4 input field 'ms'"):
        _dispatch(cab, _fail, ms=tmp_path / "arbitrary-path")
    with pytest.raises(DatasetLifecycleUnavailableError, match=r"MSv4 input field 'ms'"):
        _prepare_step_preview(cab, _fail, {}, backend=None, config=AppConfig())
    with pytest.raises(DatasetLifecycleUnavailableError, match=r"MSv4 input field 'ms'"):
        render_step(cab, _fail, {})
    with pytest.raises(DatasetAccessError, match=r"MSv4 input field 'ms'"):
        resolve_scope_dataset_accesses(cab, {}, workspace=tmp_path)
    assert not list(tmp_path.iterdir())


def test_direct_execution_context_refuses_msv4_before_preparing_inputs(monkeypatch):
    from shinobi.steps import dispatch

    context = ExecContext(_cab(Strict), {}, config=AppConfig())
    monkeypatch.setattr(dispatch, "_prepare_inputs", _fail)
    with pytest.raises(DatasetLifecycleUnavailableError, match="MSv4 input field 'ms'"):
        context.run()


def test_replaced_validator_does_not_hide_msv4_in_an_iterable():
    @pystep()
    def reader(data: Iterable[Annotated[MSv4, PlainValidator(lambda value: Path(value))]]) -> None:
        _fail()

    with pytest.raises(DatasetLifecycleUnavailableError, match="MSv4 input field 'data'"):
        reader(data=["raw"], cache=False, provenance=False)


@pytest.mark.parametrize(
    "annotation",
    [
        list[Strict],
        dict[MSv4, str],
        TypeAliasType("Aliased", MSv4),
        ProductFamily[MSv4],
    ],
)
def test_recursive_output_refusal_including_keys_aliases_and_products(annotation):
    inputs = create_model("Inputs", resource=(Path | None, None))
    outputs = create_model("Outputs", resource=(annotation | None, None))
    cab = _cab(inputs, outputs)
    with pytest.raises(DatasetLifecycleUnavailableError, match="MSv4 output (field|declaration)"):
        _dispatch(cab, _fail)


def test_forwarded_alias_refused_without_building_json_schema(monkeypatch):
    monkeypatch.setattr(ForwardedInputs, "model_json_schema", _fail)
    with pytest.raises(DatasetLifecycleUnavailableError, match="MSv4 input (field|declaration)"):
        _dispatch(_cab(ForwardedInputs), _fail)


def test_deferred_output_alias_refused_before_dispatch():
    assert not ForwardedOutputs.__pydantic_complete__
    with pytest.raises(DatasetLifecycleUnavailableError, match="MSv4 output (field|declaration)"):
        _dispatch(_cab(outputs=ForwardedOutputs), _fail)


class MSv4Mapping(TypedDict):
    path: MSv4


@dataclass
class MSv4Record:
    path: MSv4


class RawMSv4Mapping(TypedDict):
    path: Annotated[Path, MSV4_STRUCTURAL_V1]


@dataclass
class RawMSv4Record:
    path: Annotated[Path, DatasetType(DatasetKind.MEASUREMENT_SET_V4, "custom-profile")]


ValidatedMSv4Alias = TypeAliasType("ValidatedMSv4Alias", "MSv4")


class ValidatedMSv4Mapping(TypedDict):
    path: NotRequired[Annotated[ValidatedMSv4Alias, PlainValidator(lambda value: Path(value))]]


@dataclass
class ValidatedMSv4Record:
    path: Annotated[MSv4, PlainValidator(lambda value: Path(value))]


@pytest.mark.parametrize("annotation", [MSv4Mapping, MSv4Record, RawMSv4Mapping, RawMSv4Record, ValidatedMSv4Mapping, ValidatedMSv4Record])
def test_compiled_nested_input_and_output_declarations_are_refused(annotation):
    @pystep()
    def reader(data: annotation) -> None:
        _fail()

    with pytest.raises(DatasetLifecycleUnavailableError, match="MSv4 input (field|declaration)"):
        reader(data={"path": "raw"}, cache=False, provenance=False)

    outputs = create_model("Outputs", data=(annotation, ...))
    with pytest.raises(DatasetLifecycleUnavailableError, match="MSv4 output (field|declaration)"):
        _dispatch(_cab(Empty, outputs), _fail)


@pytest.mark.parametrize("shape", ["typed-dict", "dataclass"])
def test_refusal_resolves_local_model_annotations_before_a_custom_validator(shape):
    hidden = Annotated[MSv4, PlainValidator(lambda value: Path(value))]
    if shape == "typed-dict":

        class Payload(TypedDict):
            value: "hidden"
    else:

        @dataclass
        class Payload:
            value: "hidden"

    class Inputs(BaseModel):
        payload: Payload

    @pystep()
    def reader(data: Inputs) -> None:
        _fail()

    with pytest.raises(DatasetLifecycleUnavailableError, match="MSv4 input field 'data.payload.value'"):
        reader(data={"payload": {"value": "raw"}}, cache=False, provenance=False)


@pytest.mark.parametrize("bound", [True, False])
def test_refusal_follows_type_variable_declarations_even_with_a_validator(bound):
    parameter = TypeVar("Parameter", bound=MSv4) if bound else TypeVar("Parameter", MSv4, int)

    @pystep()
    def reader(data: Annotated[parameter, PlainValidator(lambda value: Path(value))]) -> None:
        _fail()

    with pytest.raises(DatasetLifecycleUnavailableError, match="MSv4 input field 'data'"):
        reader(data="raw", cache=False, provenance=False)


def test_refusal_ignores_dataclass_class_variables():
    @dataclass
    class Payload:
        example: ClassVar[MSv4] = Path("example.zarr")
        size: int

    inputs = create_model("Inputs", payload=(Payload, ...))
    refuse_msv4_execution(_cab(inputs))
    assert inputs(payload={"size": 2}).payload.size == 2


def test_refusal_ignores_schema_like_dictionary_defaults():
    default = {"metadata": {"pydantic_js_annotation_functions": None}}
    inputs = create_model("Inputs", options=(dict, default))
    refuse_msv4_execution(_cab(inputs))
    assert inputs().options == default


def test_native_type_alias_is_refused():
    alias_type = getattr(typing, "TypeAliasType", None)
    if alias_type is None:
        pytest.skip("native type aliases require Python 3.12")
    alias = alias_type("Alias", MSv4)

    @pystep()
    def reader(data: alias) -> None:
        _fail()

    with pytest.raises(DatasetLifecycleUnavailableError, match="MSv4 input"):
        reader(data="raw", cache=False, provenance=False)


def test_nested_placed_scattered_function_step_refused_at_every_recipe_boundary(tmp_path, monkeypatch):
    child = Recipe(
        name="child",
        inputs_model=Empty,
        outputs_model=Empty,
        steps=[StepRef(name="slices", step=_cab(Strict, Ordinary), params={"ms": []}, scatter=ScatterSpec(fields=["ms"]), func=_fail)],
    )
    root = Recipe(
        name="top",
        inputs_model=Empty,
        outputs_model=Empty,
        steps=[StepRef(name="placed", step=child, placement=SlurmPlacement())],
    )
    # Structural construction has no execution gate. The empty scatter would
    # schedule no invocations, but the static declaration is still refused.
    assert build_graph(root).names == ["placed"]
    label = "top/placed/slices: MSv4"
    with pytest.raises(DatasetLifecycleUnavailableError, match=label):
        _dispatch(root, None)
    with pytest.raises(DatasetLifecycleUnavailableError, match=label):
        graph_nodes(root)
    with pytest.raises(DatasetAccessError, match=label):
        plan_recipe_accesses(root, {}, workspace=tmp_path)
    config = AppConfig()
    for worker in (True, False):
        for allow_dataset_planning in (True, False):
            with pytest.raises(RecipeNotOffloadableError, match=label):
                check_offloadable(root, worker=worker, allow_dataset_planning=allow_dataset_planning)
    with pytest.raises(RecipeNotOffloadableError, match=label):
        freeze_recipe(root, {}, config=config, workspace=tmp_path)
    monkeypatch.setattr(mixed, "_local_code_identity", _fail)
    monkeypatch.setattr(mixed, "capture_code", _fail)
    monkeypatch.setattr(mixed, "_prepare_inputs", _fail)
    with pytest.raises(BundleError, match=label):
        mixed.freeze_mixed(root, {}, config=config, workspace=tmp_path)
    with pytest.raises(BundleError, match=label):
        mixed.plan_declared(root, {}, tmp_path)
    with pytest.raises(BundleError, match=label):
        mixed.run_local_mixed(root, {}, config=config)
    assert not list(tmp_path.iterdir())


def test_root_only_declarations_refused():
    root = Recipe(name="top", inputs_model=Empty, outputs_model=Strict)
    with pytest.raises(DatasetLifecycleUnavailableError, match="top: MSv4 output"):
        graph_nodes(root)
    with pytest.raises(RecipeNotOffloadableError, match="top: MSv4 output"):
        check_offloadable(root, worker=True, allow_dataset_planning=True)


def test_worker_codec_refuses_custom_msv4_profile_before_pin_or_stage(tmp_path, monkeypatch):
    profile = "other-version"
    with pytest.raises(BundleError, match="MSv4"):
        Constraint.capture(DatasetType(kind=DatasetKind.MEASUREMENT_SET_V4, profile=profile))
    constraint = Constraint(name="DatasetType", attributes={"kind": pack(DatasetKind.MEASUREMENT_SET_V4.value), "profile": pack(profile)})
    with pytest.raises(BundleError, match="MSv4"):
        constraint.restore()

    root = Recipe(name="root", inputs_model=Empty, outputs_model=Empty, steps=[StepRef(name="tool", step=_cab(Ordinary))])
    config = AppConfig()
    bundle = freeze_recipe(root, {}, config=config, workspace=tmp_path)
    (step,) = bundle.steps
    (ms,) = step.scope.inputs.fields
    model = step.scope.inputs.model_copy(update={"fields": (ms.model_copy(update={"constraints": (constraint,)}),)})
    forged = bundle.model_copy(update={"steps": (step.model_copy(update={"scope": step.scope.model_copy(update={"inputs": model})}),)})
    with pytest.raises(ValidationError, match="MSv4"):
        RecipeBundle.model_validate_json(forged.model_dump_json())
    monkeypatch.setattr(slurm, "_pin_worker_bundle", _fail)
    monkeypatch.setattr(RecipeBundle, "stage", _fail)
    with pytest.raises(BundleError, match="MSv4"):
        slurm.prepare_worker_slurm(forged, submission_root=tmp_path / "worker")
    with pytest.raises(BundleError, match="MSv4"):
        mixed.prepare_mixed(forged, submission_root=tmp_path / "mixed")
    assert not list(tmp_path.iterdir())


def test_cli_lists_msv4_path_and_refuses_execution_and_dryrun(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    script = tmp_path / "entry.py"
    script.write_text("from pathlib import Path\nfrom shinobi import pystep, MSv4\n@pystep()\ndef reader(ms: MSv4) -> None:\n    Path('ran').touch()\n")
    runner = CliRunner()
    target = f"{script}:reader"
    result = runner.invoke(main, ["run", target, "--help"])
    assert result.exit_code == 0, result.output
    assert "--ms" in result.output
    for options in ([], ["--dryrun"]):
        result = runner.invoke(main, ["run", *options, target, "--ms", "arbitrary-path"])
        assert result.exit_code != 0
        assert "MSv4 input field 'ms'" in result.output, result.output
    assert not (tmp_path / "ran").exists()


def test_cli_refuses_msv4_builder_arguments_before_construction(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    script = tmp_path / "builder.py"
    script.write_text(
        "from pathlib import Path\n"
        "from pydantic import BaseModel\n"
        "from shinobi import MSv4, Recipe, recipe_builder\n"
        "class Args(BaseModel):\n"
        "    data: MSv4\n"
        "@recipe_builder(inputs_model=Args)\n"
        "def build(args):\n"
        "    Path('builder-ran').touch()\n"
        "    return Recipe(name='workflow')\n"
    )
    runner = CliRunner()
    target = f"{script}:build"
    for command in ("run", "compile"):
        help_result = runner.invoke(main, [command, target, "--help"])
        assert help_result.exit_code == 0 and "--data" in help_result.output
    for command in (["run"], ["run", "--dryrun"], ["compile"]):
        result = runner.invoke(main, [*command, target, "--data", "raw"])
        assert result.exit_code != 0
        assert "MSv4 builder input field 'data'" in result.output, result.output
    assert not (tmp_path / "builder-ran").exists()


def test_cli_refuses_static_msv4_before_loading_run_inputs_or_replay(tmp_path, monkeypatch):
    from shinobi import cli
    from tests.test_cli_replay import _manifest

    monkeypatch.chdir(tmp_path)
    recipe = Recipe(name="rec", inputs_model=Strict, outputs_model=Empty)
    monkeypatch.setattr(cli, "_resolve_target", lambda _: recipe)
    monkeypatch.setattr(cli, "resolve_inputs", _fail)
    target = "recipe.py:rec"
    runner = CliRunner()
    manifest = _manifest(tmp_path / "recipe.py", target=target, inputs={"ms": "raw"}).write(tmp_path / "run.json")
    for args in (["run", target], ["run", "--dryrun", target], ["compile", target], ["replay", str(manifest)]):
        result = runner.invoke(main, args)
        assert result.exit_code != 0
        assert "MSv4 input field 'ms'" in result.output, result.output


def test_branch_array_refuses_msv4_before_staging(tmp_path):
    def builder():
        return Recipe(name="branch", inputs_model=Strict, outputs_model=Empty)

    directory = tmp_path / "submission"
    case = BranchCase(name="one", workspace=tmp_path / "case")
    with pytest.raises(BundleError, match="MSv4 input field 'ms'"):
        prepare_branch_array(builder, [case], directory=directory, code_roots=(tmp_path,))
    assert not directory.exists()
