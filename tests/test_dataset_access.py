import re
import sys
from pathlib import Path
from typing import ClassVar, Literal

import pytest
from pydantic import BaseModel, Field, ValidationError, field_validator

import shinobi.dataset_access as access_module
from shinobi import (
    DatasetAccess,
    DatasetColumns,
    DatasetFallback,
    DatasetMode,
    DatasetSelection,
    DatasetTable,
    MeasurementSetV2,
    ResolvedDatasetAccess,
)
from shinobi.config import AppConfig
from shinobi.dataset_access import DatasetAccessError, ResolvedAccessPlanner, plan_recipe_accesses, resolve_scope_dataset_accesses
from shinobi.dataset_closure import ClosureCapabilities, ClosureRequirement, ClosureResource, ClosureStatus, DatasetClosure
from shinobi.dag import graph_nodes, render_dag
from shinobi.exceptions import DatasetLifecycleUnavailableError
from shinobi.graph import RecipeNotOffloadableError, check_offloadable
from shinobi.offload.bundle import freeze_recipe
from shinobi.offload.slurm import MutationOrder, compile_slurm, prepare_worker_slurm, submit_slurm
from shinobi.offload.worker import ExecutionPlan
from shinobi.ownership import WorkspaceOwnershipError, acquire_workspace, scope_path_accesses, scope_requires_ownership
from shinobi.steps.pyfunc import pystep
from shinobi.steps.schema import Cab, InputRef, Mutability, OutputRef, ParamMeta, Recipe, ScatterSpec, Scope, StepRef
from tests._shared_storage import qualified_storage


class MSIn(BaseModel):
    ms: MeasurementSetV2


class Empty(BaseModel):
    pass


def _closure(root: Path, namespace: Path, *extra: Path) -> DatasetClosure:
    resources = []
    for index, path in enumerate((root, *extra)):
        resources.append(
            ClosureResource(
                path=path.resolve(),
                namespace_path=path.resolve().relative_to(namespace.resolve()),
                members=("MAIN",) if index == 0 else ("ANTENNA",),
                table_files=("table.dat",),
                external_to_root=index > 0,
                storage_managers=("StandardStMan",),
            )
        )
    requirements = (ClosureRequirement.TABLE_MEMBERS,)
    return DatasetClosure(
        requested_root=root,
        storage_namespace=namespace.resolve(),
        root=root.resolve(),
        status=ClosureStatus.VALID,
        message="test closure",
        resources=tuple(resources),
        capabilities=ClosureCapabilities(
            copy_requirements=requirements,
            mount_requirements=requirements,
            stage_requirements=requirements,
            materialize_requirements=requirements,
            restore_requirements=requirements,
        ),
    )


def _scope(name: str, mode: DatasetMode, *, columns: DatasetColumns | None = None, table: DatasetTable = DatasetTable.MAIN) -> Scope:
    return Scope(
        name=name,
        inputs_model=MSIn,
        outputs_model=Empty,
        dataset_accesses=[DatasetAccess(field="ms", mode=mode, table=table, columns=columns)],
    )


def test_definition_is_json_serializable_without_resolving(monkeypatch):
    monkeypatch.setattr(access_module, "resolve_dataset_closure", lambda *args, **kwargs: pytest.fail("construction performed I/O"))
    scope = _scope(
        "flag",
        DatasetMode.WRITE,
        columns=DatasetColumns(read=("DATA",), write=("FLAG",)),
    )
    dumped = scope.model_dump_json()
    assert '"mode":"write"' in dumped
    assert '"write":["FLAG"]' in dumped

    with pytest.raises(DatasetLifecycleUnavailableError, match="declarative"):
        scope(ms="future.ms")

    @pystep(dataset_accesses=[DatasetAccess(field="ms", mode="read")])
    def python_reader(ms: MeasurementSetV2) -> None:
        pass

    assert python_reader.step.dataset_accesses == [DatasetAccess(field="ms", mode="read")]


def test_argv_offload_execution_eligibility_stays_refused():
    recipe = Recipe(
        name="strict",
        inputs_model=MSIn,
        outputs_model=Empty,
        steps=[StepRef(name="read", step=_scope("read", DatasetMode.READ), wiring={"ms": InputRef(field="ms")})],
    )
    with pytest.raises(RecipeNotOffloadableError, match="dataset lifecycle enforcement"):
        check_offloadable(recipe)


def test_declaration_validation_is_bounded_and_explicit():
    with pytest.raises(ValidationError, match="allow_schema_change"):
        DatasetAccess(field="ms", mode="write", columns=DatasetColumns(create=("MODEL_DATA",)))
    with pytest.raises(ValidationError, match="read dataset access"):
        DatasetAccess(field="ms", mode="read", allow_keyword_change=True)
    with pytest.raises(ValidationError, match="extra_forbidden"):
        DatasetSelection.model_validate({"taql": "ANTENNA1 == 0"})
    with pytest.raises(ValidationError, match="unknown field"):
        Scope(name="bad", inputs_model=MSIn, outputs_model=Empty, dataset_accesses=[DatasetAccess(field="missing", mode="read")])
    with pytest.raises(ValidationError, match="atomic steps"):
        Recipe(name="bad-root", inputs_model=MSIn, outputs_model=Empty, dataset_accesses=[DatasetAccess(field="ms", mode="read")])


def test_hazards_and_read_read_are_deterministic(monkeypatch, tmp_path):
    ms = tmp_path / "observation.ms"
    ms.mkdir()
    monkeypatch.setattr(access_module, "resolve_dataset_closure", lambda root, **kwargs: _closure(Path(root), tmp_path))

    reader = _scope("reader", DatasetMode.READ, columns=DatasetColumns(read=("FLAG",)))
    writer = _scope("writer", DatasetMode.WRITE, columns=DatasetColumns(write=("FLAG",)))
    order = ResolvedAccessPlanner(tmp_path)
    assert not order.order_after("read-1", reader, {"ms": ms}).dependencies
    assert not order.order_after("read-2", reader, {"ms": ms}).dependencies
    write = order.order_after("write", writer, {"ms": ms})
    assert write.dependencies == {"read-1", "read-2"}
    assert write.reasons["read-1"] == ("write-after-read: observation.ms, MAIN.FLAG",)
    read = order.order_after("read-3", reader, {"ms": ms})
    assert read.dependencies == {"write"}
    assert read.reasons["write"] == ("read-after-write: observation.ms, MAIN.FLAG",)
    writes = ResolvedAccessPlanner(tmp_path)
    assert not writes.order_after("write-1", writer, {"ms": ms}).dependencies
    second = writes.order_after("write-2", writer, {"ms": ms})
    assert second.dependencies == {"write-1"}
    assert second.reasons["write-1"] == ("write-after-write: observation.ms, MAIN.FLAG",)


def test_path_hazards_preserve_ancestors_descendants_and_component_boundaries(tmp_path):
    scope = Scope(name="paths", inputs_model=Empty, outputs_model=Empty)
    planner = ResolvedAccessPlanner(tmp_path)
    cases = [
        ("parent", "a", True, set()),
        ("first", "a/one", False, {"parent"}),
        ("second", "a/two", False, {"parent"}),
        ("other", "ab", False, set()),
        ("rewrite", "a", True, {"parent", "first", "second"}),
        ("third", "a/three", False, {"rewrite"}),
        ("root-read", ".", False, {"rewrite"}),
        ("root-write", ".", True, {"rewrite", "third", "other", "root-read"}),
        ("after", "ab/child", False, {"root-write"}),
    ]
    for name, relative, writes, expected in cases:
        decision = planner.order_after(name, scope, {}, resolved_path_accesses=[((tmp_path / relative).resolve(), writes)])
        assert decision.dependencies == expected, name
        assert set(decision.reasons) == expected, name


@pytest.mark.parametrize("count", [64, 128, 256])
def test_disjoint_path_planning_avoids_scanning_unrelated_subtrees(monkeypatch, tmp_path, count):
    node_reads = 0

    class CountedTree(access_module._AccessTree):
        def __getattribute__(self, name):
            nonlocal node_reads
            if name in ("state", "children"):
                node_reads += 1
            return super().__getattribute__(name)

    monkeypatch.setattr(access_module, "_AccessTree", CountedTree)
    scope = Scope(name="paths", inputs_model=Empty, outputs_model=Empty)
    planner = ResolvedAccessPlanner(tmp_path)
    paths = [tmp_path / str(index) / "image.fits" for index in range(count)]
    readers = {f"read-{index}" for index in range(count)}
    for index, path in enumerate(paths):
        decision = planner.order_after(f"read-{index}", scope, {}, resolved_path_accesses=[(path, False)])
        assert not decision.dependencies
    # Count actual node inspection, including descendant scans. Disjoint
    # lookups may visit their ancestors, but must not scan earlier siblings.
    # The lower bound also proves that the instrumentation was exercised.
    assert count <= node_reads <= 8 * count * max(len(path.parts) for path in paths)
    assert planner.order_after("write-parent", scope, {}, resolved_path_accesses=[(tmp_path, True)]).dependencies == readers
    assert planner.order_after("read-again", scope, {}, resolved_path_accesses=[(tmp_path / "0" / "image.fits", False)]).dependencies == {"write-parent"}


@pytest.mark.parametrize("kind", ["same-output", "write-path"])
def test_read_contract_cannot_hide_schema_declared_writes(kind, monkeypatch, tmp_path):
    ms = tmp_path / "observation.ms"
    ms.mkdir()
    monkeypatch.setattr(access_module, "resolve_dataset_closure", lambda root, **kwargs: _closure(Path(root), tmp_path))
    kwargs = {}
    outputs = Empty
    if kind == "same-output":
        outputs = MSIn
    else:
        kwargs["field_meta"] = {"ms": ParamMeta(write_path=True)}
    scope = Scope(
        name=kind,
        inputs_model=MSIn,
        outputs_model=outputs,
        dataset_accesses=[DatasetAccess(field="ms", mode="read", columns=DatasetColumns(read=("DATA",)))],
        **kwargs,
    )

    with pytest.raises(DatasetAccessError, match="schema also declares a filesystem write"):
        ResolvedAccessPlanner(tmp_path).order_after(kind, scope, {"ms": ms})


def test_mutable_read_contract_is_refused_before_planning():
    with pytest.raises(ValidationError, match=r"dataset_accesses\[0\].*mutable input field 'ms'.*only read"):
        Scope(
            name="mutable",
            inputs_model=MSIn,
            outputs_model=Empty,
            input_mutability={"ms": Mutability.MUTABLE},
            dataset_accesses=[DatasetAccess(field="ms", mode="read", columns=DatasetColumns(read=("DATA",)))],
        )


@pytest.mark.parametrize(
    "declaration",
    [
        {"mode": "read", "allow_subtable_change": ("QUALITY_TIME_STATISTIC",)},
        {"mode": "write", "table": "ANTENNA", "allow_subtable_change": ("QUALITY_TIME_STATISTIC",)},
        {"mode": "write", "allow_subtable_change": ("ANTENNA",)},
        {"mode": "write", "allow_subtable_change": ("QUALITY_TIME_STATISTIC", "QUALITY_TIME_STATISTIC")},
    ],
)
def test_opaque_subtable_permission_is_a_named_main_writer_contract(declaration):
    with pytest.raises(ValidationError):
        DatasetAccess(field="ms", **declaration)


def test_dataset_contract_keeps_generic_parent_write_for_sibling_ordering(monkeypatch, tmp_path):
    ms = tmp_path / "observation.ms"
    sibling = tmp_path / "other.txt"
    ms.mkdir()
    monkeypatch.setattr(access_module, "resolve_dataset_closure", lambda root, **kwargs: _closure(Path(root), tmp_path))

    class DatasetAndParent(BaseModel):
        ms: MeasurementSetV2
        parent: Path

    class GenericPath(BaseModel):
        path: Path

    hybrid = Scope(
        name="hybrid",
        inputs_model=DatasetAndParent,
        outputs_model=Empty,
        field_meta={"parent": ParamMeta(write_path=True)},
        dataset_accesses=[DatasetAccess(field="ms", mode="write", columns=DatasetColumns(write=("FLAG",)))],
    )
    reader = Scope(name="reader", inputs_model=GenericPath, outputs_model=Empty)

    planner = ResolvedAccessPlanner(tmp_path)
    assert not planner.order_after("hybrid", hybrid, {"ms": ms, "parent": tmp_path}).dependencies
    assert planner.order_after("sibling", reader, {"path": sibling}).dependencies == {"hybrid"}


def test_read_contract_allows_generic_write_to_dataset_parent(monkeypatch, tmp_path):
    ms = tmp_path / "observation.ms"
    ms.mkdir()
    monkeypatch.setattr(access_module, "resolve_dataset_closure", lambda root, **kwargs: _closure(Path(root), tmp_path))

    class DatasetAndParent(BaseModel):
        ms: MeasurementSetV2
        parent: Path

    scope = Scope(
        name="read-with-parent-output",
        inputs_model=DatasetAndParent,
        outputs_model=Empty,
        field_meta={"parent": ParamMeta(write_path=True)},
        dataset_accesses=[DatasetAccess(field="ms", mode="read", columns=DatasetColumns(read=("DATA",)))],
    )

    assert not ResolvedAccessPlanner(tmp_path).order_after("read", scope, {"ms": ms, "parent": tmp_path}).dependencies


def test_alias_parent_subtable_and_shared_external_resource_conflict(monkeypatch, tmp_path):
    left = tmp_path / "left.ms"
    right = tmp_path / "right.ms"
    external = tmp_path / "shared" / "ANTENNA"
    for path in (left / "ANTENNA", right, external):
        path.mkdir(parents=True, exist_ok=True)
    alias = tmp_path / "left-alias.ms"
    alias.symlink_to(left, target_is_directory=True)

    def resolve(root, **kwargs):
        root = Path(root).resolve()
        return _closure(root, tmp_path, external) if root in {left.resolve(), right.resolve()} else pytest.fail(str(root))

    monkeypatch.setattr(access_module, "resolve_dataset_closure", resolve)
    main_write = _scope("main", DatasetMode.WRITE)
    antenna_read = _scope("antenna", DatasetMode.READ, table=DatasetTable.ANTENNA)
    order = ResolvedAccessPlanner(tmp_path)
    assert not order.order_after("left", main_write, {"ms": alias}).dependencies
    assert order.order_after("subtable", antenna_read, {"ms": left / "ANTENNA"}).dependencies == {"left"}
    assert order.order_after("shared", antenna_read, {"ms": right}).dependencies == {"left"}


def test_unknown_columns_fall_back_and_unknown_path_needs_reservation(monkeypatch, tmp_path):
    ms = tmp_path / "observation.ms"
    ms.mkdir()
    monkeypatch.setattr(access_module, "resolve_dataset_closure", lambda root, **kwargs: _closure(Path(root), tmp_path))
    scope = _scope("reader", DatasetMode.READ)
    resolved = resolve_scope_dataset_accesses(scope, {"ms": ms}, workspace=tmp_path)
    assert resolved[0].whole_dataset
    assert not resolved[0].columns_known
    assert resolved[0].fallback is DatasetFallback.UNKNOWN_COLUMNS
    assert type(resolved[0]).model_validate_json(resolved[0].model_dump_json()) == resolved[0]

    undeclared = Scope(name="implicit", inputs_model=MSIn, outputs_model=Empty)
    implicit = resolve_scope_dataset_accesses(undeclared, {"ms": ms}, workspace=tmp_path)
    assert implicit[0].fallback is DatasetFallback.UNDECLARED
    assert implicit[0].reason.startswith("undeclared access; read whole dataset")

    with pytest.raises(DatasetAccessError, match="no reservation envelope"):
        resolve_scope_dataset_accesses(scope, {}, workspace=tmp_path)
    reserved = Scope(
        name="dynamic",
        inputs_model=MSIn,
        outputs_model=Empty,
        dataset_accesses=[DatasetAccess(field="ms", mode="write", reservation=tmp_path / "reserved")],
    )
    result = resolve_scope_dataset_accesses(reserved, {}, workspace=tmp_path)
    assert not result[0].path_known
    assert result[0].fallback is DatasetFallback.UNKNOWN_PATH
    assert result[0].resources == ((tmp_path / "reserved").resolve(),)


def test_unset_optional_dataset_field_declares_no_access(tmp_path):
    class OptionalMS(BaseModel):
        ms: MeasurementSetV2 | None = None

    scope = Scope(
        name="optional",
        inputs_model=OptionalMS,
        outputs_model=Empty,
        dataset_accesses=[DatasetAccess(field="ms", mode="read")],
    )

    assert resolve_scope_dataset_accesses(scope, {"ms": None}, workspace=tmp_path) == ()
    assert resolve_scope_dataset_accesses(scope, {}, workspace=tmp_path) == ()


def test_missing_required_nullable_output_still_needs_a_reservation(tmp_path):
    class RequiredNullableMS(BaseModel):
        ms: MeasurementSetV2 | None

    def scope_with(reservation: Path | None) -> Scope:
        return Scope(
            name="required-nullable-output",
            inputs_model=Empty,
            outputs_model=RequiredNullableMS,
            dataset_accesses=[DatasetAccess(field="ms", mode="create", reservation=reservation)],
        )

    with pytest.raises(DatasetAccessError, match="unknown path and no reservation"):
        resolve_scope_dataset_accesses(scope_with(None), {}, workspace=tmp_path)

    reservation = tmp_path / "reserved.ms"
    resolved = resolve_scope_dataset_accesses(scope_with(reservation), {}, workspace=tmp_path)
    assert not resolved[0].path_known
    assert resolved[0].resources == (reservation.resolve(),)
    assert resolve_scope_dataset_accesses(scope_with(None), {"ms": None}, workspace=tmp_path) == ()


def test_unresolved_implicit_optional_output_is_not_treated_as_absent(tmp_path):
    class Stem(BaseModel):
        stem: str

    class OptionalMS(BaseModel):
        ms: MeasurementSetV2 | None = None

    scope = Scope(
        name="implicit-output",
        inputs_model=Stem,
        outputs_model=OptionalMS,
        field_meta={"ms": ParamMeta(implicit="{stem}.ms")},
        dataset_accesses=[DatasetAccess(field="ms", mode="create")],
    )

    with pytest.raises(DatasetAccessError, match="unknown path and no reservation"):
        resolve_scope_dataset_accesses(scope, {}, workspace=tmp_path)


def test_resolved_access_rejects_cross_field_inconsistency(tmp_path):
    root = (tmp_path / "observation.ms").resolve()
    declaration = DatasetAccess(field="ms", mode="read", columns=DatasetColumns(read=("DATA",)))
    valid = {
        "field": "ms",
        "declaration": declaration,
        "requested_path": root,
        "root": root,
        "resources": (root,),
        "mode": "read",
        "whole_dataset": False,
        "path_known": True,
        "columns_known": True,
        "closure_status": "valid",
        "reason": "read observation.ms, MAIN.DATA",
    }
    assert ResolvedDatasetAccess.model_validate(valid).resources == (root,)
    for update, message in (
        ({"mode": "write"}, "field/mode"),
        ({"resources": ()}, "at least one resource"),
        ({"resources": ((tmp_path / "other").resolve(),)}, "root must be one"),
        ({"path_known": False}, "unknown dataset path"),
        ({"columns_known": False}, "columns_known"),
        ({"whole_dataset": True}, "fallback reason"),
    ):
        with pytest.raises(ValidationError, match=message):
            ResolvedDatasetAccess.model_validate({**valid, **update})


def test_dataset_access_fields_must_be_direct_paths():
    class Nested(BaseModel):
        value: Path

    class Invalid(BaseModel):
        integer: int
        nested: Nested
        paths: list[Path]
        mixed: Path | int
        ms: Path

    for field in ("integer", "nested", "paths", "mixed"):
        with pytest.raises(ValidationError, match="direct Path or MS-compatible"):
            Scope(name="invalid", inputs_model=Invalid, outputs_model=Empty, dataset_accesses=[DatasetAccess(field=field, mode="read")])
    with pytest.raises(ValidationError, match="root_field.*direct Path"):
        Scope(
            name="invalid-root",
            inputs_model=Invalid,
            outputs_model=Empty,
            dataset_accesses=[DatasetAccess(field="ms", root_field="integer", table="ANTENNA", mode="read")],
        )
    assert Scope(name="valid", inputs_model=MSIn, outputs_model=Empty, dataset_accesses=[DatasetAccess(field="ms", mode="read")])
    with pytest.raises(DatasetAccessError, match="path-compatible"):
        resolve_scope_dataset_accesses(_scope("bad-value", DatasetMode.READ), {"ms": 7}, workspace=Path.cwd())


def test_create_refuses_an_existing_target(tmp_path):
    existing = tmp_path / "existing.ms"
    existing.mkdir()
    with pytest.raises(DatasetAccessError, match="already exists.*--overwrite"):
        resolve_scope_dataset_accesses(_scope("create", DatasetMode.CREATE), {"ms": existing}, workspace=tmp_path)


def test_create_outside_the_workspace_is_refused_while_planning(tmp_path):
    """Post-step revalidation would refuse it only after the tool ran (#268)."""
    workspace = tmp_path / "runs" / "convert"
    workspace.mkdir(parents=True)
    data = tmp_path / "data"
    data.mkdir()
    (workspace / "data").symlink_to(data)
    scope = _scope("create", DatasetMode.CREATE)
    refused = rf"outside the workspace {re.escape(str(workspace))}; .*use a workspace that contains the output"
    for value in (data / "new.ms", Path("../../data/new.ms"), workspace / "data" / "new.ms"):
        with pytest.raises(DatasetAccessError, match=refused):
            resolve_scope_dataset_accesses(scope, {"ms": value}, workspace=workspace)
    existing = data / "old.ms"
    existing.mkdir()
    with pytest.raises(DatasetAccessError, match=refused):
        resolve_scope_dataset_accesses(scope, {"ms": existing}, workspace=workspace, allow_existing_create=True)
    assert existing.is_dir()
    with pytest.raises(DatasetAccessError, match=refused):
        graph_nodes(_create_then_read_recipe(), {"target": data / "new.ms"}, workspace=workspace)  # --dryrun
    (created,) = resolve_scope_dataset_accesses(scope, {"ms": Path("new.ms")}, workspace=workspace)
    assert created.root == workspace / "new.ms"
    (workspace / "link.ms").symlink_to(existing)
    with pytest.raises(DatasetAccessError, match="is a symlink.*overwrite refuses it"):
        resolve_scope_dataset_accesses(scope, {"ms": workspace / "link.ms"}, workspace=workspace, allow_existing_create=True)
    assert existing.is_dir()


SINGLE_CREATE_MODULE = """
from pathlib import Path

from pydantic import BaseModel, field_validator

from shinobi import Cab, DatasetAccess, MeasurementSetV2
from shinobi.steps.schema import ParamMeta


class Target(BaseModel):
    target: Path

    @field_validator("target")
    @classmethod
    def validate_target(cls, value):
        if value.name == "invalid":
            raise ValueError("invalid target")
        return value


class Created(BaseModel):
    ms: MeasurementSetV2


simulate = Cab(
    name="simulate",
    command="create-ms",
    inputs_model=Target,
    outputs_model=Created,
    field_meta={"ms": ParamMeta(implicit="{target}")},
    dataset_accesses=[DatasetAccess(field="ms", mode="create")],
)
"""

SINGLE_CREATE_PYSTEP_MODULE = """
from shinobi import DatasetAccess, MeasurementSetV2
from shinobi.steps.pyfunc import pystep


@pystep(dataset_accesses=[DatasetAccess(field="ms", mode="create")])
def simulate(ms: MeasurementSetV2) -> None:
    raise RuntimeError("dry run executed the pystep")
"""


SINGLE_FITS_ACCESS_MODULE = """
from shinobi import Cab, FITSImage, ProductFamily
from pydantic import BaseModel


class ImageInput(BaseModel):
    image: FITSImage


class FamilyInput(BaseModel):
    images: ProductFamily[FITSImage] | None = None


class MixedInput(ImageInput):
    ms: MeasurementSetV2


image = Cab(name="image", command="read-fits", inputs_model=ImageInput, outputs_model=BaseModel)
family = Cab(name="family", command="read-fits", inputs_model=FamilyInput, outputs_model=BaseModel)
mixed = Cab(name="mixed", command="read-both", inputs_model=MixedInput, outputs_model=BaseModel)
"""


@pytest.mark.parametrize(
    ("target", "scope_backend", "configured_backend", "override", "options", "message"),
    [
        ("wrapped", "slurm", "native", None, ["--target", "new.ms"], "cab orchestration functions are not an ordinary dataset route"),
        ("simulate", None, "slurm", None, ["--target", "new.ms"], "slurm is unavailable"),
        ("simulate", "slurm", "native", None, ["--target", "new.ms"], "slurm is unavailable"),
        ("simulate", "native", "native", "slurm", ["--target", "new.ms"], "slurm is unavailable"),
        ("simulate", "native", "slurm", None, ["--target", "new.ms"], "python-casacore is unavailable"),
        ("simulate", "slurm", "slurm", "native", ["--target", "new.ms"], "python-casacore is unavailable"),
        ("simulate", None, "native", None, ["--target", "invalid"], "parameter validation failed"),
        ("family", None, "slurm", None, [], "FITS family inputs require selecting members"),
        ("image", None, "slurm", None, ["--image", "image.fits"], "contained FITS read refused by backend capability fits-backend-route/v1"),
        ("image", None, "native", None, ["--image", "../outside.fits"], "FITS root must be contained in workspace"),
        ("mixed", None, "slurm", None, ["--image", "image.fits", "--ms", "new.ms"], "mixed strict FITS and MS lifecycle accesses are unsupported"),
    ],
    ids=["wrapped", "default", "scope", "override", "scope-wins", "override-wins", "inputs-first", "fits-family", "fits-backend", "fits-access", "mixed"],
)
def test_single_step_dryrun_shares_stateless_dataset_refusals(tmp_path, monkeypatch, target, scope_backend, configured_backend, override, options, message):
    from click.testing import CliRunner

    from shinobi import datasets
    from shinobi.cli import main

    def missing_inspector():
        raise ModuleNotFoundError("test casacore unavailable")

    monkeypatch.setattr(datasets, "_load_table_factory", missing_inspector)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SHINOBI_OWNERSHIP_REGISTRY", str(tmp_path / "registry.json"))
    monkeypatch.setenv("SHINOBI_BACKEND__DEFAULT", configured_backend)
    module = tmp_path / "pipeline.py"
    module.write_text(
        SINGLE_CREATE_MODULE
        + SINGLE_FITS_ACCESS_MODULE
        + f"\nsimulate = simulate.model_copy(update={{'backend': {scope_backend!r}}})\n"
        + "\nfrom shinobi import step\n\n@step(simulate)\ndef wrapped(ctx):\n    raise AssertionError('must refuse before running')\n"
    )
    args = []
    if override:
        args += ["--backend", override]
    args += ["run", f"{module}:{target}", *options]
    runner = CliRunner()
    actual = runner.invoke(main, args)
    assert actual.exit_code == 1, actual.output
    assert isinstance(actual.exception, SystemExit), actual.output
    assert message in actual.output
    preview = runner.invoke(main, [*args, "--dryrun"])
    assert preview.exit_code == 1, preview.output
    assert isinstance(preview.exception, SystemExit), preview.output
    assert preview.output == actual.output


@pytest.mark.parametrize(
    ("stem", "source", "option"),
    [("pipeline_cab", SINGLE_CREATE_MODULE, "--target"), ("pipeline_pystep", SINGLE_CREATE_PYSTEP_MODULE, "--ms")],
    ids=["cab", "pystep"],
)
def test_single_step_dryrun_refuses_a_create_outside_the_workspace(tmp_path, monkeypatch, stem, source, option):
    from click.testing import CliRunner

    from shinobi import datasets
    from shinobi.cli import main

    monkeypatch.setattr(datasets, "_load_table_factory", lambda: lambda *args, **kwargs: pytest.fail("CREATE planning must not open a dataset"))
    monkeypatch.setenv("SHINOBI_OWNERSHIP_REGISTRY", str(tmp_path / "registry.json"))
    module = tmp_path / f"{stem}.py"
    module.write_text(source)
    workspace = tmp_path / "runs"
    workspace.mkdir()
    monkeypatch.chdir(workspace)
    runner = CliRunner()
    outside = runner.invoke(main, ["run", f"{module}:simulate", option, str(tmp_path / "new.ms"), "--dryrun"])
    assert outside.exit_code != 0
    assert isinstance(outside.exception, SystemExit)
    assert "Error: " in outside.output
    assert "outside the workspace" in outside.output
    monkeypatch.setenv("SHINOBI_CACHE__REQUIRED", '{"simulate": "required-key"}')
    inside = runner.invoke(main, ["run", f"{module}:simulate", option, "nested/new.ms", "--dryrun", "--no-cache"])
    assert inside.exit_code == 0, inside.output
    assert "nested/new.ms" in inside.output
    assert list(workspace.iterdir()) == []
    assert not (tmp_path / "registry.json").exists()


def test_mutating_dataset_scatter_and_nested_recipe_are_bounded_refusals(tmp_path):
    class ManyMS(BaseModel):
        ms: list[MeasurementSetV2]

    scattered = Recipe(
        name="scatter",
        inputs_model=ManyMS,
        outputs_model=Empty,
        steps=[
            StepRef(
                name="read",
                step=_scope("read", DatasetMode.WRITE),
                wiring={"ms": InputRef(field="ms")},
                scatter=ScatterSpec(fields=["ms"]),
            )
        ],
    )
    with pytest.raises(DatasetAccessError, match="scatters a dataset contract"):
        plan_recipe_accesses(scattered, {"ms": [tmp_path / "one.ms"]}, workspace=tmp_path)

    inner = Recipe(
        name="inner",
        inputs_model=MSIn,
        outputs_model=Empty,
        steps=[StepRef(name="read", step=_scope("read", DatasetMode.READ), wiring={"ms": InputRef(field="ms")})],
    )
    outer = Recipe(
        name="outer",
        inputs_model=MSIn,
        outputs_model=Empty,
        steps=[StepRef(name="inner", step=inner, wiring={"ms": InputRef(field="ms")})],
    )
    with pytest.raises(DatasetAccessError, match="nested recipe"):
        plan_recipe_accesses(outer, {"ms": tmp_path / "one.ms"}, workspace=tmp_path)


def test_recipe_plan_adds_no_lineage_and_renders_reason(monkeypatch, tmp_path):
    ms = tmp_path / "observation.ms"
    ms.mkdir()
    monkeypatch.setattr(access_module, "resolve_dataset_closure", lambda root, **kwargs: _closure(Path(root), tmp_path))
    recipe = Recipe(
        name="hazards",
        inputs_model=MSIn,
        outputs_model=Empty,
        steps=[
            StepRef(name="read", step=_scope("read", DatasetMode.READ), wiring={"ms": InputRef(field="ms")}),
            StepRef(
                name="write",
                step=_scope("write", DatasetMode.WRITE, columns=DatasetColumns(write=("FLAG",))),
                wiring={"ms": InputRef(field="ms")},
            ),
        ],
    )
    plan = plan_recipe_accesses(recipe, {"ms": ms}, workspace=tmp_path)
    assert plan.graph.deps == [set(), {0}]
    assert plan.reasons[("write", "read")] == ("write-after-read: observation.ms, MAIN.FLAG",)
    assert recipe.steps[1].wiring["ms"] == InputRef(field="ms")
    nodes = graph_nodes(recipe, {"ms": ms}, workspace=tmp_path)
    compact = render_dag(nodes)
    assert compact.index("read") < compact.index("▼") < compact.index("write")
    assert "write-after-read" not in compact
    rendered = render_dag(nodes, details=True)
    assert "write-after-read: observation.ms, MAIN.FLAG" in rendered

    offload = MutationOrder(tmp_path)
    assert not offload.order_after("read", recipe.steps[0].step, {"ms": ms})
    assert offload.order_after("write", recipe.steps[1].step, {"ms": ms}) == {"read"}
    assert offload.last_decision.reasons["read"] == plan.reasons[("write", "read")]


def test_reusable_validated_step_snapshots_are_authoritative(tmp_path):
    shared = tmp_path / "normalized.ms"

    class RootPaths(BaseModel):
        left: Path
        right: Path

    class NormalizedPath(BaseModel):
        target: ClassVar[Path] = shared
        path: Path

        @field_validator("path")
        @classmethod
        def normalize(cls, _value):
            return cls.target

    writer = Scope(name="writer", inputs_model=NormalizedPath, outputs_model=NormalizedPath)
    recipe = Recipe(
        name="normalized",
        inputs_model=RootPaths,
        outputs_model=Empty,
        steps=[
            StepRef(name="left", step=writer, wiring={"path": InputRef(field="left")}),
            StepRef(name="right", step=writer, wiring={"path": InputRef(field="right")}),
        ],
    )
    raw = {"left": tmp_path / "raw-left.ms", "right": tmp_path / "raw-right.ms"}
    validated = RootPaths(**raw)
    _accesses, snapshots = scope_path_accesses(recipe, validated, workspace=tmp_path)

    local = plan_recipe_accesses(recipe, raw, workspace=tmp_path, validated_inputs=validated, validated_steps=snapshots)
    dryrun = plan_recipe_accesses(recipe, raw, workspace=tmp_path)
    assert local.graph.deps == dryrun.graph.deps == [set(), {0}]
    assert local.reasons == dryrun.reasons


def test_prevalidated_recipe_inputs_are_not_validated_twice(tmp_path):
    calls = 0

    def target_factory():
        nonlocal calls
        calls += 1
        return tmp_path / "generated.ms"

    class GeneratedRoot(BaseModel):
        target: Path = Field(default_factory=target_factory)

    class OnePath(BaseModel):
        target: Path

    reader = Scope(name="reader", inputs_model=OnePath, outputs_model=Empty)
    recipe = Recipe(
        name="single-validation",
        inputs_model=GeneratedRoot,
        outputs_model=Empty,
        steps=[StepRef(name="read", step=reader, wiring={"target": InputRef(field="target")})],
    )
    validated = GeneratedRoot()
    _accesses, snapshots = scope_path_accesses(recipe, validated, workspace=tmp_path)
    plan_recipe_accesses(recipe, validated, workspace=tmp_path, validated_inputs=validated, validated_steps=snapshots)
    assert calls == 1


def test_unresolved_output_ref_does_not_fall_back_to_consumer_default(tmp_path):
    class ProducedPath(BaseModel):
        ms: Path

    class DefaultMS(BaseModel):
        ms: MeasurementSetV2 | None = None

    producer = Scope(name="producer", inputs_model=Empty, outputs_model=ProducedPath)

    def recipe_with(reservation: Path | None):
        consumer = Scope(
            name="consumer",
            inputs_model=DefaultMS,
            outputs_model=Empty,
            dataset_accesses=[DatasetAccess(field="ms", mode="read", reservation=reservation)],
        )
        return Recipe(
            name="dynamic",
            inputs_model=Empty,
            outputs_model=Empty,
            steps=[
                StepRef(name="produce", step=producer),
                StepRef(name="consume", step=consumer, wiring={"ms": OutputRef(step="produce", field="ms")}),
            ],
        )

    reservation = tmp_path / "reserved.ms"
    plan = plan_recipe_accesses(recipe_with(reservation), {}, workspace=tmp_path)
    access = plan.accesses["consume"][0]
    assert not access.path_known
    assert access.resources == (reservation.resolve(),)
    assert access.requested_path is None
    with pytest.raises(DatasetAccessError, match="unknown path and no reservation"):
        plan_recipe_accesses(recipe_with(None), {}, workspace=tmp_path)
    from shinobi.ownership import scope_path_accesses

    with pytest.raises(DatasetAccessError, match="unknown path and no reservation"):
        scope_path_accesses(recipe_with(None), {}, workspace=tmp_path)


def _create_then_read_recipe() -> Recipe:
    class Target(BaseModel):
        target: Path

    class CreatedMS(BaseModel):
        ms: MeasurementSetV2

    creator = Cab(
        name="creator",
        command="create-ms",
        inputs_model=Target,
        outputs_model=CreatedMS,
        field_meta={"ms": ParamMeta(implicit="{target}")},
        dataset_accesses=[DatasetAccess(field="ms", mode="create", columns=DatasetColumns(create=("DATA",)), allow_schema_change=True)],
    )
    reader = Cab(
        name="reader",
        command="read-ms",
        inputs_model=MSIn,
        outputs_model=Empty,
        dataset_accesses=[DatasetAccess(field="ms", mode="read", columns=DatasetColumns(read=("DATA",)))],
    )
    return Recipe(
        name="create-read",
        inputs_model=Target,
        outputs_model=Empty,
        steps=[
            StepRef(name="create", step=creator, wiring={"target": InputRef(field="target")}),
            StepRef(name="read", step=reader, wiring={"ms": OutputRef(step="create", field="ms")}),
        ],
    )


def test_planned_create_identity_flows_to_reader_and_all_planners(monkeypatch, tmp_path):
    target = tmp_path / "future.ms"
    recipe = _create_then_read_recipe()
    monkeypatch.setattr(access_module, "resolve_dataset_closure", lambda *args, **kwargs: pytest.fail("planned dataset was inspected before creation"))

    plan = plan_recipe_accesses(recipe, {"target": target}, workspace=tmp_path)
    read = plan.accesses["read"][0]
    assert read.root == target.resolve()
    assert read.resources == (target.resolve(),)
    assert read.closure_status is None
    assert plan.reasons[("read", "create")] == ("read-after-write: future.ms, MAIN.DATA",)
    from shinobi.ownership import contained_access_issues, scope_path_accesses

    owned, snapshots = scope_path_accesses(recipe, {"target": target}, workspace=tmp_path)
    assert (target.resolve(), True) in owned
    assert snapshots[id(recipe.steps[1])][0].ms == target
    assert not snapshots[id(recipe.steps[1])][1]  # execution validates the actual producer output
    assert contained_access_issues(recipe, {"target": target}, workspace=tmp_path, dataset_resources={target}, validated_steps=snapshots) == ()
    assert "read-after-write: future.ms, MAIN.DATA" in render_dag(graph_nodes(recipe, {"target": target}, workspace=tmp_path), details=True)

    legacy = compile_slurm(recipe, {"target": target}, workdir=str(tmp_path), container_runtime=None)
    assert legacy.jobs[1].depends_on == ["create"]
    assert legacy.jobs[1].access_reasons == ["read-after-write: future.ms, MAIN.DATA"]


def test_worker_dataset_planning_becomes_an_executable_lifecycle_plan(monkeypatch, tmp_path):
    monkeypatch.setenv("SHINOBI_OWNERSHIP_REGISTRY", str(tmp_path / "registry.json"))
    target = tmp_path / "future.ms"
    recipe = _create_then_read_recipe()
    monkeypatch.setattr(access_module, "resolve_dataset_closure", lambda *args, **kwargs: pytest.fail("planned dataset was inspected before creation"))
    bundle = freeze_recipe(recipe, {"target": target}, config=AppConfig(), workspace=tmp_path)
    assert bundle.execution_blocked_reason is not None
    workflow = prepare_worker_slurm(
        bundle,
        submission_root=tmp_path / "runs",
        worker_python=Path(sys.executable),
        dataset_storage_qualification=qualified_storage(tmp_path),
    )
    assert workflow.execution_blocked_reason is None
    assert workflow.jobs[1].depends_on == ["create"]
    assert workflow.jobs[1].access_reasons == ["read-after-write: future.ms, MAIN.DATA"]
    execution = ExecutionPlan.model_validate_json((workflow.submission_dir / "execution.json").read_text())
    assert execution.execution_blocked_reason is None
    assert execution.schema_version == 2
    assert execution.dataset_lifecycle is not None
    assert execution.dataset_lifecycle.mutation
    assert [step.step_path for step in execution.dataset_lifecycle.steps] == ["create", "read"]


def test_worker_preserves_wired_optional_none_as_a_known_absence(monkeypatch, tmp_path):
    monkeypatch.setenv("SHINOBI_OWNERSHIP_REGISTRY", str(tmp_path / "registry.json"))

    class OptionalMS(BaseModel):
        ms: MeasurementSetV2 | None = None

    producer = Cab(name="producer", command="produce", inputs_model=Empty, outputs_model=OptionalMS)
    consumer = Cab(
        name="consumer",
        command="consume",
        inputs_model=OptionalMS,
        outputs_model=Empty,
        dataset_accesses=[DatasetAccess(field="ms", mode="read")],
    )
    recipe = Recipe(
        name="optional-none",
        inputs_model=Empty,
        outputs_model=Empty,
        steps=[
            StepRef(name="produce", step=producer),
            StepRef(name="consume", step=consumer, wiring={"ms": OutputRef(step="produce", field="ms")}),
        ],
    )
    monkeypatch.setattr(access_module, "resolve_dataset_closure", lambda *args, **kwargs: pytest.fail("absent optional dataset was inspected"))
    bundle = freeze_recipe(recipe, {}, config=AppConfig(), workspace=tmp_path)

    workflow = prepare_worker_slurm(
        bundle,
        submission_root=tmp_path / "runs",
        worker_python=Path(sys.executable),
        dataset_storage_qualification=qualified_storage(tmp_path),
    )

    assert [job.name for job in workflow.jobs] == ["produce", "consume"]
    assert workflow.jobs[1].depends_on == ["produce"]


def test_worker_dataset_refusal_removes_staged_submission(monkeypatch, tmp_path):
    ms = tmp_path / "observation.ms"
    ms.mkdir()
    monkeypatch.setattr(access_module, "resolve_dataset_closure", lambda root, **kwargs: _closure(Path(root), tmp_path))
    contradictory = Cab(
        name="contradictory",
        command="read-ms",
        inputs_model=MSIn,
        outputs_model=MSIn,
        dataset_accesses=[DatasetAccess(field="ms", mode="read", columns=DatasetColumns(read=("DATA",)))],
    )
    recipe = Recipe(
        name="contradictory",
        inputs_model=MSIn,
        outputs_model=Empty,
        steps=[StepRef(name="read", step=contradictory, wiring={"ms": InputRef(field="ms")})],
    )
    bundle = freeze_recipe(recipe, {"ms": ms}, config=AppConfig(), workspace=tmp_path)
    submission_root = tmp_path / "runs"

    with pytest.raises(DatasetAccessError, match="schema also declares a filesystem write"):
        prepare_worker_slurm(
            bundle,
            submission_root=submission_root,
            worker_python=Path(sys.executable),
            dataset_storage_qualification=qualified_storage(tmp_path),
        )

    assert submission_root.is_dir()
    assert list(submission_root.iterdir()) == []


def test_read_only_dataset_plan_registers_claim_that_excludes_writer(monkeypatch, tmp_path):
    ms = tmp_path / "observation.ms"
    ms.mkdir()
    monkeypatch.setattr(access_module, "resolve_dataset_closure", lambda root, **kwargs: _closure(Path(root), tmp_path))
    reader = _scope("reader", DatasetMode.READ, columns=DatasetColumns(read=("DATA",)))
    assert scope_requires_ownership(reader)
    accesses, _snapshots = scope_path_accesses(reader, {"ms": ms}, workspace=tmp_path)
    assert accesses and all(not writes for _path, writes in accesses)

    reader_root = tmp_path / "reader-workspace"
    writer_root = tmp_path / "writer-workspace"
    reader_root.mkdir()
    writer_root.mkdir()
    registry = tmp_path / "registry.json"
    lease = acquire_workspace(reader_root, "reader", kind="local", accesses=accesses, registry=registry)
    try:
        with pytest.raises(WorkspaceOwnershipError, match="conflicts"):
            acquire_workspace(writer_root, "writer", kind="slurm", accesses=[(ms, True)], registry=registry)
    finally:
        lease.release()


def test_argv_slurm_compilation_uses_same_plan_but_submission_stays_refused(monkeypatch, tmp_path):
    ms = tmp_path / "observation.ms"
    ms.mkdir()
    monkeypatch.setattr(access_module, "resolve_dataset_closure", lambda root, **kwargs: _closure(Path(root), tmp_path))
    reader = Cab(
        name="reader",
        command="read",
        inputs_model=MSIn,
        outputs_model=Empty,
        dataset_accesses=[DatasetAccess(field="ms", mode="read", columns=DatasetColumns(read=("FLAG",)))],
    )
    writer = Cab(
        name="writer",
        command="write",
        inputs_model=MSIn,
        outputs_model=Empty,
        dataset_accesses=[DatasetAccess(field="ms", mode="write", columns=DatasetColumns(write=("FLAG",)))],
    )
    recipe = Recipe(
        name="hazards",
        inputs_model=MSIn,
        outputs_model=Empty,
        steps=[
            StepRef(name="read", step=reader, wiring={"ms": InputRef(field="ms")}),
            StepRef(name="write", step=writer, wiring={"ms": InputRef(field="ms")}),
        ],
    )

    workflow = compile_slurm(recipe, {"ms": ms}, workdir=str(tmp_path), container_runtime=None)
    assert workflow.jobs[1].depends_on == ["read"]
    assert workflow.jobs[1].access_reasons == ["write-after-read: observation.ms, MAIN.FLAG"]
    assert workflow.execution_blocked_reason is not None
    with pytest.raises(DatasetLifecycleUnavailableError, match="planning-only"):
        submit_slurm(workflow, workdir=str(tmp_path))
    assert not workflow.log_dir.exists()


def test_real_casacore_access_resolution_when_available(tmp_path):
    tables = pytest.importorskip("casacore.tables")
    ms_path = tmp_path / "real.ms"
    ms = tables.default_ms(str(ms_path))
    ms.addcols(tables.maketabdesc([tables.makearrcoldesc("DATA", 0j, ndim=2)]))
    ms.close()

    resolved = resolve_scope_dataset_accesses(
        _scope("read", DatasetMode.READ, columns=DatasetColumns(read=("DATA",))),
        {"ms": ms_path},
        workspace=tmp_path,
    )
    assert resolved[0].closure_status is ClosureStatus.VALID
    assert resolved[0].root == ms_path.resolve()
    assert any(resource.name == "ANTENNA" for resource in resolved[0].resources)


class ColumnInputs(BaseModel):
    ms: MeasurementSetV2
    column: str = "DATA"
    input_column: str | None = None
    prefix: str = "CUSTOM_"


def test_column_templates_resolve_all_roles_without_changing_the_scope(tmp_path, monkeypatch):
    monkeypatch.setattr(access_module, "resolve_dataset_closure", lambda root, **kwargs: _closure(Path(root), tmp_path))
    columns = DatasetColumns(read=("{input_column}",), write=("{prefix}{column}",), create=("{column}",), remove=("OLD_{column}",))
    declaration = DatasetAccess(field="ms", mode="write", columns=columns, allow_schema_change=True)
    scope = Scope(name="templated", inputs_model=ColumnInputs, outputs_model=Empty, dataset_accesses=[declaration])
    values = ColumnInputs(ms=tmp_path / "obs.ms", column="VIS", input_column="DATA").model_dump()
    [resolved] = resolve_scope_dataset_accesses(scope, values, workspace=tmp_path)
    assert resolved.declaration.columns == DatasetColumns(read=("DATA",), write=("CUSTOM_VIS",), create=("VIS",), remove=("OLD_VIS",))
    assert scope.dataset_accesses[0] == declaration and declaration.columns == columns
    assert resolved.columns_known and not resolved.whole_dataset and resolved.fallback is None
    assert ResolvedDatasetAccess.model_validate_json(resolved.model_dump_json()) == resolved
    with pytest.raises(ValidationError, match="concrete CASA column names"):
        ResolvedDatasetAccess.model_validate({**resolved.model_dump(), "declaration": declaration})


@pytest.mark.parametrize("values, unresolved", [({}, set()), ({"column": None}, set()), ({"column": "DEFAULT"}, {"column"})])
def test_missing_column_template_inputs_reserve_the_whole_dataset(tmp_path, monkeypatch, values, unresolved):
    monkeypatch.setattr(access_module, "resolve_dataset_closure", lambda root, **kwargs: _closure(Path(root), tmp_path))
    scope = Scope(
        name="templated",
        inputs_model=ColumnInputs,
        outputs_model=Empty,
        dataset_accesses=[DatasetAccess(field="ms", mode="read", columns=DatasetColumns(read=("DATA", "{column}")))],
    )
    [resolved] = resolve_scope_dataset_accesses(scope, {"ms": tmp_path / "obs.ms", **values}, workspace=tmp_path, unresolved_inputs=unresolved)
    assert resolved.declaration.columns is None and resolved.whole_dataset and not resolved.columns_known
    assert resolved.fallback is DatasetFallback.UNKNOWN_COLUMNS
    assert "unknown-columns" in resolved.reason
    assert scope.dataset_accesses[0].columns.read == ("DATA", "{column}")


@pytest.mark.parametrize("template", ["{a.b}", "{a[0]}", "{a!s}", "{a:>8}", "{a:}", "{}", "{0}", "{ column }", "{{column}}", "BAD-{column}", "{column"])
def test_column_templates_refuse_formatting_and_expression_syntax(template):
    with pytest.raises(ValidationError, match="invalid CASA column name"):
        DatasetColumns(read=(template,))


@pytest.mark.parametrize("annotation", [int, Path, list[str], dict[str, str], str | int])
def test_column_template_inputs_must_be_direct_strings(annotation):
    from pydantic import create_model

    model = create_model("NotString", ms=(MeasurementSetV2, ...), column=(annotation, ...))
    with pytest.raises(ValidationError, match=r"scope 'templated'.*dataset_accesses\[0\].*direct string input 'column'"):
        Scope(name="templated", inputs_model=model, outputs_model=Empty, dataset_accesses=[DatasetAccess(field="ms", mode="read", columns=DatasetColumns(read=("{column}",)))])


def test_column_templates_cannot_address_unknown_or_output_only_fields():
    class Outputs(BaseModel):
        output_column: str

    for name in ("missing", "output_column"):
        with pytest.raises(ValidationError, match=f"unknown input field '{name}'"):
            Scope(
                name="templated",
                inputs_model=ColumnInputs,
                outputs_model=Outputs,
                dataset_accesses=[DatasetAccess(field="ms", mode="read", columns=DatasetColumns(read=(f"{{{name}}}",)))],
            )


def test_column_templates_accept_string_choices_and_nullable_string_inputs(tmp_path, monkeypatch):
    class Choices(BaseModel):
        ms: MeasurementSetV2
        column: Literal["DATA", "CORRECTED_DATA"] | None = None

    monkeypatch.setattr(access_module, "resolve_dataset_closure", lambda root, **kwargs: _closure(Path(root), tmp_path))
    scope = Scope(name="choice", inputs_model=Choices, outputs_model=Empty, dataset_accesses=[DatasetAccess(field="ms", mode="read", columns=DatasetColumns(read=("{column}",)))])
    [resolved] = resolve_scope_dataset_accesses(scope, Choices(ms=tmp_path / "obs.ms", column="CORRECTED_DATA").model_dump(), workspace=tmp_path)
    assert resolved.declaration.columns.read == ("CORRECTED_DATA",)
    [unknown] = resolve_scope_dataset_accesses(scope, Choices(ms=tmp_path / "obs.ms").model_dump(), workspace=tmp_path)
    assert unknown.fallback is DatasetFallback.UNKNOWN_COLUMNS


@pytest.mark.parametrize("value", ["", "BAD-NAME", "A B", "{field}", "DATA\n", "DATA;other", 17])
def test_invalid_resolved_column_names_report_the_scope_and_dataset_field(tmp_path, value):
    scope = Scope(
        name="templated", inputs_model=ColumnInputs, outputs_model=Empty, dataset_accesses=[DatasetAccess(field="ms", mode="read", columns=DatasetColumns(read=("{column}",)))]
    )
    with pytest.raises(DatasetAccessError, match=r"scope 'templated'.*dataset field 'ms'.*columns.read.*(invalid CASA|must be strings)"):
        resolve_scope_dataset_accesses(scope, {"ms": tmp_path / "obs.ms", "column": value}, workspace=tmp_path)


def test_column_templates_apply_to_each_read_list_element(tmp_path, monkeypatch):
    class Lists(BaseModel):
        ms: list[MeasurementSetV2]
        column: str

    monkeypatch.setattr(access_module, "resolve_dataset_closure", lambda root, **kwargs: _closure(Path(root), tmp_path))
    scope = Scope(name="list", inputs_model=Lists, outputs_model=Empty, dataset_accesses=[DatasetAccess(field="ms", mode="read", columns=DatasetColumns(read=("{column}",)))])
    roots = [tmp_path / "left.ms", tmp_path / "right.ms"]
    resolved = resolve_scope_dataset_accesses(scope, Lists(ms=roots, column="CORRECTED_DATA").model_dump(), workspace=tmp_path)
    assert [access.field for access in resolved] == ["ms[0]", "ms[1]"]
    assert all(access.declaration.columns.read == ("CORRECTED_DATA",) for access in resolved)


def test_absent_optional_dataset_does_not_resolve_its_column_template(tmp_path):
    class OptionalDataset(BaseModel):
        ms: MeasurementSetV2 | None = None
        column: str

    scope = Scope(
        name="optional", inputs_model=OptionalDataset, outputs_model=Empty, dataset_accesses=[DatasetAccess(field="ms", mode="read", columns=DatasetColumns(read=("{column}",)))]
    )
    assert resolve_scope_dataset_accesses(scope, {"ms": None, "column": "BAD-NAME"}, workspace=tmp_path) == ()


@pytest.mark.parametrize("mode,table", [("read", "MAIN"), ("create", "MAIN"), ("write", "ANTENNA"), ("write", "SOURCE")])
def test_present_subtable_rewrite_requires_explicit_main_write(mode, table):
    with pytest.raises(ValidationError, match="requires a MAIN write"):
        DatasetAccess(field="ms", mode=mode, table=table, allow_present_subtable_rewrite=True)


def test_present_subtable_rewrite_serialization_preserves_old_records():
    old = DatasetAccess(field="ms", mode="write", table="ANTENNA").model_dump(mode="json")
    assert "allow_present_subtable_rewrite" not in old
    assert not DatasetAccess.model_validate(old).allow_present_subtable_rewrite
    grant = DatasetAccess(field="ms", mode="write", allow_present_subtable_rewrite=True)
    assert DatasetAccess.model_validate_json(grant.model_dump_json()) == grant
    assert grant.model_dump(mode="json")["allow_present_subtable_rewrite"] is True
