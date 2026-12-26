"""Strict dataset metadata follows the same contract in YAML and Python."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest
import yaml
from pydantic import BaseModel, ValidationError

import shinobi
from shinobi import Cab, CasaTab, DatasetAccess, DatasetMode, MSv2, MSv4
from shinobi.dataset_access import DatasetFallback, resolve_scope_dataset_accesses
from shinobi.datasets import CASA_TABLE_V1, MSV2_STRUCTURAL_V1, MSV4_STRUCTURAL_V1, dataset_declarations
from shinobi.exceptions import CabLoadError, DatasetLifecycleUnavailableError
from shinobi.loaders._modelgen import build_model, dtype_to_type, is_file_dtype, narrow_choices
from shinobi.loaders.worker_schema import load_worker_schema
from shinobi.loaders.yaml_cab import loads
from shinobi.offload.bundle import ScopeSpec
from shinobi.policies import build_argv
from shinobi.steps import ParamMeta, ParamPattern, ParamSegment
from shinobi.steps.schema import Mutability, path_fields, readonly_path_fields


def load_cab(**spec):
    return loads(yaml.safe_dump({"cabs": {"tool": {"command": "true", **spec}}}))["tool"]


def test_column_template_yaml_and_python_resolve_and_freeze_equivalently(tmp_path, monkeypatch):
    from shinobi import DatasetColumns
    from tests.test_dataset_access import _closure
    import shinobi.dataset_access as access_module

    loaded = load_cab(
        inputs={"ms": {"dtype": "MSv2", "required": True}, "data.column": {"dtype": "str", "default": "DATA", "choices": ["DATA", "CORRECTED_DATA"]}},
        dataset_accesses=[{"field": "ms", "mode": "read", "columns": {"read": ["{data_column}"]}}],
    )
    manual = Cab(
        name="tool",
        command="true",
        inputs_model=loaded.inputs_model,
        outputs_model=loaded.outputs_model,
        dataset_accesses=[DatasetAccess(field="ms", mode="read", columns=DatasetColumns(read=("{data_column}",)))],
    )
    restored = ScopeSpec.model_validate_json(ScopeSpec.capture(loaded).model_dump_json()).restore()
    assert restored.dataset_accesses == manual.dataset_accesses == loaded.dataset_accesses
    monkeypatch.setattr(access_module, "resolve_dataset_closure", lambda root, **kwargs: _closure(Path(root), tmp_path))
    values = loaded.inputs_model(ms=tmp_path / "obs.ms", data_column="CORRECTED_DATA").model_dump()
    resolved = [resolve_scope_dataset_accesses(scope, values, workspace=tmp_path) for scope in (loaded, manual, restored)]
    assert resolved[0] == resolved[1] == resolved[2]
    assert resolved[0][0].declaration.columns.read == ("CORRECTED_DATA",)
    with pytest.raises(CabLoadError, match="invalid CASA column name.*attribute/index access"):
        load_cab(inputs={"ms": {"dtype": "MSv2"}, "data.column": {"dtype": "str"}}, dataset_accesses=[{"field": "ms", "mode": "read", "columns": {"read": ["{data.column}"]}}])


def test_concise_names_are_identical_public_compatibility_aliases():
    import shinobi.datasets as datasets
    import shinobi.steps as steps

    for module in (shinobi, datasets, steps):
        assert module.MSv2 is module.MeasurementSetV2 is MSv2
        assert module.CasaTab is module.CasaTable is CasaTab
        assert module.MSv4 is module.MeasurementSetV4 is MSv4
    model = build_model(
        "Strict",
        {
            "ms": ("mSv2", True, None),
            "long_ms": ("MeasurementSetV2", False, None),
            "tab": ("cAsAtAb", False, None),
            "long_tab": ("CasaTable", False, None),
        },
    )
    assert dataset_declarations(model) == {
        "ms": MSV2_STRUCTURAL_V1,
        "long_ms": MSV2_STRUCTURAL_V1,
        "tab": CASA_TABLE_V1,
        "long_tab": CASA_TABLE_V1,
    }
    schema = model.model_json_schema()
    assert schema["properties"]["ms"]["x-shinobi-dataset"]["profile"] == "msv2-structural/v1"
    assert model(ms="future.ms").model_dump(mode="json") == {"ms": "future.ms", "long_ms": None, "tab": None, "long_tab": None}
    loaded = load_cab(inputs={"ms": {"dtype": "MeasurementSetV2"}, "tab": {"dtype": "CasaTable"}})
    assert dataset_declarations(loaded.inputs_model) == {"ms": MSV2_STRUCTURAL_V1, "tab": CASA_TABLE_V1}
    assert path_fields(loaded.inputs_model) == {"ms", "tab"}


@pytest.mark.parametrize("dtype", ["msv4", "MeasurementSetV4"])
def test_msv4_yaml_retains_declaration_and_path_validation(dtype):
    cab = load_cab(inputs={"ms": {"dtype": dtype, "default": None}}, outputs={"out": {"dtype": "MSv4"}})
    assert dataset_declarations(cab.inputs_model) == {"ms": MSV4_STRUCTURAL_V1}
    assert dataset_declarations(cab.outputs_model) == {"out": MSV4_STRUCTURAL_V1}
    assert path_fields(cab.inputs_model) == {"ms"}
    assert cab.inputs_model(ms="plain-directory").ms == Path("plain-directory")
    assert cab.inputs_model().ms is None


@pytest.mark.parametrize("dtype", ["list:MSv4", "List[MeasurementSetV4]", "Tuple[int, MSv4]", "Union[MS, List[MSv4]]"])
def test_msv4_composite_refused_in_executable_cab(dtype):
    assert dtype_to_type(dtype) is not str
    with pytest.raises(CabLoadError, match="strict dataset field"):
        load_cab(inputs={"ms": {"dtype": dtype}})


def test_registry_keeps_atomic_file_detection_and_config_composites(tmp_path):
    assert dtype_to_type("MS") is Path
    assert dtype_to_type("unknown") is str
    assert dtype_to_type("MSv2") is MSv2
    assert dtype_to_type("CasaTab") is CasaTab
    assert dtype_to_type("List[MSv2]") == list[MSv2]
    for dtype in ("MS", " mSv2 ", "MeasurementSetV2", "CasaTab", "CasaTable", " MSv4 ", "MeasurementSetV4"):
        assert is_file_dtype(dtype)
    assert not is_file_dtype("List[MSv2]")
    source = tmp_path / "config.yaml"
    source.write_text("name: config\ninputs: {group: {members: {dtype: 'List[MSv2]'}}}")
    config = load_worker_schema(source)
    assert dataset_declarations(config.inputs_model) == {"group.members[]": MSV2_STRUCTURAL_V1}


def test_yaml_matches_python_accesses_and_argv_with_sanitized_names():
    raw_access = {
        "field": "data_ms",
        "mode": "write",
        "table": "MAIN",
        "columns": {"read": ["DATA"], "write": ["FLAG"], "create": ["MODEL_DATA"], "remove": ["OLD"]},
        "selection": {"row_ranges": [[0, 10]], "field_ids": [0]},
        "allow_schema_change": True,
        "allow_row_count_change": True,
        "allow_keyword_change": True,
        "reservation": "products",
    }
    loaded = load_cab(inputs={"data.ms": {"dtype": "MSv2", "required": True, "mutable": True}}, dataset_accesses=[raw_access])

    class Inputs(BaseModel):
        data_ms: MSv2

    class Outputs(BaseModel):
        pass

    native = Cab(
        name="tool",
        command="true",
        inputs_model=Inputs,
        outputs_model=Outputs,
        field_meta={"data_ms": ParamMeta(nom_de_guerre="data.ms")},
        input_mutability={"data_ms": Mutability.MUTABLE},
        dataset_accesses=[DatasetAccess.model_validate(raw_access)],
    )
    assert loaded.dataset_accesses == native.dataset_accesses
    assert loaded.input_mutability == native.input_mutability
    assert dataset_declarations(loaded.inputs_model) == dataset_declarations(native.inputs_model)
    assert build_argv(loaded, loaded.inputs_model(data_ms="obs.ms").model_dump()) == build_argv(native, Inputs(data_ms="obs.ms").model_dump())
    restored = ScopeSpec.model_validate_json(ScopeSpec.capture(loaded).model_dump_json()).restore()
    assert restored.dataset_accesses == loaded.dataset_accesses
    assert dataset_declarations(restored.inputs_model) == dataset_declarations(loaded.inputs_model)
    assert build_argv(restored, restored.inputs_model(data_ms="obs.ms").model_dump()) == build_argv(loaded, loaded.inputs_model(data_ms="obs.ms").model_dump())


@pytest.mark.parametrize(
    "raw, message",
    [
        ({}, "dataset_accesses must be a list"),
        ([None], r"dataset_accesses\[0\].*mapping"),
        ([{"field": "ms", "mode": "read"}, {"field": "ms", "mode": "bogus"}], r"dataset_accesses\[1\]"),
        ([{"field": "data.ms", "mode": "read"}], r"dataset_accesses\[0\].*unknown field 'data.ms'.*data_ms"),
        ([{"field": "data_ms", "mode": "read", "root_field": "data.ms"}], r"dataset_accesses\[0\].*unknown root_field"),
    ],
)
def test_dataset_errors_name_cab_and_index(raw, message):
    with pytest.raises(CabLoadError, match=message) as error:
        load_cab(inputs={"data.ms": {"dtype": "MSv2"}}, dataset_accesses=raw)
    assert "cab 'tool'" in str(error.value)


def test_unrelated_cab_validation_errors_keep_their_type():
    with pytest.raises(ValidationError):
        load_cab(sandbox="invalid")


@pytest.mark.parametrize("cache", [False, True, None])
def test_cache_policy_matches_python_and_survives_worker_capture(cache):
    loaded = load_cab(cache=cache)
    native = Cab(name="tool", command="true", inputs_model=loaded.inputs_model, outputs_model=loaded.outputs_model, cache=cache)
    restored = ScopeSpec.model_validate_json(ScopeSpec.capture(loaded).model_dump_json()).restore()
    assert loaded.cache is native.cache is restored.cache is cache
    assert load_cab().cache is None


@pytest.mark.parametrize("cache", ["false", 0, 1, [], {}])
def test_cache_policy_rejects_non_booleans(cache):
    with pytest.raises(CabLoadError, match="cab 'tool'.*cache.*true, false or null"):
        load_cab(cache=cache)


def test_cache_policy_composition(tmp_path):
    from shinobi.loaders.yaml_cab import load_file

    base = tmp_path / "base.yaml"
    base.write_text("lib: {base: {command: 'true', cache: false}}\ncabs: {inherited: {_use: lib.base}}\n")
    source = tmp_path / "tool.yaml"
    source.write_text("_include: base.yaml\ncabs: {overridden: {_use: lib.base, cache: true}, inherited: {cache: true}}\n")
    assert loads(base.read_text())["inherited"].cache is False
    assert {name: cab.cache for name, cab in load_file(source).items()} == {"inherited": True, "overridden": True}


def test_uncached_yaml_reader_recreates_deleted_sidecar(tmp_path, monkeypatch):
    import shutil
    from shinobi import Recipe
    from shinobi.config import AppConfig
    from shinobi.steps import InputRef
    from tests._dataset_fixtures import attempts, make_ms

    root = make_ms(tmp_path / "obs.ms")
    monkeypatch.chdir(tmp_path)
    loaded = load_cab(
        cache=False,
        command=f"{sys.executable} -c",
        inputs={
            "script": {
                "dtype": "str",
                "default": "import sys; from pathlib import Path; p=Path(sys.argv[1]+'.flagversions'); p.mkdir(exist_ok=True); (p/'flags.pre').write_text('backup')",
                "policies": {"positional_head": True},
            },
            "ms": {"dtype": "MSv2", "required": True, "policies": {"positional": True}},
        },
        dataset_accesses=[{"field": "ms", "mode": "read"}],
    )
    recipe = Recipe(name="backup", inputs_model=loaded.inputs_model, outputs_model=loaded.outputs_model, cache=True)
    recipe.add_step("save", loaded, ms=InputRef(field="ms"))
    config = AppConfig(cache={"enabled": True, "dir": str(tmp_path / "cache")})
    sidecar = root.with_name(root.name + ".flagversions")
    assert recipe(ms=root, config=config).success
    assert (sidecar / "flags.pre").read_text() == "backup"
    shutil.rmtree(sidecar)
    assert recipe(ms=root, config=config).success
    assert (sidecar / "flags.pre").read_text() == "backup"
    assert all(attempt.leaves[0].cache.decision == "disabled" for attempt in attempts(tmp_path))
    # An explicit call-time override still has precedence over the cab.
    assert loaded(ms=root, config=config, cache=True).success
    assert attempts(tmp_path)[-1].leaves[0].cache.decision == "miss"


def test_uncached_yaml_writer_uses_existing_runtime_refusal(tmp_path, monkeypatch):
    from tests._dataset_fixtures import make_ms

    root = make_ms(tmp_path / "obs.ms")
    monkeypatch.chdir(tmp_path)
    loaded = load_cab(cache=False, inputs={"ms": {"dtype": "MSv2", "required": True, "mutable": True}})
    with pytest.raises(DatasetLifecycleUnavailableError, match="caching.*disabled|cache=False"):
        loaded(ms=root)
    assert loaded(ms=root, cache=True, cache_dir=str(tmp_path / "cache")).success


def test_mutable_field_cannot_be_downgraded_to_explicit_read():
    with pytest.raises(CabLoadError, match=r"dataset_accesses\[0\].*mutable input field 'ms'.*only read"):
        load_cab(
            inputs={"ms": {"dtype": "MSv2", "mutable": True}},
            dataset_accesses=[{"field": "ms", "mode": "read"}],
        )

    loaded = load_cab(
        inputs={"ms": {"dtype": "MSv2", "mutable": True}},
        dataset_accesses=[{"field": "ms", "mode": "read"}, {"field": "ms", "mode": "write", "table": "ANTENNA"}],
    )
    assert [access.mode for access in loaded.dataset_accesses] == [DatasetMode.READ, DatasetMode.WRITE]


@pytest.mark.parametrize("dtype", ["list:CasaTab", "Tuple[int, MSv2]", "Union[MSv2, List[MSv2]]"])
def test_executable_strict_containers_are_refused(dtype):
    with pytest.raises(CabLoadError, match="strict dataset field.*(nested|containers)"):
        load_cab(inputs={"ms": {"dtype": dtype}})


@pytest.mark.parametrize("dtype", ["List[MSv2]", "list:MSv2"])
def test_optional_strict_lists_preserve_path_metadata_and_argv(dtype):
    loaded = load_cab(
        inputs={"ms": {"dtype": dtype, "default": None, "policies": {"positional": True, "repeat": "list"}}},
        dataset_accesses=[{"field": "ms", "mode": "read", "columns": {"read": ["DATA"]}}],
    )
    assert loaded.inputs_model().ms is None
    values = loaded.inputs_model(ms=["first.ms", "second.ms"])
    assert values.ms == [Path("first.ms"), Path("second.ms")]
    assert values.model_dump(mode="json") == {"ms": ["first.ms", "second.ms"]}
    assert dataset_declarations(loaded.inputs_model) == {"ms[]": MSV2_STRUCTURAL_V1}
    assert build_argv(loaded, {"ms": values.ms})[-2:] == ["first.ms", "second.ms"]
    assert resolve_scope_dataset_accesses(loaded, {}, workspace=Path.cwd()) == ()


@pytest.mark.parametrize("dtype", ["Union[str, MSv2]", "Union[MSv2, File]", "Union[CasaTab, int]"])
def test_executable_mixed_strict_unions_are_refused(dtype):
    with pytest.raises(CabLoadError, match="cab 'tool'.*field 'ms'.*mixed unions"):
        load_cab(inputs={"ms": {"dtype": dtype}})
    model = build_model("Config", {"ms": (dtype, False, None)})
    assert "ms" in dataset_declarations(model)


def test_conflicting_strict_union_has_loader_context_only():
    with pytest.raises(CabLoadError, match="cab 'tool'.*field tool_Inputs.ms has conflicting dataset declarations"):
        load_cab(inputs={"ms": {"dtype": "Union[MSv2, CasaTab]"}})
    model = build_model("Python", {"ms": ("Union[MSv2, CasaTab]", False, None)})
    with pytest.raises(TypeError, match="field Python.ms has conflicting dataset declarations"):
        dataset_declarations(model)


@pytest.mark.parametrize("dtype", ["MSv2", "CasaTab"])
def test_direct_optional_strict_scalar_retains_path_and_none(dtype):
    loaded = load_cab(inputs={"ms": {"dtype": dtype, "default": None}})
    assert loaded.inputs_model().ms is None
    assert loaded.inputs_model(ms="obs.ms").ms == Path("obs.ms")
    assert "ms" in dataset_declarations(loaded.inputs_model)


@pytest.mark.parametrize("dtype", ["MSv2", "CasaTab", "List[MSv2]", "MSv4", "MeasurementSetV4"])
def test_strict_choices_cannot_erase_declarations(dtype):
    with pytest.raises(ValueError, match="strict dataset choices"):
        narrow_choices(dtype_to_type(dtype), ["obs.ms"])
    with pytest.raises(CabLoadError, match="strict dataset choices"):
        load_cab(inputs={"ms": {"dtype": dtype, "choices": ["obs.ms"]}})


@pytest.mark.parametrize("key", ["input_patterns", "output_patterns"])
@pytest.mark.parametrize("dtype", ["MSv2", "List[CasaTab]", "Union[str, MSv2]", "MSv4"])
def test_dynamic_strict_patterns_refused_in_yaml_and_python(key, dtype):
    pattern = {"segments": [{"regex": ".+"}, {"attrs": {"ms": {"dtype": dtype}}}]}
    with pytest.raises(CabLoadError, match="strict dataset patterns"):
        load_cab(**{key: [pattern]})
    built = ParamPattern(segments=[ParamSegment(regex=".+"), ParamSegment(attrs={"ms": ParamMeta(dtype=dtype)})])
    with pytest.raises(ValidationError, match="strict dataset patterns"):
        Cab(name="tool", command="true", inputs_model=BaseModel, outputs_model=BaseModel, **{key: [built]})


def test_optional_strict_paths_and_legacy_shapes_remain_supported():
    loaded = load_cab(
        inputs={"ms": {"dtype": "MSv2", "writable": False}, "legacy": {"dtype": "List[MS]"}, "choice": {"dtype": "MS", "choices": ["a.ms"]}},
        input_patterns=[{"segments": [{"regex": ".+"}, {"attrs": {"ms": {"dtype": "MS"}}}]}],
        dataset_accesses=None,
    )
    assert loaded.inputs_model().ms is None
    assert dataset_declarations(loaded.inputs_model) == {"ms": MSV2_STRUCTURAL_V1}
    assert path_fields(loaded.inputs_model) == {"ms", "legacy"}
    assert readonly_path_fields(loaded.inputs_model, loaded.field_meta) == {"ms"}
    assert loaded.dataset_accesses == []
    assert loaded.inputs_model(choice="a.ms", legacy=["b.ms"]).legacy == [Path("b.ms")]


def test_access_lists_replace_in_use():
    loaded = loads("""
lib:
  base:
    command: true
    inputs: {ms: {dtype: MSv2}}
    dataset_accesses: [{field: ms, mode: read}]
cabs:
  writer:
    _use: lib.base
    command: 'true'
    dataset_accesses: [{field: ms, mode: write}]
""")["writer"]
    assert loaded.dataset_accesses == [DatasetAccess(field="ms", mode="write")]


def test_mutable_omitted_access_reserves_whole_dataset(tmp_path, monkeypatch):
    from tests.test_dataset_access import _closure
    import shinobi.dataset_access as access_module

    root = tmp_path / "obs.ms"
    root.mkdir()
    monkeypatch.setattr(access_module, "resolve_dataset_closure", lambda *args, **kwargs: _closure(root, tmp_path))
    loaded = load_cab(inputs={"ms": {"dtype": "MSv2", "required": True, "mutable": True}})
    (access,) = resolve_scope_dataset_accesses(loaded, {"ms": root}, workspace=tmp_path)
    assert access.mode is DatasetMode.WRITE
    assert access.whole_dataset
    assert access.fallback is DatasetFallback.UNDECLARED


@pytest.mark.parametrize("outputs", [{}, {"antenna": {"dtype": "MSv2"}}])
def test_casatab_subtable_root_field_cannot_bypass_dispatch(tmp_path, outputs):
    loaded = load_cab(
        inputs={"ms": {"dtype": "MSv2"}, "antenna": {"dtype": "CasaTab"}},
        outputs=outputs,
        dataset_accesses=[{"field": "antenna", "root_field": "ms", "mode": "read", "table": "ANTENNA"}],
    )
    with pytest.raises(DatasetLifecycleUnavailableError, match="accepts only MeasurementSetV2.*antenna"):
        loaded(ms=tmp_path / "obs.ms", antenna=tmp_path / "ANTENNA", workspace=tmp_path)


def test_loaded_real_ms_reader_commits(tmp_path, monkeypatch):
    tables = pytest.importorskip("casacore.tables")
    np = pytest.importorskip("numpy")
    from tests._dataset_fixtures import ROWS, make_ms

    root = make_ms(tmp_path / "obs.ms")
    with tables.table(str(root), readonly=False, ack=False) as table:
        table.putcol("DATA", np.zeros((table.nrows(), 1, 1), dtype=np.complex64))
    monkeypatch.setenv("SHINOBI_OWNERSHIP_REGISTRY", str(tmp_path / "registry.json"))
    monkeypatch.chdir(tmp_path)
    loaded = load_cab(
        command=f"{sys.executable} -c",
        inputs={
            "script": {
                "dtype": "str",
                "default": f"import sys; from casacore.tables import table; t=table(sys.argv[1],readonly=True,ack=False); assert t.getcol('DATA').shape[0] == {ROWS}; t.close()",
                "policies": {"positional_head": True},
            },
            "ms": {"dtype": "MSv2", "required": True, "policies": {"positional": True}},
        },
        dataset_accesses=[{"field": "ms", "mode": "read", "columns": {"read": ["DATA"]}}],
    )
    result = loaded(ms=root, workspace=tmp_path)
    assert result.success
    records = list((tmp_path / ".shinobi" / "dataset-attempts").glob("*.json"))
    assert len(records) == 1
    assert shinobi.read_dataset_attempt(records[0]).outcome == "committed"
