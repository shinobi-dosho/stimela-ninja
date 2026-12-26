"""Qualify the dependency-free MSv4 metadata inspector."""

import json
import os
from pathlib import Path
from zipfile import ZipFile

import pytest

from shinobi.datasets import MSV4_STRUCTURAL_V1, DatasetKind
from shinobi.msv4 import MSv4Descriptor, MSv4InspectionLimits, MSv4Status, inspect_msv4
from tests._msv4_fixtures import array, consolidate, group, make_msv4, read_metadata, write_metadata


def test_xradio_visibility_metadata_matches_zarr_inventory(tmp_path):
    fixture = Path(__file__).parent / "fixtures" / "msv4_xradio"
    with ZipFile(fixture / "metadata.zip") as archive:
        archive.extractall(tmp_path)

    report = inspect_msv4(tmp_path)
    inventory = json.loads((fixture / "nodes.json").read_text())
    assert report.status is MSv4Status.VALID, report.message
    assert report.expected is MSV4_STRUCTURAL_V1
    assert report.partitions == ("source_0",)
    assert list(report.nodes) == inventory


@pytest.mark.parametrize("consolidated", [True, False])
def test_valid_profiles_and_json_schema(tmp_path, consolidated):
    root = make_msv4(tmp_path / "no-suffix", partitions=("part", "second"), consolidated=consolidated, extra=True)
    report = inspect_msv4(root)
    assert report.valid, report
    assert report.status is MSv4Status.VALID
    assert report.expected is MSV4_STRUCTURAL_V1
    assert report.expected.kind is DatasetKind.MEASUREMENT_SET_V4
    assert report.partitions == ("part", "second")
    assert set(report.nodes) == {p.parent.relative_to(root).as_posix() for p in root.rglob("zarr.json")} - {"."}
    assert MSv4Descriptor.model_validate_json(report.model_dump_json()) == report
    assert MSv4Descriptor.model_json_schema()["properties"]["path"]["format"] == "path"


def test_missing_regular_and_symlink_root(tmp_path):
    path = tmp_path / "missing"
    assert inspect_msv4(path).status is MSv4Status.MISSING_PATH
    path.touch()
    assert inspect_msv4(path).status is MSv4Status.NOT_A_DIRECTORY
    root = make_msv4(tmp_path / "store")
    link = tmp_path / "link"
    link.symlink_to(root, target_is_directory=True)
    assert inspect_msv4(link).status is MSv4Status.INVALID


def test_zarr_v2_and_empty_or_stray_roots(tmp_path):
    root = tmp_path / "store"
    root.mkdir()
    (root / ".zgroup").write_text('{"zarr_format":2}')
    assert inspect_msv4(root).status is MSv4Status.UNSUPPORTED
    (root / ".zgroup").unlink()
    group(root)
    assert inspect_msv4(root).status is MSv4Status.INVALID
    make_msv4(root)
    group(root / "unrelated")
    report = inspect_msv4(root)
    assert report.status is MSv4Status.INVALID
    assert "visibility partition" in report.message


@pytest.mark.parametrize(("kind", "status"), [("spectrum", MSv4Status.UNSUPPORTED), ("WVR", MSv4Status.UNSUPPORTED), ("other", MSv4Status.INVALID)])
def test_unsupported_partition_types(tmp_path, kind, status):
    root = make_msv4(tmp_path / "store")
    part = root / "part"
    document = read_metadata(part)
    document["attributes"]["type"] = kind
    write_metadata(part, document)
    assert inspect_msv4(root).status is status


@pytest.mark.parametrize(
    "limits",
    [
        MSv4InspectionLimits(max_nodes=4),
        MSv4InspectionLimits(max_depth=1),
        MSv4InspectionLimits(max_document_bytes=128),
        MSv4InspectionLimits(max_total_bytes=600),
    ],
)
def test_metadata_limits(tmp_path, limits):
    root = make_msv4(tmp_path / "store")
    report = inspect_msv4(root, limits=limits)
    assert report.status is MSv4Status.LIMIT_EXCEEDED, report
    assert "limit exceeded" in report.message
    assert report.nodes == ()


def test_bounds_reject_nonpositive_and_noninteger_limits():
    for value in (0, -1, True, 3.5):
        with pytest.raises(ValueError, match="max_depth"):
            MSv4InspectionLimits(max_depth=value)


@pytest.mark.parametrize("entry", ["stray", "symlink", "fifo", "metadata-symlink", "metadata-fifo", "metadata-directory"])
def test_group_and_metadata_reject_unsafe_entries(tmp_path, entry):
    root = make_msv4(tmp_path / "store")
    part = root / "part"
    if entry.startswith("metadata"):
        metadata = part / "zarr.json"
        metadata.rename(tmp_path / "source.json")
        if entry == "metadata-symlink":
            metadata.symlink_to(tmp_path / "source.json")
        elif entry == "metadata-fifo":
            os.mkfifo(metadata)
        else:
            metadata.mkdir()
    elif entry == "stray":
        (part / "stray").touch()
    elif entry == "symlink":
        (part / "other").symlink_to(part / "antenna_xds", target_is_directory=True)
    else:
        os.mkfifo(part / "bad")
    assert inspect_msv4(root).status is MSv4Status.INVALID


def test_skips_array_members_and_checks_group_entries_incrementally(tmp_path, monkeypatch):
    root = make_msv4(tmp_path / "store")
    (root / "part" / "VISIBILITY" / "chunk-tree").symlink_to(tmp_path / "missing")
    os.mkfifo(root / "part" / "VISIBILITY" / "opaque-fifo")
    assert inspect_msv4(root).valid

    bad_entry = root / "stray"
    bad_entry.touch()
    real_scandir = os.scandir
    with real_scandir(root) as entries:
        bad = next(entry for entry in entries if entry.name == "stray")

    class Entries:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def __iter__(self):
            yield bad
            pytest.fail("malformed group entries must stop the scan early")

    monkeypatch.setattr(os, "scandir", lambda _: Entries())
    assert inspect_msv4(root).status is MSv4Status.INVALID


@pytest.mark.parametrize(
    "data",
    [
        b'{"zarr_format":3,"node_type":"group","attributes":{"dup":0,"dup":1}}',
        b'{"zarr_format":3,"node_type":"group","attributes":{"number":NaN}}',
        b'{"zarr_format":3,"node_type":"group","attributes":{"number":1e9999}}',
        b'{"zarr_format":3,"node_type":"group","attributes":{"text":"\xff"}}',
        b"[" * 2500 + b"0" + b"]" * 2500,
        b'{"zarr_format":3.0,"node_type":"group"}',
    ],
)
def test_refuses_malformed_json_and_formats(tmp_path, data):
    root = make_msv4(tmp_path / "store")
    (root / "zarr.json").write_bytes(data)
    assert inspect_msv4(root).status is MSv4Status.INVALID


@pytest.mark.parametrize("must_understand", [False, True, 0, None])
def test_extensions_require_explicit_boolean_opt_out(tmp_path, must_understand):
    root = make_msv4(tmp_path / "store")
    node = root / "part" / "VISIBILITY"
    document = read_metadata(node)
    document["extension"] = {"must_understand": must_understand, "value": "opaque"}
    document["codecs"] = [{"name": "other-codec", "configuration": {}}, "vendor-codec"]
    write_metadata(node, document)
    assert inspect_msv4(root).status is (MSv4Status.VALID if must_understand is False else MSv4Status.UNSUPPORTED)


@pytest.mark.parametrize(
    ("key", "value", "status"),
    [
        ("data_type", {"name": "complex64"}, MSv4Status.VALID),
        ("data_type", "complex", MSv4Status.INVALID),
        ("data_type", "float64", MSv4Status.INVALID),
        ("shape", [True, 3, 4, 2], MSv4Status.INVALID),
        ("shape", [3, 3, 4, 2], MSv4Status.INVALID),
        ("dimension_names", ["baseline_id", "time", "frequency", "polarization"], MSv4Status.INVALID),
        ("chunk_grid", {"name": "regular", "configuration": {"chunk_shape": [1, 1, 1, 0]}}, MSv4Status.INVALID),
        ("chunk_grid", {"name": "other"}, MSv4Status.UNSUPPORTED),
        ("codecs", [{"name": "bad", "configuration": []}], MSv4Status.INVALID),
        ("storage_transformers", [{"name": "other"}], MSv4Status.UNSUPPORTED),
        ("storage_transformers", False, MSv4Status.INVALID),
    ],
)
def test_array_schema_and_dimension_contract(tmp_path, key, value, status):
    root = make_msv4(tmp_path / "store")
    node = root / "part" / "VISIBILITY"
    document = read_metadata(node)
    document[key] = value
    write_metadata(node, document)
    assert inspect_msv4(root).status is status


@pytest.mark.parametrize("subgroup", [False, True])
def test_extra_arrays_share_named_dimensions_with_siblings(tmp_path, subgroup):
    root = make_msv4(tmp_path / "store", extra=True)
    parent = root / "part"
    if subgroup:
        parent = parent / "additional"
        array(parent / "first", "int16", ["time"], [3])
        assert inspect_msv4(root).valid  # child group dimensions are independent
    array(parent / "other_time", "int16", ["time"], [4])
    report = inspect_msv4(root)
    assert report.status is MSv4Status.INVALID
    assert "inconsistent size for dimension 'time'" in report.message


def test_array_requires_metadata_key(tmp_path):
    root = make_msv4(tmp_path / "store")
    node = root / "part" / "UVW"
    document = read_metadata(node)
    del document["fill_value"]
    write_metadata(node, document)
    report = inspect_msv4(root)
    assert report.status is MSv4Status.INVALID
    assert "fill_value" in report.message


@pytest.mark.parametrize(("version", "status"), [("4", MSv4Status.INVALID), ("4.00.1", MSv4Status.INVALID), ("5.0.0", MSv4Status.UNSUPPORTED)])
def test_schema_version_syntax_and_family(tmp_path, version, status):
    root = make_msv4(tmp_path / "store")
    node = root / "part"
    document = read_metadata(node)
    document["attributes"]["schema_version"] = version
    write_metadata(node, document)
    assert inspect_msv4(root).status is status


@pytest.mark.parametrize("reference", ["../part/source_xds", "./source_xds", "part//source_xds", "part/source_xds/", "other/source_xds", "missing", "antenna_xds"])
def test_field_source_reference_is_a_direct_unambiguous_local_group(tmp_path, reference):
    root = make_msv4(tmp_path / "store", partitions=("part", "other"), extra=True)
    node = root / "part"
    document = read_metadata(node)
    document["attributes"]["data_groups"]["corrected"]["field_and_source"] = reference
    write_metadata(node, document)
    report = inspect_msv4(root)
    assert report.status is MSv4Status.INVALID
    assert "corrected" in report.message and "field_and_source" in report.message


def test_ambiguous_field_source_reference(tmp_path):
    root = make_msv4(tmp_path / "store", partitions=("other", "part"))
    group(root / "part" / "part")
    group(root / "part" / "part" / "source_xds", type="field_and_source")
    report = inspect_msv4(root)
    assert report.status is MSv4Status.INVALID
    assert "ambiguous" in report.message


@pytest.mark.parametrize("data_group", ["base", "corrected"])
@pytest.mark.parametrize("target", ["missing", "other/VISIBILITY"])
def test_array_reference_resolves_inside_its_declaring_partition(tmp_path, data_group, target):
    root = make_msv4(tmp_path / "store", partitions=("part", "other"), extra=True)
    part = root / "part"
    metadata = read_metadata(part)
    metadata["attributes"]["data_groups"][data_group]["correlated_data"] = target
    write_metadata(part, metadata)
    result = inspect_msv4(root)
    assert result.status is MSv4Status.INVALID
    assert data_group in result.message and "correlated_data" in result.message


@pytest.mark.parametrize(("node", "dtype"), [("FLAG", "int8"), ("WEIGHT", "complex64"), ("frequency", "uint32")])
def test_required_arrays_and_coordinates_have_their_declared_dtype_family(tmp_path, node, dtype):
    root = make_msv4(tmp_path / "store")
    target = root / "part" / node
    metadata = read_metadata(target)
    metadata["data_type"] = dtype
    write_metadata(target, metadata)
    result = inspect_msv4(root)
    assert result.status is MSv4Status.INVALID
    assert node in result.message and "dtype" in result.message


def test_consolidation_accepts_zarr_empty_optional_defaults(tmp_path):
    root = make_msv4(tmp_path / "store", extra=True)
    array_node = root / "part" / "FLAG"
    group_node = root / "part" / "additional"
    for node in (array_node, group_node):
        metadata = read_metadata(node)
        del metadata["attributes"]
        write_metadata(node, metadata)
    consolidate(root)
    metadata = read_metadata(root)
    index = metadata["consolidated_metadata"]["metadata"]
    index["part/FLAG"].update(attributes={}, storage_transformers=[])
    index["part/additional"]["attributes"] = {}
    write_metadata(root, metadata)
    assert inspect_msv4(root).valid

    index["part/FLAG"]["attributes"]["stale"] = True
    write_metadata(root, metadata)
    assert inspect_msv4(root).status is MSv4Status.INVALID


def test_stale_nested_index_checked_despite_valid_ancestor(tmp_path):
    root = make_msv4(tmp_path / "store")
    part = root / "part"
    consolidate(part)
    metadata = read_metadata(part)
    metadata["consolidated_metadata"]["metadata"]["FLAG"]["attributes"]["stale"] = True
    write_metadata(part, metadata)
    consolidate(root)
    assert inspect_msv4(root).status is MSv4Status.INVALID
    assert "FLAG" in inspect_msv4(root).message


@pytest.mark.parametrize("change", ["missing", "boolean", "signed-zero", "bad-wrapper", "alias"])
def test_stale_or_malformed_index_rejected(tmp_path, change):
    root = make_msv4(tmp_path / "store")
    flag = root / "part" / "FLAG"
    document = read_metadata(flag)
    document["attributes"]["number"] = 0.0 if change == "signed-zero" else 1
    write_metadata(flag, document)
    consolidate(root)
    root_document = read_metadata(root)
    index = root_document["consolidated_metadata"]["metadata"]
    if change == "missing":
        del index["part/FLAG"]
    elif change == "boolean":
        index["part/FLAG"]["attributes"]["number"] = True
    elif change == "signed-zero":
        index["part/FLAG"]["attributes"]["number"] = -0.0
    elif change == "bad-wrapper":
        index["part"]["consolidated_metadata"]["must_understand"] = 0
    else:
        index["part//FLAG"] = index.pop("part/FLAG")
    write_metadata(root, root_document)
    assert inspect_msv4(root).status is MSv4Status.INVALID
