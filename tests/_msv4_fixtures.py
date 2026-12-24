"""Small Zarr v3 metadata-only visibility trees, with no optional imports."""

import json


def write_metadata(path, value):
    path.mkdir(parents=True, exist_ok=True)
    (path / "zarr.json").write_text(json.dumps(value), encoding="utf-8")


def read_metadata(path):
    return json.loads((path / "zarr.json").read_text(encoding="utf-8"))


def group(path, **attributes):
    write_metadata(path, {"zarr_format": 3, "node_type": "group", "attributes": attributes})


def array(path, dtype, dims, size):
    write_metadata(
        path,
        {
            "zarr_format": 3,
            "node_type": "array",
            "attributes": {},
            "data_type": dtype,
            "shape": size,
            "dimension_names": dims,
            "fill_value": 0,
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1] * len(dims)}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        },
    )


def consolidate(path):
    index = {}
    for file in path.rglob("zarr.json"):
        if file.parent == path:
            continue
        document = read_metadata(file.parent)
        if document["node_type"] == "group":
            document["consolidated_metadata"] = {"kind": "inline", "must_understand": False, "metadata": {}}
        index[file.parent.relative_to(path).as_posix()] = document
    document = read_metadata(path)
    document["consolidated_metadata"] = {"kind": "inline", "must_understand": False, "metadata": index}
    write_metadata(path, document)


def make_msv4(root, *, partitions=("part",), consolidated=False, extra=False):
    group(root)
    dims = ["time", "baseline_id", "frequency", "polarization"]
    shape = [2, 3, 4, 2]
    for number, name in enumerate(partitions):
        path = root / name
        target = "source_xds" if number % 2 == 0 else f"{name}/source_xds"
        base = {"correlated_data": "VISIBILITY", "flag": "FLAG", "weight": "WEIGHT", "uvw": "UVW", "field_and_source": target}
        groups = {"base": base}
        if extra:
            groups["corrected"] = {**base, "correlated_data": "CORRECTED_VISIBILITY"}
        group(path, type="visibility", schema_version="4.0.2", creator={}, observation_info={}, processor_info={}, data_groups=groups)
        group(path / "antenna_xds", type="antenna")
        group(path / "source_xds", type="field_and_source")
        array(path / "VISIBILITY", "complex64", dims, shape)
        array(path / "FLAG", "bool", dims, shape)
        array(path / "WEIGHT", "float32", dims, shape)
        array(path / "UVW", "float64", ["time", "baseline_id", "uvw_label"], [2, 3, 3])
        if extra:
            array(path / "CORRECTED_VISIBILITY", "complex128", dims, shape)
            group(path / "additional")
            array(path / "additional" / "extra", "int16", [None], [0])
        string = {"name": "fixed_length_utf32", "configuration": {"length_bytes": 8}}
        for coord, dtype, dim, width in (
            ("time", "float64", "time", 2),
            ("frequency", "float64", "frequency", 4),
            ("baseline_id", "uint32", "baseline_id", 3),
            ("polarization", string, "polarization", 2),
            ("uvw_label", string, "uvw_label", 3),
            ("field_name", string, "time", 2),
            ("scan_name", string, "time", 2),
            ("baseline_antenna1_name", string, "baseline_id", 3),
            ("baseline_antenna2_name", string, "baseline_id", 3),
        ):
            array(path / coord, dtype, [dim], [width])
    if consolidated:
        consolidate(root)
    return root
