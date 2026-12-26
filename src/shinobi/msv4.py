"""Bounded structural inspection of local MSv4 Zarr v3 visibility metadata."""

from __future__ import annotations

from dataclasses import dataclass
import errno
from enum import Enum
import json
import math
import os
from pathlib import Path
import re
import stat
from typing import Any

from pydantic import BaseModel, ConfigDict

from shinobi.datasets import DatasetType, MSV4_STRUCTURAL_V1


class MSv4Status(str, Enum):
    """Outcomes from :func:`inspect_msv4`."""

    MISSING_PATH = "missing-path"
    NOT_A_DIRECTORY = "not-a-directory"
    INVALID = "invalid"
    UNSUPPORTED = "unsupported"
    LIMIT_EXCEEDED = "limit-exceeded"
    VALID = "valid"


@dataclass(frozen=True)
class MSv4InspectionLimits:
    """Maximum node depth, node count and bytes read from metadata.

    Depth counts edges from the root, and the node count includes the root.
    The document and total byte budgets include inline consolidated metadata.
    """

    max_depth: int = 32
    max_nodes: int = 8192
    max_document_bytes: int = 16 * 1024 * 1024
    max_total_bytes: int = 64 * 1024 * 1024

    def __post_init__(self) -> None:
        for name in ("max_depth", "max_nodes", "max_document_bytes", "max_total_bytes"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")


class MSv4Descriptor(BaseModel):
    """Serializable result of one metadata inspection.

    A valid result includes sorted root-relative member and partition paths.
    The unnamed root is omitted from ``nodes``, as in a Zarr member walk.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    path: Path
    expected: DatasetType = MSV4_STRUCTURAL_V1
    status: MSv4Status
    message: str
    nodes: tuple[str, ...] = ()
    partitions: tuple[str, ...] = ()

    @property
    def valid(self) -> bool:
        """Whether the path satisfies the MSv4 visibility structural profile."""
        return self.status is MSv4Status.VALID


class _Invalid(ValueError):
    pass


class _Unsupported(ValueError):
    pass


class _LimitExceeded(ValueError):
    pass


_METADATA = "zarr.json"
_LEGACY_METADATA = {".zgroup", ".zarray", ".zattrs", ".zmetadata"}
_CONSOLIDATED = "consolidated_metadata"
_GROUP_FIELDS = {"zarr_format", "node_type", "attributes", _CONSOLIDATED}
_ARRAY_REQUIRED = {"shape", "data_type", "chunk_grid", "chunk_key_encoding", "fill_value", "codecs", "dimension_names"}
_ARRAY_FIELDS = (_GROUP_FIELDS - {_CONSOLIDATED}) | _ARRAY_REQUIRED | {"storage_transformers"}
_VERSION = re.compile(r"(0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)")
_VISIBILITY_DIMS = ("time", "baseline_id", "frequency", "polarization")
_UVW_DIMS = ("time", "baseline_id", "uvw_label")
_ARRAY_ROLES = {
    "correlated_data": (_VISIBILITY_DIMS, {"complex"}),
    "flag": (_VISIBILITY_DIMS, {"bool", "uint"}),
    "weight": (_VISIBILITY_DIMS, {"float"}),
    "uvw": (_UVW_DIMS, {"float"}),
}
_COORDINATES = {
    "time": ("time", {"float"}),
    "baseline_id": ("baseline_id", {"int", "uint"}),
    "frequency": ("frequency", {"float"}),
    "polarization": ("polarization", {"string"}),
    "uvw_label": ("uvw_label", {"string"}),
    "field_name": ("time", {"string"}),
    "scan_name": ("time", {"string"}),
    "baseline_antenna1_name": ("baseline_id", {"string"}),
    "baseline_antenna2_name": ("baseline_id", {"string"}),
}
_STRING_TYPES = {"string", "fixed_length_utf32", "fixed_length_utf8", "variable_length_utf8"}
_NUMERIC_TYPES = {
    "complex": {"complex64", "complex128"},
    "float": {"float16", "float32", "float64"},
    "int": {"int8", "int16", "int32", "int64"},
    "uint": {"uint8", "uint16", "uint32", "uint64"},
}
_DESCRIPTOR_OPENS = (
    all(hasattr(os, flag) for flag in ("O_NOFOLLOW", "O_DIRECTORY", "O_NONBLOCK"))
    and os.open in os.supports_dir_fd
    and os.stat in os.supports_dir_fd
    and os.scandir in os.supports_fd
)


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _nonfinite(value: str) -> None:
    raise ValueError(f"nonfinite JSON number {value!r}")


def _parse_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        _nonfinite(value)
    return number


def _valid_segment(name: str) -> bool:
    return (
        bool(name.strip("."))
        and not name.startswith("__")
        and name != _METADATA
        and name not in _LEGACY_METADATA
        and all(ch not in ("/", "\\", "\0") and not "\ud800" <= ch <= "\udfff" for ch in name)
    )


def _extension(value: Any, label: str, *, optional: bool = False) -> str:
    if isinstance(value, str) and value.strip():
        return value
    if (
        not isinstance(value, dict)
        or not isinstance(value.get("name"), str)
        or not value["name"].strip()
        or not isinstance(value.get("configuration", {}), dict)
        or type(value.get("must_understand", True)) is not bool
        or (not optional and value.get("must_understand") is False)
    ):
        raise _Invalid(f"{label}: expected a named Zarr extension")
    return value["name"]


def _inline_index(value: Any, label: str) -> dict[str, Any]:
    if (
        not isinstance(value, dict)
        or value.keys() != {"kind", "must_understand", "metadata"}
        or value["kind"] != "inline"
        or value["must_understand"] is not False
        or not isinstance(value["metadata"], dict)
    ):
        raise _Invalid(f"{label}: malformed inline consolidated_metadata wrapper")
    return value["metadata"]


def _array_metadata(doc: dict[str, Any], label: str) -> None:
    missing = _ARRAY_REQUIRED - doc.keys()
    if missing:
        raise _Invalid(f"{label}: array metadata is missing {', '.join(sorted(missing))}")
    shape = doc["shape"]
    dims = doc["dimension_names"]
    if not isinstance(shape, list) or any(type(size) is not int or size < 0 for size in shape):
        raise _Invalid(f"{label}: expected a nonnegative integer array shape")
    if not isinstance(dims, list) or len(dims) != len(shape) or any(dim is not None and not isinstance(dim, str) for dim in dims):
        raise _Invalid(f"{label}: dimension_names must match the array rank")
    _extension(doc["data_type"], f"{label} data_type")
    grid = doc["chunk_grid"]
    if _extension(grid, f"{label} chunk_grid") != "regular":
        raise _Unsupported(f"{label}: only regular Zarr chunk grids are supported")
    chunks = grid.get("configuration", {}).get("chunk_shape") if isinstance(grid, dict) else None
    if not isinstance(chunks, list) or len(chunks) != len(shape) or any(type(size) is not int or size <= 0 for size in chunks):
        raise _Invalid(f"{label}: regular chunk_shape must have one positive integer per dimension")
    _extension(doc["chunk_key_encoding"], f"{label} chunk_key_encoding")
    codecs = doc["codecs"]
    if not isinstance(codecs, list) or not codecs:
        raise _Invalid(f"{label}: codecs must be a nonempty list")
    for codec in codecs:
        _extension(codec, f"{label} codec", optional=True)
    transformers = doc.get("storage_transformers", [])
    if not isinstance(transformers, list):
        raise _Invalid(f"{label}: storage_transformers must be a list")
    if transformers:
        raise _Unsupported(f"{label}: Zarr storage transformers are unsupported")


def _node_metadata(doc: Any, label: str) -> None:
    if not isinstance(doc, dict):
        raise _Invalid(f"{label}: Zarr metadata must be a JSON object")
    version = doc.get("zarr_format")
    if type(version) is not int:
        raise _Invalid(f"{label}: zarr_format must be an integer")
    if version != 3:
        raise _Unsupported(f"{label}: Zarr format {version} is unsupported; expected 3")
    kind = doc.get("node_type")
    if kind not in ("group", "array"):
        raise _Invalid(f"{label}: node_type must be group or array")
    if not isinstance(doc.get("attributes", {}), dict):
        raise _Invalid(f"{label}: attributes must be an object")
    if kind == "group":
        if _CONSOLIDATED in doc:
            _inline_index(doc[_CONSOLIDATED], label)
        known = _GROUP_FIELDS
    else:
        if _CONSOLIDATED in doc:
            raise _Invalid(f"{label}: only groups can have consolidated_metadata")
        _array_metadata(doc, label)
        known = _ARRAY_FIELDS
    for name in doc.keys() - known:
        extension = doc[name]
        if not isinstance(extension, dict) or extension.get("must_understand") is not False:
            raise _Unsupported(f"{label}: unsupported Zarr metadata field {name!r} without must_understand=false")


def _partition_header(doc: dict[str, Any], label: str) -> None:
    attributes = doc.get("attributes", {})
    partition_type = attributes.get("type")
    if isinstance(partition_type, str) and partition_type.lower() in ("spectrum", "wvr"):
        raise _Unsupported(f"{label}: {partition_type} partitions are unsupported")
    if doc["node_type"] != "group" or partition_type != "visibility":
        raise _Invalid(f"{label}: every processing-set member must be a visibility partition group")
    version = attributes.get("schema_version")
    match = _VERSION.fullmatch(version) if isinstance(version, str) else None
    if match is None:
        raise _Invalid(f"{label}: schema_version must be a dotted major.minor.patch version")
    if match[1] != "4":
        raise _Unsupported(f"{label}: MSv4 schema_version {version!r} is unsupported")
    for name in ("creator", "observation_info", "processor_info", "data_groups"):
        if not isinstance(attributes.get(name), dict):
            raise _Invalid(f"{label}: missing or invalid {name} metadata object")
    if "base" not in attributes["data_groups"]:
        raise _Invalid(f"{label}: data_groups must contain a base group")


def _dtype_family(dtype: str) -> str:
    if dtype in _STRING_TYPES:
        return "string"
    if dtype == "bool":
        return "bool"
    return next((family for family, names in _NUMERIC_TYPES.items() if dtype in names), "")


def _equal_json(one: Any, two: Any) -> bool:
    if type(one) is not type(two):
        return False
    if isinstance(one, dict):
        return one.keys() == two.keys() and all(_equal_json(value, two[key]) for key, value in one.items())
    if isinstance(one, list):
        return len(one) == len(two) and all(_equal_json(a, b) for a, b in zip(one, two, strict=True))
    if isinstance(one, float) and one == two == 0.0:
        return math.copysign(1.0, one) == math.copysign(1.0, two)
    return one == two


def _normalize_index_node(doc: dict[str, Any], *, omit_index: bool) -> dict[str, Any]:
    node = doc.copy()
    if node.get("attributes") == {}:
        del node["attributes"]
    if node.get("node_type") == "array" and node.get("storage_transformers") == []:
        del node["storage_transformers"]
    if omit_index:
        node.pop(_CONSOLIDATED, None)
    return node


def _matches_index_entry(indexed: Any, physical: dict[str, Any], label: str) -> bool:
    if not isinstance(indexed, dict):
        return False
    # Zarr can synthesize empty optional fields and replace a child's index
    # with an empty wrapper. Each physical index is verified separately.
    omit_index = physical["node_type"] == indexed.get("node_type") == "group" and _CONSOLIDATED in indexed and not _inline_index(indexed[_CONSOLIDATED], label)
    return _equal_json(_normalize_index_node(indexed, omit_index=omit_index), _normalize_index_node(physical, omit_index=omit_index))


class _Inspection:
    def __init__(self, limits: MSv4InspectionLimits) -> None:
        self.limits = limits
        self.bytes_read = 0
        self.documents: dict[str, dict[str, Any]] = {}
        self.descendant_counts: dict[str, int] = {}
        self.partitions: list[str] = []

    def read(self, fd: int, label: str) -> dict[str, Any]:
        budget = min(self.limits.max_document_bytes, self.limits.max_total_bytes - self.bytes_read)
        try:
            metadata_fd = os.open(_METADATA, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
        except FileNotFoundError:
            for legacy in _LEGACY_METADATA:
                try:
                    os.stat(legacy, dir_fd=fd, follow_symlinks=False)
                except FileNotFoundError:
                    continue
                raise _Unsupported(f"{label}: Zarr v2 metadata is unsupported") from None
            raise _Invalid(f"{label}: missing {_METADATA}") from None
        except OSError as exc:
            raise _Invalid(f"{label}: cannot open {_METADATA}: {exc.strerror}") from exc
        try:
            info = os.fstat(metadata_fd)
            if not stat.S_ISREG(info.st_mode):
                raise _Invalid(f"{label}: {_METADATA} must be a regular file")
            if info.st_size > budget:
                raise _LimitExceeded(f"{label}: metadata document or total byte limit exceeded")
            raw = bytearray()
            while block := os.read(metadata_fd, min(budget + 1 - len(raw), 64 * 1024)):
                raw.extend(block)
        finally:
            os.close(metadata_fd)
        if len(raw) > budget:
            raise _LimitExceeded(f"{label}: metadata document or total byte limit exceeded")
        self.bytes_read += len(raw)
        try:
            doc = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object, parse_constant=_nonfinite, parse_float=_parse_float)
        except (ValueError, RecursionError) as exc:
            raise _Invalid(f"{label}: invalid JSON in {_METADATA}: {exc}") from exc
        _node_metadata(doc, label)
        return doc

    def walk(self, fd: int, path: str = "", depth: int = 0) -> None:
        label = path or "."
        if depth > self.limits.max_depth:
            raise _LimitExceeded(f"{label}: node depth limit exceeded")
        if len(self.documents) >= self.limits.max_nodes:
            raise _LimitExceeded(f"{label}: node count limit exceeded")
        doc = self.read(fd, label)
        self.documents[path] = doc
        if depth == 0 and doc["node_type"] != "group":
            raise _Invalid("the processing-set root must be a Zarr group")
        if depth == 1:
            _partition_header(doc, label)
            self.partitions.append(path)
        if doc["node_type"] == "array":
            return  # The array's members are opaque chunk storage.
        node_count = len(self.documents)
        sizes: dict[str, int] = {}
        with os.scandir(fd) as entries:
            for entry in entries:
                name = entry.name
                if name == _METADATA:
                    continue
                if name in _LEGACY_METADATA:
                    raise _Unsupported(f"{label}: Zarr v2 metadata {name!r} is unsupported")
                child = f"{path}/{name}" if path else name
                if not _valid_segment(name) or not entry.is_dir(follow_symlinks=False):
                    raise _Invalid(f"{child!r}: expected a real Zarr member directory")
                try:
                    child_fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                except OSError as exc:
                    raise _Invalid(f"{child!r}: cannot open Zarr member directory: {exc.strerror}") from exc
                try:
                    self.walk(child_fd, child, depth + 1)
                finally:
                    os.close(child_fd)
                child_doc = self.documents[child]
                if child_doc["node_type"] == "array":
                    for dim, size in zip(child_doc["dimension_names"], child_doc["shape"], strict=True):
                        if dim is not None and sizes.setdefault(dim, size) != size:
                            raise _Invalid(f"{child}: inconsistent size for dimension {dim!r} in group {label!r}")
        self.descendant_counts[path] = len(self.documents) - node_count

    def verify_indexes(self) -> None:
        for path, doc in self.documents.items():
            if _CONSOLIDATED not in doc:
                continue
            label = path or "."
            index = _inline_index(doc[_CONSOLIDATED], label)
            if len(index) != self.descendant_counts[path]:
                raise _Invalid(f"{label}: consolidated metadata does not cover all physical descendants")
            for relative, indexed in index.items():
                if not all(_valid_segment(segment) for segment in relative.split("/")):
                    raise _Invalid(f"{label}: invalid consolidated member path {relative!r}")
                member = f"{path}/{relative}" if path else relative
                if member not in self.documents or not _matches_index_entry(indexed, self.documents[member], member):
                    raise _Invalid(f"{label}: stale consolidated metadata for {relative!r}")

    def _field_source(self, partition: str, value: Any, label: str) -> None:
        parts = value.split("/") if isinstance(value, str) else []
        if len(parts) not in (1, 2) or not all(_valid_segment(part) for part in parts) or (len(parts) == 2 and parts[0] != partition):
            raise _Invalid(f"{label}: invalid in-partition field_and_source reference {value!r}")

        def has_role(path: str) -> bool:
            node = self.documents.get(path, {})
            return node.get("node_type") == "group" and node.get("attributes", {}).get("type") == "field_and_source"

        if not has_role(f"{partition}/{parts[-1]}"):
            raise _Invalid(f"{label}: field_and_source reference {value!r} does not name a local field_and_source group")
        if len(parts) == 2 and has_role(f"{partition}/{value}"):
            raise _Invalid(f"{label}: ambiguous field_and_source reference {value!r}")

    def _array_dimensions(self, partition: str, name: Any, dims: tuple[str, ...], families: set[str], label: str) -> None:
        if not isinstance(name, str) or not _valid_segment(name):
            raise _Invalid(f"{label}: invalid local array reference {name!r}")
        member = f"{partition}/{name}"
        doc = self.documents.get(member, {})
        if doc.get("node_type") != "array":
            raise _Invalid(f"{label}: {name!r} does not name a direct local array")
        dtype = _extension(doc["data_type"], member)
        if _dtype_family(dtype) not in families:
            raise _Invalid(f"{member}: dtype {dtype!r} is invalid for {label}; expected {', '.join(sorted(families))}")
        if tuple(doc["dimension_names"]) != dims:
            raise _Invalid(f"{member}: expected dimensions {dims!r} for {label}")
        if "uvw_label" in dims and doc["shape"][dims.index("uvw_label")] != 3:
            raise _Invalid(f"{member}: uvw_label dimension must have length 3")

    def verify_partitions(self) -> None:
        if not self.partitions:
            raise _Invalid("the processing-set root must contain at least one visibility partition")
        for name in self.partitions:
            if self.documents.get(f"{name}/antenna_xds", {}).get("node_type") != "group":
                raise _Invalid(f"{name}: missing antenna_xds group")
            groups = self.documents[name]["attributes"]["data_groups"]
            for group, refs in groups.items():
                label = f"{name} data group {group!r}"
                if not group or not isinstance(refs, dict):
                    raise _Invalid(f"{label}: expected a named data group metadata object")
                for role, (dims, families) in _ARRAY_ROLES.items():
                    self._array_dimensions(name, refs.get(role), dims, families, f"{label} {role}")
                self._field_source(name, refs.get("field_and_source"), label)
                for coord, (dim, families) in _COORDINATES.items():
                    self._array_dimensions(name, coord, (dim,), families, label)


def inspect_msv4(path: str | Path, *, limits: MSv4InspectionLimits | None = None) -> MSv4Descriptor:
    """Inspect local MSv4 visibility structure using only Zarr node metadata.

    Traversal uses descriptor-relative, no-follow directory and file opens.
    Only groups are enumerated. Array members, chunk data and codecs are
    outside the inspection boundary. The result describes the metadata read
    during the call and is not a snapshot or content identity.
    """
    candidate = Path(path)
    if not _DESCRIPTOR_OPENS:
        return MSv4Descriptor(path=candidate, status=MSv4Status.UNSUPPORTED, message="MSv4 inspection requires descriptor-relative, no-follow filesystem access")
    inspection = _Inspection(limits or MSv4InspectionLimits())
    try:
        fd = os.open(candidate, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except FileNotFoundError:
        return MSv4Descriptor(path=candidate, status=MSv4Status.MISSING_PATH, message="MSv4 path does not exist")
    except OSError as exc:
        if exc.errno == errno.ENOTDIR and not candidate.is_symlink():
            return MSv4Descriptor(path=candidate, status=MSv4Status.NOT_A_DIRECTORY, message="MSv4 path must be a directory")
        return MSv4Descriptor(path=candidate, status=MSv4Status.INVALID, message=f"cannot open MSv4 root directory: {exc.strerror}")
    except ValueError as exc:
        return MSv4Descriptor(path=candidate, status=MSv4Status.INVALID, message=f"invalid MSv4 path: {exc}")
    try:
        inspection.walk(fd)
        inspection.verify_indexes()
        inspection.verify_partitions()
    except (_Invalid, OSError, RecursionError) as exc:
        return MSv4Descriptor(path=candidate, status=MSv4Status.INVALID, message=str(exc))
    except _Unsupported as exc:
        return MSv4Descriptor(path=candidate, status=MSv4Status.UNSUPPORTED, message=str(exc))
    except _LimitExceeded as exc:
        return MSv4Descriptor(path=candidate, status=MSv4Status.LIMIT_EXCEEDED, message=str(exc))
    finally:
        os.close(fd)
    return MSv4Descriptor(
        path=candidate,
        status=MSv4Status.VALID,
        message=f"dataset satisfies {MSV4_STRUCTURAL_V1.profile}",
        nodes=tuple(sorted(inspection.documents.keys() - {""})),
        partitions=tuple(sorted(inspection.partitions)),
    )


__all__ = ["MSv4Descriptor", "MSv4InspectionLimits", "MSv4Status", "inspect_msv4"]
