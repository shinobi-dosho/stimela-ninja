"""Declarative dataset types and bounded CASA-table structural inspection.

``CasaTab``, ``MSv2`` and ``MSv4`` are path-compatible annotations:
Pydantic validates and serializes their values exactly as ``pathlib.Path``.
The attached :class:`DatasetType` is a declaration only.  It deliberately
performs no filesystem or casacore work while a parameter model is built or
serialized.

Inspection is an explicit operation.  :func:`inspect_dataset` reads table
metadata only (names, row count and the MS version keyword); it never reads a
column cell or scans visibility data.  The metadata retained by Shinobi is
bounded, although casacore may materialize complete name lists before those
bounds can be checked.  ``python-casacore`` is imported lazily, so declaring
these types does not add it as a runtime dependency.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Annotated, Any, get_origin

from pydantic import BaseModel, ConfigDict, Field, GetCoreSchemaHandler, WithJsonSchema
from pydantic_core import CoreSchema

from shinobi._annotations import cached_model_discovery, walk_annotation, walk_core_schema, walk_model_annotations
from shinobi.exceptions import DatasetLifecycleUnavailableError

CASA_TABLE_PROFILE = "casa-table/v1"
MSV2_STRUCTURAL_PROFILE = "msv2-structural/v1"
MSV4_STRUCTURAL_PROFILE = "shinobi-msv4-zarr3-visibility/v1"
FITS_IMAGE_PROFILE = "fits-image/v1"
FITS_TABLE_PROFILE = "fits-table/v1"


class DatasetKind(str, Enum):
    """Dataset families understood by the structural inspector."""

    FITS_IMAGE = "fits-image"
    FITS_TABLE = "fits-table"
    CASA_TABLE = "casa-table"
    MEASUREMENT_SET_V2 = "measurement-set-v2"
    MEASUREMENT_SET_V4 = "measurement-set-v4"


class _DatasetSchemaHook:
    """Expose the schema hook on annotation instances, not on the value type."""

    def __get__(self, declaration: DatasetType | None, owner: type[DatasetType] | None = None):
        return None if declaration is None else declaration._annotate_schema


_MSV4_SCHEMA_METADATA = "shinobi_msv4_dataset"


@dataclass(frozen=True)
class DatasetType:
    """Serializable declaration attached to a path annotation.

    ``profile`` versions the exact structural contract.  New requirements
    must get a new profile rather than silently changing the meaning of an
    existing annotation.
    """

    kind: DatasetKind
    profile: str

    __get_pydantic_core_schema__ = _DatasetSchemaHook()

    def _annotate_schema(self, source: Any, handler: GetCoreSchemaHandler) -> CoreSchema:
        schema = handler(source)
        if self.kind is DatasetKind.MEASUREMENT_SET_V4:
            return {**schema, "metadata": {**(schema.get("metadata") or {}), _MSV4_SCHEMA_METADATA: self}}
        return schema

    def __post_init__(self) -> None:
        if not isinstance(self.kind, DatasetKind):
            object.__setattr__(self, "kind", DatasetKind(self.kind))
        if not isinstance(self.profile, str) or not self.profile:
            raise ValueError("dataset profile must be a non-empty string")


CASA_TABLE_V1 = DatasetType(kind=DatasetKind.CASA_TABLE, profile=CASA_TABLE_PROFILE)
MSV2_STRUCTURAL_V1 = DatasetType(kind=DatasetKind.MEASUREMENT_SET_V2, profile=MSV2_STRUCTURAL_PROFILE)
MSV4_STRUCTURAL_V1 = DatasetType(kind=DatasetKind.MEASUREMENT_SET_V4, profile=MSV4_STRUCTURAL_PROFILE)


FITS_IMAGE_V1 = DatasetType(kind=DatasetKind.FITS_IMAGE, profile=FITS_IMAGE_PROFILE)
FITS_TABLE_V1 = DatasetType(kind=DatasetKind.FITS_TABLE, profile=FITS_TABLE_PROFILE)


def _json_schema(declaration: DatasetType) -> WithJsonSchema:
    return WithJsonSchema(
        {
            "type": "string",
            "format": "path",
            "x-shinobi-dataset": {"kind": declaration.kind.value, "profile": declaration.profile},
        }
    )


FITSImage = Annotated[Path, FITS_IMAGE_V1, _json_schema(FITS_IMAGE_V1)]
FITSTable = Annotated[Path, FITS_TABLE_V1, _json_schema(FITS_TABLE_V1)]

CasaTab = Annotated[Path, CASA_TABLE_V1, _json_schema(CASA_TABLE_V1)]
"""A path declared to contain a readable CASA table (profile v1)."""

MSv2 = Annotated[Path, MSV2_STRUCTURAL_V1, _json_schema(MSV2_STRUCTURAL_V1)]
"""A path declared to satisfy the bounded MSv2 structural profile v1."""

MSv4 = Annotated[Path, MSV4_STRUCTURAL_V1, _json_schema(MSV4_STRUCTURAL_V1)]
"""A path declared to satisfy the MSv4 visibility structural profile v1."""

CasaTable = CasaTab
"""Object-identical compatibility alias for :data:`CasaTab`."""
MeasurementSetV2 = MSv2
"""Object-identical compatibility alias for :data:`MSv2`."""
MeasurementSetV4 = MSv4
"""Object-identical compatibility alias for :data:`MSv4`."""


class DatasetDeclarationError(ValueError):
    """A dataset declaration cannot be represented by the supported contract."""


def annotation_has_dataset(annotation: Any) -> bool:
    """Whether an annotation contains dataset metadata at any depth."""

    return any(isinstance(item, DatasetType) for node in walk_annotation(annotation) for item in node.metadata)


def _compiled_schema_has_msv4(model: type[BaseModel]) -> bool:
    if model is BaseModel:
        return False
    # Pydantic resolves annotations hidden by an alias or a non-model
    # container. Build deferred trusted schemas without validating values.
    if not model.__pydantic_complete__ and model.model_rebuild(raise_errors=False) is False:
        return False
    schema = getattr(model, "__pydantic_core_schema__", None)
    for _, node in walk_core_schema(schema, path=model.__name__, include_serialization=True):
        metadata = node.get("metadata")
        declaration = metadata.get(_MSV4_SCHEMA_METADATA) if isinstance(metadata, dict) else None
        if isinstance(declaration, DatasetType) and declaration.kind is DatasetKind.MEASUREMENT_SET_V4:
            return True
    return False


def refuse_msv4_model(model: type[BaseModel], *, label: str, direction: str, error: type[Exception] = DatasetLifecycleUnavailableError) -> None:
    """Keep MSv4 declarations out of executable model boundaries."""
    reason = "supports declaration and inspection only; execution is unsupported"
    for node in walk_model_annotations(model, declaration_shapes=True):
        if any(isinstance(item, DatasetType) and item.kind is DatasetKind.MEASUREMENT_SET_V4 for item in node.metadata):
            raise error(f"{label}: MSv4 {direction} field {node.path!r} {reason}")
    if _compiled_schema_has_msv4(model):
        raise error(f"{label}: MSv4 {direction} declaration in {model.__name__!r} {reason}")


def refuse_msv4_execution(scope: Any, *, error: type[Exception] = DatasetLifecycleUnavailableError) -> None:
    """Reject an MSv4 declaration anywhere in a prospective execution tree."""
    pending = [(scope, scope.name)]
    seen: set[int] = set()
    while pending:
        current, label = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        refuse_msv4_model(current.inputs_model, label=label, direction="input", error=error)
        refuse_msv4_model(current.outputs_model, label=label, direction="output", error=error)
        pending.extend((ref.step, f"{label}/{ref.name}") for ref in reversed(getattr(current, "steps", ())))


class DatasetStatus(str, Enum):
    """Outcome categories returned by :func:`inspect_dataset`."""

    MISSING_PATH = "missing-path"
    NOT_A_DIRECTORY = "not-a-directory"
    INSPECTOR_UNAVAILABLE = "inspector-unavailable"
    NOT_A_CASA_TABLE = "not-a-casa-table"
    NOT_A_MEASUREMENT_SET = "not-a-measurement-set"
    INCOMPLETE_MEASUREMENT_SET_V2 = "incomplete-measurement-set-v2"
    UNSUPPORTED = "unsupported"
    VALID = "valid"


@dataclass(frozen=True)
class InspectionLimits:
    """Bounds on metadata retained by one inspection.

    Casacore supplies column and keyword names as metadata.  The inspector
    refuses an object whose metadata exceeds these bounds instead of silently
    truncating it; column cells are never read at any limit.
    """

    max_columns: int = 4096
    max_keywords: int = 4096

    def __post_init__(self) -> None:
        if self.max_columns < 1 or self.max_keywords < 1:
            raise ValueError("inspection metadata limits must be positive")


class DatasetDescriptor(BaseModel):
    """Serializable observation produced by explicit structural inspection.

    The complete column and keyword name sets are retained (within
    :class:`InspectionLimits`), including optional and custom columns.  The
    descriptor is an observation, not a parameter annotation and not a cache
    identity.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    path: Path
    expected: DatasetType
    status: DatasetStatus
    message: str
    nrows: int | None = None
    columns: tuple[str, ...] = ()
    keywords: tuple[str, ...] = ()
    subtables: tuple[str, ...] = ()
    missing_columns: tuple[str, ...] = ()
    missing_primary_data_columns: tuple[str, ...] = ()
    missing_subtables: tuple[str, ...] = ()
    unreadable_subtables: tuple[str, ...] = ()
    missing_subtable_columns: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    unsupported_features: tuple[str, ...] = ()

    @property
    def valid(self) -> bool:
        """Whether the observed path satisfies the requested profile."""

        return self.status is DatasetStatus.VALID


# Required predefined columns and subtables from the MeasurementSet v2 main
# table.  DATA/FLOAT_DATA/LAG_DATA are alternatives governed by the collective
# requirement below rather than individually required columns;
# CORRECTED_DATA is derived. SOURCE and calibration/weather tables are optional.
_MSV2_REQUIRED_COLUMNS = frozenset(
    {
        "ANTENNA1",
        "ANTENNA2",
        "ARRAY_ID",
        "DATA_DESC_ID",
        "EXPOSURE",
        "FEED1",
        "FEED2",
        "FIELD_ID",
        "FLAG",
        "FLAG_CATEGORY",
        "FLAG_ROW",
        "INTERVAL",
        "OBSERVATION_ID",
        "PROCESSOR_ID",
        "SCAN_NUMBER",
        "SIGMA",
        "STATE_ID",
        "TIME",
        "TIME_CENTROID",
        "UVW",
        "WEIGHT",
    }
)
_MSV2_PRIMARY_DATA_COLUMNS = frozenset({"DATA", "FLOAT_DATA", "LAG_DATA"})
_MSV2_REQUIRED_SUBTABLES = frozenset(
    {
        "ANTENNA",
        "DATA_DESCRIPTION",
        "FEED",
        "FIELD",
        "FLAG_CMD",
        "HISTORY",
        "OBSERVATION",
        "POINTING",
        "POLARIZATION",
        "PROCESSOR",
        "SPECTRAL_WINDOW",
        "STATE",
    }
)

# The required columns of every mandatory subtable in the MSv2 layout.  Empty
# row sets are legal (and useful for generated fixtures), but an empty or
# partial schema is not.  Optional SOURCE and other standard/custom subtables
# remain legal because the profile only validates mandatory tables.
_MSV2_REQUIRED_SUBTABLE_COLUMNS = {
    "ANTENNA": frozenset({"NAME", "STATION", "TYPE", "MOUNT", "POSITION", "OFFSET", "DISH_DIAMETER", "FLAG_ROW"}),
    "DATA_DESCRIPTION": frozenset({"SPECTRAL_WINDOW_ID", "POLARIZATION_ID", "FLAG_ROW"}),
    "FEED": frozenset(
        {
            "ANTENNA_ID",
            "FEED_ID",
            "SPECTRAL_WINDOW_ID",
            "TIME",
            "INTERVAL",
            "NUM_RECEPTORS",
            "BEAM_ID",
            "BEAM_OFFSET",
            "POLARIZATION_TYPE",
            "POL_RESPONSE",
            "POSITION",
            "RECEPTOR_ANGLE",
        }
    ),
    "FIELD": frozenset({"NAME", "CODE", "TIME", "NUM_POLY", "DELAY_DIR", "PHASE_DIR", "REFERENCE_DIR", "SOURCE_ID", "FLAG_ROW"}),
    "FLAG_CMD": frozenset({"TIME", "INTERVAL", "TYPE", "REASON", "LEVEL", "SEVERITY", "APPLIED", "COMMAND"}),
    "HISTORY": frozenset({"TIME", "OBSERVATION_ID", "MESSAGE", "PRIORITY", "ORIGIN", "OBJECT_ID", "APPLICATION", "CLI_COMMAND", "APP_PARAMS"}),
    "OBSERVATION": frozenset({"TELESCOPE_NAME", "TIME_RANGE", "OBSERVER", "LOG", "SCHEDULE_TYPE", "SCHEDULE", "PROJECT", "RELEASE_DATE", "FLAG_ROW"}),
    "POINTING": frozenset({"ANTENNA_ID", "TIME", "INTERVAL", "NAME", "NUM_POLY", "TIME_ORIGIN", "DIRECTION", "TARGET", "TRACKING"}),
    "POLARIZATION": frozenset({"NUM_CORR", "CORR_TYPE", "CORR_PRODUCT", "FLAG_ROW"}),
    "PROCESSOR": frozenset({"TYPE", "SUB_TYPE", "TYPE_ID", "MODE_ID", "FLAG_ROW"}),
    "SPECTRAL_WINDOW": frozenset(
        {
            "NUM_CHAN",
            "NAME",
            "REF_FREQUENCY",
            "CHAN_FREQ",
            "CHAN_WIDTH",
            "MEAS_FREQ_REF",
            "EFFECTIVE_BW",
            "RESOLUTION",
            "TOTAL_BANDWIDTH",
            "NET_SIDEBAND",
            "IF_CONV_CHAIN",
            "FREQ_GROUP",
            "FREQ_GROUP_NAME",
            "FLAG_ROW",
        }
    ),
    "STATE": frozenset({"SIG", "REF", "CAL", "LOAD", "SUB_SCAN", "OBS_MODE", "FLAG_ROW"}),
}


@cached_model_discovery
def dataset_declarations(model: type[BaseModel], *, error: type[Exception] = TypeError) -> dict[str, DatasetType]:
    """Find every dataset declaration reachable from a Pydantic model.

    Returned keys are qualified field paths.  ``[]`` denotes a sequence item
    and ``.*`` a mapping value, for example ``groups.*.members[].ms``.  Nested
    models and unions are traversed recursively.  An ancestor stack prevents
    self-referential models from recursing forever without suppressing the
    same model used independently by two fields.

    ``error`` selects the exception for declaration conflicts at a loader
    boundary; ordinary Python callers retain the default ``TypeError``.

    Raises:
        TypeError: If one qualified path contains conflicting declarations.
    """

    result: dict[str, DatasetType] = {}

    def record(path: str, declaration: DatasetType) -> None:
        previous = result.get(path)
        if previous is not None and previous != declaration:
            raise error(f"field {model.__name__}.{path} has conflicting dataset declarations: {(previous, declaration)!r}")
        result[path] = declaration

    for node in walk_model_annotations(model):
        for declaration in dict.fromkeys(item for item in node.metadata if isinstance(item, DatasetType)):
            record(node.path, declaration)
    return result


@dataclass(frozen=True)
class ExecutableDatasetField:
    """A direct executable dataset field, retaining its base model identity."""

    declaration: DatasetType
    is_list: bool = False


def _executable_dataset_shape(field: Any, qualified: str, name: str, declaration: DatasetType, error: type[Exception]) -> ExecutableDatasetField:
    nodes = list(walk_annotation(field.annotation, metadata=tuple(field.metadata)))
    leaves = [node for node in nodes if node.leaf and node.annotation is not type(None)]
    is_list = qualified == name + "[]"
    list_nodes = [node for node in nodes if node.path == "" and node.annotation is not type(None) and not node.leaf]
    valid = len(leaves) == 1 and leaves[0].annotation is Path and any(isinstance(item, DatasetType) for item in leaves[0].metadata)
    if is_list:
        valid = valid and leaves[0].path == "[]" and any(get_origin(node.annotation) is list for node in list_nodes)
        valid = valid and all(node.annotation is not type(None) for node in nodes if node.path == "[]")
        valid = valid and declaration.kind in (DatasetKind.MEASUREMENT_SET_V2, DatasetKind.FITS_IMAGE, DatasetKind.FITS_TABLE)
    else:
        valid = valid and not leaves[0].path
    if not valid:
        raise error(
            f"strict dataset field {qualified!r} must be a direct strict scalar or MSv2 list optionally combined with None; mixed unions and other containers are unsupported"
        )
    return ExecutableDatasetField(declaration, is_list)


@cached_model_discovery
def executable_dataset_fields(model: type[BaseModel], *, error: type[Exception] = DatasetDeclarationError, reject_unsupported: bool = True) -> dict[str, ExecutableDatasetField]:
    """Discover strict scalars and direct MSv2 lists; refuse other shapes.

    Recursive declaration discovery remains available for metadata models.
    This narrower helper is used only at executable boundaries. Discovery-only
    callers set reject_unsupported=False to retain unsupported recursive keys
    until the authoritative execution boundary rejects them.
    """
    from shinobi.products import framework_type

    product_fields = {
        name for name, field in model.model_fields.items() if any(framework_type(node.annotation) for node in walk_annotation(field.annotation, descend_models=False))
    }
    result = {}
    for qualified, declaration in dataset_declarations(model, error=error).items():
        if qualified.split(".")[0] in product_fields:
            continue
        name = qualified.removesuffix("[]")
        try:
            if name not in model.model_fields:
                raise error(f"strict dataset field {qualified!r} is nested; execution supports direct scalar or MSv2 list fields only")
            result[name] = _executable_dataset_shape(model.model_fields[name], qualified, name, declaration, error)
        except error:
            if reject_unsupported:
                raise
            result[qualified] = ExecutableDatasetField(declaration)
    return result


def executable_dataset_list_fields(model: type[BaseModel]) -> set[str]:
    """Supported lists for definition checks; retain unsupported metadata."""
    return {name for name, shape in executable_dataset_fields(model, reject_unsupported=False).items() if shape.is_list}


def dataset_fields(model: type[BaseModel]) -> dict[str, DatasetType]:
    """Backward-compatible name for :func:`dataset_declarations`.

    Unlike its original implementation, this returns qualified paths for
    declarations in nested models and containers as well as top-level fields.
    """

    return dataset_declarations(model)


def _load_table_factory() -> Any:
    """Import casacore only at the explicit inspection boundary."""

    from casacore.tables import table

    return table


_INSPECTOR_UNAVAILABLE = "python-casacore is unavailable; install stimela-ninja[ms]"


def _table_factory_or_problem() -> tuple[Any, str | None]:
    """casacore's table factory, or why it cannot be imported."""

    try:
        return _load_table_factory(), None
    except (ImportError, OSError) as exc:
        return None, f"{type(exc).__name__}: {exc}"


def require_msv2_inspector(prefix: str) -> None:
    """Refuse a strict MSv2 lifecycle in an environment without casacore.

    Post-step closure revalidation needs casacore even when planning did
    not, as for a step that only creates a new MS. Without this check the
    tool runs to completion and the failed ``create`` then removes its
    output. Every environment that observes datasets calls it: the local
    driver and each detached worker.
    """

    from shinobi.exceptions import DatasetLifecycleUnavailableError

    _factory, problem = _table_factory_or_problem()
    if problem is not None:
        raise DatasetLifecycleUnavailableError(f"{prefix}: {_INSPECTOR_UNAVAILABLE} ({problem}); strict MSv2 contracts validate every dataset before and after each step")


def _descriptor(path: Path, expected: DatasetType, status: DatasetStatus, message: str, **kwargs: Any) -> DatasetDescriptor:
    return DatasetDescriptor(path=path, expected=expected, status=status, message=message, **kwargs)


def inspect_dataset(
    path: str | Path,
    expected: DatasetType = MSV2_STRUCTURAL_V1,
    *,
    limits: InspectionLimits | None = None,
) -> DatasetDescriptor:
    """Inspect bounded CASA-table metadata against a named profile.

    Args:
        path: Candidate on-disk table directory.
        expected: Dataset declaration/profile to check.
        limits: Maximum metadata-name counts retained in the descriptor.

    Returns:
        A serializable descriptor with a precise status.  Ordinary invalid
        datasets are results rather than exceptions; programmer errors such
        as an unknown profile are reported as ``UNSUPPORTED``.
    """

    candidate = Path(path)
    limits = limits or InspectionLimits()
    supported = {
        (DatasetKind.CASA_TABLE, CASA_TABLE_PROFILE),
        (DatasetKind.MEASUREMENT_SET_V2, MSV2_STRUCTURAL_PROFILE),
    }
    if (expected.kind, expected.profile) not in supported:
        feature = f"dataset profile {expected.profile!r} for {expected.kind.value}"
        return _descriptor(candidate, expected, DatasetStatus.UNSUPPORTED, f"unsupported {feature}", unsupported_features=(feature,))
    if not candidate.exists():
        return _descriptor(candidate, expected, DatasetStatus.MISSING_PATH, f"dataset path does not exist: {candidate}")
    if not candidate.is_dir():
        return _descriptor(candidate, expected, DatasetStatus.NOT_A_DIRECTORY, f"CASA tables must be directories: {candidate}")

    table_factory, problem = _table_factory_or_problem()
    if problem is not None:
        feature = "python-casacore metadata inspection"
        return _descriptor(
            candidate,
            expected,
            DatasetStatus.INSPECTOR_UNAVAILABLE,
            f"{_INSPECTOR_UNAVAILABLE} in the inspection environment",
            unsupported_features=(feature,),
        )

    try:
        table = table_factory(str(candidate), readonly=True, ack=False)
    except Exception as exc:
        return _descriptor(candidate, expected, DatasetStatus.NOT_A_CASA_TABLE, f"directory is not a readable CASA table: {type(exc).__name__}: {exc}")

    try:
        try:
            columns = tuple(sorted(str(name) for name in table.colnames()))
            keywords = tuple(sorted(str(name) for name in table.keywordnames()))
            nrows = int(table.nrows())
        except Exception as exc:
            status = DatasetStatus.INCOMPLETE_MEASUREMENT_SET_V2 if expected.kind is DatasetKind.MEASUREMENT_SET_V2 else DatasetStatus.NOT_A_CASA_TABLE
            return _descriptor(candidate, expected, status, f"CASA table metadata is unreadable: {type(exc).__name__}: {exc}")

        over_bounds = []
        if len(columns) > limits.max_columns:
            over_bounds.append(f"column count {len(columns)} exceeds limit {limits.max_columns}")
        if len(keywords) > limits.max_keywords:
            over_bounds.append(f"keyword count {len(keywords)} exceeds limit {limits.max_keywords}")
        if over_bounds:
            return _descriptor(
                candidate,
                expected,
                DatasetStatus.UNSUPPORTED,
                "; ".join(over_bounds),
                nrows=nrows,
                unsupported_features=tuple(over_bounds),
            )

        if expected.kind is DatasetKind.CASA_TABLE:
            return _descriptor(
                candidate,
                expected,
                DatasetStatus.VALID,
                f"readable CASA table satisfying {expected.profile}",
                nrows=nrows,
                columns=columns,
                keywords=keywords,
            )

        if "MS_VERSION" not in keywords:
            return _descriptor(
                candidate,
                expected,
                DatasetStatus.NOT_A_MEASUREMENT_SET,
                "readable CASA table has no MS_VERSION keyword",
                nrows=nrows,
                columns=columns,
                keywords=keywords,
            )
        try:
            version = table.getkeyword("MS_VERSION")
        except Exception as exc:
            return _descriptor(
                candidate,
                expected,
                DatasetStatus.INCOMPLETE_MEASUREMENT_SET_V2,
                f"MS_VERSION keyword cannot be read: {type(exc).__name__}: {exc}",
                nrows=nrows,
                columns=columns,
                keywords=keywords,
            )
        if not isinstance(version, (int, float)) or float(version) != 2.0:
            feature = f"MeasurementSet version {version!r}"
            return _descriptor(
                candidate,
                expected,
                DatasetStatus.UNSUPPORTED,
                f"{feature} is not supported by {expected.profile}",
                nrows=nrows,
                columns=columns,
                keywords=keywords,
                unsupported_features=(feature,),
            )

        missing_columns = tuple(sorted(_MSV2_REQUIRED_COLUMNS.difference(columns)))
        missing_primary_data_columns = () if _MSV2_PRIMARY_DATA_COLUMNS.intersection(columns) else tuple(sorted(_MSV2_PRIMARY_DATA_COLUMNS))
        missing_subtables = tuple(sorted(_MSV2_REQUIRED_SUBTABLES.difference(keywords)))
        subtables = tuple(sorted(_MSV2_REQUIRED_SUBTABLES.intersection(keywords)))
        unreadable_subtables = []
        missing_subtable_columns: dict[str, tuple[str, ...]] = {}
        subtable_bounds = []
        for name in subtables:
            try:
                subtable = table_factory(f"{candidate}::{name}", readonly=True, ack=False)
            except Exception:
                unreadable_subtables.append(name)
                continue
            try:
                # These are metadata-only calls.  Casacore can materialize
                # each complete name list, so enforce the acceptance/retention
                # bounds immediately after each call and never read cells.
                subtable_columns = tuple(str(column) for column in subtable.colnames())
                subtable_keywords = tuple(str(keyword) for keyword in subtable.keywordnames())
                subtable.nrows()
                if len(subtable_columns) > limits.max_columns:
                    subtable_bounds.append(f"{name} column count {len(subtable_columns)} exceeds limit {limits.max_columns}")
                if len(subtable_keywords) > limits.max_keywords:
                    subtable_bounds.append(f"{name} keyword count {len(subtable_keywords)} exceeds limit {limits.max_keywords}")
                missing = tuple(sorted(_MSV2_REQUIRED_SUBTABLE_COLUMNS[name].difference(subtable_columns)))
                if missing:
                    missing_subtable_columns[name] = missing
            except Exception:
                unreadable_subtables.append(name)
            finally:
                subtable.close()
        unreadable_subtables_tuple = tuple(unreadable_subtables)
        if subtable_bounds:
            return _descriptor(
                candidate,
                expected,
                DatasetStatus.UNSUPPORTED,
                "; ".join(subtable_bounds),
                nrows=nrows,
                columns=columns,
                keywords=keywords,
                subtables=subtables,
                unsupported_features=tuple(subtable_bounds),
            )
        if missing_columns or missing_primary_data_columns or missing_subtables or unreadable_subtables_tuple or missing_subtable_columns:
            parts = []
            if missing_columns:
                parts.append(f"missing required columns {list(missing_columns)!r}")
            if missing_primary_data_columns:
                parts.append(f"missing primary data column; at least one of {list(missing_primary_data_columns)!r} is required")
            if missing_subtables:
                parts.append(f"missing required subtables {list(missing_subtables)!r}")
            if unreadable_subtables_tuple:
                parts.append(f"unreadable required subtables {list(unreadable_subtables_tuple)!r}")
            if missing_subtable_columns:
                parts.append(f"required subtables missing columns {missing_subtable_columns!r}")
            return _descriptor(
                candidate,
                expected,
                DatasetStatus.INCOMPLETE_MEASUREMENT_SET_V2,
                "; ".join(parts),
                nrows=nrows,
                columns=columns,
                keywords=keywords,
                subtables=subtables,
                missing_columns=missing_columns,
                missing_primary_data_columns=missing_primary_data_columns,
                missing_subtables=missing_subtables,
                unreadable_subtables=unreadable_subtables_tuple,
                missing_subtable_columns=missing_subtable_columns,
            )
        return _descriptor(
            candidate,
            expected,
            DatasetStatus.VALID,
            f"MeasurementSet satisfies {expected.profile}",
            nrows=nrows,
            columns=columns,
            keywords=keywords,
            subtables=subtables,
        )
    finally:
        table.close()


def inspect_casa_table(path: str | Path, *, limits: InspectionLimits | None = None) -> DatasetDescriptor:
    """Inspect ``path`` against :data:`CasaTab`'s current profile."""

    return inspect_dataset(path, CASA_TABLE_V1, limits=limits)


def inspect_measurement_set_v2(path: str | Path, *, limits: InspectionLimits | None = None) -> DatasetDescriptor:
    """Inspect ``path`` against :data:`MSv2`'s current profile."""

    return inspect_dataset(path, MSV2_STRUCTURAL_V1, limits=limits)


__all__ = [
    "CASA_TABLE_PROFILE",
    "CASA_TABLE_V1",
    "MSV2_STRUCTURAL_PROFILE",
    "MSV2_STRUCTURAL_V1",
    "MSV4_STRUCTURAL_PROFILE",
    "MSV4_STRUCTURAL_V1",
    "CasaTable",
    "CasaTab",
    "MSv2",
    "MSv4",
    "DatasetDeclarationError",
    "DatasetDescriptor",
    "DatasetKind",
    "DatasetStatus",
    "DatasetType",
    "InspectionLimits",
    "MeasurementSetV2",
    "MeasurementSetV4",
    "dataset_declarations",
    "annotation_has_dataset",
    "dataset_fields",
    "inspect_casa_table",
    "inspect_dataset",
    "inspect_measurement_set_v2",
]

__all__ += ["FITSImage", "FITSTable", "FITS_IMAGE_V1", "FITS_TABLE_V1", "FITS_IMAGE_PROFILE", "FITS_TABLE_PROFILE"]
