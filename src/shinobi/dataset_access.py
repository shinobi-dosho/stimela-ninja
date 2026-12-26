"""Serializable MSv2 access declarations and deterministic hazard planning.

Definitions in this module are data only.  Resolving a declaration is an
explicit planning operation: that is the boundary which may inspect an MSv2
closure.  The resulting objects retain paths and metadata, never live
casacore handles.
"""

from __future__ import annotations

from dataclasses import dataclass, field as dc_field
from enum import Enum
import os
from pathlib import Path
import re
from typing import Any, Iterable, Literal, get_args, get_origin

from pydantic import BaseModel, ConfigDict, Field, model_validator

from shinobi._annotations import annotation_cache, walk_annotation
from shinobi._lifecycle_route import LifecycleFamily, has_strict_contract, lifecycle_family
from shinobi.dataset_closure import DatasetClosure, ClosureStatus, escapes_namespace, resolve_dataset_closure
from shinobi.datasets import DatasetDeclarationError, DatasetKind, dataset_declarations, executable_dataset_fields, executable_dataset_list_fields, refuse_msv4_execution
from shinobi.exceptions import ShinobiError


_COLUMN_NAME = r"^[A-Za-z_][A-Za-z0-9_]*$"
_COLUMN_PLACEHOLDER = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")
_MAX_SELECTION_VALUES = 4096


def _column_template_fields(name: str) -> tuple[str, ...]:
    """Accept literal CASA names and direct, undecorated input placeholders."""
    if re.fullmatch(_COLUMN_NAME, _COLUMN_PLACEHOLDER.sub("COLUMN", name)) is None:
        raise ValueError(f"invalid CASA column name or input template {name!r}; use literal names or {{input_field}} without attribute/index access, conversions, or format specs")
    return tuple(_COLUMN_PLACEHOLDER.findall(name))


class DatasetAccessError(ShinobiError, ValueError):
    """A dataset access declaration cannot be resolved safely."""


class DatasetMode(str, Enum):
    """How a step uses an MSv2 dataset."""

    READ = "read"
    WRITE = "write"
    CREATE = "create"


class DatasetFallback(str, Enum):
    """Why planning conservatively reserves a whole dataset identity."""

    UNDECLARED = "undeclared"
    UNKNOWN_COLUMNS = "unknown-columns"
    UNKNOWN_PATH = "unknown-path"


class DatasetTable(str, Enum):
    """MSv2 tables whose closure membership is understood by Shinobi."""

    MAIN = "MAIN"
    ANTENNA = "ANTENNA"
    DATA_DESCRIPTION = "DATA_DESCRIPTION"
    DOPPLER = "DOPPLER"
    FEED = "FEED"
    FIELD = "FIELD"
    FLAG_CMD = "FLAG_CMD"
    FREQ_OFFSET = "FREQ_OFFSET"
    HISTORY = "HISTORY"
    OBSERVATION = "OBSERVATION"
    POINTING = "POINTING"
    POLARIZATION = "POLARIZATION"
    PROCESSOR = "PROCESSOR"
    SOURCE = "SOURCE"
    SPECTRAL_WINDOW = "SPECTRAL_WINDOW"
    STATE = "STATE"
    SYSCAL = "SYSCAL"
    WEATHER = "WEATHER"


class DatasetColumns(BaseModel):
    """Column-level intent retained for validation and provenance.

    Column detail deliberately does not relax scheduling: any writer excludes
    every concurrent access to the associated resolved dataset closure.
    ``None`` on :class:`DatasetAccess` means the columns are unknown and
    therefore requests the conservative whole-dataset fallback.
    Entries may format direct string inputs of their own scope, for example
    ``"{column}"`` or ``"MODEL_{suffix}"``. Only undecorated field names are
    allowed; a missing or None input makes the entire access's columns unknown.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    read: tuple[str, ...] = ()
    write: tuple[str, ...] = ()
    create: tuple[str, ...] = ()
    remove: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _valid_names(self) -> "DatasetColumns":
        for name in (*self.read, *self.write, *self.create, *self.remove):
            _column_template_fields(name)
        return self


class DatasetSelection(BaseModel):
    """A bounded, data-only row selection.

    Half-open ``row_ranges`` and finite ID sets cover the common static
    selection shapes without admitting TaQL, Python callables, or another
    expression language.  Scheduling remains conservative at dataset scope.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    row_ranges: tuple[tuple[int, int], ...] = ()
    data_description_ids: tuple[int, ...] = ()
    field_ids: tuple[int, ...] = ()
    observation_ids: tuple[int, ...] = ()
    scan_numbers: tuple[int, ...] = ()
    array_ids: tuple[int, ...] = ()

    @model_validator(mode="after")
    def _bounded(self) -> "DatasetSelection":
        groups = (
            self.row_ranges,
            self.data_description_ids,
            self.field_ids,
            self.observation_ids,
            self.scan_numbers,
            self.array_ids,
        )
        if sum(len(group) for group in groups) > _MAX_SELECTION_VALUES:
            raise ValueError(f"dataset selection exceeds {_MAX_SELECTION_VALUES} declared values")
        for start, stop in self.row_ranges:
            if start < 0 or stop <= start:
                raise ValueError("row ranges must be non-negative half-open (start, stop) pairs")
        for group in groups[1:]:
            if any(value < 0 for value in group):
                raise ValueError("dataset selection IDs must be non-negative")
        return self


class DatasetAccess(BaseModel):
    """One field-local MSv2 access declaration attached to a ``Scope``.

    ``field`` names an input or output field.  ``root_field`` is needed only
    when ``field`` itself names a referenced subtable whose parent MS cannot
    be inferred from its path (notably an externally stored subtable).
    ``reservation`` is a canonicalizable path envelope used when the dataset
    path is produced dynamically and is therefore unknown during planning.
    ``external_read`` permits a concrete READ outside the workspace, using
    exactly the canonical MS root as its physical storage namespace.
    ``exclusive`` reserves a READ closure against every concurrent access.
    It does not grant writes, writable mounts or mutation recovery.
    ``allow_present_subtable_rewrite`` grants an explicit MAIN writer backing-
    file rewrites of supported subtables present before execution and still
    linked at the same path afterward; table schema authority stays explicit.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    field: str
    mode: DatasetMode
    table: DatasetTable = DatasetTable.MAIN
    exclusive: bool = Field(default=False, strict=True, exclude_if=lambda value: not value)
    external_read: bool = Field(default=False, strict=True, exclude_if=lambda value: not value)
    columns: DatasetColumns | None = None
    selection: DatasetSelection | None = None
    allow_row_count_change: bool = False
    allow_schema_change: bool = False
    allow_keyword_change: bool = False
    allow_subtable_change: tuple[str, ...] = ()
    allow_present_subtable_rewrite: bool = Field(default=False, exclude_if=lambda value: not value)
    root_field: str | None = None
    reservation: Path | None = None

    @model_validator(mode="after")
    def _consistent(self) -> "DatasetAccess":
        columns = self.columns
        if self.external_read and self.mode is not DatasetMode.READ:
            raise ValueError("external_read requires READ access")
        if self.exclusive and self.mode is not DatasetMode.READ:
            raise ValueError("exclusive is only meaningful for READ access; writers already require exclusivity")
        if self.allow_present_subtable_rewrite and (self.mode is not DatasetMode.WRITE or self.table is not DatasetTable.MAIN):
            raise ValueError("allow_present_subtable_rewrite requires a MAIN write access")
        if self.mode is DatasetMode.READ:
            if columns is not None and (columns.write or columns.create or columns.remove):
                raise ValueError("read dataset access cannot write, create, or remove columns")
            if self.allow_row_count_change or self.allow_schema_change or self.allow_keyword_change or self.allow_subtable_change:
                raise ValueError("read dataset access cannot permit row-count, schema, keyword, or subtable changes")
        if self.allow_subtable_change and self.table is not DatasetTable.MAIN:
            raise ValueError("allow_subtable_change belongs on a MAIN access")
        for name in self.allow_subtable_change:
            if re.fullmatch(_COLUMN_NAME, name) is None or name in DatasetTable._value2member_map_:
                raise ValueError(f"allow_subtable_change requires an opaque subtable keyword name, got {name!r}")
        if len(set(self.allow_subtable_change)) != len(self.allow_subtable_change):
            raise ValueError("allow_subtable_change requires unique names")
        if columns is not None and (columns.create or columns.remove) and not self.allow_schema_change:
            raise ValueError("creating or removing columns requires allow_schema_change=True")
        return self


@dataclass(frozen=True)
class DatasetAddress:
    """Typed field/element identity; labels are for diagnostics only."""

    field: str
    element_index: int | None = None

    @property
    def label(self) -> str:
        return self.field if self.element_index is None else f"{self.field}[{self.element_index}]"


class ResolvedDatasetAccess(BaseModel):
    """Serializable resolution of one dataset access declaration.

    ``declaration`` is the effective copy with concrete column names, or
    ``columns=None`` when input values are unavailable. The scope retains
    its original templates; existing literal-column records are unchanged.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    field: str
    element_index: int | None = Field(default=None, strict=True, ge=0)
    declaration: DatasetAccess
    requested_path: Path | None
    root: Path | None
    resources: tuple[Path, ...]
    mode: DatasetMode
    whole_dataset: bool
    path_known: bool
    columns_known: bool
    fallback: DatasetFallback | None = None
    closure_status: ClosureStatus | None = None
    reason: str

    @model_validator(mode="after")
    def _consistent(self) -> "ResolvedDatasetAccess":
        expected_field = self.declaration.field if self.element_index is None else f"{self.declaration.field}[{self.element_index}]"
        if self.element_index is not None and (not self.path_known or self.mode is DatasetMode.CREATE):
            raise ValueError("indexed dataset access requires a concrete read or write path")
        if self.field != expected_field or self.mode is not self.declaration.mode:
            raise ValueError("resolved field/mode must agree with its dataset declaration")
        if not self.resources:
            raise ValueError("resolved dataset access requires at least one resource identity")
        if any(not path.is_absolute() for path in self.resources):
            raise ValueError("resolved dataset resource identities must be absolute")
        if self.columns_known != (self.declaration.columns is not None):
            raise ValueError("columns_known must agree with the dataset declaration")
        if self.declaration.columns is not None and any(
            _column_template_fields(name) for group in DatasetColumns.model_fields for name in getattr(self.declaration.columns, group)
        ):
            raise ValueError("resolved dataset access requires concrete CASA column names")
        if self.path_known:
            if self.requested_path is None or self.root is None:
                raise ValueError("a known dataset path requires requested_path and root")
            if not self.requested_path.is_absolute() or not self.root.is_absolute():
                raise ValueError("known requested/root dataset paths must be absolute")
            if self.root not in self.resources:
                raise ValueError("a known dataset root must be one of its resource identities")
            if self.fallback is DatasetFallback.UNKNOWN_PATH:
                raise ValueError("a known dataset path cannot use the unknown-path fallback")
        elif self.requested_path is not None or self.root is not None or self.fallback is not DatasetFallback.UNKNOWN_PATH:
            raise ValueError("an unknown dataset path requires no requested/root path and the unknown-path fallback")
        if self.fallback in (DatasetFallback.UNDECLARED, DatasetFallback.UNKNOWN_COLUMNS, DatasetFallback.UNKNOWN_PATH) and not self.whole_dataset:
            raise ValueError("a conservative dataset fallback must reserve the whole dataset")
        if self.fallback is DatasetFallback.UNKNOWN_COLUMNS and self.columns_known:
            raise ValueError("the unknown-columns fallback cannot declare known columns")
        if self.fallback is DatasetFallback.UNDECLARED and self.columns_known:
            raise ValueError("an undeclared fallback cannot declare known columns")
        if self.fallback is None and (self.whole_dataset or not self.columns_known):
            raise ValueError("whole-dataset or unknown-column access requires an explicit fallback reason")
        if self.closure_status is not None and (not self.path_known or self.closure_status is not ClosureStatus.VALID):
            raise ValueError("a retained closure status must describe a valid known path")
        if not self.reason:
            raise ValueError("resolved dataset access requires an inspectable reason")
        return self

    @property
    def address(self) -> DatasetAddress:
        return DatasetAddress(self.declaration.field, self.element_index)

    @property
    def writes(self) -> bool:
        return self.mode is not DatasetMode.READ

    @property
    def requires_exclusive(self) -> bool:
        """Ownership strength, independently of permission to mutate bytes."""
        return self.writes or self.declaration.exclusive


def _is_legacy_dataset_kind(kind: DatasetKind) -> bool:
    # Keep unsupported CASA declarations on the strict path so they are refused.
    return lifecycle_family(kind) is LifecycleFamily.MSV2 or kind is DatasetKind.CASA_TABLE


def scope_has_dataset_contract(scope: Any) -> bool:
    """Whether a leaf carries an MSv2 or CASA annotation or explicit access."""

    declarations = dataset_declarations(scope.inputs_model) | dataset_declarations(scope.outputs_model)
    return bool(any(_is_legacy_dataset_kind(one.kind) for one in declarations.values()) or scope.dataset_accesses)


def non_fits_dataset_writes(scope: Any) -> set[str]:
    """Non-FITS dataset fields written or created from declarations alone."""

    from shinobi.steps.schema import mutated_path_fields, write_path_fields

    inputs = {name for name, shape in executable_dataset_fields(scope.inputs_model, reject_unsupported=False).items() if _is_legacy_dataset_kind(shape.declaration.kind)}
    outputs = {name for name, shape in executable_dataset_fields(scope.outputs_model, reject_unsupported=False).items() if _is_legacy_dataset_kind(shape.declaration.kind)}
    declared = {access.field for access in scope.dataset_accesses if access.mode is not DatasetMode.READ}
    inferred = (outputs - inputs) | ((mutated_path_fields(scope) | write_path_fields(scope)) & (inputs | outputs))
    explicit_reads = {access.field for access in scope.dataset_accesses if access.mode is DatasetMode.READ}
    return declared | (inferred - explicit_reads)


def validate_dataset_scatter(scope: Any, *, error_type: type[Exception] = DatasetAccessError) -> None:
    """Admit only atomic, read-only MS scatter, without inspecting paths.

    Validation-only FITS product selectors have no lifecycle authority and
    may accompany MS readers. Authoritative FITS annotations remain bounded.
    Concrete slice paths and filesystem collisions are checked by planning.
    """

    from shinobi.fits_access import scope_tree_has_fits_contract
    from shinobi.steps.schema import Recipe

    if isinstance(scope, Recipe) and has_strict_contract(scope, recursive=True):
        raise error_type(f"scope {scope.name!r} scatters a nested dataset recipe; flatten it")
    if scope_tree_has_fits_contract(scope):
        raise error_type(f"scope {scope.name!r} scatters an authoritative FITS dataset contract")
    if non_fits_dataset_writes(scope):
        raise error_type(f"scope {scope.name!r} scatters a dataset contract with WRITE or CREATE access; only read-only MSv2 scatter is supported")


def scope_tree_has_dataset_contract(scope: Any) -> bool:
    """Whether a scope or any nested recipe step carries a dataset contract."""

    if scope_has_dataset_contract(scope):
        return True
    return any(scope_tree_has_dataset_contract(ref.step) for ref in getattr(scope, "steps", ()))


def validate_scope_dataset_accesses(scope: Any) -> None:
    """Validate declaration-to-field links without touching the filesystem."""

    fields = set(scope.inputs_model.model_fields) | set(scope.outputs_model.model_fields)

    def unknown_field(name: str) -> str:
        aliases = [field for field, meta in getattr(scope, "field_meta", {}).items() if meta.nom_de_guerre == name]
        return f"; use sanitized field name {aliases[0]!r}" if len(aliases) == 1 else ""

    def direct_path(model: type[BaseModel], name: str) -> bool:
        field = model.model_fields.get(name)
        if field is None:
            return False
        leaves = [
            node.annotation
            for node in walk_annotation(field.annotation, metadata=tuple(field.metadata), descend_mappings=False, descend_models=False)
            if node.leaf and node.path == "" and node.annotation is not type(None)
        ]
        return bool(leaves) and all(isinstance(annotation, type) and issubclass(annotation, Path) for annotation in leaves)

    def path_compatible(name: str) -> bool:
        return direct_path(scope.inputs_model, name) or direct_path(scope.outputs_model, name)

    # Unsupported Python composites may still be constructed as metadata.
    # Validate executable shapes only when explicit access targets one.
    input_shapes = executable_dataset_fields(scope.inputs_model, reject_unsupported=False)
    output_shapes = executable_dataset_fields(scope.outputs_model, reject_unsupported=False)
    list_fields = executable_dataset_list_fields(scope.inputs_model) | executable_dataset_list_fields(scope.outputs_model)
    list_fields = {name for name in list_fields if (input_shapes | output_shapes)[name].declaration.kind is DatasetKind.MEASUREMENT_SET_V2}
    if list_fields and not hasattr(scope, "steps"):
        from shinobi.steps.schema import write_path_fields

        explicit_writes = {access.field for access in scope.dataset_accesses if access.mode is DatasetMode.WRITE}
        for name in list_fields:
            mutability = getattr(scope, "input_mutability", {}).get(name)
            if getattr(mutability, "value", mutability) == "mutable" or name in write_path_fields(scope):
                raise DatasetDeclarationError(f"strict dataset list field {name!r} requires explicit DatasetAccess WRITE; MUTABLE and write_path are unsupported")
            if name in output_shapes:
                if name not in explicit_writes or name not in input_shapes or input_shapes[name] != output_shapes[name]:
                    raise DatasetDeclarationError(f"strict dataset list output {name!r} requires a compatible same-name input and explicit DatasetAccess WRITE passthrough")
    seen: set[tuple[str, DatasetTable]] = set()
    non_read_fields = {access.field for access in scope.dataset_accesses if access.mode is not DatasetMode.READ}
    for index, access in enumerate(scope.dataset_accesses):
        context = f"scope {scope.name!r} dataset_accesses[{index}]"
        if access.columns is not None:
            for group in DatasetColumns.model_fields:
                for name in getattr(access.columns, group):
                    for placeholder in _column_template_fields(name):
                        field = scope.inputs_model.model_fields.get(placeholder)
                        if field is None:
                            raise DatasetDeclarationError(f"{context}: column template {name!r} names unknown input field {placeholder!r}{unknown_field(placeholder)}")
                        leaves = [
                            node
                            for node in walk_annotation(field.annotation, metadata=tuple(field.metadata), descend_mappings=False, descend_models=False)
                            if node.leaf and node.annotation is not type(None)
                        ]
                        if not leaves or any(
                            node.path
                            or not (node.annotation is str or (get_origin(node.annotation) is Literal and all(isinstance(value, str) for value in get_args(node.annotation))))
                            for node in leaves
                        ):
                            raise DatasetDeclarationError(f"{context}: column template {name!r} requires direct string input {placeholder!r}, optionally None or string choices")
        if access.field not in fields:
            raise DatasetDeclarationError(f"{context}: dataset access names unknown field {access.field!r}{unknown_field(access.field)}")
        is_list = access.field in list_fields
        if is_list:
            shape = executable_dataset_fields(scope.inputs_model, reject_unsupported=False).get(access.field)
            if shape is None or not shape.is_list or access.mode is DatasetMode.CREATE or access.root_field is not None:
                raise DatasetDeclarationError(f"{context}: strict dataset lists support explicit read or write inputs without root_field")
        if not is_list and not path_compatible(access.field):
            raise DatasetDeclarationError(f"{context}: dataset access field {access.field!r} must be a direct Path or MS-compatible field")
        if access.root_field is not None and access.root_field not in fields:
            raise DatasetDeclarationError(f"{context}: dataset access names unknown root_field {access.root_field!r}{unknown_field(access.root_field)}")
        if access.root_field is not None and not path_compatible(access.root_field):
            raise DatasetDeclarationError(f"{context}: dataset access root_field {access.root_field!r} must be a direct Path or MS-compatible field")
        if access.root_field == access.field:
            raise DatasetDeclarationError(f"{context}: dataset access root_field must differ from field {access.field!r}")
        key = access.field, access.table
        if key in seen:
            raise DatasetDeclarationError(f"{context}: repeats dataset access for {access.field!r}, table {access.table.value}")
        seen.add(key)
        mutability = getattr(scope, "input_mutability", {}).get(access.field)
        if access.mode is DatasetMode.READ and getattr(mutability, "value", mutability) == "mutable" and access.field not in non_read_fields:
            raise DatasetDeclarationError(f"{context}: mutable input field {access.field!r} cannot declare only read dataset access")


def _canonical(value: Any, workspace: Path) -> Path:
    try:
        path = Path(os.fspath(value))
    except TypeError as exc:
        raise DatasetAccessError(f"dataset path value must be path-compatible, got {type(value).__name__}") from exc
    return (path if path.is_absolute() else workspace / path).resolve()


def _resolve_columns(scope: Any, declaration: DatasetAccess, values: dict[str, Any], unresolved_inputs: set[str] | frozenset[str]) -> DatasetAccess:
    """Copy the declaration with concrete columns, or whole-dataset intent."""
    if declaration.columns is None:
        return declaration
    groups: dict[str, list[str]] = {}
    unknown = False
    for group in DatasetColumns.model_fields:
        names = groups[group] = []
        for template in getattr(declaration.columns, group):
            fields = _column_template_fields(template)
            if any(field in unresolved_inputs or values.get(field) is None for field in fields):
                unknown = True
                continue
            context = f"scope {scope.name!r} dataset field {declaration.field!r} columns.{group} template {template!r}"
            if any(not isinstance(values[field], str) for field in fields):
                raise DatasetAccessError(f"{context}: input values must be strings")
            name = template.format(**{field: values[field] for field in fields})
            if re.fullmatch(_COLUMN_NAME, name) is None:
                raise DatasetAccessError(f"{context}: resolved invalid CASA column name {name!r}")
            names.append(name)
    return declaration.model_copy(update={"columns": None if unknown else DatasetColumns(**groups)})


def _access_label(access: ResolvedDatasetAccess) -> str:
    root = access.root or access.requested_path or access.resources[0]
    return _declaration_label(root.name or str(root), access.declaration)


def _declaration_label(dataset: str, declaration: DatasetAccess) -> str:
    columns = getattr(declaration, "columns", None)
    if columns is None:
        return dataset
    names = (*columns.write, *columns.create, *columns.remove) if declaration.mode is not DatasetMode.READ else columns.read
    target = declaration.table.value
    return f"{dataset}, {target}.{names[0]}" if names else f"{dataset}, {target}"


def access_storage_namespace(declaration: DatasetAccess, root: Path, workspace: Path) -> Path:
    """Constrain explicit external reads to their concrete canonical MS root."""
    return root.resolve() if declaration.external_read else workspace.resolve()


def _resolve_known_access(
    scope: Any,
    values: dict[str, Any],
    declaration: DatasetAccess,
    fallback: DatasetFallback | None,
    value: Any,
    *,
    workspace: Path,
    planned_roots: dict[Path, tuple[Path, ...]],
    allow_existing_create: bool,
    element_index: int | None = None,
    closure_cache: dict[tuple[Path, Path], DatasetClosure] | None = None,
) -> ResolvedDatasetAccess:
    """Resolve one concrete path for both scalar and list declarations."""
    resolved_field = declaration.field if element_index is None else f"{declaration.field}[{element_index}]"
    try:
        requested = _canonical(value, workspace)
    except DatasetAccessError as exc:
        raise DatasetAccessError(f"scope {scope.name!r} dataset field {resolved_field!r}: {exc}") from exc
    if declaration.mode is DatasetMode.CREATE:
        spelled = Path(os.fspath(value))
        spelled = spelled if spelled.is_absolute() else workspace / spelled
        if allow_existing_create and spelled.is_symlink():
            # The canonical path is the link's *target*: deleting it to
            # "overwrite" the link would remove data the caller never
            # named. Refused here, where the spelling is still visible.
            raise DatasetAccessError(
                f"scope {scope.name!r} CREATE dataset field {resolved_field!r} is a symlink ({spelled} -> {requested}); overwrite refuses it, remove or replace the link yourself"
            )
        namespace = access_storage_namespace(declaration, requested, workspace)
        if escapes_namespace(requested, namespace):
            # Post-step closure revalidation (same namespace) would refuse
            # this root only after the tool has written it, and a failed
            # CREATE then removes the output. Refuse it before dispatch.
            raise DatasetAccessError(
                f"scope {scope.name!r} CREATE dataset field {resolved_field!r} target {requested} is outside the workspace {namespace}; "
                "a created dataset must lie inside the workspace, so use a workspace that contains the output (for `stimela-ninja run`, the directory it runs from)"
            )
        from shinobi._required_cache import existing_create_replay

        replay = None
        if not spelled.is_symlink() and (requested.exists() or requested.is_symlink()):
            replay = existing_create_replay(scope, requested, declaration.field, element_index)
        if (requested.exists() or requested.is_symlink()) and not (allow_existing_create or replay is not None):
            raise DatasetAccessError(
                f"scope {scope.name!r} CREATE dataset field {resolved_field!r} already exists at {requested}; "
                "re-run with --overwrite <step> (overwrite_steps=[...] in Python) to delete it and invalidate the cache downstream"
            )
        from shinobi._required_cache import replay_closure as resolve_replay_closure

        replay_closure = resolve_replay_closure(requested, workspace, replay) if replay is not None else None
        return ResolvedDatasetAccess(
            field=resolved_field,
            element_index=element_index,
            declaration=declaration,
            requested_path=requested,
            root=requested,
            resources=tuple(resource.path for resource in replay_closure.resources) if replay_closure is not None else (requested,),
            mode=declaration.mode,
            whole_dataset=declaration.columns is None,
            path_known=True,
            columns_known=declaration.columns is not None,
            fallback=fallback,
            reason=(f"{fallback.value} access; create whole dataset: {requested}" if fallback is not None else f"create {declaration.table.value}: {requested}"),
        )

    if declaration.root_field is not None and values.get(declaration.root_field) is not None:
        root_candidate = _canonical(values[declaration.root_field], workspace)
    elif declaration.table is not DatasetTable.MAIN and requested.name == declaration.table.value:
        root_candidate = requested.parent
    else:
        root_candidate = requested
    planned = next(((root, resources) for root, resources in planned_roots.items() if root_candidate == root), None)
    if planned is not None:
        planned_root, resources = planned
        return ResolvedDatasetAccess(
            field=resolved_field,
            element_index=element_index,
            declaration=declaration,
            requested_path=requested,
            root=planned_root,
            resources=resources,
            mode=declaration.mode,
            whole_dataset=declaration.columns is None,
            path_known=True,
            columns_known=declaration.columns is not None,
            fallback=fallback,
            reason=(
                f"{fallback.value} access; {declaration.mode.value} planned whole dataset: {planned_root}"
                if fallback is not None
                else f"{declaration.mode.value} planned {_declaration_label(planned_root.name or declaration.field, declaration)}"
            ),
        )
    namespace = access_storage_namespace(declaration, root_candidate, workspace)
    cache_key = (root_candidate, namespace)
    closure = closure_cache.get(cache_key) if closure_cache is not None else None
    if closure is None:
        from shinobi._required_cache import replay_closure

        closure = replay_closure(root_candidate, workspace)
        if closure is None:
            closure = resolve_dataset_closure(root_candidate, storage_namespace=namespace)
        if closure_cache is not None:
            closure_cache[cache_key] = closure
    if not closure.valid:
        raise DatasetAccessError(f"scope {scope.name!r} cannot resolve dataset field {resolved_field!r}: {closure.status.value}: {closure.message}")
    if declaration.table is not DatasetTable.MAIN and not any(declaration.table.value in resource.members for resource in closure.resources):
        raise DatasetAccessError(f"scope {scope.name!r} dataset field {resolved_field!r} targets absent subtable {declaration.table.value}")
    resources = tuple(resource.path for resource in closure.resources)
    reason = (
        f"{fallback.value} access; {declaration.mode.value} whole dataset: {closure.root}"
        if fallback is not None
        else f"{declaration.mode.value} {_declaration_label(closure.root.name if closure.root is not None else declaration.field, declaration)}"
    )
    return ResolvedDatasetAccess(
        field=resolved_field,
        element_index=element_index,
        declaration=declaration,
        requested_path=requested,
        root=closure.root,
        resources=resources,
        mode=declaration.mode,
        whole_dataset=declaration.columns is None,
        path_known=True,
        columns_known=declaration.columns is not None,
        fallback=fallback,
        closure_status=closure.status,
        reason=reason,
    )


def resolve_scope_dataset_accesses(
    scope: Any,
    values: dict[str, Any],
    *,
    workspace: Path,
    planned_roots: dict[Path, tuple[Path, ...]] | None = None,
    unresolved_inputs: set[str] | frozenset[str] = frozenset(),
    allow_existing_create: bool = False,
    closure_cache: dict[tuple[Path, Path], DatasetClosure] | None = None,
) -> tuple[ResolvedDatasetAccess, ...]:
    """Resolve one leaf scope's MSv2 declarations against concrete values.

    Unknown columns and omitted declarations degrade to whole-dataset access.
    An unknown path is refused unless its declaration supplies a reservation
    envelope, because otherwise neither ordering nor ownership can cover it.
    An existing CREATE target requires trusted same-workspace cache replay
    evidence, or ``allow_existing_create`` for the explicit ``overwrite``
    path to locate the target it is about to delete. ``closure_cache``
    is caller-owned for one planning pass; a new filesystem validation must
    use a fresh cache.
    """

    refuse_msv4_execution(scope, error=DatasetAccessError)
    workspace = workspace.resolve()
    from shinobi.steps.schema import static_output_values

    values = {**values, **static_output_values(scope, values, unresolved_inputs=unresolved_inputs)}
    planned_roots = planned_roots or {}
    input_shapes = executable_dataset_fields(scope.inputs_model, error=DatasetAccessError)
    output_shapes = executable_dataset_fields(scope.outputs_model, error=DatasetAccessError)
    inputs = {name: shape.declaration for name, shape in input_shapes.items()}
    outputs = {name: shape.declaration for name, shape in output_shapes.items()}
    shapes = input_shapes | output_shapes
    validate_scope_dataset_accesses(scope)
    declarations = [(item, DatasetFallback.UNKNOWN_COLUMNS if item.columns is None else None) for item in scope.dataset_accesses]
    covered = {item.field for item, _fallback in declarations}
    inferred_writes = non_fits_dataset_writes(scope)
    for field, dataset in {**inputs, **outputs}.items():
        if dataset.kind is not DatasetKind.MEASUREMENT_SET_V2 or field in covered:
            continue
        if field in outputs and field not in inputs:
            mode = DatasetMode.CREATE
        else:
            mode = DatasetMode.WRITE if field in inferred_writes else DatasetMode.READ
        declarations.append((DatasetAccess(field=field, mode=mode), DatasetFallback.UNDECLARED))

    resolved: list[ResolvedDatasetAccess] = []
    for declaration, fallback in declarations:
        value_known = declaration.field not in unresolved_inputs
        value_present = declaration.field in values
        value = values.get(declaration.field)
        if value is None:
            input_field = scope.inputs_model.model_fields.get(declaration.field)
            field = input_field if input_field is not None else scope.outputs_model.model_fields.get(declaration.field)
            nullable = field is not None and any(
                node.leaf and node.annotation is type(None)
                for node in walk_annotation(field.annotation, metadata=tuple(field.metadata), descend_mappings=False, descend_models=False)
            )
            input_default_none = input_field is not None and not input_field.is_required() and input_field.default is None
            if value_known and nullable and (value_present or input_default_none):
                # An explicitly/defaulted None on an optional field declares
                # no dataset. A required nullable field that is merely absent,
                # or an output whose implicit template could not resolve, is
                # still unknown and must reserve an envelope below.
                continue
        declaration = _resolve_columns(scope, declaration, values, unresolved_inputs)
        if declaration.columns is None and fallback is None:
            fallback = DatasetFallback.UNKNOWN_COLUMNS
        if value is None:
            if declaration.reservation is None:
                raise DatasetAccessError(f"scope {scope.name!r} dataset field {declaration.field!r} has an unknown path and no reservation envelope")
            envelope = _canonical(declaration.reservation, workspace)
            resolved.append(
                ResolvedDatasetAccess(
                    field=declaration.field,
                    declaration=declaration,
                    requested_path=None,
                    root=None,
                    resources=(envelope,),
                    mode=declaration.mode,
                    whole_dataset=True,
                    path_known=False,
                    columns_known=declaration.columns is not None,
                    fallback=DatasetFallback.UNKNOWN_PATH,
                    reason=f"unknown path; reserved whole-dataset envelope {envelope}",
                )
            )
            continue

        shape = shapes.get(declaration.field)
        if shape is not None and shape.is_list:
            if not isinstance(value, list) or not value:
                raise DatasetAccessError(f"scope {scope.name!r} dataset list {declaration.field!r} must be a non-empty concrete list")
            elements = enumerate(value)
        else:
            elements = [(None, value)]
        for element_index, item in elements:
            resolved.append(
                _resolve_known_access(
                    scope,
                    values,
                    declaration,
                    fallback,
                    item,
                    workspace=workspace,
                    planned_roots=planned_roots,
                    allow_existing_create=allow_existing_create,
                    element_index=element_index,
                    closure_cache=closure_cache,
                )
            )
    from shinobi.steps.schema import paths_overlap

    for index, left in enumerate(resolved):
        for right in resolved[index + 1 :]:
            if left.element_index is None and right.element_index is None:
                continue
            if left.field == right.field and left.address != right.address:
                raise DatasetAccessError(f"scope {scope.name!r} dataset addresses have colliding diagnostic labels {left.field!r}")
            if left.field == right.field:
                continue  # repeated table declarations for the same element
            if any(paths_overlap(a, b) for a in left.resources for b in right.resources):
                raise DatasetAccessError(f"scope {scope.name!r} dataset fields {left.field!r} and {right.field!r} have duplicate or overlapping closure resources")
    return tuple(resolved)


@dataclass(frozen=True)
class AccessDecision:
    dependencies: frozenset[str]
    reasons: dict[str, tuple[str, ...]]
    datasets: tuple[ResolvedDatasetAccess, ...]


@dataclass
class _AccessState:
    last_writer: tuple[str, str] | None = None
    readers_since_write: dict[str, str] = dc_field(default_factory=dict)


@dataclass
class _AccessTree:
    """Index canonical paths without comparing unrelated sibling trees."""

    state: _AccessState | None = None
    children: dict[str, _AccessTree] = dc_field(default_factory=dict)

    def resolve(self, path: Path) -> tuple[_AccessState, list[_AccessState]]:
        """Return this path's state and every existing overlapping state."""
        node = self
        overlapping = []
        for part in path.parts:
            if node.state is not None:
                overlapping.append(node.state)
            key = os.path.normcase(part)
            if key not in node.children:
                node.children[key] = _AccessTree()
            node = node.children[key]

        pending = [node]
        while pending:
            descendant = pending.pop()
            if descendant.state is not None:
                overlapping.append(descendant.state)
            pending.extend(descendant.children.values())
        if node.state is None:
            node.state = _AccessState()
        return node.state, overlapping


_PLANNING_FAMILIES = (LifecycleFamily.MSV2, LifecycleFamily.FITS)


class ResolvedAccessPlanner:
    """Incremental path+dataset hazard planner in an existing stable order."""

    def __init__(self, workspace: Path | None = None, *, track_order: bool = True) -> None:
        self._track_order = track_order
        self._workspace = (workspace or Path.cwd()).resolve()
        self._accesses = _AccessTree()
        self._planned_roots: dict[Path, tuple[Path, ...]] = {}
        # One planning pass only: execution/revalidation owns fresh planners.
        self._closure_cache: dict[tuple[Path, Path], DatasetClosure] = {}

    def order_after(
        self,
        name: str,
        scope: Any,
        values: dict[str, Any],
        *,
        unresolved_inputs: set[str] | frozenset[str] = frozenset(),
        resolved_path_accesses: list[tuple[Path, bool]] | None = None,
        allow_existing_create: bool = False,
        lifecycle_families: tuple[LifecycleFamily, ...] = _PLANNING_FAMILIES,
    ) -> AccessDecision:
        from shinobi.steps.schema import path_accesses

        # Planning can collect both contracts in order. Execution chooses one route.
        datasets = ()
        if LifecycleFamily.MSV2 in lifecycle_families:
            datasets = resolve_scope_dataset_accesses(
                scope,
                values,
                workspace=self._workspace,
                planned_roots=self._planned_roots,
                closure_cache=self._closure_cache,
                unresolved_inputs=unresolved_inputs,
                allow_existing_create=allow_existing_create,
            )
        if LifecycleFamily.FITS in lifecycle_families:
            from shinobi.fits_access import resolve_scope_fits_accesses

            datasets = (*datasets, *resolve_scope_fits_accesses(scope, values, workspace=self._workspace))
        generic = resolved_path_accesses if resolved_path_accesses is not None else path_accesses(scope, values, workspace=self._workspace)
        from shinobi.steps.schema import _resolved_product_patterns, product_pattern_issue

        for access in datasets:
            if access.mode is DatasetMode.READ:
                for source, pattern in _resolved_product_patterns(scope, values, workspace=self._workspace):
                    issue = product_pattern_issue(pattern, workspace=self._workspace, resources=set(access.resources))
                    if issue:
                        raise DatasetAccessError(
                            f"scope {scope.name!r} declares READ access for {access.field!r}, but its schema also declares a filesystem write: {source} {issue}"
                        )
        for access in datasets:
            if access.mode is DatasetMode.READ and any(
                writes and any(path == resource or path.is_relative_to(resource) for resource in access.resources) for path, writes in generic
            ):
                raise DatasetAccessError(f"scope {scope.name!r} declares READ access for {access.field!r}, but its schema also declares a filesystem write to the same dataset")
        for access in datasets:
            if access.mode is DatasetMode.CREATE and access.root is not None:
                self._planned_roots[access.root] = access.resources
        if not self._track_order:
            # Ownership needs the complete validated access set, but never
            # consumes scheduler edges. Avoid quadratic hazard bookkeeping
            # for that caller while preserving closure/CREATE validation.
            return AccessDecision(dependencies=frozenset(), reasons={}, datasets=datasets)
        declared_resources = {resource for access in datasets for resource in access.resources}
        accesses: list[tuple[Path, bool, str]] = []
        for access in datasets:
            label = _access_label(access)
            accesses.extend((resource, access.requires_exclusive, label) for resource in access.resources)
        for path, writes in generic:
            # The dataset declaration is authoritative for its closure and
            # descendants.  A generic access to a parent, however, covers
            # sibling resources too and must remain visible to the hazard
            # planner; symmetric overlap would incorrectly erase it.
            if any(path == resource or path.is_relative_to(resource) for resource in declared_resources):
                continue
            accesses.append((path, writes, str(path)))

        required: set[str] = set()
        reasons: dict[str, set[str]] = {}
        for path, writes, label in accesses:
            state, overlapping = self._accesses.resolve(path)
            for previous in overlapping:
                if writes and previous.readers_since_write:
                    for reader, previous_label in previous.readers_since_write.items():
                        if reader != name:
                            required.add(reader)
                            reasons.setdefault(reader, set()).add(f"write-after-read: {label or previous_label}")
                elif previous.last_writer is not None:
                    writer, previous_label = previous.last_writer
                    if writer != name:
                        required.add(writer)
                        hazard = "write-after-write" if writes else "read-after-write"
                        reasons.setdefault(writer, set()).add(f"{hazard}: {label or previous_label}")

            if writes:
                for item in [*overlapping, state]:
                    item.last_writer = (name, label)
                    item.readers_since_write = {}
            else:
                state.readers_since_write[name] = label

        return AccessDecision(
            dependencies=frozenset(required),
            reasons={parent: tuple(sorted(items)) for parent, items in sorted(reasons.items())},
            datasets=datasets,
        )


@dataclass(frozen=True)
class RecipeAccessPlan:
    """A graph augmented with deterministic access-hazard edges."""

    graph: Any
    accesses: dict[str, tuple[ResolvedDatasetAccess, ...]]
    reasons: dict[tuple[str, str], tuple[str, ...]]


def _validate_scatter_collisions(name: str, slices: list[list[tuple[Path, bool]]]) -> None:
    """Check equal and ancestor resources without pairing every reader slice.

    Two distinct owners suffice to witness a cross-slice conflict. Sorting
    path components puts parents before descendants; the stack retains only
    ancestors of the current group. The separate hazard planner is unchanged.
    """
    groups: dict[Path, tuple[set[int], set[int]]] = {}
    for owner, accesses in enumerate(slices):
        for path, writes in accesses:
            owners, writers = groups.setdefault(path, (set(), set()))
            if len(owners) < 2:
                owners.add(owner)
            if writes and len(writers) < 2:
                writers.add(owner)

    def conflict(writers: set[int], owners: set[int]) -> None:
        for left in sorted(writers):
            for right in sorted(owners):
                if left != right:
                    raise DatasetAccessError(
                        f"step {name!r} scatter slices {min(left, right)} and {max(left, right)} have overlapping filesystem resources where at least one writes"
                    )

    ancestors: list[tuple[Path, set[int], set[int]]] = []
    for path in sorted(groups, key=lambda item: item.parts):
        owners, writers = groups[path]
        while ancestors and not path.is_relative_to(ancestors[-1][0]):
            ancestors.pop()
        conflict(writers, owners)
        for _parent, parent_owners, parent_writers in ancestors:
            conflict(writers, parent_owners)
            conflict(parent_writers, owners)
        ancestors.append((path, owners, writers))


@annotation_cache()
def plan_recipe_accesses(
    recipe: Any,
    inputs: dict[str, Any] | BaseModel,
    *,
    workspace: Path | None = None,
    validated_steps: dict[int | tuple[int, ...], tuple[BaseModel, bool]] | None = None,
    validated_inputs: BaseModel | None = None,
    overwrite_steps: frozenset[str] = frozenset(),
) -> RecipeAccessPlan:
    """Resolve dataset contracts and add backward hazard edges before dispatch.

    Explicit wiring/``after`` edges determine the stable topological order.
    Otherwise-unordered access conflicts are then oriented backwards in that
    order, so the result is deterministic and cannot invent data lineage.
    Nested dataset recipes and mutating dataset scatter are refused. Bounded
    atomic MS readers are planned per slice under their declared graph node.
    """

    from pydantic_core import PydanticUndefined

    from shinobi.graph import RecipeGraph, build_graph
    from shinobi.ownership import _model_values
    from shinobi.steps.schema import Recipe, gathered_output_values, planned_output_values, static_wiring_values

    refuse_msv4_execution(recipe, error=DatasetAccessError)
    if recipe.dataset_accesses:
        raise DatasetAccessError(f"recipe {recipe.name!r} declares dataset access metadata; attach access to the atomic steps that touch the dataset")
    graph = build_graph(recipe)
    root = (workspace or Path.cwd()).resolve()
    if validated_inputs is not None:
        if not isinstance(validated_inputs, recipe.inputs_model):
            raise TypeError(f"validated_inputs must be an instance of {recipe.inputs_model.__name__}")
        validated = validated_inputs
    elif isinstance(inputs, recipe.inputs_model):
        validated = inputs
    else:
        validated = recipe.inputs_model(**inputs)
    recipe_inputs = _model_values(validated)
    outputs: dict[str, dict[str, Any]] = {}
    planner = ResolvedAccessPlanner(root)
    dependencies = [set(items) for items in graph.deps]
    accesses: dict[str, tuple[ResolvedDatasetAccess, ...]] = {}
    reasons: dict[tuple[str, str], tuple[str, ...]] = {}
    rank = {index: order for order, index in enumerate(graph.topological_indices())}
    by_name = {name: index for index, name in enumerate(graph.names)}

    for index in graph.topological_indices():
        ref = recipe.steps[index]
        if isinstance(ref.step, Recipe):
            if scope_tree_has_dataset_contract(ref.step):
                raise DatasetAccessError(f"step {ref.name!r} is a nested recipe with dataset contracts; flatten it before access planning")
        strict_scatter = ref.scatter is not None and scope_has_dataset_contract(ref.step)
        if strict_scatter:
            validate_dataset_scatter(ref.step)

        known, unresolved_fields = static_wiring_values(ref, recipe_inputs, outputs)
        from shinobi.steps.schema import validate_family_scatter_inputs

        validate_family_scatter_inputs(ref, known, unresolved_fields, error_type=DatasetAccessError)
        for field_name, model_field in ref.step.inputs_model.model_fields.items():
            if field_name not in known and field_name not in unresolved_fields and model_field.default is not PydanticUndefined:
                known[field_name] = model_field.default
        snapshot = (validated_steps or {}).get(id(ref))
        if ref.scatter is None and snapshot is not None and snapshot[1]:
            model = snapshot[0]
            known = _model_values(model)
        elif ref.scatter is None:
            # Execution reuses claim-time defaults even when runtime wiring
            # requires validation again. Planning must use those same values,
            # including defaults captured under nested scatter slices.
            if snapshot is not None:
                for name in type(snapshot[0]).model_fields:
                    if name not in known and name not in unresolved_fields:
                        known[name] = getattr(snapshot[0], name)
            try:
                model = ref.step.inputs_model(**known)
                known = _model_values(model)
                for name in unresolved_fields:
                    known.pop(name, None)
            except Exception:
                pass

        from shinobi.steps.schema import path_accesses

        def generic_paths(inputs, snapshots):
            if not isinstance(ref.step, Recipe):
                return path_accesses(ref.step, inputs, workspace=root)
            from shinobi.ownership import _resolved_leaf_inputs

            return [
                access
                for leaf, leaf_inputs, leaf_unresolved in _resolved_leaf_inputs(
                    ref.step, inputs, step_inputs={}, validated_steps=snapshots, unresolved_inputs=unresolved_fields, workspace=root
                )
                for access in path_accesses(leaf, leaf_inputs, workspace=root, unresolved_inputs=leaf_unresolved)
            ]

        resolved_generic = generic_paths(known, validated_steps) if isinstance(ref.step, Recipe) and ref.scatter is None else None
        slice_plans = []
        gathered_inputs = []
        if strict_scatter and (unresolved_fields or any(field not in known for field in ref.scatter.fields)):
            raise DatasetAccessError(f"step {ref.name!r} read-only dataset scatter requires concrete slice inputs before dispatch")
        if ref.scatter is not None and all(field in known for field in ref.scatter.fields):
            from shinobi.steps.dispatch import _build_scatter_slices
            from shinobi.steps.schema import _slice_descendants

            resolved_generic = []
            resources_by_slice = []
            for slice_index, inputs in enumerate(_build_scatter_slices(ref, known)):
                prior = (validated_steps or {}).get((id(ref), slice_index))
                try:
                    inputs = _model_values(prior[0] if prior is not None else ref.step.inputs_model(**inputs))
                except Exception as exc:
                    if strict_scatter:
                        raise DatasetAccessError(f"step {ref.name!r} scatter slice {slice_index} cannot be validated before dispatch") from exc
                for name in unresolved_fields:
                    inputs.pop(name, None)
                gathered_inputs.append(inputs)
                generic = generic_paths(inputs, _slice_descendants(validated_steps, id(ref), slice_index))
                resolved_generic.extend(generic)
                if strict_scatter:
                    decision = planner.order_after(
                        ref.name,
                        ref.step,
                        inputs,
                        unresolved_inputs=unresolved_fields,
                        resolved_path_accesses=generic,
                    )
                    resources = [*generic, *dataset_workspace_accesses(decision.datasets)]
                    resources_by_slice.append(resources)
                    slice_plans.append(decision)
        outputs_for_step = (
            gathered_output_values(ref.step, gathered_inputs, unresolved_inputs=unresolved_fields)
            if ref.scatter is not None
            else planned_output_values(ref.step, known, workspace=root, unresolved_inputs=unresolved_fields)
        )
        if strict_scatter:
            _validate_scatter_collisions(ref.name, resources_by_slice)
            parents = {parent for one in slice_plans for parent in one.dependencies}
            decision = AccessDecision(
                dependencies=frozenset(parents),
                reasons={parent: tuple(sorted({reason for one in slice_plans for reason in one.reasons.get(parent, ())})) for parent in parents},
                datasets=tuple(dict.fromkeys(access for one in slice_plans for access in one.datasets)),
            )
        else:
            decision = planner.order_after(
                ref.name,
                ref.step,
                {**known, **outputs_for_step},
                unresolved_inputs=unresolved_fields,
                allow_existing_create=ref.name in overwrite_steps,
                # Unsupported FITS scatter/nested recipe boundaries remain
                # graph-plannable through their already flattened generic
                # paths. A scalar annotation's scatter list is not one
                # authoritative FITS access; execution still refuses it.
                lifecycle_families=_PLANNING_FAMILIES if ref.scatter is None and not isinstance(ref.step, Recipe) else (LifecycleFamily.MSV2,),
                resolved_path_accesses=resolved_generic,
            )
        accesses[ref.name] = decision.datasets
        for parent in decision.dependencies:
            parent_index = by_name[parent]
            if rank[parent_index] >= rank[index]:
                raise DatasetAccessError(f"access ordering for {ref.name!r} would require non-backward dependency on {parent!r}")
            dependencies[index].add(parent_index)
            reasons[(ref.name, parent)] = decision.reasons[parent]
        outputs[ref.name] = outputs_for_step

    dependents = [set() for _ in graph.names]
    for child, parents in enumerate(dependencies):
        for parent in parents:
            dependents[parent].add(child)
    planned_graph = RecipeGraph(names=list(graph.names), deps=dependencies, dependents=dependents)
    return RecipeAccessPlan(graph=planned_graph, accesses=accesses, reasons=reasons)


def dataset_workspace_accesses(accesses: Iterable[ResolvedDatasetAccess]) -> list[tuple[Path, bool]]:
    """Flatten resolved closure identities for the ownership registry."""

    merged: dict[Path, bool] = {}
    for access in accesses:
        for resource in access.resources:
            merged[resource] = merged.get(resource, False) or access.requires_exclusive
    return list(merged.items())


__all__ = [
    "AccessDecision",
    "DatasetAccess",
    "DatasetAccessError",
    "DatasetColumns",
    "DatasetFallback",
    "DatasetMode",
    "DatasetSelection",
    "DatasetTable",
    "RecipeAccessPlan",
    "ResolvedAccessPlanner",
    "ResolvedDatasetAccess",
    "dataset_workspace_accesses",
    "plan_recipe_accesses",
    "resolve_scope_dataset_accesses",
    "scope_tree_has_dataset_contract",
]
