"""Shared structural traversal for Pydantic field annotations.

This module knows typing shapes, not what any annotation means.  Dataset
declarations and ordinary path fields both consume the same walk so support
for a container origin cannot drift between lifecycle guards and bind
discovery.
"""

from __future__ import annotations

import sys
import types
import typing
from collections.abc import Callable, Iterator, Mapping, Sequence, Set
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, is_dataclass
from functools import wraps
from typing import Annotated, Any, ParamSpec, TypeVar, Union, get_args, get_origin

from pydantic import BaseModel
from pydantic._internal._model_construction import unpack_lenient_weakvaluedict
from typing_extensions import NotRequired, ReadOnly, Required, TypeAliasType, get_type_hints, is_typeddict


@dataclass(frozen=True)
class AnnotationNode:
    """One unwrapped annotation encountered during a structural walk."""

    path: str
    annotation: Any
    metadata: tuple[Any, ...]
    leaf: bool


_discovery_cache: ContextVar[dict | None] = ContextVar("shinobi_annotation_discovery", default=None)
_Params = ParamSpec("_Params")
_Discovery = TypeVar("_Discovery", bound=dict | set)


@contextmanager
def annotation_cache():
    """Reuse schema discovery within one pass, never across revalidation."""
    if _discovery_cache.get() is not None:
        yield
        return
    token = _discovery_cache.set({})
    try:
        yield
    finally:
        _discovery_cache.reset(token)


def cached_model_discovery(function: Callable[_Params, _Discovery]) -> Callable[_Params, _Discovery]:
    """Cache a model's declaration mapping/set; give each caller its own copy."""

    @wraps(function)
    def cached(*args: _Params.args, **kwargs: _Params.kwargs) -> _Discovery:
        cache = _discovery_cache.get()
        if cache is None:
            return function(*args, **kwargs)
        key = (function, args, tuple(sorted(kwargs.items())))
        if key not in cache:
            cache[key] = function(*args, **kwargs)
        return cache[key].copy()

    return cached


def _origin_is(origin: Any, abstract: type) -> bool:
    return isinstance(origin, type) and issubclass(origin, abstract)


def _is_model(annotation: Any) -> bool:
    return isinstance(annotation, type) and issubclass(annotation, BaseModel)


_TYPE_ALIASES = (TypeAliasType, getattr(typing, "TypeAliasType", TypeAliasType))


def _model_annotation_namespace(model: type[BaseModel], outer: dict[str, Any] | None = None) -> dict[str, Any]:
    # Pydantic captures the trusted declaration-time locals for forward refs.
    saved = unpack_lenient_weakvaluedict(getattr(model, "__pydantic_parent_namespace__", None))
    return {**(outer or {}), **(saved or {}), **vars(model), model.__name__: model}


def _resolve_annotation(value: Any, module_name: str, namespace: dict[str, Any] | None) -> Any:
    module = sys.modules.get(module_name)
    if isinstance(value, (str, typing.ForwardRef)) and module is not None:
        holder = types.SimpleNamespace(__annotations__={"value": value})
        try:
            return get_type_hints(holder, globalns=vars(module), localns=namespace, include_extras=True)["value"]
        except (NameError, TypeError):
            pass
    return value


def _alias_value(alias: Any, namespace: dict[str, Any] | None) -> Any:
    try:
        value = alias.__value__
    except NameError:
        return alias
    return _resolve_annotation(value, alias.__module__, namespace)


def _structural_fields(annotation: Any, namespace: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(annotation, type):
        return {}
    if not (is_typeddict(annotation) or is_dataclass(annotation) or (issubclass(annotation, tuple) and hasattr(annotation, "_fields"))):
        return {}
    try:
        return get_type_hints(annotation, localns={**(namespace or {}), **vars(annotation)}, include_extras=True)
    except (NameError, TypeError):
        # Pydantic may have resolved local names in its own schema namespace.
        # Check the raw annotations too, and let the compiled walk cover those names.
        return getattr(annotation, "__annotations__", {})


def walk_annotation(
    annotation: Any,
    *,
    path: str = "",
    metadata: tuple[Any, ...] = (),
    descend_mappings: bool = True,
    descend_models: bool = True,
    declaration_shapes: bool = False,
    _namespace: dict[str, Any] | None = None,
    _ancestors: frozenset[Any] = frozenset(),
):
    """Yield nodes in one annotation, recursively and with qualified paths.

    The finite supported container set is mappings (values only), concrete
    and abstract sequences, concrete and abstract sets, tuples, and unions.
    ``[]`` qualifies sequence/set/tuple items and ``.*`` mapping values.
    Nested Pydantic models are optional because a model-valued field is not
    itself a directly usable path value, while declaration discovery does
    need to inspect its fields. Refusal checks can include mapping keys,
    aliases and other Pydantic-supported structural types without making those
    positions executable path shapes. An ancestor stack bounds recursion.
    """

    combined_metadata = list(metadata)
    while get_origin(annotation) is Annotated:
        annotation, *annotated_metadata = get_args(annotation)
        combined_metadata.extend(annotated_metadata)

    origin = get_origin(annotation)
    args = get_args(annotation)
    children: list[tuple[Any, str, tuple[Any, ...], frozenset[Any]]] = []
    base = origin if origin is not None else annotation
    if declaration_shapes and isinstance(base, _TYPE_ALIASES):
        if base not in _ancestors:
            ancestors = _ancestors | {base}
            children.extend((arg, path, (), ancestors) for arg in (_alias_value(base, _namespace), *args))
    elif declaration_shapes and isinstance(annotation, TypeVar) and annotation not in _ancestors:
        ancestors = _ancestors | {annotation}
        for arg in (annotation.__bound__, *annotation.__constraints__, getattr(annotation, "__default__", None)):
            if arg is not None:
                children.append((_resolve_annotation(arg, annotation.__module__, _namespace), path, (), ancestors))
    elif origin is Union or origin is types.UnionType or (declaration_shapes and origin in (Required, NotRequired, ReadOnly)):
        children.extend((arg, path, (), _ancestors) for arg in args)
    elif descend_mappings and _origin_is(origin, Mapping):
        if len(args) == 2:
            if declaration_shapes:
                children.append((args[0], f"{path}.<key>", (), _ancestors))
            children.append((args[1], f"{path}.*", (), _ancestors))
    elif origin is tuple:
        children.extend((arg, f"{path}[]", (), _ancestors) for arg in args if arg is not Ellipsis)
    elif _origin_is(origin, Sequence) or _origin_is(origin, Set):
        if args:
            children.append((args[0], f"{path}[]", (), _ancestors))
    elif descend_models and _is_model(annotation) and annotation not in _ancestors:
        nested_ancestors = _ancestors | {annotation}
        if declaration_shapes:
            _namespace = _model_annotation_namespace(annotation, _namespace)
        children.extend(
            (
                field.annotation,
                f"{path}.{name}" if path else name,
                tuple(field.metadata),
                nested_ancestors,
            )
            for name, field in annotation.model_fields.items()
        )
    elif declaration_shapes and origin not in (typing.Literal, typing.ClassVar):
        fields = _structural_fields(base, _namespace) if isinstance(base, type) and base not in _ancestors else {}
        ancestors = _ancestors | {base} if fields else _ancestors
        children.extend((value, f"{path}.{name}" if path else name, (), ancestors) for name, value in fields.items())
        children.extend((arg, path, (), ancestors) for arg in args if arg is not Ellipsis)
        if isinstance(annotation, list):
            children.extend((arg, path, (), ancestors) for arg in annotation)

    yield AnnotationNode(path=path, annotation=annotation, metadata=tuple(combined_metadata), leaf=not children)
    for child, child_path, child_metadata, child_ancestors in children:
        yield from walk_annotation(
            child,
            path=child_path,
            metadata=child_metadata,
            descend_mappings=descend_mappings,
            descend_models=descend_models,
            declaration_shapes=declaration_shapes,
            _namespace=_namespace,
            _ancestors=child_ancestors,
        )


def walk_model_annotations(model: type[BaseModel], *, declaration_shapes: bool = False):
    """Yield the fully qualified annotation walk for every model field."""

    ancestors = frozenset({model})
    namespace = _model_annotation_namespace(model) if declaration_shapes else None
    for name, field in model.model_fields.items():
        yield from walk_annotation(field.annotation, path=name, metadata=tuple(field.metadata), declaration_shapes=declaration_shapes, _namespace=namespace, _ancestors=ancestors)


def walk_core_schema(schema: Any, *, path: str, include_serialization: bool = False) -> Iterator[tuple[str, dict[str, Any]]]:
    """Walk compiled Pydantic schemas without inspecting arbitrary defaults.

    Field names and discriminator tags remain distinct from schema keywords.
    A caller can include serialization schemas to find type declarations
    even when a custom validator owns the validation path.
    """
    pending = [(path, schema)]
    seen: set[int] = set()
    while pending:
        path, node = pending.pop()
        if not isinstance(node, (dict, list, tuple)) or id(node) in seen:
            continue
        seen.add(id(node))
        if not isinstance(node, dict):
            pending.extend((path, child) for child in node)
            continue
        yield path, node
        for key, child in node.items():
            if key in {"metadata", "default"} or (key == "serialization" and not include_serialization):
                continue
            if key == "fields" and isinstance(child, dict):
                pending.extend((f"{path}.{name}", field) for name, field in child.items())
            elif key == "choices" and isinstance(child, dict):
                pending.extend((f"{path}[{tag!r}]", branch) for tag, branch in child.items())
            else:
                pending.append((path, child))


__all__ = ["AnnotationNode", "annotation_cache", "cached_model_discovery", "walk_annotation", "walk_core_schema", "walk_model_annotations"]
