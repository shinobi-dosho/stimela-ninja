"""Turn an arbitrary pydantic model's fields into `click.Option`s at
runtime.

Not tied to `Cab`/`Recipe`/`Scope`: `build_options` only needs
`model.model_fields`, so it works for any pydantic `BaseModel` -- e.g.
`stimela-ninja run <target>` uses it for a Cab/Recipe/StepRef's `inputs_model`
(see `shinobi.cli`), and a downstream project's own CLI can reuse it the
same way for an unrelated config schema's `inputs_model` (e.g.
`shinobi.loaders.worker_schema.ConfigSchema`) instead of writing a second
click-option-builder.

A nested `BaseModel` field (a config *group*, as
`shinobi.loaders.worker_schema` produces for e.g. `obsinfo.plotelev.enable`
-- never seen in a cult-cargo cab's flat `inputs_model`, so this is a pure
extension, not a behaviour change for existing callers) is recursed into
and flattened to a single dotted-by-underscore option
(`--obsinfo-plotelev-enable`). `unflatten_kwargs` is the inverse: turn
`build_options`'s flat kwargs back into the nested dict
`model(**nested)` expects.

The other half of this module is `LazyGroup`, which has nothing to do with
pydantic: a `click.Group` whose subcommands are built when they are
invoked. See its own docstring for what it adds to click's published
recipe and why.
"""

from __future__ import annotations

import collections.abc
import copy
import importlib
import types
from collections.abc import Callable
from dataclasses import dataclass
from gettext import gettext
from pathlib import Path
from typing import Annotated, Any, Literal, Sequence, Union, get_args, get_origin

import click
from pydantic import BaseModel
from pydantic.fields import FieldInfo
from pydantic_core import PydanticUndefined

from shinobi._input_schema import validate_input_model
from shinobi.steps.schema import ParamMeta, _unwrap_annotation


def is_list(annotation) -> bool:
    """Check whether a type annotation names a list/tuple type.

    Args:
        annotation: A type annotation, possibly wrapped in `Optional`/`Union`.

    Returns:
        True if the annotation is `list`/`tuple`, or if *every* non-`None`
        arm of a `Union` is. A union that admits both a scalar and a list
        (`str | list[str]` -- a schema field taking either "one value" or
        "one per cycle") is **not** a list option: `multiple=True` would
        make click demand an iterable default and reject the scalar one the
        schema declares, so the field would be unusable from the CLI
        entirely. The scalar arm is the one a flag can express; the list
        form stays available in the config file.
    """
    origin = get_origin(annotation)
    if origin is Union or origin is types.UnionType:
        arms = [arg for arg in get_args(annotation) if arg is not type(None)]
        return bool(arms) and all(is_list(arg) for arg in arms)
    return origin in (list, tuple)


def _is_model_mapping(annotation) -> bool:
    """Whether an annotation is a mapping *to* sub-models -- what
    `worker_schema`'s `_each` groups produce (`dict[str, SubModel]`).

    Such a field has no flag form at all: its keys come from the config, so
    there is no fixed set of names to build options from, and treating it
    as a leaf would emit a `--<name> TEXT` option that cannot accept what
    the field holds. `iter_leaf_fields` skips it instead.

    `Annotated` is unwrapped explicitly: a `_key_pattern` group's annotation
    is `Annotated[dict[str, Sub], BeforeValidator(...)]`, and while pydantic
    currently strips that metadata off `FieldInfo.annotation`, nothing here
    should depend on it continuing to. Stripping it re-flattens what it
    wrapped -- `_unwrap_annotation` stops at an outer `Annotated` (its
    origin is not a union), so `Annotated[dict[str, Sub] | None, ...]`
    would otherwise arrive as a single leaf that is not a `dict`.
    """
    pending = _unwrap_annotation(annotation)
    while pending:
        arg = pending.pop()
        if get_origin(arg) is Annotated:
            pending.extend(_unwrap_annotation(get_args(arg)[0]))
        elif get_origin(arg) is dict and any(isinstance(a, type) and issubclass(a, BaseModel) for a in get_args(arg)):
            return True
    return False


def _is_mapping(annotation) -> bool:
    """Whether every non-`None` value leaf of an annotation is a dict.

    Like a mapping to sub-models, a `dict[str, Any]` (or a list of them) has
    no flag form: a `--<name> TEXT` option would hand the model a string it
    must reject. A union that also admits a scalar keeps its flag, as
    `is_list` does.
    """
    arms = [arg for arg in _unwrap_annotation(annotation) if arg is not type(None)]
    return bool(arms) and all(arg is dict or get_origin(arg) in (dict, collections.abc.Mapping) for arg in arms)


def _submodel(annotation) -> type[BaseModel] | None:
    """The `BaseModel` subclass an annotation names -- itself, or (for
    symmetry with leaf fields, though `worker_schema` never wraps a group
    field this way) inside an `Optional`/`Union` -- or `None` if it isn't
    one.
    """
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return annotation
    origin = get_origin(annotation)
    if origin is Union or origin is types.UnionType:
        for arg in get_args(annotation):
            if isinstance(arg, type) and issubclass(arg, BaseModel):
                return arg
    return None


def _is_path_annotation(annotation) -> bool:
    return any(isinstance(leaf, type) and issubclass(leaf, Path) for leaf in _unwrap_annotation(annotation))


def _literal_choices(annotation) -> tuple[Any, ...] | None:
    """The allowed values of a `typing.Literal` named by `annotation`
    (unwrapping `Optional`/`Union`), or `None` if it names no `Literal`. A
    cab's `choices:` key narrows the field's annotation to
    `Literal[*choices]` (see `loaders._modelgen.narrow_choices`), so this is
    how `click_type` recovers those values to build a `click.Choice`.
    """
    origin = get_origin(annotation)
    if origin is Literal:
        return get_args(annotation)
    if origin is Union or origin is types.UnionType:
        for arg in get_args(annotation):
            found = _literal_choices(arg)
            if found is not None:
                return found
    return None


class _TypedChoice(click.Choice):
    """A `click.Choice` that matches on a choice's string form but returns
    the value as declared.

    Choices reach click as text either way, so the set click matches against
    has to be strings. Returning that string is what breaks a non-string
    choice: the field's own annotation is `Literal[1, 2]` (see
    `loaders._modelgen.narrow_choices`), and pydantic rejects `"2"` for it,
    so `--n 2` would fail validation for a value the schema declares legal.
    Mapping the matched text back to the declared value keeps the CLI and
    the model agreeing on the type. Defaults are converted too, hence the
    `str()` on the way in.
    """

    def __init__(self, choices: Sequence[Any]):
        self._declared = {str(choice): choice for choice in choices}
        super().__init__(list(self._declared))

    def convert(self, value, param, ctx):
        return self._declared[super().convert(str(value), param, ctx)]


def click_type(annotation, is_path: bool, choices: tuple[Any, ...] | None = None):
    """Pick the `click` parameter type for a field's annotation.

    Args:
        annotation: The field's type annotation.
        is_path: Whether the annotation is path-like (as determined by
            `_is_path_annotation`); takes priority over the leaf type.
        choices: Explicit choices carried by `ParamMeta`; when present, these
            take precedence over choices inferred from a `Literal` annotation.

    Returns:
        A `click.Path()` if `is_path`; a `click.Choice` if explicit `choices`
        are supplied or the annotation is a `typing.Literal` (a cab's
        `choices:` -- so an out-of-set value is rejected by click itself,
        with the allowed values listed in `--help` and the error); otherwise
        the `click` type matching the annotation's leaf type (`click.STRING`
        as fallback). Choices are matched on the command line by their
        string form but handed back as the values that were declared (see
        `_TypedChoice`).
    """
    if is_path:
        return click.Path()
    choices = choices or _literal_choices(annotation)
    if choices is not None:
        return _TypedChoice(choices)
    scalars = [leaf for leaf in _unwrap_annotation(annotation) if leaf in (int, float, bool, str)]
    # A union of *different* scalar types is a string option. Taking the
    # first arm instead would reject every value the others admit -- an
    # `int | str` interval ("8" timeslots or "inf") became an INT option
    # that refused 'inf', which is the schema's own default. click has no
    # union type, and the model still validates and coerces whatever
    # arrives, so the widest arm is the right one to accept at the CLI.
    if len(set(scalars)) > 1:
        return click.STRING
    if scalars:
        return {int: click.INT, float: click.FLOAT, bool: click.BOOL, str: click.STRING}[scalars[0]]
    return click.STRING


def option_flag(field_name: str) -> str:
    """Build a `--flag-name` click option string from a flat field name.

    Args:
        field_name: Flat, underscore-joined field name (e.g. `"foo_bar"`).

    Returns:
        The corresponding `--foo-bar` flag string.
    """
    # ONLY a straight "_" -> "-" replace: click derives the callback kwarg
    # name from this flag string, and it must round-trip back to the exact
    # flat name used here and in unflatten_kwargs.
    return "--" + field_name.replace("_", "-")


def bool_option_flag(field_name: str) -> str:
    """`--flag/--no-flag` form, so a boolean field defaulting `True` can
    still be explicitly set `False` from the CLI -- a bare `is_flag=True`
    option (the plain `option_flag` form) can only ever turn a flag *on*,
    never override a `True` default back to `False`. Click infers the same
    callback kwarg name from the primary (`--flag`) branch, so this still
    round-trips to `field_name` exactly like `option_flag`.
    """
    flag = field_name.replace("_", "-")
    return f"--{flag}/--no-{flag}"


def iter_leaf_fields(model: type[BaseModel], *, _prefix: str = "", _path: tuple[str, ...] = ()) -> list[tuple[str, tuple[str, ...], FieldInfo]]:
    """`(flat_name, path, field)` for every leaf (non-`BaseModel`) field in
    `model`, recursing into nested `BaseModel` fields and flattening names
    with `_` -- e.g. `obsinfo.plotelev.enable` yields flat_name
    `"obsinfo_plotelev_enable"`, path `("obsinfo", "plotelev", "enable")`.
    A model with no nested `BaseModel` fields (every cult-cargo cab's
    `inputs_model`) yields exactly what a flat single-level walk would.

    Mapping fields -- `worker_schema`'s `_each` groups (see
    `_is_model_mapping`) and plain dicts (see `_is_mapping`) -- are
    skipped. They are configurable from a config or inputs file only,
    never from a flag.
    """
    result: list[tuple[str, tuple[str, ...], FieldInfo]] = []
    for name, field in model.model_fields.items():
        if _is_model_mapping(field.annotation) or _is_mapping(field.annotation):
            continue
        sub = _submodel(field.annotation)
        if sub is not None:
            result.extend(iter_leaf_fields(sub, _prefix=f"{_prefix}{name}_", _path=(*_path, name)))
        else:
            result.append((f"{_prefix}{name}", (*_path, name), field))
    return result


def build_options(model: type[BaseModel], *, enforce_required: bool = True) -> list[click.Option]:
    """Turn a pydantic model's (possibly nested) fields into click options.

    Args:
        model: A pydantic `BaseModel` subclass; nested `BaseModel` fields are
            flattened via `iter_leaf_fields`.
        enforce_required: Whether click itself demands required fields.
            False when another source, such as an inputs file, may supply
            them; `--help` still marks them and `resolve_inputs` checks the
            merged values.

    Returns:
        A list of `click.Option` instances, one per leaf field. Boolean
        fields become `--flag/--no-flag` options; list/tuple fields become
        `multiple=True` options; a field's declared `choices` become a
        `click.Choice`; and a field declaring an `abbreviation` (a cab's
        `abbreviation:` key, or a pystep's `ParamMeta.abbreviation`) also
        gets a `-<abbrev>` short alias. Both keys are read through
        `_field_meta`, so the YAML and Python spellings are equivalent.
        click always derives the callback kwarg name from the long flag, so
        the short alias never affects the round-trip to `flat_name`.
    """
    validate_input_model(model)
    options = []
    for flat_name, _path, field in iter_leaf_fields(model):
        required = field.is_required()
        default = None if field.default is PydanticUndefined else field.default
        help_text = field.description
        if required and not enforce_required:
            help_text = f"{help_text}  [required]" if help_text else "[required]"
        kwargs: dict = {"required": required and enforce_required, "help": help_text}
        leaves = _unwrap_annotation(field.annotation)
        field_is_list = is_list(field.annotation)
        if bool in leaves and not field_is_list:
            kwargs.update(is_flag=True, default=bool(default))
            flag = bool_option_flag(flat_name)
        else:
            if default is not None:
                kwargs["default"] = default
            kwargs["type"] = click_type(
                field.annotation,
                _is_path_annotation(field.annotation),
                _field_choices(field),
            )
            if field_is_list:
                kwargs["multiple"] = True
            flag = option_flag(flat_name)
        options.append(click.Option([flag, *_abbreviation_opts(field)], **kwargs))
    return options


def _field_meta(field: FieldInfo, key: str) -> Any:
    """Read one CLI-facing key off a field's metadata.

    Two spellings reach here and both have to work. The loaders write a cab's
    keys flat onto `json_schema_extra` (`{"abbreviation": "j"}`), while a
    Python-authored model carries a whole `ParamMeta` under a `param_meta`
    key so the object survives the generated-model boundary -- as a live
    instance, or as its dict form once a schema has been serialized. Reading
    every key through here is what keeps the two declarations equivalent: a
    pystep's `ParamMeta(abbreviation=...)` has to mean what the same key
    means in a YAML cab, not be silently dropped.
    """
    extra = field.json_schema_extra
    if not isinstance(extra, dict):
        return None
    metadata = extra.get("param_meta")
    if isinstance(metadata, ParamMeta):
        value = getattr(metadata, key, None)
    elif isinstance(metadata, dict):
        value = metadata.get(key)
    else:
        value = None
    return value or extra.get(key)


def _field_choices(field: FieldInfo) -> tuple[Any, ...] | None:
    """The choices a field declares (see `_field_meta`), or `None`."""
    choices = _field_meta(field, "choices")
    return tuple(choices) if choices else None


def _abbreviation_opts(field: FieldInfo) -> list[str]:
    """`["-<abbrev>"]` if `field` declares an `abbreviation` (a cab's
    `abbreviation:` key or a pystep's `ParamMeta.abbreviation` -- see
    `_field_meta`), else `[]`. A secondary short-option alias for the
    field's long flag; multi-character
    single-dash names (`-as`, `-sublist`) are fine -- click matches the
    whole token, only rejecting glued forms like `-asVALUE`.
    """
    abbreviation = _field_meta(field, "abbreviation")
    return [f"-{abbreviation}"] if abbreviation else []


def unflatten_kwargs(model: type[BaseModel], flat_kwargs: dict[str, Any]) -> dict[str, Any]:
    """The inverse of `build_options`' flattening: turn flat
    `--parent-child`-style kwargs back into the nested dict
    `model(**nested)` expects (pydantic coerces a plain nested dict into
    its submodel automatically). A key absent, `None`, or an empty tuple
    in `flat_kwargs` (the user didn't pass that option) is omitted
    entirely, so the model's/submodel's own default applies instead of an
    explicit `None`.
    """
    nested: dict[str, Any] = {}
    for flat_name, path, _field in iter_leaf_fields(model):
        value = flat_kwargs.get(flat_name)
        # click renders every list/tuple field as a `multiple=True` option,
        # which defaults to `()` when unset; treat that empty tuple like an
        # absent option so an optional non-list field (e.g. `Tuple[int, int]`
        # or `Union[str, Tuple[str, float]]`) falls back to its own default
        # instead of being handed an invalid `()`.
        if value is None or value == ():
            continue
        node = nested
        for part in path[:-1]:
            node = node.setdefault(part, {})
        node[path[-1]] = flat_kwargs[flat_name]
    return nested


def input_files_argument() -> click.Argument:
    """Positional YAML files that supply a target's inputs.

    A positional argument reserves no option spelling, so no target loses a
    parameter name to it. Its own name cannot collide with a target field
    either: Pydantic field names never start with an underscore.
    """
    return click.Argument(["_input_files"], nargs=-1, type=click.Path(exists=True, dir_okay=False), metavar="[INPUTS.yaml]...")


def resolve_inputs(model: type[BaseModel], files: Sequence[str], flags: dict[str, Any], *, base: dict[str, Any] | None = None) -> dict[str, Any]:
    """A target's nested inputs: `base`, then each file in order, then flags.

    Dicts merge key by key and anything else is replaced, so a later file
    or a flag overrides one value without restating its group. Only flags
    given on the command line count: click's defaults are the model's own,
    and a defaulted boolean flag would otherwise override every file.
    Unknown file keys and missing required inputs are usage errors, since
    a misspelt key would otherwise be dropped by the model silently.

    As before files existed, an absent required boolean flag means False,
    and a required group whose fields all have defaults takes them.
    """
    import yaml
    from click.core import ParameterSource

    from shinobi.loaders._modelgen import deep_merge

    values = _rekey(model, dict(base or {}))
    for path in files:
        try:
            with open(path, encoding="utf-8") as stream:
                data = yaml.safe_load(stream) or {}
        except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
            raise click.UsageError(f"cannot read inputs file {path}: {exc}") from None
        if not isinstance(data, dict):
            raise click.UsageError(f"inputs file {path} must map input names to values")
        unknown: list[str] = []
        data = _rekey(model, data, unknown=unknown)
        if unknown:
            raise click.UsageError(f"inputs file {path} sets unknown inputs: {', '.join(unknown)}")
        values = deep_merge(values, data)
    ctx = click.get_current_context()
    given = {name: value for name, value in flags.items() if ctx.get_parameter_source(name) in (ParameterSource.COMMANDLINE, ParameterSource.ENVIRONMENT)}
    # Completion fills in place; never touch a StepRef's own params.
    values = copy.deepcopy(deep_merge(values, unflatten_kwargs(model, given)))
    if missing := _complete_inputs(model, values):
        flagged = {path: option_flag(flat_name) for flat_name, path, _field in iter_leaf_fields(model)}
        names = [flagged.get(path, f"{label} (inputs file only)") for path, label in missing]
        raise click.UsageError(f"missing required inputs: {', '.join(names)}")
    return _rekey(model, values, outward=True)


# Inputs are merged and completed keyed by field name, whichever key a file
# used, so an alias and its field name are one input. `_rekey` translates in
# (accepted key -> field name, recording unknown keys) and back out (field
# name -> the key the model validates by).


def _validates_by_name(model: type[BaseModel]) -> bool:
    config = model.model_config
    return bool(config.get("validate_by_name") or config.get("populate_by_name"))


def _field_aliases(model: type[BaseModel], field: FieldInfo) -> tuple[list[str], bool]:
    """The flat keys an alias lets a file use for `field`, and whether the
    field declares any alias at all (a nested `AliasPath` has no flat key)."""
    from pydantic import AliasChoices, AliasPath

    alias = field.validation_alias if field.validation_alias is not None else field.alias
    if alias is None:
        return [], False
    if model.model_config.get("validate_by_alias") is False:
        return [], True
    choices = alias.choices if isinstance(alias, AliasChoices) else [alias]
    keys = []
    for choice in choices:
        if isinstance(choice, AliasPath):
            choice = choice.path[0] if len(choice.path) == 1 else None
        if isinstance(choice, str):
            keys.append(choice)
    return keys, True


def _input_keys(model: type[BaseModel]) -> dict[str, str]:
    """Each key `model` validates by, mapped to its field name."""
    keys: dict[str, str] = {}
    by_name = _validates_by_name(model)
    for name, field in model.model_fields.items():
        aliases, aliased = _field_aliases(model, field)
        for alias in aliases:
            keys.setdefault(alias, name)
        if by_name or not aliased:
            keys.setdefault(name, name)
    return keys


def _input_key(model: type[BaseModel], name: str) -> str:
    """The key `model` validates field `name` by: the name, unless only an
    alias is accepted."""
    aliases, aliased = _field_aliases(model, model.model_fields[name])
    if aliased and aliases and not _validates_by_name(model):
        return aliases[0]
    return name


def _rekey(model: type[BaseModel], values: dict[str, Any], prefix: str = "", unknown: list[str] | None = None, *, outward: bool = False) -> dict[str, Any]:
    """`values` with its keys, and those of every model nested in it,
    translated to field names (or back out, with `outward`).

    A key that names no field is kept as given and, unless the model allows
    extra fields, recorded in `unknown`. Declared fields are translated and
    checked either way, so `extra="allow"` admits extra keys at its own level
    without hiding a typo inside one of its groups.
    """
    lookup = {name: name for name in model.model_fields} if outward else _input_keys(model)
    allow_extra = model.model_config.get("extra") == "allow"
    result: dict[str, Any] = {}
    for key, value in values.items():
        name = lookup.get(key)
        if name is None:
            if not allow_extra and unknown is not None:
                unknown.append(f"{prefix}{key}")
            result[key] = value
            continue
        new_key = _input_key(model, name) if outward else name
        result[new_key] = _rekey_value(model.model_fields[name].annotation, value, f"{prefix}{key}", unknown, outward=outward)
    return result


def _rekey_value(annotation, value: Any, label: str, unknown: list[str] | None, *, outward: bool) -> Any:
    """`_rekey` for one field value: a model, a mapping to models, or a
    list of either, as the annotation types it."""
    if isinstance(value, list):
        return [_rekey_value(annotation, item, f"{label}[{index}]", unknown, outward=outward) for index, item in enumerate(value)]
    if not isinstance(value, dict):
        return value
    arms = _arms(annotation)
    if sub := _choose_model(arms, value, outward=outward):
        return _rekey(sub, value, f"{label}.", unknown, outward=outward)
    for arm in arms:
        if get_origin(arm) in (dict, collections.abc.Mapping) and get_args(arm):
            item_annotation = get_args(arm)[-1]
            return {key: _rekey_value(item_annotation, item, f"{label}.{key}", unknown, outward=outward) for key, item in value.items()}
    return value


def _arms(annotation) -> list[Any]:
    """An annotation's value leaves, with `Annotated` stripped throughout."""
    arms, pending = [], _unwrap_annotation(annotation)
    while pending:
        arm = pending.pop(0)
        if get_origin(arm) is Annotated:
            pending.extend(_unwrap_annotation(get_args(arm)[0]))
        else:
            arms.append(arm)
    return arms


def _choose_model(arms: list[Any], value: dict[str, Any], *, outward: bool = True) -> type[BaseModel] | None:
    """The model arm a mapping value belongs to.

    In a union of models, that is the arm under which the fewest keys are
    unknown (the first on a tie): a discriminated `First | Second` value
    selecting `Second` names fields that `First` lacks. Pydantic still
    validates the choice itself.
    """
    models = [arm for arm in arms if isinstance(arm, type) and issubclass(arm, BaseModel)]
    if len(models) <= 1:
        return models[0] if models else None

    def misses(sub: type[BaseModel]) -> int:
        found: list[str] = []
        _rekey(sub, value, unknown=found, outward=outward)
        return len(found)

    return min(models, key=misses)


def _complete_inputs(model: type[BaseModel], values: dict[str, Any], prefix: str = "", path: tuple[str, ...] = ()) -> list[tuple[tuple[str, ...], str]]:
    """Fill what click's defaults used to supply, and name what is missing.

    An absent required plain boolean becomes False, as its unset flag did;
    an absent required group whose fields all default becomes `{}`. A
    group typed as a union of models is completed under the arm its value
    selects; an absent one is not guessed. Returns the field-name path and
    input-key label of each required field still absent.
    """
    missing = []
    for name, field in model.model_fields.items():
        key = _input_key(model, name)
        arms = _arms(field.annotation)
        models = [arm for arm in arms if isinstance(arm, type) and issubclass(arm, BaseModel)]
        if name in values:
            if models and isinstance(values[name], dict) and (sub := _choose_model(arms, values[name])):
                missing.extend(_complete_inputs(sub, values[name], f"{prefix}{key}.", (*path, name)))
        elif not field.is_required():
            continue
        elif len(models) == 1:
            group: dict[str, Any] = {}
            if inner := _complete_inputs(models[0], group, f"{prefix}{key}.", (*path, name)):
                missing.extend(inner)
            else:
                values[name] = group
        elif not models and _unwrap_annotation(field.annotation) == [bool] and not is_list(field.annotation):
            values[name] = False
        else:
            missing.append(((*path, name), f"{prefix}{key}"))
    return missing


# ---------------------------------------------------------------------------
# Lazily-built subcommands
# ---------------------------------------------------------------------------
#
# A CLI whose subcommands are expensive to *create* -- not to run -- pays that
# cost on every invocation, including ones that never touch them. `stimela-ninja
# status` should not build `stimela-ninja run`'s target options; caracal's `run
# --remote-status` reads a JSON handle and makes one ssh call, and was paying
# ~3s to import 19 worker schemas and their cab libraries first.
#
# This is click's documented recipe
# (https://click.palletsprojects.com/en/stable/complex/) plus three things it
# does not cover; each is marked below.


@dataclass(frozen=True)
class LazySubcommand:
    """A subcommand to build on first use.

    Attributes:
        factory: Called with no arguments to produce the `click.Command`.
        short_help: One-line description for the parent group's `--help`.
            Supplied here so listing the commands does not have to build
            them; when empty, the group falls back to building the command
            and asking it, which is correct but costs what laziness saved.
    """

    factory: Callable[[], click.Command]
    short_help: str = ""


#: What a lazy subcommand may be declared as: a `LazySubcommand`, a bare
#: factory, or click's own `"module.attr"` / `"module:attr"` import path.
#: Declared after `LazySubcommand` because a union alias is evaluated when
#: it is assigned, `from __future__ import annotations` notwithstanding.
LazySpec = LazySubcommand | Callable[[], click.Command] | str


class LazyGroup(click.Group):
    """A `click.Group` that builds a subcommand when it is needed.

    Three things here are not in click's published recipe, each because a
    real CLI hit it:

    - **Factories.** The recipe maps a name to the import path of an
      existing `click.Command`. A command that is *constructed* -- from a
      schema, a plugin manifest, a generated model -- has no such object to
      point at, so a declaration may be any zero-argument callable.
    - **Help that builds nothing.** `click.Group.format_commands` asks
      every command for a short help string, so a group's own `--help`
      builds all of them -- the recipe says as much in passing. A
      `LazySubcommand` may declare `short_help` instead.
    - **A deferred mapping.** Discovering the *names* can itself cost
      something, and a group is constructed on every invocation, so
      `lazy_subcommands` may be a callable.

    Loaded commands are cached per name. The recipe reloads on each
    `get_command`, which is invisible when the target is a module-level
    object (the module import is cached) and is not when a factory does
    real work -- `format_commands` followed by an invocation would build
    twice.

    Args:
        lazy_subcommands: Command name -> `LazySpec`, or a zero-argument
            callable returning that mapping. Pass the callable when
            *discovering* the names costs something -- caracal scans 19
            YAML headers for its worker commands, which is cheap next to
            building them and not next to doing nothing. It is called at
            most once.
            Eagerly registered commands (`@group.command()`, `add_command`)
            keep working alongside these and take precedence on a name
            clash, so a lazy entry can be overridden without unregistering
            it.
    """

    def __init__(
        self,
        *args,
        lazy_subcommands: dict[str, LazySpec] | Callable[[], dict[str, LazySpec]] | None = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self._specs_source = lazy_subcommands
        self._specs: dict[str, LazySpec] | None = None
        self._loaded: dict[str, click.Command] = {}

    @property
    def lazy_subcommands(self) -> dict[str, LazySpec]:
        """The declarations, resolving the callable form on first access."""
        if self._specs is None:
            source = self._specs_source
            self._specs = dict(source() if callable(source) else (source or {}))
        return self._specs

    def list_commands(self, ctx: click.Context) -> list[str]:
        # A sorted union rather than the recipe's `base + lazy`: with both
        # kinds present that concatenation lists eager commands first and
        # only sorts within each half, so `caracal cache` would sort after
        # `caracal transform`.
        return sorted({*super().list_commands(ctx), *self.lazy_subcommands})

    def get_command(self, ctx: click.Context, cmd_name: str) -> click.Command | None:
        # Eager first: an explicitly registered command is the more
        # specific declaration, and this is what lets one shadow a lazy
        # entry rather than racing it.
        command = super().get_command(ctx, cmd_name)
        if command is not None:
            return command
        if cmd_name not in self.lazy_subcommands:
            return None
        if cmd_name not in self._loaded:
            self._loaded[cmd_name] = self._lazy_load(cmd_name)
        return self._loaded[cmd_name]

    def _lazy_load(self, cmd_name: str) -> click.Command:
        """Resolve one declaration into a real command.

        Raises:
            ValueError: If the declaration does not produce a
                `click.Command` -- the same failure the published recipe
                guards, and worth keeping: the alternative is click
                reporting something unhelpful much later.
        """
        spec = self.lazy_subcommands[cmd_name]
        source = spec

        if isinstance(spec, LazySubcommand):
            command = spec.factory()
        elif callable(spec):
            command = spec()
        else:
            command = _import_command(spec)

        if not isinstance(command, click.Command):
            raise ValueError(f"lazy loading of {cmd_name!r} from {source!r} returned a non-command object: {command!r}")
        return command

    def format_commands(self, ctx: click.Context, formatter: click.HelpFormatter) -> None:
        """Render the command list, building only what has no declared
        `short_help`.

        Mirrors `click.Group.format_commands`; the difference is the source
        of each row's help text.
        """
        rows: list[tuple[str, str]] = []
        names = self.list_commands(ctx)
        if not names:
            return
        limit = formatter.width - 6 - max(len(name) for name in names)

        for name in names:
            declared = self.lazy_subcommands.get(name)
            if isinstance(declared, LazySubcommand) and declared.short_help and name not in self._loaded:
                rows.append((name, _shorten(declared.short_help, limit)))
                continue
            command = self.get_command(ctx, name)
            if command is None or command.hidden:
                continue
            rows.append((name, command.get_short_help_str(limit)))

        if rows:
            with formatter.section(gettext("Commands")):
                formatter.write_dl(rows)


def _import_command(path: str) -> object:
    """Resolve click's `"module.attr"` (or `"module:attr"`) import path."""
    modname, sep, attr = path.rpartition(":")
    if not sep:
        modname, _, attr = path.rpartition(".")
    if not modname or not attr:
        raise ValueError(f"lazy subcommand path must be 'module.attr' or 'module:attr', got {path!r}")
    return getattr(importlib.import_module(modname), attr)


def _shorten(text: str, limit: int) -> str:
    """One line, no longer than `limit`, ellipsised like click's own."""
    line = " ".join(text.split())
    if len(line) <= limit:
        return line
    return line[: max(0, limit - 3)].rstrip() + "..."
