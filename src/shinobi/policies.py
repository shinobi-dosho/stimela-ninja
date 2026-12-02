"""Compatibility adapter: normalize framework products, then format in Dosho."""

from __future__ import annotations
from dosho.validation.policies import build_argv as _build_argv, EXECUTABLE_FLAVOURS
from dosho.validation.exceptions import UnsupportedFlavourError as DoshoFlavourError
from shinobi.exceptions import UnsupportedFlavourError
from shinobi.products import product_argv_value


def is_executable_flavour(cab) -> bool:
    """Whether `build_argv` can format `cab`: the one flavour rule that
    every refusal (dispatch, recipe planning, offload, dataset routes) uses.
    """
    return cab.flavour in EXECUTABLE_FLAVOURS


def require_executable_flavour(cab) -> None:
    """Refuse a cab whose flavour has no argv, before any inputs exist.

    This is the refusal `build_argv` makes, available before execution has
    touched the filesystem or a backend: dispatch calls it ahead of stale
    output clearing and sandbox creation, and recipe planning calls it for
    every step that runs its cab directly (see `require_executable_steps`).

    Raises:
        UnsupportedFlavourError: If `cab.flavour` is not executable.
    """
    if not is_executable_flavour(cab):
        raise UnsupportedFlavourError(
            f"cab '{cab.name}' has flavour '{cab.flavour}', which Dosho doesn't "
            f"execute (only {sorted(EXECUTABLE_FLAVOURS)} today) -- its `command` "
            f"is not an executable name and must not be run as one"
        )


def require_executable_steps(scope, func=None) -> None:
    """Refuse a declared step that would run an unexecutable cab.

    A `Cab` with no function runs its own argv, so its flavour is checked.
    A `Recipe` with no function is walked recursively. A step with an
    orchestration function, bound to a cab or a recipe, is opaque: the
    function may never run its scope, so it is not checked here, and
    `_run_cab`/`_run_recipe` refuse the scope only if the function runs it.

    Raises:
        UnsupportedFlavourError: Naming the offending step and its recipe,
            in the scheduler's ``step ... in recipe ... failed:`` form.
    """
    from shinobi.steps.schema import Cab, Recipe

    if func is not None:
        return
    if isinstance(scope, Cab):
        require_executable_flavour(scope)
    elif isinstance(scope, Recipe):
        for ref in scope.steps:
            try:
                require_executable_steps(ref.step, ref.func)
            except UnsupportedFlavourError as exc:
                if isinstance(ref.step, Recipe):
                    raise
                raise UnsupportedFlavourError(f"step '{ref.name}' in recipe '{scope.name}' failed: {exc}") from exc


def build_argv(cab, resolved):
    implicit = {name: meta.model_copy(update={"implicit": product_argv_value(meta.implicit)}) for name, meta in cab.field_meta.items()}
    cab = cab.model_copy(update={"field_meta": implicit})
    try:
        return _build_argv(cab, {name: product_argv_value(value) for name, value in resolved.items()})
    except DoshoFlavourError as exc:
        raise UnsupportedFlavourError(str(exc)) from exc


__all__ = ["build_argv", "EXECUTABLE_FLAVOURS", "is_executable_flavour", "require_executable_flavour", "require_executable_steps"]
