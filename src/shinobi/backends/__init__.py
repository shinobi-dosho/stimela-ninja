"""Backend abstraction: a backend takes a cab and a resolved argv and runs
it somewhere -- natively, in a container, on Slurm, ...

A backend knows nothing about recipes or output schemas beyond the argv
it's handed and the cab's ``image``/``command`` metadata; it only knows
how to execute and how to capture output. Wrangling that output into
structured results is the dispatch layer's job, so a backend returns a
raw ``BackendRun`` (returncode/stdout/stderr), nothing schema-aware.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar

from shinobi.results import BackendRun
from shinobi.steps.schema import Cab

if TYPE_CHECKING:
    from shinobi.config import AppConfig


class Backend(ABC):
    """Abstract base class for execution backends.

    Attributes:
        name: Registry key used to look up this backend (e.g. ``"native"``,
            ``"container"``, ``"slurm"``).
        takes_config: Whether the constructor accepts the run's
            ``config: AppConfig``, so settings from a ``--config`` file reach
            the backend (see `get_backend`).
    """

    name: str
    takes_config: ClassVar[bool] = False

    @abstractmethod
    def run(
        self,
        cab: Cab,
        argv: list[str],
        inputs: dict[str, Any],
        *,
        label: str = "",
        stream: bool = True,
        pin: bool = False,
        cwd: str | None = None,
        dataset_plan: Any | None = None,
    ) -> BackendRun:
        """Execute argv (as built by shinobi.policies.build_argv) and
        return a BackendRun. Must not raise on a non-zero exit -- that's
        reported via BackendRun.returncode / BackendRun.success.

        ``inputs`` is the *prepared* inputs dict argv was built from (the
        one `_prepare_inputs` produces, so MUTABLE fields are the caller's
        own objects by reference). Most backends ignore it, but container
        backends need it to know which File/MS-valued params to bind-mount.

        ``label``/``stream`` control live stdout/stderr echo (see
        `shinobi.backends._stream.run_streaming`) -- only `native` and
        `container` act on them today; `slurm` accepts and ignores both
        (it reads output once after the job finishes).

        ``cwd`` is the working directory to run in (`shinobi.sandbox` passes
        the step's sandbox here), defaulting to the process cwd. `slurm`
        accepts and ignores it too: it runs in a remote cwd the dispatch
        layer can't scope, so a sandboxed Slurm step degrades gracefully
        to an unsandboxed run (harvest finds the outputs already in the
        workspace and moves nothing).

        ``dataset_plan`` is a closed, data-only strict-dataset namespace plan
        produced after claim acquisition. Local-process backends need no
        mounts and ignore it; container adapters consume its identity binds.
        Scheduler backends currently refuse strict execution before ``run``.
        """


_REGISTRY: dict[str, type[Backend]] = {}


def register(backend_cls: type[Backend]) -> type[Backend]:
    """Register a backend class under its ``name`` attribute.

    Intended for use as a class decorator on `Backend` subclasses.

    Args:
        backend_cls: The backend class to register.

    Returns:
        The same class, unmodified, so it can be used as a decorator.
    """
    _REGISTRY[backend_cls.name] = backend_cls
    return backend_cls


def get_backend(name: str, *, config: AppConfig | None = None, **opts) -> Backend:
    """Instantiate a registered backend by name.

    Args:
        name: Registry key of the backend (e.g. ``"native"``, ``"slurm"``).
        config: The run's configuration, forwarded to a backend whose
            ``takes_config`` is set and ignored by the rest. ``None`` leaves
            such a backend to load the default config file and environment.
        **opts: Keyword arguments forwarded to the backend's constructor.

    Returns:
        A new instance of the requested backend.

    Raises:
        ValueError: If no backend is registered under ``name``.
    """
    try:
        backend_cls = _REGISTRY[name]
    except KeyError:
        raise ValueError(f"unknown backend '{name}' (available: {', '.join(registered_backend_names())})") from None
    if config is not None and backend_cls.takes_config:
        opts["config"] = config
    return backend_cls(**opts)


def registered_backend_names() -> list[str]:
    """Every name a backend is registered under, sorted.

    The authoritative answer to "is this a real backend?", for callers that
    need to *check* a name rather than instantiate it -- the CLI validating
    `--backend` before a run starts (`shinobi.cli`). Not every consumer of a
    backend name reaches `get_backend`: the pystep adapter matches the
    resolved name against `CONTAINER_RUNTIMES` and otherwise runs the
    function in-process, so a typo there would go unnoticed rather than
    raise.

    Returns:
        The registry keys, sorted.
    """
    return sorted(_REGISTRY)


def registered_backend_classes() -> list[type[Backend]]:
    """Return all backend classes currently registered.

    Returns:
        A list of registered `Backend` subclasses.
    """
    return list(_REGISTRY.values())


# Import submodules for their @register side effects.
from shinobi.backends import container as _container  # noqa: E402,F401
from shinobi.backends import native as _native  # noqa: E402,F401
from shinobi.backends import recording as _recording  # noqa: E402,F401
from shinobi.backends import slurm as _slurm  # noqa: E402,F401
from shinobi.backends import venv as _venv  # noqa: E402,F401
