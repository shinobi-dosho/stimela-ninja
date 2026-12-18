"""Container backend: wraps a cab's argv in a container-runtime invocation.

Shells out to the runtime binary (docker/podman/apptainer) rather than
using each runtime's Python SDK -- one code path for all of them, no extra
heavyweight client dependencies, and it works uniformly for runtimes (like
apptainer) that don't have a good Python API to begin with.

Volume mounts are derived from the cab's own schema: any input field whose
type is file-like (``pathlib.Path`` -- see ``path_fields``) has its parent
directory bind-mounted at the same path inside the container, so the tool
sees the same paths the caller used. This is why Backend.run() is handed
the validated inputs model, not just argv -- argv is just strings by that
point, with no memory of which of them are paths.

For a strict dataset contract, the schema-derived mounts are augmented by a
post-claim backend plan. It identity-mounts every canonical contained closure
root read-only, upgrading only roots this leaf declares write access to (or
the existing parent of its create target). This keeps aliases from making the
container see a different tree than the host lifecycle observes and recovers.

The cab's *output* side is read the same way, because a tool's output stem is
conventionally declared as a string-typed input (wsclean's ``prefix``) that
contributes no path field of its own: the directories a path-typed output, a
``harvest`` pattern or a ``scratch`` pattern resolves to
(``schema.declared_output_dirs``) are anchored at the workdir when relative
and mounted read-write even beneath a more-specific read-only parent, so a
product written outside the workdir still reaches the host instead of dying
with the container. ``scratch`` covers the same need for a write target that
is not a product (a cache tree, a logfile): mounted identically, never
harvested.

A directory contributed *only* by inputs marked ``writable: false`` in the
schema (``readonly_path_fields``, or a ``ParamPattern`` attr's own
``ParamMeta.writable``) is bind-mounted read-only (``:ro``); any
writable contributor makes the shared mount read-write. Wherever that collides
with something that must be able to write -- a declared write target, or simply
another input -- both hold by nesting: the directory goes read-write and each
read-only input inside it is re-asserted ``:ro`` at its own path. A cab that
declares something writable *inside* a read-only input is refused instead;
no arrangement of mounts satisfies that. Verified
identical on docker, podman and apptainer, in either emission
order. See ``bind_dir_modes``.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Mapping
from functools import wraps
from pathlib import Path
from typing import Any, Callable, TypeVar

from shinobi.backends import Backend, register
from shinobi.backends._stream import RuntimeStop, run_streaming
from shinobi.config import AppConfig, ExecutionConfig
from shinobi.exceptions import BackendError
from shinobi.resources import delegated_controllers, thread_pool_env
from shinobi.results import BackendRun
from shinobi.steps.schema import Cab, Scope, declared_output_dirs, path_input_modes, validate_declared_writes

logger = logging.getLogger(__name__)

_DOCKER_LIKE = {"docker", "podman"}
# `singularity` is the same CLI: apptainer is the renamed project and ships a
# `singularity` compat symlink, and SingularityCE speaks the subset used here
# (`exec`, `--bind`, `--pwd`, `docker://`) identically. It is a separate
# registry entry rather than an alias mapped onto `apptainer` because the name
# is also the *binary* invoked (`build_container_argv` puts `runtime` at
# argv[0]) -- on a site that installs only `singularity`, resolving the name to
# `apptainer` would produce a command that isn't there.
_APPTAINER_LIKE = {"apptainer", "singularity"}

# The cgroup v2 controller each emitted limit needs. `--cpus` is worthless
# without `cpu`, `--memory` without `memory`; nothing else is emitted.
_FLAG_CONTROLLERS = {"cpus": "cpu", "memory": "memory"}

# Which (runtime, dropped-flags) combinations have already been warned about
# -- see `_warn_dropped_limits`. Process-wide, like the delegation it reports.
_warned_drops: set[tuple[str, tuple[str, ...]]] = set()

# The one authoritative set of container-runtime backend names; also
# consumed by the pystep adapter (steps/pyfunc.py) to decide whether a
# resolved backend means "run this function in a container".
CONTAINER_RUNTIMES = frozenset(_DOCKER_LIKE | _APPTAINER_LIKE)


def _apptainer_image_uri(image: str) -> str:
    """Resolve a cab's `image` string to something `apptainer exec` accepts.

    docker/podman auto-pull a bare `quay.io/org/img:tag` registry ref, but
    apptainer treats an unschemed string as a local filesystem path and
    fails (`could not open image /cwd/quay.io/...`). Prepend `docker://` so
    the registry ref is pulled (and cached as a SIF) on first use -- unless
    the image is already a URI (`docker://`, `oras://`, `library://`, ...)
    or a local path / `.sif` file the caller supplied deliberately.
    """
    if "://" in image or image.endswith(".sif") or image.startswith((".", "/")):
        return image
    return f"docker://{image}"


def _sha256_file(path: str) -> str:
    """Streaming sha256 of a file's contents, hex-encoded."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _strip_tag(name: str) -> str:
    """Drop a trailing `:tag` from a repo reference, leaving a registry
    `host:port` intact (a tag is a `:` in the *last* path segment).
    """
    last = name.rsplit("/", 1)[-1]
    return name.rsplit(":", 1)[0] if ":" in last else name


def _with_digest(ref: str, digest: str) -> str:
    """Rewrite a `[scheme://]repo:tag` reference to `[scheme://]repo@digest`
    so the container runtime executes exactly that digest.
    """
    scheme, sep, rest = ref.partition("://")
    if not sep:
        scheme, rest = "", ref
    rest = rest.split("@", 1)[0]  # drop any existing @digest
    return f"{scheme}{sep}{_strip_tag(rest)}@{digest}"


_DOCKER_HUB = "registry-1.docker.io"

# Manifest media types we accept, preferring multi-arch index/list types so
# the digest we pin is the portable top-level one (matching `docker buildx
# imagetools inspect`), not a single platform's manifest.
_MANIFEST_ACCEPT = ", ".join(
    (
        "application/vnd.oci.image.index.v1+json",
        "application/vnd.docker.distribution.manifest.list.v2+json",
        "application/vnd.oci.image.manifest.v1+json",
        "application/vnd.docker.distribution.manifest.v2+json",
    )
)


def _split_ref(ref: str) -> tuple[str, str, str] | None:
    """Split an image reference into `(registry_host, repository, reference)`,
    or `None` if it isn't a plain docker-registry ref we can resolve over
    HTTP (e.g. an `oras://`/`library://` scheme, or a local path).

    `reference` is a `:tag` (defaulting to `latest`) or an `@sha256:...`
    digest. Bare names resolve to Docker Hub, with the `library/` prefix
    added for official single-name images (`alpine` -> `library/alpine`).
    """
    if "://" in ref:
        scheme, _, ref = ref.partition("://")
        if scheme != "docker":
            return None
    name, reference = ref, "latest"
    if "@" in name:
        name, _, reference = name.partition("@")
    else:
        last = name.rsplit("/", 1)[-1]
        if ":" in last:  # a tag, not a registry :port
            name, _, reference = name.rpartition(":")
    first = name.split("/", 1)[0]
    if "/" in name and ("." in first or ":" in first or first == "localhost"):
        registry, _, repo = name.partition("/")
    else:
        registry = _DOCKER_HUB
        repo = name if "/" in name else f"library/{name}"
    return registry, repo, reference


_T = TypeVar("_T")


def cache_successes(func: Callable[..., _T | None]) -> Callable[..., _T | None]:
    """Memoize a best-effort lookup, but **only its successes**.

    The registry/credential lookups below are all "return `None` on any
    failure" by design, and a plain `lru_cache` would then remember that
    `None` for the life of the process. One transient blip -- a network
    hiccup, a credential helper not yet unlocked -- would silently unpin
    every remaining step of the run, and the manifest would honestly but
    uselessly report the whole thing as unpinned. Caching only successful
    results keeps the "one round-trip per image, not per step" win while
    letting a failure be retried by the next step that needs it.

    Unbounded, like the `lru_cache(maxsize=None)` it replaces: the key space
    is the set of image references and registries a single run touches.
    """
    cache: dict[tuple[Any, ...], _T] = {}

    @wraps(func)
    def wrapper(*args: Any) -> _T | None:
        if args in cache:
            return cache[args]
        result = func(*args)
        if result is not None:
            cache[args] = result
        return result

    wrapper.cache_clear = cache.clear  # type: ignore[attr-defined]
    return wrapper


def _auth_keys(registry: str) -> list[str]:
    """Candidate keys under which `registry`'s credentials might be stored in
    a Docker `config.json` `auths` map (Docker Hub is stored under its legacy
    `index.docker.io/v1/` key).
    """
    keys = [registry, f"https://{registry}", f"https://{registry}/v1/"]
    if registry == _DOCKER_HUB or registry.endswith("docker.io"):
        keys += ["https://index.docker.io/v1/", "index.docker.io", "docker.io"]
    return keys


def _cred_helper_get(helper: str, registry: str) -> tuple[str, str] | None:
    """Query a Docker credential helper (`docker-credential-<helper> get`)
    for `registry`. `None` if the helper is absent or returns no usable
    username/secret. Never raises.
    """
    exe = f"docker-credential-{helper}"
    if not shutil.which(exe):
        return None
    try:
        out = subprocess.run([exe, "get"], input=registry, capture_output=True, text=True, timeout=15)
        if out.returncode != 0:
            return None
        data = json.loads(out.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    user, secret = data.get("Username"), data.get("Secret")
    return (user, secret) if user and secret else None


@cache_successes
def _docker_config_auth(registry: str) -> tuple[str, str] | None:
    """`(username, password)` for `registry` from the Docker config
    (`$DOCKER_CONFIG/config.json` or `~/.docker/config.json`) -- via a
    per-registry/global credential helper first, then a static base64 `auth`
    entry. `None` if nothing matches. Best-effort and never raises.
    """
    try:
        cfg_dir = os.environ.get("DOCKER_CONFIG") or os.path.join(os.path.expanduser("~"), ".docker")
        path = os.path.join(cfg_dir, "config.json")
        if not os.path.isfile(path):
            return None
        with open(path) as f:
            cfg = json.load(f)
        helper = (cfg.get("credHelpers") or {}).get(registry) or cfg.get("credsStore")
        if helper:
            creds = _cred_helper_get(helper, registry)
            if creds:
                return creds
        auths = cfg.get("auths") or {}
        for key in _auth_keys(registry):
            entry = auths.get(key) or {}
            if entry.get("auth"):
                user, _, pw = base64.b64decode(entry["auth"]).decode().partition(":")
                if user:
                    return user, pw
    except Exception:  # noqa: BLE001 -- credential lookup is best-effort
        return None
    return None


def _basic_auth(creds: tuple[str, str]) -> str:
    """`Authorization: Basic ...` header value for `(username, password)`."""
    return "Basic " + base64.b64encode(f"{creds[0]}:{creds[1]}".encode()).decode()


# Registries that legitimately delegate their token endpoint to a *different*
# host than the one serving the manifests. Credentials are only ever sent to a
# realm whose host matches the registry itself or its entry here; see
# `_realm_may_have_credentials`. Keyed by registry host, valued by the set of
# hosts allowed to receive that registry's credentials.
_REALM_DELEGATIONS = {
    "docker.io": {"auth.docker.io"},
    "index.docker.io": {"auth.docker.io"},
    "registry-1.docker.io": {"auth.docker.io"},
}


def _realm_may_have_credentials(realm: str, registry: str) -> bool:
    """Whether it is safe to attach `registry`'s stored credentials to a
    token request aimed at `realm`.

    The realm comes from the registry's own `WWW-Authenticate` header, i.e.
    from the network -- so a hostile or compromised registry (or anything
    able to influence that header) could otherwise name a host of its
    choosing and be handed the user's registry password. Credentials go out
    only over `https`, and only to the registry itself or a host explicitly
    allowlisted as that registry's token endpoint.
    """
    parsed = urllib.parse.urlparse(realm)
    if parsed.scheme != "https":
        return False
    host = (parsed.hostname or "").lower()
    registry = registry.lower()
    return host == registry or host in _REALM_DELEGATIONS.get(registry, set())


def _authorize(challenge: str, creds: tuple[str, str] | None, registry: str) -> str | None:
    """Turn a `WWW-Authenticate` challenge into an `Authorization` header
    value: fetch a bearer token (using `creds` for the token request when the
    repo is private *and* the realm is entitled to them), or send Basic
    directly. `None` if unsatisfiable.
    """
    scheme = challenge.split(" ", 1)[0].lower()
    if scheme == "bearer":
        token = _bearer_token(challenge, creds, registry)
        return f"Bearer {token}" if token else None
    if scheme == "basic" and creds:
        return _basic_auth(creds)
    return None


def _bearer_token(challenge: str, creds: tuple[str, str] | None, registry: str) -> str | None:
    """Fetch a pull token from a registry's `WWW-Authenticate: Bearer ...`
    challenge (realm + service + scope). When `creds` are given *and* the
    realm is entitled to them (`_realm_may_have_credentials`), authenticate
    the token request with Basic so private-repo scopes are granted;
    otherwise the token is requested anonymously, which is all a public
    image needs. `None` if the challenge isn't bearer, the realm isn't a
    plausible `https` URL, or the request fails.
    """
    if not challenge.lower().startswith("bearer "):
        return None
    params = dict(re.findall(r'(\w+)="([^"]*)"', challenge))
    realm = params.get("realm")
    if not realm or urllib.parse.urlparse(realm).scheme != "https":
        return None  # never follow a plaintext (or non-URL) realm
    query = {k: params[k] for k in ("service", "scope") if k in params}
    url = f"{realm}?{urllib.parse.urlencode(query)}"
    headers = {"Authorization": _basic_auth(creds)} if creds and _realm_may_have_credentials(realm, registry) else {}
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310 -- https enforced above
        data = json.load(resp)
    return data.get("token") or data.get("access_token")


def _manifest_digest_header(url: str, authorization: str | None, method: str) -> tuple[str | None, str | None]:
    """One manifest request. Returns `(digest, challenge)`: the
    `Docker-Content-Digest` header on success, or the `WWW-Authenticate`
    challenge on a 401 so the caller can authorize and retry.
    """
    headers = {"Accept": _MANIFEST_ACCEPT}
    if authorization:
        headers["Authorization"] = authorization
    req = urllib.request.Request(url, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310 -- https registry
            return resp.headers.get("Docker-Content-Digest"), None
    except urllib.error.HTTPError as exc:
        if exc.code == 401:
            return None, exc.headers.get("WWW-Authenticate")
        return None, None


@cache_successes
def _registry_api_digest(ref: str) -> str | None:
    """Resolve a registry reference to its manifest digest by querying the
    registry's HTTP v2 API directly -- no external binary, no image pull.

    This is the primary resolver: it reads the `Docker-Content-Digest`
    header (the same value skopeo/buildx report), doing the token/Basic
    dance -- with credentials from the Docker config for private repos -- when
    the registry challenges. Best-effort and never raises: returns `None` on
    any parse/network/auth failure, and the caller falls back to skopeo, then
    a runtime-native query.
    """
    try:
        parts = _split_ref(ref)
        if parts is None:
            return None
        registry, repo, reference = parts
        if reference.startswith("sha256:"):
            return reference  # already digest-pinned; no network needed
        creds = _docker_config_auth(registry)
        url = f"https://{registry}/v2/{repo}/manifests/{reference}"
        for method in ("HEAD", "GET"):  # a few registries omit the digest on HEAD
            digest, challenge = _manifest_digest_header(url, None, method)
            if digest is None and challenge:
                authorization = _authorize(challenge, creds, registry)
                if authorization:
                    digest, _ = _manifest_digest_header(url, authorization, method)
            if digest:
                return digest
        return None
    except Exception:  # noqa: BLE001 -- resolution is best-effort
        return None


@cache_successes
def _registry_digest(ref: str) -> str | None:
    """`sha256:...` digest of a registry reference, resolved via `skopeo
    inspect` without pulling. `None` if skopeo is unavailable, the ref
    isn't a registry image, or the lookup fails (offline, auth, no such
    tag). Best-effort and never raises. Memoized so a many-step recipe on
    one image does a single registry round-trip.
    """
    if not shutil.which("skopeo"):
        return None
    url = ref if "://" in ref else f"docker://{ref}"
    try:
        out = subprocess.run(
            ["skopeo", "inspect", "--format", "{{.Digest}}", url],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    digest = out.stdout.strip()
    return digest if out.returncode == 0 and digest.startswith("sha256:") else None


@cache_successes
def _docker_digest(runtime: str, image: str) -> str | None:
    """`sha256:...` digest of `image` via `<runtime> buildx imagetools
    inspect --raw` -- the content hash of the manifest bytes, fetched from
    the registry without pulling. This is the docker-native fallback used
    when skopeo isn't installed (buildx ships with modern Docker). `None` on
    any failure. Best-effort and never raises.
    """
    if not shutil.which(runtime):
        return None
    try:
        # No text=True: hash the exact manifest bytes the registry returned.
        out = subprocess.run(
            [runtime, "buildx", "imagetools", "inspect", "--raw", image],
            capture_output=True,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0 or not out.stdout:
        return None
    return "sha256:" + hashlib.sha256(out.stdout).hexdigest()


def _pin_image(runtime: str, image: str) -> tuple[str, str | None]:
    """Resolve `image` to `(ref_to_run, digest)` for pin-then-run.

    `ref_to_run` is what goes into the container argv -- digest-pinned when
    we could resolve one, so what executes is exactly what the manifest
    records. `digest` is the `sha256:...` that ran, or `None` when the image
    can't be pinned (local-built/untagged, offline, no skopeo) -- in which
    case the run proceeds unpinned and the manifest honestly reports it.

    Three cases:
      * a local `.sif` file -- the file itself is the executed artifact, so
        its content hash is a true, reproducible digest;
      * a registry reference (docker/podman, or apptainer's `docker://`
        form) -- resolved to its registry digest and rewritten to run pinned;
      * anything else -- run as-is, digest `None`.
    """
    if image.endswith(".sif") and os.path.isfile(image):
        return image, "sha256:" + _sha256_file(image)
    docker_like = runtime in _DOCKER_LIKE
    ref = image if docker_like else _apptainer_image_uri(image)
    parsed = _split_ref(ref)
    if parsed is not None and parsed[2].startswith("sha256:"):
        # Submission preparation may already have resolved the immutable
        # reference.  Trust the digest carried by that reference: repeating
        # a registry lookup on the compute node would break offline workers
        # without making the executed identity any stronger.
        return ref, parsed[2]
    if docker_like or ref.startswith("docker://"):
        # Primary: a pure-Python registry API query (no external tool, works
        # for every runtime incl. apptainer). Fall back to skopeo, then a
        # docker-native manifest query, before giving up (honestly unpinned).
        digest = _registry_api_digest(ref)
        if digest is None:
            digest = _registry_digest(ref)
        if digest is None and docker_like:
            digest = _docker_digest(runtime, image)
        if digest is not None:
            return _with_digest(ref, digest), digest
    return ref, None


def clear_image_pin_cache() -> None:
    """Forget successful mutable-reference lookups at a run boundary.

    Resolution is memoized so every step using one image shares a registry
    round-trip, but a tag may move between two runs in the same Python
    process. The immutable digest carried by a cache key must therefore not
    outlive the run that resolved it.
    """
    for resolver in (_registry_api_digest, _registry_digest, _docker_digest):
        clear = getattr(resolver, "cache_clear", None)
        if clear is not None:
            clear()


def _nearest_existing_dir(path: Path) -> Path | None:
    """The deepest of `path` and its ancestors that exists as a directory on
    this host, or `None` if that search only reaches the filesystem root.

    A declared output directory need not exist yet -- a tool that creates its
    own output tree (``mkdir -p``) is given the nearest existing ancestor to
    write into, which is exactly what it would have had running natively. The
    root is refused rather than mounted: binding `/` read-write to satisfy a
    typo'd output path is never the lesser evil.
    """
    current = path
    while True:
        if current.parent == current:  # reached `/` without finding anything
            return None
        if os.path.isdir(current):
            return current
        current = current.parent


def bind_dir_modes(scope: Scope, inputs: dict[str, Any], workdir: str) -> list[tuple[str, bool]]:
    """`(path, writable)` for every bind mount: the parent directory of
    each File/MS-valued input, plus every directory the scope is
    *declared* to write into, plus the working directory itself (always
    writable). Order-preserving, de-duplicated.

    A directory is read-only (`writable=False`) only when *every* input that
    contributed it is a path field explicitly marked `writable: false` in its
    schema (`readonly_path_fields`), or a dynamically-named `ParamPattern`
    input whose attr's `ParamMeta.writable` says so (`readonly_path_fields`
    cannot see that one -- it has no declared model field to inspect). Any
    writable contributor -- including the default for an unmarked field, or a
    Python-typed pystep input -- makes the shared *directory* read-write, so an in-place MS in a
    writable `msdir` stays writable even when a read-only input resolves to the
    same parent. The read-only input is not collateral of that, though: it is
    re-asserted `:ro` at its own path, nested inside (see below). Only a
    directory with no writable contributor at all is mounted `:ro` whole.

    Covers both declared fields (via `path_fields`, which inspects the type
    annotation) and dynamically-named `ParamPattern` inputs. Pattern-matched
    inputs are only checked for `Cab` scopes (which have `match_pattern`); bare
    `Scope` instances (e.g. from `@shinobi.pystep`) have fully-typed signatures
    so all inputs are declared.

    Inputs alone are not enough: a tool's *output* stem is conventionally a
    string-typed input (wsclean's ``prefix``), which contributes no path field
    and so no mount. Point one at an absolute directory the inputs don't
    already cover and, without the second source below, the tool would write
    into the container's own filesystem -- discarded silently on `docker run
    --rm`, and a hard failure on apptainer's read-only image. So every
    `schema.declared_output_dirs` entry (a path-typed output's
    resolved value or ``implicit`` template, a ``harvest`` pattern's literal
    prefix) is mounted read-write too. Dispatch prepares these directories
    before constructing mounts. Direct backend callers with an absent directory
    fall back to its nearest existing ancestor.

    An input marked `writable: false` can share a directory with something
    that has to be writable -- a declared write target, or another input -- and
    then neither declaration can be dropped: the write must land, and the input
    it was told not to touch must stay untouchable. Both are honoured by
    *nesting* -- the directory is mounted read-write, and each read-only input
    inside it is re-asserted `:ro` at its own path. A write target under a directory whose `:ro` a
    *sibling* input earned nests the other way round: the parent keeps `:ro`,
    the target is mounted read-write inside it. What no arrangement can
    resolve is something writable inside a read-only input's *own* path --
    "never write this" and "write here" over one tree -- whether that is a
    write target, another input, or the working directory. All three are
    refused outright, on every backend. Every runtime shadows a nested
    mount the same way -- verified on docker, podman and apptainer, in both
    emission orders and for file- and directory-valued inputs alike. The
    returned list is ordered parent-before-nested anyway, so a runtime that honoured
    emission order rather than path depth would still get it right.

    Raises:
        BackendError: If an absolute declared output directory has no
            existing ancestor short of the filesystem root -- unmountable,
            and silently discarding the step's product is the one outcome
            this function exists to prevent. Or if a `writable: false` input
            contains something that must be writable -- a write target, another
            input, or the working directory -- which no mount arrangement can
            satisfy.
    """
    modes: dict[str, bool] = {workdir: True}  # workdir is always writable
    order: list[str] = [workdir]
    # Read-only inputs by the directory they contributed, so that one whose
    # directory an output later upgrades can be re-asserted at its own path.
    readonly_paths: dict[str, list[str]] = {}
    readonly_owner: dict[str, str] = {}  # read-only input path -> the field that declared it
    writable_owner: dict[str, str] = {}  # writable mount dir -> an input field that made it writable
    validate_declared_writes(scope, inputs, Path(workdir), error_type=BackendError)

    for name, writable in path_input_modes(scope, inputs).items():
        value = inputs[name]
        from shinobi.products import iter_product_paths

        for path in iter_product_paths(value):
            if not path.is_absolute():
                path = Path(workdir) / path
            parent = str(path.parent)
            if not writable and str(path) not in readonly_paths.setdefault(parent, []):
                readonly_paths[parent].append(str(path))
                readonly_owner[str(path)] = name
            if writable:
                writable_owner.setdefault(parent, name)
            if parent not in modes:
                modes[parent] = writable
                order.append(parent)
            else:
                modes[parent] = modes[parent] or writable  # writable wins

    from shinobi.derived import derived_reads, read_fingerprint

    for read in derived_reads(scope, inputs, Path(workdir)):
        if read_fingerprint(read, require=True) is None:
            continue
        parent = str(read.path.parent)
        if parent not in modes:
            modes[parent] = read.mutable
            order.append(parent)
        else:
            modes[parent] = modes[parent] or read.mutable
        if not read.mutable:
            readonly_paths.setdefault(parent, []).append(str(read.path))
            readonly_owner[str(read.path)] = f"derived read {read.address.name}"
        else:
            writable_owner.setdefault(parent, read.address.name)

    scope_name = getattr(scope, "name", "<scope>")

    for outdir, source in declared_output_dirs(scope, inputs):
        # A more-specific read-only input-parent mount can shadow workdir.
        # Relative declarations need the same writer treatment as absolute ones.
        if not outdir.is_absolute():
            outdir = Path(workdir) / outdir
        outdir = outdir.resolve()
        if str(outdir) in modes:
            modes[str(outdir)] = True  # writable wins, same as for inputs
            continue
        # Already inside a read-write mount: visible on the host as-is,
        # whether or not it exists yet. A read-only one is not skipped --
        # falling through mounts the write target itself (nested inside the
        # read-only parent, which keeps its own classification).
        ancestors = [(Path(d), writable) for d, writable in modes.items() if outdir.is_relative_to(Path(d))]
        if ancestors and max(ancestors, key=lambda item: len(item[0].parts))[1]:
            continue
        target = _nearest_existing_dir(outdir)
        if target is None:
            raise BackendError(
                f"{scope_name}: declared {source} writes to '{outdir}', which cannot be bind-mounted -- no part of "
                f"that path exists on this host. Create the directory, or point the output under the working "
                f"directory ('{workdir}'). Left unmounted, the tool would write inside the container and the "
                f"product would be lost when it exits."
            )
        key = str(target)
        if key not in modes:
            order.append(key)
        modes[key] = True

    # The same contradiction from the other side: an input the cab marked
    # `writable: false` cannot contain something else that has to be writable.
    # A writable input *inside* a read-only one (a sub-table of an MS declared
    # untouchable), or a working directory sitting inside it, is the same
    # "never write this" / "write here" collision a write target would be, and
    # is refused the same way. Checked over the final mount table so it catches
    # a directory made writable by any route.
    for ro_path, field in readonly_owner.items():
        intruder = next((d for d in order if modes[d] and Path(d).is_relative_to(Path(ro_path))), None)
        if intruder is None:
            continue
        culprit = f"the step's working directory ('{intruder}')" if intruder == workdir else f"input {writable_owner.get(intruder, '?')!r} (in '{intruder}')"
        raise BackendError(
            f"{scope_name}: input '{field}' ('{ro_path}') is marked `writable: false`, but {culprit} has to be "
            f"mounted read-write inside it. Nothing can honour both -- the cab declares that input untouchable "
            f"and something writable within it. Drop `writable: false` from '{field}' if the tool really does "
            f"write inside it, or move what needs writing outside it."
        )

    # Re-assert every `writable: false` input that shares a directory with
    # something writable -- another input, or a declared write target -- as a
    # `:ro` mount at the input's own path, nested inside that directory. Both
    # declarations then hold exactly: whatever needs to write can, and the
    # input the cab said not to touch stays untouchable. Emitted after the
    # directory they nest in, walking `order` so that stays true.
    mounts = [(d, modes[d]) for d in order]
    for directory in order:
        if modes[directory]:
            mounts.extend((path, False) for path in readonly_paths.get(directory, ()))
    return mounts


def merge_dataset_mounts(
    mounts: list[tuple[str, bool]],
    dataset_mounts: list[tuple[str, bool]],
    *,
    scope_name: str,
) -> list[tuple[str, bool]]:
    """Merge closure-derived identity binds into schema-derived mounts.

    A strict read is re-asserted read-only at the canonical dataset root,
    nested inside the broader parent mount a path-typed input normally earns.
    A mutation root is mounted read-write.  Contradictory exact or nested
    mounts are refused rather than weakening either the schema or dataset
    access contract.  Parents are emitted before children for runtimes that
    happen to honour declaration order rather than path depth.
    """

    merged = list(mounts)
    by_path = {Path(path): writable for path, writable in merged}
    for raw_path, writable in dataset_mounts:
        path = Path(raw_path)
        if not path.is_absolute():
            raise BackendError(f"{scope_name}: strict dataset mount {path} is not absolute")
        conflict = next(
            (
                (other, other_writable)
                for other, other_writable in by_path.items()
                if other != path and ((not writable and other_writable and other.is_relative_to(path)) or (writable and not other_writable and path.is_relative_to(other)))
            ),
            None,
        )
        if conflict is not None:
            other, other_writable = conflict
            raise BackendError(
                f"{scope_name}: strict dataset mount {path} ({'rw' if writable else 'ro'}) conflicts with nested mount "
                f"{other} ({'rw' if other_writable else 'ro'}); the declared access contracts cannot both hold"
            )
        existing = by_path.get(path)
        if existing is not None:
            if existing != writable:
                raise BackendError(
                    f"{scope_name}: strict dataset access needs {path} mounted {'read-write' if writable else 'read-only'}, "
                    f"but another declaration needs the same path {'read-write' if existing else 'read-only'}"
                )
            continue
        by_path[path] = writable
        merged.append((str(path), writable))
    return sorted(merged, key=lambda item: len(Path(item[0]).parts))


def _rootless(runtime: str) -> bool:
    """Whether `runtime` acts as *this* user's session rather than through a
    root daemon. Two consequences ride on the same fact, so they share this
    predicate rather than each testing for podman by hand:

    * cgroup limits are applied from this session, and so can only use the
      controllers systemd delegated to it (`_resource_flags`);
    * the container already runs as the invoking user, so `--user uid:gid`
      is unnecessary *and* actively harmful -- it names a uid inside the
      user namespace, which for a bind-mounted host path is an unmapped
      subuid with no write access (`build_container_argv`).

    apptainer always qualifies (it has no daemon). podman does when we are not
    root; a rootful podman writes limits as root, which delegation does not
    constrain, and needs `--user` exactly as docker does. docker never does:
    limits are applied by a root daemon in its own cgroup tree, so what this
    session was delegated says nothing about whether they will work.
    """
    if runtime in _APPTAINER_LIKE:
        return True
    if runtime == "podman":
        return os.geteuid() != 0
    return False


def _resource_flags(scope: Scope, runtime: str, *, execution: ExecutionConfig, runs_here: bool = True) -> list[str]:
    """`--cpus`/`--memory` for a step's declared footprint, minus whatever
    this host cannot actually enforce.

    One emitter covers every supported runtime: docker, podman and
    apptainer all spell these the same way, and all three accept a raw byte
    count for `--memory`. Verified against apptainer 1.5.2, where
    `--memory 256M --cpus 1.5` really does produce an `apptainer-*.scope`
    cgroup with `memory.max=268435456` and `cpu.max=150000 100000` -- it is
    not merely an accepted-and-ignored flag.

    This is the half of the feature that is actual *enforcement*: the local
    scheduler only decides whether to start a step, whereas a container
    runtime holds it to its declaration, so a runaway is killed inside its
    own cgroup instead of eating the shared budget its siblings are using.
    A rootless runtime needs cgroup delegation (cgroups v2 under systemd)
    for that, and where a controller is missing it fails loudly rather than
    silently running unconstrained -- which is the right way round, but only
    at the right granularity. Delegation is per controller: a session with
    `memory pids` and no `cpu` can enforce every memory declaration in the
    recipe, and emitting `--cpus` alongside `--memory` throws that away by
    killing the run. So each dimension is decided on its own, against
    `delegated_controllers`, and the ones dropped are warned about rather
    than passed over in silence.

    `execution.enforce_resources` overrides the probe: `"always"` emits
    everything declared (fail loudly, the old behaviour), `"never"` emits
    no limit flags and leaves admission control as the only consumer of a
    declaration. The thread-pool variables are not limits and are not
    decided here: see `_thread_env_flags` and `execution.limit_threads`.

    Args:
        scope: The Cab or Scope being run.
        runtime: Container runtime the flags are for.
        execution: The execution settings, loaded once by the caller.
        runs_here: Whether this argv will execute on the host building it.
            False for a Slurm job script, whose apptainer runs on a compute
            node whose delegation this host cannot see -- probing ours and
            dropping a flag on the strength of it would be worse than
            useless, so a remote build emits the full declaration.

    Returns:
        The runtime flags, in declaration order.
    """
    resources = scope.resources
    if resources is None:
        return []
    mode = execution.enforce_resources
    if mode == "never":
        return []

    declared = [
        ("cpus", f"{resources.enforceable_cpus:g}" if resources.enforceable_cpus is not None else None),
        ("memory", str(resources.memory) if resources.memory is not None else None),
    ]
    available = delegated_controllers() if mode == "auto" and runs_here and _rootless(runtime) else None

    flags: list[str] = []
    dropped: list[str] = []
    for flag, value in declared:
        if value is None:
            continue
        if available is not None and _FLAG_CONTROLLERS[flag] not in available:
            dropped.append(flag)
            continue
        flags += [f"--{flag}", value]
    if dropped:
        _warn_dropped_limits(runtime, dropped, available or frozenset(), kept=bool(flags))
    return flags


# Environment spellings of `--cleanenv`/`--containall`, either of which stops
# apptainer/singularity passing the host environment into the container.
_CLEANENV_VARS = ("APPTAINER_CLEANENV", "SINGULARITY_CLEANENV", "APPTAINER_CONTAINALL", "SINGULARITY_CONTAINALL")


def _env_flag_set(value: str | None) -> bool:
    """Whether a runtime's boolean environment option is on. Anything set
    and not an explicit false counts, erring towards "the host environment
    does not get through" -- the side on which the tool is still told its
    core count.
    """
    return bool(value) and value.strip().lower() not in {"0", "f", "false", "no", "off"}


def _thread_env_flags(scope: Scope, runtime: str, *, enabled: bool, environ: Mapping[str, str] | None = None) -> list[str]:
    """Environment flags sizing the container's thread pools to its declared
    `cpus`, honouring any value the user already set.

    A `--cpus` quota is a cgroup `cpu.max`, which OpenMP and BLAS runtimes
    never read: they size their pools from the visible core count and, under
    a small quota, are throttled almost every scheduling period. This is the
    other half of the cap -- telling the tool -- and it is sizing rather than
    enforcement, so it follows the declaration even where `_resource_flags`
    dropped `--cpus` (or emits nothing, under `enforce_resources=never`).

    A user's own value always wins, decided per variable against `environ`
    (an empty value counts as unset):

    - apptainer/singularity: an `APPTAINERENV_VAR`/`SINGULARITYENV_VAR`
      already overrides both the host and the image, so nothing is emitted.
      A plain host `VAR` does reach the container, but an image's
      `%environment` overrides it there, so it is forwarded as
      `--env VAR=<value>` to make it win; otherwise `--env VAR=<n>`. Under
      `APPTAINER_CLEANENV`/`APPTAINER_CONTAINALL` (or their `SINGULARITY_`
      spellings) a plain `VAR` never reaches the container and is not the
      user's setting for it, so `--env VAR=<n>` is emitted -- forwarding it
      would hand the tool a value the user had excluded.
    - docker/podman pass no host environment, so a set `VAR` is forwarded
      as `-e VAR=<value>`; otherwise `-e VAR=<n>`.

    For a Slurm job script (`runs_here=False` upstream) the building host's
    environment stands in for the job's, which sbatch's default
    `--export=ALL` hands on.

    Args:
        scope: The Cab or Scope being run.
        runtime: Container runtime the flags are for.
        enabled: `execution.limit_threads`; False emits nothing.
        environ: The environment to check for user settings. A test seam;
            `os.environ` when None.

    Returns:
        The runtime flags, in `THREAD_POOL_VARS` order.
    """
    defaults = thread_pool_env(scope.resources) if enabled else {}
    if not defaults:
        return []
    env = os.environ if environ is None else environ
    docker_like = runtime in _DOCKER_LIKE
    flag = "-e" if docker_like else "--env"
    # docker/podman see a host value only if forwarded; apptainer-likes
    # unless a clean environment keeps it out.
    reads_host = docker_like or not any(_env_flag_set(env.get(name)) for name in _CLEANENV_VARS)
    flags: list[str] = []
    exported: list[str] = []
    forwarded: list[str] = []
    skipped: list[str] = []
    for var, n in defaults.items():
        if not docker_like and any(env.get(f"{prefix}{var}") for prefix in ("APPTAINERENV_", "SINGULARITYENV_")):
            skipped.append(var)
            continue
        host = env.get(var) if reads_host else None
        if host:
            flags += [flag, f"{var}={host}"]
            forwarded.append(var)
        else:
            flags += [flag, f"{var}={n}"]
            exported.append(var)
    logger.debug(
        "%s: thread pools for '%s' (cpus=%s): exported %s; forwarded from the host %s; left to APPTAINERENV_/SINGULARITYENV_ %s",
        runtime,
        getattr(scope, "name", "<scope>"),
        next(iter(defaults.values())),
        ", ".join(exported) or "none",
        ", ".join(forwarded) or "none",
        ", ".join(skipped) or "none",
    )
    return flags


def _warn_dropped_limits(runtime: str, dropped: list[str], available: frozenset[str], *, kept: bool) -> None:
    """Say once per run which limits were dropped and why.

    Once, not per step: the delegated set is a property of the session, so a
    hundred steps would repeat one identical fact a hundred times and bury
    it. Keyed by what was dropped, so a different combination still speaks
    up.
    """
    key = (runtime, tuple(dropped))
    if key in _warned_drops:
        return
    _warned_drops.add(key)
    controllers = [_FLAG_CONTROLLERS[d] for d in dropped]
    plural = "controller is" if len(dropped) == 1 else "controllers are"
    them = "it" if len(dropped) == 1 else "them"
    logger.warning(
        "%s: dropping %s from containerized steps -- the %s cgroup %s not delegated to this user session (delegated: %s). %s "
        "Ask an admin for `Delegate=%s` on systemd's user@.service to enforce %s here, or set "
        "execution.enforce_resources=always to emit %s anyway and fail loudly.",
        runtime,
        ", ".join(f"--{d}" for d in dropped),
        ", ".join(f"`{c}`" for c in controllers),
        plural,
        ", ".join(sorted(available)) or "nothing",
        "Everything else declared is still enforced." if kept else "Nothing declared is enforced at the backend; admission control still applies.",
        " ".join(controllers),
        them,
        them,
    )


# A runtime that cannot create a controller's file in its new cgroup scope
# says so in one of two dialects: apptainer surfaces the raw `openat2` on the
# missing `<controller>.max`, crun (podman) names the controller outright.
_CGROUP_FAILURE_RES = (
    re.compile(r"cgroup[^\n]*?/(?P<controller>cpu|memory|pids|io|cpuset)\.[a-z_.]+: no such file or directory"),
    re.compile(r"cgroup controller [`'\"]?(?P<controller>cpu|memory|pids|io|cpuset)[`'\"]? is not available"),
)


def cgroup_failure_hint(stderr: str, runtime: str) -> str | None:
    """Translate a runtime's cgroup failure into something actionable, or
    `None` if that isn't what went wrong.

    The raw failure is `openat2 /sys/fs/cgroup/.../apptainer-3628201.scope/
    cpu.max: no such file or directory`, which names neither the cause
    (systemd delegated this session `memory pids` and not `cpu`) nor any
    remedy, and costs the person reading it an hour. Same reasoning as
    `explain_returncode`'s SIGKILL note: the moment we can tell what a
    cryptic failure actually means is the moment to say so.

    Args:
        stderr: The failed run's captured stderr.
        runtime: The container runtime that produced it.

    Returns:
        A one-line explanation naming the controller, what is delegated, and
        the two ways out; `None` when the failure was something else.
    """
    for pattern in _CGROUP_FAILURE_RES:
        match = pattern.search(stderr)
        if match is None:
            continue
        controller = match.group("controller")
        available = delegated_controllers()
        delegated = "could not be determined" if available is None else (", ".join(sorted(available)) or "nothing")
        return (
            f"{runtime} could not apply the declared resource limits: the `{controller}` cgroup controller is not delegated "
            f"to this user session (delegated: {delegated}). Ask an admin for `Delegate={controller}` on systemd's "
            f"user@.service, or set execution.enforce_resources=auto to emit only the limits this host can enforce "
            f"(=never to emit none, leaving admission control as the only consumer of the declaration)."
        )
    return None


def new_container_name() -> str:
    """A unique `--name` for one container run.

    Prefixed so a leaked container is identifiable as ours in `docker ps`
    (and removable with one `docker rm -f $(docker ps -qf name=shinobi-)`),
    and random rather than derived from the step, because two runs of the
    same step -- a retry, or the same recipe in two shells -- must not
    collide on a name the runtime treats as exclusive.
    """
    return f"shinobi-{uuid.uuid4().hex[:16]}"


def container_stopper(runtime: str, container_name: str | None) -> RuntimeStop | None:
    """How to stop a named container and how to check it stopped, or `None`
    when the runtime needs neither.

    Only docker and podman do, and the reason is structural rather than a
    matter of degree: their containers are **not descendants of the client**.
    containerd-shim (root-owned, in its own session) or conmon supervises the
    payload, so nothing ninja can signal -- the client, its process group,
    its session -- reaches it. Verified: SIGKILL to the client and `killpg`
    on its group both leave the container up. `rm -f` is the whole mechanism
    (after a `kill` for podman, whose `rm -f` is slow on its own).

    The `running` half is not symmetry for its own sake. `rm -f` on a
    container the daemon has not created *yet* exits 0, and an interrupt can
    easily land in that window -- between the client being spawned and the
    container existing. A teardown that trusted the exit code would report
    success, the daemon would go on to start the container, and `--rm` being
    daemon-side means killing the client leaves it running. Observed, with a
    cold daemon, as a real leaked container.

    apptainer and singularity keep the runtime parent and payload inside our
    process group, where signalling the group does tear the container down,
    so they get `None` and `_stream._teardown` handles them by signal alone.
    """
    if runtime not in _DOCKER_LIKE or not container_name:
        return None

    def _stop() -> None:
        # Short timeouts: this runs on the interrupt path, and a wedged daemon
        # must not turn "stop my run" into a second thing that hangs. `rm -f`
        # is idempotent -- a container that already exited is simply gone.
        if runtime == "podman":
            # docker's `rm -f` kills at once, but podman's sends SIGTERM and
            # gives the container its stop timeout (10 s) first, all of it
            # spent whenever PID 1 has no SIGTERM handler. `rm --time 0` would
            # skip that, but only podman 4 and later have it. This fails when
            # there is no running container, which leaves `rm -f` to do what
            # it does, so neither its exit code nor its timing out matters.
            try:
                subprocess.run([runtime, "kill", container_name], capture_output=True, timeout=10, check=False)
            except subprocess.TimeoutExpired:
                logger.warning("teardown: `podman kill %s` timed out", container_name)
        subprocess.run([runtime, "rm", "-f", container_name], capture_output=True, timeout=30, check=False)

    def _running() -> bool:
        # Anchored filter: `name=` is a substring match, and an unanchored one
        # would let an unrelated container keep us waiting forever.
        proc = subprocess.run(
            [runtime, "ps", "--quiet", "--filter", f"name=^{container_name}$"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if proc.returncode != 0:
            # Cannot ask, which is not "not running": the container may well
            # be up behind a storage lock, a socket we may not open or a
            # daemon that is restarting. Teardown asks again until its grace
            # runs out, so this cannot block it, and a passing failure does
            # not fail the stop.
            raise RuntimeError(f"`{runtime} ps` exited {proc.returncode} for container {container_name}: {proc.stderr.strip()}")
        return bool(proc.stdout.strip())

    return RuntimeStop(stop=_stop, running=_running, container=container_name)


def build_container_argv(
    runtime: str,
    scope: Scope,
    argv: list[str],
    inputs: dict[str, Any],
    workdir: str,
    *,
    extra_dirs: list[str] | None = None,
    extra_readonly_paths: list[str] | None = None,
    dataset_mounts: list[tuple[str, bool]] | None = None,
    run_as_host_user: bool = False,
    pin: bool = False,
    runs_here: bool = True,
    container_name: str | None = None,
    private_tmp_host: str | None = None,
    execution: ExecutionConfig | None = None,
) -> tuple[list[str], str | None]:
    """Wrap argv in a container-runtime invocation. Shared with the Slurm
    backend, which runs cabs under apptainer the same way a plain
    ContainerBackend would, just inside a batch job.

    Returns `(argv, image_digest)`. When `pin` is set (pinning on),
    the image reference in the argv is digest-pinned via `_pin_image`
    (pin-then-run: what executes is exactly what gets recorded) and
    `image_digest` is that `sha256:...` (or `None` when it couldn't be
    resolved). When `pin` is False (the default), the image runs by its
    original tag and `image_digest` is `None` -- no registry round-trip, no
    behaviour change from a plain container run.

    `scope` is the Cab or Scope being executed. For Cabs, bind mounts are
    derived from path-typed inputs. For bare Scopes (e.g. pysteps), all
    inputs are declared so no pattern matching is needed. The container
    image comes from `scope.image` in both cases.

    `extra_dirs` adds additional bind-mount directories beyond those
    derived from the scope's path-typed inputs (e.g. a pystep's runner
    script directory and source module directory).

    `dataset_mounts` adds canonical identity binds from the strict dataset
    backend plan. Its boolean is writable (``False`` emits ``:ro``), and
    contradictions with schema-derived mounts are refused.

    `run_as_host_user`, for docker/podman only, adds `--user uid:gid` plus
    `HOME=<workdir>` so bind-mounted outputs come out owned by the invoking
    host user instead of root -- the modern equivalent of stimela-classic's
    `/etc/passwd`-bind-mount trick. A *rootless* podman gets the `HOME` half
    only: it already runs the container as the invoking user, so `--user`
    would name an unmapped subuid inside the user namespace and make every
    write to a bind mount fail (see `_rootless`). Setting `HOME` to the (writable,
    bind-mounted) workdir covers the common case of tools that fall back to
    `getpwuid()` only when `$HOME` is unset; tools that need a real
    passwd/nss entry (e.g. `getpwnam`, some MPI stacks) can still fail --
    no bind-mount fully replaces `/etc/passwd` in Linux's user model. No-op
    for apptainer, which already runs as the host user.

    `runs_here` is False when the argv is being *compiled* for another host
    (a Slurm job script), which is what stops this host's cgroup delegation
    deciding what a compute node can enforce -- see `_resource_flags`.

    A step declaring a numeric `cpus` also gets `OMP_NUM_THREADS`,
    `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` (`THREAD_POOL_VARS`) set to
    that count rounded up, so the tool's thread pools match its quota --
    whether or not `--cpus` is emitted, unless `execution.limit_threads` is
    off. A value the user already set wins: forwarded with `--env`/`-e`
    (so it beats an image's own setting), or, for an apptainer-style
    `APPTAINERENV_` variable that already does, left alone. See
    `_thread_env_flags`.

    `execution` is the run's execution settings (`enforce_resources`,
    `limit_threads`), so a `--config` file reaches the argv. When None they
    are loaded from the default config file and environment -- and only for
    a step that declares resources, so a step that declares nothing never
    depends on that file being readable.

    `container_name` names the container (`--name`) under docker/podman, so
    that it can be stopped by name later -- see `container_stopper` for why
    those two runtimes need a handle at all. Ignored for apptainer-likes,
    which have no such flag and no such problem, and left unset by the
    offload compiler: a job script that runs on another host, possibly more
    than once, must not carry a name minted for one local run.
    """
    image = scope.image
    if not image:
        name = getattr(scope, "name", "<scope>")
        raise BackendError(f"'{name}' has no image, cannot run under {runtime}")

    limit_flags: list[str] = []
    thread_env: list[str] = []
    if scope.resources is not None:
        if execution is None:
            execution = AppConfig.load().execution
        limit_flags = _resource_flags(scope, runtime, execution=execution, runs_here=runs_here)
        thread_env = _thread_env_flags(scope, runtime, enabled=execution.limit_threads)

    # With pinning on, resolve (and digest-pin) the image before building
    # the argv, so the reference that runs is the one recorded. Otherwise run
    # the image by its original ref -- no resolution, no behaviour change.
    if pin:
        run_ref, digest = _pin_image(runtime, image)
    else:
        run_ref = image if runtime in _DOCKER_LIKE else _apptainer_image_uri(image)
        digest = None

    dir_modes = bind_dir_modes(scope, inputs, workdir)
    if extra_dirs:
        seen = {d for d, _ in dir_modes}
        for d in extra_dirs:
            if d not in seen:
                seen.add(d)
                dir_modes.append((d, True))  # extra dirs (runner/module) mount read-write
    if extra_readonly_paths:
        dir_modes = merge_dataset_mounts(dir_modes, [(path, False) for path in extra_readonly_paths], scope_name=getattr(scope, "name", "<scope>"))
    if dataset_mounts:
        dir_modes = merge_dataset_mounts(
            dir_modes,
            dataset_mounts,
            scope_name=getattr(scope, "name", "<scope>"),
        )

    # This is a separate, non-identity mount. Refuse any destination that
    # intersects an existing mount; later binds must not mask its permissions.
    if private_tmp_host is not None:
        destination = Path("/ninja-tmp")
        for source, _writable in dir_modes:
            target = Path(source).resolve()
            if destination == target or destination.is_relative_to(target) or target.is_relative_to(destination):
                raise BackendError(f"private container temp destination {destination} overlaps identity mount {target}")

    if runtime in _DOCKER_LIKE:
        mounts = [flag for d, w in dir_modes for flag in ("-v", f"{d}:{d}" if w else f"{d}:{d}:ro")]
        if private_tmp_host is not None:
            mounts += ["-v", f"{private_tmp_host}:/ninja-tmp:rw"]
        user_flags: list[str] = []
        if run_as_host_user:
            # `--user` is what a *root-daemon* runtime needs to stop writing
            # root-owned files into a bind mount. A rootless podman has no
            # such daemon: it already maps the container's root to the
            # invoking host user, so the flag's goal is met before it is
            # passed -- and passing it anyway asks for uid N *inside* the user
            # namespace, an unmapped subuid with no rights on the bind-mounted
            # host path, which turns every output write into EACCES. Emit only
            # the `HOME` half there; it is the flag, not the intent, that
            # doesn't apply.
            user_flags = [] if _rootless(runtime) else ["--user", f"{os.getuid()}:{os.getgid()}"]
            user_flags += ["-e", f"HOME={workdir}"]
        name_flags = ["--name", container_name] if container_name else []
        tmp_env = ["-e", "TMPDIR=/ninja-tmp"] if private_tmp_host is not None else []
        return [runtime, "run", "--rm", *name_flags, *user_flags, *tmp_env, *limit_flags, *thread_env, *mounts, "-w", workdir, run_ref, *argv], digest

    # apptainer
    binds = [flag for d, w in dir_modes for flag in ("--bind", f"{d}:{d}" if w else f"{d}:{d}:ro")]
    if private_tmp_host is not None:
        binds += ["--bind", f"{private_tmp_host}:/ninja-tmp:rw"]
    tmp_env = ["--env", "TMPDIR=/ninja-tmp"] if private_tmp_host is not None else []
    return [runtime, "exec", *tmp_env, *limit_flags, *thread_env, *binds, "--pwd", workdir, run_ref, *argv], digest


class ContainerBackend(Backend):
    """Backend that runs cabs via a container runtime (docker/podman/apptainer)."""

    takes_config = True

    def __init__(
        self,
        runtime: str,
        workdir: str | None = None,
        run_as_host_user: bool | None = None,
        config: AppConfig | None = None,
    ):
        """Initialize the backend for a given container runtime.

        Args:
            runtime: Runtime binary name, one of `CONTAINER_RUNTIMES`.
            workdir: Working directory to bind-mount and run inside. Defaults
                to the current working directory.
            run_as_host_user: Whether to run docker/podman containers as the
                invoking host user (see `build_container_argv`). Defaults to
                `AppConfig.backend.run_as_host_user` when not given.
            config: The run's configuration (dispatch passes the step's, so
                a `--config` file applies). Supplies the `run_as_host_user`
                default and the execution settings for every argv; when None,
                both come from the default config file and environment.

        Raises:
            ValueError: If `runtime` is not a supported container runtime.
        """
        if runtime not in CONTAINER_RUNTIMES:
            raise ValueError(f"unsupported container runtime '{runtime}'")
        self.runtime = runtime
        self.workdir = workdir or os.getcwd()
        self.execution = config.execution if config is not None else None
        if run_as_host_user is None:
            run_as_host_user = (config or AppConfig.load()).backend.run_as_host_user
        self.run_as_host_user = run_as_host_user

    def _wrap(
        self,
        cab: Cab,
        argv: list[str],
        inputs: dict[str, Any],
        *,
        pin: bool = False,
        cwd: str | None = None,
        container_name: str | None = None,
        dataset_plan: Any | None = None,
    ) -> tuple[list[str], str | None]:
        return build_container_argv(
            self.runtime,
            cab,
            argv,
            inputs,
            cwd or self.workdir,
            run_as_host_user=self.run_as_host_user,
            pin=pin,
            container_name=container_name,
            dataset_mounts=[(str(mount.source), mount.writable) for mount in dataset_plan.mounts] if dataset_plan is not None else None,
            execution=self.execution,
        )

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
        """Run a cab's argv inside the configured container runtime.

        Args:
            cab: The cab being executed.
            argv: Resolved command-line arguments to run inside the container.
            inputs: Prepared inputs dict used to derive bind mounts.
            label: Label used for streamed output lines. Defaults to `cab.name`.
            stream: Whether to stream stdout/stderr live as the process runs.
            pin: Digest-pin the image before running (pinning on).
            cwd: Working directory to bind-mount and run inside (e.g. a step
                sandbox), overriding the backend's `workdir` for this run.
            dataset_plan: Strict dataset namespace plan created under the
                workflow lifecycle, or ``None`` for an ordinary cab.

        Returns:
            The completed `BackendRun` (never raises on non-zero exit).
        """
        container_name = new_container_name() if self.runtime in _DOCKER_LIKE else None
        full_argv, image_digest = self._wrap(cab, argv, inputs, pin=pin, cwd=cwd, container_name=container_name, dataset_plan=dataset_plan)
        run = run_streaming(
            full_argv,
            label=label or cab.name,
            stream=stream,
            stop=container_stopper(self.runtime, container_name),
            keep_matching=tuple(cab.wranglers),
        )
        run.image_digest = image_digest
        run.containerized = True
        if not run.success:
            hint = cgroup_failure_hint(run.stderr, self.runtime)
            if hint:
                logger.error("%s: %s", label or cab.name, hint)
        return run


@register
class DockerBackend(ContainerBackend):
    """Container backend that shells out to `docker`."""

    name = "docker"

    def __init__(self, workdir: str | None = None, run_as_host_user: bool | None = None, config: AppConfig | None = None):
        """Initialize a Docker-backed container backend.

        Args:
            workdir: Working directory to bind-mount and run inside.
            run_as_host_user: Whether to run as the invoking host user.
            config: The run's configuration; see `ContainerBackend`.
        """
        super().__init__("docker", workdir, run_as_host_user, config)


@register
class PodmanBackend(ContainerBackend):
    """Container backend that shells out to `podman`."""

    name = "podman"

    def __init__(self, workdir: str | None = None, run_as_host_user: bool | None = None, config: AppConfig | None = None):
        """Initialize a Podman-backed container backend.

        Args:
            workdir: Working directory to bind-mount and run inside.
            run_as_host_user: Whether to run as the invoking host user.
            config: The run's configuration; see `ContainerBackend`.
        """
        super().__init__("podman", workdir, run_as_host_user, config)


@register
class ApptainerBackend(ContainerBackend):
    """Container backend that shells out to `apptainer`."""

    name = "apptainer"

    def __init__(self, workdir: str | None = None, run_as_host_user: bool | None = None, config: AppConfig | None = None):
        """Initialize an Apptainer-backed container backend.

        Args:
            workdir: Working directory to bind-mount and run inside.
            run_as_host_user: Ignored for apptainer (always runs as host user).
            config: The run's configuration; see `ContainerBackend`.
        """
        super().__init__("apptainer", workdir, run_as_host_user, config)


@register
class SingularityBackend(ContainerBackend):
    """Container backend that shells out to `singularity`.

    Apptainer under its former name -- same CLI, same flags, same
    `docker://` handling (see `_APPTAINER_LIKE`). Registered separately so
    the name people actually have on their HPC site is the name they can
    pass, and so `singularity` is the binary invoked on sites where that is
    the only one installed.
    """

    name = "singularity"

    def __init__(self, workdir: str | None = None, run_as_host_user: bool | None = None, config: AppConfig | None = None):
        """Initialize a Singularity-backed container backend.

        Args:
            workdir: Working directory to bind-mount and run inside.
            run_as_host_user: Ignored for singularity (always runs as host user).
            config: The run's configuration; see `ContainerBackend`.
        """
        super().__init__("singularity", workdir, run_as_host_user, config)
