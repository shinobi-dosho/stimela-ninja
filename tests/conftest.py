import importlib
import sys
from pathlib import Path

import pytest

from shinobi.backends.native import NativeBackend


@pytest.fixture(autouse=True)
def _isolate_worker_imports():
    # Direct worker calls emulate a separate process but add staged code roots
    # to this interpreter. Restore those imports without unloading unrelated
    # third-party modules (notably extension modules with process-wide state).
    original_path = sys.path[:]
    original_modules = sys.modules.copy()
    test_package = sys.modules.get("tests")
    test_paths = list(test_package.__path__) if test_package is not None else None
    yield
    if sys.path == original_path:
        return
    added_roots = [Path(path).resolve() for path in sys.path if path not in original_path]
    sys.path[:] = original_path
    for name, module in list(sys.modules.items()):
        source = getattr(module, "__file__", None)
        if isinstance(source, str) and any(Path(source).resolve().is_relative_to(root) for root in added_roots):
            if name in original_modules:
                sys.modules[name] = original_modules[name]
            else:
                del sys.modules[name]
            parent_name, _, child = name.rpartition(".")
            parent = sys.modules.get(parent_name)
            if parent is not None and getattr(parent, child, None) is module:
                if name in original_modules:
                    setattr(parent, child, original_modules[name])
                else:
                    delattr(parent, child)
    if test_package is not None:
        sys.modules["tests"] = test_package
        # Namespace paths can recalculate against staged roots while the
        # worker runs; restoring sys.path alone does not restore that cache.
        test_package.__path__ = test_paths
    importlib.invalidate_caches()


@pytest.fixture(autouse=True)
def _native_test_backend(monkeypatch):
    # Host-only tools and in-process Python fixtures should not require a
    # container runtime. Tests of the production default clear this override.
    monkeypatch.setenv("SHINOBI_BACKEND__DEFAULT", "native")


@pytest.fixture(autouse=True)
def _isolate_runtime_paths(tmp_path_factory, monkeypatch):
    # Keep manifests, sandboxes and ownership outside the test's workspace:
    # cleanup/harvest tests may remove or inspect everything under tmp_path.
    # One numbered root avoids three scans of the growing pytest temp tree.
    root = tmp_path_factory.mktemp("runtime")
    for name in ("runs", "work", "ownership"):
        (root / name).mkdir()
    monkeypatch.setenv("SHINOBI_PROVENANCE__DIR", str(root / "runs"))
    monkeypatch.setenv("SHINOBI_SANDBOX__DIR", str(root / "work"))
    # Retain real cross-workflow admission within each test, without claims
    # leaking to another test or the production ~/.shinobi registry.
    monkeypatch.setenv("SHINOBI_OWNERSHIP_REGISTRY", str(root / "ownership" / "owners.json"))


@pytest.fixture(autouse=True)
def _no_host_config(tmp_path_factory, monkeypatch):
    # The developer's own ~/.shinobi/config.yml must not decide what a test
    # sees. Both names, because `AppConfig.load()` without a file rebinds the
    # second to the first; this also undoes the rebinding `load(config_file=)`
    # leaves behind, which the next test would otherwise inherit.
    from shinobi import config

    missing = tmp_path_factory.getbasetemp() / "no-host-config" / "config.yml"
    monkeypatch.setattr(config, "DEFAULT_CONFIG_FILE", missing)
    monkeypatch.setattr(config.AppConfig, "_config_file", missing)


@pytest.fixture
def child_home(tmp_path_factory, monkeypatch):
    # `_no_host_config` for a test that runs ninja in a process of its own,
    # which no monkeypatch reaches. Not autouse: a live container test needs
    # the real home, where podman keeps its images and apptainer its cache.
    # CI puts an unreadable config in the real one, so forgetting this fails.
    monkeypatch.setenv("HOME", str(tmp_path_factory.mktemp("home")))


@pytest.fixture(autouse=True)
def _offline_digest_resolution(monkeypatch):
    # Image-digest resolution shells out to a registry/daemon. Neutralize all
    # resolvers by default so the suite never touches the network (steps run
    # unpinned); tests that care re-patch a specific resolver explicitly.
    from shinobi.backends import container

    for name in ("_registry_api_digest", "_registry_digest", "_docker_digest"):
        monkeypatch.setattr(container, name, lambda *a, **k: None)


@pytest.fixture(autouse=True)
def _full_cgroup_delegation(monkeypatch):
    # What a rootless runtime may enforce is a property of the *developer's*
    # systemd session (see resources.delegated_controllers) -- a laptop with
    # only `memory pids` delegated would otherwise make every apptainer
    # limit assertion fail there and pass in CI, for no reason to do with the
    # code. Pin it to "everything delegated"; the tests that care about
    # partial delegation patch this themselves.
    from shinobi.backends import container

    monkeypatch.setattr(container, "delegated_controllers", lambda *a, **k: frozenset({"cpu", "memory", "pids", "io"}))


@pytest.fixture
def no_thread_env(monkeypatch):
    # Container argv carries the thread-pool variables unless the *developer's*
    # environment already sets them (see container._thread_env_flags) -- clear
    # every spelling the precedence reads, and the opt-out, so assertions on
    # the emitted flags don't depend on the shell the suite runs in.
    from shinobi.resources import THREAD_POOL_VARS

    for var in THREAD_POOL_VARS:
        for name in (var, f"APPTAINERENV_{var}", f"SINGULARITYENV_{var}"):
            monkeypatch.delenv(name, raising=False)
    for name in ("APPTAINER_CLEANENV", "SINGULARITY_CLEANENV", "APPTAINER_CONTAINALL", "SINGULARITY_CONTAINALL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("SHINOBI_EXECUTION__LIMIT_THREADS", raising=False)


@pytest.fixture
def container_double(monkeypatch):
    """Register a stand-in container backend under "docker" and "record". It
    launches nothing, but reports a containerized run and pins like a real one:
    `pins` holds the `pin` each run received, `pinned_images` every image
    handed to `_pin_image`.
    """
    from shinobi.backends import container
    from shinobi.backends.recording import RecordingBackend
    from shinobi.results import BackendRun
    from shinobi.steps.dispatch import _STEP_BACKENDS

    class ContainerDouble(RecordingBackend):
        digest = "sha256:" + "b" * 64

        def __init__(self):
            super().__init__()
            self.pins = []
            self.pinned_images = []

        def run(self, cab, argv, inputs, *, pin=False, **kwargs):
            super().run(cab, argv, inputs, pin=pin, **kwargs)
            self.pins.append(pin)
            digest = container._pin_image("docker", cab.image)[1] if pin else None
            return BackendRun(returncode=0, stdout="", stderr="", image_digest=digest, containerized=True)

    double = ContainerDouble()

    def pin_image(runtime, image):
        double.pinned_images.append(image)
        return f"{image}@{double.digest}", double.digest

    monkeypatch.setattr(container, "_pin_image", pin_image)
    for name in ("docker", "record"):
        monkeypatch.setitem(_STEP_BACKENDS, name, double)
    return double


@pytest.fixture
def native():
    return NativeBackend()


@pytest.fixture
def venv_backend():
    from shinobi.backends.venv import VenvBackend, venv_digest

    # venv_digest is lru_cached on the venv path; per-test venvs live in fresh
    # tmp dirs so paths don't collide, but clear it anyway for isolation.
    venv_digest.cache_clear()
    return VenvBackend()


@pytest.fixture
def make_venv(tmp_path):
    """Build a throwaway virtualenv and return its path. Optionally drops an
    executable tool script into its bin/, and/or a stub package into its
    site-packages (offline -- no pip install), so tests can prove venv-only
    imports without touching the network.
    """
    import subprocess
    import sys

    def _make(name: str = "venv", *, tool: tuple[str, str] | None = None, package: tuple[str, str, str] | None = None):
        venv = tmp_path / name
        # --without-pip: the venv backend reads distributions via stdlib
        # importlib.metadata, never pip, so bootstrapping pip is wasted time.
        subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv)], check=True, capture_output=True)
        if tool is not None:
            tool_name, body = tool
            script = venv / "bin" / tool_name
            script.write_text(body)
            script.chmod(0o755)
        if package is not None:
            mod_name, version, source = package
            site = next((venv / "lib").glob("python*")) / "site-packages"
            (site / f"{mod_name}.py").write_text(source)
            dist = site / f"{mod_name}-{version}.dist-info"
            dist.mkdir(parents=True, exist_ok=True)
            (dist / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {mod_name}\nVersion: {version}\n")
        return venv

    return _make
