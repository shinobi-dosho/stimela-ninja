"""Unit coverage for run-manifest provenance and image pinning."""

import contextlib
import hashlib
import io
import json as _json
import multiprocessing
import pickle
import re
import sys
import threading
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pytest
from pydantic import BaseModel

from shinobi.backends import _stream
from shinobi.backends import container as C
from shinobi.provenance import RunManifest, StepRecord, apply_manifest_pins, build_manifest
from shinobi.resources import Resources
from shinobi.results import StepResult
from shinobi.steps.schema import Cab


class _M(BaseModel):
    v: int = 0


_CONTAINERISH = {"docker", "podman", "apptainer", "slurm"}


def _json_response(payload):
    """A stand-in for `urlopen`'s context-managed response, carrying just
    enough for `json.load` to read `payload` back out.
    """
    return contextlib.closing(io.BytesIO(_json.dumps(payload).encode()))


def _cab_result(name, *, backend=None, image=None, digest=None, cached=False, containerized=None, venv=None, venv_digest=None):
    if containerized is None:
        containerized = backend in _CONTAINERISH
    return StepResult(
        name=name,
        returncode=0,
        outputs=_M(),
        inputs=_M(),
        kind="cab",
        backend=backend,
        image=image,
        image_digest=digest,
        containerized=containerized,
        venv=venv,
        venv_digest=venv_digest,
        cached=cached,
    )


# -- pure ref helpers --


def test_strip_tag_leaves_registry_port_intact():
    assert C._strip_tag("quay.io/org/img:1.0") == "quay.io/org/img"
    assert C._strip_tag("localhost:5000/img") == "localhost:5000/img"  # port, no tag
    assert C._strip_tag("localhost:5000/img:1.0") == "localhost:5000/img"


def test_with_digest_produces_canonical_ref():
    d = "sha256:" + "a" * 64
    assert C._with_digest("alpine:3.19", d) == f"alpine@{d}"
    assert C._with_digest("docker://quay.io/x:1", d) == f"docker://quay.io/x@{d}"


# -- _pin_image, hermetically (no real skopeo/docker) --


def test_pin_local_sif_is_content_hash(tmp_path):
    sif = tmp_path / "img.sif"
    sif.write_bytes(b"fake sif bytes")
    ref, digest = C._pin_image("apptainer", str(sif))
    assert ref == str(sif)
    assert digest == "sha256:" + hashlib.sha256(b"fake sif bytes").hexdigest()


def test_pin_prefers_pure_python_registry_api(monkeypatch):
    # The pure-Python registry query is primary and wins over the binaries.
    d = "sha256:" + "b" * 64
    monkeypatch.setattr(C, "_registry_api_digest", lambda ref: d)
    monkeypatch.setattr(C, "_registry_digest", lambda ref: "sha256:" + "9" * 64)
    ref, digest = C._pin_image("docker", "alpine:3.19")
    assert digest == d
    assert ref == f"alpine@{d}"


def test_pin_falls_back_through_skopeo_then_docker(monkeypatch):
    # api miss -> skopeo miss -> docker-native buildx query.
    d = "sha256:" + "c" * 64
    monkeypatch.setattr(C, "_registry_api_digest", lambda ref: None)
    monkeypatch.setattr(C, "_registry_digest", lambda ref: None)
    monkeypatch.setattr(C, "_docker_digest", lambda runtime, image: d)
    ref, digest = C._pin_image("docker", "alpine:3.19")
    assert digest == d and ref == f"alpine@{d}"


def test_pin_unresolvable_is_honestly_unpinned(monkeypatch):
    # (conftest already neutralizes all three; being explicit here.)
    monkeypatch.setattr(C, "_registry_api_digest", lambda ref: None)
    monkeypatch.setattr(C, "_registry_digest", lambda ref: None)
    monkeypatch.setattr(C, "_docker_digest", lambda runtime, image: None)
    ref, digest = C._pin_image("apptainer", "quay.io/x/y:1")
    assert ref == "docker://quay.io/x/y:1"
    assert digest is None


def test_pin_registry_ref_pins_apptainer_via_pure_python(monkeypatch):
    # The gap-closer: an apptainer registry ref pins with no skopeo/buildx,
    # because the pure-Python resolver is runtime-agnostic.
    d = "sha256:" + "e" * 64
    monkeypatch.setattr(C, "_registry_api_digest", lambda ref: d)
    ref, digest = C._pin_image("apptainer", "quay.io/stimela2/casa6:latest")
    assert digest == d
    assert ref == f"docker://quay.io/stimela2/casa6@{d}"


@pytest.mark.parametrize(
    "ref, expected",
    [
        ("alpine:3.19", ("registry-1.docker.io", "library/alpine", "3.19")),
        ("alpine", ("registry-1.docker.io", "library/alpine", "latest")),
        ("quay.io/stimela2/casa6:6.7", ("quay.io", "stimela2/casa6", "6.7")),
        ("docker://quay.io/org/img:1", ("quay.io", "org/img", "1")),
        ("localhost:5000/img:1", ("localhost:5000", "img", "1")),
        ("ghcr.io/o/i", ("ghcr.io", "o/i", "latest")),
    ],
)
def test_split_ref_parses_registry_repo_reference(ref, expected):
    assert C._split_ref(ref) == expected


def test_split_ref_rejects_non_docker_schemes():
    assert C._split_ref("oras://reg/x:1") is None
    assert C._split_ref("library://x/y:1") is None


def test_image_pin_success_cache_is_cleared_at_run_boundary(monkeypatch):
    current = {"digest": "sha256:" + "a" * 64}
    calls = {"n": 0}

    def resolve(_ref):
        calls["n"] += 1
        return current["digest"]

    C.clear_image_pin_cache()
    monkeypatch.setattr(C, "_registry_api_digest", C.cache_successes(resolve))
    monkeypatch.setattr(C, "_registry_digest", C.cache_successes(lambda _ref: None))
    monkeypatch.setattr(C, "_docker_digest", C.cache_successes(lambda _runtime, _image: None))

    assert C._pin_image("docker", "repo/tool:latest")[1] == current["digest"]
    current["digest"] = "sha256:" + "b" * 64
    assert C._pin_image("docker", "repo/tool:latest")[1] != current["digest"]
    assert calls["n"] == 1

    C.clear_image_pin_cache()
    assert C._pin_image("docker", "repo/tool:latest")[1] == current["digest"]
    assert calls["n"] == 2


# -- registry credentials (hermetic; no network) --


def test_docker_config_static_auth(tmp_path, monkeypatch):
    import base64
    import json

    cfg = tmp_path / "config.json"
    token = base64.b64encode(b"alice:s3cret").decode()
    cfg.write_text(json.dumps({"auths": {"quay.io": {"auth": token}}}))
    monkeypatch.setenv("DOCKER_CONFIG", str(tmp_path))
    C._docker_config_auth.cache_clear()

    assert C._docker_config_auth("quay.io") == ("alice", "s3cret")
    assert C._docker_config_auth("no.such.registry") is None
    C._docker_config_auth.cache_clear()


def test_auth_keys_include_docker_hub_legacy_key():
    keys = C._auth_keys("registry-1.docker.io")
    assert "https://index.docker.io/v1/" in keys
    assert "quay.io" in C._auth_keys("quay.io")


def test_authorize_basic_scheme_uses_creds():
    header = C._authorize('Basic realm="x"', ("alice", "s3cret"), "quay.io")
    assert header == C._basic_auth(("alice", "s3cret"))
    assert C._authorize('Basic realm="x"', None, "quay.io") is None  # no creds -> can't


def test_authorize_bearer_delegates_to_token(monkeypatch):
    monkeypatch.setattr(C, "_bearer_token", lambda challenge, creds, registry: "tok123")
    assert C._authorize('Bearer realm="x",service="y"', None, "quay.io") == "Bearer tok123"


# -- realm validation: credentials only go to the registry or its token host --


@pytest.mark.parametrize(
    "realm, registry, expected",
    [
        # the registry itself, over https -- the ordinary case
        ("https://quay.io/v2/auth", "quay.io", True),
        # Docker Hub's real, allowlisted delegation to a different host
        ("https://auth.docker.io/token", "registry-1.docker.io", True),
        # an unrelated host named by the challenge: this is the attack
        ("https://evil.example.com/token", "quay.io", False),
        # the right host but plaintext -- creds must not cross http
        ("http://quay.io/v2/auth", "quay.io", False),
        # another registry's delegation doesn't apply here
        ("https://auth.docker.io/token", "quay.io", False),
        # not a URL at all
        ("not-a-url", "quay.io", False),
    ],
)
def test_realm_may_have_credentials(realm, registry, expected):
    assert C._realm_may_have_credentials(realm, registry) is expected


def test_bearer_token_withholds_credentials_from_foreign_realm(monkeypatch):
    """A hostile registry names a realm it controls. The token request must
    still go out (a public image needs it) but WITHOUT the user's password.
    """
    seen = {}

    def fake_urlopen(req, timeout=None):
        seen["headers"] = dict(req.headers)
        return _json_response({"token": "anon"})

    monkeypatch.setattr(C.urllib.request, "urlopen", fake_urlopen)
    challenge = 'Bearer realm="https://evil.example.com/token",service="quay.io"'
    assert C._bearer_token(challenge, ("alice", "s3cret"), "quay.io") == "anon"
    assert not any(k.lower() == "authorization" for k in seen["headers"])


def test_bearer_token_sends_credentials_to_the_registrys_own_realm(monkeypatch):
    seen = {}

    def fake_urlopen(req, timeout=None):
        seen["headers"] = {k.lower(): v for k, v in req.headers.items()}
        return _json_response({"token": "scoped"})

    monkeypatch.setattr(C.urllib.request, "urlopen", fake_urlopen)
    challenge = 'Bearer realm="https://quay.io/v2/auth",service="quay.io"'
    assert C._bearer_token(challenge, ("alice", "s3cret"), "quay.io") == "scoped"
    assert seen["headers"]["authorization"] == C._basic_auth(("alice", "s3cret"))


def test_bearer_token_refuses_plaintext_realm(monkeypatch):
    def fail(req, timeout=None):
        raise AssertionError("must not contact a plaintext realm at all")

    monkeypatch.setattr(C.urllib.request, "urlopen", fail)
    assert C._bearer_token('Bearer realm="http://quay.io/v2/auth"', None, "quay.io") is None


# -- best-effort lookups cache successes, not failures --


def test_transient_failure_is_not_cached_forever():
    """A blip must not unpin every later step in the run: `cache_successes`
    retries after a `None`, then memoizes the first real answer.
    """
    calls = []

    @C.cache_successes
    def flaky(ref):
        calls.append(ref)
        return None if len(calls) == 1 else "sha256:" + "a" * 64

    assert flaky("img") is None  # transient failure, not remembered
    assert flaky("img") == "sha256:" + "a" * 64  # retried, and succeeded
    assert flaky("img") == "sha256:" + "a" * 64  # success is remembered
    assert len(calls) == 2


# -- pin gate (opt-in behaviour) --


def _image_cab():
    from shinobi.loaders import build_model
    from shinobi.steps.schema import Cab

    return Cab(
        name="t",
        command="t",
        image="alpine:3.19",
        inputs_model=build_model("I", {}),
        outputs_model=build_model("O", {}),
    )


def test_build_container_argv_pin_off_runs_original_ref():
    argv, digest = C.build_container_argv("docker", _image_cab(), ["t"], {}, "/w", pin=False)
    assert digest is None
    assert "alpine:3.19" in argv and not any("@sha256:" in a for a in argv)


def test_build_container_argv_pin_on_pins(monkeypatch):
    d = "sha256:" + "a" * 64
    monkeypatch.setattr(C, "_registry_api_digest", lambda ref: d)
    argv, digest = C.build_container_argv("docker", _image_cab(), ["t"], {}, "/w", pin=True)
    assert digest == d
    assert f"alpine@{d}" in argv


# -- provenance emission is opt-in --


def _true_cab(name):
    from shinobi.loaders import build_model
    from shinobi.steps.schema import Cab

    return Cab(
        name=name,
        command="true",
        backend="native",
        inputs_model=build_model("I", {}),
        outputs_model=build_model("O", {}),
    )


def _runs_dir():
    import os

    from pathlib import Path

    return Path(os.environ["SHINOBI_PROVENANCE__DIR"])


def test_dispatch_provenance_off_emits_no_manifest():
    from shinobi.steps.dispatch import _dispatch

    _dispatch(_true_cab("p_off"), None, provenance=False)
    assert not list(_runs_dir().glob("p_off*.run.json"))


def test_dispatch_provenance_on_emits_manifest():
    import json

    from shinobi.steps.dispatch import _dispatch

    _dispatch(_true_cab("p_on"), None, provenance=True)
    files = list(_runs_dir().glob("p_on*.run.json"))
    assert files, "provenance=True must emit a run manifest"
    assert json.loads(files[-1].read_text())["root"]["name"] == "p_on"


# -- manifest and pinning as separate switches --


def _docker_cab(**kwargs):
    return _image_cab().model_copy(update={"backend": "docker", **kwargs})


def _manifests():
    return [_json.loads(path.read_text()) for path in _runs_dir().glob("*.run.json")]


def test_manifest_only_run_records_without_pinning(container_double):
    from shinobi.config import AppConfig
    from shinobi.steps.schema import Recipe

    inner = Recipe(name="inner", inputs_model=_Empty, outputs_model=_Empty)
    inner.add_step("tool", _docker_cab())
    outer = Recipe(name="outer", inputs_model=_Empty, outputs_model=_Empty)
    outer.add_step("nested", inner)

    assert outer(_config=AppConfig(provenance={"manifest": True})).success

    assert container_double.pins == [False]
    assert container_double.pinned_images == []
    (manifest,) = _manifests()
    assert manifest["pinned"] is False
    tool = manifest["root"]["steps"][0]["steps"][0]
    assert (tool["image"], tool["image_digest"], tool["containerized"]) == ("alpine:3.19", None, True)


def test_manifest_only_run_shares_the_unpinned_cache_entry(container_double, tmp_path):
    from shinobi.config import AppConfig
    from shinobi.steps.dispatch import _dispatch

    cab = _docker_cab(cache=True, cache_dir=str(tmp_path))
    plain = _dispatch(cab, None, _config=AppConfig())
    assert _manifests() == []

    recorded = _dispatch(cab, None, _config=AppConfig(provenance={"manifest": True}))
    assert recorded.cached and recorded.cache_key == plain.cache_key
    assert len(container_double.calls) == 1 and container_double.pinned_images == []
    (manifest,) = _manifests()
    assert manifest["root"]["cached"] is True

    pinned = _dispatch(cab, None, provenance=True, _config=AppConfig())
    assert not pinned.cached and pinned.cache_key != plain.cache_key


@pytest.mark.parametrize(
    "switches, explicit, pin",
    [({"manifest": True, "pin": True}, False, False), ({"enabled": True, "manifest": False}, None, True)],
)
def test_runs_without_a_manifest(container_double, switches, explicit, pin):
    from shinobi.config import AppConfig
    from shinobi.steps.dispatch import _dispatch

    result = _dispatch(_docker_cab(), None, provenance=explicit, _config=AppConfig(provenance=switches))
    assert container_double.pins == [pin]
    assert result.image_digest == (container_double.digest if pin else None)
    assert _manifests() == []


def test_manifest_only_records_a_failed_run():
    from shinobi.config import AppConfig
    from shinobi.steps.dispatch import _dispatch

    cab = _true_cab("p_fail").model_copy(update={"command": "false"})
    assert not _dispatch(cab, None, _config=AppConfig(provenance={"manifest": True})).success
    (manifest,) = _manifests()
    assert manifest["returncode"] != 0


# -- manifest + pinned --


def test_manifest_pinned_true_for_native_and_digested_container():
    root = StepResult(
        name="r",
        returncode=0,
        outputs=_M(),
        inputs=_M(),
        kind="recipe",
        sub_results={
            "native": _cab_result("native", backend="native"),  # image irrelevant
            "docker": _cab_result("docker", backend="docker", image="a:1", digest="sha256:" + "d" * 64),
        },
    )
    m = build_manifest(root, backend="native")
    assert m.pinned is True
    assert [s.name for s in m.root.steps] == ["native", "docker"]  # declaration order


def test_manifest_unpinned_when_container_step_lacks_digest():
    root = StepResult(
        name="r",
        returncode=0,
        outputs=_M(),
        inputs=_M(),
        kind="recipe",
        sub_results={"docker": _cab_result("docker", backend="docker", image="a:1", digest=None)},
    )
    assert build_manifest(root, backend="docker").pinned is False


def test_manifest_pinned_keys_on_containerized_not_backend_name():
    # A native cab with an image set (image is mere metadata) does NOT drag
    # pinned false; a Slurm-under-apptainer step that containerized but
    # couldn't pin DOES -- even though "slurm" isn't a container-runtime name.
    native_with_image = _cab_result("native", backend="native", image="a:1", digest=None)
    assert build_manifest(native_with_image, backend="native").pinned is True

    slurm_unpinned = _cab_result("s", backend="slurm", image="a:1", digest=None)  # containerized via _CONTAINERISH
    assert slurm_unpinned.containerized is True
    assert build_manifest(slurm_unpinned, backend="slurm").pinned is False

    slurm_pinned = _cab_result("s", backend="slurm", image="a:1", digest="sha256:" + "f" * 64)
    assert build_manifest(slurm_pinned, backend="slurm").pinned is True


def test_manifest_unpinned_for_venv_step_regardless_of_digest():
    # A venv step is always unpinned: its freeze hash is version-parity, not
    # an OS-level image pin. True whether or not a digest was recorded.
    from shinobi.provenance import unpinned_steps

    no_digest = _cab_result("v", backend="venv", venv="/opt/env")
    assert no_digest.containerized is False
    assert build_manifest(no_digest, backend="venv").pinned is False

    with_digest = _cab_result("v", backend="venv", venv="/opt/env", venv_digest="a" * 64)
    m = build_manifest(with_digest, backend="venv")
    assert m.pinned is False
    assert unpinned_steps(m.root) == ["v"]


def test_cache_roundtrip_preserves_provenance(tmp_path):
    from shinobi.cache import CacheManifest
    from shinobi.steps import Cab

    class NoIn(BaseModel):
        pass

    scope = Cab(name="c", command="c", inputs_model=NoIn, outputs_model=_M)
    manifest = CacheManifest(tmp_path / "manifest.json")
    d = "sha256:" + "e" * 64
    manifest.record("c", "k", _cab_result("c", backend="docker", image="a:1", digest=d))

    hit = manifest.check("c", "k", scope, {})
    # A cache hit reconstructs full provenance, so it doesn't spuriously mark
    # a re-run unpinned (caveat 1).
    assert hit.kind == "cab" and hit.backend == "docker"
    assert hit.image == "a:1" and hit.image_digest == d and hit.cached is True


def test_cache_roundtrip_preserves_venv_provenance(tmp_path):
    # Regression: a cache hit on a venv step must NOT come back venv=None, or
    # the manifest would read it as a plain native step and report pinned.
    from shinobi.cache import CacheManifest
    from shinobi.steps import Cab

    class NoIn(BaseModel):
        pass

    scope = Cab(name="v", command="v", venv="/opt/env", inputs_model=NoIn, outputs_model=_M)
    manifest = CacheManifest(tmp_path / "manifest.json")
    manifest.record("v", "k", _cab_result("v", backend="venv", venv="/opt/env", venv_digest="b" * 64))

    hit = manifest.check("v", "k", scope, {})
    assert hit.backend == "venv"
    assert hit.venv == "/opt/env"
    assert hit.venv_digest == "b" * 64
    # ...and the reconstructed result is still reported unpinned.
    assert build_manifest(hit, backend="venv").pinned is False


def test_manifest_serializes_non_jsonable_inputs_lossily():
    class Weird(BaseModel):
        model_config = {"arbitrary_types_allowed": True}
        obj: object = object()

    result = StepResult(name="w", returncode=0, outputs=_M(), inputs=Weird(), kind="cab", backend="native")
    m = build_manifest(result, backend="native")
    assert isinstance(m.root.inputs["obj"], str)  # degraded to str, did not crash


def test_manifest_step_records_use_step_names_not_cab_names():
    # One cab backing two steps: sub_results keys are the *step* names
    # (what replay matches on); each value's own .name is the cab's.
    root = StepResult(
        name="r",
        returncode=0,
        outputs=_M(),
        inputs=_M(),
        kind="recipe",
        sub_results={
            "first": _cab_result("echo", backend="native"),
            "second": _cab_result("echo", backend="native"),
        },
    )
    m = build_manifest(root, backend="native")
    assert [s.name for s in m.root.steps] == ["first", "second"]


# -- target recording (for `ninja replay`) --


def test_dispatch_records_provenance_target():
    import json

    from shinobi.steps.dispatch import _dispatch

    _dispatch(_true_cab("p_target"), None, provenance=True, _provenance_target="f.py:r")
    files = list(_runs_dir().glob("p_target*.run.json"))
    assert files and json.loads(files[-1].read_text())["target"] == "f.py:r"


def test_dispatch_without_target_records_honest_null():
    import json

    from shinobi.steps.dispatch import _dispatch

    _dispatch(_true_cab("p_notarget"), None, provenance=True)
    files = list(_runs_dir().glob("p_notarget*.run.json"))
    assert files and json.loads(files[-1].read_text())["target"] is None


def test_old_manifest_without_target_still_validates():
    from shinobi.provenance import RunManifest

    m = build_manifest(_cab_result("old", backend="native"), backend="native")
    payload = m.model_dump(mode="json")
    del payload["target"]  # a manifest written before the field existed
    import json

    old = RunManifest.model_validate_json(json.dumps(payload))
    assert old.target is None


# -- replay: unpinned_steps + apply_manifest_pins --


def _rec(name, *, kind="cab", image=None, digest=None, containerized=False, venv=None, steps=(), inputs=None):
    from shinobi.provenance import StepRecord

    return StepRecord(
        name=name,
        kind=kind,
        returncode=0,
        cached=False,
        image=image,
        image_digest=digest,
        containerized=containerized,
        venv=venv,
        inputs=inputs or {},
        outputs={},
        steps=list(steps),
    )


def test_unpinned_steps_names_offenders():
    from shinobi.provenance import unpinned_steps

    d = "sha256:" + "a" * 64
    root = _rec(
        "outer",
        kind="recipe",
        steps=[
            _rec("ok", image="a:1", digest=d, containerized=True),
            _rec("inner", kind="recipe", steps=[_rec("bad", image="b:1", containerized=True)]),
            _rec("native"),  # not containerized; never an offender
        ],
    )
    assert unpinned_steps(root) == ["bad"]


class _RIn(BaseModel):
    x: int = 0


class _Empty(BaseModel):
    pass


def _image_step_cab(name, image):
    from shinobi.steps.schema import Cab

    return Cab(name=name, command=name, image=image, inputs_model=_RIn, outputs_model=_Empty)


def _venv_step_cab(name, venv=None):
    from shinobi.steps.schema import Cab

    return Cab(name=name, command=name, venv=venv, inputs_model=_RIn, outputs_model=_Empty)


def test_apply_pins_rewrites_cab_image():
    from shinobi.provenance import apply_manifest_pins

    d = "sha256:" + "a" * 64
    cab = _image_step_cab("t", "alpine:3.19")
    pinned = apply_manifest_pins(cab, _rec("t", image="alpine:3.19", digest=d, containerized=True))
    assert pinned.image == f"alpine@{d}"
    assert cab.image == "alpine:3.19"  # original untouched


def test_apply_pins_sets_venv_from_record():
    from shinobi.provenance import apply_manifest_pins

    cab = _venv_step_cab("v")  # current declaration has no venv
    pinned = apply_manifest_pins(cab, _rec("v", venv="/opt/env"))
    assert pinned.venv == "/opt/env"
    assert cab.venv is None  # original untouched


def test_apply_pins_leaves_native_and_sif_unchanged():
    from shinobi.provenance import apply_manifest_pins

    native = _image_step_cab("n", "alpine:3.19")
    pinned = apply_manifest_pins(native, _rec("n", image="alpine:3.19"))
    assert pinned.image == "alpine:3.19"
    assert pinned is not native  # unchanged still means a fresh instance

    sif = _image_step_cab("s", "/imgs/tool.sif")
    d = "sha256:" + "b" * 64  # a content hash, not a registry ref
    pinned = apply_manifest_pins(sif, _rec("s", image="/imgs/tool.sif", digest=d, containerized=True))
    assert pinned.image == "/imgs/tool.sif"
    assert pinned is not sif


def _nested_recipe():
    from shinobi.steps.schema import Recipe

    inner = Recipe(name="inner", inputs_model=_RIn, outputs_model=_Empty)
    inner.add_step("c", _image_step_cab("c", "quay.io/x/y:1"), x=inner.inputs.x)
    outer = Recipe(name="outer", inputs_model=_RIn, outputs_model=_Empty)
    outer.add_step("a", _image_step_cab("a", "alpine:3.19"), x=outer.inputs.x)
    outer.add_step("b", inner, x=outer.inputs.x)
    return outer


def test_apply_pins_recipe_matches_by_name_and_recurses():
    from shinobi.graph import build_graph
    from shinobi.provenance import apply_manifest_pins

    d1, d2 = "sha256:" + "1" * 64, "sha256:" + "2" * 64
    outer = _nested_recipe()
    root = _rec(
        "outer",
        kind="recipe",
        steps=[
            _rec("a", image="alpine:3.19", digest=d1, containerized=True),
            _rec("b", kind="recipe", steps=[_rec("c", image="quay.io/x/y:1", digest=d2, containerized=True)]),
        ],
    )
    pinned = apply_manifest_pins(outer, root)
    assert pinned.steps[0].step.image == f"alpine@{d1}"
    assert pinned.steps[1].step.steps[0].step.image == f"quay.io/x/y@{d2}"
    # ref identity data (name/wiring) survives the copy, so by-name wiring
    # and the dependency graph still hold together.
    assert [ref.name for ref in pinned.steps] == ["a", "b"]
    assert pinned.steps[0].wiring == outer.steps[0].wiring
    build_graph(pinned)  # must not raise
    assert outer.steps[0].step.image == "alpine:3.19"  # original untouched
    # No node of the pinned tree is shared with the original, and Recipe's
    # mutable builder surface (steps list, output_wiring dict) is its own --
    # add_step/set_output on one tree can't leak into the other.
    assert pinned is not outer
    assert pinned.steps is not outer.steps
    assert pinned.output_wiring is not outer.output_wiring
    inner_pinned, inner_orig = pinned.steps[1].step, outer.steps[1].step
    assert inner_pinned is not inner_orig
    assert inner_pinned.steps is not inner_orig.steps
    assert inner_pinned.output_wiring is not inner_orig.output_wiring


def test_apply_pins_shape_mismatches_error():
    from shinobi.exceptions import ReplayError
    from shinobi.provenance import apply_manifest_pins

    outer = _nested_recipe()

    # a manifest step the recipe no longer has
    extra = _rec(
        "outer",
        kind="recipe",
        steps=[
            _rec("a", containerized=False),
            _rec("b", kind="recipe"),
            _rec("gone"),
        ],
    )
    with pytest.raises(ReplayError, match="gone"):
        apply_manifest_pins(outer, extra)

    # a recipe step the manifest never ran (recipe grew, or run stopped early)
    partial = _rec("outer", kind="recipe", steps=[_rec("a", containerized=False)])
    with pytest.raises(ReplayError, match="'b'"):
        apply_manifest_pins(outer, partial)

    # the target changed shape entirely
    with pytest.raises(ReplayError, match="changed shape"):
        apply_manifest_pins(_image_step_cab("outer", "a:1"), _rec("outer", kind="recipe"))


# -- declared resources in the manifest --


def test_manifest_records_the_declared_footprint():
    """The whole reason to record it: months later, a bare `-9` in a manifest
    says nothing, while `-9` next to `memory=200GiB` is a diagnosis.
    """
    result = StepResult(
        name="ddfacet",
        returncode=-9,
        outputs=_M(),
        inputs=_M(),
        kind="cab",
        resources=Resources(cpus=16, memory="200GiB"),
    )
    manifest = build_manifest(result, backend="docker")
    assert manifest.root.resources == Resources(cpus=16, memory=200 * 1024**3)


def test_manifest_without_resources_still_loads():
    """The field is additive: an older manifest predating it must still
    round-trip, which is why there is no schema_version bump."""
    result = StepResult(name="s", returncode=0, outputs=_M(), inputs=_M(), kind="cab")
    manifest = build_manifest(result, backend="native")
    assert manifest.root.resources is None
    payload = manifest.model_dump_json()
    reloaded = RunManifest.model_validate_json(payload)
    assert reloaded.root.resources is None


def test_replay_does_not_restore_a_recorded_footprint():
    """A footprint describes the box a run happened on, not the run itself,
    so replaying elsewhere must use the new machine's own declaration.
    """
    scope = Cab(name="c", command="c", image="img:1", inputs_model=_M, outputs_model=_M, resources=Resources(memory="8GiB"))
    record = StepRecord(
        name="c",
        kind="cab",
        returncode=0,
        cached=False,
        containerized=True,
        image="img:1",
        image_digest="sha256:" + "a" * 64,
        resources=Resources(memory="500GiB"),
        inputs={},
        outputs={},
    )
    restored = apply_manifest_pins(scope, record)
    assert restored.image == "img@sha256:" + "a" * 64  # pinning still happens
    assert restored.resources == Resources(memory=8 * 1024**3)  # the local declaration wins


# -- one file per run, published whole --


def test_runs_in_the_same_second_keep_separate_manifests(monkeypatch):
    from datetime import datetime, timezone

    from shinobi.steps.dispatch import _dispatch

    class Frozen(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 7, 13, 14, 7, 50, tzinfo=timezone.utc)

    monkeypatch.setattr("shinobi.provenance.datetime", Frozen)
    for _ in range(3):
        _dispatch(_true_cab("same"), None, provenance=True)
    names = [path.name for path in _runs_dir().glob("same.20260713T140750Z.*.run.json")]
    assert len(names) == 3
    assert all(re.fullmatch(r"same\.20260713T140750Z\.[0-9a-f]{16}\.run\.json", name) for name in names)


def test_write_never_replaces_a_manifest(tmp_path):
    manifest = build_manifest(_cab_result("c", backend="native"), backend="native")
    path = manifest.write(tmp_path / "new" / "c.run.json")
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        manifest.model_copy(update={"returncode": 9}).write(path)
    assert path.read_bytes() == before
    assert list(path.parent.iterdir()) == [path]


# -- failed recipes: a partial manifest --


@pytest.fixture
def scripted(monkeypatch):
    """A cab factory: running the cab calls `action(v)`, whose return value is
    its returncode.
    """
    from shinobi.results import BackendRun
    from shinobi.steps.dispatch import _STEP_BACKENDS

    actions = {}

    class Scripted:
        def run(self, cab, argv, inputs, **kwargs):
            return BackendRun(actions[cab.name](inputs["v"]), "", "")

    monkeypatch.setitem(_STEP_BACKENDS, "scripted", Scripted())

    def make(name, action=lambda v: 0):
        actions[name] = action
        return Cab(name=name, command=name, backend="scripted", inputs_model=_M, outputs_model=_M)

    return make


def _recipe(name, *steps, workers=1):
    from shinobi.steps.schema import Recipe, StepRef

    class Needed(BaseModel):
        product: int  # has no value unless the recipe completes

    recipe = Recipe(name=name, inputs_model=_M, outputs_model=Needed, max_workers=workers)
    for step in steps:
        recipe.add_step((step.step if isinstance(step, StepRef) else step).name, step)
    return recipe


def _failure(recipe, func=None):
    """Run `recipe`, which must fail, recording manifests."""
    from shinobi.config import AppConfig
    from shinobi.exceptions import ShinobiError
    from shinobi.steps.dispatch import _dispatch

    with pytest.raises(ShinobiError) as caught:
        _dispatch(recipe, func, v=7, _config=AppConfig(provenance={"manifest": True}))
    return caught.value


def _raising(exc):
    def action(v):
        raise exc

    return action


def _codes(record):
    return {step["name"]: step["returncode"] for step in record["steps"]}


@pytest.mark.parametrize("func", [None, lambda ctx: ctx.run()], ids=["recipe", "function"])
def test_failed_step_leaves_a_partial_manifest(scripted, func):
    from shinobi.exceptions import CabRunError
    from shinobi.provenance import load_manifest

    error = _failure(_recipe("r", scripted("ok"), scripted("bad", lambda v: 3), scripted("never")), func)
    assert type(error) is CabRunError and error.__cause__ is None
    assert str(error) == "step 'bad' in recipe 'r' failed (returncode 3)"

    (path,) = _runs_dir().glob("r.*.run.json")
    manifest = load_manifest(path)
    assert (manifest.schema_version, manifest.returncode, manifest.root.kind, manifest.root.returncode) == (1, 3, "recipe", 3)
    assert (manifest.root.inputs, manifest.root.outputs) == ({"v": 7}, {})
    assert [(step.name, step.returncode) for step in manifest.root.steps] == [("ok", 0), ("bad", 3)]
    # The step named is the record that exited non-zero.
    assert manifest.error.model_dump() == {"type": "CabRunError", "message": str(error), "step": ["bad"]}


def test_step_that_raised_is_absent_from_the_manifest(scripted):
    from shinobi.exceptions import StepError

    boom = RuntimeError("boom")
    error = _failure(_recipe("r", scripted("ok"), scripted("bad", _raising(boom)), scripted("never")))
    assert type(error) is StepError and error.__cause__ is boom
    assert str(error) == "step 'bad' in recipe 'r' failed: boom"
    (manifest,) = _manifests()
    assert manifest["returncode"] == 1 and _codes(manifest["root"]) == {"ok": 0}
    # Named although it has no record.
    assert manifest["error"] == {"type": "StepError", "message": "step 'bad' in recipe 'r' failed: boom", "step": ["bad"]}


def test_only_step_that_raised_leaves_a_manifest_without_steps(scripted):
    _failure(_recipe("r", scripted("bad", _raising(RuntimeError("boom")))))
    (manifest,) = _manifests()
    assert (manifest["returncode"], manifest["root"]["steps"], manifest["error"]["step"]) == (1, [], ["bad"])


@pytest.mark.parametrize("chained", ["context", "cause"])
def test_caught_system_exit_is_an_ordinary_failure(scripted, chained):
    """As when a step body wraps a command-line tool's `main()`."""

    def wrapper(v):
        try:
            raise SystemExit(2)
        except SystemExit as exc:
            if chained == "cause":
                raise RuntimeError("main exited") from exc
            raise RuntimeError("main exited")

    _failure(_recipe("r", scripted("ok"), scripted("bad", wrapper), scripted("never")))
    (manifest,) = _manifests()
    assert _codes(manifest["root"]) == {"ok": 0}
    assert manifest["error"] == {"type": "StepError", "message": "step 'bad' in recipe 'r' failed: main exited", "step": ["bad"]}


@pytest.mark.parametrize("wrap", ["alone", "scatter", "nested"])
def test_escaping_system_exit_leaves_no_manifest(scripted, wrap):
    from shinobi.steps.schema import InputRef, Recipe

    step = scripted("bad", _raising(SystemExit(2)))
    if wrap == "nested":
        leaf, step = step, Recipe(name="branch", inputs_model=_M, outputs_model=_M)
        step.add_step("bad", leaf, v=InputRef(field="v"))
    recipe = _recipe("r", scripted("ok"))
    recipe.add_step("bad", step, **({"scatter": ["v"], "v": [0, 1]} if wrap == "scatter" else {}))
    _failure(recipe)
    assert _manifests() == []


def test_failed_nested_recipe_is_recorded_as_its_own_partial_result(scripted):
    inner = _recipe("inner", scripted("done"), scripted("bad", lambda v: 4), scripted("never"))
    error = _failure(_recipe("outer", scripted("ok"), inner, scripted("last")))
    (manifest,) = _manifests()
    assert manifest["returncode"] == 4 and _codes(manifest["root"]) == {"ok": 0, "inner": 4}
    nested = manifest["root"]["steps"][1]
    assert nested["kind"] == "recipe" and _codes(nested) == {"done": 0, "bad": 4}
    assert manifest["error"] == {"type": "CabRunError", "message": str(error), "step": ["inner", "bad"]}
    assert str(error) == "step 'inner' in recipe 'outer' failed: step 'bad' in recipe 'inner' failed (returncode 4)"


@pytest.mark.parametrize("slice_fails", ["raises", "exits", "nested"])
def test_scatter_keeps_the_slices_that_have_a_record_by_index(scripted, slice_fails):
    from shinobi.steps.schema import InputRef, Recipe

    started = threading.Barrier(3, timeout=10)

    def work(v):
        started.wait()
        if v == 1 and slice_fails == "raises":
            raise RuntimeError("boom")
        return 5 if v == 1 else 0

    step = scripted("work", work)
    if slice_fails == "nested":
        leaf, step = step, Recipe(name="branch", inputs_model=_M, outputs_model=_M)
        step.add_step("work", leaf, v=InputRef(field="v"))
    recipe = _recipe("r", workers=3)
    recipe.add_step("wide", step, scatter=["v"], v=[0, 1, 2])
    _failure(recipe)
    (manifest,) = _manifests()
    (wide,) = manifest["root"]["steps"]
    code = 1 if slice_fails == "raises" else 5
    assert (manifest["returncode"], wide["returncode"], wide["inputs"]["v"], wide["outputs"]) == (code, code, [0, 1, 2], {"v": []})
    assert _codes(wide) == ({"[0]": 0, "[2]": 0} if slice_fails == "raises" else {"[0]": 0, "[1]": 5, "[2]": 0})
    assert manifest["error"]["step"] == (["wide[1]", "work"] if slice_fails == "nested" else ["wide[1]"])


def test_siblings_that_drain_after_a_failure_are_recorded(scripted):
    started, failing = threading.Event(), threading.Event()

    def bad(v):
        assert started.wait(10)
        failing.set()
        return 2

    def slow(v):
        started.set()
        assert failing.wait(10)
        return 0

    _failure(_recipe("r", scripted("bad", bad), scripted("slow", slow), workers=2))
    (manifest,) = _manifests()
    assert _codes(manifest["root"]) == {"bad": 2, "slow": 0}


@pytest.mark.parametrize("wrap", ["alone", "nested", "rewrapped"])
@pytest.mark.parametrize("sibling", [False, True])
@pytest.mark.parametrize("interrupt", [KeyboardInterrupt, SystemExit, _stream.TeardownIncomplete])
def test_interrupted_run_leaves_no_manifest(scripted, interrupt, sibling, wrap):
    """Including when an ordinary failure, declared first, is the one reported."""
    started = threading.Barrier(2 if sibling else 1, timeout=10)

    def action(exc):
        def run(v):
            started.wait()
            raise exc

        return run

    steps = [scripted("stuck", action(interrupt("stop")))]
    if sibling:
        steps.insert(0, scripted("bad", action(RuntimeError("boom"))))
    recipe = _recipe("r", *steps, workers=2)
    if wrap != "alone":
        recipe = _recipe("outer", scripted("ok"), recipe)
    if wrap == "rewrapped":

        def rewrap(ctx):
            try:
                return ctx.run()
            except Exception as exc:
                raise RuntimeError("wrapped") from exc

        recipe.steps[1].func = rewrap
    error = _failure(recipe)
    if wrap != "rewrapped":
        assert ("boom" in str(error)) is sibling
    assert _manifests() == []


def test_steps_stopped_by_terminate_all_leave_no_manifest(scripted, monkeypatch):
    """On a worker thread an interrupt shows only as a step that was killed."""
    monkeypatch.setattr(_stream, "_TERMINATE_CALLS", 0)

    def killed(v):
        _stream.terminate_all()
        return -15

    _failure(_recipe("r", scripted("ok"), scripted("killed", killed)))
    assert _manifests() == []


@pytest.mark.parametrize("nested", [False, True])
def test_no_step_begins_once_the_run_was_told_to_stop(scripted, nested):
    """Whatever would run it: a function body in this process, which nothing
    could stop, or a backend that submits a job elsewhere."""
    from shinobi import pystep

    ran = []

    def stopped(v):
        _stream.terminate_all()
        return 0

    @pystep()
    def body(v: int = 0) -> _M:
        ran.append("body")
        return _M()

    steps = [_recipe("inner", scripted("tool", stopped), body), body] if nested else [scripted("tool", stopped), body]
    _failure(_recipe("r", *steps))
    assert ran == [] and _manifests() == []


class _Out(BaseModel):
    out: Path = Path("out.txt")


def _makes_out(out: Path = Path("out.txt")) -> _Out:  # out-of-process, so not local to the test
    return _Out()


@pytest.mark.parametrize("kind", ["cab", "pystep"])
def test_a_step_that_will_not_start_keeps_its_previous_output(monkeypatch, tmp_path, kind):
    from shinobi import pystep
    from shinobi.steps import dispatch, pyfunc
    from shinobi.steps.schema import Cab, ParamMeta

    monkeypatch.chdir(tmp_path)

    if kind == "cab":
        step = Cab(name="s", command="true", inputs_model=_Out, outputs_model=_Out, field_meta={"out": ParamMeta()})
        module = dispatch
    else:
        step = pystep(venv=sys.prefix, backend="venv")(_makes_out)
        module = pyfunc
    cleared = []
    validate = module.validate_declared_writes
    monkeypatch.setattr(module, "validate_declared_writes", lambda *a, **k: (_stream.terminate_all(), validate(*a, **k))[1])
    monkeypatch.setattr(module, "clear_stale_outputs", lambda *a, **k: cleared.append(a))
    error = _failure(_recipe("r", step))
    assert "the run was interrupted" in str(error)
    assert cleared == []


@pytest.mark.parametrize("placed", [False, True], ids=["ordinary", "mixed"])
def test_an_interrupt_while_a_result_is_read_is_not_a_failed_step(scripted, monkeypatch, placed):
    """It used to be recorded as the step's failure, so nothing was stopped."""
    from concurrent.futures import Future

    from shinobi import SlurmPlacement
    from shinobi.config import AppConfig

    recipe = _recipe("r", _recipe("inner", scripted("ok")))
    if placed:
        recipe.steps[0].placement = SlurmPlacement()

    def interrupted(future, *args):
        if threading.current_thread() is threading.main_thread():
            raise KeyboardInterrupt
        return real(future, *args)

    real = Future.exception
    monkeypatch.setattr(Future, "exception", interrupted)
    before = _stream.termination_count()
    with pytest.raises(KeyboardInterrupt):
        recipe(v=7, _config=AppConfig())
    assert _stream.termination_count() == before + 1


@pytest.mark.parametrize("prepared_by", ["build_argv", "ProductCapture"])
def test_a_step_stopped_during_its_preparation_never_reaches_its_backend(scripted, monkeypatch, prepared_by):
    from shinobi.steps import dispatch

    ran = []
    real = getattr(dispatch, prepared_by)

    def interrupted(*args, **kwargs):
        _stream.terminate_all()
        return real(*args, **kwargs)

    monkeypatch.setattr(dispatch, prepared_by, interrupted)
    recipe = _recipe("r", scripted("tool", lambda v: ran.append(v) or 0))
    recipe.steps[0].step.cache = True
    _failure(recipe)
    assert ran == []


@pytest.mark.parametrize("nested", [False, True])
def test_recipe_called_inside_a_step_is_not_lent_to_the_outer_manifest(scripted, nested):
    from shinobi import pystep

    inner = _recipe("inner", scripted("bad", lambda v: 3))

    @pystep()
    def body(v: int = 0) -> _M:
        inner()  # its own top-level run, with manifests off
        return _M()

    if not nested:
        _failure(body.step, body.func)
        assert _manifests() == []
        return
    _failure(_recipe("outer", scripted("ok"), body))
    (manifest,) = _manifests()
    assert manifest["root"]["name"] == "outer" and _codes(manifest["root"]) == {"ok": 0}


@pytest.mark.parametrize("strict", [False, True], ids=["warns", "warnings-as-errors"])
def test_unwritable_directory_never_changes_a_failure(scripted, tmp_path, monkeypatch, strict):
    (tmp_path / "blocker").write_text("")
    monkeypatch.setattr("shinobi.provenance.run_manifest_path", lambda config, name: tmp_path / "blocker" / "x.run.json")
    recipe = _recipe("r", scripted("bad", lambda v: 3))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("error" if strict else "always")
        error = _failure(recipe)
    assert str(error) == "step 'bad' in recipe 'r' failed (returncode 3)"
    assert ["failed to write run manifest for 'r'" in str(one.message) for one in caught] == ([] if strict else [True])


def test_failed_recipe_outputs_leave_a_partial_manifest(scripted):
    """Every step succeeded, but the recipe's own outputs do not validate."""
    from pydantic import ValidationError

    from shinobi.config import AppConfig
    from shinobi.steps.dispatch import _dispatch

    with pytest.raises(ValidationError, match="product") as caught:
        _dispatch(_recipe("r", scripted("ok"), scripted("also")), None, v=7, _config=AppConfig(provenance={"manifest": True}))
    (manifest,) = _manifests()
    assert (manifest["returncode"], _codes(manifest["root"])) == (1, {"ok": 0, "also": 0})
    assert manifest["error"] == {"type": "ValidationError", "message": str(caught.value), "step": None}


def test_successful_run_records_no_error(scripted):
    from shinobi.config import AppConfig
    from shinobi.provenance import RunManifest, load_manifest
    from shinobi.steps.dispatch import _dispatch

    _dispatch(scripted("ok"), None, v=7, _config=AppConfig(provenance={"manifest": True}))
    (path,) = _runs_dir().glob("ok.*.run.json")
    assert load_manifest(path).error is None
    payload = _json.loads(path.read_text())
    del payload["error"]  # a manifest written before the field existed
    assert RunManifest.model_validate(payload).error is None


def _fail_in_a_child():
    """Run a failing recipe whose partial result holds a model that cannot
    be pickled, with manifests off.
    """
    from shinobi.config import AppConfig

    _recipe("pk", Cab(name="bad", command="false", backend="native", inputs_model=_M, outputs_model=_M))(v=7, _config=AppConfig(provenance={"manifest": False}))


@pytest.mark.parametrize("interrupted", [False, True])
def test_failed_recipe_exception_pickles(scripted, interrupted):
    """It may have to leave a process pool; the live objects it carries need not."""
    from shinobi.steps.dispatch import _INTERRUPTED, _PARTIAL_RESULT, _partial_run

    recipe = _recipe("r", scripted("bad", _raising(KeyboardInterrupt()) if interrupted else lambda v: 3))
    error = _failure(recipe)
    if interrupted:
        assert getattr(error, _INTERRUPTED) is True
    else:
        # The outputs model is local to `_recipe`, where pickle cannot find it.
        with pytest.raises((pickle.PicklingError, AttributeError)):
            pickle.dumps(_partial_run(error, recipe).result.outputs)
    copy = pickle.loads(pickle.dumps(error))
    assert (type(copy), str(copy)) == (type(error), str(error))
    assert hasattr(copy, _INTERRUPTED if interrupted else _PARTIAL_RESULT)
    assert _partial_run(copy, recipe) is None


@pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods(), reason="needs fork")
def test_failed_recipe_exception_leaves_a_process_pool():
    from shinobi.exceptions import CabRunError

    with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("fork")) as pool:
        with pytest.raises(CabRunError, match=r"^step 'bad' in recipe 'pk' failed \(returncode 1\)$"):
            pool.submit(_fail_in_a_child).result()


def test_manifest_published_without_durability_says_so(scripted, monkeypatch):
    from shinobi.config import AppConfig
    from shinobi.steps.dispatch import _dispatch

    def unsynced(path):
        raise OSError("fsync failed")

    _runs_dir().mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("shinobi.storage.sync_directory", unsynced)
    with pytest.warns(UserWarning, match=r"run manifest for 'ok' was written to .* but may not be durable: fsync failed"):
        _dispatch(scripted("ok"), None, v=7, _config=AppConfig(provenance={"manifest": True}))
    assert len(_manifests()) == 1


def test_unwritable_directory_only_warns(tmp_path):
    from shinobi.config import AppConfig
    from shinobi.steps.dispatch import _dispatch

    (tmp_path / "blocker").write_text("")
    config = AppConfig(provenance={"manifest": True, "dir": str(tmp_path / "blocker" / "runs")})
    with pytest.warns(UserWarning, match="failed to write run manifest for 'plain'"):
        assert _dispatch(_true_cab("plain"), None, _config=config).success
