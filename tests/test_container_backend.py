import os

import pytest

from shinobi.backends import container
from shinobi.backends.container import ApptainerBackend, DockerBackend, SingularityBackend
from shinobi.exceptions import BackendError
from shinobi.loaders import build_model
from shinobi.resources import Resources
from shinobi.steps.schema import Cab, ParamMeta, ParamPattern, ParamSegment

OUT = build_model("Out", {})


@pytest.fixture(autouse=True)
def _no_registry_digest(monkeypatch):
    # These are pure argv-construction tests -- never shell out to skopeo, so
    # they stay hermetic and fast and assert the (unpinned) reference form.
    monkeypatch.setattr("shinobi.backends.container._registry_digest", lambda ref: None)


def make_cab(fields=None, image="tool:latest") -> Cab:
    return Cab(
        name="tool",
        command="tool",
        image=image,
        inputs_model=build_model("In", fields or {}),
        outputs_model=OUT,
    )


def test_no_image_raises_backend_error():
    cab = make_cab(image=None)
    with pytest.raises(BackendError):
        DockerBackend(workdir="/work", run_as_host_user=False)._wrap(cab, ["tool"], {})


def test_docker_wrap_mounts_workdir_only_when_no_file_params():
    cab = make_cab({"threshold": ("float", False, None)})
    argv, _ = DockerBackend(workdir="/work", run_as_host_user=False)._wrap(cab, ["tool", "--threshold", "1.0"], {"threshold": 1.0})
    assert argv == [
        "docker",
        "run",
        "--rm",
        "-v",
        "/work:/work",
        "-w",
        "/work",
        "tool:latest",
        "tool",
        "--threshold",
        "1.0",
    ]


@pytest.mark.parametrize("runtime,flag", [("docker", "-v"), ("apptainer", "--bind")])
def test_private_tmp_is_pure_nonidentity_mount(runtime, flag, tmp_path):
    cab = make_cab()
    private = tmp_path / "not-created"
    argv, _ = container.build_container_argv(runtime, cab, ["tool"], {}, "/work", private_tmp_host=str(private))
    assert not private.exists()
    assert f"{private}:/ninja-tmp:rw" in [argv[i + 1] for i, value in enumerate(argv) if value == flag]
    assert "TMPDIR=/ninja-tmp" in argv


@pytest.mark.parametrize("path", ["/ninja-tmp", "/ninja-tmp/data", "/"])
def test_private_tmp_refuses_every_overlapping_identity_target(path):
    cab = make_cab()
    with pytest.raises(BackendError, match="overlaps identity mount"):
        container.build_container_argv("apptainer", cab, ["tool"], {}, "/work", extra_dirs=[path], private_tmp_host="/work/scratch/leaf")


def test_docker_wrap_user_flags_default_on():
    cab = make_cab({"threshold": ("float", False, None)})
    argv, _ = DockerBackend(workdir="/work", run_as_host_user=True)._wrap(cab, ["tool", "--threshold", "1.0"], {"threshold": 1.0})
    assert argv == [
        "docker",
        "run",
        "--rm",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "-e",
        "HOME=/work",
        "-v",
        "/work:/work",
        "-w",
        "/work",
        "tool:latest",
        "tool",
        "--threshold",
        "1.0",
    ]


def test_rootless_podman_gets_home_but_not_user_flags():
    """A rootless podman already runs the container as the invoking user, so
    `--user` adds nothing and costs everything: it names a uid *inside* the
    user namespace, which on a bind-mounted host path is an unmapped subuid
    with no write access, so every output write fails with EACCES. Verified
    against real rootless podman 4.9.3.
    """
    from shinobi.backends.container import PodmanBackend

    cab = make_cab({"threshold": ("float", False, None)})
    argv, _ = PodmanBackend(workdir="/work", run_as_host_user=True)._wrap(cab, ["tool"], {"threshold": 1.0})
    assert "--user" not in argv
    assert "HOME=/work" in argv  # the intent still holds, only the flag doesn't apply


def test_rootful_podman_keeps_user_flags(monkeypatch):
    # Running podman as root is the daemon-shaped case docker is in: nothing
    # maps the container's root back to a human, so `--user` is needed.
    from shinobi.backends.container import PodmanBackend

    monkeypatch.setattr(os, "geteuid", lambda: 0)
    cab = make_cab({"threshold": ("float", False, None)})
    argv, _ = PodmanBackend(workdir="/work", run_as_host_user=True)._wrap(cab, ["tool"], {"threshold": 1.0})
    assert "--user" in argv
    assert argv[argv.index("--user") + 1] == f"{os.getuid()}:{os.getgid()}"


def test_docker_keeps_user_flags_regardless_of_invoking_uid():
    # docker's root daemon writes as root whatever this session is, so the
    # rootless reasoning must not leak across to it.
    cab = make_cab({"threshold": ("float", False, None)})
    argv, _ = DockerBackend(workdir="/work", run_as_host_user=True)._wrap(cab, ["tool"], {"threshold": 1.0})
    assert "--user" in argv


def test_docker_wrap_user_flags_can_be_disabled():
    cab = make_cab({"threshold": ("float", False, None)})
    argv, _ = DockerBackend(workdir="/work", run_as_host_user=False)._wrap(cab, ["tool", "--threshold", "1.0"], {"threshold": 1.0})
    assert "--user" not in argv
    assert "HOME=/work" not in argv


def test_apptainer_ignores_run_as_host_user():
    cab = make_cab({"restored_image": ("File", False, None)})
    argv, _ = ApptainerBackend(workdir="/work", run_as_host_user=True)._wrap(cab, ["tool", "--restored-image", "/data/img.fits"], {"restored_image": "/data/img.fits"})
    assert "--user" not in argv


def test_docker_wrap_mounts_file_param_parent_dir():
    cab = make_cab({"restored_image": ("File", False, None)})
    argv, _ = DockerBackend(workdir="/work", run_as_host_user=False)._wrap(cab, ["tool", "--restored-image", "/data/in/img.fits"], {"restored_image": "/data/in/img.fits"})
    mounts = {argv[i + 1] for i, a in enumerate(argv) if a == "-v"}
    assert mounts == {"/work:/work", "/data/in:/data/in"}


def test_strict_dataset_mount_reasserts_canonical_root_read_only():
    cab = make_cab({"ms": ("MS", False, None)})
    argv, _ = container.build_container_argv(
        "docker",
        cab,
        ["tool", "--ms", "/aliases/obs.ms"],
        {"ms": "/aliases/obs.ms"},
        "/work",
        dataset_mounts=[("/storage/obs.ms", False)],
    )

    mounts = [argv[i + 1] for i, value in enumerate(argv) if value == "-v"]
    assert mounts == ["/work:/work", "/aliases:/aliases", "/storage/obs.ms:/storage/obs.ms:ro"]


def test_strict_dataset_mount_refuses_an_exact_schema_mode_conflict():
    cab = make_cab({"ms": ("MS", False, None)})

    with pytest.raises(BackendError, match="same path read-write"):
        container.build_container_argv(
            "docker",
            cab,
            ["tool"],
            {"ms": "/data/obs.ms"},
            "/work",
            dataset_mounts=[("/work", False)],
        )


def test_matching_dataset_root_still_refuses_a_writable_descendant():
    with pytest.raises(BackendError, match="conflicts with nested mount"):
        container.merge_dataset_mounts(
            [("/data/obs.ms", False), ("/data/obs.ms/OTHER", True)],
            [("/data/obs.ms", False)],
            scope_name="reader",
        )


def test_docker_wrap_mounts_relative_file_param_under_workdir():
    cab = make_cab({"mask": ("File", False, None)})
    argv, _ = DockerBackend(workdir="/work", run_as_host_user=False)._wrap(cab, ["tool", "--mask", "out/mask.fits"], {"mask": "out/mask.fits"})
    mounts = {argv[i + 1] for i, a in enumerate(argv) if a == "-v"}
    assert mounts == {"/work:/work", "/work/out:/work/out"}


def test_docker_wrap_mounts_pattern_matched_file_param():
    cab = Cab(
        name="quartical",
        command="quartical",
        image="tool:latest",
        inputs_model=build_model("QC_In", {}, allow_extra=True),
        outputs_model=OUT,
        input_patterns=[ParamPattern(segments=[ParamSegment(regex=r".+?"), ParamSegment(attrs={"model_column": ParamMeta(dtype="File")})])],
    )
    argv, _ = DockerBackend(workdir="/work", run_as_host_user=False)._wrap(
        cab,
        ["quartical", "--K.model_column", "/data/model.fits"],
        {"K.model_column": "/data/model.fits"},
    )
    mounts = {argv[i + 1] for i, a in enumerate(argv) if a == "-v"}
    assert mounts == {"/work:/work", "/data:/data"}


def test_docker_wrap_dedupes_and_handles_list_of_files():
    cab = make_cab({"mslist": ("list:MS", False, None)})
    argv, _ = DockerBackend(workdir="/work", run_as_host_user=False)._wrap(cab, ["tool", "--mslist", "a.ms,b.ms"], {"mslist": ["/data/a.ms", "/data/b.ms"]})
    mounts = {argv[i + 1] for i, a in enumerate(argv) if a == "-v"}
    assert mounts == {"/work:/work", "/data:/data"}


def test_non_file_dtype_is_not_mounted():
    cab = make_cab({"name": ("str", False, None)})
    argv, _ = DockerBackend(workdir="/work", run_as_host_user=False)._wrap(cab, ["tool", "--name", "/looks/like/a/path"], {"name": "/looks/like/a/path"})
    mounts = {argv[i + 1] for i, a in enumerate(argv) if a == "-v"}
    assert mounts == {"/work:/work"}


def test_docker_backend_defaults_run_as_host_user_from_config(tmp_path, monkeypatch):
    monkeypatch.delenv("SHINOBI_BACKEND__RUN_AS_HOST_USER", raising=False)
    from shinobi.config import AppConfig

    monkeypatch.setattr(AppConfig, "_config_file", tmp_path / "missing.yml")
    cab = make_cab({"threshold": ("float", False, None)})
    argv, _ = DockerBackend(workdir="/work")._wrap(cab, ["tool", "--threshold", "1.0"], {"threshold": 1.0})
    assert "--user" in argv


def test_apptainer_uses_bind_and_exec():
    cab = make_cab({"restored_image": ("File", False, None)})
    argv, _ = ApptainerBackend(workdir="/work")._wrap(cab, ["tool", "--restored-image", "/data/img.fits"], {"restored_image": "/data/img.fits"})
    assert argv[0:2] == ["apptainer", "exec"]
    binds = {argv[i + 1] for i, a in enumerate(argv) if a == "--bind"}
    assert binds == {"/work:/work", "/data:/data"}
    pwd_index = argv.index("--pwd")
    assert argv[pwd_index + 1] == "/work"
    # apptainer needs an explicit source scheme for a registry ref
    assert argv[pwd_index + 2] == "docker://tool:latest"


def test_singularity_is_apptainer_under_its_former_name():
    # Same argv shape, but `singularity` at argv[0] -- the name is the binary,
    # which is the point of registering it rather than aliasing it onto
    # apptainer (an HPC site may have only the one).
    cab = make_cab({"restored_image": ("File", False, None)})
    inputs = {"restored_image": "/data/img.fits"}
    sing, _ = SingularityBackend(workdir="/work")._wrap(cab, ["tool", "--restored-image", "/data/img.fits"], inputs)
    appt, _ = ApptainerBackend(workdir="/work")._wrap(cab, ["tool", "--restored-image", "/data/img.fits"], inputs)
    assert sing[0] == "singularity"
    assert sing[1:] == appt[1:]


def test_singularity_is_a_recognised_container_runtime():
    # The pystep adapter gates containerisation on this set; a name missing
    # from it silently runs an imaged @pystep in-process on the host.
    assert "singularity" in container.CONTAINER_RUNTIMES
    assert container._rootless("singularity") is True


# ---- read-only bind mounts (writable: false) --------------------------------

from pathlib import Path  # noqa: E402
from typing import Optional  # noqa: E402

from pydantic import Field, create_model  # noqa: E402

from shinobi.backends.container import bind_dir_modes  # noqa: E402


def make_cab_with_paths(ro_fields=(), rw_fields=(), image="tool:latest") -> Cab:
    """A Cab whose inputs_model has Path fields, some marked writable: false
    (as the YAML loader would via json_schema_extra)."""
    defs: dict = {}
    for f in ro_fields:
        defs[f] = (Optional[Path], Field(None, json_schema_extra={"writable": False}))
    for f in rw_fields:
        defs[f] = (Optional[Path], Field(None, json_schema_extra={"writable": True}))
    return Cab(name="tool", command="tool", image=image, inputs_model=create_model("In", **defs), outputs_model=OUT)


def test_docker_mounts_writable_false_directory_read_only():
    cab = make_cab_with_paths(ro_fields=["raw_ms"])
    argv, _ = DockerBackend(workdir="/work", run_as_host_user=False)._wrap(cab, ["tool", "--raw-ms", "/rawdata/obs.ms"], {"raw_ms": "/rawdata/obs.ms"})
    mounts = {argv[i + 1] for i, a in enumerate(argv) if a == "-v"}
    assert mounts == {"/work:/work", "/rawdata:/rawdata:ro"}  # workdir stays writable


def test_apptainer_mounts_writable_false_directory_read_only():
    cab = make_cab_with_paths(ro_fields=["raw_ms"])
    argv, _ = ApptainerBackend(workdir="/work")._wrap(cab, ["tool", "--raw-ms", "/rawdata/obs.ms"], {"raw_ms": "/rawdata/obs.ms"})
    binds = {argv[i + 1] for i, a in enumerate(argv) if a == "--bind"}
    assert binds == {"/work:/work", "/rawdata:/rawdata:ro"}


def test_shared_parent_stays_writable_and_reasserts_the_read_only_input():
    # A read-only and a writable input resolving to the same parent: writable
    # still wins for the *directory* (an in-place MS in msdir must stay
    # writable), but the read-only input beside it is no longer collateral --
    # it is re-asserted `:ro` at its own path, nested inside. Verified live on
    # docker: the writable MS mutates, the read-only one refuses the write.
    cab = make_cab_with_paths(ro_fields=["raw"], rw_fields=["work_ms"])
    argv, _ = DockerBackend(workdir="/work", run_as_host_user=False)._wrap(cab, ["tool"], {"raw": "/shared/a.ms", "work_ms": "/shared/b.ms"})
    mounts = [argv[i + 1] for i, a in enumerate(argv) if a == "-v"]
    assert "/shared:/shared" in mounts
    assert "/shared:/shared:ro" not in mounts
    assert "/shared/a.ms:/shared/a.ms:ro" in mounts  # the read-only input itself
    assert mounts.index("/shared:/shared") < mounts.index("/shared/a.ms:/shared/a.ms:ro")


def test_read_only_input_alone_still_mounts_its_whole_parent_read_only():
    # No writable contributor -> nothing to nest inside; the directory itself
    # carries the classification, exactly as before.
    cab = make_cab_with_paths(ro_fields=["raw"])
    argv, _ = DockerBackend(workdir="/work", run_as_host_user=False)._wrap(cab, ["tool"], {"raw": "/shared/a.ms"})
    mounts = [argv[i + 1] for i, a in enumerate(argv) if a == "-v"]
    assert mounts == ["/work:/work", "/shared:/shared:ro"]


def test_writable_input_inside_a_read_only_directory_input_is_refused(tmp_path):
    # The reverse of the write-target contradiction, and the same verdict: a
    # cab cannot declare a directory untouchable and something writable inside
    # it. Before, the inner input silently mounted its parent read-write.
    store = tmp_path / "store"
    (store / "sub").mkdir(parents=True)
    cab = make_cab_with_paths(ro_fields=["store"], rw_fields=["inner"])
    with pytest.raises(BackendError) as exc:
        bind_dir_modes(cab, {"store": str(store), "inner": f"{store}/sub/x.ms"}, "/work")
    assert "'store'" in str(exc.value) and "'inner'" in str(exc.value)


def test_workdir_inside_a_read_only_directory_input_is_refused(tmp_path):
    # The working directory is always writable, so it collides the same way.
    store = tmp_path / "store"
    store.mkdir()
    cab = make_cab_with_paths(ro_fields=["store"])
    with pytest.raises(BackendError, match="working directory"):
        bind_dir_modes(cab, {"store": str(store)}, f"{store}/run")


def test_unmarked_path_field_mounts_read_write():
    # no writable marker -> writable (the default; preserves prior behaviour).
    cab = make_cab({"restored_image": ("File", False, None)})
    argv, _ = DockerBackend(workdir="/work", run_as_host_user=False)._wrap(cab, ["tool", "--restored-image", "/data/img.fits"], {"restored_image": "/data/img.fits"})
    mounts = {argv[i + 1] for i, a in enumerate(argv) if a == "-v"}
    assert mounts == {"/work:/work", "/data:/data"}


def test_bind_dir_modes_classifies_read_only_and_workdir():
    cab = make_cab_with_paths(ro_fields=["raw_ms"], rw_fields=["out_ms"])
    modes = dict(bind_dir_modes(cab, {"raw_ms": "/rawdata/obs.ms", "out_ms": "/msdir/obs.ms"}, "/work"))
    assert modes == {"/work": True, "/rawdata": False, "/msdir": True}


def test_a_product_that_is_a_read_only_input_is_refused():
    """The dual-declared echo shape -- one name on `inputs:` and `outputs:` --
    marked `writable: false`. `declared_output_dirs` reports the product's
    *parent*, so the directory-level check sees an output and an input side by
    side in one directory rather than one inside the other, and let it through:
    the product was mounted `:ro` inside its own read-write parent, and the
    refusal arrived as a permission error from the tool at run time instead.
    """
    cab = Cab(
        name="flagdata",
        command="flagdata",
        image="casa:latest",
        inputs_model=create_model("In", vis=(Optional[Path], Field(None, json_schema_extra={"writable": False}))),
        outputs_model=build_model("Out", {"vis": ("MS", False, None)}),
    )
    with pytest.raises(BackendError) as exc:
        bind_dir_modes(cab, {"vis": "/data/obs.ms"}, "/work")
    assert "'vis'" in str(exc.value) and "/data/obs.ms" in str(exc.value)


def test_a_relative_product_that_is_a_read_only_input_is_refused_too():
    """The same contradiction spelled relative to the workdir. Input values are
    anchored there before classification, so the products compared against them
    must be -- skipping a relative one (as the *directory* loop does, for the
    unrelated reason that it is already inside the mounted workdir) let the
    identical cab through and mounted '/work/obs.ms' `:ro` inside its own
    read-write workdir.
    """
    cab = Cab(
        name="flagdata",
        command="flagdata",
        image="casa:latest",
        inputs_model=create_model("In", vis=(Optional[Path], Field(None, json_schema_extra={"writable": False}))),
        outputs_model=build_model("Out", {"vis": ("MS", False, None)}),
    )
    with pytest.raises(BackendError, match="/work/obs.ms"):
        bind_dir_modes(cab, {"vis": "obs.ms"}, "/work")


def test_a_product_beside_a_read_only_input_is_still_fine():
    """The neighbouring shape the nesting rule exists for: same directory,
    different paths. `casa.split` is the real one -- input `ms` marked
    `writable: false`, output `output-ms` alongside it.
    """
    cab = Cab(
        name="split",
        command="split",
        image="casa:latest",
        inputs_model=create_model("In", ms=(Optional[Path], Field(None, json_schema_extra={"writable": False}))),
        outputs_model=build_model("Out", {"output_ms": ("MS", False, None)}),
        field_meta={"output_ms": ParamMeta(implicit="/data/split.ms")},
    )
    mounts = bind_dir_modes(cab, {"ms": "/data/obs.ms"}, "/work")
    assert dict(mounts)["/data"] is True  # the product makes the shared directory writable
    assert ("/data/obs.ms", False) in mounts  # and the input is re-asserted :ro inside it


def test_declared_field_marked_read_only_in_python_is_honoured_too():
    # A Python-authored cab says it on `ParamMeta`, not on the model's
    # json_schema_extra -- both spellings mean the same thing, so both are read
    # (`readonly_path_fields(model, field_meta)`). Reading only the model would
    # accept-and-drop the Python one, which is the failure this marker exists
    # to prevent.
    cab = Cab(
        name="tool",
        command="tool",
        image="tool:latest",
        inputs_model=build_model("In", {"raw_ms": ("MS", False, None)}),
        outputs_model=OUT,
        field_meta={"raw_ms": ParamMeta(writable=False)},
    )
    assert dict(bind_dir_modes(cab, {"raw_ms": "/rawdata/obs.ms"}, "/work")) == {"/work": True, "/rawdata": False}


# -- read-only pattern-matched (dynamically-named) inputs ----------------------
#
# QuartiCal's `<term>.load_from` names a previous run's gain store: an input the
# step reads and must not write back into. It has no declared model field for
# `readonly_path_fields` to inspect, so the marker lives on the pattern attr's
# own `ParamMeta` -- which is also where its `dtype` lives, for the same reason.


def make_gain_pattern_cab(writable=None) -> Cab:
    return Cab(
        name="quartical",
        command="goquartical",
        image="tool:latest",
        inputs_model=build_model("In", {}, allow_extra=True),
        outputs_model=OUT,
        input_patterns=[
            ParamPattern(
                separator=".",
                segments=[ParamSegment(regex=r".+?"), ParamSegment(attrs={"load_from": ParamMeta(dtype="Directory", writable=writable)})],
            )
        ],
    )


def test_pattern_matched_input_marked_read_only_mounts_its_directory_read_only():
    cab = make_gain_pattern_cab(writable=False)
    assert dict(bind_dir_modes(cab, {"G.load_from": "/gains/prev.qc"}, "/work")) == {"/work": True, "/gains": False}


def test_unmarked_pattern_matched_input_still_mounts_read_write():
    # The default is unchanged: a pattern attr that says nothing is writable,
    # exactly as every dynamic input was before the marker existed.
    cab = make_gain_pattern_cab()
    assert dict(bind_dir_modes(cab, {"G.load_from": "/gains/prev.qc"}, "/work")) == {"/work": True, "/gains": True}


def test_read_only_pattern_input_is_reasserted_inside_a_writable_shared_directory():
    # Same nesting rule declared fields get: the gain store's directory is made
    # read-write by the sibling the step really does write, and the read-only
    # input is re-asserted `:ro` at its own path inside it.
    cab = make_gain_pattern_cab(writable=False)
    argv, _ = DockerBackend(workdir="/work", run_as_host_user=False)._wrap(cab, ["goquartical"], {"G.load_from": "/gains/prev.qc", "K.load_from": "/gains/next.qc"})
    mounts = [argv[i + 1] for i, a in enumerate(argv) if a == "-v"]
    assert "/gains:/gains:ro" in mounts
    assert "/gains/prev.qc:/gains/prev.qc:ro" not in mounts  # whole parent is already :ro


def test_writable_target_inside_a_read_only_pattern_input_is_refused(tmp_path):
    # A dynamic input carries the same contradiction a declared one does, and
    # earns the same refusal rather than a silently read-write mount.
    store = tmp_path / "gains"
    (store / "prev.qc" / "sub").mkdir(parents=True)
    cab = make_gain_pattern_cab(writable=False)
    with pytest.raises(BackendError) as exc:
        bind_dir_modes(cab, {"G.load_from": str(store / "prev.qc")}, str(store / "prev.qc" / "sub"))
    assert "'G.load_from'" in str(exc.value)


# -- declared output directories ----------------------------------------------
#
# A tool's output stem is conventionally a *string*-typed input (wsclean's
# `prefix`), so it contributes no path field and no mount of its own. Point one
# outside the workdir and, without the output side being read too, the tool
# writes into the container: silently discarded on `docker run --rm`.


def make_prefix_cab(implicit="{prefix}-MFS-image.fits", harvest=(), outputs=None) -> Cab:
    """The wsclean shape: a string-typed output stem, and a path-typed output
    field whose `implicit` template is what actually declares where it lands."""
    return Cab(
        name="wsclean",
        command="wsclean",
        image="tool:latest",
        inputs_model=build_model("In", {"prefix": ("str", False, None), "ms": ("MS", False, None)}),
        outputs_model=build_model("Out", outputs if outputs is not None else {"restored_image": ("File", False, None)}),
        field_meta={"restored_image": ParamMeta(implicit=implicit)} if implicit else {},
        harvest=list(harvest),
    )


def test_string_typed_output_prefix_mounts_its_directory_read_write(tmp_path):
    outdir = tmp_path / "imaging"
    outdir.mkdir()
    cab = make_prefix_cab()
    argv, _ = DockerBackend(workdir="/work", run_as_host_user=False)._wrap(cab, ["wsclean"], {"prefix": f"{outdir}/img"})
    mounts = {argv[i + 1] for i, a in enumerate(argv) if a == "-v"}
    assert mounts == {"/work:/work", f"{outdir}:{outdir}"}


def test_output_directory_that_does_not_exist_yet_mounts_nearest_existing_ancestor(tmp_path):
    # The tool creates its own output tree (`mkdir -p`); mounting the deepest
    # existing ancestor gives it exactly what a native run would have.
    cab = make_prefix_cab()
    argv, _ = DockerBackend(workdir="/work", run_as_host_user=False)._wrap(cab, ["wsclean"], {"prefix": f"{tmp_path}/run1/deep/img"})
    mounts = {argv[i + 1] for i, a in enumerate(argv) if a == "-v"}
    assert mounts == {"/work:/work", f"{tmp_path}:{tmp_path}"}


def test_unmountable_output_directory_is_refused_by_name():
    cab = make_prefix_cab()
    with pytest.raises(BackendError) as exc:
        DockerBackend(workdir="/work", run_as_host_user=False)._wrap(cab, ["wsclean"], {"prefix": "/no-such-root-a9f3/run1/img"})
    message = str(exc.value)
    assert "restored_image" in message  # names the declaration...
    assert "/no-such-root-a9f3/run1" in message  # ...and the directory


def test_apptainer_binds_declared_output_directory(tmp_path):
    cab = make_prefix_cab()
    argv, _ = ApptainerBackend(workdir="/work")._wrap(cab, ["wsclean"], {"prefix": f"{tmp_path}/img"})
    binds = {argv[i + 1] for i, a in enumerate(argv) if a == "--bind"}
    assert binds == {"/work:/work", f"{tmp_path}:{tmp_path}"}


def test_harvest_pattern_directory_is_mounted(tmp_path):
    # No path-typed output field at all -- `harvest` is the whole declaration.
    cab = make_prefix_cab(implicit=None, outputs={}, harvest=["{prefix}-*.fits"])
    argv, _ = DockerBackend(workdir="/work", run_as_host_user=False)._wrap(cab, ["wsclean"], {"prefix": f"{tmp_path}/img"})
    mounts = {argv[i + 1] for i, a in enumerate(argv) if a == "-v"}
    assert mounts == {"/work:/work", f"{tmp_path}:{tmp_path}"}


def test_relative_output_prefix_adds_no_mount():
    # It lands under the workdir, which is always mounted; and the sandbox
    # relies on exactly this staying relative.
    cab = make_prefix_cab()
    argv, _ = DockerBackend(workdir="/work", run_as_host_user=False)._wrap(cab, ["wsclean"], {"prefix": "img/run1"})
    mounts = {argv[i + 1] for i, a in enumerate(argv) if a == "-v"}
    assert mounts == {"/work:/work"}


def test_output_under_an_input_directory_adds_no_second_mount(tmp_path):
    ms = tmp_path / "obs.ms"
    cab = make_prefix_cab()
    argv, _ = DockerBackend(workdir="/work", run_as_host_user=False)._wrap(cab, ["wsclean"], {"ms": str(ms), "prefix": f"{tmp_path}/img"})
    mounts = {argv[i + 1] for i, a in enumerate(argv) if a == "-v"}
    assert mounts == {"/work:/work", f"{tmp_path}:{tmp_path}"}  # the input's mount already covers it


def make_readonly_input_cab() -> Cab:
    """A cab whose write target and whose `writable: false` input can be aimed
    at the same directory -- the collision the nesting rule exists for."""
    return Cab(
        name="wsclean",
        command="wsclean",
        image="tool:latest",
        inputs_model=create_model(
            "In",
            prefix=(Optional[str], None),
            ms=(Optional[Path], Field(None, json_schema_extra={"writable": False})),
        ),
        outputs_model=build_model("Out", {"restored_image": ("File", False, None)}),
        field_meta={"restored_image": ParamMeta(implicit="{prefix}-MFS-image.fits")},
    )


def test_declared_output_reasserts_a_read_only_input_nested_inside_the_directory_it_upgrades(tmp_path):
    # Both declarations hold: the directory goes read-write so the tool can
    # write its product, and the `writable: false` input is re-asserted `:ro`
    # at its own path inside it. Verified against real docker, podman and apptainer.
    cab = make_readonly_input_cab()
    mounts = bind_dir_modes(cab, {"ms": f"{tmp_path}/obs.ms", "prefix": f"{tmp_path}/img"}, "/work")
    assert mounts == [("/work", True), (str(tmp_path), True), (f"{tmp_path}/obs.ms", False)]
    # the nested `:ro` entry must follow the directory it nests in, so a
    # runtime that honours emission order rather than depth still gets it right
    assert [m[0] for m in mounts].index(str(tmp_path)) < [m[0] for m in mounts].index(f"{tmp_path}/obs.ms")


def test_docker_emits_the_nested_read_only_input_as_a_mount(tmp_path):
    cab = make_readonly_input_cab()
    argv, _ = DockerBackend(workdir="/work", run_as_host_user=False)._wrap(cab, ["wsclean"], {"ms": f"{tmp_path}/obs.ms", "prefix": f"{tmp_path}/img"})
    mounts = [argv[i + 1] for i, a in enumerate(argv) if a == "-v"]
    assert mounts == ["/work:/work", f"{tmp_path}:{tmp_path}", f"{tmp_path}/obs.ms:{tmp_path}/obs.ms:ro"]


def test_apptainer_binds_the_nested_read_only_input(tmp_path):
    cab = make_readonly_input_cab()
    argv, _ = ApptainerBackend(workdir="/work")._wrap(cab, ["wsclean"], {"ms": f"{tmp_path}/obs.ms", "prefix": f"{tmp_path}/img"})
    binds = [argv[i + 1] for i, a in enumerate(argv) if a == "--bind"]
    assert binds == ["/work:/work", f"{tmp_path}:{tmp_path}", f"{tmp_path}/obs.ms:{tmp_path}/obs.ms:ro"]


def test_no_nested_mount_when_nothing_was_marked_read_only(tmp_path):
    # The upgrade path only re-asserts what a `writable: false` earned; an
    # ordinary writable input in the same directory adds no nested entry.
    cab = make_cab({"prefix": ("str", False, None), "ms": ("MS", False, None)})
    cab = cab.model_copy(
        update={
            "outputs_model": build_model("Out", {"restored_image": ("File", False, None)}),
            "field_meta": {"restored_image": ParamMeta(implicit="{prefix}-MFS-image.fits")},
        }
    )
    mounts = bind_dir_modes(cab, {"ms": f"{tmp_path}/obs.ms", "prefix": f"{tmp_path}/img"}, "/work")
    assert mounts == [("/work", True), (str(tmp_path), True)]


def test_write_target_under_a_read_only_directory_keeps_the_parent_read_only(tmp_path):
    # The other nesting shape: read-write target inside a read-only parent.
    # The parent keeps `:ro` for the input; the target is mounted inside it.
    (tmp_path / "products").mkdir()
    cab = make_readonly_input_cab()
    mounts = bind_dir_modes(cab, {"ms": f"{tmp_path}/obs.ms", "prefix": f"{tmp_path}/products/img"}, "/work")
    assert mounts == [("/work", True), (str(tmp_path), False), (f"{tmp_path}/products", True)]


def test_write_target_inside_a_read_only_input_is_refused(tmp_path):
    # Nesting resolves a target *beside* a read-only input; it cannot resolve
    # one *inside* it. "Never write this" and "put a product here" name the
    # same tree, so the declarations contradict and the run is refused on
    # every backend -- rather than mounting the read-only input read-write,
    # which is what happened before: `readonly_paths` is keyed by parent, so a
    # fresh mount key that IS a read-only input path recorded no upgrade.
    store = tmp_path / "store"
    store.mkdir()
    cab = Cab(
        name="tool",
        command="tool",
        image="tool:latest",
        inputs_model=create_model(
            "In",
            prefix=(Optional[str], None),
            store=(Optional[Path], Field(None, json_schema_extra={"writable": False})),
        ),
        outputs_model=build_model("Out", {"img": ("File", False, None)}),
        field_meta={"img": ParamMeta(implicit="{prefix}-image.fits")},
    )
    with pytest.raises(BackendError) as exc:
        bind_dir_modes(cab, {"store": str(store), "prefix": f"{store}/out"}, "/work")
    assert "'store'" in str(exc.value)  # names the input, not just the path
    assert "writable: false" in str(exc.value)


def test_write_target_deep_inside_a_read_only_input_is_refused(tmp_path):
    store = tmp_path / "store"
    store.mkdir()
    cab = Cab(
        name="tool",
        command="tool",
        image="tool:latest",
        inputs_model=create_model(
            "In",
            prefix=(Optional[str], None),
            store=(Optional[Path], Field(None, json_schema_extra={"writable": False})),
        ),
        outputs_model=build_model("Out", {"img": ("File", False, None)}),
        field_meta={"img": ParamMeta(implicit="{prefix}-image.fits")},
    )
    with pytest.raises(BackendError):
        bind_dir_modes(cab, {"store": str(store), "prefix": f"{store}/a/b/out"}, "/work")


def test_refusal_holds_even_when_the_directory_is_writable_for_other_reasons(tmp_path):
    # The contradiction is in the schema, not in how the mount table came out:
    # a writable sibling input making the parent read-write must not let a
    # target inside the read-only input through.
    store = tmp_path / "store"
    store.mkdir()
    cab = Cab(
        name="tool",
        command="tool",
        image="tool:latest",
        inputs_model=create_model(
            "In",
            prefix=(Optional[str], None),
            store=(Optional[Path], Field(None, json_schema_extra={"writable": False})),
            scratch=(Optional[Path], Field(None, json_schema_extra={"writable": True})),
        ),
        outputs_model=build_model("Out", {"img": ("File", False, None)}),
        field_meta={"img": ParamMeta(implicit="{prefix}-image.fits")},
    )
    inputs = {"store": str(store), "scratch": f"{tmp_path}/scratch.ms", "prefix": f"{store}/out"}
    with pytest.raises(BackendError):
        bind_dir_modes(cab, inputs, "/work")


def test_scratch_directory_is_mounted_like_a_product(tmp_path):
    """A `scratch` declaration exists to get a cache/log directory mounted
    without it being harvested. The mount half is indistinguishable from a
    product's -- the tool has to be able to write there either way.
    """
    cache = tmp_path / "cache"
    cache.mkdir()
    cab = Cab(
        name="ddf",
        command="ddf",
        image="tool:latest",
        inputs_model=build_model("In", {"cache_dir": ("str", False, None)}),
        outputs_model=OUT,
        scratch=["{cache_dir}/*"],
    )
    argv, _ = DockerBackend(workdir="/work", run_as_host_user=False)._wrap(cab, ["ddf"], {"cache_dir": str(cache)})
    mounts = {argv[i + 1] for i, a in enumerate(argv) if a == "-v"}
    assert mounts == {"/work:/work", f"{cache}:{cache}"}


def test_unset_scratch_target_adds_no_mount():
    # An optional cache directory left unset declares nothing -- and must not
    # resolve to a literal "None" path.
    cab = Cab(
        name="ddf",
        command="ddf",
        image="tool:latest",
        inputs_model=build_model("In", {"cache_dir": ("str", False, None)}),
        outputs_model=OUT,
        scratch=["{cache_dir}/*"],
    )
    argv, _ = DockerBackend(workdir="/work", run_as_host_user=False)._wrap(cab, ["ddf"], {"cache_dir": None})
    mounts = {argv[i + 1] for i, a in enumerate(argv) if a == "-v"}
    assert mounts == {"/work:/work"}


def test_apptainer_image_uri_scheme_handling():
    from shinobi.backends.container import _apptainer_image_uri

    # bare registry refs get a docker:// source so apptainer pulls them
    assert _apptainer_image_uri("quay.io/stimela2/casa6:6.7") == "docker://quay.io/stimela2/casa6:6.7"
    assert _apptainer_image_uri("tool:latest") == "docker://tool:latest"
    # already-schemed or local images are left untouched
    assert _apptainer_image_uri("docker://quay.io/x:1") == "docker://quay.io/x:1"
    assert _apptainer_image_uri("library://x/y:1") == "library://x/y:1"
    assert _apptainer_image_uri("/images/casa6.sif") == "/images/casa6.sif"
    assert _apptainer_image_uri("./casa6.sif") == "./casa6.sif"


# -- declared resource limits --


def test_docker_wrap_emits_declared_limits():
    cab = make_cab()
    cab = cab.model_copy(update={"resources": Resources(cpus=4, memory="8GiB")})
    argv, _ = DockerBackend(workdir="/work", run_as_host_user=False)._wrap(cab, ["tool"], {})
    assert "--cpus" in argv and argv[argv.index("--cpus") + 1] == "4"
    assert "--memory" in argv and argv[argv.index("--memory") + 1] == str(8 * 1024**3)
    # the limits must precede the image reference, not land in the command
    assert argv.index("--memory") < argv.index("tool:latest")


def test_apptainer_wrap_emits_declared_limits():
    """Apptainer really enforces these -- `--memory 256M --cpus 2` produces a
    cgroup scope with memory.max=268435456 -- so they are emitted rather than
    dropped as unsupported.
    """
    cab = make_cab().model_copy(update={"resources": Resources(cpus=2, memory="256MiB")})
    argv, _ = ApptainerBackend(workdir="/work")._wrap(cab, ["tool"], {})
    assert argv[:5] == ["apptainer", "exec", "--cpus", "2", "--memory"]
    assert argv[5] == str(256 * 1024**2)


def test_partial_declaration_emits_only_what_was_declared():
    cab = make_cab().model_copy(update={"resources": Resources(memory="1GiB")})
    argv, _ = DockerBackend(workdir="/work", run_as_host_user=False)._wrap(cab, ["tool"], {})
    assert "--memory" in argv
    assert "--cpus" not in argv


def test_undeclared_resources_change_nothing():
    cab = make_cab()
    argv, _ = DockerBackend(workdir="/work", run_as_host_user=False)._wrap(cab, ["tool"], {})
    assert "--cpus" not in argv
    assert "--memory" not in argv


# -- partial cgroup delegation (issue #39) --


@pytest.fixture
def delegate(monkeypatch):
    """Pretend this session was delegated exactly `controllers`."""

    def _set(*controllers):
        monkeypatch.setattr(container, "delegated_controllers", lambda *a, **k: frozenset(controllers))
        container._warned_drops.clear()

    return _set


def test_undelegated_dimension_is_dropped_not_the_whole_declaration(delegate, caplog):
    """The bug: one unenforceable dimension took the other down with it, and
    the run with it. Memory is delegated here, so memory is still enforced.
    """
    delegate("memory", "pids")
    cab = make_cab().model_copy(update={"resources": Resources(cpus=2, memory="256MiB")})
    with caplog.at_level("WARNING"):
        argv, _ = ApptainerBackend(workdir="/work")._wrap(cab, ["tool"], {})
    assert "--cpus" not in argv
    assert "--memory" in argv and argv[argv.index("--memory") + 1] == str(256 * 1024**2)
    # dropping enforcement silently would be the other half of the bug
    assert "--cpus" in caplog.text and "memory, pids" in caplog.text


def test_drop_is_warned_once_per_run(delegate, caplog):
    delegate("memory")
    cab = make_cab().model_copy(update={"resources": Resources(cpus=2, memory="256MiB")})
    with caplog.at_level("WARNING"):
        for _ in range(3):
            ApptainerBackend(workdir="/work")._wrap(cab, ["tool"], {})
    assert caplog.text.count("dropping --cpus") == 1


def test_docker_ignores_session_delegation(delegate):
    """Docker's limits are applied by a root daemon in its own cgroup tree,
    so what systemd delegated to *this* session is not evidence about them.
    """
    delegate("memory")
    cab = make_cab().model_copy(update={"resources": Resources(cpus=2, memory="256MiB")})
    argv, _ = DockerBackend(workdir="/work", run_as_host_user=False)._wrap(cab, ["tool"], {})
    assert "--cpus" in argv


def test_unknown_delegation_emits_everything(monkeypatch):
    """`None` means "couldn't tell" -- which must stay the loud old behaviour,
    never a silent drop.
    """
    monkeypatch.setattr(container, "delegated_controllers", lambda *a, **k: None)
    cab = make_cab().model_copy(update={"resources": Resources(cpus=2, memory="256MiB")})
    argv, _ = ApptainerBackend(workdir="/work")._wrap(cab, ["tool"], {})
    assert "--cpus" in argv and "--memory" in argv


def test_enforce_always_emits_undelegated_limits(delegate, monkeypatch):
    delegate("memory")
    monkeypatch.setenv("SHINOBI_EXECUTION__ENFORCE_RESOURCES", "always")
    cab = make_cab().model_copy(update={"resources": Resources(cpus=2, memory="256MiB")})
    argv, _ = ApptainerBackend(workdir="/work")._wrap(cab, ["tool"], {})
    assert "--cpus" in argv and "--memory" in argv


def test_enforce_never_emits_nothing(monkeypatch):
    monkeypatch.setenv("SHINOBI_EXECUTION__ENFORCE_RESOURCES", "never")
    cab = make_cab().model_copy(update={"resources": Resources(cpus=4, memory="8GiB")})
    argv, _ = DockerBackend(workdir="/work", run_as_host_user=False)._wrap(cab, ["tool"], {})
    assert "--cpus" not in argv and "--memory" not in argv


def test_remote_build_never_probes_this_host(delegate):
    """A Slurm job script is compiled here and run on a compute node, whose
    delegation this host knows nothing about.
    """
    delegate("memory")
    cab = make_cab().model_copy(update={"resources": Resources(cpus=2, memory="256MiB")})
    argv, _ = container.build_container_argv("apptainer", cab, ["tool"], {}, "/work", runs_here=False)
    assert "--cpus" in argv


# -- thread pools sized to the declaration --

THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def _env_values(argv, flag):
    """`{VAR: value}` for every `flag VAR=value` pair in argv."""
    return dict(argv[i + 1].split("=", 1) for i, token in enumerate(argv) if token == flag)


def _thread_env(argv, flag):
    return {k: v for k, v in _env_values(argv, flag).items() if k in THREAD_VARS}


def test_apptainer_exports_thread_env_matching_declared_cpus(no_thread_env):
    """A `--cpus` quota is invisible to OpenMP/BLAS, which size their pools to
    the host's cores; the container has to be told the number as well.
    """
    cab = make_cab().model_copy(update={"resources": Resources(cpus=4)})
    argv, _ = ApptainerBackend(workdir="/work")._wrap(cab, ["tool"], {})
    assert argv[:4] == ["apptainer", "exec", "--cpus", "4"]
    assert argv[4:10] == ["--env", "OMP_NUM_THREADS=4", "--env", "OPENBLAS_NUM_THREADS=4", "--env", "MKL_NUM_THREADS=4"]
    assert argv.index("MKL_NUM_THREADS=4") < argv.index("docker://tool:latest")


def test_docker_exports_thread_env_matching_declared_cpus(no_thread_env):
    cab = make_cab().model_copy(update={"resources": Resources(cpus=4)})
    argv, _ = DockerBackend(workdir="/work", run_as_host_user=False)._wrap(cab, ["tool"], {})
    assert argv == [
        "docker",
        "run",
        "--rm",
        "--cpus",
        "4",
        "-e",
        "OMP_NUM_THREADS=4",
        "-e",
        "OPENBLAS_NUM_THREADS=4",
        "-e",
        "MKL_NUM_THREADS=4",
        "-v",
        "/work:/work",
        "-w",
        "/work",
        "tool:latest",
        "tool",
    ]


@pytest.mark.parametrize("cpus,expected", [(1.5, "2"), (0.25, "1"), (4, "4")])
def test_thread_env_rounds_fractional_cpus_up(no_thread_env, cpus, expected):
    """Same rounding as Slurm's --cpus-per-task, with a floor of one thread."""
    cab = make_cab().model_copy(update={"resources": Resources(cpus=cpus)})
    argv, _ = ApptainerBackend(workdir="/work")._wrap(cab, ["tool"], {})
    assert _thread_env(argv, "--env") == dict.fromkeys(THREAD_VARS, expected)


@pytest.mark.parametrize("resources", [Resources(memory="1GiB"), Resources(cpus="all"), None])
@pytest.mark.parametrize("runtime,flag", [("apptainer", "--env"), ("docker", "-e")])
def test_no_thread_env_without_numeric_cpus(no_thread_env, resources, runtime, flag):
    """`"all"` has no number to give, and nothing else declares one."""
    cab = make_cab().model_copy(update={"resources": resources})
    argv, _ = container.build_container_argv(runtime, cab, ["tool"], {}, "/work")
    assert _thread_env(argv, flag) == {}


@pytest.mark.parametrize("runtime", ["apptainer", "singularity"])
def test_host_value_forwarded_under_apptainer(no_thread_env, monkeypatch, runtime):
    """apptainer passes the host value through, but an image's %environment
    overrides a passed-through value (verified on apptainer 1.5.5) -- so the
    user's own setting is forwarded with `--env`, which beats the image.
    """
    monkeypatch.setenv("OMP_NUM_THREADS", "8")
    cab = make_cab().model_copy(update={"resources": Resources(cpus=4)})
    argv, _ = container.build_container_argv(runtime, cab, ["tool"], {}, "/work")
    assert _thread_env(argv, "--env") == {"OMP_NUM_THREADS": "8", "OPENBLAS_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}


@pytest.mark.parametrize("runtime", ["apptainer", "singularity"])
@pytest.mark.parametrize("prefix", ["APPTAINERENV_", "SINGULARITYENV_"])
def test_runtime_prefixed_env_wins(no_thread_env, monkeypatch, runtime, prefix):
    """A prefixed variable already beats both host and image, so nothing is
    emitted for it -- not even a forwarded plain value, which it outranks.
    """
    monkeypatch.setenv(f"{prefix}MKL_NUM_THREADS", "2")
    monkeypatch.setenv("MKL_NUM_THREADS", "8")
    cab = make_cab().model_copy(update={"resources": Resources(cpus=4)})
    argv, _ = container.build_container_argv(runtime, cab, ["tool"], {}, "/work")
    assert _thread_env(argv, "--env") == {"OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4"}


@pytest.mark.parametrize("runtime", ["docker", "podman"])
def test_host_value_forwarded_under_docker(no_thread_env, monkeypatch, runtime):
    """docker passes no host environment, so leaving the flag out would lose
    the user's value rather than respect it.
    """
    monkeypatch.setenv("OMP_NUM_THREADS", "8")
    # a prefixed apptainer spelling means nothing to docker
    monkeypatch.setenv("APPTAINERENV_MKL_NUM_THREADS", "2")
    cab = make_cab().model_copy(update={"resources": Resources(cpus=4)})
    argv, _ = container.build_container_argv(runtime, cab, ["tool"], {}, "/work")
    assert _thread_env(argv, "-e") == {"OMP_NUM_THREADS": "8", "OPENBLAS_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}


@pytest.mark.parametrize("runtime,flag", [("apptainer", "--env"), ("docker", "-e")])
def test_empty_host_value_counts_as_unset(no_thread_env, monkeypatch, runtime, flag):
    monkeypatch.setenv("OMP_NUM_THREADS", "")
    monkeypatch.setenv("APPTAINERENV_OPENBLAS_NUM_THREADS", "")
    cab = make_cab().model_copy(update={"resources": Resources(cpus=4)})
    argv, _ = container.build_container_argv(runtime, cab, ["tool"], {}, "/work")
    assert _thread_env(argv, flag) == dict.fromkeys(THREAD_VARS, "4")


def test_thread_env_follows_declaration_when_cpus_dropped(no_thread_env, delegate):
    """Without the cpu controller there is no quota to enforce, but the
    declaration still says how many cores the step should use -- sizing is not
    enforcement.
    """
    delegate("memory")
    cab = make_cab().model_copy(update={"resources": Resources(cpus=2)})
    argv, _ = ApptainerBackend(workdir="/work")._wrap(cab, ["tool"], {})
    assert "--cpus" not in argv
    assert _thread_env(argv, "--env") == dict.fromkeys(THREAD_VARS, "2")


def test_thread_env_under_enforce_never(no_thread_env, monkeypatch):
    monkeypatch.setenv("SHINOBI_EXECUTION__ENFORCE_RESOURCES", "never")
    cab = make_cab().model_copy(update={"resources": Resources(cpus=4)})
    argv, _ = DockerBackend(workdir="/work", run_as_host_user=False)._wrap(cab, ["tool"], {})
    assert "--cpus" not in argv
    assert _thread_env(argv, "-e") == dict.fromkeys(THREAD_VARS, "4")


@pytest.mark.parametrize("runtime,flag", [("apptainer", "--env"), ("docker", "-e")])
def test_limit_threads_opt_out(no_thread_env, monkeypatch, runtime, flag):
    monkeypatch.setenv("SHINOBI_EXECUTION__LIMIT_THREADS", "false")
    cab = make_cab().model_copy(update={"resources": Resources(cpus=4)})
    argv, _ = container.build_container_argv(runtime, cab, ["tool"], {}, "/work")
    assert _thread_env(argv, flag) == {}
    assert "--cpus" in argv


def test_remote_build_exports_thread_env(no_thread_env, delegate):
    delegate("memory")
    cab = make_cab().model_copy(update={"resources": Resources(cpus=3)})
    argv, _ = container.build_container_argv("apptainer", cab, ["tool"], {}, "/work", runs_here=False)
    assert _thread_env(argv, "--env") == dict.fromkeys(THREAD_VARS, "3")


@pytest.mark.parametrize("runtime,flag", [("apptainer", "--env"), ("docker", "-e")])
def test_private_tmp_and_thread_env_coexist(no_thread_env, runtime, flag, tmp_path):
    cab = make_cab().model_copy(update={"resources": Resources(cpus=2)})
    argv, _ = container.build_container_argv(runtime, cab, ["tool"], {}, "/work", private_tmp_host=str(tmp_path / "tmp"))
    assert _env_values(argv, flag) == {"TMPDIR": "/ninja-tmp", **dict.fromkeys(THREAD_VARS, "2")}


def test_thread_env_decision_is_logged(no_thread_env, monkeypatch, caplog):
    monkeypatch.setenv("OMP_NUM_THREADS", "8")
    monkeypatch.setenv("SINGULARITYENV_MKL_NUM_THREADS", "2")
    cab = make_cab().model_copy(update={"resources": Resources(cpus=4)})
    with caplog.at_level("DEBUG", logger="shinobi.backends.container"):
        container.build_container_argv("apptainer", cab, ["tool"], {}, "/work")
    assert "exported OPENBLAS_NUM_THREADS" in caplog.text
    assert "forwarded from the host OMP_NUM_THREADS" in caplog.text
    assert "left to APPTAINERENV_/SINGULARITYENV_ MKL_NUM_THREADS" in caplog.text


@pytest.mark.parametrize("cleanenv", ["APPTAINER_CLEANENV", "SINGULARITY_CLEANENV", "APPTAINER_CONTAINALL", "SINGULARITY_CONTAINALL"])
@pytest.mark.parametrize("runtime", ["apptainer", "singularity"])
def test_plain_host_value_does_not_count_under_cleanenv(no_thread_env, monkeypatch, cleanenv, runtime):
    """A clean environment keeps a plain host VAR out of the container: it is
    not the user's setting there, so it is neither forwarded nor allowed to
    displace the declared count. The prefixed forms still get through.
    """
    monkeypatch.setenv(cleanenv, "1")
    monkeypatch.setenv("OMP_NUM_THREADS", "8")
    monkeypatch.setenv("APPTAINERENV_MKL_NUM_THREADS", "2")
    cab = make_cab().model_copy(update={"resources": Resources(cpus=4)})
    argv, _ = container.build_container_argv(runtime, cab, ["tool"], {}, "/work")
    assert _thread_env(argv, "--env") == {"OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4"}


@pytest.mark.parametrize("value", ["0", "false", "No", ""])
def test_cleanenv_explicitly_off_keeps_host_value(no_thread_env, monkeypatch, value):
    monkeypatch.setenv("APPTAINER_CLEANENV", value)
    monkeypatch.setenv("OMP_NUM_THREADS", "8")
    cab = make_cab().model_copy(update={"resources": Resources(cpus=4)})
    argv, _ = container.build_container_argv("apptainer", cab, ["tool"], {}, "/work")
    assert _thread_env(argv, "--env")["OMP_NUM_THREADS"] == "8"


def test_cleanenv_does_not_affect_docker(no_thread_env, monkeypatch):
    monkeypatch.setenv("APPTAINER_CLEANENV", "1")
    monkeypatch.setenv("OMP_NUM_THREADS", "8")
    cab = make_cab().model_copy(update={"resources": Resources(cpus=4)})
    argv, _ = container.build_container_argv("docker", cab, ["tool"], {}, "/work")
    assert _thread_env(argv, "-e")["OMP_NUM_THREADS"] == "8"


@pytest.fixture
def broken_default_config(monkeypatch, tmp_path):
    """A default config file that cannot be loaded."""
    from shinobi.config import AppConfig

    bad = tmp_path / "config.yml"
    bad.write_text("execution: [not, a, mapping\n")
    monkeypatch.setattr("shinobi.config.DEFAULT_CONFIG_FILE", bad)
    monkeypatch.setattr(AppConfig, "_config_file", bad)
    with pytest.raises(Exception):
        AppConfig.load()
    return bad


@pytest.mark.parametrize("runtime", ["apptainer", "docker"])
def test_undeclared_step_never_reads_default_config(broken_default_config, runtime):
    """Only a declaration needs the execution settings; a step declaring
    nothing must not start failing because the config file is unreadable.
    """
    argv, _ = container.build_container_argv(runtime, make_cab(), ["tool"], {}, "/work")
    assert "tool:latest" in argv or "docker://tool:latest" in argv


def test_explicit_execution_settings_skip_the_default_config(no_thread_env, broken_default_config):
    from shinobi.config import ExecutionConfig

    cab = make_cab().model_copy(update={"resources": Resources(cpus=4)})
    argv, _ = container.build_container_argv("apptainer", cab, ["tool"], {}, "/work", execution=ExecutionConfig(limit_threads=False))
    assert _thread_env(argv, "--env") == {}
    assert "--cpus" in argv


@pytest.fixture
def opt_out_config(no_thread_env, monkeypatch, tmp_path):
    """The run's config, loaded from a `--config` file that turns the
    variables off while the default config leaves them on.
    """
    from shinobi.config import AppConfig

    monkeypatch.setattr(AppConfig, "_config_file", AppConfig._config_file)  # load() rebinds it; restore after
    path = tmp_path / "run.yml"
    path.write_text("execution:\n  limit_threads: false\n")
    config = AppConfig.load(config_file=path)
    monkeypatch.setattr(AppConfig, "_config_file", tmp_path / "missing.yml")
    assert config.execution.limit_threads is False and AppConfig.load().execution.limit_threads is True
    return config


@pytest.mark.parametrize("name", ["apptainer", "docker"])
def test_config_file_opt_out_reaches_container_backend(no_thread_env, opt_out_config, name):
    from shinobi.steps.dispatch import get_step_backend

    backend = get_step_backend(name, config=opt_out_config)
    cab = make_cab().model_copy(update={"resources": Resources(cpus=4)})
    argv, _ = backend._wrap(cab, ["tool"], {})
    assert _thread_env(argv, "--env" if name == "apptainer" else "-e") == {}
    assert "--cpus" in argv


def test_backends_without_config_ignore_it(opt_out_config):
    from shinobi.backends import get_backend
    from shinobi.backends.native import NativeBackend

    assert isinstance(get_backend("native", config=opt_out_config), NativeBackend)


def test_config_file_opt_out_reaches_a_dispatched_cab(no_thread_env, opt_out_config, monkeypatch):
    """The real route: `_dispatch(_config=...)` -> step ctx -> `_run_cab` ->
    backend, as the CLI's `--config` and a detached worker's bundle config
    both travel.
    """
    from shinobi.results import BackendRun
    from shinobi.steps.dispatch import _dispatch

    seen = []

    def fake_run(argv, **kwargs):
        seen.append(argv)
        return BackendRun(returncode=0)

    monkeypatch.setattr(container, "run_streaming", fake_run)
    cab = make_cab().model_copy(update={"resources": Resources(cpus=4)})
    _dispatch(cab, None, backend="apptainer", _config=opt_out_config)
    assert "--cpus" in seen[0]
    assert _thread_env(seen[0], "--env") == {}


@pytest.mark.parametrize(
    "stderr",
    [
        # apptainer 1.3.0, verbatim from issue #39
        (
            "FATAL:   container creation failed: while applying cgroups config: while setting cgroup limits: openat2 "
            "/sys/fs/cgroup/user.slice/user-20001.slice/user@20001.service/user.slice/apptainer-3628201.scope/cpu.max: "
            "no such file or directory"
        ),
        # crun/podman's spelling of the same wall
        "Error: OCI runtime error: crun: the requested cgroup controller `cpu` is not available",
    ],
)
def test_cgroup_failure_hint_names_cause_and_remedy(stderr, delegate):
    delegate("memory", "pids")
    hint = container.cgroup_failure_hint(stderr, "apptainer")
    assert hint is not None
    assert "`cpu` cgroup controller is not delegated" in hint
    assert "memory, pids" in hint  # what you *do* have
    assert "Delegate=cpu" in hint  # and how to get the rest


def test_cgroup_failure_hint_stays_out_of_unrelated_failures():
    assert container.cgroup_failure_hint("Segmentation fault (core dumped)", "apptainer") is None
    assert container.cgroup_failure_hint("wsclean: error: no such file or directory", "apptainer") is None


@pytest.mark.parametrize("backend", [DockerBackend, ApptainerBackend])
@pytest.mark.parametrize("relative", [False, True])
@pytest.mark.parametrize("exists", [False, True])
def test_declared_sibling_writes_under_shadowed_workdir(backend, relative, exists, tmp_path):
    products = tmp_path / "products"
    products.mkdir()
    ms = products / "obs.ms"
    ms.mkdir()
    output = products / "images"
    scratch = products / "scratch"
    if exists:
        output.mkdir()
        scratch.mkdir()
    cab = make_readonly_input_cab().model_copy(update={"scratch": ["{prefix}-scratch/*"]})
    prefix = output / "image"
    value = str(prefix.relative_to(tmp_path) if relative else prefix)
    inputs = {"ms": str(ms), "prefix": value}
    mounts = bind_dir_modes(cab, inputs, str(tmp_path))

    def effective(path):
        applicable = [(Path(root), writable) for root, writable in mounts if path.is_relative_to(Path(root))]
        return max(applicable, key=lambda item: len(item[0].parts))[1]

    assert effective(ms) is False
    assert effective(output) is True
    assert effective(Path(str(prefix) + "-scratch")) is True
    argv, _ = backend(workdir=str(tmp_path))._wrap(cab, ["tool"], inputs)
    flag = "-v" if backend is DockerBackend else "--bind"
    bindings = [argv[i + 1] for i, token in enumerate(argv) if token == flag]
    assert all(f"{root}:{root}" + ("" if writable else ":ro") in bindings for root, writable in mounts)
