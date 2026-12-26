from pathlib import Path

import pytest
from pydantic import ValidationError

from shinobi import config
from shinobi.config import AppConfig, ProvenanceConfig


def test_the_hosts_own_config_file_is_never_read():
    """By a test, that is (see `_no_host_config`): with or without `load()`,
    which picks the default file itself."""
    AppConfig.load()
    for path in (config.DEFAULT_CONFIG_FILE, AppConfig._config_file):
        assert not path.exists() and not path.is_relative_to(Path.home() / ".shinobi")


def test_defaults_when_no_file_or_env(tmp_path, monkeypatch):
    monkeypatch.delenv("SHINOBI_BACKEND__DEFAULT", raising=False)
    cfg = AppConfig.load(config_file=tmp_path / "missing.yml")
    assert cfg.backend.default == "apptainer"
    # Opt-out, not opt-in: root-by-default is Docker's own footgun.
    assert cfg.backend.run_as_host_user is True


def test_run_as_host_user_can_be_disabled(tmp_path, monkeypatch):
    monkeypatch.delenv("SHINOBI_BACKEND__RUN_AS_HOST_USER", raising=False)
    config_file = tmp_path / "config.yml"
    config_file.write_text("backend:\n  run_as_host_user: false\n")
    cfg = AppConfig.load(config_file=config_file)
    assert cfg.backend.run_as_host_user is False


@pytest.mark.parametrize("backend", ["docker", "native"])
def test_config_file_overrides_defaults(tmp_path, monkeypatch, backend):
    monkeypatch.delenv("SHINOBI_BACKEND__DEFAULT", raising=False)
    config_file = tmp_path / "config.yml"
    config_file.write_text(f"backend:\n  default: {backend}\n")
    cfg = AppConfig.load(config_file=config_file)
    assert cfg.backend.default == backend


def test_env_overrides_config_file(tmp_path, monkeypatch):
    config_file = tmp_path / "config.yml"
    config_file.write_text("backend:\n  default: docker\n")
    monkeypatch.setenv("SHINOBI_BACKEND__DEFAULT", "podman")
    cfg = AppConfig.load(config_file=config_file)
    assert cfg.backend.default == "podman"


def test_log_file_defaults_to_none(tmp_path):
    cfg = AppConfig.load(config_file=tmp_path / "missing.yml")
    assert cfg.log.file is None


def test_log_override_merges_with_config_file(tmp_path, monkeypatch):
    monkeypatch.delenv("SHINOBI_LOG__DIR", raising=False)
    config_file = tmp_path / "config.yml"
    config_file.write_text("log:\n  dir: logs\n  level: WARNING\n")
    cfg = AppConfig.load(config_file=config_file, log={"file": "run.log", "level": "DEBUG"})
    # Partial overrides deep-merge with the file: untouched keys survive.
    assert cfg.log.file == "run.log"
    assert cfg.log.level == "DEBUG"
    assert cfg.log.dir == "logs"


def test_explicit_override_wins_over_everything(tmp_path, monkeypatch):
    config_file = tmp_path / "config.yml"
    config_file.write_text("backend:\n  default: docker\n")
    monkeypatch.setenv("SHINOBI_BACKEND__DEFAULT", "podman")
    cfg = AppConfig.load(config_file=config_file, backend={"default": "apptainer"})
    assert cfg.backend.default == "apptainer"


def test_capture_limits_default_to_a_bounded_capture(tmp_path):
    cfg = AppConfig.load(config_file=tmp_path / "missing.yml")
    assert cfg.log.capture_head_lines == 5_000
    assert cfg.log.capture_tail_lines == 5_000


def test_capture_limits_are_configurable(tmp_path):
    config_file = tmp_path / "config.yml"
    config_file.write_text("log:\n  capture_head_lines: 10\n  capture_tail_lines: 20\n")
    cfg = AppConfig.load(config_file=config_file)
    assert cfg.log.capture_head_lines == 10
    assert cfg.log.capture_tail_lines == 20


def test_negative_capture_limit_is_rejected_at_load(tmp_path):
    """Rejected here rather than clamped in the buffer, so the message can
    still name the key the operator got wrong.
    """
    config_file = tmp_path / "config.yml"
    config_file.write_text("log:\n  capture_head_lines: -1\n")
    with pytest.raises(ValidationError):
        AppConfig.load(config_file=config_file)


def test_infinite_cpu_budget_loads_as_unbounded(tmp_path, monkeypatch):
    monkeypatch.setattr(AppConfig, "_config_file", AppConfig._config_file)  # load() rebinds it; restore after
    monkeypatch.delenv("SHINOBI_EXECUTION__RESOURCES__CPUS", raising=False)
    config_file = tmp_path / "config.yml"
    config_file.write_text("execution:\n  resources:\n    cpus: .inf\n")
    cfg = AppConfig.load(config_file=config_file)
    assert cfg.execution.resources.cpus == "unbounded"


def test_nan_cpu_budget_is_rejected_at_load(tmp_path, monkeypatch):
    monkeypatch.setattr(AppConfig, "_config_file", AppConfig._config_file)  # load() rebinds it; restore after
    monkeypatch.delenv("SHINOBI_EXECUTION__RESOURCES__CPUS", raising=False)
    config_file = tmp_path / "config.yml"
    config_file.write_text("execution:\n  resources:\n    cpus: .nan\n")
    with pytest.raises(ValidationError, match=r"execution\.resources\.cpus"):
        AppConfig.load(config_file=config_file)


@pytest.mark.parametrize(
    "config, explicit, inherited_pin, expected",
    [
        # the last element is the expected manifest, then pin
        ({}, None, None, (False, False)),
        ({"enabled": True}, None, None, (True, True)),
        ({"manifest": True}, None, None, (True, False)),
        ({"enabled": True, "pin": False}, None, None, (True, False)),
        ({"enabled": True, "manifest": False}, None, None, (False, True)),
        ({"pin": True}, None, None, (False, True)),
        # an explicit call-level value sets both, over config and inheritance
        ({"enabled": True, "manifest": True, "pin": True}, False, True, (False, False)),
        ({"manifest": False, "pin": False}, True, False, (True, True)),
        # an inherited pin outranks config and never touches the manifest
        ({"enabled": True, "pin": True}, None, False, (True, False)),
        ({"pin": False}, None, True, (False, True)),
    ],
)
def test_provenance_switches_resolve(config, explicit, inherited_pin, expected):
    assert ProvenanceConfig(**config).resolve(explicit, inherited_pin=inherited_pin) == expected


def test_specific_provenance_key_wins_over_enabled_across_sources(tmp_path, monkeypatch):
    config_file = tmp_path / "config.yml"
    config_file.write_text("provenance:\n  enabled: true\n")
    monkeypatch.setenv("SHINOBI_PROVENANCE__PIN", "false")
    assert AppConfig.load(config_file=config_file).provenance.resolve() == (True, False)

    config_file.write_text("provenance:\n  manifest: true\n")
    monkeypatch.delenv("SHINOBI_PROVENANCE__PIN")
    monkeypatch.setenv("SHINOBI_PROVENANCE__ENABLED", "false")
    assert AppConfig.load(config_file=config_file).provenance.resolve() == (True, False)


@pytest.mark.parametrize("mode", ["python", "json"])
@pytest.mark.parametrize("provenance", [{"enabled": True}, {"manifest": True}, {"enabled": True, "pin": False}])
def test_provenance_switches_survive_a_full_config_dump(mode, provenance):
    """Bundles store a full dump, in which every field counts as set."""
    config = AppConfig(provenance=provenance)
    restored = AppConfig.model_validate(config.model_dump(mode=mode))
    assert restored.provenance.resolve() == config.provenance.resolve()


def test_provenance_dump_without_the_separate_switches_follows_enabled():
    config = AppConfig().model_dump(mode="json")
    config["provenance"] = {"enabled": True, "dir": ".shinobi/runs"}
    assert AppConfig.model_validate(config).provenance.resolve() == (True, True)


def test_legacy_state_section_is_ignored_with_warning(tmp_path, monkeypatch):
    config_file = tmp_path / "config.yml"
    config_file.write_text("state:\n  dir: .shinobi/states\n")
    with pytest.warns(UserWarning, match="AppConfig.state is ignored"):
        loaded = AppConfig.load(config_file=config_file)
    assert isinstance(loaded, AppConfig)

    # Reset the class-level config file so model_validate tests only the dict payload.
    monkeypatch.setattr(AppConfig, "_config_file", tmp_path / "missing.yml")

    dumped = loaded.model_dump(mode="json")
    assert "state" not in dumped
    dumped["state"] = {"dir": ".shinobi/states"}
    with pytest.warns(UserWarning, match="AppConfig.state is ignored"):
        restored = AppConfig.model_validate(dumped)
    assert restored == loaded

    with pytest.raises(ValidationError):
        AppConfig.model_validate({"unknown_section": {"x": 1}})
