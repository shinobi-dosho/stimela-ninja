import pytest
from pydantic import ValidationError

from shinobi.config import AppConfig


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
