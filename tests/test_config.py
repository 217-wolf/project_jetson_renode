"""Testy wczytywania konfiguracji (default.yaml + lokalne nadpisania)."""
import yaml

from jetson_reid import config


def test_merge_overrides_only_given_keys():
    base = {"camera": {"device_id": 2, "width": 640}, "system": {"device": "cuda"}}

    merged = config.merge_config(base, {"camera": {"device_id": 0}})

    assert merged == {"camera": {"device_id": 0, "width": 640}, "system": {"device": "cuda"}}
    assert base["camera"]["device_id"] == 2  # oryginał nienaruszony


def test_local_config_is_applied(tmp_path, monkeypatch):
    default = tmp_path / "default.yaml"
    local = tmp_path / "local.yaml"
    default.write_text(yaml.safe_dump({"camera": {"device_id": 2, "backend": "AUTO"}}))
    local.write_text(yaml.safe_dump({"camera": {"device_id": 0}}))
    monkeypatch.setattr(config, "DEFAULT_CONFIG", default)
    monkeypatch.setattr(config, "LOCAL_CONFIG", local)

    assert config.load_config()["camera"] == {"device_id": 0, "backend": "AUTO"}


def test_explicit_path_ignores_local_config(tmp_path, monkeypatch):
    explicit = tmp_path / "explicit.yaml"
    local = tmp_path / "local.yaml"
    explicit.write_text(yaml.safe_dump({"camera": {"device_id": 5}}))
    local.write_text(yaml.safe_dump({"camera": {"device_id": 0}}))
    monkeypatch.setattr(config, "LOCAL_CONFIG", local)

    assert config.load_config(explicit)["camera"]["device_id"] == 5
