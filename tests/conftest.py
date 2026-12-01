"""Wspólne fixture'y dla testów."""
import pytest
import yaml


@pytest.fixture
def config_file(tmp_path):
    """Minimalny config wskazujący na tymczasową bazę wzorców (nie rusza artifacts/)."""
    config = {
        "patterns": {
            "database_path": str(tmp_path / "patterns_database"),
            "matching_threshold": {"person": 0.9, "default": 0.85},
        },
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path
