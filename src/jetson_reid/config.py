"""Wczytywanie konfiguracji i rozwiązywanie ścieżek projektu.

Ścieżki względne z pliku konfiguracyjnego są liczone od katalogu głównego
repozytorium, dzięki czemu program działa niezależnie od tego, z jakiego
folderu został uruchomiony.
"""
from pathlib import Path
from typing import Optional, Union

import yaml

# src/jetson_reid/config.py -> katalog główny repozytorium
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"


def resolve_path(path: Union[str, Path]) -> Path:
    """Zwróć ścieżkę bezwzględną; względną licz od katalogu głównego projektu."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_config(config_path: Optional[Union[str, Path]] = None) -> dict:
    """Wczytaj plik YAML z konfiguracją (domyślnie configs/default.yaml)."""
    path = resolve_path(config_path) if config_path else DEFAULT_CONFIG
    with open(path, encoding="utf-8") as file:
        return yaml.safe_load(file)
