"""Wczytywanie konfiguracji i rozwiązywanie ścieżek projektu.

Ścieżki względne z pliku konfiguracyjnego są liczone od katalogu głównego
repozytorium, dzięki czemu program działa niezależnie od tego, z jakiego
folderu został uruchomiony.

Ustawienia specyficzne dla jednego komputera (np. numer kamery) wpisuje się
w ``configs/local.yaml``. Plik jest ignorowany przez git i nakładany na
``configs/default.yaml`` – wystarczy w nim podać tylko zmienione klucze.
"""
from pathlib import Path
from typing import Optional, Union

import yaml

# src/jetson_reid/config.py -> katalog główny repozytorium
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"
LOCAL_CONFIG = PROJECT_ROOT / "configs" / "local.yaml"


def resolve_path(path: Union[str, Path]) -> Path:
    """Zwróć ścieżkę bezwzględną; względną licz od katalogu głównego projektu."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _read_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def merge_config(base: dict, override: dict) -> dict:
    """Nałóż ``override`` na ``base``; słowniki łączone rekurencyjnie."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge_config(merged[key], value)
        else:
            merged[key] = value
    return merged


def reid_store_path(config: Optional[dict] = None) -> Path:
    """Jedyny folder z tożsamościami ReID: ``<database_path>/reid``."""
    config = config or load_config()
    return resolve_path(config["patterns"]["database_path"]) / "reid"


def output_dir() -> Path:
    """Folder na obrazy wynikowe (analizy, testy); tworzony w razie potrzeby."""
    path = PROJECT_ROOT / "artifacts" / "outputs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_config(config_path: Optional[Union[str, Path]] = None) -> dict:
    """Wczytaj konfigurację.

    Bez argumentu: ``configs/default.yaml`` z nałożonym ``configs/local.yaml``
    (jeśli istnieje). Z podaną ścieżką: wyłącznie wskazany plik.
    """
    if config_path:
        return _read_yaml(resolve_path(config_path))

    config = _read_yaml(DEFAULT_CONFIG)
    if LOCAL_CONFIG.exists():
        config = merge_config(config, _read_yaml(LOCAL_CONFIG))
    return config
