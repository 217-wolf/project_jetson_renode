"""Ścieżki benchmarku liczone od katalogu głównego repozytorium.

Dzięki temu benchmark działa niezależnie od folderu, z którego go uruchomiono.
"""
from pathlib import Path

# research/detection_benchmark/paths.py -> katalog główny repozytorium
PROJECT_ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_DIR = Path(__file__).resolve().parent

CONFIG_PATH = BENCHMARK_DIR / "configs" / "benchmark.yaml"

# Wyniki to artefakty – lądują poza kodem i poza gitem
REPORTS_DIR = PROJECT_ROOT / "artifacts" / "benchmark_reports"
RESULTS_CSV = REPORTS_DIR / "results.csv"
PLOTS_DIR = REPORTS_DIR / "plots"


def resolve(path) -> Path:
    """Ścieżkę względną z configu licz od katalogu głównego repozytorium."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path
