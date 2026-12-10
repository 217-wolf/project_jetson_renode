# Projekt Rozpoznawania obiektów - Nvidia Jetson i Renode

## Uruchomienie

Jednorazowo, w aktywnym środowisku wirtualnym:

```bash
pip install -r requirements.txt
pip install -e .
```

Wagi modeli wklej do `artifacts/models/` (szczegóły w `artifacts/README.md`). Konfiguracja: `configs/default.yaml`.

```bash
python -m jetson_reid                                  # GUI (domyślnie)
python -m jetson_reid --mode camera                    # podgląd z kamery z ReID
python -m jetson_reid --mode camera --video plik.mp4   # ReID na pliku wideo
python -m jetson_reid --mode camera --video plik.mp4 --reset   # j.w., od ID #1
python -m jetson_reid --mode analyze --image obraz.jpg
python -m jetson_reid --mode collect                   # GUI zbierania embeddingów
```

Komenda działa tak samo na Linuksie (Jetson) i Windowsie. Zamiast `python -m jetson_reid` można też pisać `jetson-reid`.

## Struktura repozytorium

| Folder | Zawartość |
|---|---|
| `src/jetson_reid/` | kod systemu (detekcja, ReID, GUI) |
| `configs/` | pliki konfiguracyjne |
| `research/` | badania i eksperymenty, m.in. `detection_benchmark/` – porównanie modeli detekcji |
| `tests/` | testy automatyczne (`pytest`) |
| `examples/` | przykłady użycia pakietu |
| `artifacts/` | modele, baza embeddingów, nagrania (lokalnie, poza gitem) |
| `docs/` | dokumentacja i notatki (Obsidian Vault): plan projektu, Jetsony, postępy |
