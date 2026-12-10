# Projekt Rozpoznawania obiektów - Nvidia Jetson i Renode

## Uruchomienie

```bash
pip install -r requirements.txt
pip install -e .
python -m jetson_reid
```

- tryby i opcje: `python -m jetson_reid --help` ([src/jetson_reid/cli.py](src/jetson_reid/cli.py))
- konfiguracja: [configs/default.yaml](configs/default.yaml)
- wagi modeli: [artifacts/README.md](artifacts/README.md)

## Struktura repozytorium

| Folder | Zawartość |
|---|---|
| [src/jetson_reid/](src/jetson_reid/) | kod systemu |
| [configs/](configs/) | konfiguracja |
| [research/](research/) | badania i eksperymenty |
| [tests/](tests/) | testy (`pytest`) |
| [examples/](examples/) | przykłady użycia |
| [artifacts/](artifacts/) | modele i dane lokalne (poza gitem) |
| [docs/](docs/) | dokumentacja |

## Dokumentacja (`docs/`)

| Gdzie | Co |
|---|---|
| [docs/organizacja/plan_projektu.md](docs/organizacja/plan_projektu.md) | cel projektu, etapy, uczenie modelu, elektronika |
| [docs/organizacja/](docs/organizacja/) | podział na zespoły, pytania do etapów |
| [docs/sprzet/jetsony.md](docs/sprzet/jetsony.md) | wersje Jetsonów, bootowanie |
| [docs/architektura/](docs/architektura/) | opis modułów kodu, pipeline ReID, zgłoszone problemy |
| [docs/postepy/](docs/postepy/) | notatki z postępów prac |
| [docs/model/](docs/model/) | model projektu (Visual Paradigm) |
| [docs/assets/](docs/assets/) | obrazy do notatek |

Folder `docs/` można otworzyć w Obsidianie jako vault.
