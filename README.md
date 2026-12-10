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
