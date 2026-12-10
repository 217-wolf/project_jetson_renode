# Artefakty

Pliki binarne i dane, które nie są kodem. Zawartość tego folderu **nie jest trzymana w repozytorium** — każdy ma ją tylko lokalnie.

| Folder | Zawartość | Skąd się bierze |
|---|---|---|
| `models/` | wagi modeli (`*.pt`, `*.engine`, `*.onnx`) | wklejasz ręcznie, patrz niżej |
| `patterns_database/` | `known/` – ręcznie dodane wzorce, `reid/` – tożsamości ReID zbierane automatycznie | tworzy program |
| `recordings/` | nagrania z adnotacjami z trybu `camera` | tworzy program |
| `outputs/` | obrazy wynikowe z analizy i testów (`analiza_*.jpg`, `test_*.jpg`) | tworzy program |
| `benchmark_reports/` | wyniki i wykresy benchmarku detekcji | tworzy `research/detection_benchmark` |

## Modele

Folder `models/` istnieje w repozytorium tylko jako pusty katalog (`.gitkeep`). Wklej do niego wagi, których używa konfiguracja:

- `configs/default.yaml` → `models.yolo.path` (domyślnie `artifacts/models/yolov8n.pt`)
- `research/detection_benchmark/configs/benchmark.yaml` → pole `model` w każdym eksperymencie

Pretrenowane wagi YOLO (np. `yolov8n.pt`, `yolo26n.pt`) można pobrać z [Ultralytics](https://docs.ultralytics.com/models/). Eksport TensorRT (`.engine`) trzeba wygenerować osobno na każdym Jetsonie.

## OSNet – model ReID dla osób

Bez wag OSNet program działa, ale osoby są opisywane przez EfficientNet z ImageNet, który nie odróżnia konkretnych ludzi – w logu pojawi się wtedy ostrzeżenie `Brak wag OSNet`.

1. Otwórz [model zoo Torchreid](https://kaiyangzhou.github.io/deep-person-reid/MODEL_ZOO) i pobierz wagi `osnet_x0_25` wytrenowane na **MSMT17** (link do Google Drive w tabeli). Wersja z tabeli „cross-domain” (`combineall`) zwykle lepiej radzi sobie na nowych kamerach.
2. Zapisz plik jako `artifacts/models/osnet_x0_25_msmt17.pth` – albo zostaw oryginalną nazwę i wpisz ją w `configs/local.yaml`:
   ```yaml
   models:
     feature_extractor:
       osnet_weights: "artifacts/models/<nazwa_pliku>.pth"
   ```
3. Przy innym wariancie (np. `osnet_x1_0`) ustaw też `osnet_model`. Wariant musi pasować do pliku wag – inaczej w logu pojawi się błąd wczytywania.

Pakiet `torchreid` **nie jest potrzebny** – architektura OSNet jest wbudowana w projekt (`src/jetson_reid/reid/osnet.py`). Po uruchomieniu log `Ekstraktor dla osób: osnet` potwierdza, że model działa.

Progi trackera ReID są w sekcji `reid` w `configs/default.yaml`. Przy każdej nowej tożsamości log pokazuje podobieństwo do najbliższej znanej osoby – na tej podstawie można je dostroić (najlepiej w `configs/local.yaml`).
