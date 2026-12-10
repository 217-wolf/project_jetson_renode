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
