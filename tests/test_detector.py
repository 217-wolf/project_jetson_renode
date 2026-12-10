"""Testy filtra klas detektora (podstawiony model YOLO – bez wag i GPU)."""
import pytest
import yaml

pytest.importorskip("ultralytics")

from jetson_reid.detection import detector as detector_module  # noqa: E402
from jetson_reid.detection.detector import ObjectDetector  # noqa: E402


class FakeYOLO:
    """Zapamiętuje, o jakie klasy prosił detektor; nie zwraca detekcji."""

    names = {0: "person", 1: "bicycle", 2: "car"}

    def __init__(self, path):
        self.calls = []

    def __call__(self, image, classes=None, **kwargs):
        self.calls.append(classes)
        return []

    def to(self, device):
        return self


def make_detector(tmp_path, monkeypatch, classes):
    config = {"models": {"yolo": {
        "path": "model.pt", "engine_path": "brak.engine",
        "confidence_threshold": 0.5, "image_size": 640, "classes": classes,
    }}}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(detector_module, "YOLO", FakeYOLO)
    monkeypatch.setattr(detector_module.torch.cuda, "is_available", lambda: False)
    return ObjectDetector(path)


def test_only_classes_from_config_are_detected(tmp_path, monkeypatch):
    det = make_detector(tmp_path, monkeypatch, ["person"])

    det.detect(None)

    assert det.model.calls == [[0]]


def test_null_in_config_detects_all_classes(tmp_path, monkeypatch):
    det = make_detector(tmp_path, monkeypatch, None)

    det.detect(None)

    assert det.model.calls == [None]


def test_explicit_classes_override_config(tmp_path, monkeypatch):
    # GUI "dodaj wzorzec" prosi o konkretną klasę niezależnie od configu
    det = make_detector(tmp_path, monkeypatch, ["person"])

    det.detect(None, classes=["car"])

    assert det.model.calls == [[2]]


def test_unknown_classes_fall_back_to_all(tmp_path, monkeypatch):
    det = make_detector(tmp_path, monkeypatch, ["literówka"])

    det.detect(None)

    assert det.model.calls == [None]
