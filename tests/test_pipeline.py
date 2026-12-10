"""Testy wspólnego przetwarzania klatki (bez YOLO i sieci – podstawione obiekty)."""
import numpy as np

from jetson_reid import config
from jetson_reid.pipeline import FramePipeline, clamp_bbox, crop_bbox
from jetson_reid.reid.reid_tracker import EmbeddingStore, PersistentReIDTracker


class FakeDetector:
    def __init__(self, detections):
        self.detections = detections

    def detect(self, frame):
        return [dict(d) for d in self.detections]


class FakeExtractor:
    """Embedding = średni kolor wycinka; zapamiętuje kształty wycinków."""

    def __init__(self):
        self.crop_shapes = []

    def extract(self, crop, class_name):
        self.crop_shapes.append(crop.shape)
        if crop.size == 0:
            return None
        return crop.reshape(-1, 3).mean(axis=0) + 1.0


class FakeMatcher:
    def match(self, embedding, class_name):
        return ("person_001", 0.95) if class_name == "person" else (None, 0.0)


def det(bbox, cls="person"):
    return {"bbox": bbox, "class": cls, "confidence": 0.9}


FRAME = np.zeros((100, 200, 3), dtype=np.uint8)


def test_clamp_bbox():
    assert clamp_bbox((-5, -2, 50, 60), FRAME.shape) == (0, 0, 50, 60)
    assert clamp_bbox((150, 80, 250, 130), FRAME.shape) == (150, 80, 200, 100)
    assert clamp_bbox((300, 10, 350, 20), FRAME.shape) is None  # całkiem poza obrazem


def test_negative_coordinates_do_not_wrap_around():
    # bez przycięcia frame[-2:60] wyciąłby 2 wiersze z dołu obrazu zamiast górnych 60
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    frame[:60] = 255
    crop = crop_bbox(frame, (0, -2, 10, 60))

    assert crop.shape == (60, 10, 3)
    assert crop.min() == 255


def test_pipeline_clamps_and_skips_boxes_outside_frame():
    extractor = FakeExtractor()
    pipeline = FramePipeline(FakeDetector([det((-5, -2, 50, 60)), det((300, 0, 350, 10))]), extractor)

    detections = pipeline.process(FRAME)

    assert [d["bbox"] for d in detections] == [(0, 0, 50, 60)]
    assert extractor.crop_shapes == [(60, 50, 3)]
    assert "embedding" in detections[0]


def test_pipeline_matches_and_tracks():
    tracker = PersistentReIDTracker()
    pipeline = FramePipeline(
        FakeDetector([det((0, 0, 50, 60)), det((100, 0, 150, 60), cls="car")]),
        FakeExtractor(), tracker=tracker, matcher=FakeMatcher(),
    )

    detections = pipeline.process(FRAME)

    assert [d["match"] for d in detections] == ["person_001", "UNKNOWN"]
    assert all("instance_id" in d for d in detections)


def test_same_object_keeps_id_between_frames():
    pipeline = FramePipeline(FakeDetector([det((0, 0, 50, 60))]), FakeExtractor(),
                             tracker=PersistentReIDTracker())

    first = pipeline.process(FRAME)[0]["instance_id"]
    second = pipeline.process(FRAME)[0]["instance_id"]

    assert first == second


def test_all_modes_share_one_reid_folder(config_file, monkeypatch):
    # bez argumentu EmbeddingStore używa <database_path>/reid z configu
    loaded = config.load_config(config_file)
    monkeypatch.setattr(config, "load_config", lambda *args: loaded)

    store = EmbeddingStore()

    assert store.reid_root == config.reid_store_path(loaded)
    assert store.reid_root.name == "reid"
