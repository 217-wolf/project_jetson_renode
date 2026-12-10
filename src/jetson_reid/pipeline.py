"""Wspólne przetwarzanie jednej klatki: detekcja -> wycinki -> embeddingi -> dopasowanie -> ReID.

Używane przez wszystkie tryby pracy na żywo (CLI ``--mode camera``, GUI, zbieranie
embeddingów), żeby każdy z nich działał tak samo.
"""
from typing import Dict, List, Optional, Tuple

import numpy as np

BBox = Tuple[int, int, int, int]


def clamp_bbox(bbox: BBox, frame_shape) -> Optional[BBox]:
    """Przytnij ramkę do granic obrazu; zwróć None, jeśli nic z niej nie zostaje.

    YOLO potrafi zwrócić współrzędne lekko poza obrazem (np. y1 = -2). Bez
    przycięcia ``frame[-2:...]`` wycina fragment z drugiego końca obrazu.
    """
    height, width = frame_shape[:2]
    x1, y1, x2, y2 = (int(v) for v in bbox)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(width, x2), min(height, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def crop_bbox(frame: np.ndarray, bbox: BBox) -> Optional[np.ndarray]:
    """Wytnij fragment obrazu z przyciętej ramki; None, gdy ramka jest poza obrazem."""
    clamped = clamp_bbox(bbox, frame.shape)
    if clamped is None:
        return None
    x1, y1, x2, y2 = clamped
    return frame[y1:y2, x1:x2]


def overlap_fraction(bbox: BBox, others: List[BBox]) -> float:
    """Jaka część ramki ``bbox`` jest przykryta przez najbardziej nachodzącą inną ramkę (0..1)."""
    x1, y1, x2, y2 = bbox
    area = max(0, x2 - x1) * max(0, y2 - y1)
    if area == 0:
        return 0.0
    best = 0.0
    for ox1, oy1, ox2, oy2 in others:
        inter = max(0, min(x2, ox2) - max(x1, ox1)) * max(0, min(y2, oy2) - max(y1, oy1))
        best = max(best, inter / area)
    return best


class FramePipeline:
    """Przetwarza klatkę i zwraca listę detekcji z embeddingiem, dopasowaniem i ID.

    Args:
        detector: obiekt z metodą ``detect(frame) -> list[dict]``
        extractor: obiekt z metodą ``extract(crop, class_name) -> ndarray | None``
        tracker: opcjonalny tracker ReID z metodą ``update(detections)``
        matcher: opcjonalny matcher znanych wzorców z metodą ``match(embedding, class_name)``
        max_overlap: jeśli podane, osoby, których ramka jest przykryta przez inną
            w większym stopniu (0..1), nie są rozpoznawane – wycinek zawiera wtedy
            fragment innej osoby i psułby jej embedding. None = bez tej reguły.
    """

    def __init__(self, detector, extractor, tracker=None, matcher=None,
                 max_overlap: Optional[float] = None):
        self.detector = detector
        self.extractor = extractor
        self.tracker = tracker
        self.matcher = matcher
        self.max_overlap = max_overlap

    @classmethod
    def from_config(cls, detector, extractor, tracker=None, matcher=None, config: Optional[dict] = None):
        """Pipeline z regułą nakładania ramek z sekcji ``reid`` configu."""
        if config is None:
            from jetson_reid.config import load_config
            config = load_config()
        settings = config.get("reid", {})
        max_overlap = settings.get("max_overlap", 0.0) if settings.get("skip_overlapping") else None
        return cls(detector, extractor, tracker=tracker, matcher=matcher, max_overlap=max_overlap)

    def process(self, frame: np.ndarray) -> List[Dict]:
        detections = []
        trackable = []

        candidates = []
        for detection in self.detector.detect(frame):
            bbox = clamp_bbox(detection["bbox"], frame.shape)
            if bbox is not None:
                detection["bbox"] = bbox
                candidates.append(detection)

        for index, detection in enumerate(candidates):
            bbox = detection["bbox"]
            if self.max_overlap is not None:
                others = [d["bbox"] for i, d in enumerate(candidates) if i != index]
                detection["overlapping"] = overlap_fraction(bbox, others) > self.max_overlap

            if detection.get("overlapping"):
                # Bez embeddingu i dopasowania – tracker może tylko podtrzymać
                # dotychczasowe ID na podstawie położenia ramki
                if self.matcher is not None:
                    detection["match"], detection["similarity"] = "UNKNOWN", 0.0
                trackable.append(detection)
                detections.append(detection)
                continue

            x1, y1, x2, y2 = bbox
            embedding = self.extractor.extract(frame[y1:y2, x1:x2], detection["class"])
            if embedding is not None:
                detection["embedding"] = embedding
                trackable.append(detection)

            if self.matcher is not None:
                match, similarity = (None, 0.0)
                if embedding is not None:
                    match, similarity = self.matcher.match(embedding, detection["class"])
                detection["match"] = match or "UNKNOWN"
                detection["similarity"] = similarity

            detections.append(detection)

        if self.tracker is not None:
            self.tracker.update(trackable)

        return detections
