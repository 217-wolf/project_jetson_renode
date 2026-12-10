"""Testy trackera ReID: progi z configu i ponowne rozpoznanie po zniknięciu."""
import logging

import numpy as np

from jetson_reid.reid.reid_tracker import PersistentReIDTracker


def person(embedding, bbox=(0, 0, 50, 100)):
    return {"class": "person", "bbox": bbox, "confidence": 0.9,
            "embedding": np.asarray(embedding, dtype=np.float32)}


def test_thresholds_come_from_config():
    config = {"reid": {"similarity_threshold": 0.7, "max_missing": 10}}

    tracker = PersistentReIDTracker.from_config(config=config)

    assert tracker.similarity_threshold == 0.7
    assert tracker.max_missing == 10
    assert tracker.max_gallery_size == 5  # brak w configu -> wartość domyślna


def test_person_recognised_after_leaving_frame():
    tracker = PersistentReIDTracker()
    first = tracker.update([person([1, 0, 0])])[0]["instance_id"]

    for _ in range(60):  # osoba poza kadrem przez 60 klatek
        tracker.update([])
    again = tracker.update([person([0.95, 0.1, 0], bbox=(300, 0, 350, 100))])[0]["instance_id"]

    assert again == first


def test_different_person_gets_new_id_and_logs_similarity(caplog):
    tracker = PersistentReIDTracker()
    tracker.update([person([1, 0, 0])])
    for _ in range(60):
        tracker.update([])

    with caplog.at_level(logging.INFO):
        new = tracker.update([person([0, 1, 0], bbox=(300, 0, 350, 100))])[0]["instance_id"]

    assert new == 2
    assert "najbliższa znana #1, podobieństwo 0.000" in caplog.text
