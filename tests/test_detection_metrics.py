"""Testy metryk benchmarku detekcji (IoU, etykiety YOLO, precision/recall/mAP50)."""
import pytest

from research.detection_benchmark.metrics.class_mapping import is_person_gt, is_person_pred
from research.detection_benchmark.metrics.detection_metrics import (
    DetectionMetricsCalculator,
    iou,
    load_yolo_labels,
    yolo_to_xyxy,
)


def test_iou():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    # połowa szerokości: część wspólna 50, suma 150
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)


def test_yolo_to_xyxy():
    box = {"xc": 0.5, "yc": 0.5, "w": 0.2, "h": 0.4}
    assert yolo_to_xyxy(box, 100, 200) == pytest.approx((40, 60, 60, 140))


def test_load_yolo_labels(tmp_path):
    label = tmp_path / "img.txt"
    label.write_text("0 0.5 0.5 0.2 0.4\nzla linia\n")

    labels = load_yolo_labels(label)

    assert labels == [{"class": 0, "xc": 0.5, "yc": 0.5, "w": 0.2, "h": 0.4}]
    assert load_yolo_labels(tmp_path / "brak.txt") == []


def test_perfect_detection():
    calc = DetectionMetricsCalculator()
    calc.update([(0, 0, 10, 10)], [0.9], [0], [(0, 0, 10, 10)], [0])

    assert calc.compute() == {"precision": 1.0, "recall": 1.0, "f1_score": 1.0, "mAP50": 1.0}


def test_false_positive_and_missed_object():
    calc = DetectionMetricsCalculator()
    # jedna trafiona, jedna w złym miejscu; drugi obiekt GT pominięty
    calc.update(
        [(0, 0, 10, 10), (50, 50, 60, 60)], [0.9, 0.8], [0, 0],
        [(0, 0, 10, 10), (100, 100, 110, 110)], [0, 0],
    )

    result = calc.compute()
    assert (calc.tp, calc.fp, calc.fn) == (1, 1, 1)
    assert result["precision"] == 0.5
    assert result["recall"] == 0.5


def test_one_prediction_matches_only_one_object():
    calc = DetectionMetricsCalculator()
    calc.update(
        [(0, 0, 10, 10), (0, 0, 10, 10)], [0.9, 0.8], [0, 0],
        [(0, 0, 10, 10)], [0],
    )

    assert (calc.tp, calc.fp, calc.fn) == (1, 1, 0)


def test_person_class_mapping():
    visdrone = {0: "pedestrian", 1: "people", 3: "car"}
    coco = {0: "person", 2: "car"}

    assert is_person_gt(0, visdrone) and is_person_gt(1, visdrone)
    assert not is_person_gt(3, visdrone)
    assert is_person_pred(0, coco)
    assert not is_person_pred(2, coco)
