#!/usr/bin/env python3
"""Zbieraj embeddingi z kamery i zapisuj uporządkowany stan ReID."""

import logging
import threading
import time

import cv2

from jetson_reid.capture.camera import CameraManager
from jetson_reid.detection.detector import ObjectDetector
from jetson_reid.reid.extractor import FeatureExtractor
from jetson_reid.reid.reid_tracker import EmbeddingStore, PersistentReIDTracker
from jetson_reid.ui.visualizer import Visualizer
from jetson_reid.config import load_config, reid_store_path
from jetson_reid.pipeline import FramePipeline

logger = logging.getLogger("collect_embeddings")


class EmbeddingCollector:
    """Cykl kamery z ReID i kontrolowanym zapisem do ``patterns_database``."""

    def __init__(self, config_path=None):
        config = load_config(config_path)

        self.cam = CameraManager(config_path)
        self.detector = ObjectDetector(config_path)
        self.extractor = FeatureExtractor(config_path)
        self.visualizer = Visualizer()
        self.embedding_store = EmbeddingStore(reid_store_path(config))
        self.tracker = PersistentReIDTracker.from_config(store=self.embedding_store, config=config)
        self.pipeline = FramePipeline.from_config(self.detector, self.extractor, tracker=self.tracker, config=config)
        self._stop_event = threading.Event()
        self._thread = None

    def run(self) -> None:
        if not self.cam.open():
            logger.error("Nie można otworzyć kamery")
            return

        logger.info("Rozpoczynam zbieranie embeddingów. Q lub Esc kończy pracę.")
        try:
            while not self._stop_event.is_set():
                ok, frame = self.cam.read_frame()
                if not ok:
                    time.sleep(0.01)
                    continue

                detections = self.pipeline.process(frame)
                # bez ID zostają tylko osoby pominięte przez nakładanie – rysowane na szaro
                shown = [d for d in detections if "instance_id" in d or d.get("overlapping")]
                annotated = self.visualizer.draw_instance_ids(frame, shown)
                cv2.imshow("Collect Embeddings", annotated)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:
                    break
        finally:
            self.tracker.flush()
            self.cam.close()
            cv2.destroyAllWindows()
            self._log_summary()

    def _log_summary(self) -> None:
        summary = self.embedding_store.get_summary()
        if not summary:
            logger.info("Brak zapisanych tożsamości ReID")
            return
        for class_name, counts in sorted(summary.items()):
            logger.info(
                "%s: %s tożsamości, %s widoków galerii",
                class_name,
                counts["identities"],
                counts["gallery_samples"],
            )

    def start(self, threaded: bool = True) -> None:
        self._stop_event.clear()
        if not threaded:
            self.run()
            return
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self.run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5)


if __name__ == "__main__":
    EmbeddingCollector().run()
