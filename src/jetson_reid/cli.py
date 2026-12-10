#!/usr/bin/env python3
"""
Główny punkt wejścia systemu.
Użycie:
    python -m jetson_reid [--mode MODE] [--image PATH] [--video PATH] [--reset]
Tryby:
    gui        - uruchom interfejs graficzny (domyślnie)
    analyze    - analiza pojedynczego obrazu z ID instancji
    camera     - test na żywo z kamery lub z pliku wideo (jeśli podano --video)
    add-all    - dodaje wszystkie obiekty z obrazu jako wzorce
    collect    - GUI do automatycznego zbierania embeddingów z kamery
"""

import argparse
import logging
from pathlib import Path
from typing import Optional, Union
from datetime import datetime

import cv2

from jetson_reid.reid.analyzer import ImageAnalyzer
from jetson_reid.capture.camera import CameraManager
from jetson_reid.reid.database import PatternsDatabase
from jetson_reid.detection.detector import ObjectDetector
from jetson_reid.reid.extractor import FeatureExtractor
from jetson_reid.reid.matcher import ObjectMatcher
from jetson_reid.reid.reid_tracker import EmbeddingStore,PersistentReIDTracker
from jetson_reid.ui.visualizer import Visualizer

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

logger = logging.getLogger(__name__)


def analyze_image_mode(image_path: str) -> None:
    """Tryb analizy pojedynczego obrazu (ID instancji)."""
    detector = ObjectDetector()
    extractor = FeatureExtractor()
    analyzer = ImageAnalyzer(detector, extractor)
    visualizer = Visualizer()

    logger.info(f"Analiza obrazu: {image_path}")
    img, detections = analyzer.analyze(image_path)
    annotated = visualizer.draw_instance_ids(img, detections)

    out_path = f"analiza_{Path(image_path).stem}.jpg"
    cv2.imwrite(out_path, annotated)
    logger.info(f"Zapisano wynik: {out_path}")

    # Podsumowanie
    from collections import defaultdict
    summary = defaultdict(list)
    for d in detections:
        summary[d['class']].append(d['instance_id'])
    for cls, ids in sorted(summary.items()):
        unique_ids = sorted(set(ids))
        logger.info(f"{cls}: {len(ids)} obiektów (ID: {', '.join(map(str, unique_ids))})")

    cv2.imshow("Analiza obrazu", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def camera_test_mode(source: Optional[Union[str, int]] = None, reset_tracker: bool = False) -> None:
    """
    Test rozpoznawania na żywo z kamery lub z pliku wideo.
    Dodatkowo zapisuje osadzenia ReID do patterns_database oraz nagrywa
    wideo z adnotacjami do recordings/.
    """
    detector = ObjectDetector()
    extractor = FeatureExtractor()
    database = PatternsDatabase()
    matcher = ObjectMatcher(database)

    # EmbeddingStore współdzieli root z PatternsDatabase (patterns_database)
    store = EmbeddingStore(database_path=database.db_path / "reid")

    reid_tracker = PersistentReIDTracker(store=store)
    if reset_tracker:
        reid_tracker.reset()
        store.clear()  # kasuje tylko identity_*, wzorce "known" zostają nietknięte

    visualizer = Visualizer()

    # Wybór źródła (plik wideo lub kamera)
    if source is not None:
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            logger.error(f"Nie można otworzyć źródła wideo: {source}")
            return
        read_func = cap.read
        close_func = cap.release
        source_fps = cap.get(cv2.CAP_PROP_FPS)
        logger.info(f"Otworzono plik wideo: {source}")
    else:
        cam = CameraManager()
        if not cam.open():
            logger.error("Nie można otworzyć kamery")
            return
        read_func = cam.read_frame
        close_func = cam.close
        source_fps = cam.cap.get(cv2.CAP_PROP_FPS) if cam.cap is not None else 0
        logger.info("Kamera uruchomiona.")

    fps = source_fps if source_fps and source_fps > 1 else 20.0

    recordings_dir = database.db_path.parent / "recordings"
    recordings_dir.mkdir(parents=True, exist_ok=True)
    output_path = recordings_dir / f"recording_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"

    writer = None  # tworzony przy pierwszej klatce, gdy znamy rozdzielczość

    logger.info("Naciśnij 'Q' lub 'Esc', aby zakończyć.")
    try:
        while True:
            ret, frame = read_func()
            if not ret:
                logger.info("Koniec strumienia wideo / brak klatki.")
                break

            # 1. Wykrywanie obiektów
            detections = detector.detect(frame)

            # 2. Ekstrakcja cech i dopasowanie do wzorców
            trackable = []
            for det in detections:
                x1, y1, x2, y2 = det['bbox']
                crop = frame[y1:y2, x1:x2]
                emb = extractor.extract(crop, det['class'])
                if emb is not None:
                    det['embedding'] = emb
                    trackable.append(det)
                    match, sim = matcher.match(emb, det['class'])
                    det['match'] = match or 'UNKNOWN'
                    det['similarity'] = sim
                else:
                    det['match'] = 'UNKNOWN'
                    det['similarity'] = 0.0

            # 3. Aktualizacja trackera ReID — zapisuje osadzenia na dysk zgodnie z persist_every_frames
            reid_tracker.update(trackable)

            # 4. Wizualizacja wyników (obraz z boxami — to właśnie ten nagrywamy)
            annotated = visualizer.draw_detections(frame, detections)

            # 5. Inicjalizacja writer'a przy pierwszej klatce + zapis nagrania
            if writer is None:
                height, width = annotated.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
                if not writer.isOpened():
                    logger.error(f"Nie można utworzyć pliku nagrania: {output_path}")
                    writer = None
                else:
                    logger.info(f"Nagrywanie do: {output_path}")

            if writer is not None:
                writer.write(annotated)

            cv2.imshow("Test z kamery / wideo", annotated)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:  # 'Q' lub 'Esc'
                break
    finally:
        # Zapis końcowego stanu ReID — nawet klatek, które nie trafiły w interwał persist_every_frames
        reid_tracker.flush()
        if writer is not None:
            writer.release()
        close_func()
        cv2.destroyAllWindows()


def add_all_patterns_mode(image_path: str) -> None:
    """Dodaj wszystkie wykryte obiekty z obrazu jako wzorce."""
    detector = ObjectDetector()
    extractor = FeatureExtractor()
    database = PatternsDatabase()

    img = cv2.imread(image_path)

    if img is None:
        logger.error(f"Nie można wczytać: {image_path}")
        return

    detections = detector.detect(img)
    added = 0
    for i, det in enumerate(detections):
        x1, y1, x2, y2 = det['bbox']
        crop = img[y1:y2, x1:x2]
        emb = extractor.extract(crop, det['class'])

        if emb is not None:
            name = f"{det['class']}_{i+1:03d}"
            database.add_pattern(name, det['class'], emb, det['confidence'])
            added += 1

    logger.info(f"Dodano {added} wzorców z obrazu {image_path}")


def main():
    parser = argparse.ArgumentParser(description="System rozpoznawania obiektów")
    parser.add_argument(
        '--mode',
        choices=['gui', 'analyze', 'camera', 'add-all', 'collect'],
        default='gui',
        help='Tryb działania'
    )
    parser.add_argument(
        '--image',
        type=str,
        help='Ścieżka do obrazu (dla analyze/add-all)'
    )
    parser.add_argument(
        '--video',
        type=str,
        help='Ścieżka do pliku wideo (dla trybu camera) – jeśli pominięto, używana jest kamera'
    )
    parser.add_argument(
        '--reset',
        action='store_true',
        help='Wyczyść dotychczas zebrane tożsamości i zacznij numerację ID od nowa (od #1)'
    )
    args = parser.parse_args()

    # Jeśli podano plik wideo, a tryb to domyślny 'gui', automatycznie przełącz na odtwarzanie wideo
    if args.video and args.mode == 'gui':
        args.mode = 'camera'

    if args.mode == 'gui':

        from jetson_reid.ui.gui import MainApplication
        
        app = MainApplication()
        app.run()

    elif args.mode == 'analyze':

        if not args.image:
            logger.error("Podaj --image dla trybu analyze")

            return

        analyze_image_mode(args.image)

    elif args.mode == 'camera':
        camera_test_mode(args.video, reset_tracker=args.reset)

    elif args.mode == 'add-all':
        if not args.image:
            logger.error("Podaj --image dla trybu add-all")
            return
        add_all_patterns_mode(args.image)

    elif args.mode == 'collect':
        from jetson_reid.ui.camera_gui import run as run_camera_gui
        run_camera_gui()


if __name__ == "__main__":
    main()
