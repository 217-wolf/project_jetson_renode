#!/usr/bin/env python3
"""Przykład: Dodawanie wzorców do bazy."""
import sys

from jetson_reid.detection.detector import ObjectDetector
from jetson_reid.reid.extractor import FeatureExtractor
from jetson_reid.reid.database import PatternsDatabase
from jetson_reid.pipeline import crop_bbox
import cv2

def main():
    # Inicjalizacja komponentów
    detector = ObjectDetector()
    extractor = FeatureExtractor()
    database = PatternsDatabase()
    
    # Wczytaj obraz
    image_path = sys.argv[1] if len(sys.argv) > 1 else "examples/test_image.jpg"
    image = cv2.imread(image_path)
    
    # Wykryj obiekty
    detections = detector.detect(image)
    
    # Dodaj każdy obiekt jako wzorzec
    for i, det in enumerate(detections):
        crop = crop_bbox(image, det['bbox'])
        if crop is None:
            continue
        
        # Ekstrahuj cechy
        embedding = extractor.extract(crop, det['class'])
        if embedding is not None:
            # Nadaj nazwę
            name = f"{det['class']}_{i+1:03d}"
            
            # Dodaj do bazy
            database.add_pattern(name, det['class'], embedding, det['confidence'])
            print(f"Dodano wzorzec: {name}")
    
    # Pokaż statystyki
    stats = database.get_statistics()
    print(f"\nStatystyki bazy:")
    print(f"Wzorców: {stats['total_patterns']}")
    print(f"Klas: {stats['total_classes']}")

if __name__ == "__main__":
    main()