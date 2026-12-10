#!/usr/bin/env python3
"""Przykład: Test rozpoznawania."""
import sys

from jetson_reid.detection.detector import ObjectDetector
from jetson_reid.reid.extractor import FeatureExtractor
from jetson_reid.reid.database import PatternsDatabase
from jetson_reid.pipeline import crop_bbox
from jetson_reid.reid.matcher import ObjectMatcher
from jetson_reid.ui.visualizer import Visualizer
import cv2

def main():
    # Inicjalizacja
    detector = ObjectDetector()
    extractor = FeatureExtractor()
    database = PatternsDatabase()
    matcher = ObjectMatcher(database)
    visualizer = Visualizer()
    
    # Wczytaj obraz testowy
    image = cv2.imread(sys.argv[1] if len(sys.argv) > 1 else "examples/test_image.jpg")
    
    # Wykryj i rozpoznaj
    detections = detector.detect(image)
    
    for det in detections:
        crop = crop_bbox(image, det['bbox'])
        if crop is None:
            continue
        
        # Ekstrahuj i dopasuj
        embedding = extractor.extract(crop, det['class'])
        if embedding is not None:
            match, similarity = matcher.match(embedding, det['class'])
            det['match'] = match or 'UNKNOWN'
            det['similarity'] = similarity
    
    # Wizualizuj
    result = visualizer.draw_detections(image, detections)
    
    # Zapisz i pokaż
    cv2.imwrite("result.jpg", result)
    cv2.imshow("Wynik", result)
    cv2.waitKey(0)

if __name__ == "__main__":
    main()