"""Moduł detekcji obiektów YOLO."""
import torch
from ultralytics import YOLO
import numpy as np

import logging
from typing import List, Dict, Optional
from jetson_reid.config import load_config, resolve_path

logger = logging.getLogger(__name__) #informacja o module - do debugu

class ObjectDetector:
    """Detektor obiektów wykorzystujący model YOLOv8."""
    
    def __init__(self, config_path=None):
        self.config = load_config(config_path)
        
        self.conf_threshold = self.config['models']['yolo']['confidence_threshold'] #próg przyjęcia obiektu jako rozpoznanego
        self.img_size = self.config['models']['yolo']['image_size']
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # Wybierz model (TensorRT jeśli dostępny)
        engine_path = resolve_path(self.config['models']['yolo']['engine_path'])
        model_path = str(resolve_path(self.config['models']['yolo']['path']))
        
        if engine_path.exists() and self.device == 'cuda':
            self.model = YOLO(str(engine_path))
            logger.info(f"Załadowano model TensorRT: {engine_path}") # informacja o modelu TensorRT
        else:
            self.model = YOLO(model_path)
            logger.info(f"Załadowano model: {model_path}") # informacja modelu ze ścieżki
        
        if self.device == 'cuda':
            self.model.to('cuda')
        
        self.class_names = self.model.names
        self.name_to_id = {v: k for k, v in self.class_names.items()}

        # Domyślny filtr klas z configu (np. tylko "person"); null = wszystkie klasy
        self.default_classes = self.config['models']['yolo'].get('classes')
        unknown = [c for c in (self.default_classes or []) if c not in self.name_to_id]
        if unknown:
            logger.warning("Klasy z configu nieznane modelowi YOLO (pominięte): %s", unknown)
        logger.info("Wykrywane klasy: %s", self.default_classes or "wszystkie")
    
    def detect(self, image: np.ndarray, classes: Optional[List[str]] = None) -> List[Dict]:
        """
        Wykrycie obiektów na obrazie.
        
        Args:
            image: Obraz w formacie BGR (numpy array)
            classes: Lista nazw klas do detekcji (None = klasy z configu, models.yolo.classes)
            
        Returns:
            Lista słowników z detekcjami: {bbox, class, confidence}
        """
        if classes is None:
            classes = self.default_classes
        class_ids = None
        if classes:
            class_ids = [self.name_to_id[klasa] for klasa in classes if klasa in self.name_to_id] or None
        
        results = self.model(image, classes = class_ids, conf = self.conf_threshold, 
                           imgsz = self.img_size, verbose = False)
        
        detections = []
        for result in results:
            if result.boxes is not None:
                for box in result.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    conf = float(box.conf[0].item())
                    cls_id = int(box.cls[0].item())
                    cls_name = self.class_names[cls_id]
                    
                    detections.append({
                        'bbox': (x1, y1, x2, y2),
                        'class': cls_name,
                        'confidence': conf,
                        'class_id': cls_id})
        
        logger.debug(f"Wykryto {len(detections)} obiektów") #informacja logu o liczbie wykrytych elementów
        return detections
