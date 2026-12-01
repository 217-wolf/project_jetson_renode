"""Moduł obsługi kamery."""
import cv2
import numpy as np

import logging
import sys
import time
from typing import Optional, Tuple
from jetson_reid.config import load_config

logger = logging.getLogger(__name__) #do debugu

# Ile razy próbować odczytać pierwszą klatkę – kamery USB/laptopowe
# często potrzebują chwili na "rozgrzanie" po otwarciu.
WARMUP_ATTEMPTS = 20
WARMUP_DELAY_S = 0.05


def close_window(name: str) -> None:
    """Zamknij okno OpenCV; brak okna (nigdy nie zostało pokazane) nie jest błędem."""
    try:
        cv2.destroyWindow(name)
    except cv2.error:
        pass


def _auto_backend() -> int:
    """Domyślny sterownik kamery dla bieżącego systemu."""
    if sys.platform.startswith("linux"):
        return cv2.CAP_V4L2
    if sys.platform == "win32":
        return cv2.CAP_DSHOW
    return cv2.CAP_ANY

class CameraManager:
    """Zarządza połączeniem z kamerą."""
    
    def __init__(self, config_path=None):
        config = load_config(config_path)
        
        self.config = config['camera']
        self.cap = None
    
    def open(self) -> bool:
        """Otwórz połączenie z kamerą."""
        backend = str(self.config.get('backend', 'AUTO')).upper()

        if backend == 'GSTREAMER':
            # Dla Jetson - użyj GStreamer pipeline
            pipeline = (
                f"v4l2src device=/dev/video{self.config['device_id']} ! "
                "video/x-raw, width=640, height=480 ! "
                "nvvidconv ! video/x-raw, format=BGRx ! "
                "videoconvert ! video/x-raw, format=BGR ! appsink")
            self.cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
        elif backend == 'V4L2':
            self.cap = cv2.VideoCapture(self.config['device_id'], cv2.CAP_V4L2)
        elif backend == 'AUTO':
            self.cap = cv2.VideoCapture(self.config['device_id'], _auto_backend())
        else:  # ANY lub nieznana wartość – OpenCV wybiera sam
            self.cap = cv2.VideoCapture(self.config['device_id'])

        if not self.cap.isOpened():
            logger.error(f"Nie można otworzyć kamery {self.config['device_id']} (backend: {backend})")
            self.close()
            return False

        # Ustaw rozdzielczość
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config['width'])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config['height'])

        # Kamera bywa "otwarta", ale nie oddaje jeszcze klatek – poczekaj chwilę
        for _ in range(WARMUP_ATTEMPTS):
            returned_, _frame = self.cap.read()
            if returned_:
                break
            time.sleep(WARMUP_DELAY_S)
        else:
            logger.error(f"Kamera {self.config['device_id']} otwarta, ale nie zwraca klatek")
            self.close()
            return False

        logger.info(f"Kamera otwarta: {self.config['width']}x{self.config['height']} (backend: {backend})")
        return True
    
    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Odczytaj klatkę z kamery."""

        if self.cap is None or not self.cap.isOpened():
            return False, None
        
        returned_, frame = self.cap.read()
        return returned_, frame #returned_ jest to boolean
    
    def capture_photo(self, window_name: str = "Kamera", prompt: str = "SPACJA - zdjęcie, ESC - anuluj") -> Optional[np.ndarray]:
        """ Przechwyć pojedyncze zdjęcie.
        
        Args:
            window_name: Nazwa okna
            prompt: Tekst instrukcji
            
        Returns:
            Zdjęcie lub None
        """
        if not self.open():
            return None
        
        captured = None
        while True:
            returned_, frame = self.read_frame()
            if not returned_:
                break
            
            # Wyświetl instrukcję
            display = frame.copy()
            cv2.putText(display, prompt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2) #Guys, simplex came back
            cv2.imshow(window_name, display)
            
            key = cv2.waitKey(30) & 0xFF
            if key == 32:  # SPACJA
                captured = frame.copy()
                break
            elif key == 27:  # ESC
                break
        
        self.close()
        close_window(window_name)
        return captured
    
    def close(self):
        """Zamknij połączenie z kamerą."""

        if self.cap is not None:
            self.cap.release()
            self.cap = None

            logger.info("Kamera zamknięta") # do debugu