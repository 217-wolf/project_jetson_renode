"""Moduł ekstrakcji cech wizualnych."""
import cv2, torch
import numpy as np
from torchvision import transforms
import torchvision.models as tvmodels

from typing import Optional
import logging
from jetson_reid.config import load_config, resolve_path

logger = logging.getLogger(__name__) #nazwa modułu - do debugu

# Normalizacja ImageNet – oczekują jej zarówno EfficientNet, jak i OSNet z Torchreid
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
OSNET_INPUT_SIZE = (128, 256)  # (szerokość, wysokość) – rozmiar treningowy modeli z model zoo


def osnet_preprocess(crop_bgr: np.ndarray) -> np.ndarray:
    """Wycinek BGR -> tablica CHW float32 gotowa dla OSNet."""
    img = cv2.resize(crop_bgr, OSNET_INPUT_SIZE)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    img = (img - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(img.transpose(2, 0, 1))


class FeatureExtractor:
    """Ekstraktor cech wizualnych.

    Osoby: OSNet z wagami ReID (jeśli plik wag jest w artifacts/models),
    pozostałe klasy oraz osoby bez wag OSNet: EfficientNet-B0 z ImageNet.
    """
    
    def __init__(self, config_path=None):
        self.config = load_config(config_path)
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.use_half = self.config['system']['use_half_precision'] and self.device.type == 'cuda'
        
        # EfficientNet - główny ekstraktor
        self._init_efficientnet()
        
        # OSNet dla osób - opcjonalnie
        self.osnet = None
        if self.config['models']['feature_extractor']['use_osnet_for_persons']:
            self._init_osnet()
        self.person_backend = "osnet" if self.osnet is not None else "efficientnet"
        logger.info("Ekstraktor dla osób: %s", self.person_backend)
    
    def _init_efficientnet(self):
        """Inicjalizacja EfficientNet."""
        weights = tvmodels.EfficientNet_B0_Weights.IMAGENET1K_V1
        base = tvmodels.efficientnet_b0(weights=weights)
        self.effnet = torch.nn.Sequential(*list(base.children())[:-1])
        self.effnet.to(self.device).eval()
        
        if self.use_half:
            self.effnet.half()
            logger.info("EfficientNet w trybie half precision")
        
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])])
            # Sztywna normalizacja dla EfficientNet - wartości działają na większość modeli sieci
        logger.info("Zainicjalizowano efficientnet_b0") #Log o inicjalizacji modelu sieci EN
    
    def _init_osnet(self):
        """Wczytaj OSNet z wagami ReID; bez pliku wag zostaje EfficientNet."""
        from jetson_reid.reid.osnet import build_osnet

        settings = self.config['models']['feature_extractor']
        name = settings.get('osnet_model', 'osnet_x0_25')
        weights = settings.get('osnet_weights')
        weights_path = resolve_path(weights) if weights else None

        if weights_path is None or not weights_path.exists():
            logger.warning(
                "Brak wag OSNet (%s) – osoby będą kodowane przez EfficientNet, "
                "który nie jest wytrenowany do ReID. Instrukcja: artifacts/README.md",
                weights_path,
            )
            return
        try:
            self.osnet = build_osnet(name, weights_path, self.device)
        except Exception as error:  # zły plik / wariant nie powinien wyłączać całego programu
            logger.error("Nie udało się wczytać OSNet z %s: %s", weights_path, error)
            self.osnet = None
    
    @torch.no_grad()
    def extract(self, image_crop: np.ndarray, class_name: str = "object") -> Optional[np.ndarray]:
        """ Zwraca wektor cech (w formie numpy array) lub None"""
        if image_crop.size == 0:
            return None
        #wykorzystanie OSNet
        if class_name == 'person' and self.osnet is not None:
            return self._extract_osnet(image_crop)
        #ogólne wykorzystanie EfficientNet
        return self._extract_efficientnet(image_crop)
    
    def _extract_osnet(self, crop: np.ndarray) -> np.ndarray:
        tensor = torch.from_numpy(osnet_preprocess(crop)).unsqueeze(0).to(self.device)
        features = self.osnet(tensor)
        return features.flatten().cpu().numpy()
    
    def _extract_efficientnet(self, crop: np.ndarray) -> np.ndarray:
        img_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        tensor = self.transform(img_rgb).unsqueeze(0).to(self.device)
        
        if self.use_half:
            tensor = tensor.half()
        
        features = self.effnet(tensor)
        return features.flatten().cpu().numpy()
