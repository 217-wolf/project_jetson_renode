"""Testy OSNet: budowa modelu, ładowanie wag i przygotowanie obrazu.

Wymagają PyTorcha – bez niego są pomijane.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from jetson_reid.reid.extractor import IMAGENET_MEAN, IMAGENET_STD, osnet_preprocess  # noqa: E402
from jetson_reid.reid.osnet import build_osnet, create_osnet, load_reid_weights  # noqa: E402


def test_osnet_returns_512_dim_features():
    model = create_osnet("osnet_x0_25").eval()

    with torch.no_grad():
        features = model(torch.zeros(2, 3, 256, 128))

    assert features.shape == (2, 512)


def test_unknown_variant_is_rejected():
    with pytest.raises(ValueError):
        create_osnet("osnet_x9_9")


def test_weights_roundtrip_skips_classifier(tmp_path):
    # checkpoint w formacie Torchreid: {"state_dict": ...}, z prefiksem "module."
    # i klasyfikatorem na inną liczbę osób niż nasz model
    trained = create_osnet("osnet_x0_25", num_classes=4101).eval()
    path = tmp_path / "osnet.pth"
    state = {f"module.{k}": v for k, v in trained.state_dict().items()}
    torch.save({"state_dict": state, "epoch": 150}, path)

    model = build_osnet("osnet_x0_25", path)

    x = torch.rand(1, 3, 256, 128)
    with torch.no_grad():
        assert torch.allclose(model(x), trained(x))
    _, discarded = load_reid_weights(create_osnet("osnet_x0_25"), path)
    assert set(discarded) == {"classifier.weight", "classifier.bias"}


def test_wrong_variant_weights_raise(tmp_path):
    path = tmp_path / "other.pth"
    torch.save({"something.else": torch.zeros(3)}, path)

    with pytest.raises(ValueError):
        load_reid_weights(create_osnet("osnet_x0_25"), path)


def test_preprocess_resizes_converts_and_normalizes():
    crop = np.zeros((300, 90, 3), dtype=np.uint8)
    crop[..., 2] = 255  # czerwony w BGR

    out = osnet_preprocess(crop)

    assert out.shape == (3, 256, 128) and out.dtype == np.float32
    # kanał 0 to R po konwersji BGR->RGB, znormalizowany średnią/odchyleniem ImageNet
    assert out[0].mean() == pytest.approx((1.0 - IMAGENET_MEAN[0]) / IMAGENET_STD[0], rel=1e-4)
    assert out[2].mean() == pytest.approx((0.0 - IMAGENET_MEAN[2]) / IMAGENET_STD[2], rel=1e-4)
