"""Testy otwierania kamery bez prawdziwej kamery (podstawiony cv2.VideoCapture)."""
import numpy as np
import pytest
import yaml

from jetson_reid.capture import camera as camera_module
from jetson_reid.capture.camera import CameraManager, close_window


class FakeCapture:
    """Udaje kamerę, która oddaje klatkę dopiero po ``failures`` nieudanych odczytach."""

    def __init__(self, failures, opened=True):
        self.failures = failures
        self.opened = opened
        self.released = False

    def isOpened(self):
        return self.opened and not self.released

    def set(self, *args):
        return True

    def read(self):
        if self.failures > 0:
            self.failures -= 1
            return False, None
        return True, np.zeros((4, 4, 3), dtype=np.uint8)

    def release(self):
        self.released = True


@pytest.fixture
def camera_config(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({
        "camera": {"device_id": 0, "width": 640, "height": 480, "backend": "AUTO"},
    }))
    return path


def use_fake(monkeypatch, fake):
    monkeypatch.setattr(camera_module, "WARMUP_DELAY_S", 0)
    monkeypatch.setattr(camera_module.cv2, "VideoCapture", lambda *args: fake)


def test_open_waits_for_camera_warmup(monkeypatch, camera_config):
    fake = FakeCapture(failures=3)
    use_fake(monkeypatch, fake)

    cam = CameraManager(camera_config)

    assert cam.open()
    assert cam.read_frame()[0]


def test_open_fails_when_camera_returns_no_frames(monkeypatch, camera_config):
    fake = FakeCapture(failures=10_000)
    use_fake(monkeypatch, fake)

    cam = CameraManager(camera_config)

    assert not cam.open()
    assert fake.released


def test_open_fails_when_device_missing(monkeypatch, camera_config):
    use_fake(monkeypatch, FakeCapture(failures=0, opened=False))

    assert not CameraManager(camera_config).open()


def test_close_window_that_was_never_shown():
    # wcześniej cv2.destroyWindow rzucał tu błąd i GUI nie wracało
    close_window("okno ktorego nie ma")
