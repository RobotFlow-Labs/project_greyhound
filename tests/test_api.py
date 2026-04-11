import numpy as np
import pytest

try:
    import cv2  # noqa: F401
except ImportError:  # pragma: no cover
    pytest.skip("cv2 not installed", allow_module_level=True)

from anima_greyhound import api


def test_decode_image_roundtrip():
    raw = np.zeros((32, 48, 3), dtype=np.uint8)
    raw[10:20, 20:30, :] = 255
    import cv2

    ok, buf = cv2.imencode(".png", raw)
    assert ok
    decoded = api._decode_image(buf.tobytes())
    assert decoded.shape == raw.shape


def test_decode_image_rejects_garbage():
    try:
        api._decode_image(b"not-an-image")
    except ValueError:
        return
    raise AssertionError("_decode_image must reject invalid payloads")


def test_cached_config_is_a_singleton():
    first = api._cached_config("configs/default.toml")
    second = api._cached_config("configs/default.toml")
    assert first is second
