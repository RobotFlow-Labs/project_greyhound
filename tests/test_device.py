from anima_greyhound.device import get_backend


def test_backend_is_supported():
    assert get_backend("cpu") == "cpu"
