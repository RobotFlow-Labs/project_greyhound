from anima_greyhound.config import load_config


def test_default_config_requires_yolo26():
    cfg = load_config("configs/default.toml")
    assert cfg.yolo26.model.startswith("yolo26")
    assert cfg.yolo26.finetuned.startswith("yolo26")
