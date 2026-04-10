"""CLI for synthetic and image-backed GREYHOUND inference."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from .config import load_config
from .model import YOLO26ZoomDetector


def _make_synthetic_image(size: int = 640) -> np.ndarray:
    image = np.zeros((size, size, 3), dtype=np.uint8)
    cv2.rectangle(image, (80, 120), (120, 160), (255, 255, 255), -1)
    cv2.rectangle(image, (420, 320), (460, 360), (255, 255, 255), -1)
    return image


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="GREYHOUND ZoomDet scaffold CLI")
    parser.add_argument("--config", default="configs/default.toml")
    parser.add_argument("--image", default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    cfg = load_config(args.config)
    detector = YOLO26ZoomDetector(cfg)

    if args.image:
        image = cv2.imread(str(Path(args.image)))
        if image is None:
            raise FileNotFoundError(args.image)
    else:
        image = _make_synthetic_image(cfg.yolo26.imgsz)

    zoomed = detector.zoom_only(image)
    print(
        f"backend={zoomed.backend} input={image.shape[:2]} "
        f"zoomed={zoomed.zoomed_image.shape[:2]} grid={zoomed.grid_shape}"
    )

    if not args.dry_run and args.image:
        results = detector.predict(image)
        print(f"predictions={len(results)}")

    return 0
