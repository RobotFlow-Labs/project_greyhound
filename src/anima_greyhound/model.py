"""YOLO26-oriented wrapper around the ZoomDet transform."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from .config import GreyhoundConfig
from .device import get_backend
from .zoom import ZoomTransform


def ensure_yolo26_name(name: str) -> None:
    if not name.startswith("yolo26"):
        raise ValueError(f"Expected a YOLO26 model, got {name}")


@dataclass(slots=True)
class ZoomOutput:
    zoomed_image: np.ndarray
    grid_shape: tuple[int, int, int]
    backend: str


class YOLO26ZoomDetector:
    def __init__(self, config: GreyhoundConfig) -> None:
        ensure_yolo26_name(config.yolo26.model)
        self.config = config
        self.backend = get_backend(config.compute.backend)
        self.zoom = ZoomTransform()

    def _load_detector(self):
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("ultralytics is required for YOLO26 inference") from exc
        return YOLO(self.config.yolo26.model)

    def zoom_only(self, image_bgr: np.ndarray) -> ZoomOutput:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().unsqueeze(0) / 255.0
        _, grid = self.zoom(tensor)
        sampled = torch.nn.functional.grid_sample(tensor, grid, mode="bilinear", align_corners=False)
        zoomed_rgb = (sampled.squeeze(0).permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255.0).astype(np.uint8)
        zoomed_bgr = cv2.cvtColor(zoomed_rgb, cv2.COLOR_RGB2BGR)
        return ZoomOutput(zoomed_image=zoomed_bgr, grid_shape=tuple(grid.shape), backend=self.backend)

    def predict(self, image_bgr: np.ndarray):
        zoomed = self.zoom_only(image_bgr)
        detector = self._load_detector()
        return detector.predict(
            source=zoomed.zoomed_image,
            conf=self.config.yolo26.conf,
            iou=self.config.yolo26.iou,
            imgsz=self.config.yolo26.imgsz,
            verbose=False,
        )
