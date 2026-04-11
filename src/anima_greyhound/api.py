"""FastAPI wrapper around the GREYHOUND inference path.

Endpoints:
    GET  /health   — liveness probe, reports detector backend + config
    POST /predict  — accepts an image file, returns zoom metadata and (when
                     YOLO26 weights are available) bounding-box detections

The API is built to stay healthy even when no real YOLO26 checkpoint is on
disk: ``/health`` and the zoom-only path never touch the detector weights.
That lets us smoke-test the container without pulling the 200 MB model.
"""

from __future__ import annotations

import io
import time
from dataclasses import asdict
from functools import lru_cache

import cv2
import numpy as np

try:  # FastAPI is optional at import time so tests can mock it.
    from fastapi import FastAPI, File, HTTPException, UploadFile
    from fastapi.responses import JSONResponse
except ImportError:  # pragma: no cover - surfaced at runtime
    FastAPI = None  # type: ignore[assignment]

from .config import GreyhoundConfig, load_config
from .model import YOLO26ZoomDetector


CONFIG_ENV = "ANIMA_CONFIG"
DEFAULT_CONFIG = "configs/default.toml"


@lru_cache(maxsize=1)
def _cached_config(path: str) -> GreyhoundConfig:
    return load_config(path)


@lru_cache(maxsize=1)
def _cached_detector(path: str) -> YOLO26ZoomDetector:
    return YOLO26ZoomDetector(_cached_config(path))


def _decode_image(raw: bytes) -> np.ndarray:
    arr = np.frombuffer(raw, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Invalid image payload")
    return image


def create_app(config_path: str | None = None) -> "FastAPI":
    if FastAPI is None:
        raise RuntimeError(
            "fastapi is required to build the GREYHOUND API. "
            "Install with `uv pip install fastapi uvicorn`."
        )

    import os

    path = config_path or os.environ.get(CONFIG_ENV, DEFAULT_CONFIG)
    app = FastAPI(title="ANIMA GREYHOUND", version="0.2.0")

    @app.get("/health")
    def health():
        cfg = _cached_config(path)
        return {
            "status": "ok",
            "module": "greyhound",
            "version": "0.2.0",
            "config": path,
            "backend": cfg.compute.backend,
            "detector": cfg.yolo26.model,
            "imgsz": cfg.yolo26.imgsz,
        }

    @app.post("/predict")
    async def predict(image: UploadFile = File(...)):
        raw = await image.read()
        try:
            frame = _decode_image(raw)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        detector = _cached_detector(path)
        start = time.perf_counter()
        zoom_out = detector.zoom_only(frame)
        zoom_ms = (time.perf_counter() - start) * 1000.0

        response = {
            "backend": zoom_out.backend,
            "zoom_ms": zoom_ms,
            "input_hw": list(frame.shape[:2]),
            "zoomed_hw": list(zoom_out.zoomed_image.shape[:2]),
            "grid_shape": list(zoom_out.grid_shape),
            "zoom_only": True,
            "detections": [],
        }

        # Attempt full prediction only when weights exist on disk.
        try:
            results = detector.predict(frame)
            dets = []
            for r in results or []:
                if hasattr(r, "boxes") and r.boxes is not None:
                    boxes = r.boxes.xyxy.detach().cpu().numpy().tolist()
                    scores = r.boxes.conf.detach().cpu().numpy().tolist()
                    classes = r.boxes.cls.detach().cpu().numpy().astype(int).tolist()
                    for b, s, c in zip(boxes, scores, classes, strict=False):
                        dets.append({"xyxy": b, "score": float(s), "class": int(c)})
            response["detections"] = dets
            response["zoom_only"] = False
        except Exception as exc:  # pragma: no cover - depends on runtime weights
            response["detector_error"] = str(exc)

        return JSONResponse(response)

    return app


def main() -> None:
    """Uvicorn entrypoint so `python -m anima_greyhound.api` serves the app."""

    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    import uvicorn

    app = create_app(args.config)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":  # pragma: no cover
    main()
