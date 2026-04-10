"""Dual compute device abstraction for MLX, CUDA, and CPU."""

from __future__ import annotations

import os
from typing import Literal

Backend = Literal["mlx", "cuda", "cpu"]


def detect_backend(preferred: str | None = None) -> Backend:
    candidate = preferred or os.environ.get("ANIMA_BACKEND", "auto")
    if candidate in {"mlx", "cuda", "cpu"}:
        return candidate  # type: ignore[return-value]

    try:
        import mlx.core as mx  # noqa: F401

        return "mlx"
    except ImportError:
        pass

    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def get_backend(preferred: str | None = None) -> Backend:
    return detect_backend(preferred)


def get_device(preferred: str | None = None):
    backend = detect_backend(preferred)
    if backend == "mlx":
        return "mlx"

    import torch

    return torch.device(backend)
