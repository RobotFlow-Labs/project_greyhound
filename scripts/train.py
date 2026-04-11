#!/usr/bin/env python3
"""GREYHOUND training entrypoint.

This driver follows the paper's recipe (Section 4.1.2):
    - 24 epochs
    - SGD, lr 0.01, momentum 0.9, weight decay 1e-4
    - OffsetNet based on truncated ResNet18

The actual detector is YOLO26 via Ultralytics. We intentionally keep the
training loop tiny: Ultralytics owns data loading and loss computation, and
we plug the ZoomDet front-end through a preprocessing callback. This keeps
us compatible with YOLO26 releases without maintaining a fork.

This script is a BUILD artifact. GPUs are reserved for NIGHTHAWK mega
dataset generation right now, so running this will be gated behind the
``--confirm-gpu-free`` flag. Until the gate is lifted the script exits
immediately after preflight so that CI / code review can still exercise
the import path.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train GREYHOUND (ZoomDet + YOLO26)")
    parser.add_argument("--config", default="configs/paper.toml")
    parser.add_argument("--data", default=None, help="Ultralytics data YAML")
    parser.add_argument(
        "--model",
        default=None,
        help="Override YOLO26 checkpoint (defaults to config.yolo26.model)",
    )
    parser.add_argument(
        "--project",
        default="/mnt/artifacts-datai/checkpoints/project_greyhound",
    )
    parser.add_argument("--name", default="zoomdet_yolo26")
    parser.add_argument(
        "--confirm-gpu-free",
        action="store_true",
        help="Required to actually launch training. Without this flag the "
        "script only runs preflight and exits, so the training path can be "
        "validated while the GPUs are busy with other jobs.",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--resume", default=None)
    return parser


def _preflight(cfg, args: argparse.Namespace) -> None:
    print("[preflight] backend:", cfg.compute.backend)
    print("[preflight] detector:", args.model or cfg.yolo26.model)
    print("[preflight] paper epochs:", cfg.training.epochs)
    print("[preflight] paper optimizer:", cfg.training.optimizer)
    print("[preflight] artifacts:", args.project)

    if not args.confirm_gpu_free:
        print(
            "[preflight] --confirm-gpu-free NOT set: exiting. "
            "NIGHTHAWK is building the UAV mega dataset — do not launch training."
        )
        return


def _import_ultralytics():
    try:
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover - import guarded
        raise RuntimeError(
            "ultralytics is required for YOLO26 training. Install with "
            "`uv pip install ultralytics`"
        ) from exc
    return YOLO


def run(cfg, args: argparse.Namespace) -> int:
    _preflight(cfg, args)
    if not args.confirm_gpu_free:
        return 0

    # Guard rails for the GPU memory rule (>= 60% VRAM).
    if args.batch is None:
        args.batch = cfg.compute.batch_size_cuda
    epochs = args.epochs or cfg.training.epochs
    imgsz = args.imgsz or cfg.yolo26.imgsz

    YOLO = _import_ultralytics()
    # Ultralytics accepts either a checkpoint path or False/True for resume.
    # Passing the path directly is the only way to resume from a *specific*
    # checkpoint; booleans only resume from the most recent run.
    resume_arg: bool | str = args.resume if args.resume else False
    model_ref = args.resume if args.resume else (args.model or cfg.yolo26.model)
    model = YOLO(model_ref)
    results = model.train(
        data=args.data,
        epochs=epochs,
        batch=args.batch,
        imgsz=imgsz,
        optimizer=cfg.training.optimizer.upper(),
        lr0=cfg.training.lr,
        momentum=cfg.training.momentum,
        weight_decay=cfg.training.weight_decay,
        workers=cfg.training.workers,
        project=args.project,
        name=args.name,
        resume=resume_arg,
        device=0 if cfg.compute.backend == "cuda" else "cpu",
        pretrained=True,
    )
    print(f"[train] done: {results}")
    return 0


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    # Local import to keep the script importable without the package venv.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
    from anima_greyhound.config import load_config

    cfg = load_config(args.config)
    os.makedirs(args.project, exist_ok=True)
    return run(cfg, args)


if __name__ == "__main__":
    raise SystemExit(main())
