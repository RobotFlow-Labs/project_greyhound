#!/usr/bin/env python3
"""GREYHOUND export workflow.

Given an OffsetNet checkpoint, produce:

    - ``{out}/offsetnet_fp32.pt``           native PyTorch weights
    - ``{out}/offsetnet_fp32.safetensors``  safetensors mirror
    - ``{out}/offsetnet_fp32.onnx``         dynamic-axes ONNX (fp32)
    - ``{out}/offsetnet_fp16.onnx``         half-precision edge variant

The YOLO26 half of the stack is exported separately by Ultralytics'
own CLI (``yolo export``) and consumed alongside these files at deploy
time. TensorRT engines are produced by ``trtexec`` in a follow-up step.
The Dockerfile already provides the tool; we intentionally keep the
Python side free of the TensorRT Python bindings so this script runs on
any workstation.

Graceful degradation: if a dependency is missing we print the reason and
skip that export, but we never fail loudly on optional outputs.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from anima_greyhound.zoom import OffsetNet


def _write_pt(offset_net: OffsetNet, out_dir: Path) -> None:
    path = out_dir / "offsetnet_fp32.pt"
    torch.save(offset_net.state_dict(), path)
    print(f"[export] wrote {path}")


def _write_safetensors(offset_net: OffsetNet, out_dir: Path) -> None:
    try:
        from safetensors.torch import save_file
    except ImportError:
        print("[export] safetensors not installed; skipping")
        return
    path = out_dir / "offsetnet_fp32.safetensors"
    save_file({k: v.contiguous() for k, v in offset_net.state_dict().items()}, path)
    print(f"[export] wrote {path}")


def _write_onnx(offset_net: OffsetNet, out_dir: Path, half: bool) -> None:
    name = "offsetnet_fp16.onnx" if half else "offsetnet_fp32.onnx"
    path = out_dir / name
    dummy = torch.randn(1, 3, 640, 640)
    net = offset_net.eval()
    if half:
        net = net.half()
        dummy = dummy.half()
    try:
        torch.onnx.export(
            net,
            dummy,
            path.as_posix(),
            input_names=["image"],
            output_names=["offsets"],
            dynamic_axes={"image": {0: "batch", 2: "h", 3: "w"}, "offsets": {0: "batch"}},
            opset_version=17,
        )
        print(f"[export] wrote {path}")
    except Exception as exc:  # pragma: no cover - opset mismatch etc.
        print(f"[export] ONNX export failed ({name}): {exc}")


def main() -> int:
    parser = argparse.ArgumentParser(description="GREYHOUND export workflow")
    parser.add_argument(
        "--out",
        default="/mnt/artifacts-datai/exports/project_greyhound",
        help="Output directory for all exports",
    )
    parser.add_argument(
        "--offsetnet-ckpt",
        default=None,
        help="Path to an OffsetNet state_dict .pt. If missing, exports a fresh init.",
    )
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    net = OffsetNet()
    if args.offsetnet_ckpt and Path(args.offsetnet_ckpt).exists():
        state = torch.load(args.offsetnet_ckpt, map_location="cpu", weights_only=True)
        net.load_state_dict(state)
        print(f"[export] loaded {args.offsetnet_ckpt}")
    else:
        print("[export] no checkpoint — exporting the zero-init identity model")

    _write_pt(net, out_dir)
    _write_safetensors(net, out_dir)
    _write_onnx(net, out_dir, half=False)
    _write_onnx(net, out_dir, half=True)
    print("[export] done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
