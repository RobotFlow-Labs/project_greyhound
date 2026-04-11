# GREYHOUND — Training Report (Pre-Training Snapshot)

> Status: **BUILD COMPLETE, TRAINING DEFERRED**
> Reason: NIGHTHAWK is generating the mega UAV dataset on GPUs 2-7 for several days. Training will launch once `DONE.flag` appears at `/mnt/train-data/datasets/nighthawk_mega_highres/`.

## Paper Reference
- **Title**: Adaptive Image Zoom-in with Bounding Box Transformation for UAV Object Detection
- **arXiv**: 2602.07512
- **Upstream (Faster R-CNN branch)**: https://github.com/twangnh/zoomdet_code
- **Upstream (YOLO branch)**: https://github.com/twangnh/zoomdet_yolo

## Recipe Captured From Paper (Section 4.1.2)
| Knob              | Value            | Source              |
|-------------------|------------------|---------------------|
| Epochs            | 24               | configs/paper.toml  |
| Optimizer         | SGD              | configs/paper.toml  |
| Learning rate     | 0.01             | configs/paper.toml  |
| Momentum          | 0.9              | configs/paper.toml  |
| Weight decay      | 1e-4             | configs/paper.toml  |
| OffsetNet backbone| ResNet18 (trunc.)| src/.../zoom.py     |
| Offset stride     | 8x               | Table 6             |
| Zoom loss         | log-power Eq. 9  | src/.../zoom.py     |

## Architecture Delta Vs. Paper
- Detector swapped from Faster R-CNN / YOLOv8 → **YOLO26** (Ultralytics, Jan 2026, NMS-free end-to-end). Required by wave charter.
- OffsetNet head is zero-initialized so training starts from the identity grid. First-epoch YOLO26 baseline is recoverable by freezing the zoom front-end if needed.
- Dual backend (`cuda` / `mlx` / `cpu`) via `get_backend()`; CUDA is the default training target.

## Data Readiness
| Dataset        | Role              | Status       |
|----------------|-------------------|--------------|
| 1.8M Mega UAV  | primary           | waiting on NIGHTHAWK mega build |
| VisDrone 2019  | reference/eval    | adapter written, data unresolved |
| UAVDT (MOTD)   | reference/eval    | adapter written, data unresolved |
| SeaDroneSee    | reference/eval    | adapter written, data unresolved |
| DroneVehicle   | transfer          | optional |

## Expected Targets
From ASSETS.md (paper Tables 1-3), our bar is:
- SeaDroneSee Faster R-CNN + ZoomDet: **43.3 AP** → our goal: **>= 41 AP** after YOLO26 rebase baseline.
- SeaDroneSee YOLOv8 + ZoomDet: **46.2 AP** → our goal: **YOLO26 baseline + 2 AP**.
- VisDrone / UAVDT Faster R-CNN delta: **~+2 AP** → confirm directionality on YOLO26.

## Reproducibility Plan
1. Wait for `/mnt/train-data/datasets/nighthawk_mega_highres/DONE.flag`.
2. Run `bash scripts/download_data.sh` to provision VisDrone / UAVDT / SeaDroneSee under shared storage.
3. Confirm via GATE 2 (`anima-data-preflight`) that all manifests resolve.
4. Launch training with `scripts/train.py --confirm-gpu-free --config configs/paper.toml` after GATE 5 passes.
5. Post-training: run `scripts/export.py` for pt + safetensors + ONNX fp32/fp16, then `trtexec` for TensorRT fp16/fp32 inside the Docker image.
6. Push to `ilessio-aiflowlab/project_greyhound`.

## Evaluation Plan
- Run `anima_greyhound.eval.run_full_report` on VisDrone / UAVDT / SeaDroneSee with both baseline and zoomed predictors.
- Persist JSON under `/mnt/artifacts-datai/reports/project_greyhound/`.
- Compare against paper targets; fail gate if delta is negative.

## Runtime Characterization Plan
- Use `anima_greyhound.monitoring.GreyhoundMonitor` to capture zoom + detector latency p50/p95 and grid divergence on the Shenzhen demo hardware.
- Publish summary per-episode over ROS2 topic `/greyhound/metrics` (to be wired after first training run).
