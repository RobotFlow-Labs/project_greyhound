# NEXT_STEPS.md
> Last updated: 2026-04-11
> MVP Readiness: 72%

## Status: BUILD COMPLETE — TRAINING DEFERRED
The full GREYHOUND software stack is built and committed. Training has been
deliberately held back because the NIGHTHAWK mega UAV dataset is still
rendering on GPUs 2-7. Nothing else is blocking a post-NIGHTHAWK training run.

## Done
- [x] Read paper completely
- [x] Verify upstream repo (Faster R-CNN branch clones clean)
- [x] Paper metrics plausibility check
- [x] Identify datasets needed (VisDrone, UAVDT, SeaDroneSee, DroneVehicle, Mega UAV)
- [x] PRD-01: scaffold + config + device backend auto-detect
- [x] PRD-02: OffsetNet (truncated ResNet18, stride 8), ObjectZoomLoss (Eq. 9), ZoomTransform returning ZoomForwardOutput
- [x] PRD-02: vectorized / chunked corner-aligned warp, IoU utility, box recovery report
- [x] PRD-03: YOLO26 adapter + CLI dry run
- [x] PRD-03: dataset adapters for VisDrone / UAVDT / SeaDroneSee (dependency-free, no pycocotools)
- [x] PRD-04: evaluator with greedy 1-to-1 matching, precision/recall/IoU/latency, EvalReport JSON
- [x] PRD-04: test_eval_geometry covers matching invariants + registry contract
- [x] PRD-05: FastAPI `/health` + `/predict`, cached config singleton, image decode guard
- [x] PRD-05: Dockerfile pins cu128, HEALTHCHECK against `/health`, docker-compose with GPU reservation and volume mounts
- [x] PRD-06: ros2_node.py subscribes to sensor_msgs/Image, publishes zoomed image + JSON detections, dry_run parameter
- [x] PRD-06: launch/greyhound.launch.py standard launch description
- [x] PRD-07: monitoring.py (p50/p95/max zoom + detector latency, grid divergence)
- [x] PRD-07: scripts/export.py (pt, safetensors, ONNX fp32, ONNX fp16, graceful skip when deps missing)
- [x] PRD-07: scripts/train.py driver wired to paper hyperparameters, GPU-free gate
- [x] anima_module.yaml registry manifest
- [x] TRAINING_REPORT.md pre-training snapshot
- [x] Hero page + README integration (assets/hero.html + hero.png)

## In Progress
- [ ] Nothing — module is in a holding pattern waiting for NIGHTHAWK.

## TODO (post-NIGHTHAWK)
- [ ] Wait for `/mnt/train-data/datasets/nighthawk_mega_highres/DONE.flag`
- [ ] Run `bash scripts/download_data.sh` to provision reference datasets
- [ ] Run `/anima-data-preflight` (Gate 2) to confirm all manifests resolve
- [ ] Run `/gpu-batch-finder` and confirm batch size targets 16-18GB on L4 (> 60% VRAM)
- [ ] Launch `scripts/train.py --confirm-gpu-free --config configs/paper.toml --data <path>` under `nohup + disown`
- [ ] Run evaluator on VisDrone / UAVDT / SeaDroneSee → save JSON report
- [ ] Run `scripts/export.py` → run `trtexec` inside Docker for TRT fp16/fp32
- [ ] Push checkpoints to `ilessio-aiflowlab/project_greyhound`
- [ ] Wire `/greyhound/metrics` ROS2 publisher after first real inference run
- [ ] End-to-end Docker health on real UAV frames

## Blocking
- **NIGHTHAWK mega dataset generation** on GPUs 2-7. Target completion: mid next week. Do not launch training until `DONE.flag` appears.
- **Dataset provisioning**: VisDrone / UAVDT / SeaDroneSee not confirmed under shared storage. `scripts/download_data.sh` is the audited provisioning path.
- **YOLO26 UAV checkpoint**: `yolo26m-uav.pt` is not yet in `/mnt/forge-data/models/` — Wave-10 shared asset depends on sibling module.

## Downloads Needed
- `yolo26m.pt` — base Ultralytics weights (~200 MB). `uv pip install ultralytics --upgrade && yolo download model=yolo26m.pt`
- `yolo26m-uav.pt` — Wave-10 shared, TBD
- VisDrone 2019 DET-train/val/test — `bash scripts/download_data.sh visdrone`
- UAVDT Benchmark-M + GT v1.0 — `bash scripts/download_data.sh uavdt`
- SeaDroneSee DET — `bash scripts/download_data.sh seadronessee`

## Session Log
| Date       | Agent       | What happened | Next |
|------------|-------------|---------------|------|
| 2026-04-10 | Research    | Scaffolded project, docs created | verify paper |
| 2026-04-10 | Codex       | Paper verified, scaffold + zoom primitives | provision data |
| 2026-04-11 | Opus 4.6    | Full build: 5 commits (PRD-02..07), hero page, code review, anima_module.yaml | wait for NIGHTHAWK then train |
