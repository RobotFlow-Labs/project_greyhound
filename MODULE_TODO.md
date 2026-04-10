# GREYHOUND — Design & Implementation TODO

Paper: Adaptive Image Zoom-in with Bounding Box Transformation for UAV Object Detection (2026-04-10)
ArXiv: https://arxiv.org/abs/2602.07512
Defense Score: 41/50 | Tier: T2

## Paper Verification
- [x] Read paper fully
- [x] Clone reference repo: https://github.com/twangnh/zoomdet_code
- [ ] Run reference repo training/demo
- [x] Identify gaps vs our hardware
- [x] Document: take / skip / adapt
- [x] Verdict: VERIFIED WITH RISKS

## Architecture Design
- [x] Define input/output interfaces
- [x] Map dependencies to other wave modules
- [x] Choose backbone models (YOLO26 mandatory)
- [x] Design config schema (Pydantic)
- [ ] Draw architecture diagram

## Phase 1 — Scaffold
- [x] pyproject.toml with dependencies
- [x] src/anima_greyhound/ package structure
- [x] Config loading (TOML + Pydantic)
- [x] Synthetic test fixtures
- [x] Unit test skeleton
- [x] Docker setup verification

## Phase 2 — Paper Reproduction
- [ ] Resolve dataset provisioning
- [ ] Implement full training-grade core method
- [ ] Rebase detector to YOLO26 (Ultralytics)
- [ ] Train on reference datasets (GPU)
- [ ] Train on 1.8M mega UAV dataset
- [ ] Eval: match paper metrics (±5%)
- [ ] Document results in NEXT_STEPS.md

## Phase 3 — Hardware Adaptation
- [ ] Sensor data pipeline (ZED 2i / Unitree LiDAR)
- [ ] MLX port (Apple Silicon)
- [ ] CUDA optimization (Vast.ai GPU)
- [ ] Live inference test
- [ ] Performance benchmarks (FPS, latency, memory)

## Phase 4 — Integration
- [ ] ROS2 node (topic pub/sub)
- [ ] Simulator bridge (Gazebo)
- [ ] Docker container (extends wave10 base image)
- [ ] API endpoints for stack composition
- [ ] Integration tests
- [ ] README.md finalized
- [ ] Shenzhen demo ready
