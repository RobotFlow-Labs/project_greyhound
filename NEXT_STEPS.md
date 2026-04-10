# GREYHOUND — Execution Ledger

Resume rule: Read this file COMPLETELY before writing any code.
This project covers exactly ONE paper: Adaptive Image Zoom-in for UAV Object Detection (ZoomDet).

## 1. Working Rules
- Work only inside `project_greyhound/`
- This wave has 33 parallel projects, 33 papers, 33 agents
- Prefix every commit with `[GREYHOUND]`
- Stage only `project_greyhound/` files
- Do NOT start dataset downloads until download gate is opened
- VERIFY THE PAPER BEFORE BUILDING ANYTHING
- YOLO26 REBASE MANDATORY — no outdated YOLO versions

## 2. The Paper
- **Title**: Adaptive Image Zoom-in with Bounding Box Transformation for UAV Object Detection
- **Date**: 2026-04-10
- **ArXiv**: https://arxiv.org/abs/2602.07512
- **Repo**: https://github.com/twangnh/zoomdet_code
- **Compute**: GPU-NEED
- **Defense Score**: 41/50
- **Verification status**: VERIFIED WITH RISKS

## 3. Datasets

### Required for this paper
| Dataset | Size | URL | Format | Phase Needed |
|---------|------|-----|--------|-------------|
| 1.8M Mega UAV | ~1.8M imgs | Internal | YOLO format | Phase 2-3 |
| VisDrone | ~10K imgs | github.com/VisDrone | COCO | Phase 2 |
| UAVDT | ~80K frames | uavdt.github.io | MOT | Phase 2 |

### Check shared volume first
/Volumes/AIFlowDev/RobotFlowLabs/datasets/
Many datasets are shared across projects. Check before downloading.

### Download
`bash scripts/download_data.sh`

## 4. Hardware
- **Mac Studio M-series**: MLX development
- **GPU Server (Vast.ai)**: CUDA training
- **ZED 2i**: Stereo perception
- **Unitree L2 LiDAR**: 3D fusion

## 5. Infrastructure
- **Datasets**: /Volumes/AIFlowDev/RobotFlowLabs/datasets/
- **ROS2 Bridge**: anima-ros2-bridge
- **Simulator**: anima-Ros2-Gazebo (`docker compose up`)
- **GPU Server**: Vast.ai RTX 4090

## 6. Active Execution Backlog
- [x] Read paper completely
- [x] Check reference repo (clone, basic structure, training entrypoints)
- [x] Verify reported metrics are plausible
- [x] Check for independent reproductions
- [x] Identify required datasets
- [x] Check shared dataset volume for existing data
- [x] Write download_data.sh audit version
- [x] Design module architecture (update PRD.md)
- [x] Implement Phase 1: scaffold + synthetic tests
- [ ] Implement Phase 2: reproduce on reference dataset
- [ ] Implement Phase 3: adapt to our hardware
- [ ] Implement Phase 4: integration (ROS2 + Simulator + Docker)

## 6a. Verified Findings
- Paper PDF exists locally and matches arXiv `2602.07512v2`.
- Public repo exists and clones cleanly into `references/zoomdet_code`.
- Public repo README confirms Faster R-CNN/MMDetection is the main branch and YOLO results are delegated to a separate `zoomdet_yolo` repository.
- Paper training recipe is concrete: 24 epochs, SGD, lr 0.01, momentum 0.9, weight decay 1e-4, 4x Nvidia 4090.
- Core method is concrete enough for implementation: OffsetNet on truncated ResNet18, log-power zoom loss, corner-aligned box warp, bilinear inverse warp.

## 6b. Red Flags / Risks
- No independent reproduction was located in the initial pass.
- Shared dataset volume exists, but VisDrone / UAVDT / SeaDroneSee / internal UAV corpora were not confirmed from the audit.
- Public YOLO implementation was not locally verified, so the ANIMA codebase must own the YOLO26 rebase directly.
- Current module is not inside a git repository; push-to-main is blocked until a repo/remote exists.

## 7. Session Log
| Date | Agent | What happened | Next |
|------|-------|---------------|------|
| 2026-04-10 | ANIMA Research Agent | Project scaffolded, mandatory docs created | Read paper, verify, clone repo |
| 2026-04-10 | Codex | Paper verified, upstream repo cloned, ASSETS/PRD/task suite generated, initial ZoomDet-on-YOLO26 scaffold added | Provision datasets, verify YOLO26 checkpoint, implement train/eval path |
