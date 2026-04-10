# ANIMA GREYHOUND — Wave 10 WARDOG

> **Paper**: Adaptive Image Zoom-in with Bounding Box Transformation for UAV Object Detection
> **ArXiv**: https://arxiv.org/abs/2602.07512
> **GitHub**: https://github.com/twangnh/zoomdet_code
> **Defense Score**: 41/50 | **Tier**: T2
> **Wave**: 10 — WARDOG (War Dog Breeds)
> **Focus**: UAV/Drone Defense for Shenzhen Robot Fair
> **Backbone Contract**: YOLO26 only

## Overview

GREYHOUND implements a ZoomDet-style adaptive zoom front-end for UAV detection, then rebases the downstream detector onto the Wave-10 YOLO26 contract instead of the paper's public Faster R-CNN and YOLOv8 baselines.

The public paper and repo were verified as real. The current module status is an initial phase-1 scaffold: docs, architecture, zoom primitives, asset audit, and a synthetic dry-run path are in place. Full reproduction remains blocked on dataset provisioning and the YOLO26 UAV checkpoint.

## Quick Start

```bash
# Install dependencies
uv pip install -e ".[dev]"

# Synthetic dry run
python -m anima_greyhound --dry-run

# Real image path
python -m anima_greyhound --image path/to/frame.jpg --dry-run
```

## Project Structure

```
project_greyhound/
├── src/anima_greyhound/   # Zoom transform + YOLO26 scaffold
├── prds/                  # 7-PRD ANIMA build suite
├── tasks/                 # Granular implementation breakdown
├── tests/                 # Synthetic unit tests
├── configs/               # Default, paper, and debug configs
├── papers/                # Paper PDF
├── references/            # Local upstream inspection clone (ignored)
├── ASSETS.md              # Data and weights manifest
├── PRD.md                 # Module-level implementation contract
└── NEXT_STEPS.md          # Execution ledger
```

## Dual Compute

All first-party code is written to accept `mlx`, `cuda`, or `cpu`, with auto-detection in [device.py](/Users/ilessio/Development/AIFLOWLABS/projects/anima-modules/april_03_2026/wave-10/project_greyhound/src/anima_greyhound/device.py).

## Verification Summary

- Paper PDF read from [papers/2602.07512.pdf](/Users/ilessio/Development/AIFLOWLABS/projects/anima-modules/april_03_2026/wave-10/project_greyhound/papers/2602.07512.pdf)
- Reference repo cloned into `references/zoomdet_code`
- Public repo verified as Faster R-CNN/MMDetection branch
- YOLO branch exists by reference only and is not yet locally verified
- Shared dataset volume exists, but required UAV datasets are not yet confirmed present

## License

Research use only. See paper for original license terms.
