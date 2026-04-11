# GREYHOUND — Implementation PRD

## 1. Module Summary
- Module: `GREYHOUND`
- Paper: Adaptive Image Zoom-in with Bounding Box Transformation for UAV Object Detection
- ArXiv: https://arxiv.org/abs/2602.07512
- Public repo: https://github.com/twangnh/zoomdet_code
- Public YOLO repo reference: https://github.com/twangnh/zoomdet_yolo
- Wave: 10 WARDOG
- Tier: T2
- Status: `Build complete — training deferred pending NIGHTHAWK mega dataset`
- Mandatory detector contract: `YOLO26 only`

GREYHOUND brings the paper's adaptive zoom transform into the ANIMA stack as a detector-front-end module for UAV imagery. The paper itself validates Faster R-CNN and YOLOv8; our build adapts the method to YOLO26 for Shenzhen demo deployment and dual-backend execution.

## 2. Verification Verdict
- Paper read from local PDF: `DONE`
- Public repo exists and clones: `DONE`
- Paper metrics are internally plausible and match the repo positioning: `DONE`
- Independent reproductions located: `NO`
- Required datasets confirmed in shared volume: `NO`
- Verdict: `USABLE WITH RISKS`

### Risks
- The public repo is Faster R-CNN-first and does not provide the locally verified YOLO branch.
- Dataset availability is unresolved.
- Push-to-main is currently blocked because this project directory is not a git repository.

## 3. Paper Facts We Will Preserve
- Offset-based adaptive zooming over the image plane.
- Zoom supervision via box-area magnification loss from equation 9.
- Corner-aligned bounding-box transformation for training in zoomed space.
- Lightweight offset predictor based on truncated ResNet18.
- Expected training baseline: 24 epochs, SGD, lr `0.01`, momentum `0.9`, weight decay `1e-4`.

## 4. Paper Facts We Will Change
- Detector backbone changes from Faster R-CNN / YOLOv8 to `YOLO26`.
- ANIMA implementation exposes clean Python modules instead of a monolithic MMDetection fork.
- Dual compute support becomes explicit via `mlx|cuda|cpu`.
- Internal 1.8M UAV dataset and ANIMA deployment paths become first-class assets.

## 5. Scope
### In Scope
- Zoom transform module.
- Box warping helpers.
- Config and asset manifests.
- Initial YOLO26 adapter scaffold.
- PRD suite and task breakdown.

### Out of Scope For Phase 1
- Full reference reproduction.
- Real dataset conversion.
- ROS2 runtime node.
- Production benchmarking on ZED 2i / LiDAR.

## 6. Architecture
1. Input image enters `OffsetNet`, which predicts 2D spatial offsets at reduced resolution.
2. Offsets are upsampled to the detector image size and converted into a sampling grid.
3. The image is resampled with bilinear warping to create a zoomed image.
4. Ground-truth boxes are corner-warped to the zoomed space during training.
5. YOLO26 runs on the zoomed image.
6. Predicted boxes are mapped back to the original image space for evaluation and downstream integration.

## 7. Datasets
| Dataset | Role | Status |
|---------|------|--------|
| 1.8M Mega UAV | primary internal training set | unresolved |
| VisDrone 2019 | reference reproduction | unresolved |
| UAVDT | reference reproduction | unresolved |
| SeaDroneSee | reference reproduction and stress test | unresolved |
| DroneVehicle | optional transfer benchmark | unresolved |

## 8. Deliverables
- Updated [README.md](/Users/ilessio/Development/AIFLOWLABS/projects/anima-modules/april_03_2026/wave-10/project_greyhound/README.md)
- Verified [ASSETS.md](/Users/ilessio/Development/AIFLOWLABS/projects/anima-modules/april_03_2026/wave-10/project_greyhound/ASSETS.md)
- Full `prds/` suite
- Full `tasks/` suite
- Initial source scaffold under [src/anima_greyhound](/Users/ilessio/Development/AIFLOWLABS/projects/anima-modules/april_03_2026/wave-10/project_greyhound/src/anima_greyhound/__init__.py)
- Synthetic tests under `tests/`

## 9. Success Criteria
- Phase 1: ✅
  - project loads config successfully
  - backend auto-detection works
  - zoom transform can run on synthetic input
  - docs fully describe the build path
- Phase 2 (code ready, training deferred):
  - [x] Dataset adapters for VisDrone, UAVDT, SeaDroneSee
  - [x] Evaluator with greedy matching and JSON report
  - [x] Training driver wired to paper hyperparameters
  - [ ] YOLO26 baseline established on at least one paper dataset (training blocked on NIGHTHAWK)
  - [ ] ZoomDet front-end integrated into live training loop (needs real data)
- Phase 3 (plan locked in TRAINING_REPORT.md):
  - [ ] metrics improve over YOLO26 baseline on small-object-heavy data
  - [ ] MLX and CUDA outputs remain numerically close within project tolerance

## 11. Build Plan Tracker
| PRD | Title               | Status  |
|-----|---------------------|---------|
| 01  | Foundation          | ✅ done |
| 02  | Core model          | ✅ done |
| 03  | Inference           | ✅ done |
| 04  | Evaluation          | ✅ done |
| 05  | API + Docker        | ✅ done |
| 06  | ROS2 integration    | ✅ done |
| 07  | Production hardening| ✅ done (training deferred) |

## 10. Next Build Gate
The next hard gate is dataset resolution plus availability of a valid `yolo26*-uav.pt` checkpoint. Without those two assets, the module can progress only in scaffold and synthetic mode.
