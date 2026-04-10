# GREYHOUND — Asset Manifest

## Paper
- Title: Adaptive Image Zoom-in with Bounding Box Transformation for UAV Object Detection
- ArXiv: `2602.07512`
- Authors: Tao Wang, Chenyu Lin, Chenwei Tang, Jizhe Zhou, Deng Xiong, Jianan Li, Jian Zhao, Jiancheng Lv

## Status
- Module status: `ALMOST`
- Paper status: `READ`
- Public reference repo: `DONE`
- YOLO reference repo: `UNVERIFIED`
- Shared datasets: `PARTIAL / unresolved`

## Pretrained Weights
| Model | Source | Expected Path | Status |
|-------|--------|---------------|--------|
| `resnet18` for OffsetNet | torchvision | managed by runtime | DONE |
| `faster-rcnn_r101_fpn` | MMDetection style | external reference only | DONE |
| `yolo26m.pt` | Ultralytics | local runtime cache | REQUIRED |
| `yolo26m-uav.pt` | internal Wave-10 base model | not yet provisioned in this module | MISSING |

## Datasets
| Dataset | Split / Notes | Source | Shared Volume Status |
|---------|----------------|--------|----------------------|
| 1.8M Mega UAV | internal training corpus | internal | NOT LOCATED |
| VisDrone 2019 | 6471 train / 548 val / 3190 test | official VisDrone | NOT LOCATED |
| UAVDT | Benchmark-M | official UAVDT | NOT LOCATED |
| SeaDroneSee | 8930 train / 1547 val / 3750 test | official SeaDroneSee | NOT LOCATED |
| DroneVehicle | optional transfer test | official DroneVehicle | NOT LOCATED |

## Hyperparameters From Paper
| Param | Value | Source |
|------|-------|--------|
| training epochs | 24 | paper section 4.1.2 |
| optimizer | SGD | paper section 4.1.2 |
| learning rate | 0.01 | paper section 4.1.2 |
| momentum | 0.9 | paper section 4.1.2 |
| weight decay | 0.0001 | paper section 4.1.2 |
| OffsetNet backbone | ResNet18 truncated after block 2 | paper section 4.1.2 and Table 6 |
| offset output resolution | 8x downsample sweet spot | Table 6 |
| zoom loss | `clamp(log((alpha + eps) / (m + eps)), 0)^beta` | equation 9 |

## Expected Metrics From Paper
| Benchmark | Detector | Paper Value | Our Target |
|----------|----------|-------------|------------|
| SeaDroneSee | Faster R-CNN + ZoomDet | `43.3 AP` | `>= 41 AP` after YOLO26 rebase baseline |
| SeaDroneSee | YOLOv8 + ZoomDet | `46.2 AP` | `>= YOLO26 baseline + 2 AP` |
| SeaDroneSee | Faster R-CNN delta | `+8.4 abs mAP` vs uniform baseline | confirm directionality after rebase |
| VisDrone / UAVDT | Faster R-CNN delta | about `+2 AP` | confirm on YOLO26 |

## Verification Notes
- Public repo is real and cloneable: `references/zoomdet_code`.
- Public repo README explicitly says YOLO results live in a separate `zoomdet_yolo` repository.
- No independent reproduction was located during this initial pass.
- Shared dataset volume exists, but required UAV datasets were not visible in the top-level audit and must be resolved before reproduction.
