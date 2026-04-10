# PRD-01: Foundation

> Module: GREYHOUND | Priority: P0
> Depends on: None
> Status: ⬜ Not started

## Objective
Create the configuration, asset-audit, and geometry foundation needed to build ZoomDet on YOLO26.

## Context
Paper section 4.1.2 defines the core training setup, while sections 3.2 to 3.4 define the geometric primitives that the rest of the system depends on.

## Acceptance Criteria
- [ ] Config files load into strongly typed models.
- [ ] Asset audit reports known dataset and weight availability.
- [ ] Geometry helpers cover uniform grid creation and box warp primitives.
- [ ] Test: `uv run pytest tests/test_config.py tests/test_geometry.py -v`

## Files to Create
| File | Purpose | Paper Ref | Est. Lines |
|------|---------|-----------|-----------|
| `src/anima_greyhound/config.py` | typed config loader | 4.1.2 | ~100 |
| `src/anima_greyhound/assets.py` | asset manifest runtime audit | 4.1 | ~50 |
| `src/anima_greyhound/geometry.py` | grid and box geometry | 3.2-3.4 | ~80 |
| `configs/default.toml` | default runtime config | 4.1.2 | ~40 |

## Test Plan
Run unit tests and a dry config load on `configs/default.toml`.

## References
- Paper sections 3.2, 3.4, 4.1.2
- Public repo: `mmdet/models/detectors/faster_rcnn.py`
