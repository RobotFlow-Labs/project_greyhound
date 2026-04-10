# PRD-03: Inference

> Module: GREYHOUND | Priority: P0
> Depends on: PRD-02
> Status: ⬜ Not started

## Objective
Expose a usable inference path that zooms an image, calls YOLO26, and returns predictions.

## Context
The paper proves detector-agnostic compatibility. Our adaptation replaces the paper's detector backend with YOLO26 while preserving the zoom front-end.

## Acceptance Criteria
- [ ] CLI supports synthetic dry runs.
- [ ] CLI accepts a real image path.
- [ ] YOLO26 family validation blocks outdated model names.
- [ ] Zoom-only mode runs without requiring real weights.

## Files to Create
| File | Purpose | Paper Ref | Est. Lines |
|------|---------|-----------|-----------|
| `src/anima_greyhound/model.py` | YOLO26 adapter | 3.6 | ~90 |
| `src/anima_greyhound/infer.py` | CLI entrypoint | 3.6 | ~60 |
| `src/anima_greyhound/__main__.py` | module launcher | - | ~5 |

## Test Plan
Run `python -m anima_greyhound --dry-run` and verify grid generation output.

## References
- Paper section 3.6
- Public repo README detector usage
