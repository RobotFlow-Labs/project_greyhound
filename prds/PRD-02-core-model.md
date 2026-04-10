# PRD-02: Core Model

> Module: GREYHOUND | Priority: P0
> Depends on: PRD-01
> Status: ⬜ Not started

## Objective
Implement the paper's OffsetNet, zoom grid generation, and zoom supervision in first-party ANIMA code.

## Context
Paper section 3.2 defines offset-based mapping, equation 9 defines object zoom loss, and Table 6 identifies truncated ResNet18 as the best cost-quality tradeoff.

## Acceptance Criteria
- [ ] OffsetNet predicts 2D offsets.
- [ ] Sampling grid is generated from offsets.
- [ ] Object zoom loss matches the paper equation form.
- [ ] Forward pass works on a synthetic batch.

## Files to Create
| File | Purpose | Paper Ref | Est. Lines |
|------|---------|-----------|-----------|
| `src/anima_greyhound/zoom.py` | OffsetNet and zoom loss | 3.2, 3.3, Eq. 9 | ~120 |
| `tests/test_geometry.py` | geometry smoke checks | 3.4 | ~20 |

## Test Plan
Instantiate `OffsetNet`, run a dummy image through `ZoomTransform`, and confirm grid shape and finite loss values.

## References
- Paper sections 3.2, 3.3, Table 6
- Public repo: `mmdet/models/detectors/saliency_network.py`
