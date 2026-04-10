# PRD-04: Evaluation

> Module: GREYHOUND | Priority: P1
> Depends on: PRD-03
> Status: ⬜ Not started

## Objective
Build evaluation routines that compare YOLO26 baseline vs YOLO26+ZoomDet on paper datasets.

## Context
The paper reports improvements on VisDrone, UAVDT, and SeaDroneSee and validates box transformation error using IoU recovery.

## Acceptance Criteria
- [ ] Dataset-specific evaluators exist for VisDrone, UAVDT, and SeaDroneSee.
- [ ] Box transformation error analysis is reproduced.
- [ ] Evaluation report records baseline vs zoomed metrics.
- [ ] Benchmark targets are tied back to paper tables.

## Files to Create
| File | Purpose | Paper Ref | Est. Lines |
|------|---------|-----------|-----------|
| `src/anima_greyhound/eval.py` | benchmark runner | 4.2, 4.3.3 | ~120 |
| `tests/test_eval_geometry.py` | box recovery tests | 3.5 | ~40 |

## Test Plan
Run synthetic IoU recovery and, once datasets exist, dataset-level benchmark scripts.

## References
- Paper sections 3.5, 4.2, 4.3.3
