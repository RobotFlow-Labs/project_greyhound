# PRD-07: Production Hardening

> Module: GREYHOUND | Priority: P2
> Depends on: PRD-04, PRD-05, PRD-06
> Status: ⬜ Not started

## Objective
Harden the module for repeated deployment, export, monitoring, and handoff.

## Context
The paper includes latency and cost analysis. Production adaptation must preserve those concerns while meeting ANIMA deployment standards.

## Acceptance Criteria
- [ ] Export path documents raw weights, safetensors, ONNX, and deployment notes.
- [ ] Runtime errors degrade gracefully to baseline YOLO26 inference.
- [ ] Monitoring captures zoom-grid statistics and detector latency.
- [ ] Training/eval report is written for Wave-10 review.

## Files to Create
| File | Purpose | Paper Ref | Est. Lines |
|------|---------|-----------|-----------|
| `TRAINING_REPORT.md` | experiment log | 4.2-4.4 | ~120 |
| `src/anima_greyhound/monitoring.py` | runtime metrics | Table 7 | ~60 |
| `scripts/export.py` | export workflow | deployment adaptation | ~80 |

## Test Plan
Run export smoke checks and verify fallback behavior when YOLO26 weights are unavailable.
