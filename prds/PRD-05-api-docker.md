# PRD-05: API And Docker

> Module: GREYHOUND | Priority: P1
> Depends on: PRD-03
> Status: ⬜ Not started

## Objective
Package GREYHOUND as a service with health and prediction endpoints plus a portable container entrypoint.

## Context
The Shenzhen demo path requires a service boundary even before ROS2 integration. This PRD turns the inference path into a containerized API.

## Acceptance Criteria
- [ ] FastAPI app exposes `/health` and `/predict`.
- [ ] Docker image boots in dry-run mode.
- [ ] Compose file supports dataset mount and CUDA runtime.
- [ ] Health check can run without datasets.

## Files to Create
| File | Purpose | Paper Ref | Est. Lines |
|------|---------|-----------|-----------|
| `src/anima_greyhound/api.py` | service API | deployment adaptation | ~80 |
| `docker/Dockerfile` | runtime image | - | ~10 |
| `docker/docker-compose.yml` | local GPU service | - | ~20 |

## Test Plan
Start the service in dry-run mode and call `/health`.
