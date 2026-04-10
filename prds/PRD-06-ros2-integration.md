# PRD-06: ROS2 Integration

> Module: GREYHOUND | Priority: P1
> Depends on: PRD-05
> Status: ⬜ Not started

## Objective
Bridge GREYHOUND inference into the ANIMA ROS2 pipeline for UAV perception experiments.

## Context
The project instructions require eventual ROS2 and simulator integration for Shenzhen Robot Fair scenarios.

## Acceptance Criteria
- [ ] ROS2 node subscribes to image topics.
- [ ] Node publishes original-space detections.
- [ ] Launch file supports dry-run and real model modes.
- [ ] Topic schema is documented for ANIMA stack composition.

## Files to Create
| File | Purpose | Paper Ref | Est. Lines |
|------|---------|-----------|-----------|
| `src/anima_greyhound/ros2_node.py` | ROS2 node | deployment adaptation | ~120 |
| `launch/greyhound.launch.py` | launch entrypoint | - | ~40 |

## Test Plan
Publish a synthetic image frame and verify a detection message on the output topic.
