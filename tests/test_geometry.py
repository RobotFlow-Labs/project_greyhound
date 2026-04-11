import torch

from anima_greyhound.geometry import (
    box_recovery_report,
    boxes_iou_xyxy,
    make_uniform_grid,
    offsets_to_sampling_grid,
    warp_boxes_corner_aligned,
)


def test_uniform_grid_covers_normalized_range():
    grid = make_uniform_grid(64, 64)
    assert grid.shape == (64, 64, 2)
    assert torch.isclose(grid[..., 0].min(), torch.tensor(-1.0), atol=1e-2)
    assert torch.isclose(grid[..., 0].max(), torch.tensor(1.0), atol=1e-2)
    assert torch.isclose(grid[..., 1].min(), torch.tensor(-1.0), atol=1e-2)
    assert torch.isclose(grid[..., 1].max(), torch.tensor(1.0), atol=1e-2)


def test_offsets_zero_round_trip_is_identity():
    height, width = 32, 48
    offsets = torch.zeros(height, width, 2)
    grid = offsets_to_sampling_grid(offsets, (height, width))
    base = make_uniform_grid(height, width)
    assert torch.allclose(grid, base, atol=1e-6)


def test_corner_aligned_warp_preserves_box_count():
    boxes = torch.tensor([[10.0, 12.0, 30.0, 36.0]])
    grid = make_uniform_grid(64, 64)
    warped = warp_boxes_corner_aligned(boxes, grid, (64, 64))
    assert warped.shape == boxes.shape
    assert torch.all(warped >= 0)


def test_identity_warp_recovers_original_boxes():
    boxes = torch.tensor([[4.0, 8.0, 20.0, 24.0], [30.0, 30.0, 60.0, 55.0]])
    grid = make_uniform_grid(64, 64)
    warped = warp_boxes_corner_aligned(boxes, grid, (64, 64))
    report = box_recovery_report(boxes, warped)
    # Nearest-neighbor grid match has ~1 pixel quantization error so we
    # require high IoU but not a perfect recovery.
    assert report.mean_iou > 0.85
    assert report.count == 2


def test_iou_self_is_one():
    boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [5.0, 5.0, 15.0, 15.0]])
    iou = boxes_iou_xyxy(boxes, boxes)
    assert torch.allclose(iou.diagonal(), torch.ones(2), atol=1e-6)


def test_empty_boxes_are_handled():
    grid = make_uniform_grid(16, 16)
    warped = warp_boxes_corner_aligned(torch.zeros(0, 4), grid, (16, 16))
    assert warped.numel() == 0
