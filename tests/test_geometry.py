import torch

from anima_greyhound.geometry import make_uniform_grid, warp_boxes_corner_aligned


def test_corner_aligned_warp_preserves_box_count():
    boxes = torch.tensor([[10.0, 12.0, 30.0, 36.0]])
    grid = make_uniform_grid(64, 64)
    warped = warp_boxes_corner_aligned(boxes, grid, (64, 64))
    assert warped.shape == boxes.shape
    assert torch.all(warped >= 0)
