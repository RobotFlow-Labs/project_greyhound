"""Geometry helpers for ZoomDet-style box warping."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def make_uniform_grid(height: int, width: int, device: torch.device | None = None) -> torch.Tensor:
    ys, xs = torch.meshgrid(
        torch.arange(height, device=device, dtype=torch.float32) + 0.5,
        torch.arange(width, device=device, dtype=torch.float32) + 0.5,
        indexing="ij",
    )
    grid = torch.stack((xs, ys), dim=-1)
    grid[..., 0] = 2.0 * grid[..., 0] / width - 1.0
    grid[..., 1] = 2.0 * grid[..., 1] / height - 1.0
    return grid


def offsets_to_sampling_grid(offsets: torch.Tensor, image_shape: tuple[int, int]) -> torch.Tensor:
    height, width = image_shape
    base = make_uniform_grid(height, width, offsets.device)
    scale_x = 2.0 / width
    scale_y = 2.0 / height
    grid = base.clone()
    grid[..., 0] = torch.clamp(grid[..., 0] + offsets[..., 0] * scale_x, -1.0, 1.0)
    grid[..., 1] = torch.clamp(grid[..., 1] + offsets[..., 1] * scale_y, -1.0, 1.0)
    return grid


def sample_image(image: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    return F.grid_sample(image, grid.unsqueeze(0), mode="bilinear", align_corners=False)


def _normalize_xyxy(boxes: torch.Tensor, image_shape: tuple[int, int]) -> torch.Tensor:
    height, width = image_shape
    scale = boxes.new_tensor([width, height, width, height])
    return boxes / scale


def warp_boxes_corner_aligned(boxes: torch.Tensor, grid: torch.Tensor, image_shape: tuple[int, int]) -> torch.Tensor:
    if boxes.numel() == 0:
        return boxes.clone()

    height, width = image_shape
    grid_xy = grid.reshape(-1, 2)
    grid_norm = torch.stack(((grid_xy[:, 0] + 1.0) / 2.0, (grid_xy[:, 1] + 1.0) / 2.0), dim=-1)
    pixel_coords = torch.stack(
        torch.meshgrid(
            torch.arange(height, device=boxes.device),
            torch.arange(width, device=boxes.device),
            indexing="ij",
        ),
        dim=-1,
    ).reshape(-1, 2)
    pixel_coords = pixel_coords[:, [1, 0]].to(torch.float32)

    boxes_norm = _normalize_xyxy(boxes, image_shape)
    top_left = boxes_norm[:, :2]
    bottom_right = boxes_norm[:, 2:]

    idx_tl = torch.cdist(top_left, grid_norm).argmin(dim=1)
    idx_br = torch.cdist(bottom_right, grid_norm).argmin(dim=1)

    warped_tl = pixel_coords[idx_tl]
    warped_br = pixel_coords[idx_br]
    warped = torch.cat((warped_tl, warped_br), dim=-1)
    warped[:, 0::2] = warped[:, 0::2].clamp(0, width - 1)
    warped[:, 1::2] = warped[:, 1::2].clamp(0, height - 1)
    return warped
