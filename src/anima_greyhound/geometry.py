"""Geometry helpers for ZoomDet-style box warping.

All functions are vectorized and keep tensors on their original device. The
corner-aligned warp implements the paper's forward bounding-box transformation
(Section 3.4, equations 5-7): each box corner is pushed through the inverse of
the sampling grid, then clamped to the image frame.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


def make_uniform_grid(
    height: int, width: int, device: torch.device | str | None = None
) -> torch.Tensor:
    """Return an `align_corners=False` sampling grid in normalized coordinates.

    Shape: ``(height, width, 2)`` with trailing channel order ``(x, y)``.
    """

    ys, xs = torch.meshgrid(
        torch.arange(height, device=device, dtype=torch.float32) + 0.5,
        torch.arange(width, device=device, dtype=torch.float32) + 0.5,
        indexing="ij",
    )
    grid = torch.stack((xs, ys), dim=-1)
    grid[..., 0] = 2.0 * grid[..., 0] / width - 1.0
    grid[..., 1] = 2.0 * grid[..., 1] / height - 1.0
    return grid


def offsets_to_sampling_grid(
    offsets: torch.Tensor, image_shape: tuple[int, int]
) -> torch.Tensor:
    """Add pixel-space offsets to a uniform grid and return normalized coords.

    ``offsets`` may be rank 3 ``(H, W, 2)`` or rank 4 ``(B, H, W, 2)``.
    """

    height, width = image_shape
    base = make_uniform_grid(height, width, offsets.device)
    scale_x = 2.0 / float(width)
    scale_y = 2.0 / float(height)

    if offsets.dim() == 4:
        base = base.unsqueeze(0).expand(offsets.shape[0], -1, -1, -1).clone()
    else:
        base = base.clone()

    base[..., 0] = torch.clamp(base[..., 0] + offsets[..., 0] * scale_x, -1.0, 1.0)
    base[..., 1] = torch.clamp(base[..., 1] + offsets[..., 1] * scale_y, -1.0, 1.0)
    return base


def sample_image(image: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    """Bilinearly resample ``image`` with a normalized grid.

    Accepts both rank-3 grids ``(H, W, 2)`` for a single image and rank-4
    batched grids ``(B, H, W, 2)``.
    """

    if grid.dim() == 3:
        grid = grid.unsqueeze(0)
    return F.grid_sample(
        image,
        grid,
        mode="bilinear",
        align_corners=False,
        padding_mode="zeros",
    )


def _normalize_xyxy(boxes: torch.Tensor, image_shape: tuple[int, int]) -> torch.Tensor:
    height, width = image_shape
    scale = boxes.new_tensor([width, height, width, height])
    return boxes / scale


def _denormalize_xyxy(boxes: torch.Tensor, image_shape: tuple[int, int]) -> torch.Tensor:
    height, width = image_shape
    scale = boxes.new_tensor([width, height, width, height])
    return boxes * scale


def warp_boxes_corner_aligned(
    boxes: torch.Tensor, grid: torch.Tensor, image_shape: tuple[int, int]
) -> torch.Tensor:
    """Forward-warp boxes into the zoomed frame via nearest grid matching.

    ``grid`` is the sampling grid that produced the zoomed image. We invert it
    by searching, for every box corner, the grid cell whose resampled location
    is closest to that corner. The returned tensor is in the zoomed image
    pixel space, clamped to the frame.
    """

    if boxes.numel() == 0:
        return boxes.clone()

    height, width = image_shape
    grid_flat = grid.reshape(-1, 2)
    grid_norm = torch.stack(
        ((grid_flat[:, 0] + 1.0) / 2.0, (grid_flat[:, 1] + 1.0) / 2.0),
        dim=-1,
    )

    ys = torch.arange(height, device=boxes.device, dtype=torch.float32)
    xs = torch.arange(width, device=boxes.device, dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    pixel_coords = torch.stack((grid_x, grid_y), dim=-1).reshape(-1, 2)

    boxes_norm = _normalize_xyxy(boxes, image_shape)
    top_left = boxes_norm[:, :2]
    bottom_right = boxes_norm[:, 2:]

    # For big images `cdist` can allocate a huge matrix, so chunk over boxes.
    chunk = 256
    warped_tl = torch.empty_like(top_left)
    warped_br = torch.empty_like(bottom_right)
    for start in range(0, top_left.shape[0], chunk):
        stop = start + chunk
        idx_tl = torch.cdist(top_left[start:stop], grid_norm).argmin(dim=1)
        idx_br = torch.cdist(bottom_right[start:stop], grid_norm).argmin(dim=1)
        warped_tl[start:stop] = pixel_coords[idx_tl]
        warped_br[start:stop] = pixel_coords[idx_br]

    warped = torch.cat((warped_tl, warped_br), dim=-1)
    warped[:, 0::2] = warped[:, 0::2].clamp(0, width - 1)
    warped[:, 1::2] = warped[:, 1::2].clamp(0, height - 1)
    # Guard degenerate boxes (zero area) by expanding to one pixel.
    wh_min = 1.0
    xmax = torch.maximum(warped[:, 2], warped[:, 0] + wh_min)
    ymax = torch.maximum(warped[:, 3], warped[:, 1] + wh_min)
    warped = torch.stack((warped[:, 0], warped[:, 1], xmax, ymax), dim=-1)
    return warped


def boxes_iou_xyxy(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Pairwise IoU between two ``(N, 4)`` and ``(M, 4)`` box tensors."""

    if a.numel() == 0 or b.numel() == 0:
        return a.new_zeros((a.shape[0], b.shape[0]))

    area_a = (a[:, 2] - a[:, 0]).clamp(min=0) * (a[:, 3] - a[:, 1]).clamp(min=0)
    area_b = (b[:, 2] - b[:, 0]).clamp(min=0) * (b[:, 3] - b[:, 1]).clamp(min=0)

    lt = torch.maximum(a[:, None, :2], b[None, :, :2])
    rb = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]

    union = area_a[:, None] + area_b[None, :] - inter
    return inter / union.clamp(min=1e-6)


@dataclass(slots=True)
class BoxRecoveryReport:
    """Summary for the paper's box-transformation error analysis (Sec. 3.5)."""

    mean_iou: float
    median_iou: float
    min_iou: float
    count: int


def box_recovery_report(
    original: torch.Tensor, warped: torch.Tensor
) -> BoxRecoveryReport:
    """Measure how well ``warped`` boxes re-align with ``original`` boxes.

    Used as a sanity check on the zoom transform: after warping through the
    predicted grid the boxes should still cover the same targets. A perfectly
    identity transform gives IoU ~= 1.
    """

    if original.shape != warped.shape:
        raise ValueError(
            f"Mismatched shapes: original={tuple(original.shape)}, "
            f"warped={tuple(warped.shape)}"
        )
    if original.numel() == 0:
        return BoxRecoveryReport(mean_iou=1.0, median_iou=1.0, min_iou=1.0, count=0)

    ious = boxes_iou_xyxy(original, warped).diagonal()
    return BoxRecoveryReport(
        mean_iou=float(ious.mean()),
        median_iou=float(ious.median()),
        min_iou=float(ious.min()),
        count=int(ious.shape[0]),
    )
