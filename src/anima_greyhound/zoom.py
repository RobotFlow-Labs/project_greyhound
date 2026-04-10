"""OffsetNet and zoom supervision primitives."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import resnet18

from .geometry import offsets_to_sampling_grid


class OffsetNet(nn.Module):
    """Paper-aligned lightweight offset predictor with zero-init output head."""

    def __init__(self) -> None:
        super().__init__()
        backbone = resnet18(weights=None)
        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
        )
        self.head = nn.Conv2d(128, 2, kernel_size=3, stride=1, padding=1, padding_mode="reflect")
        nn.init.constant_(self.head.weight, 0.0)
        nn.init.constant_(self.head.bias, 0.0)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.head(self.stem(image))


class ObjectZoomLoss(nn.Module):
    """Implements the paper's log-power zoom objective."""

    def __init__(self, alpha: float = 10.0, beta: float = 3.0, epsilon: float = 2.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.epsilon = epsilon

    def forward(self, masks: torch.Tensor, sampling_grid: torch.Tensor) -> torch.Tensor:
        sampled = F.grid_sample(masks, sampling_grid, mode="bilinear", align_corners=False, padding_mode="zeros")
        sampled_sum = sampled.sum(dim=(2, 3))
        original_sum = masks.sum(dim=(2, 3)).clamp_min(1e-6)
        magnification = sampled_sum / original_sum
        loss = torch.clamp(torch.log((self.alpha + self.epsilon) / (magnification + self.epsilon)), min=0.0)
        return loss.pow(self.beta).mean()


class ZoomTransform(nn.Module):
    """Predicts offsets and converts them into a sampling grid."""

    def __init__(self, offset_net: nn.Module | None = None, resolution_divisor: int = 8) -> None:
        super().__init__()
        self.offset_net = offset_net or OffsetNet()
        self.resolution_divisor = resolution_divisor

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _, _, height, width = image.shape
        offsets_low = self.offset_net(image)
        offsets = F.interpolate(offsets_low, size=(height, width), mode="bilinear", align_corners=True)
        offsets = offsets.permute(0, 2, 3, 1)
        grid = torch.stack([offsets_to_sampling_grid(sample, (height, width)) for sample in offsets], dim=0)
        return offsets, grid
