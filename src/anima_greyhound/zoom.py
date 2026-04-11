"""OffsetNet, zoom supervision, and the training-mode wrapper.

Paper references:
    - Section 3.2 (offset-based adaptive zoom)
    - Section 3.3 and equation 9 (object zoom loss)
    - Table 6 (truncated ResNet18 after layer 2 is the cost/quality sweet spot)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import resnet18

from .geometry import offsets_to_sampling_grid, sample_image


class OffsetNet(nn.Module):
    """Lightweight offset predictor with a zero-initialized output head.

    The backbone is the first two residual stages of ResNet18 (Table 6). We
    expose ``stride`` so that callers can match resolution expectations. The
    output head is initialized to zero so that the very first forward pass of
    a freshly built model leaves the uniform grid unchanged and training
    starts from the identity transform.
    """

    STRIDE: int = 8  # conv1+maxpool+layer1+layer2 = 2*2*1*2 = 8

    def __init__(self, pretrained: bool = False) -> None:
        super().__init__()
        backbone = resnet18(weights="DEFAULT" if pretrained else None)
        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
        )
        self.head = nn.Conv2d(
            128, 2, kernel_size=3, stride=1, padding=1, padding_mode="reflect"
        )
        nn.init.constant_(self.head.weight, 0.0)
        nn.init.constant_(self.head.bias, 0.0)

    @property
    def stride(self) -> int:
        return self.STRIDE

    def forward(self, image: torch.Tensor) -> torch.Tensor:  # (B, 2, H/8, W/8)
        return self.head(self.stem(image))


class ObjectZoomLoss(nn.Module):
    """Implements the paper's log-power zoom objective (equation 9)."""

    def __init__(
        self, alpha: float = 10.0, beta: float = 3.0, epsilon: float = 2.0
    ) -> None:
        super().__init__()
        if alpha <= 0 or beta <= 0 or epsilon < 0:
            raise ValueError("alpha and beta must be positive; epsilon non-negative")
        self.alpha = alpha
        self.beta = beta
        self.epsilon = epsilon

    def forward(
        self, masks: torch.Tensor, sampling_grid: torch.Tensor
    ) -> torch.Tensor:
        """Compute the zoom magnification loss.

        ``masks`` is a ``(B, 1, H, W)`` soft object mask. ``sampling_grid`` is
        the ``(B, H, W, 2)`` grid used to warp the input image. We measure how
        much mass each mask picks up in the zoomed frame compared to the
        original frame: ratios above ``alpha`` are free, ratios below are
        penalized through a log-power term.
        """

        if masks.dim() != 4:
            raise ValueError(f"masks must be rank 4, got rank {masks.dim()}")

        sampled = F.grid_sample(
            masks,
            sampling_grid,
            mode="bilinear",
            align_corners=False,
            padding_mode="zeros",
        )
        sampled_sum = sampled.sum(dim=(2, 3))
        original_sum = masks.sum(dim=(2, 3)).clamp_min(1e-6)
        magnification = sampled_sum / original_sum
        loss = torch.clamp(
            torch.log((self.alpha + self.epsilon) / (magnification + self.epsilon)),
            min=0.0,
        )
        return loss.pow(self.beta).mean()


@dataclass(slots=True)
class ZoomForwardOutput:
    """Bundle of everything emitted by a training-mode zoom forward pass."""

    zoomed_image: torch.Tensor
    sampling_grid: torch.Tensor
    offsets_dense: torch.Tensor
    offsets_low: torch.Tensor
    zoom_loss: torch.Tensor = field(default_factory=lambda: torch.tensor(0.0))


class ZoomTransform(nn.Module):
    """End-to-end zoom front-end: OffsetNet → grid → resample.

    In training mode this module can also compute the object zoom loss when
    soft object masks are provided.
    """

    def __init__(
        self,
        offset_net: OffsetNet | None = None,
        zoom_loss: ObjectZoomLoss | None = None,
    ) -> None:
        super().__init__()
        self.offset_net = offset_net or OffsetNet()
        self.zoom_loss = zoom_loss or ObjectZoomLoss()

    def _dense_offsets(
        self, image: torch.Tensor, offsets_low: torch.Tensor
    ) -> torch.Tensor:
        _, _, height, width = image.shape
        offsets = F.interpolate(
            offsets_low, size=(height, width), mode="bilinear", align_corners=True
        )
        return offsets.permute(0, 2, 3, 1)

    def forward(
        self,
        image: torch.Tensor,
        object_masks: torch.Tensor | None = None,
    ) -> ZoomForwardOutput:
        if image.dim() != 4:
            raise ValueError(f"image must be rank 4, got rank {image.dim()}")

        _, _, height, width = image.shape
        offsets_low = self.offset_net(image)
        offsets_dense = self._dense_offsets(image, offsets_low)
        grid = offsets_to_sampling_grid(offsets_dense, (height, width))
        zoomed_image = sample_image(image, grid)

        loss = torch.tensor(0.0, device=image.device, dtype=image.dtype)
        if object_masks is not None:
            if object_masks.dim() != 4:
                raise ValueError(
                    f"object_masks must be rank 4, got rank {object_masks.dim()}"
                )
            loss = self.zoom_loss(object_masks, grid)

        return ZoomForwardOutput(
            zoomed_image=zoomed_image,
            sampling_grid=grid,
            offsets_dense=offsets_dense,
            offsets_low=offsets_low,
            zoom_loss=loss,
        )
