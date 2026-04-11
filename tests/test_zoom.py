import torch

from anima_greyhound.zoom import ObjectZoomLoss, OffsetNet, ZoomTransform


def _dummy_image(batch: int = 1, size: int = 64) -> torch.Tensor:
    return torch.randn(batch, 3, size, size)


def test_offset_net_output_stride_and_channels():
    net = OffsetNet()
    out = net(_dummy_image())
    assert out.shape[1] == 2
    assert out.shape[2] == 64 // net.stride
    assert out.shape[3] == 64 // net.stride


def test_offset_net_starts_from_identity():
    """Zero-initialized head means the grid should equal the uniform grid."""
    transform = ZoomTransform()
    image = _dummy_image()
    out = transform(image)
    assert out.offsets_dense.abs().max().item() == 0.0


def test_zoom_forward_is_differentiable():
    transform = ZoomTransform()
    image = _dummy_image()
    image.requires_grad_(True)
    out = transform(image)
    loss = out.zoomed_image.mean()
    loss.backward()
    assert image.grad is not None
    assert torch.isfinite(image.grad).all()


def test_object_zoom_loss_is_non_negative():
    transform = ZoomTransform()
    image = _dummy_image()
    masks = torch.zeros(1, 1, 64, 64)
    masks[:, :, 28:36, 28:36] = 1.0
    out = transform(image, object_masks=masks)
    assert float(out.zoom_loss) >= 0.0


def test_zoom_loss_rank_guard():
    loss_fn = ObjectZoomLoss()
    grid = torch.zeros(1, 64, 64, 2)
    try:
        loss_fn(torch.zeros(64, 64), grid)
    except ValueError:
        return
    raise AssertionError("ObjectZoomLoss must reject rank-2 masks")
