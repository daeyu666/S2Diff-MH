"""Shared explicit LR-grid inverse registration for Table X training/testing."""
import math
import torch
import torch.nn.functional as F


def _grid_from_xy(x: torch.Tensor, y: torch.Tensor, height: int, width: int):
    gx = 2.0 * x / max(width - 1, 1) - 1.0
    gy = 2.0 * y / max(height - 1, 1) - 1.0
    return torch.stack((gx, gy), dim=-1)


def inverse_register_lr(
    observed_lr: torch.Tensor,
    rigid_hr: torch.Tensor,
    local_hr: torch.Tensor,
    *,
    scale_ratio: int,
    iterations: int,
    tolerance: float,
    valid_margin_lr: int,
    residual_tolerance: float,
):
    """Resample observed LR-HSI into the reference MSI grid using phi^{-1}.

    Geometry is converted from HR pixels to LR pixels. The inverse map solves
    p + u(p) = R^{-1}(q-c-d)+c by fixed-point iteration. This is explicit
    post-acquisition registration; it is intentionally distinct from the
    deformation-aware acquisition operator used by the proposed method.
    """
    if observed_lr.ndim != 4 or rigid_hr.ndim != 2 or rigid_hr.shape[1] != 3:
        raise ValueError("Invalid observed LR-HSI or rigid geometry shape")
    b, _, h, w = observed_lr.shape
    # Area-averaged LR pixel i is centered at HR coordinate
    # scale_ratio*i + (scale_ratio-1)/2. align_corners=False uses exactly
    # this half-pixel center mapping when downscaling by an integer factor.
    local_lr = F.interpolate(
        local_hr, size=(h, w), mode="bilinear", align_corners=False
    ) / float(scale_ratio)
    dx = rigid_hr[:, 0] / float(scale_ratio)
    dy = rigid_hr[:, 1] / float(scale_ratio)
    angle = rigid_hr[:, 2] * (math.pi / 180.0)
    cos_a = torch.cos(angle).view(b, 1, 1)
    sin_a = torch.sin(angle).view(b, 1, 1)

    yy, xx = torch.meshgrid(
        torch.arange(h, device=observed_lr.device, dtype=observed_lr.dtype),
        torch.arange(w, device=observed_lr.device, dtype=observed_lr.dtype),
        indexing="ij",
    )
    qx = xx.unsqueeze(0).expand(b, -1, -1)
    qy = yy.unsqueeze(0).expand(b, -1, -1)
    cx, cy = (w - 1.0) / 2.0, (h - 1.0) / 2.0

    qx0 = qx - cx - dx.view(b, 1, 1)
    qy0 = qy - cy - dy.view(b, 1, 1)
    rx = cos_a * qx0 + sin_a * qy0 + cx
    ry = -sin_a * qx0 + cos_a * qy0 + cy

    px, py = rx.clone(), ry.clone()
    last_delta = float("inf")
    iterations_used = 0
    for iteration in range(int(iterations)):
        iterations_used = iteration + 1
        grid = _grid_from_xy(px, py, h, w)
        sampled_local = F.grid_sample(
            local_lr, grid, mode="bilinear", padding_mode="border", align_corners=True
        )
        next_px = rx - sampled_local[:, 0]
        next_py = ry - sampled_local[:, 1]
        last_delta = float(torch.maximum(
            (next_px - px).abs().amax(), (next_py - py).abs().amax()
        ).item())
        px, py = next_px, next_py
        if last_delta <= tolerance:
            break

    inverse_grid = _grid_from_xy(px, py, h, w)
    sampled_local = F.grid_sample(
        local_lr, inverse_grid, mode="bilinear", padding_mode="border", align_corners=True
    )
    ux = px + sampled_local[:, 0] - cx
    uy = py + sampled_local[:, 1] - cy
    phi_x = cos_a * ux - sin_a * uy + cx + dx.view(b, 1, 1)
    phi_y = sin_a * ux + cos_a * uy + cy + dy.view(b, 1, 1)
    inverse_residual = torch.sqrt((phi_x - qx).square() + (phi_y - qy).square())

    margin = int(valid_margin_lr)
    valid = (
        (px >= margin) & (px <= (w - 1 - margin)) &
        (py >= margin) & (py <= (h - 1 - margin)) &
        (inverse_residual <= float(residual_tolerance))
    )
    registered_lr = F.grid_sample(
        observed_lr, inverse_grid, mode="bilinear",
        padding_mode="border", align_corners=True
    )
    diagnostics = {
        "inverse_iterations_used": int(iterations_used),
        "inverse_fixed_point_last_delta_px": last_delta,
        "inverse_residual_mean_lr_px": float(inverse_residual.mean().item()),
        "inverse_residual_p95_lr_px": float(torch.quantile(inverse_residual.flatten(), 0.95).item()),
        "valid_lr_fraction": float(valid.float().mean().item()),
    }
    return registered_lr, valid.unsqueeze(1), diagnostics


