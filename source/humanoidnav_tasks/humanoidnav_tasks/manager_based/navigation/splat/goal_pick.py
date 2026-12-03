"""Goals picked on the robot's camera image: pixel -> floor point, and world points -> pixels.

Only the camera pose (calibrated extrinsics + odometry) and intrinsics are used, no depth, so the
same code serves the real robot: the operator clicks the floor where the robot should go.
"""

from __future__ import annotations

import torch


def pixel_to_floor(u: float, v: float, viewmat: torch.Tensor, K: torch.Tensor, floor_z: float = 0.0,
                   max_range: float = 25.0) -> torch.Tensor | None:
    """World (x, y) where the ray through pixel (u, v) meets the floor; None above the horizon.

    ``viewmat`` (4, 4) world -> OpenCV camera, ``K`` (3, 3).
    """
    R, t = viewmat[:3, :3], viewmat[:3, 3]
    centre = -R.T @ t
    ray = R.T @ torch.tensor([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0], device=R.device)
    if ray[2] >= -1e-6:
        return None
    s = (floor_z - centre[2]) / ray[2]
    p = centre + s * ray
    if torch.linalg.norm(p[:2] - centre[:2]) > max_range:
        return None
    return p[:2]


def world_to_pixel(points_w: torch.Tensor, viewmat: torch.Tensor, K: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pixels (N, 2) of world points (N, 3) and a mask of the ones in front of the camera."""
    pc = points_w @ viewmat[:3, :3].T + viewmat[:3, 3]
    z = pc[:, 2]
    uv = torch.stack([K[0, 0] * pc[:, 0] / z.clamp_min(1e-3) + K[0, 2],
                      K[1, 1] * pc[:, 1] / z.clamp_min(1e-3) + K[1, 2]], dim=-1)
    return uv, z > 0.05
