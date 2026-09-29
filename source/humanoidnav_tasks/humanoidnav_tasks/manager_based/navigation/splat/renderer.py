"""Batched RGB rendering of a gaussian-splat scene with gsplat.

One copy of the scene lives on the GPU; every environment's camera renders
from it in a single batched call. This is what makes RGB observations cheap
enough for many parallel robots, and it needs no RTX camera in the stage.

Frames:
    Camera poses come in world frame with the Isaac body convention
    (x forward, y left, z up). They are converted to the OpenCV convention
    (x right, y down, z forward) that gsplat expects.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

# body (x fwd, y left, z up) -> OpenCV (x right, y down, z fwd)
_CV_FROM_BODY = torch.tensor([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])


def quat_to_rotmat_wxyz(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], dim=-1).reshape(q.shape[:-1] + (3, 3))


@dataclass
class CameraSpec:
    width: int = 224
    height: int = 126
    hfov_deg: float = 90.0
    # Gaussians closer than this would cover the whole image and blow up the
    # tile-intersection buffers when a robot presses against a rack.
    near: float = 0.15
    far: float = 30.0

    def intrinsics(self, device) -> torch.Tensor:
        fx = 0.5 * self.width / math.tan(math.radians(self.hfov_deg) / 2)
        return torch.tensor(
            [[fx, 0.0, self.width / 2], [0.0, fx, self.height / 2], [0.0, 0.0, 1.0]], device=device
        )


class GaussianSplatRenderer:
    """Render ``gaussians.pt`` written by ``scripts/splat/prepare_scene.py``."""

    def __init__(
        self,
        path: str,
        camera: CameraSpec,
        device: str | torch.device = "cuda",
        sh_degree: int = 0,
        chunk: int = 16,
        radius_clip: float = 0.0,
        max_gaussians: int | None = 2_000_000,
    ):
        """
        Args:
            max_gaussians: keep only this many gaussians, ranked by
                opacity x footprint area. Projection cost grows with
                gaussians x cameras; at robot-camera resolution the top 2M
                of the 12M Linden gaussians are visually indistinguishable
                from the full set, and 1M starts to leave holes in the floor.
        """
        data = torch.load(path, map_location="cpu", weights_only=True)
        scales = data["log_scales"].exp()
        if max_gaussians is not None and max_gaussians < scales.shape[0]:
            importance = data["opacities"] * scales.prod(1).pow(2.0 / 3.0)
            keep = torch.topk(importance, max_gaussians).indices
        else:
            keep = torch.arange(scales.shape[0])
        self.device = torch.device(device)
        self.camera = camera
        self.chunk = chunk
        self.radius_clip = radius_clip
        self.sh_degree = sh_degree
        self.means = data["means"][keep].to(self.device)
        self.quats = data["quats"][keep].to(self.device)
        self.scales = scales[keep].to(self.device)
        self.opacities = data["opacities"][keep].to(self.device)
        sh0 = data["sh0"][keep]
        if sh_degree > 0:
            n_rest = (sh_degree + 1) ** 2 - 1
            shN = data["shN"][keep].float().reshape(-1, 15, 3)[:, :n_rest]
            self.colors = torch.cat([sh0.unsqueeze(1), shN], dim=1).to(self.device)
        else:
            # Degree 0 is view-independent: bake it to RGB so gsplat skips
            # the per-camera SH pass (saves time and a lot of memory).
            self.colors = (0.5 + 0.28209479 * sh0).clamp(0.0, 1.0).to(self.device)
            self.sh_degree = None
        del data
        self.K = camera.intrinsics(self.device)
        self._cv_from_body = _CV_FROM_BODY.to(self.device)

    @property
    def num_gaussians(self) -> int:
        return self.means.shape[0]

    def viewmats(self, cam_pos_w: torch.Tensor, cam_rot_w: torch.Tensor) -> torch.Tensor:
        """World->camera (OpenCV) 4x4 matrices from body-convention camera poses.

        ``cam_rot_w`` is the (B, 3, 3) camera-body -> world rotation.
        """
        R_wb = cam_rot_w
        R_cw = self._cv_from_body @ R_wb.transpose(-1, -2)         # world -> cv
        t = -(R_cw @ cam_pos_w.unsqueeze(-1)).squeeze(-1)
        V = torch.zeros(cam_pos_w.shape[0], 4, 4, device=self.device)
        V[:, :3, :3] = R_cw
        V[:, :3, 3] = t
        V[:, 3, 3] = 1.0
        return V

    @torch.no_grad()
    def render(
        self, cam_pos_w: torch.Tensor, cam_rot_w: torch.Tensor, with_depth: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Returns RGB ``(B, H, W, 3)`` in [0, 1] and, optionally, expected depth ``(B, H, W)``."""
        from gsplat import rasterization

        cam = self.camera
        V = self.viewmats(cam_pos_w.float(), cam_rot_w.float())
        rgbs, depths = [], []
        for s in range(0, V.shape[0], self.chunk):
            v = V[s : s + self.chunk]
            out, _, _ = rasterization(
                self.means, self.quats, self.scales, self.opacities, self.colors,
                v, self.K.expand(v.shape[0], 3, 3), cam.width, cam.height,
                near_plane=cam.near, far_plane=cam.far,
                sh_degree=self.sh_degree, packed=True,
                radius_clip=self.radius_clip,
                render_mode="RGB+ED" if with_depth else "RGB",
            )
            rgbs.append(out[..., :3])
            if with_depth:
                depths.append(out[..., 3])
        rgb = torch.cat(rgbs).clamp_(0.0, 1.0)
        return rgb, (torch.cat(depths) if with_depth else None)
