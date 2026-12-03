"""MDP terms for the stair walker (perceptive velocity-command locomotion on procedural stairs)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, ObservationTermCfg, SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv
    from isaaclab.sensors import RayCaster


def feet_stumble(env: ManagerBasedEnv, sensor_cfg: SceneEntityCfg, ratio: float = 2.0, min_force: float = 5.0) -> torch.Tensor:
    """1 where a foot is pushed sideways harder than ``ratio`` times its vertical load (toe against a riser)."""
    sensor = env.scene.sensors[sensor_cfg.name]
    f = sensor.data.net_forces_w.torch[:, sensor_cfg.body_ids, :]
    horizontal = torch.linalg.norm(f[..., :2], dim=-1)
    return ((horizontal > ratio * f[..., 2].abs()) & (horizontal > min_force)).any(dim=1).float()


class height_scan_dr(ManagerTermBase):
    """Height scan [m] below the sensor (minus ``offset``), degraded like an estimated elevation map.

    Adds a per-episode height offset (std ``bias``), uniform per-point noise (``noise``), and drops
    a share ``dropout`` of the points each step, filled with the median of the rest.
    """

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self.bias = torch.zeros(env.num_envs, 1, device=env.device)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        std = float(self.cfg.params.get("bias", 0.0))
        self.bias[ids] = torch.randn_like(self.bias[ids]) * std

    def __call__(self, env: ManagerBasedEnv, sensor_cfg: SceneEntityCfg, offset: float = 0.5,
                 bias: float = 0.0, noise: float = 0.0, dropout: float = 0.0) -> torch.Tensor:
        sensor: RayCaster = env.scene.sensors[sensor_cfg.name]
        h = sensor.data.pos_w.torch[:, 2].unsqueeze(1) - sensor.data.ray_hits_w.torch[..., 2] - offset
        h = torch.nan_to_num(h, nan=0.0, posinf=1.0, neginf=-1.0) + self.bias
        if noise > 0.0:
            h = h + (torch.rand_like(h) * 2 - 1) * noise
        if dropout > 0.0:
            drop = torch.rand_like(h) < dropout
            h = torch.where(drop, h.median(dim=1, keepdim=True).values, h)
        return h.clamp(-1.0, 1.0)
