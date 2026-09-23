"""Body-frame range observations from the room ray caster.

The high-level navigator does not see RGB. It sees a horizontal fan of
distances to the table and walls, which is the signal it needs to walk
around an obstacle instead of into it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.sensors.ray_caster import MultiMeshRayCaster


def _ray_distances(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, max_distance: float) -> torch.Tensor:
    """Distance along each ray, with misses reported as ``max_distance``."""
    sensor: MultiMeshRayCaster = env.scene.sensors[sensor_cfg.name]
    hits = sensor.data.ray_hits_w.torch
    origin = sensor.data.pos_w.torch.unsqueeze(1)
    distance = torch.linalg.norm(hits - origin, dim=-1)
    distance = torch.where(torch.isfinite(distance), distance, torch.full_like(distance, max_distance))
    return distance.clamp(0.0, max_distance)


def forward_range(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    max_distance: float = 4.0,
) -> torch.Tensor:
    """Normalized range in ``[0, 1]``. ``1`` is clear, ``0`` is a hit at the sensor."""
    return _ray_distances(env, sensor_cfg, max_distance) / max_distance


def obstacle_proximity(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    margin: float = 0.35,
    max_distance: float = 4.0,
) -> torch.Tensor:
    """How far the nearest return sits inside ``margin`` [m]. Zero when the path is clear."""
    distance = _ray_distances(env, sensor_cfg, max_distance)
    return torch.relu(margin - distance.min(dim=-1).values)
