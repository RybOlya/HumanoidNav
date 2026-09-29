"""MDP terms for local navigation inside a reconstructed (splat) scene.

Follows the Flexion / Niantic Spatial recipe: every robot spawns at a free
pose of the reconstruction, gets a nearby goal in its own frame, sees the
scene through an onboard RGB camera rendered from the gaussian splat, and
outputs a velocity command for a frozen walker. Reaching the goal is
rewarded; collisions and falls end the episode with a penalty.

All environments share one copy of the scene (global prims), so env origins
are ignored and poses are written in world frame.
"""

from __future__ import annotations

import contextlib
import math
import os
import time
from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

import numpy as np
import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import CommandTerm, CommandTermCfg, ManagerTermBase, ObservationTermCfg, SceneEntityCfg
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.markers.config import RED_ARROW_X_MARKER_CFG
from isaaclab.utils.configclass import configclass

from ..splat.augment import photometric, random_gain
from ..splat.encoder import FrozenDinoEncoder, pca_file
from ..splat.obstacles import SLOT_HALF_EXTENTS, composite, random_style, ray_boxes
from ..splat.renderer import CameraSpec, GaussianSplatRenderer

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.sensors.ray_caster import MultiMeshRayCaster


# ---------------------------------------------------------------------------
# Navmap + geodesic distance fields
# ---------------------------------------------------------------------------

class NavMap:
    """Free-space grid of the scene plus geodesic distance fields to goal candidates.

    Distances are shortest 8-connected paths on a 0.1 m grid through cells
    the robot can physically occupy, so progress rewards and the privileged
    critic signal follow the aisle instead of cutting through racks.
    """

    _cache: dict[tuple, NavMap] = {}

    @classmethod
    def get(cls, scene_dir: str, device) -> NavMap:
        key = (os.path.abspath(scene_dir), str(device))
        if key not in cls._cache:
            cls._cache[key] = cls(scene_dir, device)
        return cls._cache[key]

    def __init__(self, scene_dir: str, device):
        path = os.path.join(scene_dir, "navfields.npz")
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} missing: run scripts/splat/prepare_scene.py (or --only_navfields)")
        d = np.load(path)
        self.device = torch.device(device)

        def t(x, dtype=None):
            return torch.as_tensor(np.asarray(x), device=self.device, dtype=dtype)

        self.origin = t(d["origin"], torch.float32)
        self.res = float(d["res"])
        self.shape = tuple(d["free"].shape)
        self.free = t(d["free"])
        self.clearance = t(d["clearance"])
        # Cells outside the walkable set read the value of the nearest walkable cell.
        self.nearest_i = t(d["nearest_i"], torch.long)
        self.nearest_j = t(d["nearest_j"], torch.long)
        self.fields = t(d["fields"])                                     # (G, H, W) in cells
        self.walk = self.fields[0] < 999.0                               # connected walkable cells
        self.goal_cells = t(d["goal_cells"], torch.long)
        self.goal_xy = self.cell_to_xy(self.goal_cells)
        self.spawn_cells = self.free.nonzero()
        self.spawn_xy = self.cell_to_xy(self.spawn_cells)

    # -- coordinate helpers -------------------------------------------------
    def cell_to_xy(self, cells: torch.Tensor) -> torch.Tensor:
        return self.origin + (cells.float() + 0.5) * self.res

    def xy_to_cell(self, xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ij = torch.floor((xy - self.origin) / self.res).long()
        i = ij[..., 0].clamp(0, self.shape[0] - 1)
        j = ij[..., 1].clamp(0, self.shape[1] - 1)
        return self.nearest_i[i, j], self.nearest_j[i, j]

    def geodesic(self, goal_ids: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
        """Geodesic distance [m] from ``xy`` (..., 2) to goal candidate ``goal_ids`` (...)."""
        i, j = self.xy_to_cell(xy)
        return self.fields[goal_ids, i, j] * self.res

    def geodesic_direction(self, goal_ids: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
        """Unit world-frame direction of steepest geodesic descent at ``xy``."""
        i, j = self.xy_to_cell(xy)
        return self.descent_direction(lambda ii, jj: self.fields[goal_ids, ii, jj], i, j)

    def descent_direction(self, lookup, i: torch.Tensor, j: torch.Tensor) -> torch.Tensor:
        """Unit direction towards the lowest 8-neighbour of cells ``(i, j)`` in the field read by ``lookup(i, j)``."""
        H, W = self.shape
        best = lookup(i, j)
        direction = torch.zeros(i.shape + (2,), device=self.device)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di == 0 and dj == 0:
                    continue
                ii, jj = (i + di).clamp(0, H - 1), (j + dj).clamp(0, W - 1)
                val = lookup(ii, jj)
                better = val < best
                best = torch.where(better, val, best)
                d = torch.tensor([di, dj], device=self.device, dtype=torch.float32) / math.hypot(di, dj)
                direction = torch.where(better.unsqueeze(-1), d.expand_as(direction), direction)
        return direction

    def fields_with_boxes(self, goal_ids: torch.Tensor, box_dist: torch.Tensor, blocked: float, soft: float,
                          soft_cost: float, max_iters: int = 600) -> torch.Tensor:
        """Geodesic fields (b, H, W) in cells to ``goal_ids`` (b,) around inserted boxes.

        ``box_dist`` (b, H, W) is each cell's distance to the nearest box footprint [m]. Cells closer than
        ``blocked`` are impassable, cells closer than ``soft`` cost up to ``1 + soft_cost`` times more, so
        the route keeps a margin. Blocked cells take the value of the free cells around them, and cells cut
        off by the boxes fall back to the scan-only field.
        """
        H, W = self.shape
        b = goal_ids.shape[0]
        inf = torch.tensor(float("inf"), device=self.device)
        ramp = ((soft - box_dist) / max(soft - blocked, 1e-6)).clamp(0.0, 1.0)
        cost = torch.where(self.walk & (box_dist >= blocked), 1.0 + soft_cost * ramp, inf)
        d = torch.full((b, H, W), float("inf"), device=self.device)
        gc = self.goal_cells[goal_ids]
        d[torch.arange(b, device=self.device), gc[:, 0], gc[:, 1]] = 0.0
        diag = math.sqrt(2.0)

        def neighbours(x):
            p = torch.nn.functional.pad(x, (1, 1, 1, 1), value=float("inf"))
            straight = torch.minimum(torch.minimum(p[:, :-2, 1:-1], p[:, 2:, 1:-1]),
                                     torch.minimum(p[:, 1:-1, :-2], p[:, 1:-1, 2:]))
            diagonal = torch.minimum(torch.minimum(p[:, :-2, :-2], p[:, :-2, 2:]),
                                     torch.minimum(p[:, 2:, :-2], p[:, 2:, 2:]))
            return straight, diagonal

        for it in range(max_iters):
            s, g = neighbours(d)
            new = torch.minimum(d, torch.minimum(s + cost, g + diag * cost))
            if it % 25 == 24 and torch.equal(new, d):
                break
            d = new
        # blocked cells: continue the field into the boxes so the value never drops next to a box
        inside = self.walk & ~torch.isfinite(cost)
        for _ in range(int(math.ceil(blocked / self.res)) + 2):
            s, g = neighbours(d)
            d = torch.where(inside & ~torch.isfinite(d), torch.minimum(s + 1.0, g + diag), d)
        static = self.fields[goal_ids]
        return torch.where(torch.isfinite(d), d, static + 100.0)


def _box_local(p: torch.Tensor, xy: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """World points ``p`` (..., 1, 2) -> xy in each box frame (..., K, 2) for boxes (b, K) at ``xy``, ``yaw``."""
    d = p - xy.unsqueeze(1)
    c, s = torch.cos(yaw).unsqueeze(1), torch.sin(yaw).unsqueeze(1)
    return torch.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]], dim=-1)


# ---------------------------------------------------------------------------
# Goal command (also places the robot and the unscanned obstacles)
# ---------------------------------------------------------------------------

class SceneGoalCommand(CommandTerm):
    """Samples a (spawn, goal) pair per episode with geodesic distance in range.

    The spawn is written to the robot here rather than in an event so the
    pair can be sampled jointly. The command is the goal in the robot's yaw
    frame: ``(dx, dy, distance)``.
    """

    cfg: SceneGoalCommandCfg

    def __init__(self, cfg: SceneGoalCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.robot: Articulation = env.scene[cfg.asset_name]
        self.nav = NavMap.get(cfg.scene_dir, self.device)
        self.goal_ids = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.pos_command_w = torch.zeros(self.num_envs, 3, device=self.device)
        self.pos_command_b = torch.zeros(self.num_envs, 3, device=self.device)
        self.last_geodesic = torch.zeros(self.num_envs, device=self.device)
        self.start_geodesic = torch.ones(self.num_envs, device=self.device)
        self.metrics["error_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["geodesic"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["progress_frac"] = torch.zeros(self.num_envs, device=self.device)
        # fixed evaluation pairs: (spawn_xy, spawn_yaw, goal_id) rows, consumed in order
        self.eval_pairs: torch.Tensor | None = None
        self.eval_obstacles: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self.eval_rows = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)
        self._eval_cursor = 0

        # unscanned obstacles: kinematic boxes "box_0".."box_{K-1}" in the scene, parked below the floor when inactive
        self.boxes = [env.scene[name] for name in cfg.box_names if name in env.scene.keys()]
        K = len(self.boxes)
        self.box_half = torch.tensor(SLOT_HALF_EXTENTS[:K], device=self.device).view(K, 3)
        self.box_xy = torch.zeros(self.num_envs, K, 2, device=self.device)
        self.box_yaw = torch.zeros(self.num_envs, K, device=self.device)
        self.box_active = torch.zeros(self.num_envs, K, dtype=torch.bool, device=self.device)
        self.box_pattern = torch.zeros(self.num_envs, K, dtype=torch.long, device=self.device)
        self.box_color = torch.zeros(self.num_envs, K, 3, device=self.device)
        self.box_seed = torch.zeros(self.num_envs, K, device=self.device)
        H, W = self.nav.shape
        ii, jj = torch.meshgrid(torch.arange(H, device=self.device), torch.arange(W, device=self.device), indexing="ij")
        self._cell_xy = self.nav.cell_to_xy(torch.stack([ii, jj], dim=-1).view(-1, 2))
        self.metrics["obstacles"] = torch.zeros(self.num_envs, device=self.device)
        # per-env route field (cells): the scan-only field, or the one around this episode's boxes
        self.route_field = self.nav.fields[self.goal_ids].clone()
        self._env_ar = torch.arange(self.num_envs, device=self.device)

    def __str__(self) -> str:
        return f"SceneGoalCommand: {self.nav.goal_cells.shape[0]} goal candidates, range {self.cfg.goal_dist_range} m"

    @property
    def command(self) -> torch.Tensor:
        return self.pos_command_b

    # ------------------------------------------------------------------
    def sample_pairs(self, n: int, generator: torch.Generator | None = None):
        """Returns spawn_xy (n, 2), yaw (n,), goal_ids (n,)."""
        nav = self.nav
        lo, hi = self.cfg.goal_dist_range
        k = 64
        g = torch.randint(0, nav.goal_cells.shape[0], (n,), device=self.device, generator=generator)
        s = torch.randint(0, nav.spawn_cells.shape[0], (n, k), device=self.device, generator=generator)
        xy = nav.spawn_xy[s]
        d = nav.geodesic(g.unsqueeze(1).expand(n, k), xy)
        ok = (d >= lo) & (d <= hi)
        # first valid candidate; otherwise the one closest to the range centre
        score = torch.where(ok, torch.arange(k, device=self.device).float(), 1e4 + (d - 0.5 * (lo + hi)).abs())
        pick = score.argmin(dim=1)
        spawn_xy = xy[torch.arange(n, device=self.device), pick]
        spawn_xy = spawn_xy + (torch.rand(n, 2, device=self.device, generator=generator) - 0.5) * nav.res
        yaw = (torch.rand(n, device=self.device, generator=generator) * 2 - 1) * math.pi
        return spawn_xy, yaw, g

    # ------------------------------------------------------------------
    def trace_path(self, spawn_xy: torch.Tensor, goal_ids: torch.Tensor, step: float = 0.1) -> torch.Tensor:
        """Greedy geodesic descent from ``spawn_xy`` (n, 2): the shortest route as (n, S, 2) points ``step`` apart."""
        steps = int(self.cfg.goal_dist_range[1] * 1.6 / step) + 2
        p, pts = spawn_xy.clone(), [spawn_xy]
        for _ in range(steps):
            p = p + step * self.nav.geodesic_direction(goal_ids, p)
            pts.append(p)
        return torch.stack(pts, dim=1)

    def sample_obstacles(self, spawn_xy: torch.Tensor, goal_ids: torch.Tensor, generator: torch.Generator | None = None):
        """Boxes on and next to the shortest route, never closing it off.

        Slots 0-1 (pallet, carton stack) sit close to the route so it must be
        left; slots 2-3 (crate, pole) are scattered further out. Each slot is
        active with probability ``cfg.obstacle_prob``. Returns xy (n, K, 2), yaw (n, K), active (n, K).
        """
        n, K, dev = spawn_xy.shape[0], len(self.boxes), self.device

        def r(*shape):
            return torch.rand(*shape, device=dev, generator=generator)

        active = r(n, K) < self.cfg.obstacle_prob
        path = self.trace_path(spawn_xy, goal_ids)
        S = path.shape[1]
        L = self.nav.geodesic(goal_ids, spawn_xy)
        lo, end = 1.3, 1.0                                   # keep clear of the spawn and the goal
        active &= (L > lo + end + 0.2).unsqueeze(1)
        s = lo + r(n, K) * (L - lo - end).clamp_min(0.0).unsqueeze(1)
        idx = (s / 0.1).long().clamp(1, S - 2)
        ar = torch.arange(n, device=dev).unsqueeze(1)
        pt = path[ar, idx]
        tangent = path[ar, idx + 1] - path[ar, idx - 1]
        tangent = tangent / tangent.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        normal = torch.stack([-tangent[..., 1], tangent[..., 0]], dim=-1)
        lateral = torch.tensor([0.5, 0.4, 1.2, 1.0], device=dev)[:K]
        xy = pt + ((2 * r(n, K) - 1) * lateral).unsqueeze(-1) * normal
        yaw = torch.atan2(tangent[..., 1], tangent[..., 0]) + (2 * r(n, K) - 1) * 0.3
        yaw[:, 3:] = (2 * r(n, max(0, K - 3)) - 1) * math.pi
        # the footprint must not dig into the scanned racks
        ij = torch.floor((xy - self.nav.origin) / self.nav.res).long()
        i, j = ij[..., 0].clamp(0, self.nav.shape[0] - 1), ij[..., 1].clamp(0, self.nav.shape[1] - 1)
        active &= self.nav.clearance[i, j] >= self.box_half[:, :2].min(dim=1).values + 0.05
        # if the boxes close the route: drop the pallet, then all boxes of that episode
        ok = self._goal_reachable(spawn_xy, goal_ids, xy, yaw, active)
        if not bool(ok.all()):
            active[~ok, 0] = False
            ok = self._goal_reachable(spawn_xy, goal_ids, xy, yaw, active)
            active[~ok] = False
        return xy, yaw, active

    def _goal_reachable(self, spawn_xy, goal_ids, xy, yaw, active, robot_radius: float = 0.4, chunk: int = 32):
        """Flood fill on the walkable grid with boxes inflated by the robot radius."""
        nav, (H, W) = self.nav, self.nav.shape
        out = torch.ones(spawn_xy.shape[0], dtype=torch.bool, device=self.device)
        for s in range(0, spawn_xy.shape[0], chunk):
            sl = slice(s, s + chunk)
            if not bool(active[sl].any()):
                continue
            q = _box_local(self._cell_xy.unsqueeze(0).unsqueeze(2), xy[sl], yaw[sl])           # (b, HW, K, 2)
            inside = ((q.abs() <= self.box_half[:, :2] + robot_radius).all(dim=-1) & active[sl].unsqueeze(1)).any(-1)
            passable = (nav.free.view(1, -1) & ~inside).float().view(-1, 1, H, W)
            b = passable.shape[0]
            si, sj = nav.xy_to_cell(spawn_xy[sl])
            gc = nav.goal_cells[goal_ids[sl]]
            reach = torch.zeros_like(passable)
            reach[torch.arange(b), 0, si, sj] = 1.0
            reach = reach * passable
            for it in range(400):
                reach = torch.nn.functional.max_pool2d(reach, 3, stride=1, padding=1) * passable
                if it % 25 == 24:
                    got = reach[torch.arange(b), 0, gc[:, 0], gc[:, 1]] > 0
                    if bool(got.all()):
                        break
            out[sl] = reach[torch.arange(b), 0, gc[:, 0], gc[:, 1]] > 0
        return out

    def _box_distance(self, xy, yaw, active) -> torch.Tensor:
        """Distance [m] of every grid cell to the nearest active box footprint, (b, H, W)."""
        H, W = self.nav.shape
        q = _box_local(self._cell_xy.unsqueeze(0).unsqueeze(2), xy, yaw)                  # (b, HW, K, 2)
        out = torch.linalg.norm((q.abs() - self.box_half[:, :2]).clamp_min(0.0), dim=-1)
        out = torch.where(active.unsqueeze(1), out, torch.full_like(out, 1e3))
        return out.min(dim=-1).values.view(-1, H, W)

    def _update_route_fields(self, env_ids: torch.Tensor, goal, xy, yaw, active, chunk: int = 32) -> None:
        self.route_field[env_ids] = self.nav.fields[goal]
        if not self.cfg.route_around_boxes or not self.boxes:
            return
        has = active.any(dim=1)
        idx = has.nonzero().flatten()
        for s in range(0, len(idx), chunk):
            sl = idx[s : s + chunk]
            dist = self._box_distance(xy[sl], yaw[sl], active[sl])
            self.route_field[env_ids[sl]] = self.nav.fields_with_boxes(
                goal[sl], dist, blocked=self.cfg.route_box_blocked, soft=self.cfg.route_box_soft,
                soft_cost=self.cfg.route_box_soft_cost,
            )

    def route_geodesic(self, xy: torch.Tensor | None = None) -> torch.Tensor:
        """Walking distance [m] to the goal around this episode's boxes, per env."""
        xy = self.robot.data.root_pos_w.torch[:, :2] if xy is None else xy
        i, j = self.nav.xy_to_cell(xy)
        return self.route_field[self._env_ar, i, j] * self.nav.res

    def route_direction(self) -> torch.Tensor:
        i, j = self.nav.xy_to_cell(self.robot.data.root_pos_w.torch[:, :2])
        return self.nav.descent_direction(lambda ii, jj: self.route_field[self._env_ar, ii, jj], i, j)

    def _place_boxes(self, env_ids: torch.Tensor, xy, yaw, active) -> None:
        n, K = len(env_ids), len(self.boxes)
        self.box_xy[env_ids], self.box_yaw[env_ids], self.box_active[env_ids] = xy, yaw, active
        pattern, color, seed = random_style(n, K, self.device)
        self.box_pattern[env_ids], self.box_color[env_ids], self.box_seed[env_ids] = pattern, color, seed
        self.metrics["obstacles"][env_ids] = active.float().sum(1)
        z = torch.zeros_like(yaw[:, 0])
        for k, box in enumerate(self.boxes):
            pose = torch.zeros(n, 7, device=self.device)
            pose[:, :2] = xy[:, k]
            pose[:, 2] = torch.where(active[:, k], self.box_half[k, 2], torch.full_like(z, -10.0))
            pose[:, 3:7] = math_utils.quat_from_euler_xyz(z, z, yaw[:, k])
            box.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)

    def _resample_command(self, env_ids: Sequence[int]):
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        n = len(env_ids)
        if n == 0:
            return
        if self.eval_pairs is not None:
            rows = torch.arange(self._eval_cursor, self._eval_cursor + n, device=self.device)
            self._eval_cursor += n
            self.eval_rows[env_ids] = rows
            pairs = self.eval_pairs[rows % self.eval_pairs.shape[0]]
            spawn_xy, yaw, goal = pairs[:, :2], pairs[:, 2], pairs[:, 3].long()
        else:
            spawn_xy, yaw, goal = self.sample_pairs(n)
        self.goal_ids[env_ids] = goal
        self.pos_command_w[env_ids, :2] = self.nav.goal_xy[goal]
        self.pos_command_w[env_ids, 2] = 0.0

        # place the robot (world frame; env origins are not used in a shared scene)
        default = self.robot.data.default_root_pose.torch[env_ids].clone()
        default[:, 0:2] = spawn_xy
        quat = math_utils.quat_from_euler_xyz(torch.zeros_like(yaw), torch.zeros_like(yaw), yaw)
        default[:, 3:7] = quat
        self.robot.write_root_pose_to_sim_index(root_pose=default, env_ids=env_ids)
        self.robot.write_root_velocity_to_sim_index(
            root_velocity=torch.zeros(n, 6, device=self.device), env_ids=env_ids
        )
        if self.boxes:
            if self.eval_pairs is not None and self.eval_obstacles is not None:
                r = rows % self.eval_pairs.shape[0]
                bxy, byaw, bact = (x[r] for x in self.eval_obstacles)
            else:
                bxy, byaw, bact = self.sample_obstacles(spawn_xy, goal)
            self._place_boxes(env_ids, bxy, byaw, bact)
            self._update_route_fields(env_ids, goal, bxy, byaw, bact)
        else:
            self.route_field[env_ids] = self.nav.fields[goal]

        i, j = self.nav.xy_to_cell(spawn_xy)
        d0 = self.route_field[env_ids, i, j] * self.nav.res
        self.last_geodesic[env_ids] = d0
        self.start_geodesic[env_ids] = d0.clamp_min(0.1)

    def _update_command(self):
        target = self.pos_command_w - self.robot.data.root_pos_w.torch[:, :3]
        target[:, 2] = 0.0
        local = math_utils.quat_apply_inverse(math_utils.yaw_quat(self.robot.data.root_quat_w.torch), target)
        self.pos_command_b[:, :2] = local[:, :2]
        self.pos_command_b[:, 2] = torch.linalg.norm(local[:, :2], dim=1)

    def _update_metrics(self):
        xy = self.robot.data.root_pos_w.torch[:, :2]
        self.metrics["error_pos"] = torch.linalg.norm(self.pos_command_w[:, :2] - xy, dim=1)
        geo = self.route_geodesic(xy)
        self.metrics["geodesic"] = geo
        self.metrics["progress_frac"] = 1.0 - geo / self.start_geodesic

    # ------------------------------------------------------------------
    def progress(self) -> torch.Tensor:
        """Decrease of the walking distance (around this episode's boxes) since the last call [m]."""
        geo = self.route_geodesic()
        delta = self.last_geodesic - geo
        self.last_geodesic = geo
        return delta.clamp(-1.0, 1.0)

    def goal_distance(self) -> torch.Tensor:
        return torch.linalg.norm(self.pos_command_w[:, :2] - self.robot.data.root_pos_w.torch[:, :2], dim=1)

    # ------------------------------------------------------------------
    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis:
            if not hasattr(self, "goal_visualizer"):
                self.goal_visualizer = VisualizationMarkers(self.cfg.goal_visualizer_cfg)
            self.goal_visualizer.set_visibility(True)
        elif hasattr(self, "goal_visualizer"):
            self.goal_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        pos = self.pos_command_w.clone()
        pos[:, 2] = 0.8
        # arrow points from the goal towards the robot's current position
        d = self.robot.data.root_pos_w.torch[:, :2] - pos[:, :2]
        yaw = torch.atan2(d[:, 1], d[:, 0])
        z = torch.zeros_like(yaw)
        self.goal_visualizer.visualize(translations=pos, orientations=math_utils.quat_from_euler_xyz(z, z, yaw))


@configclass
class SceneGoalCommandCfg(CommandTermCfg):
    class_type: type = SceneGoalCommand
    asset_name: str = MISSING
    scene_dir: str = MISSING
    goal_dist_range: tuple[float, float] = (1.5, 8.0)
    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)
    obstacle_prob: float = 0.0
    """Probability that each box slot is placed near the route in an episode (0 disables boxes)."""
    route_around_boxes: bool = True
    """Progress reward and critic route hint follow the shortest way around the boxes, not through them."""
    route_box_blocked: float = 0.2
    """Route cells closer than this to a box are impassable [m] (same clearance as the scan walk map)."""
    route_box_soft: float = 0.5
    route_box_soft_cost: float = 2.0
    """Cells within ``route_box_soft`` of a box cost up to ``1 + route_box_soft_cost`` times more."""
    box_names: tuple[str, ...] = ("box_0", "box_1", "box_2", "box_3")
    goal_visualizer_cfg: VisualizationMarkersCfg = RED_ARROW_X_MARKER_CFG.replace(prim_path="/Visuals/Command/goal")
    goal_visualizer_cfg.markers["arrow"].scale = (0.3, 0.3, 1.0)


# ---------------------------------------------------------------------------
# Observations
# ---------------------------------------------------------------------------

def goal_in_body(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """(unit dx, unit dy, distance / 5) in the robot's yaw frame."""
    cmd = env.command_manager.get_command(command_name)
    dist = cmd[:, 2:3].clamp_min(1e-3)
    return torch.cat([cmd[:, :2] / dist, (dist / 5.0).clamp(max=3.0)], dim=1)


def geodesic_hint(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Privileged (critic only): geodesic distance / 5 and path direction in the yaw frame."""
    term: SceneGoalCommand = env.command_manager.get_term(command_name)
    geo = term.route_geodesic()
    d = term.route_direction()
    d3 = torch.cat([d, torch.zeros_like(d[:, :1])], dim=1)
    local = math_utils.quat_apply_inverse(math_utils.yaw_quat(term.robot.data.root_quat_w.torch), d3)
    return torch.cat([(geo / 5.0).unsqueeze(1).clamp(max=4.0), local[:, :2]], dim=1)


def range_scan(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, max_distance: float) -> torch.Tensor:
    """Privileged (critic only): normalised ranges of the obstacle ray fan."""
    return _ray_distances(env, sensor_cfg, max_distance) / max_distance


def _ray_distances(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, max_distance: float) -> torch.Tensor:
    sensor: MultiMeshRayCaster = env.scene.sensors[sensor_cfg.name]
    hits = sensor.data.ray_hits_w.torch
    origin = sensor.data.pos_w.torch.unsqueeze(1)
    dist = torch.linalg.norm(hits - origin, dim=-1)
    dist = torch.where(torch.isfinite(dist), dist, torch.full_like(dist, max_distance))
    goal: SceneGoalCommand = env.command_manager.get_term("goal")
    if goal.boxes and bool(goal.box_active.any()):
        if not hasattr(sensor, "_wh_dirs"):
            sensor._wh_dirs = sensor.cfg.pattern_cfg.func(sensor.cfg.pattern_cfg, env.device)[1]
        yaw_q = math_utils.yaw_quat(sensor.data.quat_w.torch)
        R = sensor._wh_dirs.shape[0]
        dirs = math_utils.quat_apply(yaw_q.unsqueeze(1).expand(-1, R, 4), sensor._wh_dirs.unsqueeze(0).expand(len(yaw_q), R, 3))
        t = ray_boxes(origin.squeeze(1), dirs, goal.box_xy, goal.box_yaw, goal.box_half, goal.box_active)[0]
        dist = torch.minimum(dist, t)
    return dist.clamp(0.0, max_distance)


class splat_camera(ManagerTermBase):
    """Onboard camera rendered from the gaussian splat, encoded by a frozen network.

    Params (``ObsTerm(func=splat_camera, params=...)``):
        scene_dir, mode ("rgb" | "depth"), body_name, offset, pitch_deg,
        width, height, hfov_deg, max_gaussians, depth_grid, dr (dict),
        encoder (``FrozenDinoEncoder`` model name, rgb mode only).

    The last rendered frames are kept in ``self.last_rgb`` for recording.
    """

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        p = cfg.params
        self.robot: Articulation = env.scene["robot"]
        self.body_idx = self.robot.find_bodies(p["body_name"])[0][0]
        self.mode = p["mode"]
        self.camera = CameraSpec(width=p["width"], height=p["height"], hfov_deg=p["hfov_deg"])
        self.renderer = GaussianSplatRenderer(
            os.path.join(p["scene_dir"], "gaussians.pt"), self.camera, device=env.device,
            max_gaussians=p["max_gaussians"], chunk=int(os.environ.get("WH_RENDER_CHUNK", 16)),
        )
        self.encoder = None
        if self.mode == "rgb":
            self.encoder = FrozenDinoEncoder(
                model_name=p["encoder"], pca_path=pca_file(p["scene_dir"], p["encoder"]), device=env.device
            )
        self.offset = torch.tensor(p["offset"], device=env.device)
        self.base_pitch = math.radians(p["pitch_deg"])
        self.dr = dict(p.get("dr", {}))
        n = env.num_envs
        self.pitch = torch.full((n,), self.base_pitch, device=env.device)
        self.height = torch.zeros(n, device=env.device)
        self.gain = torch.ones(n, 1, 1, 3, device=env.device)
        self.last_rgb: torch.Tensor | None = None
        self.last_depth: torch.Tensor | None = None
        self._profile = os.environ.get("WH_PROFILE", "0") == "1"
        self._times: dict[str, float] = {}
        self._calls = 0
        self.reset()

    @contextlib.contextmanager
    def _timer(self, name: str):
        """Set WH_PROFILE=1 to print mean render / encode times every 100 calls."""
        if not self._profile:
            yield
            return
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        yield
        torch.cuda.synchronize()
        self._times[name] = self._times.get(name, 0.0) + time.perf_counter() - t0
        if name == "encode":
            self._calls += 1
            if self._calls % 100 == 0:
                print("[splat_camera] ms/call:", {k: round(v / self._calls * 1000, 1) for k, v in self._times.items()},
                      f"mem {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)

    def _maybe_write_live_view(self, rgb: torch.Tensor, every: int = 25, n: int = 8):
        """WH_LIVE_VIEW=<png path>: dump the first robots' camera images every ``every`` steps."""
        path = os.environ.get("WH_LIVE_VIEW")
        if not path:
            return
        self._live_calls = getattr(self, "_live_calls", 0) + 1
        if self._live_calls % every:
            return
        import imageio.v2 as imageio

        tiles = (rgb[:n].clamp(0, 1) * 255).byte().cpu().numpy()
        rows = [np.concatenate(tiles[i : i + 4], axis=1) for i in range(0, len(tiles) - len(tiles) % 4, 4)]
        imageio.imwrite(path + ".tmp.png", np.concatenate(rows, axis=0))
        os.replace(path + ".tmp.png", path)

    def reset(self, env_ids: Sequence[int] | None = None):
        if env_ids is None:
            env_ids = slice(None)
        dr = self.dr
        n = self.pitch[env_ids].shape[0]
        dev = self.pitch.device
        self.pitch[env_ids] = self.base_pitch + math.radians(dr.get("cam_pitch_deg", 0.0)) * (2 * torch.rand(n, device=dev) - 1)
        self.height[env_ids] = dr.get("cam_height", 0.0) * (2 * torch.rand(n, device=dev) - 1)
        self.gain[env_ids] = random_gain(n, dr.get("channel_gain", 0.0), dev)

    def camera_pose(self) -> tuple[torch.Tensor, torch.Tensor]:
        pos_b = self.robot.data.body_pos_w.torch[:, self.body_idx]
        quat_b = self.robot.data.body_quat_w.torch[:, self.body_idx]
        R_body = math_utils.matrix_from_quat(quat_b)
        offset = self.offset.expand(pos_b.shape[0], 3).clone()
        offset[:, 2] += self.height
        pos = pos_b + (R_body @ offset.unsqueeze(-1)).squeeze(-1)
        cp, sp = torch.cos(self.pitch), torch.sin(self.pitch)
        z, o = torch.zeros_like(cp), torch.ones_like(cp)
        R_pitch = torch.stack([cp, z, sp, z, o, z, -sp, z, cp], dim=-1).view(-1, 3, 3)
        return pos, R_body @ R_pitch

    @torch.no_grad()
    def __call__(
        self, env: ManagerBasedRLEnv, scene_dir, mode, body_name, offset, pitch_deg,
        width, height, hfov_deg, max_gaussians, depth_grid, dr, encoder,
    ) -> torch.Tensor:
        pos, rot = self.camera_pose()
        with self._timer("render"):
            rgb, depth = self.renderer.render(pos, rot, with_depth=True)
            goal: SceneGoalCommand = env.command_manager.get_term("goal")
            if goal.boxes:
                rgb, depth = composite(
                    rgb, depth, pos, rot, self.renderer.K, goal.box_xy, goal.box_yaw, goal.box_half,
                    goal.box_active, goal.box_color, goal.box_pattern, goal.box_seed,
                )
        self.last_pose, self.last_depth = (pos, rot), depth
        if self.mode == "rgb":
            rgb = photometric(rgb, self.gain, self.dr)
            self.last_rgb = rgb
            self._maybe_write_live_view(rgb)
            with self._timer("encode"):
                return self.encoder(rgb)
        self.last_rgb = rgb
        # min-pool so thin obstacles survive the downsampling
        d = depth.clamp(0.0, 10.0)
        d = d + 0.03 * torch.randn_like(d) * d  # multiplicative depth noise
        pooled = -torch.nn.functional.adaptive_max_pool2d(-d.unsqueeze(1), tuple(depth_grid))
        return (pooled.flatten(1) / 10.0).clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# Rewards / terminations
# ---------------------------------------------------------------------------

def geodesic_progress(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    term: SceneGoalCommand = env.command_manager.get_term(command_name)
    return term.progress()


def obstacle_proximity(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, margin: float, max_distance: float) -> torch.Tensor:
    d = _ray_distances(env, sensor_cfg, max_distance).min(dim=1).values
    return torch.relu(margin - d) / margin


def goal_reached(env: ManagerBasedRLEnv, command_name: str, radius: float) -> torch.Tensor:
    term: SceneGoalCommand = env.command_manager.get_term(command_name)
    return term.goal_distance() < radius
