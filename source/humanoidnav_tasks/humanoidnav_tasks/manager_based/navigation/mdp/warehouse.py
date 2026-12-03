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

from ..splat.augment import LightingDR, photometric, random_gain
from ..splat.encoder import FrozenDinoEncoder, pca_file
from ..splat.memory import EgoFeatureMemory
from ..splat.obstacles import (
    DYNAMIC_SLOTS,
    SLOT_HALF_EXTENTS,
    composite,
    random_style,
    ray_boxes,
    set_person_sprites,
    set_photo_textures,
)
from ..splat.renderer import CameraSpec, GaussianSplatRenderer
from .sgs import SuccessSampler

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.sensors.ray_caster import MultiMeshRayCaster


# ---------------------------------------------------------------------------
# Navmap + geodesic distance fields
# ---------------------------------------------------------------------------

WALK_STRIDE_M = 2.75   # body travel over one loop of the baked walk (chase_view.AnimatedPeople.STRIDE_M)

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
        self.goal_face_yaw = self._face_nearest_obstacle(self.goal_cells)
        self.spawn_cells = self.free.nonzero()
        self.spawn_xy = self.cell_to_xy(self.spawn_cells)

    def _face_nearest_obstacle(self, cells: torch.Tensor, k: int = 3) -> torch.Tensor:
        """Yaw looking down the clearance gradient, i.e. at the nearest rack or wall [rad]."""
        H, W = self.shape
        i, j = cells[:, 0], cells[:, 1]
        c = self.clearance
        gi = c[(i + k).clamp(max=H - 1), j] - c[(i - k).clamp(min=0), j]
        gj = c[i, (j + k).clamp(max=W - 1)] - c[i, (j - k).clamp(min=0)]
        return torch.atan2(-gj, -gi)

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
                          soft_cost: float, rack_soft: float = 0.0, rack_soft_cost: float = 0.0,
                          max_iters: int = 600) -> torch.Tensor:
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
        rack = ((rack_soft - self.clearance) / max(rack_soft, 1e-6)).clamp(0.0, 1.0) if rack_soft > 0 else 0.0
        cost = torch.where(self.walk & (box_dist >= blocked), 1.0 + soft_cost * ramp + rack_soft_cost * rack, inf)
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
        # docking: goal heading, steps spent inside the tolerance, curriculum level (0 = 0.5 m / any yaw)
        self.goal_yaw = torch.zeros(self.num_envs, device=self.device)
        self.dock_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.last_dock_phi = torch.zeros(self.num_envs, device=self.device)
        # waypoint chaining: legs chained in this episode, envs that chained this step
        self.chain_count = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.chained_now = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.dock_level = cfg.dock_level if cfg.dock_level is not None else cfg.dock_level_init
        self._dock_ends = self._dock_hits = 0
        # obstacle density: scales the box and moving-agent probabilities (1 = as configured)
        self.obstacle_level = cfg.obstacle_level_init
        self._obst_ends = self._obst_bad = 0
        self.metrics["error_yaw"] = torch.zeros(self.num_envs, device=self.device)
        # fixed evaluation pairs: (spawn_xy, spawn_yaw, goal_id) rows, consumed in order
        self.eval_pairs: torch.Tensor | None = None
        self.eval_obstacles: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self.eval_rows = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)
        self._eval_cursor = 0
        # success-guided sampling: route bank (built on the first training reset) and each env's row
        self.sgs: SuccessSampler | None = None
        self.bank: dict[str, torch.Tensor] = {}
        self.sgs_row = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)
        self._sgs_ends = 0

        # unscanned obstacles: kinematic boxes "box_<slot>" in the scene, parked below the floor when inactive
        names = [name for name in cfg.box_names if name in env.scene.keys()]
        self.boxes = [env.scene[name] for name in names]
        K = len(self.boxes)
        slots = [int(name.split("_")[1]) for name in names]
        self.box_slots = torch.tensor(slots, dtype=torch.long, device=self.device)
        self.box_half = torch.tensor([SLOT_HALF_EXTENTS[s] for s in slots], device=self.device).view(K, 3)
        # moving slots (people, AMR): walking target (goal candidate id), speed, and whether they yield to the robot
        self.dynamic = torch.tensor([s in DYNAMIC_SLOTS for s in slots], dtype=torch.bool, device=self.device)
        self.dyn_target = torch.zeros(self.num_envs, K, dtype=torch.long, device=self.device)
        self.dyn_speed = torch.zeros(self.num_envs, K, device=self.device)
        self.dyn_attentive = torch.zeros(self.num_envs, K, dtype=torch.bool, device=self.device)
        self.dyn_side = torch.ones(self.num_envs, K, device=self.device)
        self.dyn_react = torch.zeros(self.num_envs, K, dtype=torch.bool, device=self.device)
        self.crowd_level = cfg.crowd_level_init
        self._crowd_ends = self._crowd_bad = 0
        self.box_vel = torch.zeros(self.num_envs, K, 2, device=self.device)
        self.dyn_phase = torch.zeros(self.num_envs, K, device=self.device)   # walk-cycle phase (sprites)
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
    def sample_pairs(self, n: int, generator: torch.Generator | None = None, near_goal_prob: float = 0.0):
        """Returns spawn_xy (n, 2), yaw (n,), goal_ids (n,).

        A share ``near_goal_prob`` starts within ``cfg.near_goal_range`` of the goal instead.
        """
        spawn_xy, yaw, g = self._sample_pairs(n, generator)
        if near_goal_prob > 0.0:
            near = torch.rand(n, device=self.device, generator=generator) < near_goal_prob
            if bool(near.any()):
                xy, ok = self._spawn_near(g[near], generator)
                idx = near.nonzero().flatten()[ok]
                spawn_xy[idx] = xy[ok]
        return spawn_xy, yaw, g

    def _spawn_near(self, goal_ids: torch.Tensor, generator: torch.Generator | None = None, k: int = 64):
        """Free spawn points (n, 2) at geodesic distance ``cfg.near_goal_range`` from the goals, and which were found."""
        nav, (lo, hi), n = self.nav, self.cfg.near_goal_range, goal_ids.shape[0]
        r = lo + torch.rand(n, k, device=self.device, generator=generator) * (hi - lo)
        a = (torch.rand(n, k, device=self.device, generator=generator) * 2 - 1) * math.pi
        xy = nav.goal_xy[goal_ids].unsqueeze(1) + r.unsqueeze(-1) * torch.stack([torch.cos(a), torch.sin(a)], dim=-1)
        ij = torch.floor((xy - nav.origin) / nav.res).long()
        inside = (ij[..., 0] >= 0) & (ij[..., 0] < nav.shape[0]) & (ij[..., 1] >= 0) & (ij[..., 1] < nav.shape[1])
        free = inside & nav.free[ij[..., 0].clamp(0, nav.shape[0] - 1), ij[..., 1].clamp(0, nav.shape[1] - 1)]
        d = nav.geodesic(goal_ids.unsqueeze(1).expand(n, k), xy)
        ok = free & (d >= lo) & (d <= hi + 0.5)
        pick = torch.where(ok, torch.arange(k, device=self.device).float(), torch.full_like(r, 1e4)).argmin(dim=1)
        return xy[torch.arange(n, device=self.device), pick], ok.any(dim=1)

    def _sample_pairs(self, n: int, generator: torch.Generator | None = None):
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
        left; slots 2-3 (crate, pole) are scattered further out; the optional
        small slots 4-7 (cartons, tote, bollard) lie on or right next to it. Each slot is
        active with probability ``cfg.obstacle_prob``. Returns xy (n, K, 2), yaw (n, K), active (n, K).
        """
        n, K, dev = spawn_xy.shape[0], len(self.boxes), self.device

        def r(*shape):
            return torch.rand(*shape, device=dev, generator=generator)

        active = (r(n, K) < self.cfg.obstacle_prob * self.obstacle_level) & ~self.dynamic
        path = self.trace_path(spawn_xy, goal_ids)
        S = path.shape[1]
        L = self.nav.geodesic(goal_ids, spawn_xy)
        lo, end = self.cfg.box_min_ahead, 1.0                                  # keep clear of the spawn and the goal
        active &= (L > lo + end + 0.2).unsqueeze(1)
        s = lo + r(n, K) * (L - lo - end).clamp_min(0.0).unsqueeze(1)
        idx = (s / 0.1).long().clamp(1, S - 2)
        ar = torch.arange(n, device=dev).unsqueeze(1)
        pt = path[ar, idx]
        tangent = path[ar, idx + 1] - path[ar, idx - 1]
        tangent = tangent / tangent.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        normal = torch.stack([-tangent[..., 1], tangent[..., 0]], dim=-1)
        lateral = torch.tensor([0.5, 0.4, 1.2, 1.0, 0.3, 0.5, 0.4, 0.6, 0.0, 0.0, 0.0], device=dev)[self.box_slots]
        xy = pt + ((2 * r(n, K) - 1) * lateral).unsqueeze(-1) * normal
        yaw = torch.atan2(tangent[..., 1], tangent[..., 0]) + (2 * r(n, K) - 1) * 0.3
        yaw[:, 3:] = (2 * r(n, max(0, K - 3)) - 1) * math.pi
        if self.cfg.scene_layout == "realistic":
            # pallets are parked against the racks, a few per aisle, never at the pick face
            want = (self.box_half[:, :2].max(dim=1).values + 0.05).expand(n, K)
            for _ in range(3):
                c, g = self._clearance_grad(xy.reshape(-1, 2))
                shift = (c.view(n, K) - want).clamp(0.0, 1.5)
                xy = xy - shift.unsqueeze(-1) * g.view(n, K, 2)
            keep = torch.randint(2, 5, (n, 1), device=dev, generator=generator)
            rank = r(n, K).masked_fill(~active, 2.0).argsort(dim=1).argsort(dim=1)
            active &= rank < keep
            active &= (xy - self.nav.goal_xy[goal_ids].unsqueeze(1)).norm(dim=-1) > 2.0
        # the footprint must not dig into the scanned racks
        ij = torch.floor((xy - self.nav.origin) / self.nav.res).long()
        i, j = ij[..., 0].clamp(0, self.nav.shape[0] - 1), ij[..., 1].clamp(0, self.nav.shape[1] - 1)
        active &= self.nav.clearance[i, j] >= self.box_half[:, :2].min(dim=1).values + 0.05
        # if the boxes close the route: drop the pallet, then the carton stack, then all boxes of that episode
        ok = self._goal_reachable(spawn_xy, goal_ids, xy, yaw, active)
        for slot in range(min(2, K)):
            if bool(ok.all()):
                break
            active[~ok, slot] = False
            ok = self._goal_reachable(spawn_xy, goal_ids, xy, yaw, active)
        active[~ok] = False
        return xy, yaw, active

    def _goal_reachable(self, spawn_xy, goal_ids, xy, yaw, active, robot_radius: float | None = None, chunk: int = 8):
        """Flood fill on the walkable grid with boxes inflated by the robot radius."""
        robot_radius = self.cfg.box_pass_radius if robot_radius is None else robot_radius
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
                soft_cost=self.cfg.route_box_soft_cost, rack_soft=self.cfg.route_rack_soft,
                rack_soft_cost=self.cfg.route_rack_soft_cost,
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
        pattern, color, seed = random_style(n, self.box_slots, self.device)
        self.box_pattern[env_ids], self.box_color[env_ids], self.box_seed[env_ids] = pattern, color, seed
        self.metrics["obstacles"][env_ids] = active.float().sum(1)
        z = torch.zeros_like(yaw[:, 0])
        for k, box in enumerate(self.boxes):
            pose = torch.zeros(n, 7, device=self.device)
            pose[:, :2] = xy[:, k]
            pose[:, 2] = torch.where(active[:, k], self.box_half[k, 2], torch.full_like(z, -10.0))
            pose[:, 3:7] = math_utils.quat_from_euler_xyz(z, z, yaw[:, k])
            box.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)

    # -- moving obstacles -------------------------------------------------
    def sample_dynamic(self, spawn_xy, goal_ids, xy, yaw, active, generator: torch.Generator | None = None):
        """People and the AMR start on the robot's route, 3 m or more ahead, and walk the aisles.

        Each walks towards the goal candidate nearest to the robot's start (head-on
        along the route) or to a random one (crossing traffic). Fills the moving
        columns of ``xy``, ``yaw``, ``active`` (n, K) and returns them with
        target (n, K), speed (n, K) and attentive (n, K).
        """
        n, K, dev, cfg = spawn_xy.shape[0], len(self.boxes), self.device, self.cfg
        target = torch.zeros(n, K, dtype=torch.long, device=dev)
        speed = torch.zeros(n, K, device=dev)
        attentive = torch.zeros(n, K, dtype=torch.bool, device=dev)
        if not bool(self.dynamic.any()):
            return xy, yaw, active, target, speed, attentive

        def r(*shape):
            return torch.rand(*shape, device=dev, generator=generator)

        path = self.trace_path(spawn_xy, goal_ids)
        S = path.shape[1]
        L = self.nav.geodesic(goal_ids, spawn_xy)
        ar = torch.arange(n, device=dev).unsqueeze(1)
        static = active & ~self.dynamic
        margin = self.box_half[:, :2].max(dim=1).values + 0.1
        # a few tries along the route for a start clear of the static boxes
        pt, free = torch.zeros(n, K, 2, device=dev), torch.zeros(n, K, dtype=torch.bool, device=dev)
        for _ in range(6):
            a = cfg.dynamic_min_ahead
            s = a + r(n, K) * (L - a).clamp_min(0.0).unsqueeze(1)
            cand = path[ar, (s / 0.1).long().clamp(0, S - 1)]
            q = _box_local(cand.unsqueeze(2), xy, yaw)                                         # (n, K, K, 2)
            hit = ((q.abs() <= self.box_half[:, :2] + margin[:, None, None]).all(-1) & static.unsqueeze(1)).any(-1)
            take = ~free & ~hit
            pt = torch.where(take.unsqueeze(-1), cand, pt)
            free |= take
        if cfg.scene_layout == "realistic":
            # long trips that start anywhere 5-15 m away; meetings come from crossing routes, not staging
            cells = self._cell_xy[self.nav.clearance.flatten() >= 0.5]
            pt, free = torch.zeros(n, K, 2, device=dev), torch.zeros(n, K, dtype=torch.bool, device=dev)
            for _ in range(8):
                cand = cells[torch.randint(0, len(cells), (n, K), device=dev, generator=generator)]
                dr = (cand - spawn_xy.unsqueeze(1)).norm(dim=-1)
                q = _box_local(cand.unsqueeze(2), xy, yaw)
                hit = ((q.abs() <= self.box_half[:, :2] + margin[:, None, None]).all(-1) & static.unsqueeze(1)).any(-1)
                take = ~free & ~hit & (dr > 5.0) & (dr < 15.0)
                pt = torch.where(take.unsqueeze(-1), cand, pt)
                free |= take
        on = (r(n, K) < cfg.dynamic_prob * self.obstacle_level) & (L > cfg.dynamic_min_ahead + 0.5).unsqueeze(1) & self.dynamic & free
        near = torch.cdist(spawn_xy, self.nav.goal_xy).argmin(dim=1)
        G = self.nav.goal_cells.shape[0]
        head_on = (r(n, K) < cfg.dynamic_head_on) & (cfg.scene_layout != "realistic")
        target = torch.where(head_on, near.unsqueeze(1), torch.randint(0, G, (n, K), device=dev, generator=generator))
        amr = self.box_slots == DYNAMIC_SLOTS[-1]
        lo = torch.where(amr, cfg.amr_speed[0], cfg.person_speed[0])
        hi = torch.where(amr, cfg.amr_speed[1], cfg.person_speed[1])
        speed = lo + r(n, K) * (hi - lo)
        attentive = r(n, K) < cfg.dynamic_attentive
        d = self.nav.geodesic_direction(target.view(-1), pt.view(-1, 2)).view(n, K, 2)
        xy = torch.where(on.unsqueeze(-1), pt, xy)
        yaw = torch.where(on, torch.atan2(d[..., 1], d[..., 0]), yaw)
        active = torch.where(self.dynamic, on, active)
        return xy, yaw, active, target, speed, attentive

    def _spawn_dynamic(self, env_ids, spawn_xy, goal, xy, yaw, active, rows=None):
        if rows is None:
            out = self.sample_dynamic(spawn_xy, goal, xy, yaw, active)
        else:
            # evaluation: one generator per episode row, so every checkpoint meets the same traffic
            parts = []
            for i in range(len(env_ids)):
                g = torch.Generator(device=self.device).manual_seed(1_000_003 + int(rows[i]))
                sl = slice(i, i + 1)
                parts.append(self.sample_dynamic(spawn_xy[sl], goal[sl], xy[sl], yaw[sl], active[sl], generator=g))
            out = tuple(torch.cat(p, dim=0) for p in zip(*parts))
        xy, yaw, active, target, speed, attentive = out
        self.dyn_target[env_ids], self.dyn_speed[env_ids], self.dyn_attentive[env_ids] = target, speed, attentive
        self.dyn_side[env_ids] = torch.where(torch.rand(len(env_ids), len(self.boxes), device=self.device) < 0.5, 1.0, -1.0)
        self._draw_reaction(env_ids)
        return xy, yaw, active

    def _draw_reaction(self, env_ids) -> None:
        """Which agents sidestep the robot; below crowd level 1 more of them do."""
        p = self.cfg.dynamic_react + (1.0 - self.cfg.dynamic_react) * (1.0 - self.crowd_level) \
            if self.cfg.dynamic_react > 0.0 else 0.0
        n = self.dyn_react[env_ids].shape[0]
        self.dyn_react[env_ids] = torch.rand(n, len(self.boxes), device=self.device) < p

    def crowd_speed_scale(self) -> float:
        return self.cfg.crowd_speed_min + (1.0 - self.cfg.crowd_speed_min) * self.crowd_level

    def update_crowd_curriculum(self, bad: torch.Tensor, batch: int = 512) -> None:
        """Faster, less considerate people while few episodes end on one; the reverse when many do."""
        if bad.numel() == 0:
            return
        self._crowd_ends += int(bad.numel())
        self._crowd_bad += int(bad.sum())
        if self._crowd_ends >= batch:
            rate = self._crowd_bad / self._crowd_ends
            step = self.cfg.crowd_level_step
            if rate < self.cfg.crowd_promote:
                self.crowd_level = min(1.0, self.crowd_level + step)
            elif rate > self.cfg.crowd_demote:
                self.crowd_level = max(self.cfg.crowd_level_init, self.crowd_level - step)
            self._crowd_ends = self._crowd_bad = 0

    def _in_static_box(self, env: torch.Tensor, p: torch.Tensor, margin: float) -> torch.Tensor:
        """Whether points ``p`` (m, 2) of envs ``env`` (m,) are within ``margin`` of an active static box."""
        q = _box_local(p[:, None, None, :], self.box_xy[env], self.box_yaw[env])[:, 0]     # (m, K, 2)
        inside = (q.abs() <= self.box_half[:, :2] + margin).all(dim=-1)
        return (inside & self.box_active[env] & ~self.dynamic).any(dim=-1)

    def _onward_target(self, p: torch.Tensor, yaw: torch.Tensor, tries: int = 8) -> torch.Tensor:
        """Goal candidate (m,) whose aisle route from ``p`` (m, 2) starts closest to heading ``yaw``,
        so an agent that arrives walks on instead of turning back."""
        m, G = p.shape[0], self.nav.goal_cells.shape[0]
        cand = torch.randint(0, G, (m, tries), device=self.device)
        d = self.nav.geodesic_direction(cand.view(-1), p.repeat_interleave(tries, 0)).view(m, tries, 2)
        fwd = torch.stack([torch.cos(yaw), torch.sin(yaw)], dim=-1)
        far = self.nav.geodesic(cand.view(-1), p.repeat_interleave(tries, 0)).view(m, tries) > 3.0
        score = (d * fwd.unsqueeze(1)).sum(-1) + 2.0 * far.float()
        return cand.gather(1, score.argmax(dim=1, keepdim=True)).squeeze(1)

    def _move_dynamic(self, dt: float) -> None:
        """Walk every active moving obstacle one step along the aisle towards its target.

        Attentive agents stop while the robot is less than ``dynamic_yield_dist`` ahead of them;
        the others ignore it. The aisle route ignores the static boxes, so an agent in front of one
        slides along it (turning up to 90 deg, preferring its own side), otherwise it waits.
        """
        if self.cfg.dynamic_model == "sfm":
            return self._move_dynamic_sfm(dt)
        moving = self.box_active & self.dynamic
        if not bool(moving.any()):
            return
        robot_xy = self.robot.data.root_pos_w.torch[:, :2]
        G = self.nav.goal_cells.shape[0]
        for k in self.dynamic.nonzero().flatten().tolist():
            env = moving[:, k].nonzero().flatten()
            if len(env) == 0:
                continue
            p, target = self.box_xy[env, k], self.dyn_target[env, k]
            arrived = self.nav.geodesic(target, p) < 0.5
            if bool(arrived.any()):
                target = torch.where(arrived, self._onward_target(p, self.box_yaw[env, k]), target)
                self.dyn_target[env, k] = target
            d = self.nav.geodesic_direction(target, p)
            rel = robot_xy[env] - p
            dist = rel.norm(dim=-1)
            ahead = (rel * d).sum(-1) > 0.5 * dist
            react = self.dyn_react[env, k]
            stop = self.dyn_attentive[env, k] & ~react & ahead & (dist < self.cfg.dynamic_yield_dist)
            # another moving agent less than 1.2 m ahead: follow it at a distance or, head-on, the lower slot
            # keeps right while the higher one waits (both waiting would deadlock)
            pass_right = torch.zeros_like(stop)
            for j in self.dynamic.nonzero().flatten().tolist():
                if j == k:
                    continue
                rj = self.box_xy[env, j] - p
                dj = rj.norm(dim=-1)
                close = moving[env, j] & (dj < 1.2) & ((rj * d).sum(-1) > 0.5 * dj)
                yj = self.box_yaw[env, j]
                head_on = (torch.cos(yj) * d[:, 0] + torch.sin(yj) * d[:, 1]) < -0.5
                if j < k:
                    stop |= close
                else:
                    stop |= close & ~head_on
                    pass_right |= close & head_on
            # reacting agents veer away from the robot's side and slow down while it is close ahead
            cross = d[:, 0] * rel[:, 1] - d[:, 1] * rel[:, 0]                  # > 0: robot on the agent's left
            veer = react & ahead & (dist < self.cfg.dynamic_react_dist) & (cross.abs() < self.cfg.dynamic_react_lateral)
            left = torch.stack([-d[:, 1], d[:, 0]], dim=-1)
            away = -torch.sign(cross + 1e-6).unsqueeze(-1) * left
            d = torch.where(veer.unsqueeze(-1), d + 0.9 * away, d)
            d = torch.where(pass_right.unsqueeze(-1), d - 0.9 * left, d)
            d = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            speed = self.dyn_speed[env, k] * self.crowd_speed_scale() * torch.where(veer, 0.7, 1.0)
            step = (speed * dt * (~stop).float()).unsqueeze(-1)
            margin = float(self.box_half[k, :2].max()) + 0.05
            new, heading = p.clone(), torch.atan2(d[:, 1], d[:, 0])
            todo = ~stop
            side = self.dyn_side[env, k]
            for turn in (0.0, 0.25, -0.25, 0.5, -0.5):
                a = side * turn * math.pi
                c, s = torch.cos(a), torch.sin(a)
                dd = torch.stack([c * d[:, 0] - s * d[:, 1], s * d[:, 0] + c * d[:, 1]], dim=-1)
                cand = p + step * dd
                ij = torch.floor((cand - self.nav.origin) / self.nav.res).long()
                i = ij[:, 0].clamp(0, self.nav.shape[0] - 1)
                j = ij[:, 1].clamp(0, self.nav.shape[1] - 1)
                ok = todo & ~self._in_static_box(env, cand, margin) & (self.nav.clearance[i, j] >= margin - 0.05)
                new = torch.where(ok.unsqueeze(-1), cand, new)
                heading = torch.where(ok, torch.atan2(dd[:, 1], dd[:, 0]), heading)
                todo = todo & ~ok
            self.box_vel[env, k] = (new - p) / dt
            self.box_xy[env, k] = new
            self.box_yaw[env, k] = torch.where(stop, self.box_yaw[env, k], heading)
            self.dyn_phase[env, k] = torch.remainder(self.dyn_phase[env, k] + (new - p).norm(dim=-1) / WALK_STRIDE_M, 1.0)
            pose = torch.zeros(len(env), 7, device=self.device)
            pose[:, :2] = new
            pose[:, 2] = self.box_half[k, 2]
            z = torch.zeros(len(env), device=self.device)
            pose[:, 3:7] = math_utils.quat_from_euler_xyz(z, z, self.box_yaw[env, k])
            self.boxes[k].write_root_pose_to_sim_index(root_pose=pose, env_ids=env)

    def _clearance_grad(self, p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Scan clearance [m] at points ``p`` (m, 2) and its unit gradient (away from racks and walls)."""
        nav = self.nav
        H, W = nav.shape
        ij = torch.floor((p - nav.origin) / nav.res).long()
        i, j = ij[:, 0].clamp(1, H - 2), ij[:, 1].clamp(1, W - 2)
        c = nav.clearance[i, j]
        g = torch.stack([nav.clearance[i + 1, j] - nav.clearance[i - 1, j],
                         nav.clearance[i, j + 1] - nav.clearance[i, j - 1]], dim=-1)
        return c, g / g.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    def _social_force(self, p, v, others, others_v, e, strength_range, radius):
        """Anisotropic exponential repulsion of agents at ``p`` (m, 2) walking along ``e`` from ``others`` (m, 2),
        with a sideways push to the agent's right when the other is ahead; both evaluated now and 0.5 s ahead
        under constant velocity, whichever is closer."""
        A, B = strength_range
        lam = self.cfg.sfm_lambda
        r_now = p - others
        r_ahead = (p + 0.5 * v) - (others + 0.5 * others_v)
        r = torch.where((r_ahead.norm(dim=-1) < r_now.norm(dim=-1)).unsqueeze(-1), r_ahead, r_now)
        d = r.norm(dim=-1).clamp_min(1e-3)
        n = r / d.unsqueeze(-1)
        cos_phi = -(n * e).sum(-1)                                                 # other ahead: > 0
        w = lam + (1 - lam) * (1 + cos_phi) / 2
        mag = A * torch.exp(-(d - radius) / B) * w
        right = torch.stack([e[:, 1], -e[:, 0]], dim=-1)
        side = 0.6 * mag * cos_phi.clamp_min(0.0)
        return mag.unsqueeze(-1) * n + side.unsqueeze(-1) * right, d, cos_phi

    def _move_dynamic_sfm(self, dt: float) -> None:
        """Social-force pedestrians: drive towards the desired velocity along the aisle route to the target,
        repelled by the robot (anticipating 0.5 s of its motion), the other agents, racks and static boxes.
        Every agent reacts; one closer than 0.6 m in front of the robot stops."""
        cfg = self.cfg
        moving = self.box_active & self.dynamic
        if not bool(moving.any()):
            return
        robot_xy = self.robot.data.root_pos_w.torch[:, :2]
        robot_v = self.robot.data.root_lin_vel_w.torch[:, :2]
        dyn = self.dynamic.nonzero().flatten().tolist()
        n_sub = max(1, int(math.ceil(dt / 0.05)))
        h = dt / n_sub
        for k in dyn:
            env = moving[:, k].nonzero().flatten()
            if len(env) == 0:
                continue
            p0 = self.box_xy[env, k].clone()
            target = self.dyn_target[env, k]
            arrived = self.nav.geodesic(target, p0) < 0.5
            if bool(arrived.any()):
                target = torch.where(arrived, self._onward_target(p0, self.box_yaw[env, k]), target)
                self.dyn_target[env, k] = target
            p, v = p0.clone(), self.box_vel[env, k].clone()
            v0 = self.dyn_speed[env, k] * self.crowd_speed_scale()
            radius = float(self.box_half[k, :2].max())
            margin = radius + 0.05
            for _ in range(n_sub):
                e = self.nav.geodesic_direction(target, p)
                f = (v0.unsqueeze(-1) * e - v) / cfg.sfm_tau
                fr, d_r, cos_r = self._social_force(p, v, robot_xy[env], robot_v[env], e, cfg.sfm_robot, radius + 0.35)
                f = f + fr
                for j in dyn:
                    if j == k:
                        continue
                    on = moving[env, j].float().unsqueeze(-1)
                    fj, _, _ = self._social_force(p, v, self.box_xy[env, j], self.box_vel[env, j], e, cfg.sfm_agent,
                                                  radius + float(self.box_half[j, :2].max()))
                    f = f + on * fj
                c, g = self._clearance_grad(p)
                f = f + (cfg.sfm_wall[0] * torch.exp(-(c - margin) / cfg.sfm_wall[1])).unsqueeze(-1) * g
                q = _box_local(p[:, None, None, :], self.box_xy[env], self.box_yaw[env])[:, 0]       # (m, K, 2)
                out = q - q.clamp(-self.box_half[:, :2], self.box_half[:, :2])
                db = out.norm(dim=-1).clamp_min(1e-3)
                cb, sb = torch.cos(self.box_yaw[env]), torch.sin(self.box_yaw[env])
                ow = torch.stack([cb * out[..., 0] - sb * out[..., 1], sb * out[..., 0] + cb * out[..., 1]], dim=-1)
                static = (self.box_active[env] & ~self.dynamic).float()
                mb = cfg.sfm_wall[0] * torch.exp(-(db - margin) / cfg.sfm_wall[1]) * static
                f = f + (mb.unsqueeze(-1) * ow / db.unsqueeze(-1)).sum(1)
                # a box ahead on the aisle route: steer round it on the side nearer the walking direction
                away = ow / db.unsqueeze(-1)
                ahead = (-(away * e.unsqueeze(1)).sum(-1)).clamp_min(0.0)
                tang = torch.stack([-away[..., 1], away[..., 0]], dim=-1)
                tang = tang * torch.sign((tang * e.unsqueeze(1)).sum(-1, keepdim=True) + 1e-6)
                steer = 2.5 * torch.exp(-(db - margin) / 0.6) * ahead * static
                f = f + (steer.unsqueeze(-1) * tang).sum(1)
                v = v + f * h
                vmax = (1.3 * v0).clamp_min(0.05).unsqueeze(-1)
                v = v * (vmax / v.norm(dim=-1, keepdim=True).clamp_min(1e-6)).clamp(max=1.0)
                stop = (d_r < radius + 0.35 + 0.6) & (cos_r > 0.5)
                v = torch.where(stop.unsqueeze(-1), torch.zeros_like(v), v)
                todo = torch.ones(len(env), dtype=torch.bool, device=self.device)
                side = self.dyn_side[env, k]
                for turn in (0.0, 0.25, -0.25, 0.5, -0.5):
                    ca, sa = math.cos(turn * math.pi), torch.sin(side * turn * math.pi)
                    vt = torch.stack([ca * v[:, 0] - sa * v[:, 1], sa * v[:, 0] + ca * v[:, 1]], dim=-1)
                    cand = p + vt * h
                    ij = torch.floor((cand - self.nav.origin) / self.nav.res).long()
                    i = ij[:, 0].clamp(0, self.nav.shape[0] - 1)
                    jj = ij[:, 1].clamp(0, self.nav.shape[1] - 1)
                    ok = todo & ~self._in_static_box(env, cand, margin - 0.05) & (self.nav.clearance[i, jj] >= margin - 0.1)
                    p = torch.where(ok.unsqueeze(-1), cand, p)
                    v = torch.where(ok.unsqueeze(-1), vt, v)
                    todo &= ~ok
                v = torch.where(todo.unsqueeze(-1), 0.3 * v, v)
            self.box_vel[env, k] = (p - p0) / dt
            self.box_xy[env, k] = p
            sp = self.box_vel[env, k].norm(dim=-1)
            yaw_v = torch.atan2(self.box_vel[env, k, 1], self.box_vel[env, k, 0])
            self.box_yaw[env, k] = torch.where(sp > 0.1, yaw_v, self.box_yaw[env, k])
            self.dyn_phase[env, k] = torch.remainder(self.dyn_phase[env, k] + (p - p0).norm(dim=-1) / WALK_STRIDE_M, 1.0)
            pose = torch.zeros(len(env), 7, device=self.device)
            pose[:, :2] = p
            pose[:, 2] = self.box_half[k, 2]
            z = torch.zeros(len(env), device=self.device)
            pose[:, 3:7] = math_utils.quat_from_euler_xyz(z, z, self.box_yaw[env, k])
            self.boxes[k].write_root_pose_to_sim_index(root_pose=pose, env_ids=env)

    # -- success-guided sampling -----------------------------------------
    def _fill_bank(self, rows: torch.Tensor, chunk: int = 512) -> None:
        """Draws new task configurations into bank ``rows`` (boxes at full density, moving agents' starts)."""
        level, self.obstacle_level = self.obstacle_level, 1.0
        try:
            for s in range(0, len(rows), chunk):
                r = rows[s : s + chunk]
                spawn_xy, yaw, goal = self.sample_pairs(len(r), near_goal_prob=self.cfg.near_goal_prob)
                b = self.bank
                b["spawn_xy"][r], b["yaw"][r], b["goal"][r] = spawn_xy, yaw, goal
                b["goal_yaw"][r] = self._sample_goal_yaw(goal, None)
                if self.boxes:
                    xy, byaw, act = self.sample_obstacles(spawn_xy, goal)
                    xy, byaw, act, target, speed, attentive = self.sample_dynamic(spawn_xy, goal, xy, byaw, act)
                    b["box_xy"][r], b["box_yaw"][r], b["box_active"][r] = xy, byaw, act
                    b["dyn_target"][r], b["dyn_speed"][r], b["dyn_attentive"][r] = target, speed, attentive
        finally:
            self.obstacle_level = level

    def _init_sgs(self) -> None:
        cfg, N, K, dev = self.cfg, self.cfg.sgs_rows, len(self.boxes), self.device
        self.sgs = SuccessSampler(N, cfg.sgs_history, cfg.sgs_target, cfg.sgs_kappa, cfg.sgs_eps,
                                  cfg.sgs_temperature, device=dev)
        self.bank = {
            "spawn_xy": torch.zeros(N, 2, device=dev), "yaw": torch.zeros(N, device=dev),
            "goal": torch.zeros(N, dtype=torch.long, device=dev), "goal_yaw": torch.zeros(N, device=dev),
            "box_xy": torch.zeros(N, K, 2, device=dev), "box_yaw": torch.zeros(N, K, device=dev),
            "box_active": torch.zeros(N, K, dtype=torch.bool, device=dev),
            "dyn_target": torch.zeros(N, K, dtype=torch.long, device=dev), "dyn_speed": torch.zeros(N, K, device=dev),
            "dyn_attentive": torch.zeros(N, K, dtype=torch.bool, device=dev),
        }
        t0 = time.time()
        self._fill_bank(torch.arange(N, device=dev))
        print(f"[SGS] route bank: {N} rows in {time.time() - t0:.1f} s")

    def _bank_obstacles(self, env_ids: torch.Tensor, rows: torch.Tensor):
        b, n, K = self.bank, len(env_ids), len(self.boxes)
        xy, yaw, active = b["box_xy"][rows].clone(), b["box_yaw"][rows].clone(), b["box_active"][rows].clone()
        self.dyn_target[env_ids], self.dyn_speed[env_ids] = b["dyn_target"][rows], b["dyn_speed"][rows]
        self.dyn_attentive[env_ids] = b["dyn_attentive"][rows]
        self.dyn_side[env_ids] = torch.where(torch.rand(n, K, device=self.device) < 0.5, 1.0, -1.0)
        self._draw_reaction(env_ids)
        if self.obstacle_level < 1.0:     # the obstacle curriculum still thins out the moving agents
            active &= ~self.dynamic | (torch.rand(n, K, device=self.device) < self.obstacle_level)
        return xy, yaw, active

    def sgs_record(self, env_ids: torch.Tensor, success: torch.Tensor) -> None:
        """Outcome of the route each env started on; later legs of a chained episode are not counted."""
        if self.sgs is None or len(env_ids) == 0:
            return
        rows = self.sgs_row[env_ids]
        valid = rows >= 0
        self.sgs.record(rows[valid], success[valid])
        self.sgs_row[env_ids] = -1
        self._sgs_ends += int(valid.sum())
        if self._sgs_ends >= self.cfg.sgs_refresh_every and self.cfg.sgs_refresh_frac > 0.0:
            self._sgs_ends = 0
            m = max(1, int(self.cfg.sgs_refresh_frac * self.cfg.sgs_rows))
            new = torch.randperm(self.cfg.sgs_rows, device=self.device)[:m]
            self._fill_bank(new)
            self.sgs.reset_rows(new)
            self.sgs_row[torch.isin(self.sgs_row, new)] = -1      # running episodes no longer match their row

    def _resample_command(self, env_ids: Sequence[int]):
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        n = len(env_ids)
        if n == 0:
            return
        bank_rows = None
        if self.eval_pairs is not None:
            rows = torch.arange(self._eval_cursor, self._eval_cursor + n, device=self.device)
            self._eval_cursor += n
            self.eval_rows[env_ids] = rows
            pairs = self.eval_pairs[rows % self.eval_pairs.shape[0]]
            spawn_xy, yaw, goal = pairs[:, :2], pairs[:, 2], pairs[:, 3].long()
        elif self.cfg.sgs:
            if self.sgs is None:
                self._init_sgs()
            bank_rows = self.sgs.sample(n)
            self.sgs_row[env_ids] = bank_rows
            b = self.bank
            spawn_xy, yaw, goal = b["spawn_xy"][bank_rows], b["yaw"][bank_rows], b["goal"][bank_rows]
        else:
            spawn_xy, yaw, goal = self.sample_pairs(n, near_goal_prob=self.cfg.near_goal_prob)
        self.goal_ids[env_ids] = goal
        self.pos_command_w[env_ids, :2] = self.nav.goal_xy[goal]
        self.pos_command_w[env_ids, 2] = 0.0
        if bank_rows is not None:
            self.goal_yaw[env_ids] = self.bank["goal_yaw"][bank_rows]
        elif self.cfg.dock:   # without docking, keep the random stream (and so the sampled episodes) unchanged
            self.goal_yaw[env_ids] = self._sample_goal_yaw(goal, rows if self.eval_pairs is not None else None)
        self.dock_steps[env_ids] = 0
        self.chain_count[env_ids] = 0
        self.last_dock_phi[env_ids] = self._dock_phi(spawn_xy, yaw, env_ids)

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
            if bank_rows is not None:
                bxy, byaw, bact = self._bank_obstacles(env_ids, bank_rows)
            else:
                if self.eval_pairs is not None and self.eval_obstacles is not None:
                    r = rows % self.eval_pairs.shape[0]
                    bxy, byaw, bact = (x[r] for x in self.eval_obstacles)
                else:
                    bxy, byaw, bact = self.sample_obstacles(spawn_xy, goal)
                bxy, byaw, bact = self._spawn_dynamic(
                    env_ids, spawn_xy, goal, bxy.clone(), byaw.clone(), bact.clone(),
                    rows=(rows % self.eval_pairs.shape[0]) if self.eval_pairs is not None else None,
                )
            self._place_boxes(env_ids, bxy, byaw, bact)
            self.box_vel[env_ids] = 0.0
            self._update_route_fields(env_ids, goal, bxy, byaw, bact & ~self.dynamic)
        else:
            self.route_field[env_ids] = self.nav.fields[goal]

        i, j = self.nav.xy_to_cell(spawn_xy)
        d0 = self.route_field[env_ids, i, j] * self.nav.res
        self.last_geodesic[env_ids] = d0
        self.start_geodesic[env_ids] = d0.clamp_min(0.1)

    def chain_goal(self, env_ids: torch.Tensor, generator: torch.Generator | None = None,
                   resample: bool = False, ahead: bool = False) -> None:
        """Next goal from where the robots stand (geodesic distance in ``goal_dist_range``), without a reset.

        The robot and its memory stay as they are; the boxes and moving agents too, unless
        ``resample`` places new ones along the new route. ``ahead`` prefers goals whose shortest route
        starts in front of the robot (no turning around). The route fields, progress and docking state
        restart for the new goal.
        """
        n = len(env_ids)
        if n == 0:
            return
        nav, G = self.nav, self.nav.goal_cells.shape[0]
        xy = self.robot.data.root_pos_w.torch[env_ids, :2]
        d = nav.geodesic(torch.arange(G, device=self.device).repeat(n), xy.repeat_interleave(G, dim=0)).view(n, G)
        lo, hi = self.cfg.goal_dist_range
        w = ((d >= lo) & (d <= hi)).float()
        w = torch.where(w.sum(1, keepdim=True) > 0, w, (d > 1.0).float())
        if self.boxes:
            q = _box_local(nav.goal_xy.view(1, G, 1, 2).expand(n, G, 1, 2), self.box_xy[env_ids], self.box_yaw[env_ids])
            gap = torch.linalg.norm((q.abs() - self.box_half[:, :2]).clamp_min(0.0), dim=-1)
            static = (self.box_active[env_ids] & ~self.dynamic).unsqueeze(1)
            near_box = ((gap < 1.2) & static).any(-1)
            w = torch.where((w * ~near_box).sum(1, keepdim=True) > 0, w * ~near_box, w)
        if ahead:
            first = nav.geodesic_direction(torch.arange(G, device=self.device).repeat(n),
                                           xy.repeat_interleave(G, dim=0)).view(n, G, 2)
            yaw = self.robot_yaw()[env_ids]
            fwd = (first[..., 0] * torch.cos(yaw).unsqueeze(1) + first[..., 1] * torch.sin(yaw).unsqueeze(1)) > 0.3
            w = torch.where((w * fwd).sum(1, keepdim=True) > 0, w * fwd, w)
        goal = torch.multinomial(w + 1e-9, 1, generator=generator).squeeze(1)
        if resample and self.boxes:
            bxy, byaw, bact = self.sample_obstacles(xy, goal, generator)
            bxy, byaw, bact = self._spawn_dynamic(env_ids, xy, goal, bxy.clone(), byaw.clone(), bact.clone())
            self._place_boxes(env_ids, bxy, byaw, bact)
            self.box_vel[env_ids] = 0.0
        self._assign_goal(env_ids, goal)

    def set_goal(self, env_ids: torch.Tensor, xy: torch.Tensor, yaw: torch.Tensor | None = None) -> torch.Tensor:
        """Goal at an arbitrary floor point (e.g. picked on the camera image), without a reset.

        The policy sees exactly ``xy``; route fields and metrics use the nearest goal cell. Without
        ``yaw`` the dock heading is the approach direction. Returns the distance to that cell [m].
        """
        d = torch.cdist(xy.float(), self.nav.goal_xy)
        snap, goal = d.min(dim=1)
        if yaw is None:
            delta = xy - self.robot.data.root_pos_w.torch[env_ids, :2]
            yaw = torch.atan2(delta[:, 1], delta[:, 0])
        self._assign_goal(env_ids, goal, xy, yaw)
        return snap

    def place_static_box(self, env_id: int, k: int, xy: torch.Tensor | None, yaw: float = 0.0) -> None:
        """Put static slot ``k`` of env ``env_id`` at ``xy`` (``None`` removes it), e.g. from an operator UI;
        the route field follows."""
        e = torch.tensor([env_id], dtype=torch.long, device=self.device)
        on = xy is not None
        if on:
            self.box_xy[env_id, k] = xy.to(self.device)
            self.box_yaw[env_id, k] = yaw
        self.box_active[env_id, k] = on
        pose = torch.zeros(1, 7, device=self.device)
        pose[0, :2] = self.box_xy[env_id, k]
        pose[0, 2] = float(self.box_half[k, 2]) if on else -10.0
        z = torch.zeros(1, device=self.device)
        pose[:, 3:7] = math_utils.quat_from_euler_xyz(z, z, self.box_yaw[env_id, k].view(1))
        self.boxes[k].write_root_pose_to_sim_index(root_pose=pose, env_ids=e)
        self._update_route_fields(e, self.goal_ids[e], self.box_xy[e], self.box_yaw[e], self.box_active[e] & ~self.dynamic)

    def _assign_goal(self, env_ids: torch.Tensor, goal: torch.Tensor,
                     xy: torch.Tensor | None = None, yaw: torch.Tensor | None = None) -> None:
        nav = self.nav
        self.goal_ids[env_ids] = goal
        self.pos_command_w[env_ids, :2] = nav.goal_xy[goal] if xy is None else xy
        if self.cfg.dock:
            self.goal_yaw[env_ids] = self._sample_goal_yaw(goal, None) if yaw is None else yaw
        self.dock_steps[env_ids] = 0
        if self.boxes:
            self._update_route_fields(env_ids, goal, self.box_xy[env_ids], self.box_yaw[env_ids],
                                      self.box_active[env_ids] & ~self.dynamic)
        else:
            self.route_field[env_ids] = nav.fields[goal]
        geo = self.route_geodesic()[env_ids]
        self.last_geodesic[env_ids] = geo
        self.start_geodesic[env_ids] = geo.clamp_min(0.1)
        self.last_dock_phi[env_ids] = self._dock_phi()[env_ids]

    def _update_command(self):
        self._move_dynamic(self._env.step_dt)
        target = self.pos_command_w - self.robot.data.root_pos_w.torch[:, :3]
        target[:, 2] = 0.0
        local = math_utils.quat_apply_inverse(math_utils.yaw_quat(self.robot.data.root_quat_w.torch), target)
        self.pos_command_b[:, :2] = local[:, :2]
        self.pos_command_b[:, 2] = torch.linalg.norm(local[:, :2], dim=1)

    def _update_metrics(self):
        xy = self.robot.data.root_pos_w.torch[:, :2]
        self.metrics["error_pos"] = torch.linalg.norm(self.pos_command_w[:, :2] - xy, dim=1)
        self.metrics["error_yaw"] = self.yaw_error().abs()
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

    # -- docking (goal pose: position and heading) ------------------------
    def robot_yaw(self) -> torch.Tensor:
        return math_utils.euler_xyz_from_quat(self.robot.data.root_quat_w.torch)[2]

    def yaw_error(self) -> torch.Tensor:
        """Goal heading minus robot heading, wrapped to [-pi, pi]."""
        return math_utils.wrap_to_pi(self.goal_yaw - self.robot_yaw())

    def _sample_goal_yaw(self, goal: torch.Tensor, rows: torch.Tensor | None) -> torch.Tensor:
        """Facing the nearest rack (share ``dock_face_prob``, +-10 deg) or uniform; fixed per row in evaluation."""
        n = goal.shape[0]
        if rows is None:
            u = torch.rand(n, 3, device=self.device)
        else:
            k = rows.double().unsqueeze(1) * torch.tensor([12.9898, 78.233, 37.719], device=self.device, dtype=torch.float64)
            u = torch.frac(torch.sin(k) * 43758.5453).abs().float()
        face = self.nav.goal_face_yaw[goal] + (2 * u[:, 1] - 1) * math.radians(10.0)
        rand = (2 * u[:, 2] - 1) * math.pi
        return math_utils.wrap_to_pi(torch.where(u[:, 0] < self.cfg.dock_face_prob, face, rand))

    def dock_tolerance(self) -> tuple[float, float, int]:
        """Current (radius [m], yaw tolerance [rad], hold [steps]); geometric from the start to the final values."""
        L = self.dock_level
        (r0, r1), (y0, y1) = self.cfg.dock_radius, self.cfg.dock_yaw_tol_deg
        hold = int(round(L * self.cfg.dock_hold_s / self._env.step_dt))
        return r0 * (r1 / r0) ** L, math.radians(y0 * (y1 / y0) ** L), hold

    def _dock_phi(self, xy: torch.Tensor | None = None, yaw: torch.Tensor | None = None,
                  env_ids: torch.Tensor | None = None) -> torch.Tensor:
        """Shaping potential: distance up to 1 m plus heading error, phased in over the last ``dock_yaw_gate`` [m]."""
        ids = slice(None) if env_ids is None else env_ids
        xy = self.robot.data.root_pos_w.torch[:, :2] if xy is None else xy
        yaw = self.robot_yaw() if yaw is None else yaw
        d = torch.linalg.norm(self.pos_command_w[ids, :2] - xy, dim=1).clamp(max=1.0)
        e = math_utils.wrap_to_pi(self.goal_yaw[ids] - yaw).abs()
        gate = (1.0 - d / self.cfg.dock_yaw_gate).clamp(0.0, 1.0)
        return d + self.cfg.dock_yaw_weight * e * gate

    def dock_progress(self) -> torch.Tensor:
        phi = self._dock_phi()
        delta = self.last_dock_phi - phi
        self.last_dock_phi = phi
        return delta.clamp(-0.5, 0.5)

    def docked(self) -> torch.Tensor:
        """Inside the position and heading tolerance for the required number of consecutive steps."""
        radius, yaw_tol, hold = self.dock_tolerance()
        inside = (self.goal_distance() < radius) & (self.yaw_error().abs() < yaw_tol)
        self.dock_steps = torch.where(inside, self.dock_steps + 1, torch.zeros_like(self.dock_steps))
        return self.dock_steps > hold

    def update_obstacle_curriculum(self, bad: torch.Tensor, batch: int = 512) -> None:
        """More boxes and people while few episodes end in a collision or fall, fewer when many do."""
        if bad.numel() == 0:
            return
        self._obst_ends += int(bad.numel())
        self._obst_bad += int(bad.sum())
        if self._obst_ends >= batch:
            rate = self._obst_bad / self._obst_ends
            step = self.cfg.obstacle_level_step
            if rate < self.cfg.obstacle_promote:
                self.obstacle_level = min(1.0, self.obstacle_level + step)
            elif rate > self.cfg.obstacle_demote:
                self.obstacle_level = max(self.cfg.obstacle_level_init, self.obstacle_level - step)
            self._obst_ends = self._obst_bad = 0

    def update_dock_curriculum(self, success: torch.Tensor, batch: int = 512) -> None:
        """Tighten the tolerance when most recent episodes succeed, loosen it when few do."""
        if self.cfg.dock_level is not None or success.numel() == 0:
            return
        self._dock_ends += int(success.numel())
        self._dock_hits += int(success.sum())
        if self._dock_ends >= batch:
            rate = self._dock_hits / self._dock_ends
            step = self.cfg.dock_level_step
            if rate > self.cfg.dock_promote:
                self.dock_level = min(1.0, self.dock_level + step)
            elif rate < self.cfg.dock_demote:
                self.dock_level = max(0.0, self.dock_level - step)
            self._dock_ends = self._dock_hits = 0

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
        # arrow: the goal heading when docking, otherwise from the goal towards the robot
        d = self.robot.data.root_pos_w.torch[:, :2] - pos[:, :2]
        yaw = self.goal_yaw if self.cfg.dock else torch.atan2(d[:, 1], d[:, 0])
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
    route_rack_soft: float = 0.0
    route_rack_soft_cost: float = 0.0
    """Cells with scan clearance below ``route_rack_soft`` [m] cost up to ``route_rack_soft_cost`` more (0 = off)."""
    box_pass_radius: float = 0.4
    """Boxes are placed only where a disc of this radius [m] still reaches the goal."""
    box_names: tuple[str, ...] = tuple(f"box_{k}" for k in range(11))
    dynamic_prob: float = 0.7
    """Probability that each moving slot (person, person, AMR) present in the scene is used in an episode."""
    dynamic_head_on: float = 0.6
    """Share of moving obstacles that walk towards the robot's start; the rest cross to random places."""
    dynamic_min_ahead: float = 3.0
    """Moving obstacles start at least this far along the robot's route [m]."""
    box_min_ahead: float = 1.3
    """Static boxes stand at least this far along the robot's route [m]."""
    dynamic_attentive: float = 0.5
    """Share that stop while the robot is right in front of them; the rest ignore it."""
    dynamic_yield_dist: float = 1.2
    dynamic_react: float = 0.0
    """Share that sidestep the robot (social-force style) instead of stopping or ignoring it."""
    scene_layout: str = "stress"
    """"stress": boxes and people staged on the robot's route; "realistic": 2-4 pallets parked against the
    racks away from the goal, people on long trips that start 5-15 m away."""
    dynamic_model: str = "script"
    """"script": rule-based walkers (attentive / reacting / ignoring); "sfm": social-force pedestrians that
    all react to the robot, to each other and to racks and boxes (Helbing and Molnar; Moussaid et al.)."""
    sfm_tau: float = 0.5
    """Relaxation time towards the desired velocity [s]."""
    sfm_robot: tuple[float, float] = (2.5, 0.45)
    """Repulsion from the robot: strength [m/s^2], range [m] (larger than between people: they give way)."""
    sfm_agent: tuple[float, float] = (1.8, 0.35)
    sfm_wall: tuple[float, float] = (3.0, 0.15)
    sfm_lambda: float = 0.35
    """Anisotropy: weight of interactions behind the agent relative to in front."""
    dynamic_react_dist: float = 2.5
    """A reacting agent veers away while the robot is ahead of it within this distance [m] ..."""
    dynamic_react_lateral: float = 1.2
    """... and less than this far off its walking line [m]."""
    crowd_level_init: float = 1.0
    """Start (and lowest) level of :func:`crowd_curriculum`; 1 = off. Low levels slow the agents to
    ``crowd_speed_min`` of their speed and make more of them react."""
    crowd_speed_min: float = 0.5
    crowd_level_step: float = 0.05
    crowd_promote: float = 0.06
    crowd_demote: float = 0.12
    """Level moves by ``crowd_level_step`` per 512 finished episodes when the share ending in a person or
    AMR collision is below / above these."""
    person_speed: tuple[float, float] = (0.5, 1.4)
    amr_speed: tuple[float, float] = (0.4, 1.0)
    dock: bool = False
    """Goal is a pose: success needs position and heading within tolerance, held for ``dock_hold_s``."""
    dock_face_prob: float = 0.7
    """Share of goals whose heading faces the nearest rack or wall; the rest are uniform."""
    dock_radius: tuple[float, float] = (0.5, 0.05)
    dock_yaw_tol_deg: tuple[float, float] = (180.0, 5.0)
    dock_hold_s: float = 1.0
    """Tolerances at curriculum level 0 and 1 (geometric in between); hold grows linearly to ``dock_hold_s``."""
    dock_level: float | None = None
    """Fixed curriculum level (evaluation); None = adapt from ``dock_level_init``."""
    dock_level_init: float = 0.0
    dock_level_step: float = 0.05
    dock_promote: float = 0.7
    dock_demote: float = 0.4
    """Level moves by ``dock_level_step`` per 512 finished episodes when the success rate is above / below these."""
    obstacle_level_init: float = 1.0
    """Start (and lowest) obstacle density for :func:`obstacle_curriculum`; 1 = no curriculum."""
    obstacle_level_step: float = 0.05
    obstacle_promote: float = 0.25
    obstacle_demote: float = 0.4
    """Density moves by ``obstacle_level_step`` per 512 finished episodes when the collision + fall rate is below / above these."""
    dock_yaw_weight: float = 1.0
    """Heading error in the shaping potential [m per rad]."""
    dock_yaw_gate: float = 0.5
    """The heading term grows linearly from this distance to the goal down to zero [m]."""
    chain_prob: float = 0.0
    chain_max: int = 3
    """On success, continue with a new goal from the reached pose with this probability, up to ``chain_max``
    times per episode (training only; evaluation pairs always reset)."""
    near_goal_prob: float = 0.0
    near_goal_range: tuple[float, float] = (0.5, 1.5)
    """Training only: share of routes that start this close to the goal [m], with a random heading."""
    sgs: bool = False
    """Training routes come from a fixed bank of ``sgs_rows`` (spawn, goal, heading, boxes, moving agents),
    drawn by success-guided sampling (:mod:`.sgs`). Boxes in the bank use the full density, so the
    obstacle curriculum only scales the moving agents."""
    sgs_rows: int = 4096
    sgs_history: int = 12
    sgs_target: float = 0.5
    sgs_kappa: float = 5.0
    sgs_eps: float = 1e-3
    sgs_temperature: float = 2.0
    sgs_refresh_every: int = 2048
    sgs_refresh_frac: float = 0.05
    """Every ``sgs_refresh_every`` finished episodes, this share of rows (random) is redrawn."""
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


def goal_pose_fine(env: ManagerBasedRLEnv, command_name: str, scale: float = 0.25) -> torch.Tensor:
    """(sin, cos) of the goal heading error and tanh(offset / ``scale``) in the yaw frame: resolves cm near the goal."""
    term: SceneGoalCommand = env.command_manager.get_term(command_name)
    e = term.yaw_error()
    cmd = term.command
    return torch.cat([torch.sin(e).unsqueeze(1), torch.cos(e).unsqueeze(1), torch.tanh(cmd[:, :2] / scale)], dim=1)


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


@torch.no_grad()
def photo_textures(renderer: GaussianSplatRenderer, nav: NavMap, n: int = 96, size: int = 64,
                   seed: int = 0) -> torch.Tensor:
    """(n, size, size, 3) texture tiles cut from splat views of scanned racks 0.6-1.5 m away.

    The racks hold the warehouse's real cartons, wrap and crates, so inserted boxes can wear them.
    """
    g = torch.Generator(device=nav.device).manual_seed(seed)
    cand = ((nav.clearance > 0.6) & (nav.clearance < 1.5) & nav.free).nonzero()
    cells = cand[torch.randint(0, len(cand), (n,), device=nav.device, generator=g)]
    xy = nav.cell_to_xy(cells)
    yaw = nav._face_nearest_obstacle(cells) + 0.4 * (torch.rand(n, device=nav.device, generator=g) - 0.5)
    z = 0.4 + 0.8 * torch.rand(n, device=nav.device, generator=g)
    c, s = torch.cos(yaw), torch.sin(yaw)
    o, zz = torch.ones_like(c), torch.zeros_like(c)
    R = torch.stack([c, -s, zz, s, c, zz, zz, zz, o], dim=-1).view(-1, 3, 3)
    rgb = renderer.render(torch.cat([xy, z.unsqueeze(1)], dim=1), R)
    rgb = rgb[0] if isinstance(rgb, tuple) else rgb
    H, W = rgb.shape[1:3]
    h = min(H, W) // 2
    crop = rgb[:, H // 2 - h // 2 : H // 2 + h // 2, W // 2 - h // 2 : W // 2 + h // 2]
    tiles = torch.nn.functional.interpolate(crop.permute(0, 3, 1, 2), size=(size, size), mode="bilinear")
    return tiles.permute(0, 2, 3, 1).clamp(0, 1).contiguous()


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
        if self.dr.get("people_sprites", False):
            path = os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "..", "..", "assets", "people", "sprites.npz")
            if not set_person_sprites(os.path.abspath(path), env.device):
                raise FileNotFoundError(f"{path} missing: run scripts/splat/bake_people_sprites.py")
        if self.dr.get("box_photo_prob", 0.0) > 0.0:
            bank = photo_textures(self.renderer, NavMap.get(p["scene_dir"], env.device))
            set_photo_textures(bank, self.dr["box_photo_prob"])
        n = env.num_envs
        xy = self.renderer.means[:: max(1, self.renderer.num_gaussians // 200000), :2].float()
        lighting = LightingDR(n, self.dr, torch.quantile(xy, 0.02, dim=0), torch.quantile(xy, 0.98, dim=0), env.device)
        self.lighting = lighting if lighting.enabled else None
        self.pitch = torch.full((n,), self.base_pitch, device=env.device)
        self.height = torch.zeros(n, device=env.device)
        self.gain = torch.ones(n, 1, 1, 3, device=env.device)
        self.delayed = torch.zeros(n, dtype=torch.bool, device=env.device)
        self.fresh = torch.ones(n, dtype=torch.bool, device=env.device)
        self.prev: dict[str, torch.Tensor] = {}
        mem = dict(p.get("memory") or {})
        self.memory_nominal_cam = bool(mem.pop("nominal_cam", False))
        self.memory = None
        if mem and self.mode == "rgb":
            self.memory = EgoFeatureMemory(n, device=env.device, **mem)
        env._wh_camera = self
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

    def _maybe_write_memory_view(self, rgb: torch.Tensor, every: int = 5, n: int = 4):
        """WH_MEMORY_VIEW=<png path>, per robot (forward = up, robot's left = left):
        camera | seen this step | memory (white = seen now, grey = remembered, red = true boxes,
        green = robot) | 3 feature channels. Writes <path> and <path>_<call>.png."""
        path = os.environ.get("WH_MEMORY_VIEW")
        if not path:
            return
        self._mem_calls = getattr(self, "_mem_calls", 0) + 1
        if self._mem_calls % every:
            return
        import imageio.v2 as imageio

        mem, H = self.memory, rgb.shape[1]
        m = mem.obs()[:n]
        seen = m[:, -1:].expand(-1, 3, -1, -1)
        conf = (0.35 + 0.65 * m[:, -1:]) * (m[:, -2:-1] > 0)
        conf = conf.expand(-1, 3, -1, -1).clone()
        goal: SceneGoalCommand = self._env.command_manager.get_term("goal")
        if goal.boxes:
            xy = self.robot.data.root_pos_w.torch[:n, :2]
            yaw = math_utils.euler_xyz_from_quat(self.robot.data.root_quat_w.torch[:n])[2]
            c, s = torch.cos(yaw).view(-1, 1), torch.sin(yaw).view(-1, 1)
            p = mem.cells.unsqueeze(0)
            w = torch.stack([c * p[..., 0] - s * p[..., 1], s * p[..., 0] + c * p[..., 1]], dim=-1) + xy.unsqueeze(1)
            q = _box_local(w.unsqueeze(2), goal.box_xy[:n], goal.box_yaw[:n])
            inside = ((q.abs() <= goal.box_half[:, :2]).all(-1) & goal.box_active[:n].unsqueeze(1)).any(-1)
            inside = inside.view(-1, 1, mem.S, mem.S)
            red = torch.tensor([1.0, 0.1, 0.1], device=conf.device).view(1, 3, 1, 1)
            conf = torch.where(inside, 0.5 * conf + 0.5 * red, conf)
        r0 = int(mem.back / mem.res)
        conf[:, :, r0 - 1 : r0 + 1, mem.S // 2 - 1 : mem.S // 2 + 1] = torch.tensor([0.1, 0.9, 0.1], device=conf.device).view(1, 3, 1, 1)
        feat = (m[:, :3] / 6 + 0.5).clamp(0, 1) * (m[:, -2:-1] > 0)
        gap = torch.full((rgb[:n].shape[0], H, 4, 3), 0.5, device=rgb.device)
        tiles = [rgb[:n].clamp(0, 1)]
        for img in (seen, conf, feat):
            img = torch.nn.functional.interpolate(img.flip(2).flip(3), size=(H, H), mode="nearest")
            tiles += [gap, img.permute(0, 2, 3, 1)]
        rows = torch.cat(tiles, dim=2)
        sep = torch.full((4, rows.shape[2], 3), 0.5, device=rgb.device)
        out = torch.cat([t for r in rows for t in (r, sep)], dim=0)
        out = (out * 255).byte().cpu().numpy()
        imageio.imwrite(path, out)
        imageio.imwrite(path.replace(".png", f"_{self._mem_calls:03d}.png"), out)

    def reset(self, env_ids: Sequence[int] | None = None):
        if env_ids is None:
            env_ids = slice(None)
        dr = self.dr
        n = self.pitch[env_ids].shape[0]
        dev = self.pitch.device
        self.pitch[env_ids] = self.base_pitch + math.radians(dr.get("cam_pitch_deg", 0.0)) * (2 * torch.rand(n, device=dev) - 1)
        self.height[env_ids] = dr.get("cam_height", 0.0) * (2 * torch.rand(n, device=dev) - 1)
        self.gain[env_ids] = random_gain(n, dr.get("channel_gain", 0.0), dev)
        self.delayed[env_ids] = torch.rand(n, device=dev) < dr.get("delay_prob", 0.0)
        self.fresh[env_ids] = True
        if self.lighting is not None:
            self.lighting.reset(env_ids)
        if self.memory is not None:
            self.memory.reset(env_ids)

    def _delay(self, **outs: torch.Tensor) -> list[torch.Tensor]:
        """Envs drawn as delayed see the previous nav step's frame (the first step after a reset is current)."""
        if not bool(self.delayed.any()):
            return list(outs.values())
        use_prev = self.delayed & ~self.fresh
        res = []
        for key, out in outs.items():
            prev = self.prev.get(key, out)
            self.prev[key] = out.clone()
            res.append(torch.where(use_prev.view(-1, *[1] * (out.dim() - 1)), prev, out))
        self.fresh[:] = False
        return res

    def camera_pose(self, nominal: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """World camera pose; ``nominal`` drops the per-episode pitch / height randomization (calibrated pose)."""
        pos_b = self.robot.data.body_pos_w.torch[:, self.body_idx]
        quat_b = self.robot.data.body_quat_w.torch[:, self.body_idx]
        R_body = math_utils.matrix_from_quat(quat_b)
        offset = self.offset.expand(pos_b.shape[0], 3).clone()
        if not nominal:
            offset[:, 2] += self.height
        pos = pos_b + (R_body @ offset.unsqueeze(-1)).squeeze(-1)
        pitch = torch.full_like(self.pitch, self.base_pitch) if nominal else self.pitch
        cp, sp = torch.cos(pitch), torch.sin(pitch)
        z, o = torch.zeros_like(cp), torch.ones_like(cp)
        R_pitch = torch.stack([cp, z, sp, z, o, z, -sp, z, cp], dim=-1).view(-1, 3, 3)
        return pos, R_body @ R_pitch

    @torch.no_grad()
    def __call__(
        self, env: ManagerBasedRLEnv, scene_dir, mode, body_name, offset, pitch_deg,
        width, height, hfov_deg, max_gaussians, depth_grid, dr, encoder, memory=None,
    ) -> torch.Tensor:
        pos, rot = self.camera_pose()
        with self._timer("render"):
            rgb, depth = self.renderer.render(pos, rot, with_depth=True)
            goal: SceneGoalCommand = env.command_manager.get_term("goal")
            if goal.boxes:
                rgb, depth = composite(
                    rgb, depth, pos, rot, self.renderer.K, goal.box_xy, goal.box_yaw, goal.box_half,
                    goal.box_active, goal.box_color, goal.box_pattern, goal.box_seed, phase=goal.dyn_phase,
                )
        self.last_pose, self.last_depth = (pos, rot), depth
        if self.mode == "rgb":
            if self.lighting is not None:
                rgb = self.lighting(rgb, depth, self.renderer.viewmats(pos, rot), self.renderer.K.view(-1, 3, 3)[0])
            rgb = photometric(rgb, self.gain, self.dr)
            self.last_rgb = rgb
            self._maybe_write_live_view(rgb)
            with self._timer("encode"):
                if self.memory is None:
                    return self._delay(out=self.encoder(rgb))[0]
                feats, fmap = self.encoder.features_and_patches(rgb, self.memory.C)
                if self.memory_nominal_cam:
                    pos, rot = self.camera_pose(nominal=True)
                feats, fmap, V = self._delay(out=feats, fmap=fmap, view=self.renderer.viewmats(pos, rot))
            with self._timer("memory"):
                root = self.robot.data
                yaw = math_utils.euler_xyz_from_quat(root.root_quat_w.torch)[2]
                self.memory.step(root.root_pos_w.torch[:, :2], yaw, fmap, V, self.renderer.K,
                                 self.camera.width, self.camera.height, image=rgb)
            self._maybe_write_memory_view(rgb)
            return feats
        self.last_rgb = rgb
        # min-pool so thin obstacles survive the downsampling
        d = depth.clamp(0.0, 10.0)
        d = d + 0.03 * torch.randn_like(d) * d  # multiplicative depth noise
        pooled = -torch.nn.functional.adaptive_max_pool2d(-d.unsqueeze(1), tuple(depth_grid))
        return self._delay(out=(pooled.flatten(1) / 10.0).clamp(0.0, 1.0))[0]


def ego_memory(env: ManagerBasedRLEnv) -> torch.Tensor:
    """(n, C + 2, S, S) ego-centric BEV feature memory written by the ``splat_camera`` term."""
    return env._wh_camera.memory.obs()


def base_lin_vel_est(env: ManagerBasedRLEnv, std: float, bias_std: float) -> torch.Tensor:
    """Body-frame linear velocity as an onboard estimator (lidar or leg odometry) would give it:
    the true value plus a bias drawn per episode and white noise [m/s]."""
    v = env.scene["robot"].data.root_lin_vel_b.torch
    bias = getattr(env, "_wh_vel_bias", None)
    if bias is None:
        bias = env._wh_vel_bias = torch.zeros_like(v)
    new = env.episode_length_buf == 0
    if bool(new.any()):
        bias[new] = bias_std * torch.randn(int(new.sum()), v.shape[1], device=v.device)
    return v + bias + std * torch.randn_like(v)


def occupancy_grid(env: ManagerBasedRLEnv, command_name: str, size: int = 16, res: float = 0.25,
                   back: float = 1.0) -> torch.Tensor:
    """Privileged (teacher only): true occupancy (racks, walls, boxes, people) on a ``size`` x ``size``
    yaw-aligned grid of ``res`` cells starting ``back`` m behind the robot, flattened, row = forward."""
    goal: SceneGoalCommand = env.command_manager.get_term(command_name)
    data, nav = goal.robot.data, goal.nav
    dev = env.device
    x = -back + (torch.arange(size, device=dev) + 0.5) * res
    y = -0.5 * size * res + (torch.arange(size, device=dev) + 0.5) * res
    cells = torch.stack(torch.meshgrid(x, y, indexing="ij"), dim=-1).view(-1, 2)
    xy = data.root_pos_w.torch[:, :2]
    yaw = math_utils.euler_xyz_from_quat(data.root_quat_w.torch)[2]
    c, s = torch.cos(yaw).unsqueeze(1), torch.sin(yaw).unsqueeze(1)
    w = torch.stack([xy[:, :1] + c * cells[:, 0] - s * cells[:, 1],
                     xy[:, 1:] + s * cells[:, 0] + c * cells[:, 1]], dim=-1)                # (n, size*size, 2)
    ij = torch.floor((w - nav.origin) / nav.res).long()
    H, W = nav.shape
    inside = (ij[..., 0] >= 0) & (ij[..., 0] < H) & (ij[..., 1] >= 0) & (ij[..., 1] < W)
    occ = ~inside | (nav.clearance[ij[..., 0].clamp(0, H - 1), ij[..., 1].clamp(0, W - 1)] < 0.05)
    if goal.boxes:
        q = _box_local(w.unsqueeze(2), goal.box_xy, goal.box_yaw)
        occ |= ((q.abs() <= goal.box_half[:, :2]).all(dim=-1) & goal.box_active.unsqueeze(1)).any(dim=-1)
    return occ.float()


def agents_in_body(env: ManagerBasedRLEnv, command_name: str, scale: float = 4.0) -> torch.Tensor:
    """Privileged (teacher only): per moving-agent slot (active, x / scale, y / scale, vx, vy) in the
    robot's yaw frame; zeros for inactive slots."""
    goal: SceneGoalCommand = env.command_manager.get_term(command_name)
    n = env.num_envs
    k = goal.dynamic.nonzero().flatten() if goal.boxes else torch.zeros(0, dtype=torch.long, device=env.device)
    if len(k) == 0:
        return torch.zeros(n, 0, device=env.device)
    data = goal.robot.data
    yaw = math_utils.euler_xyz_from_quat(data.root_quat_w.torch)[2]
    c, s = torch.cos(yaw).unsqueeze(1), torch.sin(yaw).unsqueeze(1)

    def to_body(v):
        return torch.stack([c * v[..., 0] + s * v[..., 1], -s * v[..., 0] + c * v[..., 1]], dim=-1)

    rel = to_body(goal.box_xy[:, k] - data.root_pos_w.torch[:, None, :2]) / scale
    vel = to_body(goal.box_vel[:, k] - data.root_lin_vel_w.torch[:, None, :2])
    act = goal.box_active[:, k].float().unsqueeze(-1)
    return (torch.cat([act, rel, vel], dim=-1) * act).flatten(1)


def hazard_target(env: ManagerBasedRLEnv, pool: int = 2, forecast_s: float = 0.0) -> torch.Tensor:
    """(n, C, S / pool, S / pool) true occupancy of the memory grid: racks and walls, boxes, people.

    Label for the actor's auxiliary hazard head only (group ``hazard``), never an actor input.
    Cells use the memory's own layout; a coarse cell is occupied if any fine cell in it is.
    With ``forecast_s`` > 0 a second channel (C = 2) holds the occupancy ``forecast_s`` later, the
    moving agents advanced at their current velocity and the robot frame kept (LOOP-style forecast).
    """
    mem = env._wh_camera.memory
    goal: SceneGoalCommand = env.command_manager.get_term("goal")
    data, nav = goal.robot.data, goal.nav
    xy = data.root_pos_w.torch[:, :2]
    yaw = math_utils.euler_xyz_from_quat(data.root_quat_w.torch)[2]
    c, s = torch.cos(yaw).unsqueeze(1), torch.sin(yaw).unsqueeze(1)
    cx, cy = mem.cells[:, 0].unsqueeze(0), mem.cells[:, 1].unsqueeze(0)
    w = torch.stack([xy[:, :1] + c * cx - s * cy, xy[:, 1:] + s * cx + c * cy], dim=-1)   # (n, S*S, 2)
    ij = torch.floor((w - nav.origin) / nav.res).long()
    H, W = nav.shape
    inside = (ij[..., 0] >= 0) & (ij[..., 0] < H) & (ij[..., 1] >= 0) & (ij[..., 1] < W)
    occ = ~inside | (nav.clearance[ij[..., 0].clamp(0, H - 1), ij[..., 1].clamp(0, W - 1)] < 0.05)
    chans = [occ]
    if goal.boxes:
        q = _box_local(w.unsqueeze(2), goal.box_xy, goal.box_yaw)                         # (n, S*S, K, 2)
        chans[0] = occ | ((q.abs() <= goal.box_half[:, :2]).all(dim=-1) & goal.box_active.unsqueeze(1)).any(dim=-1)
        if forecast_s > 0.0:
            future = goal.box_xy + forecast_s * goal.box_vel * goal.dynamic.view(1, -1, 1)
            q = _box_local(w.unsqueeze(2), future, goal.box_yaw)
            chans.append(occ | ((q.abs() <= goal.box_half[:, :2]).all(dim=-1) & goal.box_active.unsqueeze(1)).any(dim=-1))
    elif forecast_s > 0.0:
        chans.append(occ)
    occ = torch.stack(chans, dim=1).float().view(-1, len(chans), mem.S, mem.S)
    return torch.nn.functional.max_pool2d(occ, pool)


# ---------------------------------------------------------------------------
# Rewards / terminations
# ---------------------------------------------------------------------------

def geodesic_progress(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    term: SceneGoalCommand = env.command_manager.get_term(command_name)
    return term.progress()


def obstacle_proximity(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, margin: float, max_distance: float) -> torch.Tensor:
    d = _ray_distances(env, sensor_cfg, max_distance).min(dim=1).values
    return torch.relu(margin - d) / margin


def foot_box_proximity(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, command_name: str, margin: float) -> torch.Tensor:
    """Privileged dense pre-contact penalty: the closest foot's gap to an unscanned box footprint, in (0, 1]."""
    goal: SceneGoalCommand = env.command_manager.get_term(command_name)
    if not goal.boxes:
        return torch.zeros(env.num_envs, device=env.device)
    feet = goal.robot.data.body_pos_w.torch[:, asset_cfg.body_ids, :2]                     # (n, F, 2)
    q = _box_local(feet.unsqueeze(2), goal.box_xy, goal.box_yaw)                            # (n, F, K, 2)
    d = torch.linalg.norm((q.abs() - goal.box_half[:, :2]).clamp_min(0.0), dim=-1)
    d = torch.where(goal.box_active.unsqueeze(1), d, torch.full_like(d, 1e3))
    return torch.relu(margin - d.amin(dim=(1, 2))) / margin


def limb_gaps(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, command_name: str = "goal") -> torch.Tensor:
    """(n, L) planar gap [m] of each body in ``asset_cfg`` (knees, wrists) to the nearest scanned rack or
    wall, box or moving agent. The route and the box placement treat the robot as a 0.4 m disc; the
    swinging arms and lifted knees reach past it and make most first contacts."""
    goal: SceneGoalCommand = env.command_manager.get_term(command_name)
    p = goal.robot.data.body_pos_w.torch[:, asset_cfg.body_ids, :2]                         # (n, L, 2)
    nav = goal.nav
    ij = torch.floor((p - nav.origin) / nav.res).long()
    gap = nav.clearance[ij[..., 0].clamp(0, nav.shape[0] - 1), ij[..., 1].clamp(0, nav.shape[1] - 1)]
    if goal.boxes:
        q = _box_local(p.unsqueeze(2), goal.box_xy, goal.box_yaw)                            # (n, L, K, 2)
        d = torch.linalg.norm((q.abs() - goal.box_half[:, :2]).clamp_min(0.0), dim=-1)
        d = torch.where(goal.box_active.unsqueeze(1), d, torch.full_like(d, 1e3))
        gap = torch.minimum(gap, d.amin(dim=-1))
    return gap


GOAL_CLEAR_FREE = 0.6   # [m] around the goal without clearance penalties (dock tolerance 0.3 m plus slack)


def limb_clearance(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, command_name: str, margin: float) -> torch.Tensor:
    """Privileged dense penalty: how far knees and wrists are inside ``margin`` of an obstacle, mean over bodies, in [0, 1].
    Off within GOAL_CLEAR_FREE m of the goal: 22 % of goals face a rack closer than the margin."""
    term: SceneGoalCommand = env.command_manager.get_term(command_name)
    far = (term.goal_distance() > GOAL_CLEAR_FREE).float()
    return far * (torch.relu(margin - limb_gaps(env, asset_cfg, command_name)) / margin).mean(dim=1)


def limb_gaps_obs(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, command_name: str = "goal",
                  cap: float = 1.0) -> torch.Tensor:
    """Privileged (critic): ``limb_gaps`` capped at ``cap`` m."""
    return limb_gaps(env, asset_cfg, command_name).clamp(max=cap)


def agent_proximity(env: ManagerBasedRLEnv, command_name: str, margin: float) -> torch.Tensor:
    """Privileged dense penalty: how far the root is inside ``margin`` of a moving agent's footprint, in [0, 1]."""
    goal: SceneGoalCommand = env.command_manager.get_term(command_name)
    if not goal.boxes or not bool(goal.dynamic.any()):
        return torch.zeros(env.num_envs, device=env.device)
    xy = goal.robot.data.root_pos_w.torch[:, None, None, :2]
    q = _box_local(xy, goal.box_xy, goal.box_yaw)[:, 0]                                       # (n, K, 2)
    d = torch.linalg.norm((q.abs() - goal.box_half[:, :2]).clamp_min(0.0), dim=-1)
    d = torch.where(goal.box_active & goal.dynamic, d, torch.full_like(d, 1e3))
    return torch.relu(margin - d.amin(dim=1)) / margin


def social_proximity(env: ManagerBasedRLEnv, command_name: str, alpha: float, max_dist: float,
                     half_fov_deg: float) -> torch.Tensor:
    """SNAP-style social cost: sum of exp(-alpha * gap) over moving agents within ``max_dist`` and the view cone."""
    goal: SceneGoalCommand = env.command_manager.get_term(command_name)
    if not goal.boxes or not bool(goal.dynamic.any()):
        return torch.zeros(env.num_envs, device=env.device)
    xy = goal.robot.data.root_pos_w.torch[:, None, None, :2]
    q = _box_local(xy, goal.box_xy, goal.box_yaw)[:, 0]                                       # (n, K, 2)
    gap = torch.linalg.norm((q.abs() - goal.box_half[:, :2]).clamp_min(0.0), dim=-1)
    rel = goal.box_xy - xy[:, 0]                                                               # (n, K, 2)
    yaw = goal.robot_yaw().unsqueeze(1)
    bearing = torch.atan2(rel[..., 1], rel[..., 0]) - yaw
    bearing = torch.atan2(torch.sin(bearing), torch.cos(bearing))
    seen = goal.box_active & goal.dynamic & (gap < max_dist) & (bearing.abs() < math.radians(half_fov_deg))
    return (torch.exp(-alpha * gap) * seen).sum(dim=1)


def agent_speed(env: ManagerBasedRLEnv, command_name: str, margin: float, v_ref: float = 0.4) -> torch.Tensor:
    """``agent_proximity`` times the root's planar speed / ``v_ref``: walking fast next to a moving agent."""
    goal: SceneGoalCommand = env.command_manager.get_term(command_name)
    speed = torch.linalg.norm(goal.robot.data.root_lin_vel_b.torch[:, :2], dim=-1)
    return agent_proximity(env, command_name, margin) * (speed / v_ref).clamp(max=1.5)


def dock_progress(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Decrease of the docking potential (distance within 1 m, heading error near the goal) [m]."""
    term: SceneGoalCommand = env.command_manager.get_term(command_name)
    return term.dock_progress()


def goal_reached(env: ManagerBasedRLEnv, command_name: str, radius: float) -> torch.Tensor:
    """Within ``radius``; with docking, the command's current pose tolerance and hold instead."""
    term: SceneGoalCommand = env.command_manager.get_term(command_name)
    reached = term.docked() if term.cfg.dock else term.goal_distance() < radius
    term.chained_now[:] = False
    if term.cfg.chain_prob > 0.0 and term.eval_pairs is None and bool(reached.any()):
        chain = reached & (torch.rand(env.num_envs, device=env.device) < term.cfg.chain_prob) \
            & (term.chain_count < term.cfg.chain_max)
        ids = chain.nonzero().flatten()
        if len(ids):
            term.sgs_record(ids, torch.ones(len(ids), dtype=torch.bool, device=env.device))
            term.chain_goal(ids)
            term.chain_count[ids] += 1
            term.chained_now[ids] = True
            env.episode_length_buf[ids] = 0
            term.update_dock_curriculum(torch.ones(len(ids), dtype=torch.bool, device=env.device))
            term.update_obstacle_curriculum(torch.zeros(len(ids), dtype=torch.bool, device=env.device))
            reached = reached & ~chain
    return reached


def waypoint_reached(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """1 where a goal was reached this step and the episode went on with a new one (the chained success)."""
    term: SceneGoalCommand = env.command_manager.get_term(command_name)
    return term.chained_now.float()


def rack_clearance(env: ManagerBasedRLEnv, command_name: str, margin: float) -> torch.Tensor:
    """Privileged: how far the root is inside ``margin`` of a scanned rack or wall (scene map), in [0, 1].
    Off within GOAL_CLEAR_FREE m of the goal, where docking at a rack needs to be closer than the margin."""
    term: SceneGoalCommand = env.command_manager.get_term(command_name)
    i, j = term.nav.xy_to_cell(term.robot.data.root_pos_w.torch[:, :2])
    far = (term.goal_distance() > GOAL_CLEAR_FREE).float()
    return far * torch.relu(margin - term.nav.clearance[i, j]) / margin


def dock_curriculum(env: ManagerBasedRLEnv, env_ids: Sequence[int], command_name: str) -> dict[str, float]:
    """Adapts the docking tolerance to the success rate of the episodes ending now."""
    term: SceneGoalCommand = env.command_manager.get_term(command_name)
    if env.common_step_counter > 0:     # the initial reset of all envs is not an episode end
        ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
        term.update_dock_curriculum(env.termination_manager.get_term("goal_reached")[ids])
    radius, yaw_tol, hold = term.dock_tolerance()
    return {"level": term.dock_level, "radius_m": radius, "yaw_tol_deg": math.degrees(yaw_tol), "hold_steps": hold}


def obstacle_curriculum(env: ManagerBasedRLEnv, env_ids: Sequence[int], command_name: str) -> float:
    """Adapts the obstacle density to the collision and fall rate of the episodes ending now."""
    term: SceneGoalCommand = env.command_manager.get_term(command_name)
    if env.common_step_counter > 0:
        ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
        tm = env.termination_manager
        bad = tm.get_term("collision")[ids] | tm.get_term("fall_tilt")[ids] | tm.get_term("fall_height")[ids]
        term.update_obstacle_curriculum(bad)
    return term.obstacle_level


def sgs_curriculum(env: ManagerBasedRLEnv, env_ids: Sequence[int], command_name: str) -> dict[str, float]:
    """Records the episodes ending now in the success-guided route sampler and logs its state."""
    term: SceneGoalCommand = env.command_manager.get_term(command_name)
    if env.common_step_counter > 0:
        ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
        term.sgs_record(ids, env.termination_manager.get_term("goal_reached")[ids])
    return term.sgs.stats() if term.sgs is not None else {}


HIT_WITH = ("rack", "box", "person", "amr", "floor", "other")
BODY_GROUPS = (("arm", ("shoulder", "elbow", "wrist", "hand", "hand_palm")), ("knee", ("knee",)),
               ("torso", ("torso", "waist", "pelvis", "head")), ("leg", ("hip",)))


def collision_partner(env: ManagerBasedRLEnv, env_ids: torch.Tensor, sensor_cfg: SceneEntityCfg,
                      command_name: str = "goal") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(sensor body index, ``HIT_WITH`` index, gap [m]) of the strongest non-foot contact of ``env_ids``.

    The partner is the nearest of scanned rack/wall (scene map), static box, person and AMR at that body's
    position; a body at floor height with nothing within 0.3 m hit the floor. Call before the reset.
    """
    goal: SceneGoalCommand = env.command_manager.get_term(command_name)
    sensor = env.scene.sensors[sensor_cfg.name]
    ids = sensor_cfg.body_ids
    ids = torch.arange(len(sensor.body_names), device=env.device) if isinstance(ids, slice) \
        else torch.as_tensor(ids, device=env.device)
    if not hasattr(env, "_wh_contact_robot_ids"):
        env._wh_contact_robot_ids = torch.tensor(
            [goal.robot.body_names.index(sensor.body_names[int(i)]) for i in ids], device=env.device)
    f = torch.linalg.norm(sensor.data.net_forces_w_history.torch[env_ids][:, :, ids], dim=-1).max(dim=1).values
    b = f.argmax(dim=1)
    p = goal.robot.data.body_pos_w.torch[env_ids, env._wh_contact_robot_ids[b]]
    nav = goal.nav
    ij = torch.floor((p[:, :2] - nav.origin) / nav.res).long()
    far = torch.full((len(env_ids),), 99.0, device=env.device)
    d = [nav.clearance[ij[:, 0].clamp(0, nav.shape[0] - 1), ij[:, 1].clamp(0, nav.shape[1] - 1)], far, far, far]
    if goal.boxes:
        q = _box_local(p[:, None, None, :2], goal.box_xy[env_ids], goal.box_yaw[env_ids])[:, 0]
        gap = torch.linalg.norm((q.abs() - goal.box_half[:, :2]).clamp_min(0.0), dim=-1)
        active = goal.box_active[env_ids]
        amr = goal.box_slots == DYNAMIC_SLOTS[-1]
        for k, mask in enumerate((~goal.dynamic, goal.dynamic & ~amr, amr), start=1):
            d[k] = torch.where(active & mask, gap, torch.full_like(gap, 99.0)).min(dim=1).values
    gap, kind = torch.stack(d, dim=1).min(dim=1)
    kind = torch.where(gap > 0.3, torch.where(p[:, 2] < 0.15, 4, 5), kind)
    return ids[b], kind, gap


def _in_contact(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, threshold: float) -> torch.Tensor:
    sensor = env.scene.sensors[sensor_cfg.name]
    f = torch.linalg.norm(sensor.data.net_forces_w_history.torch[:, :, sensor_cfg.body_ids], dim=-1)
    return (f.max(dim=1).values > threshold).any(dim=1)


def sustained_contact(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, threshold: float,
                      soft_steps: int, hard_threshold: float = 300.0) -> torch.Tensor:
    """Collision termination that lets brief contacts go: ends the episode once a non-foot body has been
    in contact for more than ``soft_steps`` nav steps in a row, or on any contact above ``hard_threshold`` N.
    ``soft_steps`` = 0 is the strict rule (first contact ends the episode), used for evaluation."""
    contact = _in_contact(env, sensor_cfg, threshold)
    if soft_steps <= 0:
        return contact
    if not hasattr(env, "_wh_contact_run"):
        env._wh_contact_run = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    run = env._wh_contact_run
    run[env.episode_length_buf <= 1] = 0
    run[:] = torch.where(contact, run + 1, torch.zeros_like(run))
    sensor = env.scene.sensors[sensor_cfg.name]
    f = torch.linalg.norm(sensor.data.net_forces_w_history.torch[:, :, sensor_cfg.body_ids], dim=-1)
    hard = (f.max(dim=1).values > hard_threshold).any(dim=1)
    return (run > soft_steps) | hard


def contact_steps(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, threshold: float) -> torch.Tensor:
    """1 while a non-foot body touches something (dense cost for the soft-contact phase)."""
    return _in_contact(env, sensor_cfg, threshold).float()


def crowd_curriculum(env: ManagerBasedRLEnv, env_ids: Sequence[int], sensor_cfg: SceneEntityCfg,
                     command_name: str = "goal") -> float:
    """Raises the crowd level (agent speed, fewer reacting) while few episodes end on a person or the AMR."""
    goal: SceneGoalCommand = env.command_manager.get_term(command_name)
    if env.common_step_counter > 0 and len(env_ids):
        ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
        bad = torch.zeros(len(ids), dtype=torch.bool, device=env.device)
        hit = env.termination_manager.get_term("collision")[ids]
        if bool(hit.any()):
            _, kind, _ = collision_partner(env, ids[hit], sensor_cfg, command_name)
            bad[hit] = (kind == 2) | (kind == 3)
        goal.update_crowd_curriculum(bad)
    return goal.crowd_level


def contact_fault(env: ManagerBasedRLEnv, env_ids: torch.Tensor, kind: torch.Tensor,
                  command_name: str = "goal") -> dict[str, torch.Tensor]:
    """Who closed the gap at a contact (call with ``collision_partner``'s kind, before the reset).

    ``robot_closing`` / ``agent_closing`` [m/s]: speed of the robot towards the nearest moving agent and of
    that agent towards the robot. ``robot_fault``: the robot walked into it (closing > 0.1 m/s); static
    partners (rack, box) are always the robot's. A robot standing or backing away while a person walks
    into it is not at fault, which separates the benchmark's head-on traffic from policy errors.
    """
    goal: SceneGoalCommand = env.command_manager.get_term(command_name)
    data = goal.robot.data
    xy, v = data.root_pos_w.torch[env_ids, :2], data.root_lin_vel_w.torch[env_ids, :2]
    n = len(env_ids)
    rc, ac = torch.zeros(n, device=env.device), torch.zeros(n, device=env.device)
    if goal.boxes and bool(goal.dynamic.any()):
        rel = goal.box_xy[env_ids] - xy.unsqueeze(1)                                       # (n, K, 2)
        d = torch.where(goal.box_active[env_ids] & goal.dynamic, rel.norm(dim=-1), torch.full_like(rel[..., 0], 1e3))
        k = d.argmin(dim=1)
        ar = torch.arange(n, device=env.device)
        u = rel[ar, k] / d[ar, k].clamp_min(1e-3).unsqueeze(-1)
        rc = (v * u).sum(-1)
        ac = -(goal.box_vel[env_ids][ar, k] * u).sum(-1)
    moving = (kind == 2) | (kind == 3)
    fault = torch.where(moving, rc > 0.1, torch.ones_like(moving))
    return {"robot_closing": rc, "agent_closing": ac, "robot_fault": fault,
            "robot_speed": v.norm(dim=-1)}


def body_group(name: str) -> str:
    return next((g for g, keys in BODY_GROUPS if any(k in name for k in keys)), "other")


def collision_curriculum(env: ManagerBasedRLEnv, env_ids: Sequence[int], sensor_cfg: SceneEntityCfg,
                         batch: int = 512) -> dict[str, float]:
    """Not a curriculum: logs what the robots hit, as a share of the last ``batch`` finished episodes.

    ``with/<partner>`` for ``HIT_WITH`` and ``body/<group>`` for the contacting body (``BODY_GROUPS``).
    """
    st = env.__dict__.setdefault("_wh_collision_stats", {"ends": 0, "with": [0] * len(HIT_WITH), "body": {}, "out": {}})
    if env.common_step_counter > 0:
        ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
        st["ends"] += len(ids)
        hit = ids[env.termination_manager.get_term("collision")[ids]]
        if len(hit):
            sensor = env.scene.sensors[sensor_cfg.name]
            body, kind, _ = collision_partner(env, hit, sensor_cfg)
            for k in kind.tolist():
                st["with"][k] += 1
            for i in body.tolist():
                g = body_group(sensor.body_names[i])
                st["body"][g] = st["body"].get(g, 0) + 1
        if st["ends"] >= batch:
            n = st["ends"]
            st["out"] = {f"with_{w}": c / n for w, c in zip(HIT_WITH, st["with"])}
            st["out"].update({f"body_{g}": st["body"].get(g, 0) / n for g, _ in BODY_GROUPS + (("other", ()),)})
            st["ends"], st["with"], st["body"] = 0, [0] * len(HIT_WITH), {}
    return st["out"]


def command_out_of_range(env: ManagerBasedRLEnv, low: list[float], high: list[float]) -> torch.Tensor:
    """How far the raw policy output lies outside the walker's command range (summed over vx, vy, wz)."""
    a = env.action_manager.action
    lo = torch.tensor(low, device=a.device, dtype=a.dtype)
    hi = torch.tensor(high, device=a.device, dtype=a.dtype)
    return (torch.relu(a - hi) + torch.relu(lo - a)).sum(dim=1)
