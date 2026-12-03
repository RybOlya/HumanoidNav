"""Navigation action term: (v_x, v_y, w_z) in the base frame -> SONIC planner request -> joint targets.

The command becomes planner inputs the way the deploy's gamepad does: a commanded facing angle that
integrates the yaw rate (kept within ``max_facing_lead`` of the actual heading), a movement direction
relative to that facing, and a speed. Facing is requested ``yaw_lead_s`` ahead, as the planner's
spring model lags it. SONIC runs at 50 Hz on the physics clock.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils.configclass import configclass

from .controller import IDLE, SLOW_WALK, SONIC_JOINTS, WALK, SonicController, _wrap

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv


class SonicVelocityAction(ActionTerm):
    cfg: "SonicVelocityActionCfg"

    def __init__(self, cfg: "SonicVelocityActionCfg", env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        self.robot: Articulation = env.scene[cfg.asset_name]
        names = list(self.robot.joint_names)
        missing = [j for j in SONIC_JOINTS if j not in names]
        if missing:
            raise ValueError(f"robot lacks SONIC joints {missing}; use humanoidnav_tasks.sonic.robot.G1_SONIC_CFG")
        self.joint_ids = torch.tensor([names.index(j) for j in SONIC_JOINTS], device=self.device, dtype=torch.int32)
        self.sonic = SonicController(self.num_envs, str(self.device), arm_tuck=cfg.arm_tuck)
        self.decimation = max(1, round(1.0 / 50.0 / env.physics_dt))
        self._raw_actions = torch.zeros(self.num_envs, 3, device=self.device)
        self.facing = torch.zeros(self.num_envs, device=self.device)
        self._lo = torch.tensor(cfg.cmd_min, device=self.device)
        self._hi = torch.tensor(cfg.cmd_max, device=self.device)
        self._step = torch.tensor(cfg.cmd_max_step, device=self.device) if cfg.cmd_max_step is not None else None
        self._counter = 0
        self.replans = 0
        self.docking = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.dock_hold = torch.zeros_like(self.docking)
        self._dock_xy = torch.zeros(self.num_envs, 2, device=self.device)
        self._dock_yaw = torch.zeros(self.num_envs, device=self.device)
        self._dock_int = torch.zeros(self.num_envs, 2, device=self.device)
        self._v_meas = torch.zeros(self.num_envs, 3, device=self.device)
        self._v_int = torch.zeros(self.num_envs, 3, device=self.device)
        self._v_corr_max = torch.tensor(cfg.vel_corr_max, device=self.device)

    @property
    def action_dim(self) -> int:
        return 3

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._raw_actions

    def _state(self):
        d = self.robot.data
        q = d.joint_pos.torch[:, self.joint_ids]
        dq = d.joint_vel.torch[:, self.joint_ids]
        return q, dq, d.root_quat_w.torch, d.root_ang_vel_b.torch, d.projected_gravity_b.torch

    def _start_pending(self) -> None:
        ids = torch.nonzero(~self.sonic.started).squeeze(1)
        if len(ids):
            q, _, quat, _, _ = self._state()
            self.sonic.start(ids, q[ids], quat[ids])
            self.facing[ids] = self.sonic.heading_in_planner(quat[ids], ids)

    def process_actions(self, actions: torch.Tensor) -> None:
        a = torch.maximum(torch.minimum(actions, self._hi), self._lo)
        if self._step is not None:
            prev = torch.where((self._env.episode_length_buf == 0).unsqueeze(1), torch.zeros_like(a), self._raw_actions)
            a = prev + torch.maximum(torch.minimum(a - prev, self._step), -self._step)
        self._raw_actions[:] = a
        self._start_pending()
        cfg, dt = self.cfg, self._env.step_dt
        if cfg.vel_kp > 0 or cfg.vel_ki > 0:
            a = self._correct(a, dt)
        vx, vy, wz = a[:, 0], a[:, 1], a[:, 2]
        speed = torch.linalg.norm(a[:, :2], dim=1)
        heading = self.sonic.heading_in_planner(self.robot.data.root_quat_w.torch)
        self.facing = heading + (_wrap(self.facing + wz * dt - heading)).clamp(-cfg.max_facing_lead, cfg.max_facing_lead)
        moving = speed > cfg.v_stop
        turning = wz.abs() > cfg.w_stop
        mode = torch.where(speed > cfg.slow_walk_max, WALK, SLOW_WALK)
        mode = torch.where(moving | turning, mode, IDLE)
        target = torch.where(moving, speed.clamp_min(cfg.v_min), torch.zeros_like(speed))
        move_yaw = self.facing + torch.atan2(vy, vx)
        face_yaw = self.facing + wz * cfg.yaw_lead_s
        if cfg.dock_handover:
            self._update_docking(heading)
        active = ~self.docking if cfg.dock_handover else None
        self.replans += int(self.sonic.command(mode, target, move_yaw, face_yaw, dt, cfg.replan_s, active).sum())
        if cfg.dock_handover and bool(self.docking.any()):
            self.replans += int(self.sonic.command_target(self.docking, self._dock_xy, self._dock_yaw,
                                                          self.dock_hold, cfg.dock_replan_s).sum())

    def _correct(self, a: torch.Tensor, dt: float) -> torch.Tensor:
        """Planner request from the command plus PI on the low-passed measured body velocity.

        SONIC's planner maps a request to a gait whose speed depends on the turn rate (0.25 m/s straight
        walks ~0.12, 0.4 m/s in a curve ~0.5); the loop moves the request until the measured velocity matches.
        """
        cfg, d = self.cfg, self.robot.data
        meas = torch.cat([d.root_lin_vel_b.torch[:, :2], d.root_ang_vel_b.torch[:, 2:3]], dim=1)
        k = min(1.0, dt / cfg.vel_tau)
        ep = getattr(self._env, "episode_length_buf", None)
        fresh = (ep <= 1).unsqueeze(1) if ep is not None else torch.zeros(self.num_envs, 1, dtype=torch.bool, device=self.device)
        self._v_meas = torch.where(fresh, meas, self._v_meas + k * (meas - self._v_meas))
        err = a - self._v_meas
        idle = (a.abs() < torch.tensor([cfg.v_stop, cfg.v_stop, cfg.w_stop], device=self.device)) | fresh
        self._v_int = torch.where(idle, torch.zeros_like(self._v_int), self._v_int + err * dt)
        lim = self._v_corr_max / max(cfg.vel_ki, 1e-6)
        self._v_int = torch.maximum(torch.minimum(self._v_int, lim), -lim)
        corr = torch.maximum(torch.minimum(cfg.vel_kp * err + cfg.vel_ki * self._v_int, self._v_corr_max),
                             -self._v_corr_max)
        return torch.where(idle, a, a + corr)

    def _update_docking(self, heading: torch.Tensor) -> None:
        """Near the goal, the navigator's command is replaced by a pose request to SONIC's planner.

        The goal offset in the robot's frame is re-anchored every step on the playing reference motion
        (SONIC tracks orientation, not position, so the planner frame drifts from the robot's pose).
        """
        cfg = self.cfg
        cmd = self._env.command_manager.get_term(cfg.command_name)
        rel = cmd.pos_command_w[:, :2] - self.robot.data.root_pos_w.torch[:, :2]
        robot_yaw = math_utils.euler_xyz_from_quat(self.robot.data.root_quat_w.torch)[2]
        c, s = torch.cos(robot_yaw), torch.sin(robot_yaw)
        off_b = torch.stack([c * rel[:, 0] + s * rel[:, 1], -s * rel[:, 0] + c * rel[:, 1]], -1)
        dist = off_b.norm(dim=-1)
        yaw_err = cmd.yaw_error() if cmd.cfg.dock else torch.zeros_like(dist)
        fresh = self._env.episode_length_buf == 0
        was = self.docking
        self.docking = ~fresh & torch.where(self.docking, dist < cfg.dock_exit_m, dist < cfg.dock_enter_m)
        # integral of the remaining offset: SONIC tracks orientation, not root position, so a small planned
        # shift can end as stepping in place; the request grows until the robot actually moves
        self._dock_int = torch.where((self.docking & was).unsqueeze(-1), self._dock_int + off_b * self._env.step_dt,
                                     torch.zeros_like(off_b))
        n = self._dock_int.norm(dim=-1, keepdim=True)
        self._dock_int = self._dock_int * (cfg.dock_int_max / (cfg.dock_ki * n).clamp_min(cfg.dock_int_max)).clamp(max=1.0)
        inside = (dist < cfg.dock_hold_m) & (yaw_err.abs() < cfg.dock_hold_yaw)
        loose = (dist < 2 * cfg.dock_hold_m) & (yaw_err.abs() < 2 * cfg.dock_hold_yaw)
        self.dock_hold = self.docking & (inside | (self.dock_hold & loose))
        ref_xy, _ = self.sonic.reference_root()
        g = cfg.dock_gain * off_b + cfg.dock_ki * self._dock_int
        ch, sh = torch.cos(heading), torch.sin(heading)
        self._dock_xy = ref_xy + torch.stack([ch * g[:, 0] - sh * g[:, 1], sh * g[:, 0] + ch * g[:, 1]], -1)
        self._dock_yaw = heading + yaw_err
        self.facing = torch.where(self.docking, heading, self.facing)

    def apply_actions(self) -> None:
        if self._counter % self.decimation == 0:
            self._start_pending()
            q, dq, quat, w, g = self._state()
            target = self.sonic.step(q, dq, quat, w, g)
            self.robot.set_joint_position_target_index(target=target, joint_ids=self.joint_ids)
            self._counter = 0
        self._counter += 1

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        self.sonic.reset(ids)
        self._raw_actions[ids] = 0.0
        self._v_int[ids] = 0.0
        self.docking[ids] = False
        self.dock_hold[ids] = False


@configclass
class SonicVelocityActionCfg(ActionTermCfg):
    class_type: type = SonicVelocityAction
    asset_name: str = "robot"
    cmd_min: tuple[float, float, float] = MISSING
    cmd_max: tuple[float, float, float] = MISSING
    cmd_max_step: tuple[float, float, float] | None = None
    """Largest change of the command per navigator step (None: unlimited)."""
    v_stop: float = 0.05
    """Below this speed [m/s] the robot does not translate."""
    w_stop: float = 0.1
    """Below this yaw rate [rad/s] (and ``v_stop``) the planner is set to idle."""
    v_min: float = 0.25
    """Slowest speed requested from the planner when translating [m/s]; below ~0.2 the tracked
    robot steps in place."""
    slow_walk_max: float = 0.8
    """Above this speed the planner's walk mode replaces slow walk."""
    yaw_lead_s: float = 0.5
    max_facing_lead: float = math.pi / 3
    replan_s: float = 1.0
    vel_kp: float = 0.0
    vel_ki: float = 0.0
    """PI gains on (measured - commanded) body velocity added to the planner request (0 = open loop)."""
    vel_tau: float = 0.6
    """Low-pass time constant of the measured velocity [s]; averages out the gait sway."""
    vel_corr_max: tuple[float, float, float] = (0.25, 0.15, 0.5)
    """Largest correction of (v_x, v_y, w_z)."""
    arm_tuck: float = 0.0
    """Blend of the planner's arm motion towards a tucked pose (0 = planner's swing, 1 = tucked)."""

    dock_handover: bool = False
    """Within ``dock_enter_m`` of the goal, ignore the navigator and send the goal pose to the planner
    (its specific-target input) until ``dock_exit_m``."""
    command_name: str = "goal"
    dock_enter_m: float = 0.5
    dock_exit_m: float = 0.8
    dock_gain: float = 2.0
    """Requested offset / true offset: one plan covers about half of the requested displacement."""
    dock_ki: float = 1.0
    """Integral gain on the offset [1/s]; its contribution is capped at ``dock_int_max`` m."""
    dock_int_max: float = 0.3
    dock_hold_m: float = 0.05
    dock_hold_yaw: float = 0.08
    """Inside this pose error [m, rad] the robot stands (released at twice the error)."""
    dock_replan_s: float = 0.5
