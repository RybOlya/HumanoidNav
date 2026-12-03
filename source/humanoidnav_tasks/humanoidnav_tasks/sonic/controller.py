"""Batched GEAR-SONIC runtime: kinematic planner -> reference motion -> g1 encoder -> decoder -> PD targets.

Mirrors the C++ deploy (gear_sonic_deploy/src/g1/g1_deploy_onnx_ref) in planner mode with encoder
mode "g1": the planner (ONNX, batch 1, one call per robot that needs a new plan) turns a locomotion
mode, speed, movement direction and facing direction into ~1.2-1.5 s of whole-body motion at 30 Hz,
resampled to 50 Hz and cross-faded into the playing motion over 8 frames; every 50 Hz tick the
encoder reads 10 future reference frames (0.1 s apart) and the decoder turns the token plus 10
ticks of proprioception into joint position targets.

Quaternions are (x, y, z, w) here, as in Isaac Lab 3; the planner's MuJoCo qpos uses (w, x, y, z).
The planner works in its own world frame, which starts at the origin facing +x; ``delta_heading``
is the yaw from it to the simulator world (set when a robot's controller starts).
"""

from __future__ import annotations

import math
import os

import numpy as np
import torch

import isaaclab.utils.math as math_utils

from .robot import MUJOCO_TO_ISAACLAB_DOF, ISAACLAB_TO_MUJOCO_DOF, SONIC_ROOT

#: joints in hardware / MuJoCo order (policy_parameters.hpp)
MUJOCO_JOINTS = [
    "left_hip_pitch", "left_hip_roll", "left_hip_yaw", "left_knee", "left_ankle_pitch", "left_ankle_roll",
    "right_hip_pitch", "right_hip_roll", "right_hip_yaw", "right_knee", "right_ankle_pitch", "right_ankle_roll",
    "waist_yaw", "waist_roll", "waist_pitch",
    "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw", "left_elbow",
    "left_wrist_roll", "left_wrist_pitch", "left_wrist_yaw",
    "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw", "right_elbow",
    "right_wrist_roll", "right_wrist_pitch", "right_wrist_yaw",
]
MUJOCO_JOINTS = [f"{n}_joint" for n in MUJOCO_JOINTS]
#: joints in the order the SONIC networks use (Isaac Lab breadth-first)
SONIC_JOINTS = [MUJOCO_JOINTS[i] for i in MUJOCO_TO_ISAACLAB_DOF]

_DEFAULT_MJ = [-0.312, 0, 0, 0.669, -0.363, 0, -0.312, 0, 0, 0.669, -0.363, 0, 0, 0, 0,
               0.2, 0.2, 0, 0.6, 0, 0, 0, 0.2, -0.2, 0, 0.6, 0, 0, 0]
_SCALE_MJ = [0.35066147, 0.35066147, 0.54754647, 0.35066147, 0.43857731, 0.43857731,
             0.35066147, 0.35066147, 0.54754647, 0.35066147, 0.43857731, 0.43857731,
             0.54754647, 0.43857731, 0.43857731,
             0.43857731, 0.43857731, 0.43857731, 0.43857731, 0.43857731, 0.07450087, 0.07450087,
             0.43857731, 0.43857731, 0.43857731, 0.43857731, 0.43857731, 0.07450087, 0.07450087]

IDLE, SLOW_WALK, WALK = 0, 1, 2
PLANNER_HZ, CONTROL_HZ = 30.0, 50.0
STAND_HEIGHT = 0.788740
LOOK_AHEAD, BLEND = 2, 8
HISTORY, FUTURE, FUTURE_STEP = 10, 10, 5
#: arms close to the body: shoulders level, elbows bent so the hands stay in front of the belly
_TUCK_ARM_MJ = [0.0, 0.12, 0.0, 1.2, 0.0, 0.0, 0.0, 0.0, -0.12, 0.0, 1.2, 0.0, 0.0, 0.0]
_TOKENS_MASK = np.array([[0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0]], np.int64)   # 9-11 tokens, as the TensorRT deploy


def _session(path: str, device: str):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.log_severity_level = 3
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device.startswith("cuda") else ["CPUExecutionProvider"]
    return ort.InferenceSession(path, so, providers=providers)


class _OrtBatched:
    """Batched ONNX MLP run on torch CUDA tensors without host copies (IO binding)."""

    def __init__(self, path: str, device: str, out_dim: int) -> None:
        self.sess, self.device, self.out_dim = _session(path, device), device, out_dim
        self.inp, self.out = self.sess.get_inputs()[0].name, self.sess.get_outputs()[0].name
        self.cuda = device.startswith("cuda")

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float().contiguous()
        if not self.cuda:
            return torch.from_numpy(self.sess.run(None, {self.inp: x.numpy()})[0])
        y = torch.empty(x.shape[0], self.out_dim, device=x.device)
        io = self.sess.io_binding()
        idx = x.device.index or 0
        io.bind_input(self.inp, "cuda", idx, np.float32, list(x.shape), x.data_ptr())
        io.bind_output(self.out, "cuda", idx, np.float32, list(y.shape), y.data_ptr())
        torch.cuda.current_stream(x.device).synchronize()
        self.sess.run_with_iobinding(io)
        return y


def _slerp(q0: torch.Tensor, q1: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Batched slerp of (..., 4) quaternions, ``t`` (...)."""
    dot = (q0 * q1).sum(-1, keepdim=True)
    q1 = torch.where(dot < 0, -q1, q1)
    dot = dot.abs().clamp(max=1.0)
    t = t.unsqueeze(-1)
    theta = torch.acos(dot)
    s = torch.sin(theta)
    near = s < 1e-4
    w0 = torch.where(near, 1 - t, torch.sin((1 - t) * theta) / s.clamp_min(1e-4))
    w1 = torch.where(near, t, torch.sin(t * theta) / s.clamp_min(1e-4))
    q = w0 * q0 + w1 * q1
    return q / q.norm(dim=-1, keepdim=True)


def _wrap(a: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(a), torch.cos(a))


class SonicController:
    """SONIC for ``n`` robots. Joint tensors are in SONIC order (``SONIC_JOINTS``) unless noted."""

    def __init__(self, n: int, device: str, policy_dir: str | None = None, planner_path: str | None = None,
                 max_frames: int = 128, arm_tuck: float = 0.0) -> None:
        policy_dir = policy_dir or os.path.join(SONIC_ROOT, "gear_sonic_deploy", "policy", "release")
        planner_path = planner_path or os.path.join(SONIC_ROOT, "gear_sonic_deploy", "planner", "target_vel", "V2",
                                                    "planner_sonic.onnx")
        for f in ("model_encoder_g1_batched.onnx", "model_decoder_batched.onnx"):
            if not os.path.isfile(os.path.join(policy_dir, f)):
                raise FileNotFoundError(f"{f} missing in {policy_dir}: run scripts/sonic/setup_sonic.sh")
        self.n, self.device, self.T = n, device, max_frames
        self.encoder = _OrtBatched(os.path.join(policy_dir, "model_encoder_g1_batched.onnx"), device, 64)
        self.decoder = _OrtBatched(os.path.join(policy_dir, "model_decoder_batched.onnx"), device, 29)
        self.planner = _session(planner_path, device)
        self.i2m = torch.tensor(ISAACLAB_TO_MUJOCO_DOF, device=device)      # mujoco slot k <- sonic index i2m[k]
        self.m2i = torch.tensor(MUJOCO_TO_ISAACLAB_DOF, device=device)      # sonic slot i <- mujoco index m2i[i]
        self.default = torch.tensor(_DEFAULT_MJ, device=device)[self.m2i]
        self.scale = torch.tensor(_SCALE_MJ, device=device)[self.m2i]
        self.arm_tuck = arm_tuck
        tuck = torch.tensor(_DEFAULT_MJ[:15] + _TUCK_ARM_MJ, device=device)[self.m2i]
        self.arm_mask = torch.tensor([j >= 15 for j in range(29)], device=device)[self.m2i]
        self.tuck_pose = tuck
        T, J = max_frames, 29
        # reference motion at 50 Hz, planner frame
        self.m_jpos = torch.zeros(n, T, J, device=device)
        self.m_jvel = torch.zeros(n, T, J, device=device)
        self.m_rpos = torch.zeros(n, T, 3, device=device)
        self.m_rquat = torch.zeros(n, T, 4, device=device)
        self.m_rquat[..., 3] = 1.0
        self.m_len = torch.ones(n, dtype=torch.long, device=device)
        self.frame = torch.zeros(n, dtype=torch.long, device=device)
        self.delta_heading = torch.zeros(n, 4, device=device)
        self.delta_heading[:, 3] = 1.0
        self.h_angvel = torch.zeros(n, HISTORY, 3, device=device)
        self.h_jpos = torch.zeros(n, HISTORY, J, device=device)
        self.h_jvel = torch.zeros(n, HISTORY, J, device=device)
        self.h_act = torch.zeros(n, HISTORY, J, device=device)
        self.h_grav = torch.zeros(n, HISTORY, 3, device=device)
        self.last_action = torch.zeros(n, J, device=device)
        self.enc_obs = torch.zeros(n, 1762, device=device)
        self.started = torch.zeros(n, dtype=torch.bool, device=device)
        # last planner request, for the replan triggers
        self.p_mode = torch.zeros(n, dtype=torch.long, device=device)
        self.p_speed = torch.zeros(n, device=device)
        self.p_move = torch.zeros(n, 2, device=device)
        self.p_face = torch.zeros(n, device=device)
        self.p_age = torch.zeros(n, device=device)
        # last pose request (specific-target mode)
        self.p_txy = torch.zeros(n, 2, device=device)
        self.p_tyaw = torch.zeros(n, device=device)
        self.p_tmode = torch.zeros(n, dtype=torch.long, device=device)

    # ------------------------------------------------------------------
    def reset(self, env_ids: torch.Tensor) -> None:
        self.started[env_ids] = False
        for h in (self.h_angvel, self.h_jpos, self.h_jvel, self.h_act, self.h_grav):
            h[env_ids] = 0.0
        self.last_action[env_ids] = 0.0

    def start(self, env_ids: torch.Tensor, joint_pos: torch.Tensor, base_quat_w: torch.Tensor) -> None:
        """First plan (idle) from a standing context with the robot's joints; aligns the planner frame."""
        if len(env_ids) == 0:
            return
        ctx = torch.zeros(len(env_ids), 4, 36, device=self.device)
        ctx[:, :, 2] = STAND_HEIGHT
        ctx[:, :, 3] = 1.0
        ctx[:, :, 7:] = joint_pos[:, self.i2m].unsqueeze(1)
        face = torch.zeros(len(env_ids), 3, device=self.device)
        face[:, 0] = 1.0
        zeros = torch.zeros(len(env_ids), device=self.device)
        self._plan(env_ids, ctx, torch.full_like(zeros, IDLE, dtype=torch.long), -torch.ones_like(zeros),
                   torch.zeros_like(face), face, blend=False)
        ref0 = self.m_rquat[env_ids, 0]
        self.delta_heading[env_ids] = math_utils.quat_mul(
            math_utils.yaw_quat(base_quat_w), math_utils.quat_conjugate(math_utils.yaw_quat(ref0)))
        self.p_mode[env_ids] = IDLE
        self.p_speed[env_ids] = 0.0
        self.p_move[env_ids] = 0.0
        self.p_face[env_ids] = 0.0
        self.p_age[env_ids] = 0.0
        self.started[env_ids] = True

    def heading_in_planner(self, base_quat_w: torch.Tensor, ids: torch.Tensor | None = None) -> torch.Tensor:
        delta = self.delta_heading if ids is None else self.delta_heading[ids]
        q = math_utils.quat_mul(math_utils.quat_conjugate(delta), base_quat_w)
        return math_utils.euler_xyz_from_quat(q)[2]

    def command(self, mode: torch.Tensor, speed: torch.Tensor, move_yaw: torch.Tensor, face_yaw: torch.Tensor,
                dt: float, replan_s: float = 1.0, active: torch.Tensor | None = None) -> torch.Tensor:
        """Planner request per robot (planner-frame yaws); replans where it changed, as the deploy does.

        ``speed`` <= 0 means no translation (turn in place / idle). Only robots in ``active`` (default
        all) are commanded. Returns the replanned mask.
        """
        self.p_age += dt
        moving = speed > 0
        move = torch.stack([torch.cos(move_yaw), torch.sin(move_yaw)], -1) * moving.unsqueeze(-1)
        changed = (mode != self.p_mode) | (_wrap(face_yaw - self.p_face).abs() > 0.02)
        static = mode == IDLE
        changed |= ~static & ((speed - self.p_speed).abs() > 0.02) | ~static & ((move - self.p_move).norm(dim=-1) > 0.05)
        changed |= ~static & moving & (self.p_age >= replan_s)
        changed &= self.started
        if active is not None:
            changed &= active
        ids = torch.nonzero(changed).squeeze(1)
        if len(ids):
            face = torch.stack([torch.cos(face_yaw[ids]), torch.sin(face_yaw[ids]), torch.zeros_like(face_yaw[ids])], -1)
            mv = torch.cat([move[ids], torch.zeros(len(ids), 1, device=self.device)], -1)
            vel = torch.where(moving[ids], speed[ids], -torch.ones_like(speed[ids]))
            self._plan(ids, self._context(ids), mode[ids], vel, mv, face, blend=True)
            self.p_mode[ids], self.p_speed[ids], self.p_move[ids] = mode[ids], speed[ids], move[ids]
            self.p_face[ids], self.p_age[ids] = face_yaw[ids], 0.0
        return changed

    def reference_root(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Planner-frame xy and yaw of the playing reference motion at the current frame."""
        ids = torch.arange(self.n, device=self.device)
        rp, rq = self.m_rpos[ids, self.frame], self.m_rquat[ids, self.frame]
        return rp[:, :2], math_utils.euler_xyz_from_quat(rq)[2]

    def command_target(self, active: torch.Tensor, target_xy: torch.Tensor, target_yaw: torch.Tensor,
                       stop: torch.Tensor, replan_s: float = 0.5, min_change: float = 0.03) -> torch.Tensor:
        """Pose request for robots in ``active``: walk to planner-frame ``target_xy`` / ``target_yaw``
        (the planner's specific-target input), or stand (``stop``). Replans when the target moved by
        ``min_change`` m (or 3 deg) or the plan is ``replan_s`` old. Returns the replanned mask.

        ``command`` must have advanced ``p_age`` this step. Leaving this mode forces a replan in
        ``command`` (``p_mode`` is set to -1).
        """
        mode = torch.where(stop, IDLE, SLOW_WALK)
        moved = ((target_xy - self.p_txy).norm(dim=-1) > min_change) | (_wrap(target_yaw - self.p_tyaw).abs() > 0.05)
        entering = self.p_mode != -1
        changed = entering | (mode != self.p_tmode) | (~stop & (moved | (self.p_age >= replan_s)))
        changed &= self.started & active
        ids = torch.nonzero(changed).squeeze(1)
        if len(ids):
            k = len(ids)
            yaw = target_yaw[ids]
            face = torch.stack([torch.cos(yaw), torch.sin(yaw), torch.zeros_like(yaw)], -1)
            pos = torch.cat([target_xy[ids], torch.full((k, 1), STAND_HEIGHT, device=self.device)], -1)
            walk = torch.nonzero(~stop[ids]).squeeze(1)
            idle = torch.nonzero(stop[ids]).squeeze(1)
            ctx = self._context(ids)
            if len(walk):
                w = ids[walk]
                self._plan(w, ctx[walk], mode[w], -torch.ones(len(w), device=self.device),
                           torch.zeros(len(w), 3, device=self.device), face[walk], blend=True,
                           target=(pos[walk], yaw[walk]))
            if len(idle):
                i = ids[idle]
                self._plan(i, ctx[idle], mode[i], -torch.ones(len(i), device=self.device),
                           torch.zeros(len(i), 3, device=self.device), face[idle], blend=True)
            self.p_txy[ids], self.p_tyaw[ids], self.p_tmode[ids] = target_xy[ids], yaw, mode[ids]
            self.p_age[ids] = 0.0
        self.p_mode[active] = -1
        return changed

    # ------------------------------------------------------------------
    def _sample(self, ids: torch.Tensor, f: torch.Tensor):
        """Motion of robots ``ids`` at fractional 50 Hz frames ``f`` (k, F)."""
        last = (self.m_len[ids] - 1).unsqueeze(1).float()
        f = torch.minimum(f, last).clamp_min(0)
        f0 = f.floor().long()
        f1 = torch.minimum(f0 + 1, last.long())
        a = (f - f0.float()).unsqueeze(-1)
        r = ids.unsqueeze(1)
        jp = (1 - a) * self.m_jpos[r, f0] + a * self.m_jpos[r, f1]
        rp = (1 - a) * self.m_rpos[r, f0] + a * self.m_rpos[r, f1]
        rq = _slerp(self.m_rquat[r, f0], self.m_rquat[r, f1], a.squeeze(-1))
        return jp, rp, rq

    def _context(self, ids: torch.Tensor) -> torch.Tensor:
        """4 frames at 30 Hz from the playing motion, starting LOOK_AHEAD ticks ahead (MuJoCo qpos)."""
        gen = (self.frame[ids] + LOOK_AHEAD).float().unsqueeze(1)
        f = gen + torch.arange(4, device=self.device).float().unsqueeze(0) * (CONTROL_HZ / PLANNER_HZ)
        jp, rp, rq = self._sample(ids, f)
        ctx = torch.zeros(len(ids), 4, 36, device=self.device)
        ctx[..., :3] = rp
        ctx[..., 3] = rq[..., 3]
        ctx[..., 4:7] = rq[..., :3]
        ctx[..., 7:] = jp[..., self.i2m]
        return ctx

    def _run_planner(self, ctx, mode, vel, move, face, target=None) -> tuple[np.ndarray, np.ndarray]:
        ctx, mode, vel = ctx.cpu().numpy(), mode.cpu().numpy(), vel.cpu().numpy()
        move, face = move.cpu().numpy(), face.cpu().numpy()
        if target is not None:
            t_pos, t_yaw = (x.cpu().numpy().astype(np.float32) for x in target)
        outs, lens = [], []
        for k in range(len(ctx)):
            o = self.planner.run(None, {
                "context_mujoco_qpos": ctx[k : k + 1].astype(np.float32),
                "target_vel": vel[k : k + 1].astype(np.float32),
                "mode": mode[k : k + 1].astype(np.int64),
                "movement_direction": move[k : k + 1].astype(np.float32),
                "facing_direction": face[k : k + 1].astype(np.float32),
                "random_seed": np.array([1234], np.int64),
                "has_specific_target": np.full((1, 1), int(target is not None), np.int64),
                "specific_target_positions": np.repeat(t_pos[k][None, None], 4, 1) if target is not None
                else np.zeros((1, 4, 3), np.float32),
                "specific_target_headings": np.full((1, 4), t_yaw[k], np.float32) if target is not None
                else np.zeros((1, 4), np.float32),
                "allowed_pred_num_tokens": _TOKENS_MASK,
                "height": np.array([-1.0], np.float32),
            })
            outs.append(o[0][0])
            lens.append(int(np.asarray(o[1]).reshape(-1)[0]))
        return np.stack(outs), np.array(lens)

    def _plan(self, ids, ctx, mode, vel, move, face, blend: bool, target=None) -> None:
        qpos, n30 = self._run_planner(ctx, mode, vel, move, face, target)
        qpos = torch.from_numpy(qpos).to(self.device)                       # (k, 64, 36) at 30 Hz
        n30 = torch.from_numpy(n30).to(self.device)
        k, T = len(ids), self.T
        n50 = (n30.float() / PLANNER_HZ * CONTROL_HZ).floor().long().clamp(2, T - LOOK_AHEAD - 1)
        t = torch.arange(T, device=self.device).float().unsqueeze(0).expand(k, T) * (PLANNER_HZ / CONTROL_HZ)
        t = torch.minimum(t, (n30 - 1).float().unsqueeze(1))
        i0 = t.floor().long()
        i1 = torch.minimum(i0 + 1, (n30 - 1).unsqueeze(1))
        a = (t - i0.float()).unsqueeze(-1)
        r = torch.arange(k, device=self.device).unsqueeze(1)
        q0, q1 = qpos[r, i0], qpos[r, i1]
        jp = ((1 - a) * q0[..., 7:] + a * q1[..., 7:])[..., self.m2i]
        if self.arm_tuck > 0:
            jp = torch.where(self.arm_mask, (1 - self.arm_tuck) * jp + self.arm_tuck * self.tuck_pose, jp)
        rp = (1 - a) * q0[..., :3] + a * q1[..., :3]
        xyzw = lambda q: torch.cat([q[..., 4:7], q[..., 3:4]], -1)          # noqa: E731
        rq = _slerp(xyzw(q0), xyzw(q1), a.squeeze(-1))
        jv = torch.zeros_like(jp)
        jv[:, :-1] = (jp[:, 1:] - jp[:, :-1]) * CONTROL_HZ
        if not blend:
            self.m_jpos[ids], self.m_jvel[ids], self.m_rpos[ids], self.m_rquat[ids] = jp, jv, rp, rq
            self.m_len[ids], self.frame[ids] = n50, 0
            return
        # rebase the playing motion to its current frame, place the new plan LOOK_AHEAD later, cross-fade
        f = torch.arange(T, device=self.device).float().unsqueeze(0).expand(k, T) + self.frame[ids].float().unsqueeze(1)
        ojp, orp, orq = self._sample(ids, f)
        r_ = ids.unsqueeze(1)
        last_o = (self.m_len[ids] - 1).unsqueeze(1)
        ojv = self.m_jvel[r_, torch.minimum(f.long(), last_o)]
        s = (torch.arange(T, device=self.device).unsqueeze(0) - LOOK_AHEAD).clamp(0, T - 1).expand(k, T)
        njp, njv, nrp, nrq = jp[r, s], jv[r, s], rp[r, s], rq[r, s]
        w = ((torch.arange(T, device=self.device).float() - LOOK_AHEAD) / BLEND).clamp(0, 1).unsqueeze(0).expand(k, T)
        wv = w.unsqueeze(-1)
        self.m_jpos[ids] = (1 - wv) * ojp + wv * njp
        self.m_jvel[ids] = (1 - wv) * ojv + wv * njv
        self.m_rpos[ids] = (1 - wv) * orp + wv * nrp
        self.m_rquat[ids] = _slerp(orq, nrq, w)
        self.m_len[ids] = (n50 + LOOK_AHEAD).clamp(max=T)
        self.frame[ids] = 0

    # ------------------------------------------------------------------
    def step(self, joint_pos: torch.Tensor, joint_vel: torch.Tensor, base_quat_w: torch.Tensor,
             ang_vel_b: torch.Tensor, gravity_b: torch.Tensor) -> torch.Tensor:
        """One 50 Hz tick for all robots (SONIC joint order); returns joint position targets."""
        roll = lambda h, x: torch.cat([h[:, 1:], x.unsqueeze(1)], dim=1)   # noqa: E731  oldest first
        self.h_angvel = roll(self.h_angvel, ang_vel_b)
        self.h_jpos = roll(self.h_jpos, joint_pos - self.default)
        self.h_jvel = roll(self.h_jvel, joint_vel)
        self.h_act = roll(self.h_act, self.last_action)
        self.h_grav = roll(self.h_grav, gravity_b)

        n = self.n
        ids = torch.arange(n, device=self.device)
        f = self.frame.unsqueeze(1) + FUTURE_STEP * torch.arange(FUTURE, device=self.device).unsqueeze(0)
        f = torch.minimum(f, (self.m_len - 1).unsqueeze(1))
        r = ids.unsqueeze(1)
        jp, jv, rq = self.m_jpos[r, f], self.m_jvel[r, f], self.m_rquat[r, f]     # (n, 10, ·)
        ref = math_utils.quat_mul(self.delta_heading.unsqueeze(1).expand_as(rq), rq)
        rel = math_utils.quat_mul(math_utils.quat_conjugate(base_quat_w).unsqueeze(1).expand_as(ref), ref)
        R = math_utils.matrix_from_quat(rel)
        ori6 = R[..., :, :2].reshape(n, FUTURE, 6)                                # [R00, R01, R10, R11, R20, R21]
        e = self.enc_obs
        e.zero_()
        e[:, 4:294] = jp.reshape(n, -1)
        e[:, 294:584] = jv.reshape(n, -1)
        e[:, 601:661] = ori6.reshape(n, -1)
        token = self.encoder(e)
        dec = torch.cat([token, self.h_angvel.flatten(1), self.h_jpos.flatten(1), self.h_jvel.flatten(1),
                         self.h_act.flatten(1), self.h_grav.flatten(1)], dim=1)
        action = self.decoder(dec)
        self.last_action = action
        self.frame = torch.minimum(self.frame + 1, self.m_len - 1)
        return self.default + self.scale * action
