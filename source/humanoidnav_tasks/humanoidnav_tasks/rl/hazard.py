"""Hazard supervision of the BEV memory encoder.

The actor's memory CNN is trained, besides PPO, to decode where obstacles are
(racks, walls, boxes, people) on a 16 x 16 grid of 0.25 m cells around the
robot. Labels come from the simulator (observation group ``hazard``, never an
actor input). Only cells the memory has seen are supervised, so the encoder
learns to read obstacles from the remembered image features rather than to
guess the unseen.

rsl_rl has no generic auxiliary-loss hook; PPO's symmetry slot is used instead:
its ``compute_loss`` result is added to the PPO loss times ``mirror_loss_coeff``
and no mirrored samples are added.

    actor:     class_name = "humanoidnav_tasks.rl.hazard:HazardCNNModel"
    algorithm: class_name = "humanoidnav_tasks.rl.hazard:HazardPPO"
"""

from __future__ import annotations

import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rsl_rl.algorithms import PPO
from rsl_rl.models import CNNModel
from rsl_rl.models.mlp_model import MLPModel

MLPModel_get_latent = MLPModel.get_latent


def adapt_state_dict(model: nn.Module, state: dict) -> dict:
    """Load a checkpoint into a model whose input or head sizes grew (new observations, forecast channel).

    Overlapping slices are copied; new input columns start at zero (the old policy's behaviour is kept);
    new output rows of the hazard head repeat the current-occupancy rows (a "nothing moves" forecast);
    new normalizer entries start at mean 0, var 1.
    """
    own = model.state_dict()
    out = {}
    # WH_RESUME_INSERT='[offset, count]': the new 1-D observation term sits at column ``offset`` of the
    # flat input (e.g. goal_pose after goal = 12), not at the end; old columns from there on shift right
    ins = json.loads(os.environ.get("WH_RESUME_INSERT", "null"))
    for k, v in state.items():
        if k not in own or own[k].shape == v.shape:
            out[k] = v
            continue
        t = own[k].clone()
        if ins is not None and t.dim() == 2 and t.shape[0] == v.shape[0] and t.shape[1] == v.shape[1] + ins[1] \
                and ("normalizer" in k or "mlp.0." in k):
            o, c = ins
            fill = 1.0 if ("normalizer" in k and "mean" not in k) else 0.0
            t = torch.cat([v[:, :o], torch.full((v.shape[0], c), fill, dtype=v.dtype, device=v.device), v[:, o:]], dim=1)
            out[k] = t
            print(f"[adapt] {k}: {tuple(v.shape)} -> {tuple(t.shape)} ({c} zero columns at {o})")
            continue
        if "normalizer" in k or "running" in k:
            t.zero_() if "mean" in k else t.fill_(1.0)
        elif "hazard_head" in k and v.shape[0] < t.shape[0]:
            reps = -(-t.shape[0] // v.shape[0])
            t = v.repeat(reps, *[1] * (v.dim() - 1))[: t.shape[0]].clone()
            out[k] = t
            print(f"[adapt] {k}: {tuple(v.shape)} -> {tuple(t.shape)} (tiled)")
            continue
        elif v.dim() == 2:
            t.zero_()
        sl = tuple(slice(0, min(a, b)) for a, b in zip(t.shape, v.shape))
        t[sl] = v[sl]
        out[k] = t
        print(f"[adapt] {k}: {tuple(v.shape)} -> {tuple(t.shape)}")
    return out


class HazardCNNModel(CNNModel):
    """``CNNModel`` plus a head decoding the memory CNN latent into hazard logits (``hazard_cells`` per channel).

    ``WH_HAZARD_FORECAST_S`` > 0 adds a second channel (occupancy that many seconds ahead).
    ``WH_HAZARD_TO_ACTOR=1`` appends the predicted probabilities, 2 x 2 average-pooled and detached, to the
    MLP input: the policy reads the predicted (and forecast) map, while the head is trained only by its loss.
    """

    def __init__(self, obs, obs_groups, obs_set, output_dim, hazard_group: str = "memory",
                 hazard_cells: int = 256, **kwargs) -> None:
        e = os.environ.get
        self.hazard_channels = 2 if float(e("WH_HAZARD_FORECAST_S", 0.0)) > 0.0 else 1
        self.hazard_side = int(round(hazard_cells ** 0.5))
        self.hazard_to_actor = e("WH_HAZARD_TO_ACTOR", "0").lower() in ("1", "true")
        self.hazard_extra = self.hazard_channels * (self.hazard_side // 2) ** 2 if self.hazard_to_actor else 0
        super().__init__(obs, obs_groups, obs_set, output_dim, **kwargs)
        self.hazard_group = hazard_group
        self.hazard_cells = hazard_cells
        self.hazard_head = nn.Sequential(
            nn.Linear(self.cnns[hazard_group].output_dim, 256), nn.ELU(),
            nn.Linear(256, hazard_cells * self.hazard_channels),
        )

    def _get_latent_dim(self) -> int:
        return super()._get_latent_dim() + self.hazard_extra

    def get_latent(self, obs, masks=None, hidden_state=None) -> torch.Tensor:
        cnn = {g: self.cnns[g](obs[g]) for g in self.obs_groups_2d}
        parts = [MLPModel_get_latent(self, obs)] if self.obs_groups else []
        parts += [cnn[g] for g in self.obs_groups_2d]
        if self.hazard_to_actor:
            with torch.no_grad():
                p = torch.sigmoid(self.hazard_head(cnn[self.hazard_group]))
                p = p.view(-1, self.hazard_channels, self.hazard_side, self.hazard_side)
                parts.append(F.avg_pool2d(p, 2).flatten(1))
        return torch.cat(parts, dim=-1)

    def hazard_logits_all(self, obs) -> torch.Tensor:
        """(B, channels * hazard_cells): current occupancy, then the forecast if any."""
        return self.hazard_head(self.cnns[self.hazard_group](obs[self.hazard_group]))

    def hazard_logits(self, obs) -> torch.Tensor:
        """(B, hazard_cells): current occupancy only (shield, videos)."""
        return self.hazard_logits_all(obs)[:, : self.hazard_cells]


class HazardLoss:
    """Masked, class-weighted BCE between the actor's hazard logits and the simulator labels."""

    use_data_augmentation = False
    use_mirror_loss = True

    def __init__(self, coef: float, target_group: str = "hazard", memory_group: str = "memory",
                 pos_weight: float = 3.0) -> None:
        self.mirror_loss_coeff = coef
        self.target_group, self.memory_group = target_group, memory_group
        self.pos_weight = pos_weight
        self.last: dict[str, float] = {}

    def augment_batch(self, batch, original_batch_size: int) -> None:
        pass

    def compute_loss(self, actor: HazardCNNModel, batch, original_batch_size: int) -> torch.Tensor:
        obs = batch.observations[:original_batch_size]
        target = obs[self.target_group]                                   # (B, 1, s, s)
        # memory channels: features, confidence, seen-now; supervise cells seen at least once
        conf = obs[self.memory_group][:, -2:-1]
        seen = F.adaptive_max_pool2d((conf > 0).float(), target.shape[-2:])
        logits = actor.hazard_logits_all(obs).view_as(target)
        pw = torch.tensor(self.pos_weight, device=logits.device)
        bce = F.binary_cross_entropy_with_logits(logits.float(), target.float(), pos_weight=pw, reduction="none")
        loss = (bce * seen).sum() / seen.sum().clamp_min(1.0)
        with torch.no_grad():
            pred = logits > 0
            pos = (target > 0.5) & (seen > 0)
            self.last = {
                "recall": float((pred & pos).sum() / pos.sum().clamp_min(1)),
                "precision": float((pred & pos).sum() / (pred & (seen > 0)).sum().clamp_min(1)),
            }
        return loss


class HazardShield:
    """Caps the translational speed by the free distance ahead in the hazard head's predicted occupancy.

    RGB only: cells of the predicted grid (memory layout, rows along +x from ``back`` m behind the robot)
    with p > ``threshold`` inside the corridor swept along the commanded (v_x, v_y) give the free distance
    ``d`` in front of the body, and the speed is capped at ``(d - stop) / horizon``, like the depth shield.
    Cells beyond the goal are ignored, so goals in front of racks stay reachable. Caps below ``min_speed``
    become a stop, because the walker raises slower requests to that speed. Turning is never limited.
    """

    def __init__(self, size: int = 16, cell: float = 0.25, back: float = 1.0, threshold: float = 0.5,
                 half_width: float = 0.35, front: float = 0.2, stop: float = 0.2, horizon: float = 0.7,
                 min_speed: float = 0.25, goal_slack: float = 0.25, device: str | torch.device = "cpu") -> None:
        x = -back + (torch.arange(size, device=device) + 0.5) * cell
        y = -0.5 * size * cell + (torch.arange(size, device=device) + 0.5) * cell
        xx, yy = torch.meshgrid(x, y, indexing="ij")
        self.cells = torch.stack([xx, yy], dim=-1).view(-1, 2)
        self.cell, self.threshold, self.half_width, self.front = cell, threshold, half_width, front
        self.stop, self.horizon, self.min_speed, self.goal_slack = stop, horizon, min_speed, goal_slack
        self.lo = self.hi = None
        self.last_free = self.last_scale = None

    def set_limits(self, env) -> HazardShield:
        """Clip to the walker's command range first (``cmd_min/max`` of SONIC, ``low_level_cmd_*`` otherwise)."""
        for term in env.unwrapped.action_manager._terms.values():
            lo = getattr(term.cfg, "cmd_min", None) or getattr(term.cfg, "low_level_cmd_min", None)
            hi = getattr(term.cfg, "cmd_max", None) or getattr(term.cfg, "low_level_cmd_max", None)
            if lo is not None and hi is not None:
                self.lo = torch.tensor(lo, device=self.cells.device, dtype=torch.float32)
                self.hi = torch.tensor(hi, device=self.cells.device, dtype=torch.float32)
        return self

    @classmethod
    def from_env(cls, device) -> HazardShield | None:
        """``WH_HAZARD_SHIELD=1`` turns it on; ``WH_HAZARD_SHIELD_THRESHOLD`` / ``_STOP`` / ``_HORIZON`` tune it."""
        if os.environ.get("WH_HAZARD_SHIELD", "0").lower() not in ("1", "true"):
            return None
        e = os.environ.get
        return cls(threshold=float(e("WH_HAZARD_SHIELD_THRESHOLD", 0.5)), stop=float(e("WH_HAZARD_SHIELD_STOP", 0.2)),
                   horizon=float(e("WH_HAZARD_SHIELD_HORIZON", 0.7)), back=float(e("WH_MEMORY_BACK", 1.0)), device=device)

    @torch.no_grad()
    def __call__(self, actions: torch.Tensor, prob: torch.Tensor, goal_dist: torch.Tensor) -> torch.Tensor:
        """``actions`` (B, 3), ``prob`` (B, S*S) occupancy probability, ``goal_dist`` (B,) [m] -> (B, 3).

        Uncapped rows are returned unchanged (out-of-range values included, for the walker's clip and the
        out-of-range penalty); capped rows get the clipped, scaled translation.
        """
        raw = actions
        if self.lo is not None:
            actions = torch.maximum(torch.minimum(actions, self.hi), self.lo)
        v = actions[:, :2]
        speed = v.norm(dim=1)
        u = torch.where((speed > 1e-3).unsqueeze(1), v / speed.clamp_min(1e-3).unsqueeze(1),
                        torch.tensor([1.0, 0.0], device=v.device).expand_as(v))
        along = self.cells[:, 0] * u[:, :1] + self.cells[:, 1] * u[:, 1:]
        lat = (self.cells[:, 0] * u[:, 1:] - self.cells[:, 1] * u[:, :1]).abs()
        inside = (prob > self.threshold) & (along > 0) & (lat < self.half_width) \
            & (along < goal_dist.unsqueeze(1) + self.goal_slack)
        free = torch.where(inside, along, torch.full_like(along, 1e3)).min(dim=1).values - 0.5 * self.cell - self.front
        v_max = ((free - self.stop) / self.horizon).clamp_min(0.0)
        v_max = torch.where(v_max < self.min_speed, torch.zeros_like(v_max), v_max)
        capped = speed > v_max
        scale = torch.where(capped, v_max / speed.clamp_min(1e-6), torch.ones_like(speed))
        out = raw.clone()
        out[:, :2] = torch.where(capped.unsqueeze(1), v * scale.unsqueeze(1), raw[:, :2])
        self.last_free, self.last_scale = free, scale
        return out

    def apply(self, actor: HazardCNNModel, obs, actions: torch.Tensor) -> torch.Tensor:
        """Shield ``actions`` with the actor's own hazard prediction; the goal distance is ``policy`` obs 11 (x5)."""
        with torch.no_grad():
            prob = torch.sigmoid(actor.hazard_logits(obs))
        return self(actions, prob, obs["policy"][:, 11] * 5.0)


class HazardPPO(PPO):
    """PPO with the hazard loss; coefficient from ``WH_HAZARD_COEF`` (default 0.5).

    With ``WH_HAZARD_SHIELD=1`` the robot executes the shielded command; the sampled one is what PPO
    stores and learns from, so the shield is part of the environment.

    ``WH_SNAPSHOT_EVERY`` (default 50, 0 = off) iterations, the whole rollout of the first
    ``WH_SNAPSHOT_ENVS`` (default 4) robots is saved to ``<log_dir>/snapshots/it_<iteration>.npz``
    (see ``scripts/splat/plot_snapshots.py``).
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.symmetry = HazardLoss(float(os.environ.get("WH_HAZARD_COEF", 0.5)))
        self.shield = HazardShield.from_env(self.device)
        self.env = None
        self.iteration = 0
        self.snapshot_every = int(os.environ.get("WH_SNAPSHOT_EVERY", 50))
        self.snapshot_envs = int(os.environ.get("WH_SNAPSHOT_ENVS", 4))
        self._tape: dict[str, list] | None = None
        self._shield_steps = self._shield_active = 0
        self._shield_free: list[torch.Tensor] = []
        # reward cost per step x (1 - shield scale): learn to not need the shield
        self.shield_penalty = float(os.environ.get("WH_HAZARD_SHIELD_PENALTY", 0.0))
        self._shield_cost: torch.Tensor | None = None
        self._shield_cost_sum = 0.0

    @staticmethod
    def construct_algorithm(obs, env, cfg: dict, device: str) -> HazardPPO:
        alg = PPO.construct_algorithm(obs, env, cfg, device)
        alg.env = env
        if alg.shield is not None:
            alg.shield.set_limits(env)
        return alg

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        self.iteration = int(loaded_dict.get("iter", 0))
        loaded_dict = dict(loaded_dict)
        grown = False
        for key, model in (("actor_state_dict", self._raw_actor), ("critic_state_dict", self._raw_critic)):
            adapted = adapt_state_dict(model, loaded_dict[key])
            grown |= any(adapted[k].shape != loaded_dict[key][k].shape for k in adapted)
            loaded_dict[key] = adapted
        if grown:
            load_cfg = dict(load_cfg or {"actor": True, "critic": True, "optimizer": True, "iteration": True,
                                         "rnd": True})
            load_cfg["optimizer"] = False          # Adam moments no longer match the parameter shapes
        return super().load(loaded_dict, load_cfg, strict)

    def act(self, obs):
        actions = super().act(obs)
        if self.snapshot_every > 0 and self.iteration % self.snapshot_every == 0 and self._tape is None:
            self._tape = {}
        executed = actions
        if self.shield is not None:
            executed = self.shield.apply(self.actor, obs, actions)
            self._shield_steps += actions.shape[0]
            self._shield_active += int((self.shield.last_scale < 0.99).sum())
            self._shield_free.append(self.shield.last_free.clamp(max=5.0).mean())
            if self.shield_penalty > 0.0:
                self._shield_cost = self.shield_penalty * (1.0 - self.shield.last_scale)
        if self._tape is not None:
            self._record(obs, actions, executed)
        return executed

    def process_env_step(self, obs, rewards, dones, extras) -> None:
        if self._shield_cost is not None:
            rewards = rewards - self._shield_cost.to(rewards.device)
            self._shield_cost_sum += float(self._shield_cost.sum())
            self._shield_cost = None
        if self._tape is not None:
            k = self.snapshot_envs
            self._tape.setdefault("reward", []).append(rewards[:k].detach().cpu())
            self._tape.setdefault("done", []).append(dones[:k].detach().cpu())
        super().process_env_step(obs, rewards, dones, extras)

    @torch.no_grad()
    def _record(self, obs, sampled: torch.Tensor, executed: torch.Tensor) -> None:
        k, t = self.snapshot_envs, self._tape
        add = lambda name, x: t.setdefault(name, []).append(x[:k].detach().cpu())   # noqa: E731
        add("policy_obs", obs["policy"])
        add("memory", obs[self.symmetry.memory_group].half())
        if self.symmetry.target_group in obs.keys():
            add("hazard_target", obs[self.symmetry.target_group][:, 0].bool())
        add("hazard_prob", torch.sigmoid(self.actor.hazard_logits(obs)).view(-1, 16, 16).half())
        add("action_mean", self.actor.output_distribution_params[0])
        add("action_sampled", sampled)
        add("action_executed", executed)
        if self.shield is not None:
            add("shield_free", self.shield.last_free)
            add("shield_scale", self.shield.last_scale)
        uenv = getattr(self.env, "unwrapped", None)
        if uenv is None:
            return
        cam = getattr(uenv, "_wh_camera", None)
        if cam is not None and getattr(cam, "last_rgb", None) is not None:
            add("camera_rgb", (cam.last_rgb.clamp(0, 1) * 255).to(torch.uint8))
            if cam.memory is not None and cam.memory.rgb is not None:
                add("memory_rgb", (cam.memory.rgb.clamp(0, 1) * 255).to(torch.uint8))
        goal = uenv.command_manager.get_term("goal")
        data = goal.robot.data
        add("robot_xy", data.root_pos_w.torch[:, :2])
        add("robot_yaw", goal.robot_yaw())
        add("goal_xy", goal.pos_command_w[:, :2])
        add("lin_vel_b", data.root_lin_vel_b.torch[:, :2])
        if goal.boxes:
            add("box_xy", goal.box_xy)
            add("box_yaw", goal.box_yaw)
            add("box_active", goal.box_active)

    def _save_tape(self) -> None:
        tape, self._tape = self._tape, None
        log_dir = getattr(getattr(self.env, "unwrapped", None), "cfg", None)
        log_dir = getattr(log_dir, "log_dir", None)
        if not tape or not log_dir:
            return
        out = os.path.join(log_dir, "snapshots")
        os.makedirs(out, exist_ok=True)
        arrays = {k: torch.stack(v).numpy() for k, v in tape.items()}
        goal = self.env.unwrapped.command_manager.get_term("goal")
        if goal.boxes:
            arrays["box_half"] = goal.box_half.cpu().numpy()
            arrays["box_dynamic"] = goal.dynamic.cpu().numpy()
        arrays["nav_free"] = (goal.nav.clearance >= 0.05).cpu().numpy()
        arrays["nav_origin"] = goal.nav.origin.cpu().numpy()
        arrays["nav_res"] = np.float32(goal.nav.res)
        arrays["iteration"] = np.int64(self.iteration)
        np.savez_compressed(os.path.join(out, f"it_{self.iteration:05d}.npz"), **arrays)

    def update(self) -> dict[str, float]:
        out = super().update()
        out["hazard"] = out.pop("symmetry")
        out.update({f"hazard_{k}": v for k, v in self.symmetry.last.items()})
        if self.shield is not None and self._shield_steps:
            out["shield_rate"] = self._shield_active / self._shield_steps
            out["shield_free_m"] = float(torch.stack(self._shield_free).mean())
            if self.shield_penalty > 0.0:
                out["shield_cost"] = self._shield_cost_sum / self._shield_steps
                self._shield_cost_sum = 0.0
            self._shield_steps = self._shield_active = 0
            self._shield_free = []
        if self._tape is not None:
            self._save_tape()
        self.iteration += 1
        return out
