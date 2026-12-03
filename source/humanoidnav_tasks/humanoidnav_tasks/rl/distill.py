"""Teacher-student training of the RGB navigator (Distillation-PPO, arXiv:2503.08299).

A teacher trained with PPO on privileged state (observation group ``teacher``:
route direction, true occupancy grid, moving agents) is frozen. The RGB
student keeps training with PPO on its own rollouts and additionally
regresses its mean action onto the teacher's action for the same states, so
it imitates where the teacher is right and can still improve by RL where it
cannot see what the teacher sees. The imitation weight decays linearly from
``WH_DISTILL_COEF`` to ``WH_DISTILL_COEF_END`` over ``WH_DISTILL_DECAY_ITERS``
updates. The hazard loss (``rl.hazard``) is kept when the actor has a hazard head.

    algorithm: class_name = "humanoidnav_tasks.rl.distill:DistillPPO"
    teacher:   WH_TEACHER_CKPT=<teacher run>/model_N.pt (its params/agent.yaml rebuilds the network)
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F
import yaml
from rsl_rl.algorithms import PPO
from rsl_rl.utils import resolve_class

from .hazard import HazardLoss


def _load_teacher(path: str, obs, num_actions: int, device) -> torch.nn.Module:
    with open(os.path.join(os.path.dirname(os.path.abspath(path)), "params", "agent.yaml")) as f:
        cfg = yaml.unsafe_load(f)
    cls, kwargs = resolve_class(cfg["actor"])
    teacher = cls(obs, {"actor": cfg["obs_groups"]["actor"]}, "actor", num_actions, **kwargs).to(device)
    teacher.load_state_dict(torch.load(path, map_location=device, weights_only=False)["actor_state_dict"])
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher


class DistillLoss(HazardLoss):
    """Hazard loss (if the actor has a hazard head) plus ``coef`` x MSE(student mean, teacher action)."""

    def __init__(self, teacher_ckpt: str, hazard_coef: float, coef: float, coef_end: float, decay_iters: int,
                 act_low: list[float] | None = None, act_high: list[float] | None = None) -> None:
        super().__init__(1.0)
        self.teacher_ckpt = teacher_ckpt
        self.hazard_coef = hazard_coef
        self.coef0, self.coef1, self.decay_iters = coef, coef_end, max(decay_iters, 1)
        self.act_low, self.act_high = act_low, act_high
        self.teacher: torch.nn.Module | None = None
        self.iteration = 0

    @property
    def coef(self) -> float:
        t = min(self.iteration / self.decay_iters, 1.0)
        return self.coef0 + (self.coef1 - self.coef0) * t

    def compute_loss(self, actor, batch, original_batch_size: int) -> torch.Tensor:
        obs = batch.observations[:original_batch_size]
        loss = torch.zeros((), device=obs["teacher"].device)
        stats: dict[str, float] = {}
        if hasattr(actor, "hazard_logits") and "hazard" in obs.keys():
            loss = loss + self.hazard_coef * super().compute_loss(actor, batch, original_batch_size)
            stats.update(self.last)
        if self.teacher is None:
            self.teacher = _load_teacher(self.teacher_ckpt, obs, batch.actions.shape[-1], obs["teacher"].device)
        with torch.no_grad():
            target = self.teacher(obs)
            if self.act_low is not None:
                lo = torch.tensor(self.act_low, device=target.device)
                hi = torch.tensor(self.act_high, device=target.device)
                target = torch.max(torch.min(target, hi), lo)
        imitation = F.mse_loss(actor(obs), target)
        stats["imitation"] = float(imitation.detach())
        self.last = stats
        return loss + self.coef * imitation


class DistillPPO(PPO):
    """PPO with the teacher imitation loss (and the hazard loss) in the auxiliary-loss slot."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        import warehouse_knobs as K

        if not K.TEACHER_CKPT:
            raise ValueError("WH_ROLE=student needs WH_TEACHER_CKPT=<teacher run>/model_N.pt")
        self.symmetry = DistillLoss(
            K.TEACHER_CKPT, float(os.environ.get("WH_HAZARD_COEF", 0.5)), K.DISTILL_COEF, K.DISTILL_COEF_END,
            K.DISTILL_DECAY_ITERS, act_low=K.CMD_CLIP_MIN, act_high=K.CMD_CLIP_MAX,
        )

    def update(self) -> dict[str, float]:
        out = super().update()
        out["aux"] = out.pop("symmetry")
        out["distill_coef"] = self.symmetry.coef
        out.update({f"aux_{k}": v for k, v in self.symmetry.last.items()})
        self.symmetry.iteration += 1
        return out
