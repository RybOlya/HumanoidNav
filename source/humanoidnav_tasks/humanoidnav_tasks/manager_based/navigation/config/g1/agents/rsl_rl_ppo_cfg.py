"""PPO runner config for the G1 room-navigation task.

Network: small MLP matching the ANYmal nav baseline.
Obs: base_lin_vel 3, projected_gravity 3, pose_command 4, forward_range 13.

All tunable parameters are imported from research/nav_knobs.py so the
autoresearch loop only needs to edit that one file.
"""

import os
import sys

from isaaclab.utils.configclass import configclass
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

# ---------------------------------------------------------------------------
# Import nav_knobs from research/ (works regardless of cwd).
# ---------------------------------------------------------------------------
_RESEARCH_DIR = os.path.join(os.path.dirname(__file__), *[".."] * 8, "research")
if _RESEARCH_DIR not in sys.path:
    sys.path.insert(0, _RESEARCH_DIR)
import nav_knobs as _K  # noqa: E402


@configclass
class G1RoomNavPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = _K.NUM_STEPS_PER_ENV
    max_iterations    = _K.MAX_ITERATIONS
    save_interval     = _K.SAVE_INTERVAL
    experiment_name   = "g1_room_nav"

    actor = RslRlMLPModelCfg(
        hidden_dims=_K.ACTOR_HIDDEN_DIMS,
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=_K.INIT_STD),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=_K.CRITIC_HIDDEN_DIMS,
        activation="elu",
        obs_normalization=False,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=_K.VALUE_LOSS_COEF,
        use_clipped_value_loss=True,
        clip_param=_K.CLIP_PARAM,
        entropy_coef=_K.ENTROPY_COEF,
        num_learning_epochs=_K.NUM_LEARNING_EPOCHS,
        num_mini_batches=_K.NUM_MINI_BATCHES,
        learning_rate=_K.LEARNING_RATE,
        schedule="adaptive",
        gamma=_K.GAMMA,
        lam=_K.LAM,
        desired_kl=_K.DESIRED_KL,
        max_grad_norm=_K.MAX_GRAD_NORM,
    )
