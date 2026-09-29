"""PPO runner for the G1 warehouse (splat) navigation task.

Asymmetric actor-critic: the actor gets what the robot has onboard
(proprioception, goal, camera features); the critic additionally gets the
geodesic path hint and an obstacle ray scan. Knobs: research/warehouse_knobs.py.
"""

import os
import sys

from isaaclab.utils.configclass import configclass
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

_RESEARCH_DIR = os.path.join(os.path.dirname(__file__), *[".."] * 8, "research")
if _RESEARCH_DIR not in sys.path:
    sys.path.insert(0, _RESEARCH_DIR)
import warehouse_knobs as K  # noqa: E402


@configclass
class G1WarehouseNavPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = K.NUM_STEPS_PER_ENV
    max_iterations = K.MAX_ITERATIONS
    save_interval = K.SAVE_INTERVAL
    experiment_name = "g1_warehouse_nav"
    run_name = f"{K.OBS_MODE}_{K.ENCODER}" if K.OBS_MODE == "rgb" else K.OBS_MODE
    obs_groups = {"actor": ["policy"], "critic": ["policy", "critic"]}

    actor = RslRlMLPModelCfg(
        hidden_dims=K.ACTOR_HIDDEN_DIMS,
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=K.INIT_STD),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=K.CRITIC_HIDDEN_DIMS,
        activation="elu",
        obs_normalization=True,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=K.VALUE_LOSS_COEF,
        use_clipped_value_loss=True,
        clip_param=K.CLIP_PARAM,
        entropy_coef=K.ENTROPY_COEF,
        num_learning_epochs=K.NUM_LEARNING_EPOCHS,
        num_mini_batches=K.NUM_MINI_BATCHES,
        learning_rate=K.LEARNING_RATE,
        schedule="adaptive",
        gamma=K.GAMMA,
        lam=K.LAM,
        desired_kl=K.DESIRED_KL,
        max_grad_norm=K.MAX_GRAD_NORM,
    )
