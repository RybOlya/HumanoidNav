"""PPO runner for the G1 warehouse (splat) navigation task.

Asymmetric actor-critic: the actor gets what the robot has onboard
(proprioception, goal, camera features); the critic additionally gets the
geodesic path hint and an obstacle ray scan. Knobs: research/warehouse_knobs.py.
"""

import os
import sys

from isaaclab.utils.configclass import configclass
from isaaclab_rl.rsl_rl import (
    RslRlCNNModelCfg,
    RslRlMLPModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
    RslRlRNNModelCfg,
)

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
    obs_groups = {"actor": ["policy", "memory"] if K.MEMORY == "bev" else ["policy"], "critic": ["policy", "critic"]}

    if K.MEMORY == "bev":
        # 32x32 grid -> 16 -> 8 -> 4, flattened (keeps where things are, not just what)
        actor = RslRlCNNModelCfg(
            hidden_dims=K.ACTOR_HIDDEN_DIMS,
            activation="elu",
            obs_normalization=True,
            distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=K.INIT_STD),
            cnn_cfg=RslRlCNNModelCfg.CNNCfg(
                output_channels=[32, 32, 32], kernel_size=3, stride=2, padding="zeros", activation="elu",
            ),
        )
    elif K.MEMORY in ("gru", "lstm"):
        actor = RslRlRNNModelCfg(
            hidden_dims=K.ACTOR_HIDDEN_DIMS,
            activation="elu",
            obs_normalization=True,
            distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=K.INIT_STD),
            rnn_type=K.MEMORY,
            rnn_hidden_dim=K.ACTOR_RNN_HIDDEN,
            rnn_num_layers=1,
        )
    else:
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

    if K.MEMORY == "bev" and K.HAZARD_AUX:
        actor.class_name = "humanoidnav_tasks.rl.hazard:HazardCNNModel"
        algorithm.class_name = "humanoidnav_tasks.rl.hazard:HazardPPO"

    if K.ROLE == "teacher":
        run_name = "teacher"
        obs_groups = {"actor": ["teacher"], "critic": ["teacher", "critic"]}
        actor = RslRlMLPModelCfg(
            hidden_dims=K.TEACHER_HIDDEN_DIMS,
            activation="elu",
            obs_normalization=True,
            distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=K.INIT_STD),
        )
        algorithm.class_name = "PPO"
    elif K.ROLE == "student":
        run_name = f"{run_name}_student"
        algorithm.class_name = "humanoidnav_tasks.rl.distill:DistillPPO"
